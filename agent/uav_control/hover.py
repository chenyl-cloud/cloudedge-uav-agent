# encoding = utf-8
"""确定性起飞并悬停：MAVROS 新鲜位姿 + ENU 位置目标。

取代旧的定时 cmd_vel_flu 速度序列（FLU→BODY_NED 跨帧无转换，实测无法起飞）。

采样设计：位姿/状态各用一个常驻订阅缓存（_MessageCache），禁止逐样本
重建订阅——在完整 SITL 负载下，每次 wait_for_message 都重新做
subscribe→连接→首帧 流程，间歇性超过等待时限会让连续稳定计数永远凑不齐，
出现"飞机已停稳在目标高度、脚本却超时非零退出"的假失败。

流程：
1. 等待通信中继订阅 cmd_pose_enu、首个新鲜 local_position、MAVROS connected
   （各自独立截止时限）；
2. 锁存起始 x/y/yaw，目标 = (start_x, start_y, start_z + TAKEOFF_HEIGHT, start_yaw)；
3. 切 OFFBOARD 前预发布有效位置目标（满足 PX4 setpoint 预流要求）；
4. 经 /mavros/state 确认 OFFBOARD 被接受、确认 ARM 成功；
5. 持续发布目标，直到连续 HOLD_SAMPLES 个"新的且新鲜的"位姿样本进入容差
   （采样间隙/过期样本不清零计数，只有新的超差样本才清零）；
6. 退出后目标仍锁存在通信节点中，由其 30Hz 持续发布保持悬停。

任何等待超时或状态未达成均以非零退出；成功/失败都会向
/tmp/agent_master_motion_v1/hover_iris_<n>_status.log 追加一行诊断
（run_motion 会丢弃子进程 stdout，该文件是唯一现场证据）。
"""

import math
import os
import sys
import threading
import time

import rospy
from geometry_msgs.msg import Pose, PoseStamped
from mavros_msgs.msg import State
from std_msgs.msg import String

TAKEOFF_HEIGHT = 1.0        # 目标高度 = 起始 z + 该值
ALT_TOLERANCE = 0.2         # 高度收敛容差
POSE_FRESHNESS_SECONDS = 1.0
RELAY_TIMEOUT = 2.0         # 通信中继订阅等待
POSE_TIMEOUT = 4.0          # 首个新鲜位姿等待
STATE_READY_TIMEOUT = 2.0   # MAVROS connected 等待
PREPUBLISH_SECONDS = 1.5    # OFFBOARD 前的有效目标预发布时长
MODE_SWITCH_TIMEOUT = 4.0
ARM_TIMEOUT = 3.0
CLIMB_TIMEOUT = 15.0        # 爬升+稳定窗口；真实 SITL 实测收敛约需 10s（旧 8s 到点时 z=0.76m，随后稳定 0.97m）
HOLD_SAMPLES = 5            # 高度进入容差后需要的连续"新样本"数
PUBLISH_RATE = 20.0
SAMPLE_RATE = 20.0
# 最坏预算 2+4+2+1.5+4+3+15 = 31.5s，必须小于 run_motion 的 hover 超时 35s
STATUS_LOG_DIR = "/tmp/agent_master_motion_v1"


class HoverFailure(Exception):
    """A bounded wait or state transition did not complete; never a success."""


class _MessageCache:
    """One persistent subscription; latest() returns the newest message object."""

    def __init__(self, topic, msg_type):
        self._msg = None
        self._lock = threading.Lock()
        self._sub = rospy.Subscriber(topic, msg_type, self._store, queue_size=1)

    def _store(self, msg):
        with self._lock:
            self._msg = msg

    def latest(self):
        with self._lock:
            return self._msg


def _yaw_of(orientation):
    siny = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
    cosy = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
    return math.atan2(siny, cosy)


def _pose_fresh(msg):
    age = (rospy.Time.now() - msg.header.stamp).to_sec()
    return 0.0 <= age <= POSE_FRESHNESS_SECONDS


def _wait_cache(cache, predicate, deadline):
    """Bounded polling of a persistent cache; message on success, None on timeout."""
    rate = rospy.Rate(SAMPLE_RATE)
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        msg = cache.latest()
        if msg is not None and predicate(msg):
            return msg
        rate.sleep()
    return None


def _log_status(drone_num, line):
    """Best-effort 一行现场记录，仅诊断用途；任何写盘失败都不影响控制路径。"""
    try:
        os.makedirs(STATUS_LOG_DIR, mode=0o700, exist_ok=True)
        path = os.path.join(STATUS_LOG_DIR, f"hover_iris_{int(drone_num)}_status.log")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.time():.3f} {line}\n")
    except (OSError, ValueError):
        pass


def run_takeoff_hover(drone_num):
    prefix = f"iris_{int(drone_num)}"
    pose_topic = f"/{prefix}/mavros/local_position/pose"
    state_topic = f"/{prefix}/mavros/state"
    cmd_pub = rospy.Publisher(f"/xtdrone/{prefix}/cmd", String, queue_size=10)
    target_pub = rospy.Publisher(f"/xtdrone/{prefix}/cmd_pose_enu", Pose, queue_size=10)
    poses = _MessageCache(pose_topic, PoseStamped)
    states = _MessageCache(state_topic, State)

    # 通信中继必须先订阅 cmd_pose_enu，否则 setpoint 流根本不存在。
    relay_deadline = time.monotonic() + RELAY_TIMEOUT
    while (not rospy.is_shutdown() and time.monotonic() < relay_deadline
           and target_pub.get_num_connections() < 1):
        time.sleep(0.05)
    if target_pub.get_num_connections() < 1:
        raise HoverFailure("xtdrone communication relay is not subscribed to cmd_pose_enu")

    pose = _wait_cache(poses, _pose_fresh, time.monotonic() + POSE_TIMEOUT)
    if pose is None:
        raise HoverFailure("no fresh local_position pose")
    if _wait_cache(states, lambda s: s.connected,
                   time.monotonic() + STATE_READY_TIMEOUT) is None:
        raise HoverFailure("mavros state not connected")

    start = pose.pose.position
    start_yaw = _yaw_of(pose.pose.orientation)
    target = Pose()
    target.position.x = start.x
    target.position.y = start.y
    target.position.z = start.z + TAKEOFF_HEIGHT
    target.orientation.z = math.sin(start_yaw / 2.0)
    target.orientation.w = math.cos(start_yaw / 2.0)
    print(f"hover target latched: x={start.x:.3f} y={start.y:.3f} "
          f"z={target.position.z:.3f} yaw={start_yaw:.3f}", flush=True)

    # PX4 要求切 OFFBOARD 前已有有效 setpoint 流；通信节点会以 30Hz 转发该目标。
    rate = rospy.Rate(PUBLISH_RATE)
    pre_deadline = time.monotonic() + PREPUBLISH_SECONDS
    while not rospy.is_shutdown() and time.monotonic() < pre_deadline:
        target_pub.publish(target)
        rate.sleep()

    cmd_pub.publish(String(data="OFFBOARD"))
    if _wait_cache(states, lambda s: s.mode == "OFFBOARD",
                   time.monotonic() + MODE_SWITCH_TIMEOUT) is None:
        raise HoverFailure("OFFBOARD not accepted within timeout")

    cmd_pub.publish(String(data="ARM"))
    if _wait_cache(states, lambda s: s.armed, time.monotonic() + ARM_TIMEOUT) is None:
        raise HoverFailure("arming not confirmed within timeout")

    last_z = None
    streak = 0
    last_sample = None
    climb_deadline = time.monotonic() + CLIMB_TIMEOUT
    while not rospy.is_shutdown() and time.monotonic() < climb_deadline:
        target_pub.publish(target)
        pose = poses.latest()
        if pose is not None and pose is not last_sample:
            last_sample = pose
            if _pose_fresh(pose):
                last_z = pose.pose.position.z
                if abs(last_z - target.position.z) <= ALT_TOLERANCE:
                    streak += 1
                    if streak >= HOLD_SAMPLES:
                        break
                else:
                    streak = 0
            # 过期样本不计数也不清零：采样间隙不等于飞机掉高
        rate.sleep()
    if streak < HOLD_SAMPLES:
        raise HoverFailure(
            f"hover not stable within timeout (last_z={last_z}, streak={streak})")

    # 目标保持锁存在通信节点中；本脚本退出后由其 30Hz 继续发布同一保持目标。
    _log_status(drone_num, f"OK z={last_z:.3f} target={target.position.z:.3f}")
    print(f"hover established at z={last_z:.3f}; hold target stays latched "
          f"in the communication relay", flush=True)


def main():
    drone_num = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    try:
        if len(sys.argv) < 2:
            raise HoverFailure("usage: hover.py <drone_num>")
        drone_num = int(sys.argv[1])
        rospy.init_node(f"hover_{drone_num}")
        run_takeoff_hover(drone_num)
    except HoverFailure as exc:
        _log_status(drone_num, f"FAIL {exc}")
        print(f"hover failed: {exc}", flush=True)
        sys.exit(1)
    except rospy.ROSInterruptException:
        _log_status(drone_num, "FAIL ros shutdown")
        print("hover failed: ros shutdown", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
