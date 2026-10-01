"""Offline regressions for the deterministic hover controller (no ROS master needed).

v2: the controller samples pose/state from persistent subscription caches
(_MessageCache), never rebuilding a subscription per sample. Covers: fresh-pose
latching, ENU target = start_z + TAKEOFF_HEIGHT, pre-publish before OFFBOARD,
OFFBOARD/ARM confirmation order, sustained publish until altitude converges,
sampling-gap resilience, and non-zero exit on every timeout path.
"""

import os
import sys
import unittest
from unittest import mock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT_DIR = os.path.join(PROJECT_ROOT, "Multi-DroneAgent")
UAV_CONTROL_DIR = os.path.join(PROJECT_ROOT, "uav_control")
sys.path.insert(0, AGENT_DIR)
sys.path.insert(0, UAV_CONTROL_DIR)
os.environ.setdefault("DASHSCOPE_API_KEY", "offline-placeholder")

import rospy  # real message/Time types; tests run with the ROS env sourced
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State

import hover
import tools as agent_tools

POSE_TOPIC = "/iris_0/mavros/local_position/pose"
STATE_TOPIC = "/iris_0/mavros/state"
STAMP = rospy.Time(1000, 0)


def _pose(z, stamp=STAMP, x=0.0, y=0.0):
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.position.z = z
    return msg


def _state(connected=True, armed=False, mode="AUTO.LOITER"):
    msg = State()
    msg.connected = connected
    msg.armed = armed
    msg.mode = mode
    return msg


class _FakeCache:
    """Scripted _MessageCache stand-in: each latest() consumes one entry;
    None entries model sampling gaps; after exhaustion the last real
    message object repeats (stream alive but nothing new)."""

    def __init__(self, script):
        self._script = list(script)
        self._current = None

    def latest(self):
        if self._script:
            entry = self._script.pop(0)
            if entry is not None:
                self._current = entry
            return entry
        return self._current


def _mock_rospy(publish_log):
    fake = mock.Mock()
    fake.ROSException = rospy.ROSException
    fake.ROSInterruptException = rospy.ROSInterruptException
    fake.is_shutdown.return_value = False
    fake.Time.now.return_value = STAMP
    fake.Rate.return_value = mock.Mock()

    def _publisher(topic, _msg_type, queue_size=1):
        pub = mock.Mock()
        pub.get_num_connections.return_value = 1
        pub.publish.side_effect = lambda msg: publish_log.append((topic, msg))
        return pub

    fake.Publisher.side_effect = _publisher
    return fake


def _run_main(pose_script, state_script, publish_log, **patched_timeouts):
    caches = {POSE_TOPIC: _FakeCache(pose_script), STATE_TOPIC: _FakeCache(state_script)}
    patchers = [
        mock.patch.object(hover, "rospy", _mock_rospy(publish_log)),
        mock.patch.object(hover, "_MessageCache", lambda topic, _t: caches[topic]),
        mock.patch.object(hover, "_log_status"),
        mock.patch.object(hover, "PREPUBLISH_SECONDS", 0.01),
        mock.patch.object(sys, "argv", ["hover.py", "0"]),
    ]
    for name, value in patched_timeouts.items():
        patchers.append(mock.patch.object(hover, name, value))
    for patcher in patchers:
        patcher.start()
    try:
        hover.main()
    finally:
        for patcher in reversed(patchers):
            patcher.stop()


class HoverControllerTests(unittest.TestCase):
    def test_takeoff_success_latches_target_and_orders_commands(self):
        publish_log = []
        pose_script = [
            _pose(0.05),                                        # 起始位姿锁存
            _pose(0.30), _pose(0.60),                           # 爬升中（清零计数）
            _pose(0.95), _pose(1.00), _pose(1.02),
            _pose(1.00), _pose(0.99),                           # 5 个连续容差内新样本
        ]
        state_script = [_state(), _state(mode="OFFBOARD"),
                        _state(armed=True, mode="OFFBOARD")]
        _run_main(pose_script, state_script, publish_log)  # 成功路径正常返回 = exit 0

        cmds = [entry for entry in publish_log if entry[0].endswith("/cmd")]
        poses = [entry for entry in publish_log if entry[0].endswith("/cmd_pose_enu")]
        self.assertEqual([cmd.data for _topic, cmd in cmds], ["OFFBOARD", "ARM"])
        self.assertTrue(poses)
        self.assertLess(publish_log.index(poses[0]), publish_log.index(cmds[0]))
        for _topic, pose in poses:
            self.assertAlmostEqual(pose.position.x, 0.0)
            self.assertAlmostEqual(pose.position.y, 0.0)
            self.assertAlmostEqual(pose.position.z, 0.05 + hover.TAKEOFF_HEIGHT)

    def test_sampling_gaps_do_not_prevent_convergence(self):
        """根因回归：采样间隙（None）不得清零已连续计数。"""
        publish_log = []
        pose_script = [
            _pose(0.05),
            None, _pose(0.95), None, None, _pose(0.97), None,
            _pose(0.98), _pose(1.00), _pose(1.02),
        ]
        state_script = [_state(), _state(mode="OFFBOARD"),
                        _state(armed=True, mode="OFFBOARD")]
        _run_main(pose_script, state_script, publish_log)  # 间隙后照常收敛 = exit 0
        poses = [entry for entry in publish_log if entry[0].endswith("/cmd_pose_enu")]
        self.assertTrue(poses)

    def test_stale_pose_stream_fails_nonzero(self):
        publish_log = []
        stale = _pose(0.05, stamp=rospy.Time(990, 0))  # age=10s，过期
        with self.assertRaises(SystemExit) as ctx:
            _run_main([stale], [_state()], publish_log, POSE_TIMEOUT=0.3)
        self.assertEqual(ctx.exception.code, 1)

    def test_missing_pose_fails_nonzero(self):
        publish_log = []
        with self.assertRaises(SystemExit) as ctx:
            _run_main([], [_state()], publish_log, POSE_TIMEOUT=0.3)
        self.assertEqual(ctx.exception.code, 1)

    def test_offboard_rejection_fails_nonzero(self):
        publish_log = []
        state_script = [_state()]  # 之后一直停留在 AUTO.LOITER
        with self.assertRaises(SystemExit) as ctx:
            _run_main([_pose(0.05)], state_script, publish_log,
                      MODE_SWITCH_TIMEOUT=0.3)
        self.assertEqual(ctx.exception.code, 1)

    def test_climb_timeout_fails_nonzero_and_keeps_publishing(self):
        publish_log = []
        pose_script = [_pose(0.05)] + [_pose(0.20)] * 50  # 永远达不到目标高度
        state_script = [_state(), _state(mode="OFFBOARD"),
                        _state(armed=True, mode="OFFBOARD")]
        with self.assertRaises(SystemExit) as ctx:
            _run_main(pose_script, state_script, publish_log, CLIMB_TIMEOUT=0.4)
        self.assertEqual(ctx.exception.code, 1)
        cmds = [entry for entry in publish_log if entry[0].endswith("/cmd")]
        poses_after_arm = [entry for entry in publish_log[publish_log.index(cmds[1]):]
                           if entry[0].endswith("/cmd_pose_enu")]
        self.assertTrue(poses_after_arm)

    def test_climb_budget_covers_observed_sitl_convergence(self):
        """真实 SITL 证据（2026-09-26）：旧 8s 爬升预算到点时 z=0.76m
        （容差下沿 = target-0.2 = 0.8m），判 "hover not stable within timeout"；
        脚本退出后通信中继继续发布同一锁存目标，无人机随后稳定到 z=0.97m ——
        控制链正常，仅爬升/稳定窗口不足。回归锁定：窗口必须覆盖观测到的
        ~10s 收敛需求并留有健康余量；窗口上限由 static_contract 测试锁定
        （总最坏预算必须小于 run_motion 外层超时，不允许无限膨胀）。"""
        self.assertGreaterEqual(hover.CLIMB_TIMEOUT, 12.0)

    def test_slow_convergence_after_long_subtolerance_climb_succeeds(self):
        """与真实 SITL 轨迹同形：长时间低于容差带（streak 反复为 0）后才进入
        容差并连续稳定，仍应判定成功——不得把"慢"误当"失败"。"""
        publish_log = []
        pose_script = (
            [_pose(0.05)]                       # 起始位姿锁存
            + [_pose(0.20 + 0.05 * i) for i in range(11)]  # 0.20→0.70 慢速爬升
            + [_pose(0.95), _pose(1.00), _pose(1.02), _pose(1.00), _pose(0.99)]
        )
        state_script = [_state(), _state(mode="OFFBOARD"),
                        _state(armed=True, mode="OFFBOARD")]
        _run_main(pose_script, state_script, publish_log)  # 慢速收敛照常成功 = exit 0

    def test_hover_script_static_contract(self):
        with open(os.path.join(UAV_CONTROL_DIR, "hover.py"), encoding="utf-8") as fh:
            source = fh.read()
        # 不再依赖键盘 PTY / GUI / 旧的开环定时序列
        self.assertNotIn("termios", source)
        self.assertNotIn("gnome-terminal", source)
        self.assertNotIn("icount", source)
        code_only = "".join(source.split('"""')[0::2])
        # 不再使用存在帧二义性的速度链路（仅检查代码段，不含文档字符串）
        self.assertNotIn("cmd_vel", code_only)
        # 禁止逐样本重建订阅（根因修复契约）
        self.assertNotIn("wait_for_message", code_only)
        # 唯一的 time.sleep 是中继订阅等待里有上界的 0.05s 轮询；其余均为 rate.sleep
        self.assertEqual(source.count("time.sleep("), 1)
        self.assertNotIn("rospy.sleep", source)
        # 失败路径非零退出
        self.assertIn("sys.exit(1)", source)
        # 最坏时间预算必须小于 run_motion 的 hover 超时，否则必被外层 TIMEOUT
        worst_case = (hover.RELAY_TIMEOUT + hover.POSE_TIMEOUT
                      + hover.STATE_READY_TIMEOUT + hover.PREPUBLISH_SECONDS
                      + hover.MODE_SWITCH_TIMEOUT + hover.ARM_TIMEOUT
                      + hover.CLIMB_TIMEOUT)
        self.assertLess(worst_case, agent_tools.MOTION_TIMEOUTS["hover"])


if __name__ == "__main__":
    unittest.main()
