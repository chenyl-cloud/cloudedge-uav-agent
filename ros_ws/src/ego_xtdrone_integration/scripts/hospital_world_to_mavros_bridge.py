#!/usr/bin/env python3
"""R1's sole MAVROS publisher: true-world EGO commands to live local ENU.

The pose interpolation is the tested interpolate_world_pose calculation from
hospital_dynamic_world_to_mavros, kept here to avoid importing that retired
runtime's contract, map and flight state machine.
"""
import collections
import copy
import json
import math
import sys
from pathlib import Path

import rosgraph
import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget, State
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hospital_astar/local"))
from frame_handoff import WorldToEgo, wrap, yaw_of
from runtime_control_frame import convert_world_command
from position_command_to_mavros import (
    InvalidPositionCommand,
    _state_allows_real_output,
    position_command_to_position_target,
)

OUTPUT = "/iris_0/mavros/setpoint_raw/local"


def xyz(point):
    return (point.x, point.y, point.z)


def valid_pose(pose):
    q = pose.orientation
    values = (*xyz(pose.position), q.x, q.y, q.z, q.w)
    return all(math.isfinite(v) for v in values) and 0.8 < sum(v * v for v in values[3:]) < 1.2


def interpolate_world_pose(before, after, stamp, max_skew=0.08):
    """Interpolate a bracketing pair; never extrapolate or pair latest values."""
    t0, t1 = before.header.stamp.to_sec(), after.header.stamp.to_sec()
    if not (t0 <= stamp <= t1) or not 0 < t1 - t0 <= max_skew:
        raise ValueError("truth does not tightly bracket MAVROS local stamp")
    if before.header.frame_id != "world" or after.header.frame_id != "world":
        raise ValueError("truth frame must be world")
    if not valid_pose(before.pose.pose) or not valid_pose(after.pose.pose):
        raise ValueError("invalid Gazebo truth pose")
    fraction = (stamp - t0) / (t1 - t0)
    p0, p1 = xyz(before.pose.pose.position), xyz(after.pose.pose.position)
    position = tuple(a + fraction * (b - a) for a, b in zip(p0, p1))
    yaw0 = yaw_of(before.pose.pose.orientation)
    yaw1 = yaw_of(after.pose.pose.orientation)
    return position, wrap(yaw0 + fraction * wrap(yaw1 - yaw0)), max(stamp - t0, t1 - stamp)


def command_age_sim(command, now, timeout=0.3):
    stamp = command.header.stamp.to_sec()
    if not math.isfinite(stamp) or stamp <= 0 or not math.isfinite(now) or now <= 0:
        raise ValueError("invalid PositionCommand sim timestamp")
    age = now - stamp
    if age < -0.02 or age > timeout:
        raise ValueError("PositionCommand sim timestamp outside freshness window")
    return age


def local_hold(local_pose, now):
    if local_pose is None or not valid_pose(local_pose.pose):
        raise ValueError("no valid MAVROS local pose for hold")
    target = PositionTarget()
    target.header.stamp = rospy.Time.from_sec(now)
    target.header.frame_id = "mavros_local_enu"
    target.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
    target.type_mask = (PositionTarget.IGNORE_VX | PositionTarget.IGNORE_VY |
                        PositionTarget.IGNORE_VZ | PositionTarget.IGNORE_AFX |
                        PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                        PositionTarget.IGNORE_YAW_RATE)
    target.position = copy.deepcopy(local_pose.pose.position)
    target.yaw = yaw_of(local_pose.pose.orientation)
    return target


class WorldToMavrosBridge:
    def __init__(self):
        self.world = collections.deque(maxlen=120)
        self.pending_local = collections.deque(maxlen=30)
        self.local = None
        self.state = None
        self.transform = None
        self.transform_stamp = None
        self.pair_skew = None
        self.command = None
        self.lifecycle_state = None
        self.first_world_yaw = None
        self.output_count = 0
        self.route_output_count = 0
        self.hold_count = 0
        self.last_error = ""
        self.last_target = None
        self.publisher = None
        if self.foreign_publishers():
            raise RuntimeError("competing raw-local publisher at startup")
        self.publisher = rospy.Publisher(OUTPUT, PositionTarget, queue_size=30)
        self.status_pub = rospy.Publisher("~status", String, queue_size=5)
        rospy.Subscriber("/iris_0/odometry", Odometry, self.on_world, queue_size=100)
        rospy.Subscriber("/iris_0/mavros/local_position/pose", PoseStamped,
                         self.on_local, queue_size=50)
        rospy.Subscriber("/iris_0/mavros/state", State, self.on_state, queue_size=10)
        rospy.Subscriber("/xtdrone/iris_0/planning/pos_cmd", PositionCommand,
                         self.on_command, queue_size=30)
        rospy.Subscriber("/iris_0_ego_lifecycle_gate/status", String,
                         self.on_lifecycle, queue_size=10)
        rospy.Timer(rospy.Duration(1.0 / 30.0), self.tick)
        rospy.Timer(rospy.Duration(0.1), self.owner_check)
        rospy.Timer(rospy.Duration(1.0), self.publish_status)

    def foreign_publishers(self):
        pubs, _, _ = rosgraph.Master(rospy.get_name()).getSystemState()
        return sorted(name for name in dict(pubs).get(OUTPUT, []) if name != rospy.get_name())

    def owner_check(self, _event=None):
        if self.foreign_publishers():
            self.publisher.unregister()
            rospy.signal_shutdown("competing MAVROS raw-local publisher")
        elif self.state is not None and not self.state.connected:
            self.publisher.unregister()
            rospy.signal_shutdown("FCU disconnected")

    def on_world(self, message):
        if message.header.frame_id != "world" or not valid_pose(message.pose.pose):
            return
        self.world.append(message)
        if self.first_world_yaw is None:
            self.first_world_yaw = yaw_of(message.pose.pose.orientation)
        self.pair_pending()

    def on_local(self, message):
        self.local = message
        self.pending_local.append(message)
        self.pair_pending()

    def pair_pending(self):
        if len(self.world) < 2:
            return
        samples = list(self.world)
        while self.pending_local:
            local = self.pending_local[0]
            stamp = local.header.stamp.to_sec()
            if not valid_pose(local.pose) or stamp <= 0:
                self.pending_local.popleft()
                continue
            if stamp > samples[-1].header.stamp.to_sec():
                break
            self.pending_local.popleft()
            for before, after in zip(samples, samples[1:]):
                if before.header.stamp.to_sec() <= stamp <= after.header.stamp.to_sec():
                    try:
                        wp, wy, skew = interpolate_world_pose(before, after, stamp)
                        self.transform = WorldToEgo.from_pair(
                            wp, wy, xyz(local.pose.position), yaw_of(local.pose.orientation))
                        self.transform_stamp = stamp
                        self.pair_skew = skew
                    except ValueError as error:
                        self.last_error = str(error)
                    break

    def on_state(self, message):
        self.state = message

    def on_lifecycle(self, message):
        try:
            self.lifecycle_state = json.loads(message.data).get("state")
        except ValueError:
            self.lifecycle_state = None

    def on_command(self, message):
        try:
            command_age_sim(message, rospy.Time.now().to_sec())
            if message.header.frame_id != "world":
                raise ValueError("PositionCommand must be world")
            if self.command is not None and message.header.stamp < self.command.header.stamp:
                raise ValueError("PositionCommand timestamp moved backward")
            if not all(math.isfinite(value) for value in
                       (*xyz(message.position), *xyz(message.velocity),
                        *xyz(message.acceleration), message.yaw)):
                raise ValueError("nonfinite PositionCommand")
            self.command = message
        except ValueError as error:
            self.command = None
            self.last_error = str(error)

    def tick(self, _event=None):
        now = rospy.Time.now().to_sec()
        if (not _state_allows_real_output(self.state, True) or
                self.state.mode.startswith(("AUTO.LAND", "AUTO.RTL"))):
            return
        if self.local is None or now - self.local.header.stamp.to_sec() > 0.5:
            self.last_error = "MAVROS local pose stale"
            return
        target = None
        if self.command is not None and self.transform is not None:
            try:
                command_age_sim(self.command, now)
                if now - self.transform_stamp > 0.5:
                    raise ValueError("world/local pair stale")
                cmd = copy.deepcopy(self.command)
                cmd.yaw = self.first_world_yaw
                cmd.yaw_dot = float("nan")
                if math.sqrt(sum(v * v for v in xyz(cmd.velocity))) > 0.5 + 1e-6:
                    raise ValueError("world command speed exceeds Phase6 0.5 m/s limit")
                converted = convert_world_command(cmd, self.transform)
                target = position_command_to_position_target(converted)
                target.header.stamp = rospy.Time.from_sec(now)
                self.route_output_count += int(self.lifecycle_state == "ACTIVE")
            except (ValueError, TypeError, InvalidPositionCommand) as error:
                self.last_error = str(error)
        if target is None:
            try:
                target = local_hold(self.local, now)
                self.hold_count += 1
            except ValueError as error:
                self.last_error = str(error)
                return
        self.publisher.publish(target)
        self.output_count += 1
        self.last_target = target

    def publish_status(self, _event=None):
        payload = dict(output_count=self.output_count, route_output_count=self.route_output_count,
                       hold_count=self.hold_count, error=self.last_error,
                       lifecycle_state=self.lifecycle_state,
                       transform_stamp=self.transform_stamp, pair_skew=self.pair_skew,
                       translation=None if self.transform is None else self.transform.translation,
                       yaw_offset=None if self.transform is None else self.transform.yaw,
                       local_target=None if self.last_target is None else xyz(self.last_target.position))
        self.status_pub.publish(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    rospy.init_node("hospital_world_to_mavros_bridge")
    WorldToMavrosBridge()
    rospy.spin()
