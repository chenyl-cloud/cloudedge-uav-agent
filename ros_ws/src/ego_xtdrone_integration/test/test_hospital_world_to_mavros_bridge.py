#!/usr/bin/env python3
"""Small R1 bridge contract tests; no ROS master or flight required."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from hospital_world_to_mavros_bridge import (
    WorldToMavrosBridge, command_age_sim, interpolate_world_pose, local_hold,
)
from frame_handoff import WorldToEgo


def pose(stamp, x, y, z, world=False):
    msg = Odometry() if world else PoseStamped()
    msg.header.stamp = rospy.Time.from_sec(stamp)
    msg.header.frame_id = "world" if world else "mavros_local_enu"
    inner = msg.pose.pose if world else msg.pose
    inner.position.x, inner.position.y, inner.position.z = x, y, z
    inner.orientation.w = 1.0
    return msg


class Publisher:
    def __init__(self):
        self.messages = []
        self.unregistered = False

    def publish(self, message):
        self.messages.append(message)

    def unregister(self):
        self.unregistered = True


class BridgeTest(unittest.TestCase):
    def test_interpolated_pair_and_world_to_local(self):
        before = pose(10.0, 4.0, -3.0, 1.0, world=True)
        after = pose(10.04, 4.2, -3.0, 1.0, world=True)
        world, yaw, skew = interpolate_world_pose(before, after, 10.02)
        transform = WorldToEgo.from_pair(world, yaw, (0.2, 0.0, 0.8), 0.0)
        self.assertAlmostEqual(transform.position((4.85, -3.0, 1.0))[0], 0.95)
        self.assertAlmostEqual(skew, 0.02)
        with self.assertRaises(ValueError):
            interpolate_world_pose(before, after, 10.05)

    def test_sim_freshness_independent_of_wall_time(self):
        command = PositionCommand()
        command.header.stamp = rospy.Time.from_sec(10.0)
        self.assertAlmostEqual(command_age_sim(command, 10.05), 0.05)
        with self.assertRaises(ValueError):
            command_age_sim(command, 10.31)
        with self.assertRaises(ValueError):
            command_age_sim(command, 9.9)

    def bare_bridge(self, mode="OFFBOARD"):
        bridge = WorldToMavrosBridge.__new__(WorldToMavrosBridge)
        bridge.publisher = Publisher()
        bridge.state = State()
        bridge.state.connected = True
        bridge.state.mode = mode
        bridge.local = pose(10.0, 0.0, 0.0, 0.8)
        bridge.transform = WorldToEgo(0.0, (-4.05, 2.95, -0.2))
        bridge.transform_stamp = 10.0
        bridge.first_world_yaw = 0.0
        bridge.command = PositionCommand()
        bridge.command.header.stamp = rospy.Time.from_sec(9.6)
        bridge.command.header.frame_id = "world"
        bridge.command.position.x = 4.85
        bridge.output_count = bridge.route_output_count = bridge.hold_count = 0
        bridge.lifecycle_state = "ACTIVE"
        bridge.last_error = ""
        bridge.last_target = None
        return bridge

    def test_stale_command_holds_current_local_pose(self):
        bridge = self.bare_bridge()
        with patch.object(rospy.Time, "now", return_value=rospy.Time.from_sec(10.0)):
            bridge.tick()
        self.assertEqual(bridge.hold_count, 1)
        self.assertEqual(bridge.route_output_count, 0)
        self.assertAlmostEqual(bridge.publisher.messages[0].position.z, 0.8)

    def test_auto_land_stops_output(self):
        bridge = self.bare_bridge("AUTO.LAND")
        with patch.object(rospy.Time, "now", return_value=rospy.Time.from_sec(10.0)):
            bridge.tick()
        self.assertFalse(bridge.publisher.messages)

    def test_second_owner_stops_bridge(self):
        bridge = self.bare_bridge()
        bridge.foreign_publishers = lambda: ["/second_owner"]
        with patch.object(rospy, "signal_shutdown") as shutdown:
            bridge.owner_check()
        self.assertTrue(bridge.publisher.unregistered)
        shutdown.assert_called_once()

    def test_nonfinite_command_is_rejected(self):
        bridge = self.bare_bridge()
        bridge.command.header.stamp = rospy.Time.from_sec(10.0)
        bridge.command.position.x = math.nan
        with patch.object(rospy.Time, "now", return_value=rospy.Time.from_sec(10.0)):
            bridge.on_command(bridge.command)
        self.assertIsNone(bridge.command)
        self.assertIn("nonfinite", bridge.last_error)

    def test_local_hold_has_no_velocity_or_acceleration_control(self):
        target = local_hold(pose(10.0, 1.0, 2.0, 0.8), 10.0)
        self.assertAlmostEqual(target.position.x, 1.0)
        self.assertTrue(target.type_mask & target.IGNORE_VX)
        self.assertTrue(target.type_mask & target.IGNORE_AFX)


if __name__ == "__main__":
    unittest.main()
