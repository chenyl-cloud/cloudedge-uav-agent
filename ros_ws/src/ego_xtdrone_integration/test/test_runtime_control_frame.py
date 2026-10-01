#!/usr/bin/env python3
"""Actual ROS message conversion checks for the isolated final frame boundary."""
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE/'hospital_astar/local'))
sys.path.insert(0, str(PACKAGE/'scripts'))
from frame_handoff import WorldToEgo
from runtime_control_frame import convert_world_command
from position_command_to_mavros import position_command_to_position_target
from quadrotor_msgs.msg import PositionCommand
from mavros_msgs.msg import PositionTarget


class RuntimeControlFrameTest(unittest.TestCase):
    def command(self):
        c = PositionCommand()
        c.header.frame_id = 'world'
        c.position.x, c.position.y, c.position.z = 2., 3., 1.
        c.velocity.x, c.velocity.y, c.velocity.z = 1., 0., .2
        c.acceleration.x, c.acceleration.y, c.acceleration.z = 0., 2., .3
        c.yaw, c.yaw_dot = math.pi-.1, .4
        return c

    def test_position_vectors_yaw_and_yaw_rate(self):
        transform = WorldToEgo(math.pi/2, (10., -4., .5))
        local = convert_world_command(self.command(), transform, yaw_offset_rate=.05)
        self.assertEqual(local.header.frame_id, 'mavros_local_enu')
        for actual, expected in zip((local.position.x,local.position.y,local.position.z), (7.,-2.,1.5)):
            self.assertAlmostEqual(actual,expected)
        for actual, expected in zip((local.velocity.x,local.velocity.y,local.velocity.z), (0.,1.,.2)):
            self.assertAlmostEqual(actual,expected)
        for actual, expected in zip((local.acceleration.x,local.acceleration.y,local.acceleration.z), (-2.,0.,.3)):
            self.assertAlmostEqual(actual,expected)
        self.assertAlmostEqual(local.yaw, -math.pi/2-.1)
        self.assertAlmostEqual(local.yaw_dot, .45)
        target = position_command_to_position_target(local)
        self.assertEqual(target.coordinate_frame, PositionTarget.FRAME_LOCAL_NED)
        self.assertEqual(target.header.frame_id, 'mavros_local_enu')
        self.assertAlmostEqual(target.yaw_rate, .45)

    def test_no_header_only_conversion(self):
        command = self.command()
        command.header.frame_id = 'ego_local'
        with self.assertRaises(ValueError):
            convert_world_command(command, WorldToEgo(0.,(0.,0.,0.)))

    def test_nonfinite_and_yaw_rate_fallback(self):
        command = self.command()
        command.yaw_dot = float('nan')
        local = convert_world_command(command, WorldToEgo(0.,(0.,0.,0.)))
        target = position_command_to_position_target(local)
        self.assertTrue(target.type_mask & PositionTarget.IGNORE_YAW_RATE)
        command.position.x = float('nan')
        with self.assertRaises(ValueError):
            convert_world_command(command, WorldToEgo(0.,(0.,0.,0.)))


if __name__ == '__main__':
    unittest.main()
