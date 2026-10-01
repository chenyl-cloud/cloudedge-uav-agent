#!/usr/bin/env python3
"""Field-preservation tests for the dry-run EGO MAVROS adapter."""

import importlib.util
import math
from pathlib import Path
import unittest

import rospy
from mavros_msgs.msg import PositionTarget, State
from quadrotor_msgs.msg import PositionCommand


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "position_command_to_mavros.py"
)
SPEC = importlib.util.spec_from_file_location("position_command_to_mavros", MODULE_PATH)
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)


class PositionCommandConversionTest(unittest.TestCase):
    def setUp(self):
        self.command = PositionCommand()
        self.command.header.seq = 17
        self.command.header.stamp = rospy.Time(123, 456789)
        self.command.header.frame_id = "world"
        self.command.position.x = 1.1
        self.command.position.y = -2.2
        self.command.position.z = 3.3
        self.command.velocity.x = 0.4
        self.command.velocity.y = -0.5
        self.command.velocity.z = 0.6
        self.command.acceleration.x = 0.7
        self.command.acceleration.y = -0.8
        self.command.acceleration.z = 0.9
        self.command.yaw = 0.31
        self.command.yaw_dot = -0.17

    def test_all_control_fields_and_timestamp_are_preserved(self):
        target = ADAPTER.position_command_to_position_target(self.command)

        self.assertEqual(target.header.seq, self.command.header.seq)
        self.assertEqual(target.header.stamp, self.command.header.stamp)
        self.assertEqual(target.header.frame_id, self.command.header.frame_id)
        self.assertEqual(target.coordinate_frame, PositionTarget.FRAME_LOCAL_NED)
        self.assertEqual(target.type_mask, 0)
        self.assertEqual(target.type_mask & PositionTarget.FORCE, 0)

        for source, converted in (
            (self.command.position, target.position),
            (self.command.velocity, target.velocity),
            (self.command.acceleration, target.acceleration_or_force),
        ):
            self.assertEqual((converted.x, converted.y, converted.z),
                             (source.x, source.y, source.z))

        self.assertEqual(target.yaw, self.command.yaw)
        self.assertEqual(target.yaw_rate, self.command.yaw_dot)

    def test_non_finite_control_field_is_rejected(self):
        self.command.velocity.y = math.nan
        with self.assertRaises(ADAPTER.InvalidPositionCommand):
            ADAPTER.position_command_to_position_target(self.command)

    def test_non_finite_yaw_is_rejected(self):
        self.command.yaw = math.inf
        with self.assertRaises(ADAPTER.InvalidPositionCommand):
            ADAPTER.position_command_to_position_target(self.command)

    def test_non_finite_position_is_rejected(self):
        self.command.position.z = math.nan
        with self.assertRaises(ADAPTER.InvalidPositionCommand):
            ADAPTER.position_command_to_position_target(self.command)

    def test_non_finite_yaw_dot_is_masked_not_rejected(self):
        # Upstream traj_server latches NaN yaw_dot after a zero-dt tick;
        # the command must still flow, with IGNORE_YAW_RATE and zero rate,
        # so the PX4 setpoint stream never silently stalls.
        self.command.yaw_dot = math.nan
        target = ADAPTER.position_command_to_position_target(self.command)
        self.assertTrue(target.type_mask & PositionTarget.IGNORE_YAW_RATE)
        self.assertEqual(target.type_mask & PositionTarget.FORCE, 0)
        self.assertEqual(target.yaw_rate, 0.0)
        self.assertEqual(target.yaw, self.command.yaw)
        self.assertEqual(target.position.x, self.command.position.x)

        self.command.yaw_dot = math.inf
        target = ADAPTER.position_command_to_position_target(self.command)
        self.assertTrue(target.type_mask & PositionTarget.IGNORE_YAW_RATE)
        self.assertEqual(target.yaw_rate, 0.0)

    def test_finite_yaw_dot_keeps_mask_clear(self):
        target = ADAPTER.position_command_to_position_target(self.command)
        self.assertEqual(target.type_mask, 0)
        self.assertEqual(target.yaw_rate, self.command.yaw_dot)

    def test_real_mavros_output_is_recognized_and_default_is_isolated(self):
        self.assertTrue(
            ADAPTER._is_real_mavros_output("/iris_0/mavros/setpoint_raw/local")
        )
        self.assertFalse(ADAPTER._is_real_mavros_output(ADAPTER.DEFAULT_OUTPUT_TOPIC))

    def test_real_output_requires_disarmed_non_offboard_state(self):
        state = State(connected=True, armed=False, mode="AUTO.LOITER")
        self.assertTrue(ADAPTER._state_allows_nonflight_output(state))

        state.armed = True
        self.assertFalse(ADAPTER._state_allows_nonflight_output(state))
        state.armed = False
        state.mode = "OFFBOARD"
        self.assertFalse(ADAPTER._state_allows_nonflight_output(state))
        state.mode = "AUTO.LOITER"
        state.connected = False
        self.assertFalse(ADAPTER._state_allows_nonflight_output(state))

    def test_explicit_flight_output_requires_connection_only(self):
        state = State(connected=True, armed=True, mode="OFFBOARD")
        self.assertTrue(ADAPTER._state_allows_real_output(state, True))
        self.assertFalse(ADAPTER._state_allows_real_output(state, False))
        state.connected = False
        self.assertFalse(ADAPTER._state_allows_real_output(state, True))


if __name__ == "__main__":
    unittest.main()
