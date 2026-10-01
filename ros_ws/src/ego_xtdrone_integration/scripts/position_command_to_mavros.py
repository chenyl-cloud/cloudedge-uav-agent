#!/usr/bin/env python3
"""Convert EGO PositionCommand messages to MAVROS PositionTarget output.

The default remains an isolated dry-run topic.  Publishing to the real MAVROS
``setpoint_raw/local`` endpoint requires an explicit opt-in.  Armed/OFFBOARD
output requires a second, flight-specific opt-in.  All real-output modes stop
on FCU disconnect or if a competing publisher appears.
"""

import copy
import math

import rosgraph
import rospy
from mavros_msgs.msg import PositionTarget, State
from quadrotor_msgs.msg import PositionCommand


DEFAULT_INPUT_TOPIC = "/ego_lifecycle/iris_0/raw/planning/pos_cmd"
DEFAULT_OUTPUT_TOPIC = "/ego_dryrun/iris_0/mavros_position_target"
DEFAULT_STATE_TOPIC = "/iris_0/mavros/state"
REAL_MAVROS_TOPIC_SUFFIX = "/mavros/setpoint_raw/local"


class InvalidPositionCommand(ValueError):
    """Raised when a command cannot be safely represented for MAVROS."""


def _command_values(command):
    return (
        command.position.x,
        command.position.y,
        command.position.z,
        command.velocity.x,
        command.velocity.y,
        command.velocity.z,
        command.acceleration.x,
        command.acceleration.y,
        command.acceleration.z,
        command.yaw,
        command.yaw_dot,
    )


def position_command_to_position_target(command):
    """Return a lossless P/V/A/yaw MAVROS local setpoint.

    EGO and the Phase-2 adapter use ROS ENU coordinates.  Values stay in ENU
    here; MAVROS performs its normal ENU-to-NED conversion for
    ``FRAME_LOCAL_NED`` before emitting SET_POSITION_TARGET_LOCAL_NED.

    Position, velocity, acceleration and yaw are flight-critical: any
    non-finite value rejects the command.  ``yaw_dot`` is the sole exception:
    upstream traj_server divides by an unguarded zero dt and then latches the
    resulting NaN through its low-pass filter, so a non-finite ``yaw_dot``
    carries no information.  It is converted to ``IGNORE_YAW_RATE`` with a
    zero yaw-rate instead of dropping the whole command, which would silently
    stall the setpoint stream and trip PX4's offboard-loss failsafe.
    """
    if not isinstance(command, PositionCommand):
        raise TypeError("command must be quadrotor_msgs/PositionCommand")

    values = _command_values(command)
    if not all(math.isfinite(value) for value in values[:10]):
        raise InvalidPositionCommand("PositionCommand contains NaN or Inf")

    target = PositionTarget()
    target.header = copy.deepcopy(command.header)
    target.coordinate_frame = PositionTarget.FRAME_LOCAL_NED

    # Enable position, velocity, acceleration, yaw and yaw-rate together.
    # FORCE remains clear, so acceleration_or_force is interpreted as m/s^2.
    target.type_mask = 0
    target.position = copy.deepcopy(command.position)
    target.velocity = copy.deepcopy(command.velocity)
    target.acceleration_or_force = copy.deepcopy(command.acceleration)
    target.yaw = command.yaw
    if math.isfinite(command.yaw_dot):
        target.yaw_rate = command.yaw_dot
    else:
        target.type_mask |= PositionTarget.IGNORE_YAW_RATE
        target.yaw_rate = 0.0
    return target


def _is_real_mavros_output(topic):
    normalized = "/" + topic.strip("/")
    return normalized.endswith(REAL_MAVROS_TOPIC_SUFFIX)


def _state_allows_nonflight_output(state):
    return bool(
        state is not None
        and state.connected
        and not state.armed
        and state.mode != "OFFBOARD"
    )


def _state_allows_real_output(state, allow_armed_offboard_output=False):
    if state is None or not state.connected:
        return False
    if allow_armed_offboard_output:
        return True
    return not state.armed and state.mode != "OFFBOARD"


class PositionCommandAdapter:
    def __init__(self):
        self.input_topic = rospy.get_param("~input_topic", DEFAULT_INPUT_TOPIC)
        self.output_topic = rospy.get_param("~output_topic", DEFAULT_OUTPUT_TOPIC)
        self.state_topic = rospy.get_param("~state_topic", DEFAULT_STATE_TOPIC)
        self.allow_real_mavros_output = bool(
            rospy.get_param("~allow_real_mavros_output", False)
        )
        self.allow_armed_offboard_output = bool(
            rospy.get_param("~allow_armed_offboard_output", False)
        )
        self.real_mavros_output = _is_real_mavros_output(self.output_topic)
        self.state = None
        self.publisher = None

        if self.real_mavros_output and not self.allow_real_mavros_output:
            raise RuntimeError(
                "real MAVROS output requires allow_real_mavros_output=true"
            )
        if self.allow_armed_offboard_output and not self.real_mavros_output:
            raise RuntimeError(
                "allow_armed_offboard_output is valid only for real MAVROS output"
            )

        if self.real_mavros_output:
            foreign_publishers = self._foreign_output_publishers()
            if foreign_publishers:
                raise RuntimeError(
                    "real MAVROS output already has publishers: %s"
                    % foreign_publishers
                )
            self.state_subscriber = rospy.Subscriber(
                self.state_topic, State, self._state_callback, queue_size=10
            )
        else:
            self.state_subscriber = None

        self.publisher = rospy.Publisher(
            self.output_topic, PositionTarget, queue_size=100
        )
        self.subscriber = rospy.Subscriber(
            self.input_topic,
            PositionCommand,
            self._command_callback,
            queue_size=100,
        )
        self.safety_timer = rospy.Timer(
            rospy.Duration(0.1), self._safety_monitor_callback
        )
        rospy.loginfo(
            "EGO PositionCommand adapter: %s -> %s "
            "(real_mavros=%s, flight_output=%s)",
            self.input_topic,
            self.output_topic,
            self.real_mavros_output,
            self.allow_armed_offboard_output,
        )

    def _foreign_output_publishers(self):
        master = rosgraph.Master(rospy.get_name())
        publishers, _, _ = master.getSystemState()
        nodes = dict(publishers).get(self.output_topic, [])
        return sorted(node for node in nodes if node != rospy.get_name())

    def _state_callback(self, state):
        self.state = state

    def _stop_for_safety(self, reason):
        rospy.logerr("Stopping EGO PositionCommand adapter: %s", reason)
        if self.publisher is not None:
            self.publisher.unregister()
            self.publisher = None
        rospy.signal_shutdown(reason)

    def _safety_monitor_callback(self, _event):
        if not self.real_mavros_output or self.publisher is None:
            return
        foreign_publishers = self._foreign_output_publishers()
        if foreign_publishers:
            self._stop_for_safety(
                "competing MAVROS publisher appeared: %s" % foreign_publishers
            )
            return
        if self.state is not None and not _state_allows_real_output(
            self.state, self.allow_armed_offboard_output
        ):
            self._stop_for_safety(
                "MAVROS state violates the selected output safety mode"
            )

    def _command_callback(self, command):
        if self.publisher is None:
            return
        if self.real_mavros_output and not _state_allows_real_output(
            self.state, self.allow_armed_offboard_output
        ):
            rospy.logwarn_throttle(
                1.0,
                "Waiting for MAVROS state allowed by the selected output mode",
            )
            return
        try:
            target = position_command_to_position_target(command)
        except (TypeError, InvalidPositionCommand) as error:
            rospy.logwarn_throttle(1.0, "Rejected EGO PositionCommand: %s", error)
            return
        if not math.isfinite(command.yaw_dot):
            rospy.logwarn_throttle(
                5.0,
                "EGO PositionCommand yaw_dot is not finite; publishing with "
                "IGNORE_YAW_RATE instead of stalling the setpoint stream",
            )
        self.publisher.publish(target)


def main():
    rospy.init_node("ego_position_command_to_mavros")
    PositionCommandAdapter()
    rospy.spin()


if __name__ == "__main__":
    main()
