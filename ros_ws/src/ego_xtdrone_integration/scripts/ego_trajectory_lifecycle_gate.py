#!/usr/bin/env python3
"""Own and bound one EGO trajectory's publication into XTDrone.

The upstream traj_server remains unchanged and publishes only to private raw
topics.  This node acquires the same per-UAV advisory lock as Hardened Agent
motion tools, rejects competing ROS control publishers, and forwards commands
only while explicitly enabled.  Dry runs release control on completion.  Real
flights hold the completion pose until an explicit cancellation releases it.
"""

import copy
import fcntl
import json
import math
import os
import threading
import time
import uuid

import rosgraph
import rospy
from geometry_msgs.msg import Point, Pose, PoseStamped, TwistStamped
from mavros_msgs.msg import State
from quadrotor_msgs.msg import PositionCommand
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse
from traj_utils.msg import Bspline


class EgoTrajectoryLifecycleGate:
    def __init__(self):
        self.vehicle = rospy.get_param("~vehicle", "iris_0")
        self.goal_tolerance = float(rospy.get_param("~goal_tolerance", 0.2))
        self.stop_velocity = float(rospy.get_param("~stop_velocity", 0.05))
        self.stop_acceleration = float(rospy.get_param("~stop_acceleration", 0.1))
        self.planner_quiet_time = float(rospy.get_param("~planner_quiet_time", 1.25))
        self.hold_publish_duration = float(rospy.get_param("~hold_publish_duration", 0.5))
        self.local_velocity_timeout = float(rospy.get_param("~local_velocity_timeout", 0.5))
        self.preflight_hold_altitude = float(
            rospy.get_param("~preflight_hold_altitude", -1.0)
        )
        self.dry_run = bool(rospy.get_param("~dry_run", False))
        # Hospital multi-waypoint missions may accept a new checked goal while
        # retaining the same OFFBOARD owner and streaming a current-pose hold.
        # The validated Phase6 single-goal behavior remains the default.
        self.allow_rearm_from_completed_holding = bool(
            rospy.get_param("~allow_rearm_from_completed_holding", False)
        )
        self.raw_pose_topic = rospy.get_param(
            "~raw_pose_topic", "/ego_lifecycle/%s/raw/cmd_pose_enu" % self.vehicle
        )
        self.raw_position_command_topic = rospy.get_param(
            "~raw_position_command_topic",
            "/ego_lifecycle/%s/raw/planning/pos_cmd" % self.vehicle,
        )
        self.output_pose_topic = rospy.get_param(
            "~output_pose_topic", "/xtdrone/%s/cmd_pose_enu" % self.vehicle
        )
        self.output_position_command_topic = rospy.get_param(
            "~output_position_command_topic",
            "/xtdrone/%s/planning/pos_cmd" % self.vehicle,
        )
        self.bspline_topic = rospy.get_param(
            "~bspline_topic", "/xtdrone/%s/planning/bspline" % self.vehicle
        )
        self.goal_topic = rospy.get_param("~goal_topic", "/move_base_simple/goal")
        self.local_pose_topic = rospy.get_param(
            "~local_pose_topic", "/%s/mavros/local_position/pose" % self.vehicle
        )
        self.local_velocity_topic = rospy.get_param(
            "~local_velocity_topic",
            "/%s/mavros/local_position/velocity_local" % self.vehicle,
        )
        self.state_topic = rospy.get_param(
            "~state_topic", "/%s/mavros/state" % self.vehicle
        )

        self._mutex = threading.RLock()
        self._enabled = False
        self._active = False
        self._lock_handle = None
        self._operation_id = None
        self._pose_publisher = None
        self._position_command_publisher = None
        self._goal = None
        self._local_pose = None
        self._local_velocity = None
        self._last_local_velocity_wall = None
        self._mavros_state = None
        self._trajectory_id = None
        self._trajectory_end = None
        self._last_bspline_wall = None
        self._last_raw_position_command = None
        self._last_raw_pose = None
        self._preflight_hold_position = None
        self._completed_holding = False
        self._post_completion_hold_position = None
        self._post_completion_hold_yaw = None
        self._post_completion_hold_orientation = None

        prefix = "/xtdrone/%s" % self.vehicle
        self._protected_topics = [
            self.output_pose_topic,
            self.output_position_command_topic,
            prefix + "/cmd_pose_flu",
            prefix + "/cmd_vel_enu",
            prefix + "/cmd_vel_flu",
            prefix + "/cmd_accel_enu",
            prefix + "/cmd_accel_flu",
            prefix + "/cmd",
        ]

        self._status_publisher = rospy.Publisher("~status", String, queue_size=10, latch=True)
        rospy.Subscriber(self.goal_topic, PoseStamped, self._goal_callback, queue_size=5)
        rospy.Subscriber(self.bspline_topic, Bspline, self._bspline_callback, queue_size=20)
        rospy.Subscriber(self.raw_pose_topic, Pose, self._raw_pose_callback, queue_size=100)
        rospy.Subscriber(
            self.raw_position_command_topic,
            PositionCommand,
            self._raw_position_command_callback,
            queue_size=100,
        )
        rospy.Subscriber(
            self.local_pose_topic,
            PoseStamped,
            self._local_pose_callback,
            queue_size=10,
        )
        rospy.Subscriber(
            self.local_velocity_topic,
            TwistStamped,
            self._local_velocity_callback,
            queue_size=10,
        )
        rospy.Subscriber(self.state_topic, State, self._state_callback, queue_size=10)
        rospy.Service("~enable", Trigger, self._enable_callback)
        rospy.Service("~cancel", Trigger, self._cancel_callback)
        rospy.Timer(rospy.Duration(0.05), self._monitor_callback)
        rospy.on_shutdown(self._shutdown)
        self._publish_status("DISABLED", "not_enabled")

    @staticmethod
    def _vector_norm(vector):
        return math.sqrt(vector.x * vector.x + vector.y * vector.y + vector.z * vector.z)

    @staticmethod
    def _position_error(first, second):
        return math.sqrt(
            (first.x - second.x) ** 2
            + (first.y - second.y) ** 2
            + (first.z - second.z) ** 2
        )

    @staticmethod
    def _yaw_from_orientation(orientation):
        siny_cosp = 2.0 * (
            orientation.w * orientation.z + orientation.x * orientation.y
        )
        cosy_cosp = 1.0 - 2.0 * (
            orientation.y * orientation.y + orientation.z * orientation.z
        )
        return math.atan2(siny_cosp, cosy_cosp)

    def _current_hold_position_command(self, target_position=None, target_yaw=None):
        if self._local_pose is None:
            return None
        command = PositionCommand()
        command.header.stamp = rospy.Time.now()
        command.header.frame_id = "world"
        command.position = (
            target_position if target_position is not None else self._local_pose.position
        )
        command.yaw = (
            self._yaw_from_orientation(self._local_pose.orientation)
            if target_yaw is None
            else target_yaw
        )
        command.yaw_dot = 0.0
        return command

    def _publish_current_hold_once(
        self, target_position=None, target_yaw=None, target_orientation=None
    ):
        if self._local_pose is None:
            return False
        position = target_position if target_position is not None else self._local_pose.position
        published = False
        if self._pose_publisher is not None:
            hold_pose = Pose()
            hold_pose.position = position
            hold_pose.orientation = (
                self._local_pose.orientation
                if target_orientation is None
                else target_orientation
            )
            self._pose_publisher.publish(hold_pose)
            published = True
        if self._position_command_publisher is not None:
            self._position_command_publisher.publish(
                self._current_hold_position_command(target_position, target_yaw)
            )
            published = True
        return published

    def _publish_status(self, state, reason, **evidence):
        payload = {
            "state": state,
            "reason": reason,
            "vehicle": self.vehicle,
            "operation_id": self._operation_id,
            "trajectory_id": self._trajectory_id,
            "dry_run": self.dry_run,
            "stamp": rospy.Time.now().to_sec(),
        }
        payload.update(evidence)
        serialized = json.dumps(payload, sort_keys=True)
        self._status_publisher.publish(String(data=serialized))
        rospy.loginfo("EGO lifecycle status: %s", serialized)

    def _control_publishers(self):
        master = rosgraph.Master(rospy.get_name())
        publishers, _, _ = master.getSystemState()
        by_topic = dict(publishers)
        foreign = {}
        own_name = rospy.get_name()
        for topic in self._protected_topics:
            nodes = [node for node in by_topic.get(topic, []) if node != own_name]
            if nodes:
                foreign[topic] = sorted(nodes)
        return foreign

    def _acquire_lock(self):
        runtime_root = "/tmp/agent_master_motion_v1"
        os.makedirs(runtime_root, mode=0o700, exist_ok=True)
        lock_path = os.path.join(runtime_root, "%s.lock" % self.vehicle)
        handle = open(lock_path, "a+", encoding="ascii")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return False
        self._lock_handle = handle
        return True

    def _release_lock(self):
        if self._lock_handle is not None:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    def _create_control_publishers(self):
        self._pose_publisher = rospy.Publisher(self.output_pose_topic, Pose, queue_size=10)
        self._position_command_publisher = rospy.Publisher(
            self.output_position_command_topic, PositionCommand, queue_size=10
        )

    def _release_control_publishers(self):
        if self._pose_publisher is not None:
            self._pose_publisher.unregister()
            self._pose_publisher = None
        if self._position_command_publisher is not None:
            self._position_command_publisher.unregister()
            self._position_command_publisher = None

    def _reset_operation(self):
        self._active = False
        self._goal = None
        self._trajectory_id = None
        self._trajectory_end = None
        self._last_bspline_wall = None
        self._last_raw_position_command = None
        self._last_raw_pose = None
        self._preflight_hold_position = None
        self._completed_holding = False
        self._post_completion_hold_position = None
        self._post_completion_hold_yaw = None
        self._post_completion_hold_orientation = None

    def _enable_callback(self, _request):
        with self._mutex:
            if self._enabled:
                return TriggerResponse(success=False, message="EGO lifecycle already enabled")
            if (
                self._local_pose is None
                or self._mavros_state is None
                or not self._mavros_state.connected
            ):
                return TriggerResponse(success=False, message="MAVROS state/local pose not ready")
            foreign = self._control_publishers()
            if foreign:
                self._publish_status("REJECTED", "foreign_control_publisher", publishers=foreign)
                return TriggerResponse(success=False, message="foreign control publisher exists")
            if not self._acquire_lock():
                self._publish_status("REJECTED", "same_uav_motion_lock_busy")
                return TriggerResponse(success=False, message="same-UAV motion lock busy")
            self._reset_operation()
            if self.preflight_hold_altitude >= 0.0:
                self._preflight_hold_position = Point(
                    x=self._local_pose.position.x,
                    y=self._local_pose.position.y,
                    z=self.preflight_hold_altitude,
                )
            self._operation_id = "ego-%s-%s" % (self.vehicle, uuid.uuid4().hex)
            self._enabled = True
            self._create_control_publishers()
            evidence = {}
            if self._preflight_hold_position is not None:
                evidence["preflight_hold"] = [
                    self._preflight_hold_position.x,
                    self._preflight_hold_position.y,
                    self._preflight_hold_position.z,
                ]
            self._publish_status("ENABLED", "control_ownership_acquired", **evidence)
            return TriggerResponse(success=True, message=self._operation_id)

    def _goal_callback(self, message):
        with self._mutex:
            if not self._enabled:
                return
            goal = message.pose.position
            goal_coordinates = [goal.x, goal.y, goal.z]
            if self._completed_holding:
                if self.allow_rearm_from_completed_holding and self._local_pose is not None:
                    self._completed_holding = False
                    self._active = False
                    self._trajectory_id = None
                    self._trajectory_end = None
                    self._last_bspline_wall = None
                    self._last_raw_position_command = None
                    self._preflight_hold_position = copy.deepcopy(self._local_pose.position)
                    self._post_completion_hold_position = None
                    self._post_completion_hold_yaw = None
                    self._post_completion_hold_orientation = None
                else:
                    rospy.logwarn(
                        "EGO lifecycle rejected goal %s while COMPLETED_HOLDING; "
                        "cancel, enable, and publish the goal again",
                        goal_coordinates,
                    )
                    self._publish_status(
                        "COMPLETED_HOLDING",
                        "new_goal_rejected_reenable_required",
                        rejected_goal=goal_coordinates,
                        hold_position=self._post_completion_hold_coordinates(),
                        hold_yaw=self._post_completion_hold_yaw,
                    )
                    return
            self._goal = copy.deepcopy(goal)
            self._publish_status(
                "WAITING_FOR_TRAJECTORY",
                "goal_received",
                goal=goal_coordinates,
            )

    def _bspline_callback(self, message):
        with self._mutex:
            if not self._enabled:
                return
            if self._completed_holding:
                rospy.logwarn_throttle(
                    1.0,
                    "Ignoring EGO trajectory while lifecycle is COMPLETED_HOLDING",
                )
                return
            if self._goal is None:
                rospy.logwarn_throttle(
                    1.0,
                    "Ignoring EGO trajectory until a goal is received after enable",
                )
                return
            knots = list(message.knots)
            order = int(message.order)
            if len(knots) <= 2 * order:
                self._terminate("FAILED", "invalid_bspline_knots", hold=True)
                return
            duration = knots[len(knots) - order - 1] - knots[order]
            if not math.isfinite(duration) or duration <= 0.0:
                self._terminate("FAILED", "invalid_bspline_duration", hold=True)
                return
            self._trajectory_id = int(message.traj_id)
            self._trajectory_end = message.start_time + rospy.Duration(duration)
            self._last_bspline_wall = time.monotonic()
            self._active = True
            self._publish_status(
                "ACTIVE", "trajectory_received", trajectory_duration=duration
            )

    def _raw_pose_callback(self, message):
        with self._mutex:
            self._last_raw_pose = message
            if self._enabled and self._active and self._pose_publisher is not None:
                self._pose_publisher.publish(message)

    def _raw_position_command_callback(self, message):
        with self._mutex:
            self._last_raw_position_command = message
            if (
                self._enabled
                and self._active
                and self._position_command_publisher is not None
            ):
                self._position_command_publisher.publish(message)

    def _local_pose_callback(self, message):
        with self._mutex:
            self._local_pose = message.pose

    def _local_velocity_callback(self, message):
        with self._mutex:
            self._local_velocity = message.twist.linear
            self._last_local_velocity_wall = time.monotonic()

    def _state_callback(self, message):
        with self._mutex:
            self._mavros_state = message

    def _completion_evidence(self):
        if (
            not self._enabled
            or not self._active
            or self._goal is None
            or self._trajectory_end is None
            or self._last_bspline_wall is None
            or self._last_raw_position_command is None
            or self._local_pose is None
        ):
            return None
        command = self._last_raw_position_command
        command_goal_error = self._position_error(command.position, self._goal)
        vehicle_goal_error = self._position_error(self._local_pose.position, self._goal)
        goal_error = command_goal_error if self.dry_run else vehicle_goal_error
        vehicle_velocity_fresh = (
            self._local_velocity is not None
            and self._last_local_velocity_wall is not None
            and time.monotonic() - self._last_local_velocity_wall
            <= self.local_velocity_timeout
        )
        vehicle_velocity = (
            self._vector_norm(self._local_velocity)
            if vehicle_velocity_fresh
            else None
        )
        return {
            "time_ended": rospy.Time.now() >= self._trajectory_end,
            "goal_error": goal_error,
            "goal_reached": goal_error <= self.goal_tolerance,
            "command_goal_error": command_goal_error,
            "vehicle_goal_error": vehicle_goal_error,
            "planner_quiet": time.monotonic() - self._last_bspline_wall >= self.planner_quiet_time,
            "velocity": self._vector_norm(command.velocity),
            "acceleration": self._vector_norm(command.acceleration),
            "vehicle_velocity": vehicle_velocity,
            "vehicle_velocity_fresh": vehicle_velocity_fresh,
        }

    def _monitor_callback(self, _event):
        with self._mutex:
            if not self._enabled:
                return
            foreign = self._control_publishers()
            if foreign:
                self._terminate(
                    "FAILED", "foreign_control_publisher_appeared", hold=True, publishers=foreign
                )
                return
            if self._completed_holding:
                self._publish_current_hold_once(
                    self._post_completion_hold_position,
                    self._post_completion_hold_yaw,
                    self._post_completion_hold_orientation,
                )
                return
            # Before the first trajectory arrives, stream a hold at the current
            # MAVROS-local pose.  This gives PX4 a valid OFFBOARD setpoint
            # history without consuming the beginning of the planned path.
            if not self._active:
                self._publish_current_hold_once(self._preflight_hold_position)
            evidence = self._completion_evidence()
            if evidence is None:
                return
            stopped = (
                evidence["velocity"] <= self.stop_velocity
                and evidence["acceleration"] <= self.stop_acceleration
                and (
                    self.dry_run
                    or (
                        evidence["vehicle_velocity_fresh"]
                        and evidence["vehicle_velocity"] <= self.stop_velocity
                    )
                )
            )
            if (
                evidence["time_ended"]
                and evidence["goal_reached"]
                and evidence["planner_quiet"]
                and stopped
            ):
                if self.dry_run:
                    self._terminate(
                        "DRY_RUN_COMPLETED", "trajectory_output_goal_verified", **evidence
                    )
                else:
                    self._enter_completed_holding(
                        "trajectory_vehicle_goal_verified", **evidence
                    )

    def _post_completion_hold_coordinates(self):
        if self._post_completion_hold_position is None:
            return None
        return [
            self._post_completion_hold_position.x,
            self._post_completion_hold_position.y,
            self._post_completion_hold_position.z,
        ]

    def _enter_completed_holding(self, reason, **evidence):
        if not self._enabled or self._local_pose is None:
            return
        self._post_completion_hold_position = Point(
            x=self._local_pose.position.x,
            y=self._local_pose.position.y,
            z=self._local_pose.position.z,
        )
        self._post_completion_hold_yaw = self._yaw_from_orientation(
            self._local_pose.orientation
        )
        self._post_completion_hold_orientation = copy.deepcopy(
            self._local_pose.orientation
        )
        self._active = False
        self._completed_holding = True
        hold_sent = self._publish_current_hold_once(
            self._post_completion_hold_position,
            self._post_completion_hold_yaw,
            self._post_completion_hold_orientation,
        )
        evidence.update(
            hold_position=self._post_completion_hold_coordinates(),
            hold_yaw=self._post_completion_hold_yaw,
            hold_sent=hold_sent,
            control_released=False,
        )
        self._publish_status("COMPLETED_HOLDING", reason, **evidence)

    def _publish_current_hold(self):
        if self._local_pose is None or (
            self._pose_publisher is None
            and self._position_command_publisher is None
        ):
            return False
        deadline = time.monotonic() + self.hold_publish_duration
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            self._publish_current_hold_once()
            rate.sleep()
        return True

    def _terminate(self, state, reason, hold=False, **evidence):
        if not self._enabled:
            return
        hold_sent = self._publish_current_hold() if hold else False
        evidence["hold_sent"] = hold_sent
        self._active = False
        self._release_control_publishers()
        self._release_lock()
        self._enabled = False
        self._completed_holding = False
        evidence["control_released"] = True
        self._publish_status(state, reason, **evidence)

    def _cancel_callback(self, _request):
        with self._mutex:
            if not self._enabled:
                return TriggerResponse(success=False, message="EGO lifecycle is not enabled")
            was_completed_holding = self._completed_holding
            if (
                was_completed_holding
                and self._mavros_state is not None
                and self._mavros_state.armed
                and self._mavros_state.mode == "OFFBOARD"
            ):
                self._publish_status(
                    "COMPLETED_HOLDING",
                    "cancel_rejected_offboard_active",
                    hold_position=self._post_completion_hold_coordinates(),
                    hold_yaw=self._post_completion_hold_yaw,
                    control_released=False,
                )
                return TriggerResponse(
                    success=False,
                    message="switch PX4 out of OFFBOARD before cancelling completion hold",
                )
            self._terminate(
                "CANCELLED",
                "cancel_requested_control_released",
                hold=not was_completed_holding,
                was_completed_holding=was_completed_holding,
                hold_position=self._post_completion_hold_coordinates(),
            )
            return TriggerResponse(success=True, message="cancelled_and_control_released")

    def _shutdown(self):
        with self._mutex:
            if self._enabled:
                self._terminate("CANCELLED", "ros_shutdown", hold=True)
            else:
                self._release_control_publishers()
                self._release_lock()


def main():
    rospy.init_node("ego_trajectory_lifecycle_gate")
    EgoTrajectoryLifecycleGate()
    rospy.spin()


if __name__ == "__main__":
    main()
