#!/usr/bin/env python3
"""Run the explicitly enabled Phase-6 hover-then-horizontal flight test."""

import json
import math
import sys
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import ExtendedState, State
from mavros_msgs.srv import CommandBool, SetMode
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from std_srvs.srv import Trigger


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise ValueError("cannot take the median of an empty sequence")
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def evaluate_ground_baseline(
    samples,
    min_samples,
    max_vertical_spread,
    max_horizontal_spread,
    ground_z_sanity,
):
    """Return the (x, y, z) medians of a stable on-ground local-pose window.

    MAVROS ENU local z on the ground is not exactly zero: the PX4 EKF origin
    typically sits a few decimeters off the true ground plane.  Every sample
    comes from a disarmed, landed vehicle, so any spread means the EKF output
    is not trustworthy enough to arm against, and a median far from zero means
    the absolute-z setpoints would command an unintended true altitude.
    """
    points = list(samples)
    if len(points) < min_samples:
        raise RuntimeError(
            "ground baseline collected %d samples, need at least %d"
            % (len(points), min_samples)
        )
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    zs = [point[2] for point in points]
    vertical_spread = max(zs) - min(zs)
    if vertical_spread > max_vertical_spread:
        raise RuntimeError(
            "local z not stable on ground: spread %.3f m over %d samples"
            % (vertical_spread, len(points))
        )
    horizontal_spread = max(max(xs) - min(xs), max(ys) - min(ys))
    if horizontal_spread > max_horizontal_spread:
        raise RuntimeError(
            "horizontal local position not stable on ground: spread %.3f m"
            % horizontal_spread
        )
    ground_z = _median(zs)
    if abs(ground_z) > ground_z_sanity:
        raise RuntimeError(
            "implausible ground local z %.3f m: EKF origin sanity bound %.3f m"
            % (ground_z, ground_z_sanity)
        )
    return (_median(xs), _median(ys), ground_z)


def takeoff_altitude_bounds(ground_z, takeoff_z, floor_margin=0.2, ceiling_margin=0.5):
    """Ground-relative takeoff altitude band in MAVROS ENU local z."""
    return (ground_z - floor_margin, ground_z + takeoff_z + ceiling_margin)


def mission_altitude_bounds(ground_z, floor=0.35, ceiling=1.65):
    """Ground-relative mission altitude band in MAVROS ENU local z."""
    return (ground_z + floor, ground_z + ceiling)


def mission_completed(lifecycle_state):
    """The gate reports real-flight completion as COMPLETED_HOLDING."""
    return lifecycle_state in ("COMPLETED", "COMPLETED_HOLDING")


def hover_stabilized(
    pose_z,
    takeoff_z,
    position_tolerance,
    horizontal_error,
    horizontal_tolerance,
    speed,
    speed_tolerance,
):
    """Setpoint-absolute hover check: PX4 regulates local z to takeoff_z."""
    return (
        abs(pose_z - takeoff_z) <= position_tolerance
        and horizontal_error <= horizontal_tolerance
        and speed <= speed_tolerance
    )


class HandoffLegSequence:
    """Track distinct handoff goals and require a fresh EGO lifecycle per leg."""

    def __init__(self, max_goals=1):
        if isinstance(max_goals, bool) or not isinstance(max_goals, int) or max_goals < 1:
            raise ValueError("max_handoff_goals must be a positive integer")
        self.max_goals = max_goals
        self.seen_goals = []
        self.pending = []
        self.lifecycle_revision = 0
        self.lifecycle_events = []
        self.current = None
        self.completed_count = 0
        self.authorization_baseline_revision = None
        self._lock = threading.RLock()

    def authorize_next(self):
        """Capture lifecycle history before allowing one new handoff goal."""
        with self._lock:
            if (self.current is not None or self.pending
                    or self.authorization_baseline_revision is not None):
                raise RuntimeError("previous handoff authorization is still in use")
            self.authorization_baseline_revision = self.lifecycle_revision
            return self.authorization_baseline_revision

    def enqueue(self, goal):
        point = tuple(float(value) for value in goal)
        if len(point) != 3 or not all(math.isfinite(value) for value in point):
            return "invalid"
        with self._lock:
            if any(math.dist(point, previous) <= 1e-6 for previous in self.seen_goals):
                return "duplicate"
            if len(self.seen_goals) >= self.max_goals:
                return "limit"
            if self.authorization_baseline_revision is None:
                return "unauthorized"
            self.pending.append({"goal": point,
                                 "baseline_revision": self.authorization_baseline_revision})
            self.seen_goals.append(point)
            self.authorization_baseline_revision = None
            return "queued"

    def observe_lifecycle(self, state):
        with self._lock:
            self.lifecycle_revision += 1
            self.lifecycle_events.append((self.lifecycle_revision, state))
            self._advance_current()

    def begin_next(self):
        with self._lock:
            if self.current is not None:
                raise RuntimeError("previous handoff leg is not finished")
            if not self.pending:
                return None
            item = self.pending.pop(0)
            self.current = {
                **item,
                "cursor_revision": item["baseline_revision"],
                "phase": "WAIT_NEW_GOAL_ACCEPTANCE",
            }
            self._advance_current()
            return self.current["goal"]

    def _advance_current(self):
        if self.current is None:
            return
        for revision, state in self.lifecycle_events:
            if revision <= self.current["cursor_revision"]:
                continue
            self.current["cursor_revision"] = revision
            phase = self.current["phase"]
            if phase == "WAIT_NEW_GOAL_ACCEPTANCE" and state == "WAITING_FOR_TRAJECTORY":
                self.current["phase"] = "WAIT_ACTIVE"
            elif phase == "WAIT_ACTIVE" and state == "ACTIVE":
                self.current["phase"] = "WAIT_COMPLETION"
            elif phase == "WAIT_COMPLETION" and mission_completed(state):
                self.current["phase"] = "COMPLETED"

    @property
    def current_completed(self):
        with self._lock:
            return self.current is not None and self.current["phase"] == "COMPLETED"

    def finish_current(self):
        with self._lock:
            if not self.current_completed:
                raise RuntimeError("handoff leg has not completed a fresh EGO trajectory")
            self.current = None
            self.completed_count += 1

    @property
    def should_land(self):
        return self.completed_count >= self.max_goals


class Phase6Supervisor:
    def __init__(self):
        self.takeoff_z = float(rospy.get_param("~takeoff_z", 1.0))
        self.hover_frame = rospy.get_param("~hover_frame", "local")
        self.goal_source = rospy.get_param("~goal_source", "fixed")
        if self.hover_frame not in ("local", "world"):
            raise ValueError("hover_frame must be local or world")
        if self.goal_source not in ("fixed", "handoff"):
            raise ValueError("goal_source must be fixed or handoff")
        max_handoff_goals = rospy.get_param("~max_handoff_goals", 1)
        if isinstance(max_handoff_goals, bool) or not isinstance(max_handoff_goals, int):
            raise ValueError("max_handoff_goals must be a positive integer")
        self.max_handoff_goals = max_handoff_goals
        self.handoff_legs = HandoffLegSequence(max_handoff_goals)
        self.goal = (
            float(rospy.get_param("~goal_x", 1.5)),
            float(rospy.get_param("~goal_y", 0.0)),
            float(rospy.get_param("~goal_z", self.takeoff_z)),
        )
        self.handoff_timeout = float(rospy.get_param("~handoff_timeout", 10.0))
        self.world_bounds = (
            float(rospy.get_param("~world_min_x", 3.70)),
            float(rospy.get_param("~world_max_x", 5.20)),
            float(rospy.get_param("~world_min_y", -3.30)),
            float(rospy.get_param("~world_max_y", -2.60)),
        )
        self.prestream_seconds = float(rospy.get_param("~prestream_seconds", 1.5))
        self.hover_position_tolerance = float(
            rospy.get_param("~hover_position_tolerance", 0.12)
        )
        self.hover_speed_tolerance = float(
            rospy.get_param("~hover_speed_tolerance", 0.12)
        )
        self.hover_stable_seconds = float(rospy.get_param("~hover_stable_seconds", 2.0))
        self.takeoff_timeout = float(rospy.get_param("~takeoff_timeout", 45.0))
        self.mission_timeout = float(rospy.get_param("~mission_timeout", 90.0))
        self.result_path = rospy.get_param(
            "~result_path", "/tmp/phase6_low_risk_result.json"
        )
        self.ground_baseline_seconds = float(
            rospy.get_param("~ground_baseline_seconds", 2.0)
        )
        self.ground_baseline_timeout = float(
            rospy.get_param("~ground_baseline_timeout", 15.0)
        )
        self.ground_baseline_spread = float(
            rospy.get_param("~ground_baseline_spread", 0.05)
        )
        self.ground_baseline_horizontal_spread = float(
            rospy.get_param("~ground_baseline_horizontal_spread", 0.05)
        )
        self.ground_baseline_max_speed = float(
            rospy.get_param("~ground_baseline_max_speed", 0.15)
        )
        self.ground_z_sanity = float(rospy.get_param("~ground_z_sanity", 0.5))

        self.state = None
        self.extended = None
        self.pose = None
        self.world_pose = None
        self.world_velocity = None
        self.world_ground_z = None
        self.pose_updates = 0
        self.velocity = None
        self.lifecycle = None
        self.events = []
        self.start_xy = None
        self.ground_z = None
        self.enabled = False
        self.landing_requested = False
        self.accepting_handoff_goals = False
        self.route_complete = False
        self.first_waypoint_only = False
        if self.goal_source == "handoff":
            self.first_waypoint_only = (
                rospy.get_param("/hospital_astar_handoff/first_waypoint_only", False) is True
            )
            if self.first_waypoint_only and self.max_handoff_goals != 1:
                raise ValueError("first_waypoint_only requires max_handoff_goals=1")
            rospy.set_param("/hospital_astar/r2_authorized", False)
            rospy.Subscriber("/hospital_astar/waypoint_world", PoseStamped,
                             self._handoff_goal_callback)
            rospy.Subscriber("/hospital_astar/handoff_status", String,
                             self._handoff_status_callback)

        rospy.Subscriber("/iris_0/mavros/state", State, self._state_callback)
        rospy.Subscriber(
            "/iris_0/mavros/extended_state", ExtendedState, self._extended_callback
        )
        rospy.Subscriber(
            "/iris_0/mavros/local_position/pose", PoseStamped, self._pose_callback
        )
        rospy.Subscriber(
            "/iris_0/mavros/local_position/velocity_local",
            TwistStamped,
            self._velocity_callback,
        )
        if self.hover_frame == "world":
            rospy.Subscriber("/iris_0/odometry", Odometry, self._world_odom_callback)
        rospy.Subscriber(
            "/iris_0_ego_lifecycle_gate/status", String, self._lifecycle_callback
        )

        rospy.wait_for_service("/iris_0_ego_lifecycle_gate/enable", timeout=20.0)
        rospy.wait_for_service("/iris_0_ego_lifecycle_gate/cancel", timeout=20.0)
        rospy.wait_for_service("/iris_0/mavros/set_mode", timeout=20.0)
        rospy.wait_for_service("/iris_0/mavros/cmd/arming", timeout=20.0)
        self.enable = rospy.ServiceProxy("/iris_0_ego_lifecycle_gate/enable", Trigger)
        self.cancel = rospy.ServiceProxy("/iris_0_ego_lifecycle_gate/cancel", Trigger)
        self.set_mode = rospy.ServiceProxy("/iris_0/mavros/set_mode", SetMode)
        self.arm = rospy.ServiceProxy("/iris_0/mavros/cmd/arming", CommandBool)
        self.goal_publisher = (rospy.Publisher(
            "/move_base_simple/goal", PoseStamped, queue_size=1, latch=True
        ) if self.goal_source == "fixed" else None)

    def _event(self, name, **data):
        payload = {"event": name, "wall_time": time.time(), "ros_time": rospy.Time.now().to_sec()}
        payload.update(data)
        self.events.append(payload)
        rospy.loginfo("Phase 6: %s %s", name, data)

    def _state_callback(self, message):
        self.state = message

    def _extended_callback(self, message):
        self.extended = message

    def _pose_callback(self, message):
        self.pose = message.pose.position
        self.pose_updates += 1

    def _velocity_callback(self, message):
        self.velocity = message.twist.linear

    def _world_odom_callback(self, message):
        if message.header.frame_id == "world":
            self.world_pose = message.pose.pose.position
            self.world_velocity = message.twist.twist.linear

    def _lifecycle_callback(self, message):
        try:
            self.lifecycle = json.loads(message.data)
        except ValueError:
            self.lifecycle = {"state": "INVALID", "raw": message.data}
        self.handoff_legs.observe_lifecycle(self.lifecycle.get("state"))
        self._event("LIFECYCLE", payload=self.lifecycle)

    def _handoff_goal_callback(self, message):
        if not self.accepting_handoff_goals or message.header.frame_id != "world":
            return
        age = (rospy.Time.now() - message.header.stamp).to_sec()
        point = message.pose.position
        if age < -0.1 or age > 0.5 or not all(math.isfinite(value) for value in
                                               (point.x, point.y, point.z)):
            return
        outcome = self.handoff_legs.enqueue((point.x, point.y, point.z))
        if outcome == "queued":
            # Pause WaypointManager advancement until this leg is completed.
            rospy.set_param("/hospital_astar/r2_authorized", False)
        elif outcome == "duplicate":
            rospy.loginfo("Ignoring duplicate hospital handoff goal %s",
                          (point.x, point.y, point.z))
        elif outcome == "limit":
            rospy.logwarn("Ignoring hospital handoff goal beyond max_handoff_goals")
        elif outcome == "unauthorized":
            rospy.logwarn("Ignoring hospital handoff goal without an unused authorization")

    def _authorize_handoff(self, event, **details):
        baseline = self.handoff_legs.authorize_next()
        rospy.set_param("/hospital_astar/r2_authorized", True)
        self._event(event, baseline_revision=baseline, **details)

    def _handoff_status_callback(self, message):
        if (message.data == "waypoint: complete" and self.accepting_handoff_goals
                and self.handoff_legs.current is None
                and self.handoff_legs.completed_count > 0):
            self.route_complete = True

    def _speed(self):
        if self.velocity is None:
            return float("inf")
        return math.sqrt(
            self.velocity.x ** 2 + self.velocity.y ** 2 + self.velocity.z ** 2
        )

    def _flight_pose(self):
        return self.world_pose if self.hover_frame == "world" else self.pose

    def _flight_speed(self):
        if self.hover_frame != "world":
            return self._speed()
        if self.world_velocity is None:
            return float("inf")
        v = self.world_velocity
        return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    def _wait_until(self, predicate, timeout, description):
        deadline = time.monotonic() + timeout
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            if predicate():
                return True
            rate.sleep()
        raise RuntimeError("timeout waiting for %s" % description)

    def _request_mode(self, mode):
        response = self.set_mode(base_mode=0, custom_mode=mode)
        self._event("MODE_REQUEST", mode=mode, accepted=bool(response.mode_sent))
        if not response.mode_sent:
            raise RuntimeError("PX4 rejected mode %s" % mode)

    def _request_land(self, reason):
        if self.landing_requested:
            return
        self.landing_requested = True
        try:
            response = self.set_mode(base_mode=0, custom_mode="AUTO.LAND")
            accepted = bool(response.mode_sent)
        except rospy.ServiceException as error:
            accepted = False
            self._event("LAND_SERVICE_ERROR", error=str(error))
        self._event("AUTO_LAND_REQUEST", reason=reason, accepted=accepted)

    def _cancel(self, reason):
        if not self.enabled:
            return
        try:
            response = self.cancel()
            self._event("CANCEL_REQUEST", reason=reason, accepted=bool(response.success))
        except rospy.ServiceException as error:
            self._event("CANCEL_SERVICE_ERROR", reason=reason, error=str(error))
        self.enabled = False

    def _wait_for_landing(self, timeout=45.0):
        def landed():
            return (
                self.state is not None
                and self.extended is not None
                and not self.state.armed
                and self.extended.landed_state
                == ExtendedState.LANDED_STATE_ON_GROUND
            )

        self._wait_until(landed, timeout, "ON_GROUND and disarmed")

    def _establish_ground_baseline(self):
        min_samples = max(5, int(self.ground_baseline_seconds * 10.0))
        deadline = time.monotonic() + self.ground_baseline_timeout
        rate = rospy.Rate(20)
        samples = []
        window_start = None
        last_update = self.pose_updates
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            if self.pose_updates != last_update:
                last_update = self.pose_updates
                if self._speed() > self.ground_baseline_max_speed:
                    raise RuntimeError("vehicle moved during ground baseline")
                if window_start is None:
                    window_start = time.monotonic()
                samples.append((self.pose.x, self.pose.y, self.pose.z))
                if time.monotonic() - window_start >= self.ground_baseline_seconds:
                    baseline = evaluate_ground_baseline(
                        samples,
                        min_samples,
                        self.ground_baseline_spread,
                        self.ground_baseline_horizontal_spread,
                        self.ground_z_sanity,
                    )
                    self._event(
                        "GROUND_BASELINE",
                        ground_z=baseline[2],
                        sample_count=len(samples),
                        vertical_spread=(
                            max(point[2] for point in samples)
                            - min(point[2] for point in samples)
                        ),
                    )
                    return baseline
            rate.sleep()
        raise RuntimeError("timeout waiting for a stable ground baseline")

    def _write_result(self, result, reason):
        output = {
            "result": result,
            "reason": reason,
            "takeoff_z": self.takeoff_z,
            "ground_z": self.ground_z,
            "goal": self.goal,
            "final_armed": None if self.state is None else self.state.armed,
            "final_mode": None if self.state is None else self.state.mode,
            "final_landed_state": (
                None if self.extended is None else self.extended.landed_state
            ),
            "events": self.events,
        }
        with open(self.result_path, "w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, sort_keys=True)
        print(json.dumps(output, sort_keys=True))

    def run(self):
        self._wait_until(
            lambda: all(
                value is not None
                for value in (self.state, self.extended, self.pose, self.velocity)
            ),
            15.0,
            "MAVROS state",
        )
        if not self.state.connected:
            raise RuntimeError("MAVROS is not connected")
        if self.state.armed:
            raise RuntimeError("Phase 6 requires an initially disarmed vehicle")
        if self.extended.landed_state != ExtendedState.LANDED_STATE_ON_GROUND:
            raise RuntimeError("Phase 6 requires an initially landed vehicle")

        ground_x, ground_y, self.ground_z = self._establish_ground_baseline()
        if self.hover_frame == "world":
            self._wait_until(lambda: self.world_pose is not None and self.world_velocity is not None,
                             10.0, "world odometry")
            self.start_xy = (self.world_pose.x, self.world_pose.y)
            self.world_ground_z = self.world_pose.z
        else:
            self.start_xy = (ground_x, ground_y)
        response = self.enable()
        if not response.success:
            raise RuntimeError("lifecycle enable failed: %s" % response.message)
        self.enabled = True
        self._event("CONTROL_ENABLED", operation_id=response.message)

        rospy.sleep(self.prestream_seconds)
        self._request_mode("OFFBOARD")
        self._wait_until(
            lambda: self.state is not None and self.state.mode == "OFFBOARD",
            5.0,
            "OFFBOARD mode",
        )
        arm_response = self.arm(value=True)
        self._event("ARM_REQUEST", accepted=bool(arm_response.success))
        if not arm_response.success:
            raise RuntimeError("PX4 rejected arming")
        self._wait_until(lambda: self.state is not None and self.state.armed, 5.0, "armed")

        altitude_floor, altitude_ceiling = takeoff_altitude_bounds(
            self.world_ground_z if self.hover_frame == "world" else self.ground_z,
            self.takeoff_z,
        )
        stable_since = None
        deadline = time.monotonic() + self.takeoff_timeout
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            if self.state.mode != "OFFBOARD" or not self.state.armed:
                raise RuntimeError("OFFBOARD/armed state lost during takeoff")
            flight_pose = self._flight_pose()
            horizontal_error = math.hypot(
                flight_pose.x - self.start_xy[0], flight_pose.y - self.start_xy[1]
            )
            if flight_pose.z < altitude_floor or flight_pose.z > altitude_ceiling:
                raise RuntimeError("takeoff altitude safety bound exceeded")
            if horizontal_error > 0.35:
                raise RuntimeError("takeoff horizontal drift safety bound exceeded")
            if self._flight_speed() > 1.2:
                raise RuntimeError("takeoff speed safety bound exceeded")
            stable = hover_stabilized(
                flight_pose.z,
                self.takeoff_z,
                self.hover_position_tolerance,
                horizontal_error,
                0.25,
                self._flight_speed(),
                self.hover_speed_tolerance,
            )
            if stable:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= self.hover_stable_seconds:
                    break
            else:
                stable_since = None
            rate.sleep()
        else:
            raise RuntimeError("stable hover was not established")
        self._event(
            "STABLE_HOVER",
            position=[self._flight_pose().x, self._flight_pose().y, self._flight_pose().z],
            speed=self._flight_speed(),
        )

        if self.goal_source == "handoff":
            self.accepting_handoff_goals = True
            self._authorize_handoff("HANDOFF_AUTHORIZED")
            return self._run_handoff_goals()
        else:
            goal = PoseStamped()
            goal.header.stamp = rospy.Time.now()
            goal.header.frame_id = "world"
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = self.goal
            goal.pose.orientation.w = 1.0
            self.goal_publisher.publish(goal)
            self._event("GOAL_PUBLISHED", goal=self.goal)

        active_seen = False
        mission_floor, mission_ceiling = mission_altitude_bounds(
            self.world_ground_z if self.hover_frame == "world" else self.ground_z
        )
        deadline = time.monotonic() + self.mission_timeout
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            lifecycle_state = None if self.lifecycle is None else self.lifecycle.get("state")
            active_seen = active_seen or lifecycle_state == "ACTIVE"
            if mission_completed(lifecycle_state):
                if self.goal_source == "handoff":
                    rospy.set_param("/hospital_astar/r2_authorized", False)
                arrived_pose = self._flight_pose()
                self._event("ARRIVED", position=[arrived_pose.x, arrived_pose.y, arrived_pose.z],
                            goal_error=math.dist((arrived_pose.x, arrived_pose.y, arrived_pose.z), self.goal))
                self.enabled = False
                self._request_land("trajectory_completed")
                self._wait_for_landing()
                self._event("LANDED")
                self._write_result("PASS", "trajectory_completed_and_landed")
                return 0
            if lifecycle_state in ("FAILED", "CANCELLED", "REJECTED", "INVALID"):
                raise RuntimeError("lifecycle entered %s" % lifecycle_state)
            if self.state.mode != "OFFBOARD" or not self.state.armed:
                raise RuntimeError("OFFBOARD/armed state lost during trajectory")
            if self._flight_speed() > 1.5:
                raise RuntimeError("speed safety bound exceeded")
            flight_pose = self._flight_pose()
            if flight_pose.z < mission_floor or flight_pose.z > mission_ceiling:
                raise RuntimeError("altitude safety bound exceeded")
            if self.hover_frame == "world":
                min_x, max_x, min_y, max_y = self.world_bounds
                if not (min_x <= flight_pose.x <= max_x and min_y <= flight_pose.y <= max_y):
                    raise RuntimeError("world position safety bound exceeded")
            elif self.pose.x < -0.5 or self.pose.x > 2.25 or abs(self.pose.y) > 1.0:
                raise RuntimeError("position safety bound exceeded")
            rospy.sleep(0.05)
        raise RuntimeError(
            "trajectory timeout" if active_seen else "planner did not become active"
        )

    def _run_handoff_goals(self):
        mission_floor, mission_ceiling = mission_altitude_bounds(
            self.world_ground_z if self.hover_frame == "world" else self.ground_z
        )
        while not rospy.is_shutdown():
            completed = self.handoff_legs.completed_count
            if completed >= self.max_handoff_goals:
                self._wait_until(lambda: self.route_complete, self.handoff_timeout,
                                 "handoff route complete before max_handoff_goals exhausted")
            else:
                self._wait_until(
                    lambda: bool(self.handoff_legs.pending) or self.route_complete,
                    self.handoff_timeout, "A* waypoint %d or route complete" % (completed + 1))
            if self.route_complete:
                if (completed < 1 or self.handoff_legs.current is not None
                        or self.handoff_legs.pending):
                    raise RuntimeError("route complete without finished handoff legs")
                flight_pose = self._flight_pose()
                if flight_pose is None:
                    raise RuntimeError("route complete without world pose")
                final_error = math.dist((flight_pose.x, flight_pose.y, flight_pose.z), self.goal)
                if not math.isfinite(final_error) or final_error > 0.25:
                    raise RuntimeError("route complete but final handoff goal not reached")
                self._event("HANDOFF_ROUTE_COMPLETE", completed_handoff_goals=completed)
                self.accepting_handoff_goals = False
                rospy.set_param("/hospital_astar/r2_authorized", False)
                self._request_land("handoff_route_complete")
                self._wait_for_landing()
                self._event("LANDED")
                self._write_result("PASS", "handoff_route_completed_and_landed")
                return 0
            if completed >= self.max_handoff_goals:
                raise RuntimeError("max_handoff_goals exhausted without route complete")
            leg_index = completed + 1
            self.goal = self.handoff_legs.begin_next()
            self._event("HANDOFF_GOAL_RECEIVED", leg_index=leg_index, goal=self.goal)
            deadline = time.monotonic() + self.mission_timeout
            rate = rospy.Rate(20)
            while not rospy.is_shutdown() and time.monotonic() < deadline:
                if self.handoff_legs.current_completed:
                    flight_pose = self._flight_pose()
                    goal_error = math.dist(
                        (flight_pose.x, flight_pose.y, flight_pose.z), self.goal)
                    self._event("ARRIVED", leg_index=leg_index,
                                completed_handoff_goals=leg_index,
                                position=[flight_pose.x, flight_pose.y, flight_pose.z],
                                goal_error=goal_error)
                    self.handoff_legs.finish_current()
                    if self.first_waypoint_only:
                        self.accepting_handoff_goals = False
                        rospy.set_param("/hospital_astar/r2_authorized", False)
                        self._request_land("handoff_goals_completed")
                        self._wait_for_landing()
                        self._event("LANDED")
                        self._write_result("PASS", "handoff_goals_completed_and_landed")
                        return 0
                    # Only allow WaypointManager to advance after EGO has
                    # completed and held the previous leg.
                    self._authorize_handoff("HANDOFF_NEXT_GOAL_AUTHORIZED",
                                            completed_handoff_goals=leg_index)
                    break

                lifecycle_state = None if self.lifecycle is None else self.lifecycle.get("state")
                if lifecycle_state in ("FAILED", "CANCELLED", "REJECTED", "INVALID"):
                    raise RuntimeError("lifecycle entered %s" % lifecycle_state)
                if self.state.mode != "OFFBOARD" or not self.state.armed:
                    raise RuntimeError("OFFBOARD/armed state lost during handoff trajectory")
                if self._flight_speed() > 1.5:
                    raise RuntimeError("speed safety bound exceeded")
                flight_pose = self._flight_pose()
                if flight_pose.z < mission_floor or flight_pose.z > mission_ceiling:
                    raise RuntimeError("altitude safety bound exceeded")
                if self.hover_frame == "world":
                    min_x, max_x, min_y, max_y = self.world_bounds
                    if not (min_x <= flight_pose.x <= max_x and
                            min_y <= flight_pose.y <= max_y):
                        raise RuntimeError("world position safety bound exceeded")
                elif self.pose.x < -0.5 or self.pose.x > 2.25 or abs(self.pose.y) > 1.0:
                    raise RuntimeError("position safety bound exceeded")
                rate.sleep()
            else:
                phase = (None if self.handoff_legs.current is None
                         else self.handoff_legs.current["phase"])
                raise RuntimeError("handoff leg %d timeout in %s" % (leg_index, phase))
        raise RuntimeError("handoff route interrupted")

    def fail_safe(self, reason):
        self._event("FAIL_SAFE", reason=reason)
        if getattr(self, "goal_source", "fixed") == "handoff":
            self.accepting_handoff_goals = False
            rospy.set_param("/hospital_astar/r2_authorized", False)
        self._cancel(reason)
        if self.state is not None and self.state.armed:
            self._request_land(reason)
            try:
                self._wait_for_landing()
            except RuntimeError as error:
                self._event("LAND_TIMEOUT", error=str(error))
        self._write_result("FAIL", reason)


def main():
    rospy.init_node("phase6_low_risk_flight_supervisor")
    supervisor = Phase6Supervisor()
    try:
        return supervisor.run()
    except (RuntimeError, rospy.ROSException, rospy.ServiceException) as error:
        supervisor.fail_safe(str(error))
        return 2


if __name__ == "__main__":
    sys.exit(main())
