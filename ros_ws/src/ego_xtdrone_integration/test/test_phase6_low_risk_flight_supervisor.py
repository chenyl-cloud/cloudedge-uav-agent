#!/usr/bin/env python3
"""Offline tests for the Phase-6 supervisor ground-baseline altitude fix.

These tests never touch a ROS master, arming, OFFBOARD, or motion.  They
verify that the EKF local-z origin offsets observed on the ground
(-0.25 .. +0.10 m) no longer trip the takeoff altitude safety bound, that
genuine altitude anomalies are still rejected, that the hover convergence
target stays absolute (matching the setpoint semantics), and that the
fail-safe AUTO.LAND/disarm path is intact.
"""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from mavros_msgs.msg import State


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "phase6_low_risk_flight_supervisor.py"
)
SPEC = importlib.util.spec_from_file_location(
    "phase6_low_risk_flight_supervisor", MODULE_PATH
)
SUPERVISOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPERVISOR)

GROUND_Z_OFFSETS = (-0.25, -0.20, -0.12, 0.0, 0.10)
TAKEOFF_Z = 1.0
GOAL_Z = 1.0


def _stable_samples(ground_z, count=40):
    return [
        (0.01 * (index % 2), -0.01 * (index % 2), ground_z + 0.005 * ((index % 3) - 1))
        for index in range(count)
    ]


class GroundBaselineTest(unittest.TestCase):
    def test_stable_window_accepted_for_all_observed_ekf_offsets(self):
        for ground_z in GROUND_Z_OFFSETS:
            with self.subTest(ground_z=ground_z):
                median_x, median_y, baseline_z = SUPERVISOR.evaluate_ground_baseline(
                    _stable_samples(ground_z),
                    min_samples=20,
                    max_vertical_spread=0.05,
                    max_horizontal_spread=0.05,
                    ground_z_sanity=0.5,
                )
                self.assertAlmostEqual(baseline_z, ground_z, delta=0.01)
                self.assertAlmostEqual(median_x, 0.0, delta=0.02)
                self.assertAlmostEqual(median_y, 0.0, delta=0.02)

    def test_too_few_samples_rejected(self):
        with self.assertRaises(RuntimeError):
            SUPERVISOR.evaluate_ground_baseline(
                _stable_samples(-0.12, count=4),
                min_samples=20,
                max_vertical_spread=0.05,
                max_horizontal_spread=0.05,
                ground_z_sanity=0.5,
            )

    def test_unstable_vertical_window_rejected(self):
        drifting = [(0.0, 0.0, -0.15 + 0.01 * index) for index in range(40)]
        with self.assertRaises(RuntimeError):
            SUPERVISOR.evaluate_ground_baseline(
                drifting,
                min_samples=20,
                max_vertical_spread=0.05,
                max_horizontal_spread=0.05,
                ground_z_sanity=0.5,
            )

    def test_unstable_horizontal_window_rejected(self):
        drifting = [(0.01 * index, 0.0, -0.15) for index in range(40)]
        with self.assertRaises(RuntimeError):
            SUPERVISOR.evaluate_ground_baseline(
                drifting,
                min_samples=20,
                max_vertical_spread=0.05,
                max_horizontal_spread=0.05,
                ground_z_sanity=0.5,
            )

    def test_implausible_ekf_origin_rejected(self):
        with self.assertRaises(RuntimeError):
            SUPERVISOR.evaluate_ground_baseline(
                _stable_samples(-0.60),
                min_samples=20,
                max_vertical_spread=0.05,
                max_horizontal_spread=0.05,
                ground_z_sanity=0.5,
            )

    def test_median_of_empty_sequence_rejected(self):
        with self.assertRaises(ValueError):
            SUPERVISOR._median([])


class AltitudeBandTest(unittest.TestCase):
    def test_ground_level_pose_no_longer_trips_takeoff_band(self):
        for ground_z in GROUND_Z_OFFSETS:
            with self.subTest(ground_z=ground_z):
                floor, ceiling = SUPERVISOR.takeoff_altitude_bounds(
                    ground_z, TAKEOFF_Z
                )
                self.assertLess(floor, ground_z)
                self.assertGreater(ceiling, TAKEOFF_Z)
                self.assertLessEqual(floor, ground_z)
                self.assertLessEqual(ground_z, ceiling)
                self.assertLessEqual(TAKEOFF_Z, ceiling)

    def test_zero_offset_reproduces_legacy_band_exactly(self):
        floor, ceiling = SUPERVISOR.takeoff_altitude_bounds(0.0, TAKEOFF_Z)
        self.assertAlmostEqual(floor, -0.2)
        self.assertAlmostEqual(ceiling, 1.5)
        floor, ceiling = SUPERVISOR.mission_altitude_bounds(0.0)
        self.assertAlmostEqual(floor, 0.35)
        self.assertAlmostEqual(ceiling, 1.65)

    def test_legacy_absolute_check_would_have_tripped(self):
        # Documents the confirmed bug: with ground EKF z at/below -0.2 the old
        # absolute check fired (or had <= 0.05 m margin) while the vehicle sat
        # still on the ground.  The new baseline-relative floor restores the
        # intended 0.2 m margin below the measured ground level.
        for ground_z in (-0.25, -0.20):
            with self.subTest(ground_z=ground_z):
                legacy_margin = ground_z - (-0.2)
                self.assertLessEqual(legacy_margin, 0.0)
                floor, _ = SUPERVISOR.takeoff_altitude_bounds(ground_z, TAKEOFF_Z)
                self.assertAlmostEqual(ground_z - floor, 0.2)

    def test_true_altitude_anomalies_still_rejected(self):
        for ground_z in GROUND_Z_OFFSETS:
            with self.subTest(ground_z=ground_z):
                floor, ceiling = SUPERVISOR.takeoff_altitude_bounds(
                    ground_z, TAKEOFF_Z
                )
                # Sinking 0.21 m below the measured ground baseline.
                self.assertLess(ground_z - 0.21, floor)
                # Climbing 0.51 m above the takeoff target.
                self.assertGreater(ground_z + TAKEOFF_Z + 0.51, ceiling)
                mission_floor, mission_ceiling = SUPERVISOR.mission_altitude_bounds(
                    ground_z
                )
                # Dropping toward the ground mid-mission / flying away upward.
                self.assertLess(ground_z + 0.34, mission_floor)
                self.assertGreater(ground_z + 1.66, mission_ceiling)

    def test_nominal_mission_altitude_inside_band_for_all_offsets(self):
        for ground_z in GROUND_Z_OFFSETS:
            with self.subTest(ground_z=ground_z):
                floor, ceiling = SUPERVISOR.mission_altitude_bounds(ground_z)
                self.assertLessEqual(floor, GOAL_Z)
                self.assertLessEqual(GOAL_Z, ceiling)


class HoverConvergenceTest(unittest.TestCase):
    def test_convergence_target_stays_absolute_for_all_offsets(self):
        # The lifecycle gate streams a preflight hold at local z = takeoff_z,
        # so PX4 regulates the absolute EKF local z to takeoff_z.  The stable
        # hover check must therefore stay absolute in the same frame.
        for ground_z in GROUND_Z_OFFSETS:
            with self.subTest(ground_z=ground_z):
                self.assertTrue(
                    SUPERVISOR.hover_stabilized(
                        TAKEOFF_Z, TAKEOFF_Z, 0.12, 0.0, 0.25, 0.0, 0.12
                    )
                )

    def test_relative_one_meter_is_not_the_convergence_target(self):
        # A vehicle exactly 1.0 m above a -0.15 m ground baseline sits at
        # absolute local z = 0.85; the setpoint-driven target remains 1.0.
        self.assertFalse(
            SUPERVISOR.hover_stabilized(
                0.85, TAKEOFF_Z, 0.12, 0.0, 0.25, 0.0, 0.12
            )
        )

    def test_horizontal_and_speed_terms_still_gate_stability(self):
        self.assertFalse(
            SUPERVISOR.hover_stabilized(TAKEOFF_Z, TAKEOFF_Z, 0.12, 0.30, 0.25, 0.0, 0.12)
        )
        self.assertFalse(
            SUPERVISOR.hover_stabilized(TAKEOFF_Z, TAKEOFF_Z, 0.12, 0.0, 0.25, 0.20, 0.12)
        )


class MissionCompletionTest(unittest.TestCase):
    def test_real_flight_completion_state_recognized(self):
        # The lifecycle gate publishes COMPLETED_HOLDING after a real
        # (non-dry-run) trajectory finishes and holds the completion pose.
        self.assertTrue(SUPERVISOR.mission_completed("COMPLETED_HOLDING"))
        self.assertTrue(SUPERVISOR.mission_completed("COMPLETED"))

    def test_non_terminal_and_failure_states_not_completed(self):
        for state in (None, "ENABLED", "WAITING_FOR_TRAJECTORY", "ACTIVE",
                      "FAILED", "CANCELLED", "REJECTED", "INVALID",
                      "DRY_RUN_COMPLETED"):
            with self.subTest(state=state):
                self.assertFalse(SUPERVISOR.mission_completed(state))


class HandoffLegSequenceTest(unittest.TestCase):
    @staticmethod
    def _complete_leg(sequence, goal):
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("ACTIVE")
        sequence.observe_lifecycle("COMPLETED_HOLDING")

    def test_default_one_goal_preserves_r2_land_after_first_completion(self):
        sequence = SUPERVISOR.HandoffLegSequence()
        sequence.authorize_next()
        self.assertEqual(sequence.enqueue((1.0, 2.0, 1.0)), "queued")
        self.assertEqual(sequence.begin_next(), (1.0, 2.0, 1.0))
        self._complete_leg(sequence, (1.0, 2.0, 1.0))
        self.assertTrue(sequence.current_completed)
        sequence.finish_current()
        self.assertTrue(sequence.should_land)

    def test_launch_defaults_keep_r2_single_waypoint_mode(self):
        launch = (Path(__file__).resolve().parents[1] / "launch"
                  / "hospital_minimal_segmented_flight.launch")
        root = ET.parse(str(launch)).getroot()
        args = {node.attrib["name"]: node.attrib.get("default")
                for node in root.findall("arg")}
        self.assertEqual(args["first_waypoint_only"], "true")
        self.assertEqual(args["max_handoff_goals"], "1")
        lifecycle = root.find(".//node[@type='ego_trajectory_lifecycle_gate.py']")
        rearm = lifecycle.find("param[@name='allow_rearm_from_completed_holding']")
        self.assertIn("max_handoff_goals", rearm.attrib["value"])

    def test_three_legs_require_fresh_goal_acceptance_active_and_completion(self):
        sequence = SUPERVISOR.HandoffLegSequence(3)
        goals = ((1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0))

        sequence.authorize_next()
        self.assertEqual(sequence.enqueue(goals[0]), "queued")
        self.assertEqual(sequence.begin_next(), goals[0])
        self._complete_leg(sequence, goals[0])
        sequence.finish_current()
        self.assertFalse(sequence.should_land)

        sequence.authorize_next()
        self.assertEqual(sequence.enqueue(goals[1]), "queued")
        self.assertEqual(sequence.begin_next(), goals[1])
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertFalse(sequence.current_completed)
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertFalse(sequence.current_completed)
        sequence.observe_lifecycle("ACTIVE")
        self.assertFalse(sequence.current_completed)
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertTrue(sequence.current_completed)
        sequence.finish_current()
        self.assertFalse(sequence.should_land)

        sequence.authorize_next()
        self.assertEqual(sequence.enqueue(goals[2]), "queued")
        self.assertEqual(sequence.begin_next(), goals[2])
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertFalse(sequence.current_completed)
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("ACTIVE")
        self.assertFalse(sequence.current_completed)
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertTrue(sequence.current_completed)
        sequence.finish_current()
        self.assertTrue(sequence.should_land)
        self.assertEqual(sequence.completed_count, 3)

    def test_same_goal_is_not_counted_again(self):
        sequence = SUPERVISOR.HandoffLegSequence(3)
        goal = (1.0, 2.0, 1.0)
        sequence.authorize_next()
        self.assertEqual(sequence.enqueue(goal), "queued")
        self.assertEqual(sequence.enqueue((1.0 + 1e-7, 2.0, 1.0)), "duplicate")
        self.assertEqual(len(sequence.pending), 1)
        sequence.begin_next()
        self._complete_leg(sequence, goal)
        sequence.finish_current()
        self.assertEqual(sequence.enqueue(goal), "duplicate")
        self.assertEqual(sequence.completed_count, 1)
        self.assertFalse(sequence.should_land)

    def test_completion_cannot_be_recorded_before_active(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        sequence.authorize_next()
        sequence.enqueue((1.0, 2.0, 3.0))
        sequence.begin_next()
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("COMPLETED")
        self.assertFalse(sequence.current_completed)
        self.assertRaises(RuntimeError, sequence.finish_current)

    def test_authorized_normal_callback_order_completes(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        baseline = sequence.authorize_next()
        self.assertEqual(sequence.enqueue((4.05, -1.75, 1.0)), "queued")
        sequence.begin_next()
        self.assertEqual(sequence.current["baseline_revision"], baseline)
        self._complete_leg(sequence, sequence.current["goal"])
        self.assertTrue(sequence.current_completed)

    def test_lifecycle_before_goal_callback_replays_authorized_events(self):
        sequence = SUPERVISOR.HandoffLegSequence(7)
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        baseline = sequence.authorize_next()
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("ACTIVE")
        self.assertGreater(sequence.lifecycle_revision, baseline)
        self.assertEqual(sequence.enqueue((4.05, 2.75, 1.0)), "queued")
        sequence.begin_next()
        self.assertEqual(sequence.current["baseline_revision"], baseline)
        self.assertEqual(sequence.current["phase"], "WAIT_COMPLETION")
        sequence.observe_lifecycle("ACTIVE")
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertTrue(sequence.current_completed)

    def test_pre_authorization_lifecycle_events_are_stale(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        sequence.authorize_next()
        sequence.enqueue((4.05, -1.75, 1.0))
        sequence.begin_next()
        self._complete_leg(sequence, sequence.current["goal"])
        sequence.finish_current()
        self._complete_leg(sequence, None)  # Old WAITING/ACTIVE/completion before authorization.
        sequence.authorize_next()
        sequence.enqueue((4.05, -0.55, 1.0))
        sequence.begin_next()
        self.assertEqual(sequence.current["phase"], "WAIT_NEW_GOAL_ACCEPTANCE")
        sequence.observe_lifecycle("ACTIVE")
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        self.assertFalse(sequence.current_completed)
        self.assertEqual(sequence.current["phase"], "WAIT_NEW_GOAL_ACCEPTANCE")
        self._complete_leg(sequence, sequence.current["goal"])
        self.assertTrue(sequence.current_completed)

    def test_authorization_is_single_use_and_cannot_be_overwritten(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        first = (4.05, -1.75, 1.0)
        second = (4.05, -0.55, 1.0)
        self.assertEqual(sequence.enqueue(first), "unauthorized")
        baseline = sequence.authorize_next()
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        with self.assertRaises(RuntimeError):
            sequence.authorize_next()
        self.assertEqual(sequence.authorization_baseline_revision, baseline)
        self.assertEqual(sequence.enqueue(first), "queued")
        self.assertIsNone(sequence.authorization_baseline_revision)
        self.assertEqual(sequence.enqueue(second), "unauthorized")
        self.assertEqual(len(sequence.pending), 1)
        with self.assertRaises(RuntimeError):
            sequence.authorize_next()
        sequence.begin_next()
        with self.assertRaises(RuntimeError):
            sequence.authorize_next()
        sequence.observe_lifecycle("ACTIVE")
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        sequence.finish_current()
        self.assertEqual(sequence.enqueue(second), "unauthorized")
        sequence.authorize_next()
        self.assertEqual(sequence.enqueue(second), "queued")

    def test_duplicate_and_invalid_goal_do_not_consume_next_authorization(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        first = (4.05, -1.75, 1.0)
        sequence.authorize_next()
        sequence.enqueue(first)
        sequence.begin_next()
        self._complete_leg(sequence, first)
        sequence.finish_current()
        baseline = sequence.authorize_next()
        self.assertEqual(sequence.enqueue(first), "duplicate")
        self.assertEqual(sequence.enqueue((float("nan"), 0.0, 1.0)), "invalid")
        self.assertEqual(sequence.authorization_baseline_revision, baseline)
        self.assertEqual(sequence.enqueue((4.05, -0.55, 1.0)), "queued")
        self.assertEqual(sequence.pending[0]["baseline_revision"], baseline)

    def test_max_goals_and_finish_current_remain_fail_closed(self):
        sequence = SUPERVISOR.HandoffLegSequence(1)
        sequence.authorize_next()
        sequence.enqueue((4.05, -1.75, 1.0))
        sequence.begin_next()
        self._complete_leg(sequence, sequence.current["goal"])
        sequence.finish_current()
        with self.assertRaises(RuntimeError):
            sequence.finish_current()
        self.assertEqual(sequence.completed_count, 1)
        baseline = sequence.authorize_next()  # Permit the handoff's route-complete check.
        self.assertEqual(sequence.enqueue((4.05, -0.55, 1.0)), "limit")
        self.assertEqual(sequence.authorization_baseline_revision, baseline)
        self.assertEqual(sequence.pending, [])

    def test_six_legs_with_mixed_callback_order_all_complete(self):
        sequence = SUPERVISOR.HandoffLegSequence(6)
        goals = [(4.05, y, 1.0) for y in (-1.75, -0.55, 0.65, 1.85, 3.05, 3.95)]
        for index, goal in enumerate(goals):
            with self.subTest(leg=index + 1):
                self._complete_leg(sequence, None)
                baseline = sequence.authorize_next()
                if index % 2:
                    sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
                    sequence.observe_lifecycle("ACTIVE")
                    self.assertEqual(sequence.enqueue(goal), "queued")
                    sequence.begin_next()
                    self.assertEqual(sequence.current["phase"], "WAIT_COMPLETION")
                    sequence.observe_lifecycle("COMPLETED_HOLDING")
                else:
                    self.assertEqual(sequence.enqueue(goal), "queued")
                    sequence.begin_next()
                    self._complete_leg(sequence, goal)
                self.assertEqual(sequence.current["baseline_revision"], baseline)
                self.assertTrue(sequence.current_completed)
                sequence.finish_current()
                self.assertEqual(sequence.completed_count, index + 1)
        self.assertTrue(sequence.should_land)

    def test_concurrent_goal_callbacks_consume_baseline_once(self):
        sequence = SUPERVISOR.HandoffLegSequence(2)
        sequence.authorize_next()
        barrier = threading.Barrier(3)
        outcomes = []

        def enqueue(x):
            barrier.wait(timeout=2)
            outcomes.append(sequence.enqueue((x, 0.0, 1.0)))

        workers = [threading.Thread(target=enqueue, args=(x,)) for x in (1.0, 2.0)]
        for worker in workers:
            worker.start()
        barrier.wait(timeout=2)
        for worker in workers:
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
        self.assertCountEqual(outcomes, ["queued", "unauthorized"])
        self.assertEqual(len(sequence.pending), 1)


class _StubResponse:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def _bare_supervisor(armed, enabled):
    supervisor = object.__new__(SUPERVISOR.Phase6Supervisor)
    supervisor.events = []
    supervisor.enabled = enabled
    supervisor.landing_requested = False
    supervisor.takeoff_z = TAKEOFF_Z
    supervisor.ground_z = -0.15
    supervisor.goal = (1.5, 0.0, 1.0)
    supervisor.state = State()
    supervisor.state.armed = armed
    supervisor.state.mode = "OFFBOARD" if armed else "AUTO.LOITER"
    supervisor.extended = None
    handle, supervisor.result_path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    supervisor._event = lambda name, **data: supervisor.events.append(
        dict(event=name, **data)
    )
    supervisor.landing_waits = []
    supervisor._wait_for_landing = lambda timeout=45.0: supervisor.landing_waits.append(
        timeout
    )
    supervisor.cancel_calls = []
    supervisor.cancel = lambda: supervisor.cancel_calls.append(True) or _StubResponse(
        success=True
    )
    supervisor.mode_requests = []
    supervisor.set_mode = lambda base_mode=0, custom_mode="": (
        supervisor.mode_requests.append(custom_mode)
        or _StubResponse(mode_sent=True)
    )
    return supervisor


class HandoffRouteCompletionTest(unittest.TestCase):
    GOALS = [(4.05, y, 1.0) for y in (-2.05, -0.85, 0.35, 1.55, 2.75, 3.95)]

    def setUp(self):
        self.supervisor = _bare_supervisor(armed=True, enabled=True)
        self.addCleanup(os.unlink, self.supervisor.result_path)
        self.supervisor.goal_source = "handoff"
        self.supervisor.hover_frame = "world"
        self.supervisor.world_ground_z = -0.1
        self.supervisor.world_bounds = (3.7, 5.2, -3.3, 4.25)
        self.supervisor.world_pose = SimpleNamespace(x=4.05, y=-3.0, z=1.0)
        self.supervisor.lifecycle = None
        self.supervisor._flight_speed = lambda: 0.0
        self.supervisor.handoff_timeout = 1.0
        self.supervisor.mission_timeout = 10.0
        self.supervisor.accepting_handoff_goals = True
        self.supervisor.route_complete = False
        self.supervisor.first_waypoint_only = False
        self.supervisor.extended = SimpleNamespace(landed_state=1)
        self.supervisor._wait_for_landing = self._landed
        self.supervisor._wait_until = self._next_action
        self.actions = []
        self.complete_during_active = False
        self.lifecycle_before_goal_callback = False
        self.subscriber_status = SimpleNamespace(data="waypoint: complete")
        patchers = [mock.patch.object(SUPERVISOR.rospy, "Rate", return_value=self),
                    mock.patch.object(SUPERVISOR.rospy, "is_shutdown", return_value=False),
                    mock.patch.object(SUPERVISOR.rospy, "set_param")]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _configure(self, limit, goals, *, complete=True):
        self.supervisor.max_handoff_goals = limit
        self.supervisor.handoff_legs = SUPERVISOR.HandoffLegSequence(limit)
        self.actions = [("goal", goal) for goal in goals]
        self.actions.append(("complete", None) if complete else ("none", None))
        self.supervisor._authorize_handoff("HANDOFF_AUTHORIZED")

    def _next_action(self, predicate, _timeout, description):
        action, value = self.actions.pop(0)
        if action == "goal":
            leg = len(self.supervisor.handoff_legs.seen_goals) + 1
            if self.lifecycle_before_goal_callback and (leg % 2 == 0 or leg == 5):
                self.supervisor.handoff_legs.observe_lifecycle("WAITING_FOR_TRAJECTORY")
                self.supervisor.handoff_legs.observe_lifecycle("ACTIVE")
            self.assertEqual(self.supervisor.handoff_legs.enqueue(value), "queued")
        elif action == "complete":
            self.supervisor._handoff_status_callback(self.subscriber_status)
        if action == "none" or not predicate():
            raise RuntimeError("timeout waiting for %s" % description)
        return True

    def sleep(self):
        sequence = self.supervisor.handoff_legs
        if self.complete_during_active:
            self.supervisor._handoff_status_callback(self.subscriber_status)
            self.assertFalse(self.supervisor.route_complete)
            self.complete_during_active = False
        sequence.observe_lifecycle("WAITING_FOR_TRAJECTORY")
        sequence.observe_lifecycle("ACTIVE")
        sequence.observe_lifecycle("COMPLETED_HOLDING")
        goal = sequence.current["goal"]
        self.supervisor.world_pose = SimpleNamespace(x=goal[0], y=goal[1], z=goal[2])

    def _landed(self, timeout=45.0):
        self.supervisor.state.armed = False
        self.supervisor.state.mode = "AUTO.LAND"
        self.supervisor.extended.landed_state = 1

    def _result(self):
        with open(self.supervisor.result_path, encoding="utf-8") as handle:
            return json.load(handle)

    def test_planned_seven_actual_six_route_complete_lands(self):
        self._configure(7, self.GOALS)
        self.assertEqual(self.supervisor._run_handoff_goals(), 0)
        result = self._result()
        self.assertEqual(result["result"], "PASS")
        self.assertEqual(result["reason"], "handoff_route_completed_and_landed")
        self.assertFalse(result["final_armed"])
        self.assertEqual(result["final_landed_state"], 1)
        arrived = [event for event in result["events"] if event["event"] == "ARRIVED"]
        self.assertEqual(len(arrived), 6)
        complete = [event for event in result["events"]
                    if event["event"] == "HANDOFF_ROUTE_COMPLETE"]
        self.assertEqual(complete[0]["completed_handoff_goals"], 6)
        self.assertEqual(arrived[-1]["goal_error"], 0.0)
        self.assertIn("AUTO_LAND_REQUEST", [event["event"] for event in result["events"]])
        self.assertIn("LANDED", [event["event"] for event in result["events"]])

    def test_planned_seven_actual_seven_route_complete_lands(self):
        goals = self.GOALS[:-1] + [(4.05, 3.85, 1.0), self.GOALS[-1]]
        self._configure(7, goals)
        self.assertEqual(self.supervisor._run_handoff_goals(), 0)
        result = self._result()
        self.assertEqual(result["result"], "PASS")
        self.assertEqual([event["completed_handoff_goals"] for event in result["events"]
                          if event["event"] == "ARRIVED"], list(range(1, 8)))

    def test_first_goal_baseline_precedes_authorization_and_both_callbacks(self):
        self.supervisor.handoff_legs = SUPERVISOR.HandoffLegSequence(7)
        self.supervisor.handoff_legs.observe_lifecycle("COMPLETED_HOLDING")
        expected = self.supervisor.handoff_legs.lifecycle_revision
        goal = SUPERVISOR.PoseStamped()
        goal.header.frame_id = "world"
        goal.header.stamp = SUPERVISOR.rospy.Time.from_sec(10.0)
        goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = self.GOALS[0]

        def authorize(_name, value):
            if value:
                self.assertEqual(self.supervisor.handoff_legs.authorization_baseline_revision,
                                 expected)
                for state in ("WAITING_FOR_TRAJECTORY", "ACTIVE"):
                    self.supervisor._lifecycle_callback(SimpleNamespace(
                        data=json.dumps({"state": state})))
                self.supervisor._handoff_goal_callback(goal)

        with mock.patch.object(SUPERVISOR.rospy, "set_param", side_effect=authorize), \
             mock.patch.object(SUPERVISOR.rospy.Time, "now",
                               return_value=SUPERVISOR.rospy.Time.from_sec(10.1)):
            self.supervisor._authorize_handoff("HANDOFF_AUTHORIZED")
        self.assertEqual(self.supervisor.handoff_legs.begin_next(), self.GOALS[0])
        self.assertEqual(self.supervisor.handoff_legs.current["baseline_revision"], expected)
        self.assertEqual(self.supervisor.handoff_legs.current["phase"], "WAIT_COMPLETION")
        authorization = next(event for event in self.supervisor.events
                             if event["event"] == "HANDOFF_AUTHORIZED")
        self.assertEqual(authorization["baseline_revision"], expected)

    def test_six_mixed_order_legs_record_arrivals_authorizations_and_route_complete(self):
        self._configure(7, self.GOALS)
        self.lifecycle_before_goal_callback = True
        self.assertEqual(self.supervisor._run_handoff_goals(), 0)
        result = self._result()
        self.assertEqual(result["result"], "PASS")
        self.assertEqual([e["leg_index"] for e in result["events"]
                          if e["event"] == "ARRIVED"], list(range(1, 7)))
        self.assertEqual([e["completed_handoff_goals"] for e in result["events"]
                          if e["event"] == "HANDOFF_NEXT_GOAL_AUTHORIZED"], list(range(1, 7)))
        self.assertTrue(any(e["event"] == "HANDOFF_ROUTE_COMPLETE"
                            for e in result["events"]))

    def test_no_route_complete_fails_even_after_some_arrivals(self):
        self._configure(7, self.GOALS[:3], complete=False)
        with self.assertRaisesRegex(RuntimeError, "timeout waiting"):
            self.supervisor._run_handoff_goals()
        self.assertFalse(self.supervisor.landing_requested)

    def test_max_bound_requires_route_complete(self):
        self._configure(3, self.GOALS[:3], complete=False)
        with self.assertRaisesRegex(RuntimeError, "max_handoff_goals"):
            self.supervisor._run_handoff_goals()
        self.assertEqual(self.supervisor.handoff_legs.completed_count, 3)
        self.assertFalse(self.supervisor.landing_requested)

    def test_route_complete_during_active_leg_is_ignored(self):
        self._configure(7, self.GOALS[:1], complete=False)
        self.complete_during_active = True
        with self.assertRaisesRegex(RuntimeError, "timeout waiting"):
            self.supervisor._run_handoff_goals()
        self.assertFalse(self.supervisor.route_complete)
        self.assertFalse(self.supervisor.landing_requested)

    def test_route_complete_with_nonfinite_final_pose_fails_closed(self):
        self._configure(7, self.GOALS[:1])
        next_action = self._next_action

        def corrupt_pose_after_complete(predicate, timeout, description):
            result = next_action(predicate, timeout, description)
            if self.supervisor.route_complete:
                self.supervisor.world_pose.x = float("nan")
            return result

        self.supervisor._wait_until = corrupt_pose_after_complete
        with self.assertRaisesRegex(RuntimeError, "final handoff goal not reached"):
            self.supervisor._run_handoff_goals()
        self.assertFalse(self.supervisor.landing_requested)

    def test_single_waypoint_r2_mode_still_lands_after_first_arrival(self):
        self._configure(1, self.GOALS[:1], complete=False)
        self.supervisor.first_waypoint_only = True
        self.assertEqual(self.supervisor._run_handoff_goals(), 0)
        self.assertEqual(self._result()["reason"], "handoff_goals_completed_and_landed")

    def test_only_exact_complete_status_is_authoritative(self):
        self._configure(7, self.GOALS[:1], complete=False)
        self.supervisor.handoff_legs.completed_count = 1
        self.supervisor._handoff_status_callback(SimpleNamespace(data="waypoint: tracking"))
        self.assertFalse(self.supervisor.route_complete)

    def test_status_subscription_is_handoff_only(self):
        def params(name, default=None):
            if name == "~goal_source":
                return "handoff"
            if name == "/hospital_astar_handoff/first_waypoint_only":
                return True
            return default
        with mock.patch.object(SUPERVISOR.rospy, "get_param", side_effect=params), \
             mock.patch.object(SUPERVISOR.rospy, "Subscriber") as subscribe, \
             mock.patch.object(SUPERVISOR.rospy, "wait_for_service"), \
             mock.patch.object(SUPERVISOR.rospy, "ServiceProxy"), \
             mock.patch.object(SUPERVISOR.rospy, "Publisher"):
            handoff = SUPERVISOR.Phase6Supervisor()
            self.assertTrue(handoff.first_waypoint_only)
            self.assertIn("/hospital_astar/handoff_status",
                          [call.args[0] for call in subscribe.call_args_list])
        with mock.patch.object(SUPERVISOR.rospy, "get_param", side_effect=lambda _n, d=None: d), \
             mock.patch.object(SUPERVISOR.rospy, "Subscriber") as subscribe, \
             mock.patch.object(SUPERVISOR.rospy, "wait_for_service"), \
             mock.patch.object(SUPERVISOR.rospy, "ServiceProxy"), \
             mock.patch.object(SUPERVISOR.rospy, "Publisher"):
            SUPERVISOR.Phase6Supervisor()
            self.assertNotIn("/hospital_astar/handoff_status",
                             [call.args[0] for call in subscribe.call_args_list])


class FailSafeTest(unittest.TestCase):
    def tearDown(self):
        path = getattr(self, "_result_path", None)
        if path and os.path.exists(path):
            os.unlink(path)

    def test_armed_failure_cancels_requests_auto_land_and_waits_disarm(self):
        supervisor = _bare_supervisor(armed=True, enabled=True)
        self._result_path = supervisor.result_path

        SUPERVISOR.Phase6Supervisor.fail_safe(supervisor, "boom")

        self.assertEqual(supervisor.cancel_calls, [True])
        self.assertFalse(supervisor.enabled)
        self.assertEqual(supervisor.mode_requests, ["AUTO.LAND"])
        self.assertEqual(len(supervisor.landing_waits), 1)
        names = [event["event"] for event in supervisor.events]
        self.assertEqual(names[0], "FAIL_SAFE")
        self.assertIn("CANCEL_REQUEST", names)
        self.assertIn("AUTO_LAND_REQUEST", names)
        with open(supervisor.result_path, encoding="utf-8") as handle:
            output = json.load(handle)
        self.assertEqual(output["result"], "FAIL")
        self.assertEqual(output["reason"], "boom")
        self.assertEqual(output["ground_z"], -0.15)

    def test_disarmed_failure_never_requests_auto_land(self):
        supervisor = _bare_supervisor(armed=False, enabled=True)
        self._result_path = supervisor.result_path

        SUPERVISOR.Phase6Supervisor.fail_safe(supervisor, "boom")

        self.assertEqual(supervisor.cancel_calls, [True])
        self.assertEqual(supervisor.mode_requests, [])
        self.assertEqual(supervisor.landing_waits, [])

    def test_cancel_skipped_when_never_enabled(self):
        supervisor = _bare_supervisor(armed=False, enabled=False)
        self._result_path = supervisor.result_path

        SUPERVISOR.Phase6Supervisor.fail_safe(supervisor, "boom")

        self.assertEqual(supervisor.cancel_calls, [])
        self.assertEqual(supervisor.mode_requests, [])

    def test_auto_land_requested_at_most_once(self):
        supervisor = _bare_supervisor(armed=True, enabled=True)
        self._result_path = supervisor.result_path

        supervisor._request_land("first")
        supervisor._request_land("second")

        self.assertEqual(supervisor.mode_requests, ["AUTO.LAND"])
        self.assertTrue(supervisor.landing_requested)


if __name__ == "__main__":
    unittest.main()
