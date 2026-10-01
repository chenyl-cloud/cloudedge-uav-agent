"""Offline checks for Hospital preflight and navigation process ownership."""

from contextlib import ExitStack
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


AGENT_DIR = Path(__file__).resolve().parents[1] / "Multi-DroneAgent"
sys.path.insert(0, str(AGENT_DIR))
import hospital_nav
import hospital_nav_runtime as runtime

# Test-layout injection only: copied production paths stay untouched until 4C-4.
from functools import partial
_CANONICAL = Path(__file__).resolve().parents[2]
_LOCAL = _CANONICAL / "ros_ws/src/ego_xtdrone_integration/hospital_astar/local"
_TARGETS = _CANONICAL / "simulation/hospital/config/hospital_nav_targets.json"
_LAYOUT = None


def setUpModule():
    global _LAYOUT
    _LAYOUT = ExitStack()
    _LAYOUT.enter_context(mock.patch.object(hospital_nav, "ASTAR_LOCAL", _LOCAL))
    _LAYOUT.enter_context(mock.patch.object(hospital_nav, "GENERATOR", _LOCAL / "build_short_corridor_route.py"))
    original_resolve = hospital_nav.resolve_landmark
    def canonical_resolve(name, targets_path=_TARGETS):
        return original_resolve(name, targets_path)
    _LAYOUT.enter_context(mock.patch.object(hospital_nav, "resolve_landmark", canonical_resolve))
    _LAYOUT.enter_context(mock.patch.object(hospital_nav, "dry_run_plan", partial(
        hospital_nav.dry_run_plan, targets_path=_TARGETS)))


def tearDownModule():
    _LAYOUT.close()



def _time(seconds):
    return SimpleNamespace(to_sec=lambda: seconds)


class HospitalRuntimePreflightTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        stack.enter_context(mock.patch.object(runtime, "LOCK_ROOT", self.directory))
        self.master = stack.enter_context(mock.patch.object(runtime.rosgraph, "Master"))
        self.master.return_value.getSystemState.return_value = ([], [], [])
        self.state = SimpleNamespace(connected=True, armed=False, mode="AUTO.LOITER")
        self.odom = SimpleNamespace(
            header=SimpleNamespace(frame_id="world", stamp=_time(10.0)),
            pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(
                x=4.05, y=-2.95, z=-0.27))))
        self.wait_message = stack.enter_context(mock.patch.object(
            runtime.rospy, "wait_for_message", side_effect=self._message))
        stack.enter_context(mock.patch.object(runtime.rospy.Time, "now",
                                              return_value=_time(10.1)))
        self.wait_service = stack.enter_context(mock.patch.object(
            runtime.rospy, "wait_for_service"))
        self.param = SimpleNamespace(success=True,
                                     value=SimpleNamespace(integer=4, real=0.0))
        self.service_proxy = stack.enter_context(mock.patch.object(
            runtime.rospy, "ServiceProxy", side_effect=self._service))
        for name in ("init_node", "Publisher", "Subscriber", "set_param"):
            stack.enter_context(mock.patch.object(
                runtime.rospy, name, side_effect=AssertionError(name + " called")))

    def _message(self, topic, _message_type, timeout):
        self.assertEqual(timeout, runtime.READ_TIMEOUT_S)
        if topic == "/iris_0/mavros/state":
            return self.state
        if topic == "/iris_0/odometry":
            return self.odom
        self.fail("Unexpected ROS topic: " + topic)

    def _service(self, topic, _service_type):
        self.assertEqual(topic, "/iris_0/mavros/param/get")
        return self._read_param

    def _read_param(self, *, param_id):
        self.assertEqual(param_id, "COM_RCL_EXCEPT")
        return self.param

    def test_ros_master_unavailable_fails_closed(self):
        self.master.side_effect = OSError("no master")
        result = runtime.preflight(0)
        self.assertEqual(result["reason"], "ROS_MASTER_UNAVAILABLE")
        self.wait_message.assert_not_called()

    def test_mavros_disconnected_and_armed_fail_closed(self):
        self.state.connected = False
        self.assertEqual(runtime.preflight(0)["reason"], "MAVROS_DISCONNECTED")
        self.state.connected = True
        self.state.armed = True
        self.assertEqual(runtime.preflight(0)["reason"], "ALREADY_ARMED")
        self.wait_service.assert_not_called()

    def test_valid_state_and_world_odom_project_only_planning_z(self):
        result = runtime.preflight(0)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["world_odom_topic"], "/iris_0/odometry")
        self.assertEqual(result["world_pose_observed"], [4.05, -2.95, -0.27])
        self.assertEqual(result["start_world_planning"], [4.05, -2.95, 1.0])
        self.assertEqual(result["planning_height_projection"], {
            "observed_z_m": -0.27, "planning_z_m": 1.0})
        self.assertEqual(result["mavros_state"], {
            "connected": True, "armed": False, "mode": "AUTO.LOITER"})
        self.assertFalse(result["would_execute"])
        self.assertEqual(runtime.preflight(0, expected_takeoff_z=1.8)["reason"],
                         "PLANNING_HEIGHT_MISMATCH")
        self.assertEqual(runtime.preflight(1)["reason"], "UAV_NOT_VALIDATED")

    def test_world_odometry_wrong_frame_stale_and_nonfinite_fail_closed(self):
        self.odom.header.frame_id = "map"
        self.assertEqual(runtime.preflight(0)["reason"], "WORLD_ODOM_FRAME_INVALID")
        self.odom.header.frame_id = "world"
        self.odom.header.stamp = _time(9.0)
        self.assertEqual(runtime.preflight(0)["reason"], "WORLD_ODOM_STALE")
        self.odom.header.stamp = _time(10.0)
        self.odom.pose.pose.position.x = float("nan")
        self.assertEqual(runtime.preflight(0)["reason"], "WORLD_ODOM_NONFINITE")
        self.wait_service.assert_not_called()

    def test_com_rcl_except_read_only_mismatch_and_pass(self):
        self.param.value.integer = 0
        result = runtime.preflight(0)
        self.assertEqual(result["reason"], "COM_RCL_EXCEPT_MISMATCH")
        self.assertEqual(result["required_value"], 4)
        self.param.value.integer = 4
        self.assertEqual(runtime.preflight(0)["status"], "pass")
        self.wait_service.assert_called_with("/iris_0/mavros/param/get",
                                             timeout=runtime.READ_TIMEOUT_S)
        self.assertEqual(self.service_proxy.call_count, 2)

    def test_motion_lock_busy_and_free_use_canonical_flock(self):
        lock = self.directory / "iris_0.lock"
        lock.touch()
        with lock.open("r+") as owner:
            fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.assertEqual(runtime.preflight(0)["reason"], "MOTION_LOCK_BUSY")
            finally:
                fcntl.flock(owner.fileno(), fcntl.LOCK_UN)
        self.assertEqual(runtime.preflight(0)["status"], "pass")
        with lock.open("r+") as new_owner:
            fcntl.flock(new_owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(new_owner.fileno(), fcntl.LOCK_UN)

    def test_preflight_accepts_only_its_canonical_lock_owner(self):
        owner = runtime._acquire_motion_lock(0)
        try:
            self.assertEqual(runtime.preflight(0)["reason"], "MOTION_LOCK_BUSY")
            self.assertEqual(runtime.preflight(0, owner_lock=owner)["status"], "pass")
            with (self.directory / "other.lock").open("a+") as wrong_owner:
                self.assertEqual(runtime.preflight(
                    0, owner_lock=wrong_owner)["reason"], "MOTION_LOCK_OWNER_INVALID")
        finally:
            fcntl.flock(owner.fileno(), fcntl.LOCK_UN)
            owner.close()

    def test_competing_raw_or_xtdrone_publisher_fails_closed(self):
        for topic in ("/iris_0/mavros/setpoint_raw/local",
                      "/xtdrone/iris_0/cmd_pose_enu",
                      "/xtdrone/iris_0/cmd"):
            with self.subTest(topic=topic):
                self.master.return_value.getSystemState.return_value = (
                    [(topic, ["/old_controller"])], [], [])
                result = runtime.preflight(0)
                self.assertEqual(result["reason"], "COMPETING_CONTROL_PUBLISHER")
                self.assertEqual(result["publishers"], {topic: ["/old_controller"]})
        self.wait_message.assert_not_called()

    def test_preflight_to_existing_dynamic_astar_six_handoffs(self):
        result = runtime.preflight(0)
        self.assertEqual(result["status"], "pass")
        output = self.directory / "route.json"
        real_run = subprocess.run
        with mock.patch.object(hospital_nav.subprocess, "run", side_effect=real_run) as run:
            plan = hospital_nav.dry_run_plan(
                "内侧诊室", result["start_world_planning"], route_output=output)
        self.assertEqual(plan["status"], "success", plan)
        self.assertEqual(plan["route_points"], 72)
        self.assertAlmostEqual(plan["route_length_m"], 6.982842712474627)
        self.assertEqual(plan["handoff_goal_count"], 6)
        self.assertEqual(plan["handoff_goals"][-1]["world_goal"],
                         [4.05, 3.95, 1.0])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][1], str(hospital_nav.GENERATOR))
        self.assertNotIn("roslaunch", run.call_args.args[0])
        self.assertFalse(plan["would_launch"])


def _completed_result(count=7):
    goal = [4.05, 3.95, 1.0]
    return {"result": "PASS", "reason": "handoff_route_completed_and_landed",
            "final_armed": False, "final_landed_state": 1, "goal": goal,
            "events": [
                {"event": "ARRIVED", "leg_index": index,
                 "completed_handoff_goals": index, "goal_error": 0.02,
                 "position": goal}
                for index in range(1, count + 1)
            ] + [{"event": "HANDOFF_ROUTE_COMPLETE",
                  "completed_handoff_goals": count},
                 {"event": "AUTO_LAND_REQUEST", "accepted": True},
                 {"event": "LANDED"}]}


class HospitalRuntimeExecutorTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(mock.patch.object(runtime, "LOCK_ROOT", self.directory / "locks"))
        stack.enter_context(mock.patch.object(runtime, "NAV_RUN_ROOT", self.directory / "runs"))
        self.master = stack.enter_context(mock.patch.object(runtime.rosgraph, "Master"))
        self.master.return_value.getSystemState.return_value = ([], [], [])
        self.param_set = stack.enter_context(mock.patch.object(
            runtime.rospy, "set_param", side_effect=AssertionError("param/set called")))
        self.source = mock.Mock(pid=44001)
        self.navigation = mock.Mock(pid=44002)
        self.source.poll.return_value = None
        self.navigation.poll.return_value = None
        self.spawn_count = 0
        self.real_popen = subprocess.Popen
        self.real_dry_run_plan = hospital_nav.dry_run_plan
        self.real_wait_result = runtime._wait_navigation_result
        self.real_stop_group = runtime._stop_group
        self.popen = stack.enter_context(mock.patch.object(
            runtime.subprocess, "Popen", side_effect=self._spawn))
        self.source_ready = stack.enter_context(mock.patch.object(
            runtime, "_wait_world_source"))
        self.wait_result = stack.enter_context(mock.patch.object(
            runtime, "_wait_navigation_result", return_value=_completed_result()))
        self.stop_group = stack.enter_context(mock.patch.object(
            runtime, "_stop_group", return_value=True))
        self.preflight = stack.enter_context(mock.patch.object(
            runtime, "preflight", side_effect=self._preflight))
        self.plan = stack.enter_context(mock.patch.object(
            hospital_nav, "dry_run_plan", side_effect=self._plan))

    def _preflight(self, drone_num, *, owner_lock):
        self.assertEqual(drone_num, 0)
        self.assertTrue(runtime._owner_lock_matches(owner_lock, drone_num))
        self._assert_executor_lock_held()
        return {"status": "pass", "start_world_planning": [4.0, -3.0, 1.0]}

    def _assert_executor_lock_held(self):
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _spawn(self, argv, **_kwargs):
        self.spawn_count += 1
        if argv[0] == "rosrun":
            self._assert_executor_lock_held()
            return self.source
        self.assertEqual(argv[0], "roslaunch")
        # A distinct owner can acquire the canonical lock at navigation launch.
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self.navigation

    def _plan(self, landmark, start_world, *, route_output):
        self._assert_executor_lock_held()
        self.assertEqual(landmark, "内侧诊室")
        self.assertEqual(start_world, [4.0, -3.0, 1.0])
        self.assertEqual(route_output.name, "world_path.json")
        route_output.write_text('{"status":"success"}')
        config = {"world_path": str(route_output),
                  "result_path": str(route_output.parent / "result.json"),
                  "lookahead_m": 1.2, "max_handoff_goals": 7,
                  "world_min_x": 3.70, "world_max_x": 5.20,
                  "world_min_y": -3.30, "world_max_y": 4.25,
                  "goal_source": "handoff",
                  "run_handoff": True, "run_supervisor": True,
                  "first_waypoint_only": False}
        argv = ["roslaunch", "ego_xtdrone_integration",
                "hospital_minimal_segmented_flight.launch",
                *[f"{key}:={str(value).lower() if isinstance(value, bool) else value}"
                  for key, value in config.items()]]
        return {"status": "success", "safe_pose": [4.05, 3.95, 1.0],
                "route_path": str(route_output), "handoff_goal_count": 7,
                "runtime_config": config, "runtime_argv": argv}

    def _run(self, mission_id="test_mission", **kwargs):
        return runtime.execute_navigation(0, "内侧诊室", mission_id=mission_id, **kwargs)

    def test_success_hands_off_lock_once_and_owns_world_source(self):
        real_flock = fcntl.flock
        with mock.patch.object(runtime.fcntl, "flock", wraps=real_flock) as flock_calls:
            result = self._run()
        unlocks = [call for call in flock_calls.call_args_list
                   if call.args[1] == fcntl.LOCK_UN]
        self.assertEqual(len(unlocks), 1)
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(result["handoff_goal_count"], 7)
        self.assertEqual(self.popen.call_count, 2)
        self.assertEqual(self.popen.call_args_list[0].args[0], [
            "rosrun", "ego_xtdrone_integration", "hospital_ground_truth_pose_source.py"])
        argv = self.popen.call_args_list[1].args[0]
        self.assertIn("run_ground_truth_pose_source:=false", argv)
        self.assertIn("run_supervisor:=true", argv)
        self.assertIn("max_handoff_goals:=7", argv)
        self.assertIn("lookahead_m:=1.2", argv)
        self.assertIn("world_min_y:=-3.3", argv)
        self.assertIn("world_max_y:=4.25", argv)
        self.assertEqual(self.stop_group.call_args_list[0].args, (self.navigation,))
        self.assertEqual(self.stop_group.call_args_list[1].args, (self.source,))
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(contender.fileno(), fcntl.LOCK_UN)
        self.assertTrue((runtime.NAV_RUN_ROOT / "test_mission/world_path.json").is_file())
        self.assertEqual(self.wait_result.call_args.args[2],
                         runtime.NAV_RUN_ROOT / "test_mission/result.json")
        self.assertEqual(self.wait_result.call_args.args[3], 360.0)
        self.param_set.assert_not_called()

    def test_lock_busy_fails_before_starting_processes(self):
        runtime.LOCK_ROOT.mkdir()
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as owner:
            fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.assertEqual(self._run()["reason"], "MOTION_LOCK_BUSY")
            finally:
                fcntl.flock(owner.fileno(), fcntl.LOCK_UN)
        self.popen.assert_not_called()

    def test_source_startup_failure_and_preflight_failure_cleanup(self):
        self.source_ready.side_effect = runtime._NavigationAbort("WORLD_SOURCE_NOT_READY")
        self.assertEqual(self._run()["reason"], "WORLD_SOURCE_NOT_READY")
        self.assertEqual(self.popen.call_count, 1)
        self.stop_group.assert_any_call(self.source)
        self.preflight.assert_not_called()

    def test_source_process_start_failure_releases_lock(self):
        self.popen.side_effect = OSError("rosrun unavailable")
        self.assertEqual(self._run()["reason"], "WORLD_SOURCE_START_FAILED")
        self.stop_group.assert_any_call(None)
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(contender.fileno(), fcntl.LOCK_UN)

    def test_navigation_process_start_failure_stops_world_source(self):
        def start_then_fail(argv, **kwargs):
            if argv[0] == "roslaunch":
                self._spawn(argv, **kwargs)
                raise OSError("roslaunch unavailable")
            return self._spawn(argv, **kwargs)
        self.popen.side_effect = start_then_fail
        real_flock = fcntl.flock
        with mock.patch.object(runtime.fcntl, "flock", wraps=real_flock) as flock_calls:
            self.assertEqual(self._run()["reason"], "NAV_PROCESS_START_FAILED")
        self.assertEqual(sum(call.args[1] == fcntl.LOCK_UN
                             for call in flock_calls.call_args_list), 1)
        self.stop_group.assert_any_call(self.source)

    def test_planning_failure_releases_pre_handoff_lock(self):
        original_plan = self._plan
        def failed_plan(*args, **kwargs):
            original_plan(*args, **kwargs)
            return {"status": "rejected", "reason": "ASTAR_FAILED"}
        self.plan.side_effect = failed_plan
        real_flock = fcntl.flock
        with mock.patch.object(runtime.fcntl, "flock", wraps=real_flock) as flock_calls:
            self.assertEqual(self._run()["reason"], "DYNAMIC_ASTAR_FAILED:ASTAR_FAILED")
        self.assertEqual(sum(call.args[1] == fcntl.LOCK_UN
                             for call in flock_calls.call_args_list), 1)
        self.assertEqual(self.popen.call_count, 1)
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_preflight_failure_never_launches_navigation(self):
        self.preflight.side_effect = lambda *_args, **_kwargs: {
            "status": "failed", "reason": "COM_RCL_EXCEPT_MISMATCH"}
        self.assertEqual(self._run()["reason"], "COM_RCL_EXCEPT_MISMATCH")
        self.assertEqual(self.popen.call_count, 1)
        self.plan.assert_not_called()
        self.stop_group.assert_any_call(self.source)

    def test_mismatched_runtime_arguments_never_launch_navigation(self):
        original_plan = self._plan
        def bad_plan(*args, **kwargs):
            plan = original_plan(*args, **kwargs)
            plan["runtime_argv"] = plan["runtime_argv"][:-1]
            return plan
        self.plan.side_effect = bad_plan
        self.assertEqual(self._run()["reason"], "RUNTIME_ARGV_INVALID")
        self.assertEqual(self.popen.call_count, 1)

    def test_world_source_exit_after_planning_blocks_launch(self):
        original_plan = self._plan
        def plan_then_exit(*args, **kwargs):
            plan = original_plan(*args, **kwargs)
            self.source.poll.return_value = 1
            return plan
        self.plan.side_effect = plan_then_exit
        self.assertEqual(self._run()["reason"], "WORLD_SOURCE_EARLY_EXIT")
        self.assertEqual(self.popen.call_count, 1)

    def test_existing_world_source_rejected_without_duplicate_node(self):
        self.master.return_value.getSystemState.return_value = (
            [("/iris_0/odometry", ["/existing_source"])], [], [])
        self.assertEqual(self._run()["reason"], "WORLD_SOURCE_ALREADY_RUNNING")
        self.popen.assert_not_called()

    def test_navigation_early_exit_and_timeout_cleanup(self):
        for reason in ("NAV_PROCESS_EARLY_EXIT", "NAV_TIMEOUT"):
            with self.subTest(reason=reason):
                self.popen.side_effect = [self.source, self.navigation]
                self.wait_result.side_effect = runtime._NavigationAbort(reason)
                self.assertEqual(self._run(mission_id=reason)["reason"], reason)
                self.stop_group.assert_any_call(self.navigation)
                self.stop_group.assert_any_call(self.source)

    def test_cleanup_attempts_both_groups_even_if_navigation_cleanup_fails(self):
        self.stop_group.side_effect = [False, True]
        result = self._run()
        self.assertEqual(result["reason"], "CLEANUP_FAILED")
        self.assertEqual(self.stop_group.call_count, 2)

    def test_lifecycle_lock_busy_result_fails_closed(self):
        self.wait_result.return_value = {
            "result": "FAIL", "reason": "lifecycle enable failed: same-UAV motion lock busy",
            "final_armed": False, "final_landed_state": 1,
            "events": [{"event": "REJECTED", "reason": "same_uav_motion_lock_busy"}]}
        self.assertEqual(self._run()["reason"], "RESULT_NOT_PASS")
        self.assertEqual(self.popen.call_count, 2)

    def test_interrupt_stops_both_groups_and_unlocks(self):
        self.wait_result.side_effect = KeyboardInterrupt()
        self.assertEqual(self._run()["reason"], "INTERRUPTED")
        self.stop_group.assert_any_call(self.navigation)
        self.stop_group.assert_any_call(self.source)
        with (runtime.LOCK_ROOT / "iris_0.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(contender.fileno(), fcntl.LOCK_UN)

    def test_result_validator_rejects_forged_or_incomplete_pass(self):
        plan = {"handoff_goal_count": 7, "safe_pose": [4.05, 3.95, 1.0]}
        self.assertEqual(runtime.validate_navigation_result(
            _completed_result(), plan)[0], True)
        self.assertEqual(runtime.validate_navigation_result(
            _completed_result(count=6), plan),
            (True, "HANDOFF_ROUTE_COMPLETED_AND_LANDED"))
        variants = []
        missing_leg = _completed_result()
        missing_leg["events"].pop(2)
        variants.append(missing_leg)
        armed = _completed_result()
        armed["final_armed"] = True
        variants.append(armed)
        error = _completed_result()
        error["events"][6]["goal_error"] = 0.26
        variants.append(error)
        wrong_reason = _completed_result()
        wrong_reason["reason"] = "trajectory_completed_and_landed"
        variants.append(wrong_reason)
        wrong_index = _completed_result()
        wrong_index["events"][1]["leg_index"] = 1
        variants.append(wrong_index)
        no_landed_event = _completed_result()
        no_landed_event["events"].pop()
        variants.append(no_landed_event)
        no_route_complete = _completed_result(count=6)
        no_route_complete["events"].pop(6)
        variants.append(no_route_complete)
        beyond_bound = _completed_result(count=8)
        variants.append(beyond_bound)
        early_route_complete = _completed_result(count=6)
        early_route_complete["events"].insert(0, early_route_complete["events"].pop(6))
        variants.append(early_route_complete)
        partial_far_from_final = _completed_result(count=3)
        partial_far_from_final["events"][2]["position"] = [4.05, 0.35, 1.0]
        variants.append(partial_far_from_final)
        nonfinite_reported_goal = _completed_result(count=6)
        nonfinite_reported_goal["goal"][1] = float("nan")
        variants.append(nonfinite_reported_goal)
        wrong_route_count = _completed_result(count=6)
        wrong_route_count["events"][6]["completed_handoff_goals"] = 7
        variants.append(wrong_route_count)
        early_land = _completed_result()
        early_land["events"].insert(0, early_land["events"].pop(-2))
        variants.append(early_land)
        for result in variants:
            with self.subTest(result=result):
                self.assertFalse(runtime.validate_navigation_result(result, plan)[0])

    def test_early_route_complete_cannot_hide_wrong_final_position_or_armed_state(self):
        plan = {"handoff_goal_count": 7, "safe_pose": [4.05, 3.95, 1.0]}
        far = _completed_result(count=3)
        far["events"][2]["position"] = [4.05, 0.35, 1.0]
        self.assertEqual(runtime.validate_navigation_result(far, plan),
                         (False, "FINAL_GOAL_MISMATCH"))
        armed = _completed_result(count=6)
        armed["final_armed"] = True
        self.assertEqual(runtime.validate_navigation_result(armed, plan),
                         (False, "LAND_DISARM_NOT_CONFIRMED"))

    def test_old_success_reason_is_not_route_complete_evidence(self):
        result = _completed_result(count=6)
        result["reason"] = "trajectory_completed_and_landed"
        plan = {"handoff_goal_count": 6, "safe_pose": [4.05, 3.95, 1.0]}
        self.assertEqual(runtime.validate_navigation_result(result, plan),
                         (False, "RESULT_REASON_MISMATCH"))

    def test_process_group_stop_sends_interrupt_and_checks_group_exit(self):
        process = mock.Mock(pid=44003)
        process.poll.return_value = 0
        with mock.patch.object(runtime.os, "killpg") as kill_group, mock.patch.object(
                runtime, "_group_alive", return_value=False):
            self.assertTrue(self.real_stop_group(process))
        kill_group.assert_called_once_with(44003, runtime.signal.SIGINT)

    def test_dynamic_route_from_observed_ground_start_has_seven_handoffs(self):
        # Offline A* subprocess only; no ROS or navigation subprocess.
        output = self.directory / "dynamic_world_path.json"
        with mock.patch.object(runtime.subprocess, "Popen", self.real_popen):
            plan = self.real_dry_run_plan(
                "内侧诊室", [4.0000001, -3.0000008, 1.0], route_output=output)
        self.assertEqual(plan["status"], "success", plan)
        self.assertEqual(plan["handoff_goal_count"], 7)
        self.assertEqual(plan["runtime_config"]["max_handoff_goals"], 7)
        self.assertEqual(plan["route_points"], 73)
        self.assertAlmostEqual(plan["route_length_m"], 7.15355, delta=0.01)
        self.assertEqual(plan["handoff_goals"][-1]["world_goal"],
                         [4.05, 3.95, 1.0])
        self.assertTrue(output.is_file())
        self.popen.assert_not_called()

    def test_wait_result_detects_early_exit_and_timeout(self):
        path = self.directory / "missing.json"
        self.navigation.poll.return_value = 1
        with self.assertRaisesRegex(runtime._NavigationAbort, "NAV_PROCESS_EARLY_EXIT"):
            self.real_wait_result(self.navigation, self.source, path, 1)
        self.navigation.poll.return_value = None
        with self.assertRaisesRegex(runtime._NavigationAbort, "NAV_TIMEOUT"):
            self.real_wait_result(self.navigation, self.source, path, 0)



if __name__ == "__main__":
    unittest.main()
