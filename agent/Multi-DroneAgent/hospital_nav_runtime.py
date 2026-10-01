"""Hospital navigation preflight and isolated R4 runtime process ownership."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

import rosgraph
import rospy
from mavros_msgs.msg import State
from mavros_msgs.srv import ParamGet
from nav_msgs.msg import Odometry

import hospital_nav


LOCK_ROOT = Path("/tmp/agent_master_motion_v1")  # Same lock as tools.run_motion.
PLANNING_Z_M = 1.0
MAX_ODOM_AGE_S = 0.5
READ_TIMEOUT_S = 2.0
NAV_RUN_ROOT = Path("/tmp/agent_master_hospital_nav")
NAV_TIMEOUT_S = 360.0
SOURCE_STARTUP_TIMEOUT_S = 15.0


def _fail(reason, **evidence):
    return {"status": "failed", "reason": reason, "would_execute": False,
            **evidence}


def _motion_lock_available(drone_num):
    """Probe canonical flock, then immediately release it; this is no reservation."""
    path = LOCK_ROOT / f"iris_{drone_num}.lock"
    if not path.exists():
        return True
    with path.open("r+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return True


def _owner_lock_matches(handle, drone_num):
    """Verify the executor's open descriptor is the canonical lock inode."""
    try:
        owned = os.fstat(handle.fileno())
        expected = (LOCK_ROOT / f"iris_{drone_num}.lock").stat()
        if (owned.st_dev, owned.st_ino) != (expected.st_dev, expected.st_ino):
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (OSError, ValueError, BlockingIOError):
        return False


def preflight(drone_num, expected_takeoff_z=PLANNING_Z_M, *, owner_lock=None):
    """Inspect ROS/PX4 state without changing parameters, modes, or control topics."""
    if type(drone_num) is not int or drone_num != 0:
        return _fail("UAV_NOT_VALIDATED", drone_num=drone_num)
    if (not isinstance(expected_takeoff_z, (int, float))
            or not math.isfinite(expected_takeoff_z)
            or expected_takeoff_z != PLANNING_Z_M):
        return _fail("PLANNING_HEIGHT_MISMATCH", expected_takeoff_z=expected_takeoff_z)

    vehicle = f"iris_{drone_num}"
    try:
        publishers, _, _ = rosgraph.Master("/hospital_nav_preflight").getSystemState()
        by_topic = dict(publishers)
    except Exception as exc:
        return _fail("ROS_MASTER_UNAVAILABLE", detail=type(exc).__name__)
    control_topics = (
        f"/{vehicle}/mavros/setpoint_raw/local",
        *(f"/xtdrone/{vehicle}/{name}" for name in (
            "cmd", "cmd_pose_enu", "cmd_pose_flu", "cmd_vel_enu",
            "cmd_vel_flu", "cmd_accel_enu", "cmd_accel_flu")),
    )
    competing = {topic: sorted(by_topic.get(topic, [])) for topic in control_topics
                 if by_topic.get(topic)}
    if competing:
        return _fail("COMPETING_CONTROL_PUBLISHER", publishers=competing)

    try:
        state = rospy.wait_for_message(
            f"/{vehicle}/mavros/state", State, timeout=READ_TIMEOUT_S)
    except Exception as exc:
        return _fail("MAVROS_STATE_UNAVAILABLE", detail=type(exc).__name__)
    try:
        connected, armed, mode = state.connected, state.armed, state.mode
    except AttributeError:
        return _fail("MAVROS_STATE_INVALID")
    if connected is not True:
        return _fail("MAVROS_DISCONNECTED", mode=mode)
    if armed is not False:
        return _fail("ALREADY_ARMED", mode=mode)

    try:
        odom = rospy.wait_for_message(
            f"/{vehicle}/odometry", Odometry, timeout=READ_TIMEOUT_S)
        stamp = odom.header.stamp.to_sec()
        now = rospy.Time.now().to_sec()
        position = odom.pose.pose.position
        observed = [position.x, position.y, position.z]
    except Exception as exc:
        return _fail("WORLD_ODOM_UNAVAILABLE", detail=type(exc).__name__)
    if odom.header.frame_id != "world":
        return _fail("WORLD_ODOM_FRAME_INVALID", frame=odom.header.frame_id)
    try:
        finite = all(math.isfinite(value) for value in [*observed, stamp, now])
    except (TypeError, ValueError):
        finite = False
    if not finite:
        return _fail("WORLD_ODOM_NONFINITE")
    age = now - stamp
    if stamp <= 0 or not 0 <= age <= MAX_ODOM_AGE_S:
        return _fail("WORLD_ODOM_STALE", age_s=age)

    param_topic = f"/{vehicle}/mavros/param/get"
    try:
        rospy.wait_for_service(param_topic, timeout=READ_TIMEOUT_S)
        response = rospy.ServiceProxy(param_topic, ParamGet)(param_id="COM_RCL_EXCEPT")
    except Exception as exc:
        return _fail("COM_RCL_EXCEPT_UNAVAILABLE", detail=type(exc).__name__)
    try:
        success = response.success
        integer, real = response.value.integer, response.value.real
    except AttributeError:
        return _fail("COM_RCL_EXCEPT_UNAVAILABLE")
    if success is not True:
        return _fail("COM_RCL_EXCEPT_UNAVAILABLE")
    value = integer if integer != 0 else real
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value != 4):
        return _fail("COM_RCL_EXCEPT_MISMATCH", observed_value=value, required_value=4)

    if owner_lock is not None:
        if not _owner_lock_matches(owner_lock, drone_num):
            return _fail("MOTION_LOCK_OWNER_INVALID")
    else:
        try:
            lock_available = _motion_lock_available(drone_num)
        except (OSError, ValueError) as exc:
            return _fail("MOTION_LOCK_UNAVAILABLE", detail=type(exc).__name__)
        if not lock_available:
            return _fail("MOTION_LOCK_BUSY", lock_path=str(LOCK_ROOT / f"{vehicle}.lock"))

    # Explicit planning-height projection: preserve the observed z separately.
    # This does not move the vehicle or claim that takeoff/hover has occurred.
    return {
        "status": "pass", "reason": "runtime_preflight_read_only",
        "drone_num": drone_num, "world_odom_topic": f"/{vehicle}/odometry",
        "world_pose_observed": observed,
        "world_pose_age_s": age,
        "start_world_planning": [observed[0], observed[1], PLANNING_Z_M],
        "planning_height_projection": {"observed_z_m": observed[2],
                                       "planning_z_m": PLANNING_Z_M},
        "mavros_state": {"connected": True, "armed": False, "mode": mode},
        "com_rcl_except": value, "motion_lock_available": True,
        "control_publishers": {}, "would_execute": False,
    }


class _NavigationAbort(Exception):
    pass


def _acquire_motion_lock(drone_num):
    LOCK_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = (LOCK_ROOT / f"iris_{drone_num}.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _stop_group(process):
    if process is None:
        return True
    for sig, grace in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            return False
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        if process.poll() is not None and not _group_alive(process.pid):
            return True
    return False


def _wait_world_source(process):
    deadline = time.monotonic() + SOURCE_STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise _NavigationAbort("WORLD_SOURCE_EARLY_EXIT")
        try:
            rospy.wait_for_message("/iris_0/odometry", Odometry,
                                   timeout=min(1.0, max(0.01, deadline - time.monotonic())))
            if process.poll() is None:
                return
        except rospy.ROSException:
            pass
    raise _NavigationAbort("WORLD_SOURCE_NOT_READY")


def _wait_navigation_result(process, source, path, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if source.poll() is not None:
            raise _NavigationAbort("WORLD_SOURCE_EARLY_EXIT")
        if process.poll() is not None:
            raise _NavigationAbort("NAV_PROCESS_EARLY_EXIT")
        if path.is_file():
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):  # Supervisor may still be writing.
                pass
        time.sleep(0.2)
    raise _NavigationAbort("NAV_TIMEOUT")


def validate_navigation_result(result, plan):
    """Require route completion within the planned leg cap and landed/disarmed proof."""
    if not isinstance(result, dict) or result.get("result") != "PASS":
        return False, "RESULT_NOT_PASS"
    if result.get("reason") != "handoff_route_completed_and_landed":
        return False, "RESULT_REASON_MISMATCH"
    if (result.get("final_armed") is not False
            or type(result.get("final_landed_state")) is not int
            or result["final_landed_state"] != 1):
        return False, "LAND_DISARM_NOT_CONFIRMED"
    limit = plan.get("handoff_goal_count")
    if type(limit) is not int or limit < 1:
        return False, "PLANNED_LEG_COUNT_INVALID"
    events = result.get("events")
    if not isinstance(events, list):
        return False, "ARRIVED_EVENTS_MISSING"
    route_complete = [(index, event) for index, event in enumerate(events)
                      if isinstance(event, dict) and event.get("event") == "HANDOFF_ROUTE_COMPLETE"]
    if len(route_complete) != 1:
        return False, "ROUTE_COMPLETE_EVENT_MISSING"
    route_index, route_event = route_complete[0]
    count = route_event.get("completed_handoff_goals")
    if type(count) is not int or not 1 <= count <= limit:
        return False, "ACTUAL_LEG_COUNT_INVALID"
    arrived = [event for event in events if isinstance(event, dict)
               and event.get("event") == "ARRIVED"]
    if len(arrived) != count:
        return False, "HANDOFF_LEG_COUNT_MISMATCH"
    for index, event in enumerate(arrived, 1):
        error = event.get("goal_error")
        if (event.get("leg_index") != index
                or event.get("completed_handoff_goals") != index
                or isinstance(error, bool) or not isinstance(error, (int, float))
                or not math.isfinite(error) or not 0 <= error <= 0.25):
            return False, "ARRIVED_LEG_INVALID"
    arrival_indices = [index for index, event in enumerate(events)
                       if isinstance(event, dict) and event.get("event") == "ARRIVED"]
    if route_index <= arrival_indices[-1]:
        return False, "ROUTE_COMPLETE_BEFORE_ARRIVAL"
    land_requests = [index for index, event in enumerate(events)
                     if isinstance(event, dict) and event.get("event") == "AUTO_LAND_REQUEST"
                     and event.get("accepted") is True]
    if not land_requests or land_requests[-1] <= route_index:
        return False, "AUTO_LAND_NOT_CONFIRMED"
    if not any(isinstance(event, dict) and event.get("event") == "LANDED"
               for event in events[land_requests[-1] + 1:]):
        return False, "LANDED_EVENT_MISSING"
    try:
        goal = plan["safe_pose"]
        reported_goal = result["goal"]
        position = arrived[-1]["position"]
        if (len(goal) != 3 or len(reported_goal) != 3 or len(position) != 3
                or not all(math.isfinite(value) for value in
                           [*goal, *reported_goal, *position])
                or math.dist(reported_goal, goal) > 1e-6
                or math.dist(position, goal) > 0.25):
            return False, "FINAL_GOAL_MISMATCH"
    except (KeyError, TypeError, ValueError):
        return False, "FINAL_GOAL_MISMATCH"
    return True, "HANDOFF_ROUTE_COMPLETED_AND_LANDED"


def execute_navigation(drone_num, landmark, mission_id=None, timeout_s=NAV_TIMEOUT_S):
    """Own only the frozen navigation launch and world source for one mission."""
    if type(drone_num) is not int or drone_num != 0 or landmark != hospital_nav.LANDMARK:
        return {"status": "failed", "reason": "NAV_TARGET_NOT_VALIDATED"}
    if (not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s) or timeout_s <= 0):
        return {"status": "failed", "reason": "NAV_TIMEOUT_INVALID"}
    mission_id = uuid.uuid4().hex if mission_id is None else mission_id
    if not isinstance(mission_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", mission_id):
        return {"status": "failed", "reason": "MISSION_ID_INVALID"}
    try:
        lock = _acquire_motion_lock(drone_num)
    except BlockingIOError:
        return {"status": "failed", "reason": "MOTION_LOCK_BUSY"}
    except OSError as exc:
        return {"status": "failed", "reason": "MOTION_LOCK_UNAVAILABLE",
                "detail": type(exc).__name__}

    run_dir = NAV_RUN_ROOT / mission_id
    source = navigation = None
    source_log = navigation_log = None
    outcome = {"status": "failed", "reason": "EXECUTOR_INCOMPLETE"}
    prior_sigterm = None
    try:
        if threading.current_thread() is threading.main_thread():
            prior_sigterm = signal.getsignal(signal.SIGTERM)
            def _interrupt(_signum, _frame):
                raise KeyboardInterrupt()
            signal.signal(signal.SIGTERM, _interrupt)
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        # This executor owns the sole world source; refuse an existing one.
        try:
            publishers, _, _ = rosgraph.Master("/hospital_nav_executor").getSystemState()
        except Exception as exc:
            raise _NavigationAbort("ROS_MASTER_UNAVAILABLE") from exc
        if dict(publishers).get("/iris_0/odometry"):
            raise _NavigationAbort("WORLD_SOURCE_ALREADY_RUNNING")
        child_env = os.environ.copy()
        for key in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "XIANYU_API_KEY"):
            child_env.pop(key, None)
        source_log = (run_dir / "world_source.log").open("w")
        try:
            source = subprocess.Popen(
                ["rosrun", "ego_xtdrone_integration", "hospital_ground_truth_pose_source.py"],
                stdout=source_log, stderr=subprocess.STDOUT, env=child_env,
                start_new_session=True)
        except OSError as exc:
            raise _NavigationAbort("WORLD_SOURCE_START_FAILED") from exc
        _wait_world_source(source)
        check = preflight(drone_num, owner_lock=lock)
        if check["status"] != "pass":
            raise _NavigationAbort(check["reason"])
        plan = hospital_nav.dry_run_plan(
            landmark, check["start_world_planning"],
            route_output=run_dir / "world_path.json")
        if plan.get("status") != "success":
            raise _NavigationAbort("DYNAMIC_ASTAR_FAILED:" + plan.get("reason", "unknown"))
        config = plan["runtime_config"]
        if (config["world_path"] != str(run_dir / "world_path.json")
                or config["result_path"] != str(run_dir / "result.json")
                or config["max_handoff_goals"] != plan["handoff_goal_count"]
                or config["goal_source"] != "handoff"
                or config["run_handoff"] is not True
                or config["run_supervisor"] is not True
                or config["first_waypoint_only"] is not False):
            raise _NavigationAbort("RUNTIME_CONFIG_INVALID")
        planned_argv = plan["runtime_argv"]
        expected_prefix = ["roslaunch", "ego_xtdrone_integration",
                           "hospital_minimal_segmented_flight.launch"]
        expected_args = [f"{key}:={str(value).lower() if isinstance(value, bool) else value}"
                         for key, value in config.items()]
        if (planned_argv[:3] != expected_prefix
                or any(planned_argv.count(arg) != 1 for arg in expected_args)
                or any(arg.startswith("run_ground_truth_pose_source:=")
                       for arg in planned_argv)):
            raise _NavigationAbort("RUNTIME_ARGV_INVALID")
        if source.poll() is not None:
            raise _NavigationAbort("WORLD_SOURCE_EARLY_EXIT")
        argv = [*planned_argv, "run_ground_truth_pose_source:=false"]
        navigation_log = (run_dir / "navigation.log").open("w")
        # Hand the canonical lock to the lifecycle gate before it can enable.
        handoff_lock = lock
        try:
            fcntl.flock(handoff_lock.fileno(), fcntl.LOCK_UN)
        finally:
            lock = None
            handoff_lock.close()
        try:
            navigation = subprocess.Popen(
                argv, stdout=navigation_log, stderr=subprocess.STDOUT,
                env=child_env, start_new_session=True)
        except OSError as exc:
            raise _NavigationAbort("NAV_PROCESS_START_FAILED") from exc
        result = _wait_navigation_result(
            navigation, source, run_dir / "result.json", float(timeout_s))
        valid, reason = validate_navigation_result(result, plan)
        if not valid:
            raise _NavigationAbort(reason)
        outcome = {"status": "success", "reason": reason, "mission_id": mission_id,
                   "run_dir": str(run_dir), "route_path": plan["route_path"],
                   "handoff_goal_count": plan["handoff_goal_count"],
                   "result_path": str(run_dir / "result.json")}
    except _NavigationAbort as exc:
        outcome = {"status": "failed", "reason": str(exc), "mission_id": mission_id,
                   "run_dir": str(run_dir)}
    except FileExistsError:
        outcome = {"status": "failed", "reason": "RUN_DIR_EXISTS", "mission_id": mission_id}
    except KeyboardInterrupt:
        outcome = {"status": "failed", "reason": "INTERRUPTED", "mission_id": mission_id,
                   "run_dir": str(run_dir)}
    except Exception as exc:
        outcome = {"status": "failed", "reason": "EXECUTOR_EXCEPTION",
                   "detail": type(exc).__name__, "mission_id": mission_id,
                   "run_dir": str(run_dir)}
    finally:
        navigation_stopped = _stop_group(navigation)
        source_stopped = _stop_group(source)
        cleanup_ok = navigation_stopped and source_stopped
        if navigation_log is not None:
            navigation_log.close()
        if source_log is not None:
            source_log.close()
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        if prior_sigterm is not None:
            signal.signal(signal.SIGTERM, prior_sigterm)
    if not cleanup_ok:
        return {"status": "failed", "reason": "CLEANUP_FAILED",
                "prior_outcome": outcome, "mission_id": mission_id,
                "run_dir": str(run_dir)}
    return outcome
