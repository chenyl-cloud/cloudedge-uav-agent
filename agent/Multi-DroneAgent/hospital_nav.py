"""Offline Hospital landmark-to-route preview. No ROS or flight control imports."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


from project_config import REPO_ROOT, ROS_WS

PROJECTS = REPO_ROOT
TARGETS = PROJECTS / "simulation/hospital/config/hospital_nav_targets.json"
ASTAR_LOCAL = ROS_WS / "src/ego_xtdrone_integration/hospital_astar/local"
GENERATOR = ASTAR_LOCAL / "build_short_corridor_route.py"
LANDMARK = "内侧诊室"
HEIGHT_M = 1.0
LOOKAHEAD_M = 1.2


def _reject(reason, **details):
    return {"status": "rejected", "reason": reason, "would_launch": False, **details}


def resolve_landmark(name, targets_path=TARGETS):
    """Accept only the R4 flight-validated landmark in the sidecar."""
    try:
        targets = json.loads(Path(targets_path).read_text())
    except (OSError, ValueError) as exc:
        return _reject("TARGET_CONFIG_ERROR", detail=str(exc))
    if not isinstance(targets, dict):
        return _reject("TARGET_CONFIG_ERROR", detail="expected landmark object")
    if not isinstance(name, str) or name not in targets:
        return _reject("UNKNOWN_LANDMARK", landmark=name)
    target = targets[name]
    if not isinstance(target, dict) or target.get("enabled") is not True:
        return _reject("LANDMARK_DISABLED", landmark=name)
    if name != LANDMARK or not target.get("validated_by"):
        return _reject("LANDMARK_NOT_FLIGHT_VALIDATED", landmark=name)
    try:
        pose = [float(value) for value in target["pose"]]
        if (len(pose) != 3 or not all(map(math.isfinite, pose))
                or target["frame"] != "world" or pose[2] != HEIGHT_M):
            raise ValueError("expected finite world pose at z=1.0")
    except (KeyError, TypeError, ValueError) as exc:
        return _reject("INVALID_LANDMARK_POSE", landmark=name, detail=str(exc))
    return {"status": "enabled", "landmark": name, "safe_pose": pose,
            "frame": "world", "validated_by": target["validated_by"],
            "goal_error_m": target.get("goal_error_m")}


def dry_run_plan(landmark, start_world, *, route_output=None, targets_path=TARGETS):
    """Generate a checked world route and preview handoffs; never launch ROS."""
    target = resolve_landmark(landmark, targets_path)
    if target["status"] != "enabled":
        return target
    try:
        start = [float(value) for value in start_world]
        if (len(start) != 3 or not all(map(math.isfinite, start))
                or not math.isclose(start[2], HEIGHT_M, rel_tol=0, abs_tol=1e-6)):
            raise ValueError("expected three finite world coordinates at z=1.0")
    except (TypeError, ValueError) as exc:
        return _reject("INVALID_START_WORLD", detail=str(exc))

    output = (Path(route_output) if route_output is not None else
              Path(tempfile.mkdtemp(prefix="hospital_nav_dry_run_")) / "world_path.json")
    if output.exists():
        return _reject("ROUTE_OUTPUT_EXISTS", route_path=str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(GENERATOR), "--height", str(HEIGHT_M),
               "--start-x", str(start[0]), "--start-y", str(start[1]),
               "--goal-x", str(target["safe_pose"][0]),
               "--goal-y", str(target["safe_pose"][1]), "--output", str(output)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        process = subprocess.run(command, capture_output=True, text=True,
                                 timeout=60, env=env, check=False)
        if process.returncode:
            return _reject("ASTAR_FAILED", detail=process.stderr.strip()[-1000:])
        route = json.loads(output.read_text())
        if str(ASTAR_LOCAL) not in sys.path:
            sys.path.insert(0, str(ASTAR_LOCAL))
        from astar_global.planning_map import PlanningMap
        from astar_global.path_safety import segment_safe
        from astar_global.waypoint_manager import WaypointManager
        planning_map = PlanningMap()
        points = route["world_path"]
        if (route["status"] != "success" or route["frame"] != "world"
                or route["map_sha256"] != planning_map.metadata["map_sha256"]
                or route["partial_map_acceptance"] or len(points) < 2
                or any(not math.isclose(a, b, abs_tol=1e-6) for a, b in zip(points[0], start))
                or any(not math.isclose(a, b, abs_tol=1e-6)
                       for a, b in zip(points[-1], target["safe_pose"]))):
            return _reject("ROUTE_CONTRACT_FAILED", route_path=str(output))
        free_count = sum(planning_map.is_free(*planning_map.world_to_grid(*p)) for p in points)
        safe_count = sum(segment_safe(a, b, planning_map) for a, b in zip(points, points[1:]))
        if free_count != len(points) or safe_count != len(points) - 1:
            return _reject("ROUTE_SAFETY_FAILED", route_path=str(output))
        manager = WaypointManager(planning_map, points, lookahead_m=LOOKAHEAD_M)
        handoffs, position = [], points[0]
        for step in range(len(points) + 1):
            update = manager.update(position, float(step + 1), float(step + 1), speed=0.0)
            if update["status"] == "complete":
                break
            if update["status"] != "new_goal":
                return _reject("WAYPOINT_FAILED", detail=update["status"])
            handoffs.append({"sequence": update["sequence"],
                             "path_index": update["path_index"],
                             "world_goal": update["goal"]})
            position = update["goal"]
        else:
            return _reject("WAYPOINT_FAILED", detail="no completion")
        if not handoffs or handoffs[-1]["world_goal"] != target["safe_pose"]:
            return _reject("WAYPOINT_FAILED", detail="final goal mismatch")
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        return _reject("ROUTE_BUILD_FAILED", detail=str(exc))

    runtime_config = {
        "world_path": str(output), "lookahead_m": LOOKAHEAD_M,
        "max_handoff_goals": len(handoffs),
        "world_min_x": 3.70, "world_max_x": 5.20,
        "world_min_y": -3.30, "world_max_y": 4.25,
        "diagnostic_stage_dump": False, "goal_source": "handoff",
        "run_handoff": True, "run_supervisor": True,
        "first_waypoint_only": False, "takeoff_z": HEIGHT_M,
        "result_path": str(output.parent / "result.json"),
    }
    argv = ["roslaunch", "ego_xtdrone_integration",
            "hospital_minimal_segmented_flight.launch"]
    argv += [f"{key}:={str(value).lower() if isinstance(value, bool) else value}"
             for key, value in runtime_config.items()]
    return {"status": "success", "landmark": target["landmark"],
            "safe_pose": target["safe_pose"], "frame": "world",
            "validated_by": target["validated_by"],
            "start_world": start, "route_path": str(output),
            "route_length_m": route["length_m"], "route_points": len(points),
            "map_sha256": route["map_sha256"], "expanded": route["expanded"],
            "free_points": free_count, "safe_segments": safe_count,
            "handoff_goal_count": len(handoffs), "handoff_goals": handoffs,
            "runtime_config": runtime_config, "runtime_argv": argv,
            "preflight_requirements": {"COM_RCL_EXCEPT": 4},
            "would_launch": False}
