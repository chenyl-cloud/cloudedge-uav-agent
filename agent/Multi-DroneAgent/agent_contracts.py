"""ROS-independent task protocol and safety contracts for the canonical Agent."""

import json
import math
import re
import threading
import time
import uuid


PROTOCOL_VERSION = 2
COMPLETION_STATUSES = {"success", "failed"}
MOTION_TOOLS = {"hover", "position_control", "attitude_control", "land",
                "navigate_to_landmark"}
UAV_FIELDS = {
    "communication": "drone_num",
    "hover": "drone_num",
    "position_control": "drone_num",
    "attitude_control": "drone_num",
    "land": "drone_num",
    "navigate_to_landmark": "drone_num",
    "crack_detection": "drone_num",
    "object_detection": "drone_num",
    "lidar_localization": "drone_name",
    "get_current_position": "drone_num",
}
DISABLED_TOOLS = {"target_tracking", "avoidance_fly", "exploration_task"}
NON_UAV_TOOLS = {"reasoning_calculation"}


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _normalize_permissions(permissions):
    """Fail-closed: anything but an explicit boolean motion_allowed means no motion."""
    if isinstance(permissions, dict) and isinstance(permissions.get("motion_allowed"), bool):
        return {"motion_allowed": permissions["motion_allowed"]}
    return {"motion_allowed": False}


def make_task(batch_id, drone_id, task, permissions=None):
    if not all(map(_nonempty_string, (batch_id, drone_id, task))):
        raise ValueError("batch_id, drone_id and task must be nonempty strings")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "batch_id": batch_id,
        "task_id": uuid.uuid4().hex,
        "drone_id": drone_id,
        "task": task,
        "permissions": _normalize_permissions(permissions),
    }


def parse_task(data, expected_drone_id):
    payload = json.loads(data) if isinstance(data, str) else data
    if not isinstance(payload, dict):
        raise ValueError("task payload must be an object")
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported task protocol version")
    if payload.get("drone_id") != expected_drone_id:
        raise ValueError("task addressed to another UAV")
    if not all(_nonempty_string(payload.get(key)) for key in ("batch_id", "task_id", "task")):
        raise ValueError("task identifiers and text are required")
    permissions = payload.get("permissions")
    if not (isinstance(permissions, dict)
            and isinstance(permissions.get("motion_allowed"), bool)):
        raise ValueError("task permissions missing or invalid")
    return payload


def make_completion(task, status, result, failure_reason, unmet_requirements, trace, validation):
    if status not in COMPLETION_STATUSES:
        raise ValueError("terminal completion status required")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "batch_id": task["batch_id"],
        "task_id": task["task_id"],
        "drone_id": task["drone_id"],
        "status": status,
        "result": result,
        "failure_reason": failure_reason,
        "unmet_requirements": unmet_requirements,
        "execution_trace": trace,
        "validation": validation,
    }


class BatchTracker:
    """Accept only one valid completion per task in the active batch."""

    def __init__(self, batch_id, tasks_by_drone, timeout_seconds, clock=time.monotonic):
        if timeout_seconds <= 0 or not tasks_by_drone:
            raise ValueError("positive timeout and at least one task required")
        self.batch_id = batch_id
        self.expected = {
            drone_id: task["task_id"] for drone_id, task in tasks_by_drone.items()
        }
        self.results = {}
        self.deadline = clock() + timeout_seconds
        self.clock = clock
        self.lock = threading.Lock()

    def accept(self, topic_drone_id, data):
        try:
            payload = json.loads(data) if isinstance(data, str) else data
        except (TypeError, ValueError):
            return "invalid_json"
        if not isinstance(payload, dict):
            return "invalid_payload"
        with self.lock:
            if self.clock() >= self.deadline:
                return "late"
            if payload.get("protocol_version") != PROTOCOL_VERSION:
                return "wrong_version"
            if payload.get("batch_id") != self.batch_id:
                return "wrong_batch"
            if payload.get("drone_id") != topic_drone_id:
                return "wrong_drone"
            if self.expected.get(topic_drone_id) != payload.get("task_id"):
                return "wrong_task"
            if topic_drone_id in self.results:
                return "duplicate"
            if payload.get("status") not in COMPLETION_STATUSES:
                return "invalid_status"
            validation = payload.get("validation")
            if not isinstance(validation, dict):
                return "missing_validation"
            if payload["status"] == "success" and validation.get("status") != "success":
                return "unverified_success"
            self.results[topic_drone_id] = payload
            return "accepted"

    def pending(self):
        with self.lock:
            return set(self.expected) - set(self.results)

    def expired(self):
        return self.clock() >= self.deadline

    def summary(self):
        with self.lock:
            pending = sorted(set(self.expected) - set(self.results))
            failed = {
                drone_id: result for drone_id, result in self.results.items()
                if result["status"] != "success"
            }
            status = "TIMEOUT" if pending and self.expired() else (
                "RUNNING" if pending else "FAILED" if failed else "SUCCESS"
            )
            return {"status": status, "pending": pending, "failed": failed,
                    "results": dict(self.results)}


def normalize_vehicle_id(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
        return int(value.strip())
    return None


def resolve_tool_identity(tool_name, raw_args, vehicle_id):
    """Reject explicit conflicts before injecting an omitted identity."""
    if not isinstance(raw_args, dict):
        return None, "INVALID_TOOL_ARGS"
    if tool_name in DISABLED_TOOLS:
        return None, "TOOL_NOT_READY"
    if tool_name in NON_UAV_TOOLS:
        return dict(raw_args), None
    field = UAV_FIELDS.get(tool_name)
    if field is None:
        return None, "UNKNOWN_TOOL"
    expected = normalize_vehicle_id(vehicle_id)
    if expected is None:
        return None, "SLAVE_ID_UNSET"
    args = dict(raw_args)
    if tool_name == "communication":
        if args.get("drone_type", "iris") != "iris":
            return None, "UAV_ID_MISMATCH"
        args.setdefault("drone_type", "iris")
    if field in args:
        requested = (
            normalize_vehicle_id(args[field]) if field == "drone_num" else
            normalize_vehicle_id(args[field][5:])
            if isinstance(args[field], str) and re.fullmatch(r"iris_\d+", args[field])
            else None
        )
        if requested != expected:
            return None, "UAV_ID_MISMATCH"
    else:
        args[field] = expected if field == "drone_num" else f"iris_{expected}"
    return args, None


_TOOL_PROHIBITION_RE = re.compile(
    r"(?:不(?:要|得|需|能|可|准|许|允许)?(?:进行|执行|使用|调用|做)?(?:任何|全部|所有)?工具|"
    r"禁止(?:调用|使用|执行)?工具|无需(?:调用|使用)?工具|勿(?:使用|调用)?工具|"
    r"no(?:tools?|toolcalls?)|without(?:using)?tools?)"
)
_MOTION_PROHIBITION_RE = re.compile(
    r"(?:不(?:要|得|需|能|可|准|许|允许)?(?:进行|执行|做|采取|产生|实施)?(?:任何|全部|所有)?"
    r"(?:移动|飞行|起飞|运动|悬停|降落|着陆|飞|动)|"
    r"禁止(?:任何)?(?:移动|飞行|起飞|运动|悬停|降落|着陆|飞|动)|"
    r"原地待命|原地不动|保持待机|保持原地|保持静止|静止不动|"
    r"no(?:movement|motion|flight|flying|takeoff)|donot(?:move|fly|takeoff|hover)|"
    r"stayput|holdposition)"
)
_MOTION_INTENT_RE = re.compile(
    r"(?:飞到|飞至|飞往|飞向|前往|移动到|移到|到达|起飞|悬停|降落|着陆|位置控制|姿态|"
    r"航向|偏航|俯仰|横滚|巡逻|巡航|搜索|搜寻|探索|避障|跟踪|"
    r"fly|hover|land|takeoff|patrol|search)"
)
_POSITION_QUERY_RE = re.compile(
    r"(?:查询|报告|上报|获取)[^。；;,，]{0,8}位置|当前位置|位置信息|"
    r"report[^.。;,]{0,30}position|current\s*position",
    flags=re.IGNORECASE,
)


def task_tool_restriction(task_text, tool_name):
    """Text-level backstop for explicit no-tool/no-motion phrasing.

    Backstop only: the task envelope permission, not this text scan, is the
    authorization of record (see authorize_tool).
    """
    if not isinstance(task_text, str):
        return None
    compact = re.sub(r"\s+", "", task_text).lower()
    if _TOOL_PROHIBITION_RE.search(compact):
        return "TASK_FORBIDS_TOOL_CALLS"
    if tool_name in MOTION_TOOLS and _MOTION_PROHIBITION_RE.search(compact):
        return "TASK_FORBIDS_MOTION"
    return None


def derive_task_permissions(*texts):
    """Deterministically tighten motion permission from task text. Fail-closed.

    Motion is allowed only when every given text positively expresses motion
    intent and none of them carries an explicit tool/motion prohibition. The
    LLM may propose subtask wording; it never grants motion by itself.
    """
    motion = True
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            return {"motion_allowed": False}
        compact = re.sub(r"\s+", "", text).lower()
        if _TOOL_PROHIBITION_RE.search(compact) or _MOTION_PROHIBITION_RE.search(compact):
            return {"motion_allowed": False}
        if not _MOTION_INTENT_RE.search(compact):
            motion = False
    return {"motion_allowed": motion}


def _motion_permitted(permissions):
    return isinstance(permissions, dict) and permissions.get("motion_allowed") is True


def authorize_tool(tool_name, task_text, permissions):
    """Single pre-invocation authorization decision.

    The structured envelope permission is the authorization of record for
    motion Tools; the text scan only ever tightens (conflict fails closed).
    Returns None to allow, otherwise a rejection reason.
    """
    restriction = task_tool_restriction(task_text, tool_name)
    if restriction == "TASK_FORBIDS_TOOL_CALLS":
        return restriction
    if tool_name in MOTION_TOOLS:
        if not _motion_permitted(permissions):
            return "MOTION_NOT_ALLOWED"
        if restriction:
            return restriction
    return None


def classify_observation(tool_name, observation):
    """A returned string alone is not evidence of execution success."""
    if not isinstance(observation, str):
        return "UNVERIFIED", "non_string_observation", {}
    try:
        payload = json.loads(observation)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        if tool_name == "navigate_to_landmark" and payload.get("dry_run") is True:
            if payload.get("status") == "success":
                return "UNVERIFIED", "dry_run_plan_only", {
                    "plan_status": "success",
                    "handoff_goal_count": payload.get("handoff_goal_count"),
                }
            return "FAILED", payload.get("reason", "dry_run_rejected"), {}
        status = payload.get("motion_status") if tool_name in MOTION_TOOLS else payload.get("tool_status")
        if status in {"SUCCEEDED", "FAILED", "TIMEOUT"}:
            return status, payload.get("reason"), payload.get("evidence") or {}
    if tool_name in {"crack_detection", "object_detection"}:
        if (re.match(r"^检测到的.+的三维坐标为\([^)]*\)", observation)
                and (tool_name != "crack_detection" or "深度有效" in observation)):
            return "SUCCEEDED", "target_coordinates_observed", {"observation": observation[:500]}
        if "深度无效" in observation:
            return "UNVERIFIED", "target_depth_invalid", {}
        return "UNVERIFIED", "target_not_verified", {}
    if tool_name == "reasoning_calculation" and re.search(r"计算后的(?:多个)?目标坐标为", observation):
        return "SUCCEEDED", "calculation_result_observed", {}
    return "UNVERIFIED", "no_completion_evidence", {}


def validate_completion(task_text, trace, answer, permissions=None):
    """Conservative verifier for the currently supported task vocabulary."""
    failures = [e for e in trace if e.get("tool_status") in {"FAILED", "TIMEOUT"}]
    if failures:
        return {"status": "failed", "reason": "tool_failed_or_timed_out",
                "unmet_requirements": [f"{e['tool']}:{e.get('reason')}" for e in failures]}
    prohibited = [authorize_tool(e.get("tool"), task_text, permissions) for e in trace]
    prohibited = [reason for reason in prohibited if reason]
    if prohibited:
        return {"status": "failed", "reason": prohibited[0],
                "unmet_requirements": ["forbidden_tool_called"]}

    required = set()
    positive = re.sub(r"(?:禁止|不要)[^。；;,，]*", "", task_text)
    if "裂缝" in positive:
        required.add("crack_detection")
    if _POSITION_QUERY_RE.search(positive):
        required.add("get_current_position")
    if re.search(r"目标检测|检测物体", positive):
        required.add("object_detection")
    if re.search(r"降落|着陆|落地", positive):
        required.add("land")
    if re.search(r"姿态|航向|偏航|俯仰|横滚", positive):
        required.add("attitude_control")
    landmark_navigation = r"(?:飞到|飞至|飞往|飞向|前往|移动到|到达|导航到)[^。；;,，]*?内侧诊室"
    if re.search(landmark_navigation, positive):
        required.add("navigate_to_landmark")
    position_task = re.sub(landmark_navigation, "", positive)
    if re.search(r"飞到|飞至|前往|移动到|到达|位置控制|控制[^。；]*目标点", position_task):
        required.add("position_control")
    if re.search(r"悬停|起飞", positive):
        required.add("hover")
    if re.search(r"计算|求(?:出|取|解)", positive) and not re.search(r"飞到|飞至|前往", positive):
        required.add("reasoning_calculation")
    unmet = [name for name in sorted(required) if not any(
        e.get("tool") == name and e.get("tool_status") == "SUCCEEDED" for e in trace
    )]
    coordinate_matches = re.findall(
        r"(?:坐标|目标点)\s*(?:为|到|至|是)?\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*"
        r"([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
        positive,
    )
    if len(coordinate_matches) > 1 and "position_control" in required:
        unmet.append("multiple_coordinate_targets_unsupported")
    elif coordinate_matches and "position_control" in required:
        target_position = [float(value) for value in coordinate_matches[0]]
        reached = any(
            e.get("tool") == "position_control" and e.get("tool_status") == "SUCCEEDED"
            and isinstance(e.get("evidence", {}).get("position"), list)
            and len(e["evidence"]["position"]) == 3
            and math.dist(target_position, e["evidence"]["position"]) <= 0.2
            for e in trace
        )
        if not reached:
            unmet.append("specified_position_not_verified")
    altitude_matches = re.findall(
        r"(?:高度(?:约|为|到|至)?|起飞至|上升至|升至|飞至|飞到|悬停在)\s*"
        r"([-+]?\d+(?:\.\d+)?)\s*(?:米|m)", positive
    )
    if len(set(altitude_matches)) > 1:
        unmet.append("multiple_altitude_targets_unsupported")
    elif altitude_matches:
        target_altitude = float(altitude_matches[0])
        reached_altitude = any(
            e.get("tool") in MOTION_TOOLS and e.get("tool_status") == "SUCCEEDED"
            and isinstance(e.get("evidence", {}).get("position"), list)
            and len(e["evidence"]["position"]) == 3
            and abs(e["evidence"]["position"][2] - target_altitude) <= 0.2
            for e in trace
        )
        if not reached_altitude:
            unmet.append("specified_altitude_not_verified")
    angle_labels = {
        "yaw": r"航向角|偏航角|yaw",
        "pitch": r"俯仰角|pitch",
        "roll": r"横滚角|滚转角|roll",
    }
    for name, labels in angle_labels.items():
        matches = re.findall(
            rf"(?:{labels})\s*(?:调整到|调到|到|至|为|=)?\s*"
            r"([-+]?\d+(?:\.\d+)?)\s*(?:度|°)?", positive,
            flags=re.IGNORECASE,
        )
        if len(set(matches)) > 1:
            unmet.append(f"multiple_{name}_targets_unsupported")
        elif matches:
            target_angle = math.radians(float(matches[0]))
            reached_angle = any(
                e.get("tool") == "attitude_control" and e.get("tool_status") == "SUCCEEDED"
                and isinstance(e.get("evidence", {}).get(name), (int, float))
                and abs(math.atan2(math.sin(target_angle - e["evidence"][name]),
                                   math.cos(target_angle - e["evidence"][name]))) <= 0.05
                for e in trace
            )
            if not reached_angle:
                unmet.append(f"specified_{name}_not_verified")
    unverified_effects = [e["tool"] for e in trace if
                          e.get("tool") in UAV_FIELDS and e.get("tool_status") != "SUCCEEDED"]
    unmet.extend(f"{name}:not_verified" for name in unverified_effects)
    if not required and trace:
        unmet.append("task_semantics_not_supported")
    if not required and not trace and not re.search(r"[?？]|什么|如何|解释|请回答", task_text):
        unmet.append("task_semantics_not_supported")
    if not answer:
        unmet.append("answer_missing")
    return {"status": "success" if not unmet else "running",
            "reason": "requirements_verified" if not unmet else "requirements_unverified",
            "unmet_requirements": unmet}
