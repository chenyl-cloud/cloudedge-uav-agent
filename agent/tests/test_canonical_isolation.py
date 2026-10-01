"""Offline protocol, identity and motion lifecycle regressions."""

import json
import os
import subprocess
import sys
import unittest
from unittest import mock


AGENT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Multi-DroneAgent")
sys.path.insert(0, AGENT_DIR)
os.environ.setdefault("DASHSCOPE_API_KEY", "offline-placeholder")

import agent_contracts as contracts
import agent_master
import agent_slave
import tools as agent_tools
from langchain_core.messages import AIMessage, HumanMessage
from state import DroneState


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class ProtocolTests(unittest.TestCase):
    def test_batch_task_ids_dedup_and_timeout(self):
        clock = FakeClock()
        task = contracts.make_task("batch-one", "iris_0", "解释状态")
        tracker = contracts.BatchTracker("batch-one", {"iris_0": task}, 5, clock)
        valid = contracts.make_completion(
            task, "success", "完成", None, [], [], {"status": "success"}
        )
        self.assertEqual(tracker.accept("iris_0", {**valid, "batch_id": "old"}), "wrong_batch")
        self.assertEqual(tracker.accept("iris_1", valid), "wrong_drone")
        self.assertEqual(tracker.accept("iris_0", {**valid, "task_id": "other"}), "wrong_task")
        self.assertEqual(tracker.accept("iris_0", {**valid, "validation": {"status": "failed"}}),
                         "unverified_success")
        self.assertEqual(tracker.accept("iris_0", json.dumps(valid)), "accepted")
        self.assertEqual(tracker.accept("iris_0", valid), "duplicate")
        self.assertEqual(tracker.summary()["status"], "SUCCESS")
        second = contracts.BatchTracker("batch-two", {"iris_0": task}, 5, clock)
        clock.value = 6.0
        self.assertEqual(second.accept("iris_0", valid), "late")
        self.assertEqual(second.summary()["status"], "TIMEOUT")

    def test_slave_task_envelope_rejects_wrong_address_and_duplicate(self):
        agent_slave.bind_vehicle_id(0)
        task = contracts.make_task("batch-test", "iris_0", "解释状态？")
        self.assertEqual(contracts.parse_task(json.dumps(task), "iris_0")["task_id"], task["task_id"])
        with self.assertRaises(ValueError):
            contracts.parse_task(json.dumps(task), "iris_1")
        before = agent_slave.task_queue.qsize()
        message = type("Message", (), {"data": json.dumps(task)})()
        agent_slave.task_callback(message)
        agent_slave.task_callback(message)
        self.assertEqual(agent_slave.task_queue.qsize(), before + 1)
        agent_slave.task_queue.get_nowait()
        agent_slave.task_queue.task_done()


class IdentityTests(unittest.TestCase):
    def test_explicit_no_tool_task_rejects_before_invocation(self):
        agent_slave.bind_vehicle_id(0)
        for name in ("communication", "hover"):
            fake_tool = mock.Mock()
            fake_tool.name = name
            args = {"drone_type": "iris", "drone_num": 0} if name == "communication" else {"drone_num": 0}
            state = DroneState(messages=[AIMessage(content=(
                'Action: ' + json.dumps({"action": name, "action_input": args})
            ))])
            state.history.append({"type": "task_context", "task":
                                  "0号无人机保持待机状态，不执行任何工具调用、移动或飞行任务"})
            with mock.patch.object(agent_slave, "tools", [fake_tool]):
                agent_slave.call_tool(state)
            fake_tool.invoke.assert_not_called()
            trace = agent_slave._execution_trace(state.history)[0]
            self.assertEqual(trace["gate_decision"], "REJECT")
            self.assertEqual(trace["reason"], "TASK_FORBIDS_TOOL_CALLS")
            self.assertEqual(agent_slave._final_validation(state.history)["status"], "failed")

    def test_no_motion_task_allows_nonmotion_but_rejects_hover(self):
        self.assertIsNone(contracts.task_tool_restriction("不要移动", "communication"))
        self.assertEqual(contracts.task_tool_restriction("不要移动", "hover"),
                         "TASK_FORBIDS_MOTION")
        self.assertEqual(contracts.task_tool_restriction("No tools, no flight", "hover"),
                         "TASK_FORBIDS_TOOL_CALLS")
        self.assertEqual(contracts.validate_completion(
            "不执行任何工具调用、移动或飞行任务",
            [{"tool": "communication", "tool_status": "SUCCEEDED"}], "已待命"
        )["status"], "failed")

    def test_explicit_other_uav_is_rejected_before_tool_invocation(self):
        agent_slave.bind_vehicle_id(0)
        fake_tool = mock.Mock()
        fake_tool.name = "hover"
        state = DroneState(messages=[AIMessage(
            content='Action: {"action": "hover", "action_input": {"drone_num": 1}}'
        )])
        with mock.patch.object(agent_slave, "tools", [fake_tool]):
            agent_slave.call_tool(state)
        fake_tool.invoke.assert_not_called()
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["reason"], "UAV_ID_MISMATCH")
        self.assertEqual(trace["gate_decision"], "REJECT")
        self.assertEqual(agent_slave._final_validation(state.history)["status"], "failed")
        with mock.patch.object(agent_slave, "llm_with_tools", mock.Mock()) as llm:
            agent_slave.call_model(state)
        llm.invoke.assert_not_called()

    def test_identity_injection_only_for_missing_field(self):
        self.assertEqual(contracts.resolve_tool_identity("communication", {}, 0)[0],
                         {"drone_type": "iris", "drone_num": 0})
        self.assertEqual(contracts.resolve_tool_identity("position_control", {"x": 1}, 0)[0],
                         {"x": 1, "drone_num": 0})
        self.assertEqual(contracts.resolve_tool_identity("communication", {
            "drone_type": "quad", "drone_num": 0}, 0)[1], "UAV_ID_MISMATCH")
        self.assertEqual(contracts.resolve_tool_identity("lidar_localization", {
            "drone_name": "iris_1"}, 0)[1], "UAV_ID_MISMATCH")
        self.assertEqual(contracts.resolve_tool_identity("avoidance_fly", {}, 0)[1], "TOOL_NOT_READY")
        with self.assertRaises(RuntimeError):
            agent_slave.bind_vehicle_id(1)

    def test_verified_motion_trace_preserves_operation_id(self):
        agent_slave.bind_vehicle_id(0)
        fake_tool = mock.Mock()
        fake_tool.name = "position_control"
        fake_tool.invoke.return_value = json.dumps({
            "motion_status": "SUCCEEDED", "operation_id": "op-123",
            "tool": "position_control", "drone_num": 0,
            "exit_code": 0, "reason": "position_verified",
            "evidence": {"position": [1.0, 0.0, 1.0]},
        })
        state = DroneState(messages=[AIMessage(content=(
            'Action: {"action": "position_control", '
            '"action_input": {"drone_num": 0, "x": 1, "y": 0, "z": 1}}'
        ))])
        state.history.append({"type": "task_context", "task": "0号无人机飞到坐标(1, 0, 1)",
                              "permissions": {"motion_allowed": True}})
        with mock.patch.object(agent_slave, "tools", [fake_tool]):
            agent_slave.call_tool(state)
        fake_tool.invoke.assert_called_once()
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["operation_id"], "op-123")
        self.assertEqual(trace["tool_status"], "SUCCEEDED")

    def test_wrong_uav_motion_receipt_fails(self):
        agent_slave.bind_vehicle_id(0)
        fake_tool = mock.Mock()
        fake_tool.name = "hover"
        fake_tool.invoke.return_value = json.dumps({
            "motion_status": "SUCCEEDED", "operation_id": "wrong-uav",
            "tool": "hover", "drone_num": 1, "exit_code": 0,
        })
        state = DroneState(messages=[AIMessage(content=(
            'Action: {"action": "hover", "action_input": {"drone_num": 0}}'
        ))])
        state.history.append({"type": "task_context", "task": "0号无人机起飞并悬停",
                              "permissions": {"motion_allowed": True}})
        with mock.patch.object(agent_slave, "tools", [fake_tool]):
            agent_slave.call_tool(state)
        self.assertEqual(agent_slave._execution_trace(state.history)[0]["reason"],
                         "motion_receipt_mismatch")

    def test_plain_return_does_not_mean_success(self):
        self.assertEqual(contracts.classify_observation("communication", "无人机通信已建立")[0],
                         "UNVERIFIED")
        self.assertEqual(contracts.classify_observation(
            "crack_detection", "未能检测到有效目标或提取坐标/方向信息。"
        )[0], "UNVERIFIED")
        self.assertEqual(contracts.classify_observation(
            "crack_detection", "未能检测到有效目标。原始输出: 检测到的裂缝的三维坐标为(1, 2, 3)"
        )[0], "UNVERIFIED")
        self.assertEqual(contracts.validate_completion("搜索裂缝", [], "已经完成")["status"],
                         "running")
        self.assertIn("specified_position_not_verified", contracts.validate_completion(
            "飞到坐标(1, 2, 1)", [{"tool": "position_control", "tool_status": "SUCCEEDED",
                                  "evidence": {"position": [0, 0, 1]}}], "完成",
            {"motion_allowed": True}
        )["unmet_requirements"])
        self.assertNotIn("position_control", contracts.validate_completion(
            "请计算坐标(1, 2, 3)的距离？", [], "距离是 3 米"
        )["unmet_requirements"])
        self.assertIn("specified_altitude_not_verified", contracts.validate_completion(
            "飞到高度2米", [{"tool": "position_control", "tool_status": "SUCCEEDED",
                             "evidence": {"position": [0, 0, 1]}}], "完成",
            {"motion_allowed": True}
        )["unmet_requirements"])
        self.assertIn("specified_yaw_not_verified", contracts.validate_completion(
            "调整航向角到90度", [{"tool": "attitude_control", "tool_status": "SUCCEEDED",
                                  "evidence": {"yaw": 0.0}}], "完成",
            {"motion_allowed": True}
        )["unmet_requirements"])


class PermissionContractTests(unittest.TestCase):
    INCIDENT_STANDBY = ("0号无人机保持待机状态，不执行任何工具调用、移动或飞行任务，"
                        "原地待命并准备接收后续指令")
    INCIDENT_POSITION_QUERY = "让0号无人机查询并报告当前位置信息，不要执行任何运动。"
    NO_MOVE_VARIANTS = ["不要移动", "不得飞行", "report position, do not move"]

    def test_hospital_navigation_no_takeoff_rejected_before_invoke(self):
        task = "让0号无人机前往医院内侧诊室，但不要起飞。"
        permissions = contracts.derive_task_permissions(task)
        self.assertEqual(permissions, {"motion_allowed": False})
        self.assertEqual(contracts.authorize_tool(
            "navigate_to_landmark", task, permissions), "MOTION_NOT_ALLOWED")
        self.assertEqual(contracts.UAV_FIELDS["navigate_to_landmark"], "drone_num")
        agent_slave.bind_vehicle_id(0)
        fake_tool = mock.Mock()
        fake_tool.name = "navigate_to_landmark"
        state = DroneState(messages=[AIMessage(content="Action: " + json.dumps({
            "action": "navigate_to_landmark",
            "action_input": {"drone_num": 0, "landmark": "内侧诊室"},
        }))])
        state.history.append({"type": "task_context", "task": task,
                              "permissions": permissions})
        with mock.patch.object(agent_slave, "tools", [fake_tool]):
            agent_slave.call_tool(state)
        fake_tool.invoke.assert_not_called()
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["gate_decision"], "REJECT")
        self.assertEqual(trace["reason"], "MOTION_NOT_ALLOWED")

    def test_incident_and_variant_texts_fail_closed(self):
        for text in [self.INCIDENT_STANDBY, self.INCIDENT_POSITION_QUERY,
                     *self.NO_MOVE_VARIANTS]:
            permissions = contracts.derive_task_permissions(text)
            self.assertEqual(permissions, {"motion_allowed": False}, text)
            for tool_name in sorted(contracts.MOTION_TOOLS):
                self.assertIsNotNone(
                    contracts.authorize_tool(tool_name, text, permissions),
                    (text, tool_name))
        self.assertIsNone(contracts.authorize_tool(
            "get_current_position", self.INCIDENT_POSITION_QUERY, {"motion_allowed": False}))
        self.assertIsNone(contracts.authorize_tool(
            "get_current_position", "report position, do not move",
            {"motion_allowed": False}))
        self.assertEqual(contracts.authorize_tool(
            "get_current_position", self.INCIDENT_STANDBY, {"motion_allowed": False}),
            "TASK_FORBIDS_TOOL_CALLS")

    def test_motion_permission_requires_positive_intent(self):
        self.assertEqual(contracts.derive_task_permissions("0号无人机起飞并悬停至2米"),
                         {"motion_allowed": True})
        self.assertIsNone(contracts.authorize_tool(
            "hover", "0号无人机起飞并悬停至2米", {"motion_allowed": True}))
        self.assertEqual(contracts.derive_task_permissions("解释状态？"),
                         {"motion_allowed": False})
        self.assertEqual(contracts.derive_task_permissions(None),
                         {"motion_allowed": False})
        self.assertEqual(contracts.derive_task_permissions("  "),
                         {"motion_allowed": False})
        # 用户级禁令否决子任务中 LLM 新增的运动意图
        self.assertEqual(
            contracts.derive_task_permissions(self.INCIDENT_POSITION_QUERY,
                                              "0号无人机飞到坐标(1,2,3)"),
            {"motion_allowed": False})
        # 信封被篡改为允许运动时，文本禁令仍 fail-closed
        self.assertEqual(
            contracts.authorize_tool("hover", "不要移动", {"motion_allowed": True}),
            "TASK_FORBIDS_MOTION")

    def test_envelope_permission_roundtrip_and_tamper_fail_closed(self):
        task = contracts.make_task(
            "batch-p", "iris_0", self.INCIDENT_POSITION_QUERY,
            contracts.derive_task_permissions(self.INCIDENT_POSITION_QUERY))
        parsed = contracts.parse_task(json.dumps(task), "iris_0")
        self.assertEqual(parsed["permissions"], {"motion_allowed": False})
        missing = {key: value for key, value in task.items() if key != "permissions"}
        with self.assertRaises(ValueError):
            contracts.parse_task(json.dumps(missing), "iris_0")
        for bad in (None, "yes", 1, 0, [], {"motion_allowed": "yes"},
                    {"motion_allowed": 1}):
            tampered = dict(task, permissions=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                contracts.parse_task(json.dumps(tampered), "iris_0")
        self.assertEqual(
            contracts.make_task("batch-p", "iris_0", "任务",
                                {"motion_allowed": "yes"})["permissions"],
            {"motion_allowed": False})
        self.assertEqual(
            contracts.make_task("batch-p", "iris_0", "任务")["permissions"],
            {"motion_allowed": False})

    def test_no_motion_envelope_rejects_every_motion_tool_before_invoke(self):
        agent_slave.bind_vehicle_id(0)
        tool_args = {
            "hover": {"drone_num": 0},
            "position_control": {"drone_num": 0, "x": 1, "y": 2, "z": 1},
            "attitude_control": {"drone_num": 0, "yaw": 0, "pitch": 0, "roll": 0},
            "land": {"drone_num": 0},
        }
        for name, args in tool_args.items():
            fake_tool = mock.Mock()
            fake_tool.name = name
            state = DroneState(messages=[AIMessage(
                content="Action: " + json.dumps({"action": name, "action_input": args})
            )])
            state.history.append({"type": "task_context",
                                  "task": self.INCIDENT_POSITION_QUERY,
                                  "permissions": {"motion_allowed": False}})
            with mock.patch.object(agent_slave, "tools", [fake_tool]):
                agent_slave.call_tool(state)
            fake_tool.invoke.assert_not_called()
            trace = agent_slave._execution_trace(state.history)[0]
            self.assertEqual(trace["gate_decision"], "REJECT")
            self.assertEqual(trace["reason"], "MOTION_NOT_ALLOWED")

    def test_position_query_tool_is_read_only(self):
        evidence = {"position": [1.0, 2.0, 0.5], "yaw": 0.1, "pose_age_seconds": 0.2,
                    "mode": "AUTO.LOITER", "armed": False, "landed_state": 1}
        with mock.patch.object(agent_tools, "_snapshot", return_value=evidence), \
             mock.patch.object(agent_tools.subprocess, "Popen") as popen:
            result = json.loads(agent_tools.get_current_position.invoke({"drone_num": 0}))
        self.assertEqual(result["tool_status"], "SUCCEEDED")
        self.assertEqual(result["evidence"]["position"], [1.0, 2.0, 0.5])
        popen.assert_not_called()
        with mock.patch.object(agent_tools, "_snapshot",
                               return_value={"pose_error": "stale_pose"}):
            result = json.loads(agent_tools.get_current_position.invoke({"drone_num": 0}))
        self.assertEqual(result["tool_status"], "FAILED")
        self.assertEqual(result["reason"], "fresh_position_unavailable")
        self.assertEqual(contracts.resolve_tool_identity("get_current_position", {}, 0),
                         ({"drone_num": 0}, None))

    def test_position_query_has_legitimate_success_path(self):
        trace = [{"tool": "get_current_position", "tool_status": "SUCCEEDED",
                  "evidence": {"position": [1.0, 2.0, 0.5]}}]
        verdict = contracts.validate_completion(
            self.INCIDENT_POSITION_QUERY, trace, "0号无人机当前位置为(1.0, 2.0, 0.5)",
            {"motion_allowed": False})
        self.assertEqual(verdict["status"], "success")
        verdict = contracts.validate_completion(
            "report position, do not move", trace, "current position is (1.0, 2.0, 0.5)",
            {"motion_allowed": False})
        self.assertEqual(verdict["status"], "success")
        missing = contracts.validate_completion(
            self.INCIDENT_POSITION_QUERY, [], "位置是(1,2,0.5)", {"motion_allowed": False})
        self.assertNotEqual(missing["status"], "success")
        self.assertIn("get_current_position", missing["unmet_requirements"])

    def test_motion_task_positive_control_still_allowed(self):
        agent_slave.bind_vehicle_id(0)
        text = "0号无人机起飞并悬停至2米"
        task = contracts.parse_task(json.dumps(contracts.make_task(
            "batch-m", "iris_0", text, contracts.derive_task_permissions(text))), "iris_0")
        self.assertTrue(task["permissions"]["motion_allowed"])
        fake_tool = mock.Mock()
        fake_tool.name = "hover"
        fake_tool.invoke.return_value = json.dumps({
            "motion_status": "SUCCEEDED", "operation_id": "op-pos", "tool": "hover",
            "drone_num": 0, "exit_code": 0, "reason": "hover_state_verified",
            "evidence": {"position": [0.0, 0.0, 2.0]}})
        state = DroneState(messages=[AIMessage(
            content='Action: {"action": "hover", "action_input": {"drone_num": 0}}')])
        state.history.append({"type": "task_context", "task": task["task"],
                              "permissions": task["permissions"]})
        with mock.patch.object(agent_slave, "tools", [fake_tool]):
            agent_slave.call_tool(state)
        fake_tool.invoke.assert_called_once()
        self.assertEqual(agent_slave._execution_trace(state.history)[0]["tool_status"],
                         "SUCCEEDED")


class MotionTests(unittest.TestCase):
    def test_same_uav_lock_rejects_overlap(self):
        with mock.patch.object(agent_tools.fcntl, "flock", side_effect=BlockingIOError), \
             mock.patch.object(agent_tools.subprocess, "Popen") as popen:
            result = json.loads(agent_tools.run_motion("position_control", 0, ["position.py"]))
        self.assertEqual(result["motion_status"], "FAILED")
        self.assertEqual(result["reason"], "same_uav_motion_already_running")
        popen.assert_not_called()

    def test_hover_pty_supports_termios_without_gnome(self):
        with mock.patch.object(agent_tools, "_verify_motion", return_value=(
            "SUCCEEDED", "isolated_termios_check", {}
        )):
            result = json.loads(agent_tools.run_motion(
                "hover", 0, ["-c", "import sys,termios; termios.tcgetattr(sys.stdin)"]
            ))
        self.assertEqual(result["motion_status"], "SUCCEEDED")
        self.assertEqual(result["exit_code"], 0)

    def test_hover_uses_pty_and_verified_result(self):
        process = mock.Mock(pid=12345, returncode=0)
        process.communicate.return_value = ("", "")
        with mock.patch.object(agent_tools.subprocess, "Popen", return_value=process) as popen, \
             mock.patch.object(agent_tools, "_verify_motion", return_value=(
                 "SUCCEEDED", "hover_state_verified", {"position": [0, 0, 1]}
             )):
            result = json.loads(agent_tools.run_motion("hover", 0, ["hover.py", "0"]))
        self.assertEqual(result["motion_status"], "SUCCEEDED")
        self.assertIsInstance(popen.call_args.kwargs["stdin"], int)

    def test_position_nonzero_and_timeout_fail_closed(self):
        process = mock.Mock(pid=12345, returncode=4)
        process.communicate.return_value = ("", "")
        with mock.patch.object(agent_tools.subprocess, "Popen", return_value=process), \
             mock.patch.object(agent_tools, "_verify_motion") as verify:
            result = json.loads(agent_tools.run_motion("position_control", 0, ["position.py"]))
        self.assertEqual(result["motion_status"], "FAILED")
        verify.assert_not_called()
        process.communicate.side_effect = [subprocess.TimeoutExpired("position.py", 1), ("", "")]
        with mock.patch.object(agent_tools.subprocess, "Popen", return_value=process), \
             mock.patch.object(agent_tools.os, "killpg") as killpg:
            result = json.loads(agent_tools.run_motion("position_control", 0, ["position.py"]))
        self.assertEqual(result["motion_status"], "TIMEOUT")
        killpg.assert_called_once()

    def test_mavros_position_attitude_hover_and_land_verifiers(self):
        valid = {"connected": True, "armed": True, "mode": "OFFBOARD",
                 "position": [1.0, 0.0, 1.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        with mock.patch.object(agent_tools, "_snapshot", return_value=valid):
            self.assertEqual(agent_tools._verify_motion(
                "position_control", 0, [1.1, 0.0, 1.0]
            )[0], "SUCCEEDED")
            self.assertEqual(agent_tools._verify_motion(
                "position_control", 0, [3.0, 0.0, 1.0]
            )[0], "FAILED")
            self.assertEqual(agent_tools._verify_motion(
                "attitude_control", 0, {"yaw": 0.01, "pitch": 0.0, "roll": 0.0}
            )[0], "SUCCEEDED")
            self.assertEqual(agent_tools._verify_motion(
                "attitude_control", 0, {"yaw": 1.0, "pitch": 0.0, "roll": 0.0}
            )[0], "FAILED")
        with mock.patch.object(agent_tools, "_snapshot", side_effect=[valid, valid]), \
             mock.patch.object(agent_tools.time, "sleep"):
            self.assertEqual(agent_tools._verify_motion("hover", 0, None)[0], "SUCCEEDED")
        landed = {"connected": True, "armed": False,
                  "landed_state": agent_tools.ExtendedState.LANDED_STATE_ON_GROUND}
        with mock.patch.object(agent_tools, "_snapshot", return_value=landed):
            self.assertEqual(agent_tools._verify_motion("land", 0, None)[0], "SUCCEEDED")

    def test_stale_pose_cannot_verify_motion(self):
        stale_pose = mock.Mock()
        stale_pose.header.stamp.to_sec.return_value = 1.0
        stale_state = mock.Mock(connected=True, armed=True, mode="OFFBOARD")
        with mock.patch.object(agent_tools.rospy, "wait_for_message",
                               side_effect=[stale_pose, stale_state, mock.Mock(landed_state=2)]), \
             mock.patch.object(agent_tools.rospy.Time, "now", return_value=mock.Mock(
                 to_sec=mock.Mock(return_value=100.0)
             )):
            evidence = agent_tools._snapshot(0)
        self.assertEqual(evidence["pose_error"], "stale_pose")
        self.assertNotIn("position", evidence)


class QwenOfflineTests(unittest.TestCase):
    def test_master_main_publishes_versioned_task_and_accepts_only_matching_completion(self):
        callbacks = {}
        published = []

        class Publisher:
            def __init__(self, topic, *_args, **_kwargs):
                self.drone_id = topic.split("/")[1]

            def get_num_connections(self):
                return 1

            def publish(self, message):
                task = json.loads(message.data)
                published.append(task)
                completion = contracts.make_completion(
                    task, "success", "完成", None, [], [], {"status": "success"}
                )
                callbacks[self.drone_id](type("Message", (), {
                    "data": json.dumps(completion)
                })())

        def subscribe(topic, _message_type, callback, **_kwargs):
            callbacks[topic.split("/")[1]] = callback
            return mock.Mock()

        with mock.patch.object(agent_master.rospy, "Publisher", side_effect=Publisher), \
             mock.patch.object(agent_master.rospy, "Subscriber", side_effect=subscribe), \
             mock.patch.object(agent_master.rospy, "init_node"), \
             mock.patch.object(agent_master.rospy, "sleep"), \
             mock.patch.object(agent_master.rospy, "is_shutdown", return_value=False), \
             mock.patch.object(agent_master.rospy, "Rate", return_value=mock.Mock()), \
             mock.patch.object(agent_master, "decompose_task", return_value={
                 "iris_0": "解释状态？"
             }), \
             mock.patch("builtins.input", side_effect=["解释状态？", "exit"]), \
             mock.patch("builtins.print") as printed:
            agent_master.main()
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["protocol_version"], contracts.PROTOCOL_VERSION)
        self.assertEqual(published[0]["permissions"], {"motion_allowed": False})
        self.assertTrue(published[0]["batch_id"])
        self.assertTrue(published[0]["task_id"])
        self.assertTrue(any("BATCH_STATUS=SUCCESS" in str(call) for call in printed.call_args_list))

    def test_master_and_slave_message_flow_without_network(self):
        self.assertEqual(agent_master.llm_product, "Qwen_User")
        self.assertEqual(agent_slave.llm_product, "Qwen_User")
        self.assertEqual(agent_tools.llm_product, "Qwen_User")
        with mock.patch.object(agent_master, "master_llm", mock.Mock(
            invoke=mock.Mock(return_value=mock.Mock(content='{"iris_0": "解释状态？"}'))
        )):
            self.assertEqual(agent_master.decompose_task("解释状态？"), {"iris_0": "解释状态？"})
        agent_slave.bind_vehicle_id(0)
        state = DroneState(messages=[HumanMessage(content="解释状态？")])
        state.history.append({"type": "task_context", "task": "解释状态？"})
        with mock.patch.object(agent_slave, "llm_with_tools", mock.Mock(
            invoke=mock.Mock(return_value=mock.Mock(
                content="Thought: 状态解释\nAnswer: 当前处于待命状态"
            ))
        )):
            state = agent_slave.call_model(state)
        self.assertEqual(agent_slave.should_continue(state), "finalize")
        state = agent_slave.finalize(state)
        self.assertEqual(state.final_answer, "当前处于待命状态")
        self.assertEqual(agent_slave.route_after_finalize(state), "end")
        self.assertEqual(agent_slave._final_validation(state.history)["status"], "success")


class FinalizeNodeTests(unittest.TestCase):
    def test_successful_answer_returns_non_none_final_answer_through_graph(self):
        agent_slave.bind_vehicle_id(0)
        answer = "当前处于待命状态"
        with mock.patch.object(agent_slave, "llm_with_tools", mock.Mock(
            invoke=mock.Mock(return_value=mock.Mock(
                content=f"Thought: 状态解释\nAnswer: {answer}"
            ))
        )):
            result, history, _memory = agent_slave.process_natural_language(
                "解释状态？", vehicle_id=0, permissions={"motion_allowed": False})
        self.assertIsNotNone(result)
        self.assertEqual(result, answer)
        self.assertEqual(agent_slave._final_validation(history)["status"], "success")
        validations = [entry for entry in history
                       if isinstance(entry, dict)
                       and entry.get("type") == "completion_validation"]
        self.assertEqual(len(validations), 1)

    def test_position_query_result_carried_through_graph(self):
        agent_slave.bind_vehicle_id(0)
        position_json = json.dumps({
            "tool_status": "SUCCEEDED", "reason": "current_position_observed",
            "evidence": {"position": [1.0, 2.0, 0.5], "yaw": 0.0}})
        responses = [
            mock.Mock(content='Thought: 只读查询位置\nAction: {"action": '
                              '"get_current_position", "action_input": {"drone_num": 0}}'),
            mock.Mock(content="Thought: 已获得位置\nAnswer: 0号无人机当前位置为(1.0, 2.0, 0.5)"),
        ]
        fake_tool = mock.Mock()
        fake_tool.name = "get_current_position"
        fake_tool.invoke.return_value = position_json
        with mock.patch.object(agent_slave, "llm_with_tools",
                               mock.Mock(invoke=mock.Mock(side_effect=responses))), \
             mock.patch.object(agent_slave, "tools", [fake_tool]):
            result, history, _memory = agent_slave.process_natural_language(
                "让0号无人机查询并报告当前位置信息，不要执行任何运动。",
                vehicle_id=0, permissions={"motion_allowed": False})
        fake_tool.invoke.assert_called_once()
        self.assertEqual(result, "0号无人机当前位置为(1.0, 2.0, 0.5)")
        trace = agent_slave._execution_trace(history)
        self.assertEqual([entry["tool"] for entry in trace], ["get_current_position"])
        self.assertEqual(trace[0]["tool_status"], "SUCCEEDED")
        self.assertEqual(agent_slave._final_validation(history)["status"], "success")

    def test_unverifiable_answer_does_not_write_final_answer(self):
        agent_slave.bind_vehicle_id(0)
        bad_answer = "裂缝已找到"
        with mock.patch.object(agent_slave, "llm_with_tools", mock.Mock(
            invoke=mock.Mock(return_value=mock.Mock(
                content=f"Thought: 直接回答\nAnswer: {bad_answer}"
            ))
        )):
            result, history, _memory = agent_slave.process_natural_language(
                "搜索裂缝", vehicle_id=0, permissions={"motion_allowed": True})
        self.assertNotEqual(result, bad_answer)
        self.assertEqual(result, "达到最大思考步数，未完成指令")
        self.assertEqual(agent_slave._final_validation(history)["status"], "failed")
        self.assertEqual(agent_slave._final_validation(history)["reason"],
                         "max_steps_exhausted")


if __name__ == "__main__":
    unittest.main()
