"""Offline navigation Tool adapter and canonical completion contracts.

Every navigation execution is mocked; no ROS master, FCU, or model is used.
"""

import ast
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest import mock


AGENT_DIR = Path(__file__).resolve().parents[1] / "Multi-DroneAgent"
sys.path.insert(0, str(AGENT_DIR))
os.environ.setdefault("DASHSCOPE_API_KEY", "offline-placeholder")

import agent_contracts as contracts
import agent_slave
import tools as agent_tools
from langchain_core.messages import AIMessage
from state import DroneState


TASK = "让0号无人机前往医院内侧诊室。"
SUCCESS = {
    "status": "success", "reason": "HANDOFF_ROUTE_COMPLETED_AND_LANDED",
    "mission_id": "offline-navigation", "run_dir": "/tmp/offline-navigation",
    "route_path": "/tmp/offline-navigation/world_path.json",
    "handoff_goal_count": 7, "result_path": "/tmp/offline-navigation/result.json",
}


def navigation_tool():
    return next(tool for tool in agent_tools.tools
                if tool.name == "navigate_to_landmark")


def task_state(text=TASK, permissions=None, drone_num=0):
    action = {"action": "navigate_to_landmark", "action_input": {
        "drone_num": drone_num, "landmark": "内侧诊室",
    }}
    state = DroneState(messages=[AIMessage(content="Action: " + json.dumps(
        action, ensure_ascii=False))])
    state.history.append({"type": "task_context", "task": text,
                          "permissions": permissions if permissions is not None
                          else contracts.derive_task_permissions(text)})
    return state


class NavigationRegistrationTests(unittest.TestCase):
    def test_schema_exposes_only_uav_and_landmark(self):
        tool = navigation_tool()
        self.assertIs(tool, next(item for item in agent_slave.tools
                                 if item.name == tool.name))
        self.assertEqual(set(tool.args), {"drone_num", "landmark"})
        self.assertEqual(tool.args["drone_num"]["type"], "integer")
        self.assertEqual(tool.args["landmark"]["type"], "string")
        schema = tool.get_input_schema().model_json_schema()
        self.assertEqual(set(schema["required"]), {"drone_num", "landmark"})
        self.assertIn(tool.name, contracts.MOTION_TOOLS)
        self.assertEqual(contracts.UAV_FIELDS[tool.name], "drone_num")

    def test_registration_does_not_import_navigation_runtime(self):
        script = (
            "import sys; from unittest import mock; import rospy; "
            "sys.path.insert(0, sys.argv[1]); "
            "guard = mock.patch.object(rospy, 'init_node', "
            "side_effect=AssertionError('ROS init during registration')); "
            "guard.start(); import tools; "
            "assert 'hospital_nav_runtime' not in sys.modules; "
            "assert any(t.name == 'navigate_to_landmark' for t in tools.tools)"
        )
        result = subprocess.run([sys.executable, "-c", script, str(AGENT_DIR)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_adapter_has_no_outer_lock_or_motion_runner(self):
        source = ast.parse((AGENT_DIR / "tools.py").read_text())
        nav = next(node for node in source.body
                   if isinstance(node, ast.FunctionDef)
                   and node.name == "navigate_to_landmark")
        forbidden = {"run_motion", "flock", "Popen", "init_node", "Publisher",
                     "wait_for_message", "ServiceProxy"}
        for node in ast.walk(nav):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                self.assertNotIn(name, forbidden)


class NavigationExecutorAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent_slave.bind_vehicle_id(0)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        runtime = ModuleType("hospital_nav_runtime")
        self.execute = mock.Mock(return_value=copy.deepcopy(SUCCESS))
        runtime.execute_navigation = self.execute
        stack.enter_context(mock.patch.dict(sys.modules, hospital_nav_runtime=runtime))
        self.guards = [stack.enter_context(mock.patch.object(
            agent_tools, "run_motion", side_effect=AssertionError("run_motion called"))),
            stack.enter_context(mock.patch.object(
                agent_tools.fcntl, "flock", side_effect=AssertionError("outer lock called"))),
            stack.enter_context(mock.patch.object(
                agent_tools.subprocess, "Popen", side_effect=AssertionError("process started")))]
        for name in ("init_node", "wait_for_message", "ServiceProxy", "Publisher"):
            self.guards.append(stack.enter_context(mock.patch.object(
                agent_tools.rospy, name, side_effect=AssertionError("ROS called"))))

    def tearDown(self):
        for guard in self.guards:
            guard.assert_not_called()

    def _invoke(self):
        return json.loads(navigation_tool().invoke(
            {"drone_num": 0, "landmark": "内侧诊室"}))

    def test_success_receipt_preserves_executor_provenance(self):
        receipt = self._invoke()
        self.execute.assert_called_once_with(0, "内侧诊室")
        self.assertEqual(receipt["motion_status"], "SUCCEEDED")
        self.assertEqual(receipt["tool"], "navigate_to_landmark")
        self.assertEqual(receipt["drone_num"], 0)
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["reason"], SUCCESS["reason"])
        self.assertEqual(receipt["operation_id"], SUCCESS["mission_id"])
        self.assertEqual(receipt["evidence"], SUCCESS)
        self.assertNotIn("dry_run", receipt)

    def test_authorized_slave_call_passes_receipt_and_completion(self):
        state = task_state()
        agent_slave.call_tool(state)
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["tool"], "navigate_to_landmark")
        self.assertEqual(trace["gate_decision"], "ALLOW")
        self.assertEqual(trace["tool_status"], "SUCCEEDED")
        self.assertEqual(trace["exit_code"], 0)
        self.assertEqual(trace["evidence"], SUCCESS)
        self.execute.assert_called_once_with(0, "内侧诊室")
        state.messages.append(AIMessage(content="Answer: 已到达内侧诊室并落地。"))
        agent_slave.finalize(state)
        validation = agent_slave._final_validation(state.history)
        self.assertEqual(validation["status"], "success")
        task = contracts.make_task("navigation-batch", "iris_0", TASK,
                                   {"motion_allowed": True})
        completion = contracts.make_completion(
            task, "success", state.final_answer, None, [], [trace], validation)
        tracker = contracts.BatchTracker("navigation-batch", {"iris_0": task}, 10)
        self.assertEqual(tracker.accept("iris_0", completion), "accepted")
        self.assertEqual(tracker.summary()["status"], "SUCCESS")

    def test_executor_failure_is_failed_receipt_and_batch_cannot_succeed(self):
        self.execute.return_value = {"status": "failed", "reason": "NAV_TIMEOUT",
                                     "mission_id": "failed-navigation",
                                     "run_dir": "/tmp/failed-navigation"}
        state = task_state()
        agent_slave.call_tool(state)
        receipt = json.loads(state.messages[-1].content.split(
            "Observation: ", 1)[1].split("\n", 1)[0])
        self.assertEqual(receipt["motion_status"], "FAILED")
        self.assertNotEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["reason"], "NAV_TIMEOUT")
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["tool_status"], "FAILED")
        validation = agent_slave._final_validation(state.history)
        self.assertEqual(validation["status"], "failed")
        task = contracts.make_task("failure-batch", "iris_0", TASK,
                                   {"motion_allowed": True})
        forged = contracts.make_completion(task, "success", "已到达", None, [],
                                            [trace], validation)
        tracker = contracts.BatchTracker("failure-batch", {"iris_0": task}, 10)
        self.assertEqual(tracker.accept("iris_0", forged), "unverified_success")
        self.assertNotEqual(tracker.summary()["status"], "SUCCESS")

    def test_no_motion_permission_rejects_before_executor(self):
        for text in (TASK, "让0号无人机前往医院内侧诊室，但不要起飞。"):
            with self.subTest(text=text):
                state = task_state(text, {"motion_allowed": False})
                self.assertEqual(contracts.authorize_tool(
                    "navigate_to_landmark", text, {"motion_allowed": False}),
                    "MOTION_NOT_ALLOWED")
                agent_slave.call_tool(state)
                trace = agent_slave._execution_trace(state.history)[0]
                self.assertEqual(trace["gate_decision"], "REJECT")
                self.assertEqual(trace["reason"], "MOTION_NOT_ALLOWED")
                self.execute.assert_not_called()

    def test_foreign_uav_rejects_before_executor(self):
        state = task_state(drone_num=1)
        agent_slave.call_tool(state)
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["gate_decision"], "REJECT")
        self.assertEqual(trace["reason"], "UAV_ID_MISMATCH")
        self.execute.assert_not_called()

    def test_executor_exception_fails_closed(self):
        self.execute.side_effect = RuntimeError("offline injected failure")
        receipt = self._invoke()
        self.assertEqual(receipt["motion_status"], "FAILED")
        self.assertNotEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["reason"], "executor_exception:RuntimeError")
        self.assertEqual(contracts.classify_observation(
            "navigate_to_landmark", json.dumps(receipt))[0], "FAILED")

    def test_malformed_executor_result_fails_closed(self):
        for result in (None, [], {"status": "success"}):
            with self.subTest(result=result):
                self.execute.return_value = result
                self.assertEqual(self._invoke()["motion_status"], "FAILED")

    def test_canonical_integrity_still_rejects_wrong_uav_receipt(self):
        wrong = {"tool": "navigate_to_landmark", "drone_num": 1,
                 "motion_status": "SUCCEEDED", "exit_code": 0,
                 "reason": SUCCESS["reason"], "evidence": SUCCESS}
        state = task_state()
        with mock.patch.object(agent_tools, "_motion_result", return_value=json.dumps(wrong)):
            agent_slave.call_tool(state)
        trace = agent_slave._execution_trace(state.history)[0]
        self.assertEqual(trace["tool_status"], "FAILED")
        self.assertEqual(trace["reason"], "motion_receipt_mismatch")


class LandmarkCompletionTests(unittest.TestCase):
    def test_only_successful_navigation_satisfies_landmark_task(self):
        for verb in ("前往", "飞到", "飞往", "到达", "导航到"):
            task = "让0号无人机" + verb + "医院内侧诊室。"
            for tool in ("hover", "communication", "lidar_localization", "position_control"):
                with self.subTest(verb=verb, tool=tool):
                    verdict = contracts.validate_completion(task, [
                        {"tool": tool, "tool_status": "SUCCEEDED"}], "已到达",
                        {"motion_allowed": True})
                    self.assertNotEqual(verdict["status"], "success")
                    self.assertIn("navigate_to_landmark", verdict["unmet_requirements"])
            verdict = contracts.validate_completion(task, [
                {"tool": "navigate_to_landmark", "tool_status": "SUCCEEDED"}],
                "已到达", {"motion_allowed": True})
            self.assertEqual(verdict["status"], "success")

    def test_failed_or_unverified_navigation_cannot_succeed(self):
        for status in ("FAILED", "TIMEOUT", "UNVERIFIED"):
            with self.subTest(status=status):
                trace = [{"tool": "navigate_to_landmark", "tool_status": status,
                          "reason": "injected"}]
                verdict = contracts.validate_completion(
                    TASK, trace, "已到达", {"motion_allowed": True})
                self.assertNotEqual(verdict["status"], "success")

    def test_coordinate_task_and_separate_coordinate_requirement_unchanged(self):
        position = {"tool": "position_control", "tool_status": "SUCCEEDED",
                    "evidence": {"position": [1.0, 2.0, 1.0]}}
        verdict = contracts.validate_completion("飞到坐标(1,2,1)", [position],
            "已到达", {"motion_allowed": True})
        self.assertEqual(verdict["status"], "success")
        verdict = contracts.validate_completion(TASK + "再飞到坐标(1,2,1)", [
            {"tool": "navigate_to_landmark", "tool_status": "SUCCEEDED"}],
            "已到达", {"motion_allowed": True})
        self.assertIn("position_control", verdict["unmet_requirements"])


if __name__ == "__main__":
    unittest.main()
