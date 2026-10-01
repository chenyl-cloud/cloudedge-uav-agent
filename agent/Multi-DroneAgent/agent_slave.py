from project_config import qwen_settings, load_qwen_environment

if __name__ == "__main__":
    load_qwen_environment()

import re
import json
import ast
import time
from collections import deque
import threading
from typing import Dict, Any, List
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import Tool

from state import DroneState, DroneMemory
from prompts import get_system_prompt
from knowledge_graph import initialize_knowledge_base
from tools import tools
from agent_contracts import (
    MOTION_TOOLS, authorize_tool, classify_observation, make_completion, parse_task,
    resolve_tool_identity, validate_completion,
    normalize_vehicle_id,
)

from IPython.display import Image, display
import os

import rospy
from std_msgs.msg import String
import json
import sys
from queue import Empty, Queue

_IMMUTABLE_SLAVE_ID = None


def bind_vehicle_id(vehicle_id):
    """A running Slave cannot be redirected to a different UAV."""
    global _IMMUTABLE_SLAVE_ID
    normalized = normalize_vehicle_id(vehicle_id)
    if normalized is None:
        raise ValueError("invalid Slave vehicle ID")
    if _IMMUTABLE_SLAVE_ID is not None and _IMMUTABLE_SLAVE_ID != normalized:
        raise RuntimeError("Slave vehicle ID is immutable")
    _IMMUTABLE_SLAVE_ID = normalized
    return normalized


def _execution_trace(history):
    return [entry["execution"] for entry in history
            if isinstance(entry, dict) and isinstance(entry.get("execution"), dict)]


def _record_validation(state, validation):
    state.history.append({"type": "completion_validation", "timestamp": time.time(),
                          **validation})


def _final_validation(history):
    validations = [entry for entry in history
                   if isinstance(entry, dict) and entry.get("type") == "completion_validation"]
    if validations and validations[-1].get("status") == "success":
        return validations[-1]
    if validations:
        return {**validations[-1], "status": "failed"}
    return {
        "status": "failed", "reason": "completion_validation_missing",
        "unmet_requirements": ["completion_not_verified"],
    }


# ChatOpenAI为langchain集成的用法，使用 llm.invoke() 或 llm.predict()调用，可以与链、代理、工具集成使用
# OpenAI，官方的 openai Python 包，更底层
# 初始化模型

llm_product = "Qwen_User"


def init_llm(llm_product):
    if llm_product != "Qwen_User":
        raise ValueError("CloudEdge V1 supports the Qwen_User provider only")
    config = qwen_settings()
    return ChatOpenAI(model=config["model"], openai_api_base=config["base_url"],
                      openai_api_key=config["key"],
                      extra_body={"enable_thinking": False}, temperature=0.3)

# 初始化LLM
llm = init_llm(llm_product)


# 绑定工具
llm_with_tools = llm.bind_tools(tools)

def parse_response(response):
    """解析模型响应，提取思考、行动和回答"""
    thought = None
    action = None
    answer = None
    
    # 提取思考
    thought_match = re.search(r'Thought:\s*(.*?)(?=\n|$)', response, re.DOTALL)
    if thought_match:
        thought = thought_match.group(1).strip()
    
    # 提取行动
    action_match = re.search(r'Action:\s*(\{.*?\})(?=\n|$)', response, re.DOTALL)
    if action_match:
        action_str = action_match.group(1).strip()
        try:
            action = json.loads(action_str)
        except json.JSONDecodeError:
            try:
                action = ast.literal_eval(action_str)
            except:
                print(f"无法解析Action: {action_str}")
                action = None
    
    # 提取回答
    answer_match = re.search(r'Answer:\s*(.*?)(?=\n|$)', response, re.DOTALL)
    if answer_match:
        answer = answer_match.group(1).strip()
    
    return thought, action, answer

def call_model(state: DroneState):
    """调用模型生成响应"""

    if state.final_answer:
        return state

    if state.current_step >= state.max_steps:
        state.final_answer = "达到最大思考步数，未完成指令"
        _record_validation(state, {"status": "failed", "reason": "max_steps_exhausted",
                                   "unmet_requirements": ["maximum_reasoning_steps_reached"]})
        return state
    
    # 准备消息
    messages = state.messages
    # print('messages: ', messages)
    
    # 调用模型
    response = llm_with_tools.invoke(messages)
    
    # 解析响应
    thought, action, answer = parse_response(response.content)
    # print('thought: ', thought)
    # print('action: ', action)
    # print('answer: ', answer)
    
    # 更新状态
    state.messages.append(AIMessage(content=response.content))
    
    # 记录历史
    step_info = {
        "step": state.current_step + 1,
        "thought": thought,
        "action": action,
        "answer": answer
    }
    state.history.append(step_info)
    
    return state

def call_tool(state: DroneState):
    """Gate before invocation, then record one auditable Tool execution."""
    _, action, _ = parse_response(state.messages[-1].content)
    action_name = action.get("action") if isinstance(action, dict) else None
    raw_args = action.get("action_input", {}) if isinstance(action, dict) else {}
    tool_to_use = next((tool for tool in tools if tool.name == action_name), None)
    started = time.time()
    args, rejection = resolve_tool_identity(action_name, raw_args, _IMMUTABLE_SLAVE_ID)
    if tool_to_use is None:
        rejection = "UNKNOWN_TOOL"
    if not rejection:
        task_context = next((entry for entry in state.history
                             if isinstance(entry, dict) and entry.get("type") == "task_context"),
                            {})
        rejection = authorize_tool(action_name, task_context.get("task", ""),
                                   task_context.get("permissions"))
    observation = None
    evidence = {}
    if rejection:
        status, reason = "FAILED", rejection
        observation = json.dumps({"tool_status": status, "reason": reason}, ensure_ascii=False)
    else:
        try:
            observation = tool_to_use.invoke(args)
            status, reason, evidence = classify_observation(action_name, observation)
            if action_name in MOTION_TOOLS and status == "SUCCEEDED":
                receipt = json.loads(observation)
                if (receipt.get("tool") != action_name
                        or receipt.get("drone_num") != _IMMUTABLE_SLAVE_ID
                        or receipt.get("exit_code") != 0):
                    status, reason = "FAILED", "motion_receipt_mismatch"
        except Exception as exc:
            status, reason = "FAILED", f"tool_exception:{type(exc).__name__}"
            observation = json.dumps({"tool_status": status, "reason": reason}, ensure_ascii=False)

    trace = {
        "tool": action_name, "requested_args": raw_args, "args": args,
        "slave_vehicle_id": _IMMUTABLE_SLAVE_ID,
        "gate_decision": "REJECT" if rejection else "ALLOW",
        "tool_status": status, "reason": reason, "evidence": evidence,
        "started_at": started, "finished_at": time.time(),
    }
    if action_name in MOTION_TOOLS and not rejection:
        try:
            motion_result = json.loads(observation)
            if isinstance(motion_result, dict):
                trace["operation_id"] = motion_result.get("operation_id")
                trace["exit_code"] = motion_result.get("exit_code")
                trace["motion_status"] = status
                trace["reported_motion_status"] = motion_result.get("motion_status")
        except (TypeError, ValueError):
            pass
    if state.history:
        state.history[-1]["execution"] = trace
    else:
        state.history.append({"execution": trace})
    if status in {"FAILED", "TIMEOUT"}:
        _record_validation(state, {"status": "failed", "reason": reason,
                                   "unmet_requirements": [f"{action_name}:{reason}"]})
        state.final_answer = f"任务失败：{reason}"
    if status == "SUCCEEDED":
        if action_name == "hover":
            state.memory.is_hovering = True
        elif action_name == "land":
            state.memory.is_hovering = False
        elif action_name == "communication":
            state.memory.is_communicating = True
        elif action_name == "lidar_localization":
            state.memory.is_positioning_enabled = True
        elif action_name in {"object_detection", "crack_detection"}:
            match = re.search(r"检测到的\s*([^，]+)\s*的三维坐标为\s*\(([^)]+)\)", observation)
            if match:
                try:
                    coordinates = tuple(float(value.strip()) for value in match.group(2).split(","))
                    if len(coordinates) == 3:
                        state.memory.add_detected_target(match.group(1).strip(), coordinates)
                except ValueError:
                    pass
    state.messages.append(HumanMessage(content=f"Observation: {observation}\n请继续下一步\n"))
    state.current_step += 1
    return state

def should_continue(state: DroneState):
    """Pure router: no state writes. All settlement happens in the finalize node."""
    if state.final_answer:
        return "end"
    _, action, answer = parse_response(state.messages[-1].content)
    failed = [entry for entry in _execution_trace(state.history)
              if entry.get("tool_status") in {"FAILED", "TIMEOUT"}]
    if failed or state.current_step >= state.max_steps or answer or not action:
        return "finalize"
    return "call_tool"


def finalize(state: DroneState):
    """Settle the task: validate an Answer, or record the terminal failure."""
    if state.final_answer:
        return state

    failed = [entry for entry in _execution_trace(state.history)
              if entry.get("tool_status") in {"FAILED", "TIMEOUT"}]
    if failed:
        reason = failed[-1].get("reason") or "tool_failed_or_timed_out"
        _record_validation(state, {"status": "failed", "reason": reason,
                                   "unmet_requirements": [f"{entry['tool']}:{entry['reason']}"
                                                          for entry in failed]})
        state.final_answer = f"任务失败：{reason}"
        return state

    if state.current_step >= state.max_steps:
        state.final_answer = "达到最大思考步数，未完成指令"
        _record_validation(state, {"status": "failed", "reason": "max_steps_exhausted",
                                   "unmet_requirements": ["maximum_reasoning_steps_reached"]})
        return state

    _, action, answer = parse_response(state.messages[-1].content)
    if answer:
        task_context = next((entry for entry in state.history
                             if isinstance(entry, dict) and entry.get("type") == "task_context"),
                            {})
        validation = validate_completion(task_context.get("task", ""),
                                         _execution_trace(state.history), answer,
                                         task_context.get("permissions"))
        _record_validation(state, validation)
        if validation["status"] == "success":
            state.final_answer = answer
            return state
        state.current_step += 1
        state.messages.append(HumanMessage(content=(
            "Observation: 任务尚未验证完成："
            + ", ".join(validation["unmet_requirements"])
            + "。仅在安全可继续时补足证据。"
        )))
        return state

    state.final_answer = "模型未提供有效 Action 或 Answer"
    _record_validation(state, {"status": "failed", "reason": "invalid_model_response",
                               "unmet_requirements": ["action_or_answer_missing"]})
    return state


def route_after_finalize(state: DroneState):
    """Pure router: retry only while the task is still unsettled."""
    return "end" if state.final_answer else "retry"



# 创建图
workflow = StateGraph(DroneState)
# app = workflow.compile(recursion_limit=100)  # 增加到100次，默认25次
# 编译图时增加递归限制
# app = workflow.compile(config={"recursion_limit": 100})

# 添加节点
workflow.add_node("call_model", call_model)
workflow.add_node("call_tool", call_tool)
workflow.add_node("finalize", finalize)

# 设置入口点
workflow.set_entry_point("call_model")

# 添加条件边
workflow.add_conditional_edges(
    "call_model",
    should_continue,
    {
        "call_tool": "call_tool",
        "finalize": "finalize",
        "end": END
    }
)

workflow.add_conditional_edges(
    "finalize",
    route_after_finalize,
    {
        "retry": "call_model",
        "end": END
    }
)

# 添加边
workflow.add_edge("call_tool", "call_model")

# 编译图
app = workflow.compile()

# display(Image(workflow.get_graph().draw_mermaid_png()))


def process_natural_language(input_text, memory=None, vehicle_id=None, permissions=None):
    """处理自然语言指令"""

    bind_vehicle_id(vehicle_id)

    if memory is None:
        memory = DroneMemory()

    # 使用动态prompt，根据用户输入可能添加额外示例
    dynamic_system_prompt= get_system_prompt(input_text)
    # print(dynamic_system_prompt)

    # 初始化状态
    initial_messages = [
        SystemMessage(content=dynamic_system_prompt),
        HumanMessage(content=input_text)
    ]

    state = DroneState(messages=initial_messages, memory=memory)
    state.history.append({"type": "task_context", "task": input_text,
                          "vehicle_id": vehicle_id, "permissions": permissions,
                          "started_at": time.time()})
    
    # 执行图,默认思考次数25，扩容
    # final_state = app.invoke(state)
    config = {"recursion_limit": 100}
    final_state = app.invoke(state, config=config)

    if isinstance(final_state, dict):
        final_state = DroneState(**final_state)
    
    return final_state.final_answer, final_state.history, final_state.memory


# 每个 Slave 常驻并按顺序处理收到的任务。
task_queue = Queue()
seen_task_ids = set()
recent_task_ids = deque(maxlen=1024)
task_ids_lock = threading.Lock()

def task_callback(msg):
    """Queue only addressed, versioned, nonduplicate tasks."""
    try:
        task = parse_task(msg.data, f"iris_{_IMMUTABLE_SLAVE_ID}")
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"忽略无效任务消息: {exc}")
        return
    with task_ids_lock:
        if task["task_id"] in seen_task_ids:
            print(f"忽略重复任务: {task['task_id']}")
            return
        if len(recent_task_ids) == recent_task_ids.maxlen:
            seen_task_ids.discard(recent_task_ids[0])
        recent_task_ids.append(task["task_id"])
        seen_task_ids.add(task["task_id"])
    task_queue.put(task)
    print(f"收到任务: {task['task_id']}")


if __name__ == "__main__":
    # 从命令行参数获取无人机类型和ID
    vehicle_type = "iris"
    vehicle_id = int(sys.argv[1])
    bind_vehicle_id(vehicle_id)

    drone_id = f"{vehicle_type}_{vehicle_id}"
    
    # 初始化ROS节点
    rospy.init_node(f'agent_iris_{drone_id}')
    
    # 订阅自己的专属话题
    topic_name = f"/{drone_id}/language_task"
    rospy.Subscriber(topic_name, String, task_callback, queue_size=1)
    completion_pub = rospy.Publisher(
        f"/{drone_id}/task_complete",
        String,
        queue_size=10
    )
    
    print(f"无人机 {drone_id} 就绪，等待任务...")
    
    # 主循环：每个任务使用全新的 Memory/State，完成后继续等待。
    while not rospy.is_shutdown():
        try:
            received_task = task_queue.get(timeout=0.2)
        except Empty:
            continue

        print(f"开始执行任务: {received_task['task_id']}")
        status = "failed"
        result = None
        failure_reason = None
        unmet_requirements = []
        history = []
        validation = {"status": "failed", "reason": "not_executed",
                      "unmet_requirements": ["task_not_executed"]}
        try:
            memory = DroneMemory()
            result, history, updated_memory = process_natural_language(
                received_task["task"], memory, vehicle_id=vehicle_id,
                permissions=received_task.get("permissions"),
            )
            validation = _final_validation(history)
            status = validation["status"]
            failure_reason = None if status == "success" else validation.get("reason")
            unmet_requirements = validation.get("unmet_requirements", [])
            print(f"任务执行完成: status={status}, result={result}")
        except Exception as e:
            result = str(e)
            failure_reason = f"unhandled_exception:{type(e).__name__}"
            validation = {"status": "failed", "reason": failure_reason,
                          "unmet_requirements": ["task_exception"]}
            unmet_requirements = validation["unmet_requirements"]
            print(f"任务执行出错: {result}")
        finally:
            completion = json.dumps(make_completion(
                received_task, status, result, failure_reason,
                unmet_requirements, _execution_trace(history), validation,
            ), ensure_ascii=False)
            try:
                completion_pub.publish(String(data=completion))
            except rospy.ROSException:
                pass
            task_queue.task_done()

        print(f"无人机 {drone_id} 就绪，等待任务...")

    print("ROS已关闭，Slave节点退出")
