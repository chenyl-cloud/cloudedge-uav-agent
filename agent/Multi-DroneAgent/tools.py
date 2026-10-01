from project_config import qwen_settings, load_qwen_environment

if __name__ == "__main__":
    load_qwen_environment()

import subprocess
import json
import time
import re
import threading
import fcntl
import httpx
import ast
import math
import pty
import signal
import uuid
from openai import OpenAI
from langchain.tools import tool
from typing import Dict, Any, List
import os
import sys
import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import ExtendedState, State


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
MOTION_RUNTIME_ROOT = "/tmp/agent_master_motion_v1"
MOTION_TIMEOUTS = {"hover": 35.0, "position_control": 120.0,
                   "attitude_control": 45.0, "land": 15.0}


def _motion_result(status, operation_id, tool_name, drone_num, reason, **details):
    return json.dumps({"motion_status": status, "operation_id": operation_id,
                       "tool": tool_name, "drone_num": int(drone_num),
                       "reason": reason, "timestamp": time.time(), **details},
                      ensure_ascii=False, sort_keys=True)


def _euler(quaternion):
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sin_pitch = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sin_pitch) if abs(sin_pitch) >= 1 else math.asin(sin_pitch)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def _snapshot(drone_num, timeout=1.5):
    """Collect bounded MAVROS observations after a controller exits."""
    prefix = f"/iris_{int(drone_num)}/mavros"
    evidence = {}
    try:
        pose = rospy.wait_for_message(f"{prefix}/local_position/pose", PoseStamped, timeout=timeout)
        stamp = pose.header.stamp.to_sec()
        age = rospy.Time.now().to_sec() - stamp
        evidence["pose_age_seconds"] = age
        if 0 <= age <= 2.5:
            evidence["position"] = [pose.pose.position.x, pose.pose.position.y,
                                    pose.pose.position.z]
            roll, pitch, yaw = _euler(pose.pose.orientation)
            evidence.update(roll=roll, pitch=pitch, yaw=yaw)
        else:
            evidence["pose_error"] = "stale_pose"
    except (rospy.ROSException, rospy.ROSInterruptException):
        evidence["pose_error"] = "pose_unavailable"
    try:
        state = rospy.wait_for_message(f"{prefix}/state", State, timeout=timeout)
        evidence.update(connected=bool(state.connected), armed=bool(state.armed), mode=state.mode)
    except (rospy.ROSException, rospy.ROSInterruptException):
        evidence["state_error"] = "state_unavailable"
    try:
        extended = rospy.wait_for_message(f"{prefix}/extended_state", ExtendedState,
                                          timeout=timeout)
        evidence["landed_state"] = int(extended.landed_state)
    except (rospy.ROSException, rospy.ROSInterruptException):
        evidence["extended_state_error"] = "extended_state_unavailable"
    return evidence


def _verify_motion(tool_name, drone_num, target):
    if tool_name == "land":
        deadline = time.monotonic() + 90.0
        evidence = {}
        while time.monotonic() < deadline and not rospy.is_shutdown():
            evidence = _snapshot(drone_num, timeout=1.0)
            if (evidence.get("landed_state") == ExtendedState.LANDED_STATE_ON_GROUND
                    and evidence.get("armed") is False and evidence.get("connected") is True):
                return "SUCCEEDED", "landed_and_disarmed_verified", evidence
            time.sleep(0.25)
        return "TIMEOUT", "landed_and_disarmed_not_observed", evidence

    evidence = _snapshot(drone_num)
    position = evidence.get("position")
    if evidence.get("connected") is not True or evidence.get("armed") is not True or not position:
        return "FAILED", "mavros_state_unverified", evidence
    if tool_name == "position_control":
        error = math.dist(target, position)
        evidence.update(target_position=target, position_error=error)
        ok = error <= 0.2
        reason = "position_verified" if ok else "position_outside_0.2m"
    elif tool_name == "attitude_control":
        errors = {name: abs(math.atan2(math.sin(target[name] - evidence.get(name, math.nan)),
                                       math.cos(target[name] - evidence.get(name, math.nan))))
                  for name in ("yaw", "pitch", "roll")}
        evidence.update(target_attitude_rad=target, attitude_error_rad=errors)
        ok = all(math.isfinite(value) and value <= 0.05 for value in errors.values())
        reason = "attitude_verified" if ok else "attitude_outside_0.05rad"
    else:
        time.sleep(1.0)
        second = _snapshot(drone_num)
        second_position = second.get("position")
        evidence["second_snapshot"] = second
        ok = (second.get("connected") is True and second.get("armed") is True
              and second.get("mode") == "OFFBOARD" and second_position is not None
              and position[2] >= 0.5 and second_position[2] >= 0.5
              and math.dist(position, second_position) <= 0.25)
        reason = "hover_state_verified" if ok else "hover_state_unverified"
    return ("SUCCEEDED" if ok else "FAILED"), reason, evidence


def run_motion(tool_name, drone_num, script_args, target=None):
    """Run a finite controller synchronously; only hover needs a PTY stdin."""
    operation_id = f"{tool_name}-iris_{int(drone_num)}-{uuid.uuid4().hex}"
    started = time.time()
    os.makedirs(MOTION_RUNTIME_ROOT, mode=0o700, exist_ok=True)
    lock_path = os.path.join(MOTION_RUNTIME_ROOT, f"iris_{int(drone_num)}.lock")

    def finish(status, reason, exit_code=None, evidence=None):
        return _motion_result(status, operation_id, tool_name, drone_num, reason,
                              exit_code=exit_code, evidence=evidence or {},
                              started_at=started, finished_at=time.time())

    with open(lock_path, "a+", encoding="ascii") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return finish("FAILED", "same_uav_motion_already_running")
        master_fd = slave_fd = None
        try:
            if tool_name == "hover":
                master_fd, slave_fd = pty.openpty()
            child_env = os.environ.copy()
            for key in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "XIANYU_API_KEY"):
                child_env.pop(key, None)
            process = subprocess.Popen(
                [sys.executable, *script_args], cwd=PROJECT_ROOT,
                stdin=slave_fd if slave_fd is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env=child_env, start_new_session=True,
            )
            if slave_fd is not None:
                os.close(slave_fd)
                slave_fd = None
            try:
                process.communicate(timeout=MOTION_TIMEOUTS[tool_name])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.communicate(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
                return finish("TIMEOUT", "controller_timeout")
            if process.returncode != 0:
                return finish("FAILED", "controller_nonzero_exit", process.returncode)
            status, reason, evidence = _verify_motion(tool_name, drone_num, target)
            return finish(status, reason, process.returncode, evidence)
        except (OSError, ValueError, rospy.ROSException) as exc:
            return finish("FAILED", f"controller_or_state_error:{type(exc).__name__}")
        finally:
            if slave_fd is not None:
                os.close(slave_fd)
            if master_fd is not None:
                os.close(master_fd)


# 初始化OpenAI客户端（从原代码复制）

llm_product = "Qwen_User"


def init_llm(llm_product):
    if llm_product != "Qwen_User":
        raise ValueError("CloudEdge V1 supports the Qwen_User provider only")
    config = qwen_settings()
    return OpenAI(base_url=config["base_url"], api_key=config["key"]), config["model"]

# 初始化LLM
client, model_name = init_llm(llm_product)





def run_in_terminal_with_file(command, drone_num, session_name="ros_session"):
    # 使用启动 Agent 的同一个 Python 解释器
    python_executable = sys.executable
    
    # 加载 ROS 环境
    ros_env = "source /opt/ros/noetic/setup.bash && "
    workspace_env = f"cd {PROJECT_ROOT} && "
    
    # 替换命令中的 Python 解释器
    if command.startswith("python"):
        command = command.replace("python", python_executable, 1)
    
    # 构建完整命令
    full_command = (
        f"bash -c '{ros_env}{workspace_env}{command}'"
    )
    print(full_command)
    # 5. 启动新终端（不继承当前环境）
    subprocess.run(
        full_command, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE, 
        text=True, 
        shell=True
    )

    
    # 暂停10秒等待程序运行
    print("等待程序运行10秒...")
    time.sleep(10)
    
    file_name = f"{PROJECT_ROOT}/uav_control/current_detect_{drone_num}.log"
    
    # 读取日志文件的所有内容
    result = ""
    try:
        if os.path.exists(file_name):
            with open(file_name, 'r', encoding='utf-8') as f:
                result = f.read()
            print(f"成功读取日志文件: {file_name}")
        else:
            print(f"日志文件不存在: {file_name}")
            result = f"错误：日志文件 {file_name} 不存在"
    except Exception as e:
        print(f"读取日志文件时出错: {e}")
        result = f"错误：读取日志文件失败 - {str(e)}"
    
    
    return result

# 辅助函数（从原代码复制）
def run_and_capture_in_new_terminal(command):
    # 使用启动 Agent 的同一个 Python 解释器
    python_executable = sys.executable
    
    # 加载 ROS 环境
    ros_env = "source /opt/ros/noetic/setup.bash && "
    workspace_env = f"cd {PROJECT_ROOT} && "
    
    # 替换命令中的 Python 解释器
    if command.startswith("python"):
        command = command.replace("python", python_executable, 1)
    
    # 构建完整命令
    full_command = (
        f"bash -c '{ros_env}{workspace_env}{command}'"
    )

    # 启动命令并捕获输出
    result = subprocess.run(
        full_command, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE, 
        text=True, 
        shell=True
    )

    # 打印命令输出
    # print(result.stdout)

    return result.stdout
    

def run_in_new_terminal(command):
    # 1. 使用启动 Agent 的同一个 Python 解释器
    python_executable = sys.executable
    
    # 2. 加载 ROS 环境（根据你的 ROS 版本调整）
    ros_env = "source /opt/ros/noetic/setup.bash && "
    workspace_env = f"cd {PROJECT_ROOT} && "
    
    # 3. 替换原命令中的 'python' 为系统 Python 路径
    if command.startswith("python"):
        command = command.replace("python", python_executable, 1)
    
    # 4. 构建完整命令（跳过所有 shell 初始化，直接加载 ROS）
    full_command = (
        f"bash --norc --noprofile -c '"
        f"{ros_env}{workspace_env}"
        f"export PATH=/usr/bin:/bin:$PATH && "  # 强制优先使用系统路径
        f"{command}; "
        f"exec bash'"  # 保持终端打开
    )
    
    # 5. 启动新终端（不继承当前环境）
    subprocess.run([
        "gnome-terminal",
        "--disable-factory",  # 禁止继承会话
        "--",
        "bash",
        "-c",
        full_command
    ])


# 工具定义
@tool
def communication(drone_type: str, drone_num: int) -> str:
    """启动无人机通信"""
    node_name = f"/{drone_type}_{drone_num}_communication"
    try:
        node_check = subprocess.run(
            ["rosnode", "ping", "-c", "1", node_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
        if node_check.returncode == 0:
            return json.dumps({"tool_status": "SUCCEEDED",
                               "reason": "communication_node_alive",
                               "evidence": {"node": node_name}}, ensure_ascii=False)
    except (subprocess.SubprocessError, OSError):
        pass

    cmd = f"python {PROJECT_ROOT}/uav_control/multirotor_communication.py {drone_type} {drone_num}"
    print(cmd)
    
    def run_cmd():
        run_in_new_terminal(cmd)
    thread = threading.Thread(target=run_cmd)
    thread.daemon = True
    thread.start()
    for _ in range(10):
        time.sleep(1)
        try:
            node_check = subprocess.run(
                ["rosnode", "ping", "-c", "1", node_name],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=2,
            )
            if node_check.returncode == 0:
                return json.dumps({"tool_status": "SUCCEEDED",
                                   "reason": "communication_node_alive",
                                   "evidence": {"node": node_name}}, ensure_ascii=False)
        except (subprocess.SubprocessError, OSError):
            pass
    return json.dumps({"tool_status": "FAILED",
                       "reason": "communication_node_not_observed"}, ensure_ascii=False)

@tool
def hover(drone_num: int) -> str:
    """同步执行悬停脚本并验证飞控悬停状态。"""
    return run_motion("hover", drone_num,
                      [f"{PROJECT_ROOT}/uav_control/hover.py", str(drone_num)])

@tool
def position_control(drone_num: int, x: float, y: float, z: float = 1.5) -> str:
    """同步飞到指定坐标，并核对新鲜 MAVROS 位姿。"""
    return run_motion(
        "position_control", drone_num,
        [f"{PROJECT_ROOT}/uav_control/position_control.py",
         str(drone_num), str(x), str(y), str(z)],
        target=[float(x), float(y), float(z)],
    )

@tool
def attitude_control(drone_num: int, yaw: float, pitch: float, roll: float) -> str:
    """同步调整姿态并核对 MAVROS 姿态。"""
    return run_motion(
        "attitude_control", drone_num,
        [f"{PROJECT_ROOT}/uav_control/attitude_control.py",
         str(drone_num), str(yaw), str(pitch), str(roll)],
        target={"yaw": math.radians(float(yaw)),
                "pitch": math.radians(float(pitch)),
                "roll": math.radians(float(roll))},
    )

@tool
def avoidance_fly(x: float, y: float) -> str:
    """旧避障入口不在 V1 运行范围内；请使用已验证的地标导航。"""
    return "避障飞行未启动：CloudEdge V1 不支持旧 single_uav 入口，请使用 navigate_to_landmark。"

@tool
def exploration_task() -> str:
    """旧 RACER 探索接口在 V1 中保持不可用。"""
    return "区域探索任务未启动：CloudEdge V1 不包含 RACER；请使用当前可用的检测接口。"


@tool
def land(drone_num: int) -> str:
    """同步发出降落指令，并等待落地和解除武装。"""
    return run_motion("land", drone_num,
                      [f"{PROJECT_ROOT}/uav_control/land.py", str(drone_num)])


@tool
def navigate_to_landmark(drone_num: int, landmark: str) -> str:
    """导航0号无人机到已验证的医院内侧诊室并降落；真实起点由runtime读取。"""
    try:
        from hospital_nav_runtime import execute_navigation

        result = execute_navigation(drone_num, landmark)
        if not isinstance(result, dict) or not isinstance(result.get("reason"), str):
            raise ValueError("invalid navigation executor result")
        succeeded = result.get("status") == "success"
        return _motion_result(
            "SUCCEEDED" if succeeded else "FAILED", result.get("mission_id"),
            "navigate_to_landmark", drone_num, result["reason"],
            exit_code=0 if succeeded else 1, evidence=result)
    except Exception as exc:
        return _motion_result(
            "FAILED", None, "navigate_to_landmark", drone_num,
            "executor_exception:" + type(exc).__name__, exit_code=1,
            evidence={"exception_type": type(exc).__name__})


@tool
def get_current_position(drone_num: int) -> str:
    """只读查询无人机当前位置：不解锁、不切模式、不发布任何控制指令。"""
    evidence = _snapshot(drone_num)
    position = evidence.get("position")
    if not isinstance(position, list) or len(position) != 3:
        return json.dumps({"tool_status": "FAILED",
                           "reason": "fresh_position_unavailable",
                           "evidence": evidence}, ensure_ascii=False)
    return json.dumps({"tool_status": "SUCCEEDED",
                       "reason": "current_position_observed",
                       "evidence": {
                           "position": position,
                           "yaw": evidence.get("yaw"),
                           "pose_age_seconds": evidence.get("pose_age_seconds"),
                           "mode": evidence.get("mode"),
                           "armed": evidence.get("armed"),
                           "landed_state": evidence.get("landed_state"),
                       }}, ensure_ascii=False)


@tool
def lidar_localization(drone_name: str) -> str:
    """启动基于激光雷达的无人机定位"""
    # 外部 lidar_esti 工作空间尚未迁移，当前仅启用项目内 pose_transfer。
    # cmd2 = f"python ~/racer_ws/src/racer_lidar/scripts/sim_agent/pose_transfer.py {drone_name}"
    cmd2 = f"python {PROJECT_ROOT}/uav_control/pose_transfer.py {drone_name}"
    # print(cmd)
    print(cmd2)
    
    # def run_cmd1():
    #     run_in_new_terminal(cmd)
    def run_cmd2():
        run_in_new_terminal(cmd2)
    
    # thread1 = threading.Thread(target=run_cmd1)
    # thread1.daemon = True
    # thread1.start()
    # time.sleep(2)
    
    thread2 = threading.Thread(target=run_cmd2)
    thread2.daemon = True
    thread2.start()
    time.sleep(2)
    
    return "Gazebo pose_transfer 已启动；LiDAR 定位完成状态未验证"





@tool
def object_detection(drone_num: int, target_description: str) -> str:
    """启动无人机目标检测功能"""
    cmd = f"python {PROJECT_ROOT}/uav_control/detect_real.py {drone_num} {target_description}"
    print(f"执行目标检测命令: {cmd}")
    output = run_in_terminal_with_file(cmd, drone_num)
    # output = run_and_capture_in_new_terminal(cmd)
    
    print(f"原始输出: {output}")  # 调试用，可以查看完整输出

    # 尝试匹配三维坐标
    coord_pattern = r"物体\s+" + re.escape(target_description) + r"\s+的三维坐标:\s*\[([^\]]+)\]"
    coord_match = re.search(coord_pattern, output)
    if coord_match:
        coordinates = coord_match.group(1).split(', ')
        x, y, z = coordinates[0], coordinates[1], coordinates[2]
        return f"检测到的{target_description}的三维坐标为({x}, {y}, {z})"

    # 如果没找到坐标，尝试匹配单位方向和无人机位置
    direction_pattern = (
        r"深度无效，物体\s+" + re.escape(target_description) +
        r"\s+的单位方向为:\s*\[([^\]]+)\]，当前无人机位置为:\s*\[([^\]]+)\]"
    )
    direction_match = re.search(direction_pattern, output)
    if direction_match:
        direction = direction_match.group(1).split(', ')
        drone_position = direction_match.group(2).split(', ')
        x_dir, y_dir, z_dir = direction[0], direction[1], direction[2]
        x_pos, y_pos, z_pos = drone_position[0], drone_position[1], drone_position[2]
        return (f"深度无效，检测到的{target_description}的单位方向为({x_dir}, {y_dir}, {z_dir})，"
                f"当前无人机位置为({x_pos}, {y_pos}, {z_pos})")

    # 如果都没有找到，返回原始输出的前一部分
    return f"未能检测到目标或提取坐标/方向信息。原始输出: {output[:500]}..."



def extract_valid_crack_detection(output: str, target_description: str):
    """从检测日志中关联 bbox 与 3D 坐标，并忽略退化细条框。"""
    shape_match = re.search(
        r"彩色图像输入:.*shape=\((\d+),\s*(\d+),\s*\d+\)",
        output,
    )
    image_height = int(shape_match.group(1)) if shape_match else 480
    image_width = int(shape_match.group(2)) if shape_match else 640
    min_bbox_width = max(12, int(image_width * 0.03))
    min_bbox_height = max(12, int(image_height * 0.05))

    pending_detections = []
    rejected_count = 0
    coord_pattern = re.compile(
        r"物体\s+" + re.escape(target_description) +
        r"\s+的三维坐标:\s*\[([^\]]+)\]"
    )

    for line in output.splitlines():
        if "检测结果：:" in line:
            payload = line.split("检测结果：:", 1)[1].strip()
            try:
                parsed = ast.literal_eval(payload)
                pending_detections = parsed if isinstance(parsed, list) else []
            except (SyntaxError, ValueError):
                pending_detections = []
            continue

        coord_match = coord_pattern.search(line)
        if not coord_match or not pending_detections:
            continue

        detection = pending_detections.pop(0)
        bbox = detection.get("bbox", [])
        if len(bbox) != 4:
            rejected_count += 1
            continue

        x1, y1, x2, y2 = bbox
        if x2 - x1 < min_bbox_width or y2 - y1 < min_bbox_height:
            rejected_count += 1
            continue

        coordinates = [value.strip() for value in coord_match.group(1).split(",")]
        if len(coordinates) != 3:
            continue

        confidence = detection.get("confidence")
        return {
            "coordinates": coordinates,
            "bbox": bbox,
            "confidence": confidence,
            "rejected_count": rejected_count,
        }

    return {"rejected_count": rejected_count}


@tool
def crack_detection(drone_num: int, target_description: str) -> str:
    """启动无人机目标检测功能"""
    cmd = f"python {PROJECT_ROOT}/uav_control/detect_crack.py {drone_num} {target_description}"
    print(f"执行目标检测命令: {cmd}")
    output = run_in_terminal_with_file(cmd, drone_num)
    # output = run_and_capture_in_new_terminal(cmd)
    print(f"原始输出: {output}")  # 调试用，可以查看完整输出

    valid_detection = extract_valid_crack_detection(output, target_description)
    if "coordinates" in valid_detection:
        x, y, z = valid_detection["coordinates"]
        return (
            f"检测到的{target_description}的三维坐标为({x}, {y}, {z})，"
            f"有效bbox={valid_detection['bbox']}，"
            f"confidence={valid_detection['confidence']}，深度有效"
        )

    # 如果没找到坐标，尝试匹配单位方向和无人机位置
    direction_pattern = (
        r"深度无效，物体\s+" + re.escape(target_description) +
        r"\s+的单位方向为:\s*\[([^\]]+)\]，当前无人机位置为:\s*\[([^\]]+)\]"
    )
    direction_match = re.search(direction_pattern, output)
    if direction_match:
        direction = direction_match.group(1).split(', ')
        drone_position = direction_match.group(2).split(', ')
        x_dir, y_dir, z_dir = direction[0], direction[1], direction[2]
        x_pos, y_pos, z_pos = drone_position[0], drone_position[1], drone_position[2]
        return (f"深度无效，检测到的{target_description}的单位方向为({x_dir}, {y_dir}, {z_dir})，"
                f"当前无人机位置为({x_pos}, {y_pos}, {z_pos})")

    # 如果都没有找到，返回原始输出的前一部分
    rejected_count = valid_detection.get("rejected_count", 0)
    rejected_note = (
        f" 已忽略 {rejected_count} 个尺寸不足、无法可靠定位的退化bbox。"
        if rejected_count else ""
    )
    return (
        "未能检测到有效目标或提取坐标/方向信息。"
        f"{rejected_note} 原始输出: {output[:500]}..."
    )



# @tool
# def object_detection(drone_num: int, target_description: str) -> str:
#     """启动无人机目标检测功能"""
#     cmd = f"python {PROJECT_ROOT}/uav_control/detect_real.py {drone_num} {target_description}"
#     print(f"执行目标检测命令: {cmd}")
#     output = run_and_capture_in_new_terminal(cmd)
#     print(f"原始输出: {output}")  # 调试用，可以查看完整输出

#     # 尝试匹配三维坐标
#     coord_pattern = r"物体\s+" + re.escape(target_description) + r"\s+的三维坐标:\s*\[([^\]]+)\]"
#     coord_match = re.search(coord_pattern, output)
#     if coord_match:
#         coordinates = coord_match.group(1).split(', ')
#         x, y, z = coordinates[0], coordinates[1], coordinates[2]
#         return f"检测到的{target_description}的三维坐标为({x}, {y}, {z})"

#     # 如果没找到坐标，尝试匹配单位方向和无人机位置
#     direction_pattern = (
#         r"深度无效，物体\s+" + re.escape(target_description) +
#         r"\s+的单位方向为:\s*\[([^\]]+)\]，当前无人机位置为:\s*\[([^\]]+)\]"
#     )
#     direction_match = re.search(direction_pattern, output)
#     if direction_match:
#         direction = direction_match.group(1).split(', ')
#         drone_position = direction_match.group(2).split(', ')
#         x_dir, y_dir, z_dir = direction[0], direction[1], direction[2]
#         x_pos, y_pos, z_pos = drone_position[0], drone_position[1], drone_position[2]
#         return (f"深度无效，检测到的{target_description}的单位方向为({x_dir}, {y_dir}, {z_dir})，"
#                 f"当前无人机位置为({x_pos}, {y_pos}, {z_pos})")

#     # 如果都没有找到，返回原始输出的前一部分
#     return f"未能检测到目标或提取坐标/方向信息。原始输出: {output[:500]}..."



# @tool
# def reasoning_calculation(task_description: str) -> str:
#     """若命令中有需要进一步推理的目标点坐标，请调用这个函数"""
#     print(f"执行推理计算: {task_description}")
    
#     reasoning_prompt = f"""
#     您是一个专业的数学计算助手，请根据用户的任务描述进行精确的数学计算。
#     任务描述可能涉及坐标变换、向量运算、中点计算、偏移计算等。

#     请按照以下步骤进行：
#     1. 解析任务描述，提取所有坐标、向量、距离等参数。
#     2. 根据任务要求，设计数学计算公式。
#     3. 一步一步地计算，确保计算准确。
#     4. 最终输出格式必须为：计算后的目标坐标为(x, y, z)，其中x、y、z为浮点数，保留两位小数。
#     5. 注意右侧为y轴的负方向，前侧为x轴的负方向，上侧为z轴的正方向

#     示例1:
#     输入: "计算在坐标(3.2,4.5,0.5)上方1米处的坐标"
#     输出: "计算后的目标坐标为(3.2, 4.5, 1.5)"

#     示例2:
#     输入: "计算在坐标(1,1,1)和(3,3,3)的中点坐标"
#     输出: "计算后的目标坐标为(2,2,2)"

#     示例3:
#     输入: "计算无人机从当前位置(1, 1, 1)，沿着方向向量(0.97, -0.26, 0.06)移动5米后的坐标"
#     输出: "计算后的目标坐标为(5.85, -0.3, 1.3)"
#     计算过程: 
#     新坐标x = 1 + 0.97 * 5 = 5.85
#     新坐标y = 1 + (-0.26) * 5 = -0.3
#     新坐标z = 1 + 0.06 * 5 = 1.3

#     示例4:
#     输入: "因为有两个目标点，且目前得到的都是目标点的方向向量，计算无人机从当前位置(1, 1, 1)，沿着目标1的方向向量(0.97, -0.26, 0.06)和目标2的方向向量(0.5, 0.5, 0.5)的平均方向移动5米后的坐标"
#     输出: "计算后的目标坐标为(4.675, 1.6, 2.4)"
#     计算过程:
#     平均方向向量 = ((0.97+0.5)/2, (-0.26+0.5)/2, (0.06+0.5)/2) = (0.735, 0.12, 0.28)
#     新坐标x = 1 + 0.735 * 5 = 4.675
#     新坐标y = 1 + 0.12 * 5 = 1.6
#     新坐标z = 1 + 0.28 * 5 = 2.4

#     现在，请处理以下任务：
#     任务描述: {task_description}

#     请输出计算后的坐标，格式必须为：计算后的目标坐标为(x, y, z)
#     """
    
#     response = client.chat.completions.create(
#         model="gpt-4",
#         messages=[{"role": "user", "content": reasoning_prompt}],
#         temperature=0.1,
#         max_tokens=500
#     )
    
#     result = response.choices[0].message.content.strip()
#     print(f"推理计算结果: {result}")
#     time.sleep(2)
    
#     # 尝试从结果中提取坐标，如果提取不到，直接返回结果
#     coord_match = re.search(r'计算后的目标坐标为\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', result)
#     if coord_match:
#         return result
#     else:
#         # 如果格式不对，尝试提取括号内的三个数字
#         coord_match = re.search(r'\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', result)
#         if coord_match:
#             x, y, z = coord_match.groups()
#             return f"计算后的目标坐标为({x}, {y}, {z})"
#         else:
#             return result



@tool
def reasoning_calculation(task_description: str) -> str:
    """若命令中有需要进一步推理的目标点坐标或多个点坐标，请调用这个函数"""
    print(f"执行推理计算: {task_description}")
    
    reasoning_prompt = f"""
    您是一个专业的数学计算助手，请根据用户的任务描述进行精确的数学计算。
    任务描述可能涉及坐标变换、向量运算、中点计算、偏移计算、圆形轨迹计算等。

    请按照以下步骤进行：
    1. 解析任务描述，提取所有坐标、向量、距离、角度等参数。
    2. 根据任务要求，设计数学计算公式。
    3. 一步一步地计算，确保计算准确。
    4. 如果结果是单个坐标，输出格式为：计算后的目标坐标为(x, y, z)
    5. 如果结果是多个坐标，输出格式为：计算后的多个目标坐标为[(x1, y1, z1), (x2, y2, z2), ...]
    6. 所有坐标值均为浮点数，保留两位小数。
    7. 注意右侧为y轴的负方向，前侧为x轴的负方向，上侧为z轴的正方向

    示例1 (单个坐标):
    输入: "计算在坐标(3.2,4.5,0.5)前方1米处的坐标"
    输出: "计算后的目标坐标为(2.2, 4.5, 0.5)"

    示例2:
    输入: "计算在坐标(1,1,1)和(3,3,3)的中点坐标"
    输出: "计算后的目标坐标为(2,2,2)"

    示例3 (单个坐标):
    输入: "计算无人机从当前位置(1, 1, 1)，沿着方向向量(0.97, -0.26, 0.06)移动5米后的坐标"
    输出: "计算后的目标坐标为(5.85, -0.3, 1.3)"

    示例4 (多个坐标):
    输入: "计算以点(2,2,1)为中心，半径为1.5米的圆形轨迹上的8个点坐标，角度间隔为45度"
    输出: "计算后的多个目标坐标为[(3.5, 2.0, 1.0), (2.71, 2.71, 1.0), (2.0, 3.5, 1.0), (1.29, 2.71, 1.0), (0.5, 2.0, 1.0), (1.29, 1.29, 1.0), (2.0, 0.5, 1.0), (2.71, 1.29, 1.0)]"
    计算过程: 
    在XY平面计算圆形轨迹，z坐标保持不变
    点1: 0度 -> (2+1.5*cos(0), 2+1.5*sin(0), 1) = (3.5, 2.0, 1.0)
    点2: 45度 -> (2+1.5*cos(45), 2+1.5*sin(45), 1) = (2.71, 2.71, 1.0)
    点3: 90度 -> (2+1.5*cos(90), 2+1.5*sin(90), 1) = (2.0, 3.5, 1.0)
    点4: 135度 -> (2+1.5*cos(135), 2+1.5*sin(135), 1) = (1.29, 2.71, 1.0)
    点5: 180度 -> (2+1.5*cos(180), 2+1.5*sin(180), 1) = (0.5, 2.0, 1.0)
    点6: 225度 -> (2+1.5*cos(225), 2+1.5*sin(225), 1) = (1.29, 1.29, 1.0)
    点7: 270度 -> (2+1.5*cos(270), 2+1.5*sin(270), 1) = (2.0, 0.5, 1.0)
    点8: 315度 -> (2+1.5*cos(315), 2+1.5*sin(315), 1) = (2.71, 1.29, 1.0)


    现在，请处理以下任务：
    任务描述: {task_description}

    请输出计算后的坐标，格式必须为单个坐标："计算后的目标坐标为(x, y, z)" 
    或多个坐标："计算后的多个目标坐标为[(x1, y1, z1), (x2, y2, z2), ...]"
    """
    
    completion_options = {
        "model": model_name,
        "messages": [{"role": "user", "content": reasoning_prompt}],
        "temperature": 0.1,
        "max_tokens": 1500
    }
    if llm_product == "Qwen_User":
        completion_options["extra_body"] = {"enable_thinking": False}

    response = client.chat.completions.create(
        **completion_options
    )
    
    result = response.choices[0].message.content.strip()
    # print(f"推理计算结果: {result}")
    time.sleep(2)
    
    # 尝试从结果中提取单个坐标或多个坐标
    single_coord_match = re.search(r'计算后的目标坐标为\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', result)
    multi_coord_match = re.search(r'计算后的多个目标坐标为\[(.*?)\]', result)
    
    if single_coord_match:
        return result
    elif multi_coord_match:
        # 验证多个坐标的格式
        coords_str = multi_coord_match.group(1)
        # 检查坐标格式是否正确
        coord_pattern = r'\([-\d.]+\s*,\s*[-\d.]+\s*,\s*[-\d.]+\)'
        if re.findall(coord_pattern, coords_str):
            return result
        else:
            # 如果格式不正确，尝试修复
            coords = re.findall(r'[-\d.]+', coords_str)
            if len(coords) % 3 == 0:
                formatted_coords = []
                for i in range(0, len(coords), 3):
                    formatted_coords.append(f"({coords[i]}, {coords[i+1]}, {coords[i+2]})")
                return f"计算后的多个目标坐标为[{', '.join(formatted_coords)}]"
            else:
                return result
    else:
        # 如果格式不对，尝试提取所有括号内的三个数字
        all_coords = re.findall(r'\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', result)
        if len(all_coords) == 1:
            x, y, z = all_coords[0]
            return f"计算后的目标坐标为({x}, {y}, {z})"
        elif len(all_coords) > 1:
            formatted_coords = [f"({x}, {y}, {z})" for x, y, z in all_coords]
            return f"计算后的多个目标坐标为[{', '.join(formatted_coords)}]"
        else:
            return result
        


@tool
def target_tracking(drone_model: str, camera_id: int) -> str:
    """启动无人机目标跟踪功能"""
    cmd = f"python yolo_human_tracking.py {drone_model} {camera_id}"
    print(cmd)
    
    def run_cmd():
        run_in_new_terminal(cmd)
    thread = threading.Thread(target=run_cmd)
    thread.daemon = True
    thread.start()
    
    time.sleep(2)
    return "目标跟踪功能已启动"

# 工具列表
tools = [
    communication,
    hover,
    position_control,
    attitude_control,
    avoidance_fly,
    exploration_task,
    land,
    navigate_to_landmark,
    get_current_position,
    lidar_localization,
    crack_detection,
    object_detection,
    reasoning_calculation,
    target_tracking
]
