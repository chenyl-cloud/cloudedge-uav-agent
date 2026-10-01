from project_config import qwen_settings, load_qwen_environment

if __name__ == "__main__":
    load_qwen_environment()

import json
import os
import time
import uuid
from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 导入单个无人机agent的相关模块
from agent_contracts import BatchTracker, derive_task_permissions, make_task

import rospy
from std_msgs.msg import String


system_prompt = """
    您是一个专业的无人机集群指挥系统。您需要将复杂任务分解为适合单个无人机执行的子任务。

    请遵循以下原则进行任务分解：
    1. 分析原始任务的复杂度和要求
    2. 根据无人机数量合理分配子任务
    3. 确保子任务之间协调配合，避免冲突
    4. 每个子任务应该具体、明确、可执行
    5. 考虑任务执行的逻辑顺序和空间分布
    6. 必须原样保留用户任务中的安全约束（如禁止运动、禁止飞行、仅查询不操作），不得省略、改写或弱化

    任务分解示例：

    示例1：两架无人机搜寻裂缝
    输入：两架无人机搜寻裂缝
    输出：
    {
        "iris_0": "0号无人机搜索裂缝，如果检测不到裂缝，向左侧区域继续查找",
        "iris_1": "1号无人机搜索裂缝，如果检测不到裂缝，向右侧区域继续查找"
    }

    示例2：三架无人机协同巡逻
    输入：三架无人机在区域内巡逻
    输出：
    {
        "iris_0": "0号无人机在区域北部进行巡逻，保持高度5米",
        "iris_1": "1号无人机在区域中部进行巡逻，保持高度5米", 
        "iris_2": "2号无人机在区域南部进行巡逻，保持高度5米"
    }

    示例3：0号无人机和1号无人机协同搜寻裂缝
    输入：0号无人机和1号无人机协同搜寻裂缝
    输出：
    {
        "iris_0": "0号无人机搜索裂缝并停到前方1m处，如果检测不到裂缝，向右侧区域继续查找",
        "iris_1": "1号无人机搜索裂缝并停到前方1m处，如果检测不到裂缝，向左侧区域继续查找"
    }

    """

llm_product = "Qwen_User"
# llm_product = "OpenAI"


def init_llm(llm_product):
    if llm_product != "Qwen_User":
        raise ValueError("CloudEdge V1 supports the Qwen_User provider only")
    config = qwen_settings()
    return ChatOpenAI(model=config["model"], openai_api_base=config["base_url"],
                      openai_api_key=config["key"],
                      extra_body={"enable_thinking": False}, temperature=0.3)

# 初始化LLM
master_llm = init_llm(llm_product)



def decompose_task(task_description: str) -> Dict[str, str]:
    """将总体任务分解为个体任务"""
    
    
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"请分解以下任务: {task_description}")
    ]
    
    response = master_llm.invoke(messages)
    
    # 尝试解析JSON响应
    try:
        # 查找JSON内容
        start_idx = response.content.find('{')
        end_idx = response.content.rfind('}') + 1
        json_str = response.content[start_idx:end_idx]
        
        # 解析JSON
        tasks = json.loads(json_str)
        print("@@@", tasks)
        return tasks
    except Exception as e:
        print(f"解析任务时出错: {e}")


def create_drone_publishers(drone_ids: List[str]) -> Dict[str, rospy.Publisher]:
    """为常驻的无人机 Agent 创建可复用的话题发布器"""
    publishers = {}
    for drone_id in drone_ids:
        topic_name = f"/{drone_id}/language_task"
        publisher = rospy.Publisher(topic_name, String, queue_size=10)
        publishers[drone_id] = publisher
        print(f"创建话题发布器: {topic_name}")
    
    return publishers


def main():
    """主函数"""
    
    # 初始化ROS节点
    rospy.init_node('master_node')

    drone_ids = ["iris_0", "iris_1", "iris_2"]
    drone_publishers = create_drone_publishers(drone_ids)
    active_tracker = None

    def completion_callback(drone_id, msg):
        tracker = active_tracker
        if tracker is None:
            return
        decision = tracker.accept(drone_id, msg.data)
        if decision != "accepted":
            print(f"忽略任务完成消息: {decision}")

    completion_subscribers = [
        rospy.Subscriber(
            f"/{drone_id}/task_complete",
            String,
            lambda msg, current_drone=drone_id: completion_callback(
                current_drone,
                msg
            ),
            queue_size=10
        )
        for drone_id in drone_ids
    ]
    rospy.sleep(1)
    print(f"为 {len(drone_publishers)} 架无人机初始化常驻话题完成")

    try:
        while not rospy.is_shutdown():
            try:
                user_task = input("请输入集群任务 (输入'exit'退出): ").strip()
            except EOFError:
                print("标准输入已关闭，Agent Session 退出")
                break

            if user_task.lower() in ['exit', 'quit']:
                print("收到退出指令，Agent Session 结束")
                break
            if not user_task:
                continue

            try:
                tasks = decompose_task(user_task)
                if not isinstance(tasks, dict) or not tasks:
                    print("任务分解失败，请重新输入任务")
                    continue
                print(f"任务分解结果: {tasks}")

                active_tasks = {
                    drone_id: task
                    for drone_id, task in tasks.items()
                    if drone_id in drone_publishers
                    and isinstance(task, str) and task.strip()
                }
                for drone_id in tasks.keys() - active_tasks.keys():
                    print(f"警告: 未知无人机 {drone_id}，未发布任务")
                if not active_tasks:
                    print("没有可发布的有效子任务，请重新输入")
                    continue

                pending_connections = set(active_tasks.keys())
                connection_rate = rospy.Rate(10)
                connection_deadline = time.monotonic() + float(
                    os.getenv("AGENT_CONNECTION_TIMEOUT", "60")
                )
                while (pending_connections and not rospy.is_shutdown()
                       and time.monotonic() < connection_deadline):
                    connected_drones = {
                        drone_id
                        for drone_id in pending_connections
                        if drone_publishers[drone_id].get_num_connections() > 0
                    }
                    pending_connections -= connected_drones
                    connection_rate.sleep()
                if rospy.is_shutdown():
                    break
                if pending_connections:
                    print(f"BATCH_STATUS=FAILED: Slave连接超时 {sorted(pending_connections)}")
                    continue

                batch_id = uuid.uuid4().hex
                task_payloads = {
                    drone_id: make_task(batch_id, drone_id, task,
                                        derive_task_permissions(user_task, task))
                    for drone_id, task in active_tasks.items()
                }
                active_tracker = BatchTracker(
                    batch_id, task_payloads,
                    float(os.getenv("AGENT_BATCH_TIMEOUT", "600")),
                )
                for drone_id, payload in task_payloads.items():
                    drone_publishers[drone_id].publish(
                        String(data=json.dumps(payload, ensure_ascii=False))
                    )
                    print(f"已发布任务给 {drone_id}: task_id={payload['task_id']}")

                completion_rate = rospy.Rate(2)
                print(f"等待 {len(task_payloads)} 个 agent_slave 执行完成...")
                while (active_tracker.pending() and not rospy.is_shutdown()
                       and not active_tracker.expired()):
                    completion_rate.sleep()

                summary = active_tracker.summary()
                active_tracker = None
                if summary["status"] == "SUCCESS":
                    print(f"BATCH_STATUS=SUCCESS batch_id={batch_id}")
                    print("所有 agent_slave 执行完成，等待下一项集群任务")
                else:
                    print(f"BATCH_STATUS=FAILED batch_id={batch_id} "
                          f"pending={summary['pending']}")
                    for drone_id, payload in sorted(summary["failed"].items()):
                        print(f"- {drone_id}: {payload.get('failure_reason')} "
                              f"{payload.get('unmet_requirements')}")
            except Exception as e:
                active_tracker = None
                print(f"当前任务处理出错: {e}")
                print("当前任务已结束，等待下一项集群任务")
    except (KeyboardInterrupt, rospy.ROSInterruptException):
        pass

    # 保持对 Subscriber 的引用直到 Session 结束。
    _ = completion_subscribers

if __name__ == "__main__":
    main()
