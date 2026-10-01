from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
# from memory import DroneMemory  # 导入记忆模块



@dataclass
class DroneMemory:
    """无人机记忆模块，用于存储无人机状态和检测历史"""
    is_communicating: bool = False  # 是否通信
    is_hovering: bool = False       # 是否悬停
    is_positioning_enabled: bool = False  # 是否开启定位
    detected_targets: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)  # 检测过的目标 {名称: (x, y, z)}
    
    def add_detected_target(self, target_name: str, position: Tuple[float, float, float]):
        """添加检测到的目标位置"""
        self.detected_targets[target_name] = position
    
    def has_detected_target(self, target_name: str) -> bool:
        """检查是否已经检测过某个目标"""
        return target_name in self.detected_targets
    
    def get_target_position(self, target_name: str) -> Optional[Tuple[float, float, float]]:
        """获取指定目标的位置，如果不存在则返回None"""
        return self.detected_targets.get(target_name)
    
    def get_all_targets(self) -> Dict[str, Tuple[float, float, float]]:
        """获取所有检测过的目标"""
        return self.detected_targets.copy()
    


@dataclass
class DroneState:
    messages: List[BaseMessage]
    current_step: int = 0
    max_steps: int = 20
    final_answer: Optional[str] = None
    history: List[Dict[str, Any]] = None
    memory: DroneMemory = field(default_factory=DroneMemory)  # 无人机记忆模块
    
    def __post_init__(self):
        if self.history is None:
            self.history = []


# @dataclass
# class DroneState:
#     messages: List[BaseMessage]
#     current_step: int = 0
#     max_steps: int = 10
#     final_answer: Optional[str] = None
#     history: List[Dict[str, Any]] = None
#     memory: Dict[str, Any] = None  # 新增记忆字段
    
#     def __post_init__(self):
#         if self.history is None:
#             self.history = []
#         if self.memory is None:
#             self.memory = {"visited_points": [], "completed_tasks": []}  # 存储历史坐标和任务