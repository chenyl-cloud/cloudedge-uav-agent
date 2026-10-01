#!/usr/bin/env python
# -*- coding: utf-8 -*-
import rospy
import sys
import math
import time
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

gps = True

class DroneController:
    def __init__(self, uav_id, target_x, target_y, target_z):
        # 初始化参数
        self.uav_id = int(uav_id)                    # 无人机ID
        self.multirotor_type = 'iris'           # 机型(固定为iris)
        self.target_x = float(target_x)         # 目标X坐标(ENU坐标系)
        self.target_y = float(target_y)         # 目标Y坐标(ENU坐标系)
        self.target_z = float(target_z)
        self.delta_x = 0
        self.delta_y = 0
        self.delta_z = 0
        self.current_pose = [0.0, 0.0, 0.0]     # 当前坐标[x,y,z]
        self.pose_received = False
        self.arrival_threshold = 0.2           # 到达判定阈值(米)
        
        # 创建ROS发布器
        self.cmd_pose_pub = rospy.Publisher(f'/xtdrone/{self.multirotor_type}_{self.uav_id}/cmd_pose_enu',Pose,queue_size=10)
        
        # 创建控制命令发布器
        self.cmd_pub = rospy.Publisher(f'/xtdrone/{self.multirotor_type}_{self.uav_id}/cmd',String,queue_size=10)
        
        # 订阅无人机状态
        rospy.Subscriber(f'/iris_{self.uav_id}/mavros/local_position/pose',PoseStamped,self.odometry_callback)

    def odometry_callback(self, data):
        """位置信息回调函数"""
        self.current_pose[0] = data.pose.position.x  # 当前X坐标
        self.current_pose[1] = data.pose.position.y  # 当前Y坐标
        self.current_pose[2] = data.pose.position.z  # 当前高度
        self.pose_received = True

    def wait_for_initial_pose(self, timeout=10.0):
        """等待有效首帧位姿，避免用初始化零值判断位置状态"""
        topic = f'/iris_{self.uav_id}/mavros/local_position/pose'
        try:
            pose_msg = rospy.wait_for_message(topic, PoseStamped, timeout=timeout)
        except rospy.ROSException:
            rospy.logerr(f"等待 {topic} 超时（{timeout:.1f}秒），取消位置控制")
            return False

        self.odometry_callback(pose_msg)
        return True

    def build_target_pose(self):
        """构造固定位置目标"""
        target_pose = Pose()
        target_pose.position.x = self.target_x
        target_pose.position.y = self.target_y
        target_pose.position.z = self.target_z
        return target_pose

    def prepublish_target(self, duration=1.2):
        """进入OFFBOARD前连续发送目标，满足PX4的setpoint预流要求"""
        if not self.pose_received:
            rospy.logerr("尚未收到有效位姿，取消目标预发布")
            return False

        target_pose = self.build_target_pose()
        rate = rospy.Rate(30)
        deadline = time.monotonic() + duration
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            self.cmd_pose_pub.publish(target_pose)
            rate.sleep()

        return not rospy.is_shutdown()

    def send_control_commands(self):
        """发送控制指令"""
        # 1. 切换到OFFBOARD模式
        self.cmd_pub.publish("OFFBOARD")
        rospy.sleep(1)
        
        # 2. 解锁无人机
        self.cmd_pub.publish("ARM")
        rospy.sleep(1)
        
        print(f"开始向目标位置({self.target_x}, {self.target_y}, {self.target_z})飞行...")

    def check_arrival(self):
        """检查是否到达目标点"""

        if gps==True:
            dx = self.target_x - self.current_pose[0]
            dy = self.target_y - self.current_pose[1]
            dz = self.target_z - self.current_pose[2]
        else:
            dx = self.target_x - self.current_pose[0]
            dy = self.target_y - self.current_pose[1]
            dz = self.target_z - self.current_pose[2]
        # print("delta ", dx, dy, dz)
        return math.sqrt(dx**2 + dy**2 + dz**2) < self.arrival_threshold
    

    def fly_to_target(self):
        """执行飞行控制主循环"""
        rate = rospy.Rate(30)  # 控制频率30Hz
        target_pose = self.build_target_pose()
        
        while not rospy.is_shutdown():
            if self.check_arrival():
                print("已到达目标位置!")
                break
            
            # 发布位置指令
            self.cmd_pose_pub.publish(target_pose)
            rate.sleep()

if __name__ == "__main__":
    # 参数检查
    # if len(sys.argv) != 4:
    #     print("使用方法: fly.py <目标X坐标> <目标Y坐标>")
    #     sys.exit(1)
    
    # 初始化ROS节点
    rosnode_name = 'position_control_iris_' + sys.argv[1]
    rospy.init_node(rosnode_name)
    
    try:
        # 创建控制器实例
        controller = DroneController(
            uav_id=sys.argv[1],  # 无人机编号
            target_x=sys.argv[2],    # X坐标参数
            target_y=sys.argv[3],     # Y坐标参数
            target_z=sys.argv[4]
        )
        
        # 等待有效首帧位姿
        if not controller.wait_for_initial_pose(timeout=10.0):
            sys.exit(1)

        # 进入OFFBOARD前连续预发布固定目标
        if not controller.prepublish_target(duration=1.2):
            sys.exit(1)

        # 发送控制指令并开始飞行
        controller.send_control_commands()
        controller.fly_to_target()
        
    except rospy.ROSInterruptException:
        print("程序被中断")
