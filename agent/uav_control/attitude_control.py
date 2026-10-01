#!/usr/bin/env python
# -*- coding: utf-8 -*-
import rospy
import sys
import math
import copy
import time
import tf.transformations as tf
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from nav_msgs.msg import Odometry
import sys, select, os
import tty, termios
from geometry_msgs.msg import PoseStamped

# multirotor_num = int(sys.argv[1])

class DroneController:
    def __init__(self, uav_id, target_yaw, target_pitch, target_roll):
        # 初始化参数
        self.uav_id = uav_id                    # 无人机ID
        self.multirotor_type = 'iris'           # 机型(固定为iris)
        
        # 将角度转换为弧度
        self.target_yaw = math.radians(float(target_yaw))      # 目标偏航角(弧度)
        self.target_pitch = math.radians(float(target_pitch))  # 目标俯仰角(弧度)
        self.target_roll = math.radians(float(target_roll))    # 目标横滚角(弧度)
        
        self.current_pose = Pose()              # 当前位姿
        self.hold_position = None               # 姿态控制开始前锁存的悬停位置
        self.attitude_threshold = 0.05          # 角度到达判定阈值(弧度，约2.86度)
        
        # 创建ROS发布器
        self.cmd_pose_pub = rospy.Publisher(f'/xtdrone/{self.multirotor_type}_{self.uav_id}/cmd_pose_enu', Pose, queue_size=10)
        
        # 创建控制命令发布器
        self.cmd_pub = rospy.Publisher(f'/xtdrone/{self.multirotor_type}_{self.uav_id}/cmd', String, queue_size=10)
        
        # 订阅无人机状态
        rospy.Subscriber(f'/iris_{self.uav_id}/mavros/local_position/pose',PoseStamped,self.odometry_callback)

    def odometry_callback(self, data):
        """位置和姿态信息回调函数"""
        self.current_pose.position = data.pose.position  # 当前位置
        self.current_pose.orientation = data.pose.orientation  # 当前姿态

    def wait_for_initial_pose(self, timeout=10.0):
        """等待有效首帧位姿，并只锁存一次悬停位置"""
        topic = f'/iris_{self.uav_id}/mavros/local_position/pose'
        try:
            pose_msg = rospy.wait_for_message(topic, PoseStamped, timeout=timeout)
        except rospy.ROSException:
            rospy.logerr(f"等待 {topic} 超时（{timeout:.1f}秒），取消姿态控制")
            return False

        self.odometry_callback(pose_msg)
        self.hold_position = copy.deepcopy(pose_msg.pose.position)
        print(f"锁存悬停位置: ({self.hold_position.x:.3f}, "
              f"{self.hold_position.y:.3f}, {self.hold_position.z:.3f})")
        return True

    def get_current_euler(self):
        """从四元数获取当前欧拉角(roll, pitch, yaw)"""
        quaternion = (
            self.current_pose.orientation.x,
            self.current_pose.orientation.y,
            self.current_pose.orientation.z,
            self.current_pose.orientation.w
        )
        return tf.euler_from_quaternion(quaternion)  # 返回(roll, pitch, yaw)

    def check_arrival(self):
        """检查是否达到目标姿态"""
        current_roll, current_pitch, current_yaw = self.get_current_euler()
        
        # 计算角度差
        yaw_error = self.target_yaw - current_yaw
        yaw_diff = abs(math.atan2(math.sin(yaw_error), math.cos(yaw_error)))
        pitch_diff = abs(self.target_pitch - current_pitch)
        roll_diff = abs(self.target_roll - current_roll)
        
        # 检查所有角度差是否都在阈值内
        return yaw_diff < self.attitude_threshold and \
               pitch_diff < self.attitude_threshold and \
               roll_diff < self.attitude_threshold

    def send_control_commands(self):
        """发送控制指令"""
        # 1. 切换到OFFBOARD模式
        self.cmd_pub.publish("OFFBOARD")
        rospy.sleep(1)
        
        # 2. 解锁无人机
        self.cmd_pub.publish("ARM")
        rospy.sleep(1)
        
        print(f"开始调整姿态到目标角度(Yaw: {math.degrees(self.target_yaw):.1f}°, "
              f"Pitch: {math.degrees(self.target_pitch):.1f}°, "
              f"Roll: {math.degrees(self.target_roll):.1f}°)...")

    def euler_to_quaternion(self, roll, pitch, yaw):
        """将欧拉角转换为四元数"""
        quaternion = tf.quaternion_from_euler(roll, pitch, yaw)
        return quaternion  # 返回(x, y, z, w)

    def build_target_pose(self):
        """构造固定悬停位置和目标姿态"""
        target_pose = Pose()
        target_pose.position = copy.deepcopy(self.hold_position)

        quaternion = self.euler_to_quaternion(
            self.target_roll,
            self.target_pitch,
            self.target_yaw
        )
        target_pose.orientation.x = quaternion[0]
        target_pose.orientation.y = quaternion[1]
        target_pose.orientation.z = quaternion[2]
        target_pose.orientation.w = quaternion[3]
        return target_pose

    def prepublish_target(self, duration=1.2):
        """进入OFFBOARD前连续发送有效目标，避免使用通信节点的旧目标"""
        if self.hold_position is None:
            rospy.logerr("尚未锁存悬停位置，取消预发布")
            return False

        target_pose = self.build_target_pose()
        rate = rospy.Rate(30)
        deadline = time.monotonic() + duration
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            self.cmd_pose_pub.publish(target_pose)
            rate.sleep()

        return not rospy.is_shutdown()

    def adjust_attitude(self, timeout=30.0):
        """执行姿态调整主循环"""
        rate = rospy.Rate(30)  # 控制频率30Hz
        target_pose = self.build_target_pose()
        deadline = time.monotonic() + timeout
        
        while not rospy.is_shutdown():
            if self.check_arrival():
                print("已到达目标姿态!")
                return True

            if time.monotonic() >= deadline:
                rospy.logerr(f"姿态调整超时（{timeout:.1f}秒），停止等待")
                return False
            
            # 发布姿态指令
            self.cmd_pose_pub.publish(target_pose)
            rate.sleep()

        return False

if __name__ == "__main__":
    # 参数检查
    if len(sys.argv) != 5:
        print("使用方法: adjust_attitude.py <无人机编号> <目标偏航角(度)> <目标俯仰角(度)> <目标横滚角(度)>")
        sys.exit(1)
    
    # 初始化ROS节点
    rosnode_name = 'attitude_control_iris' + sys.argv[1]
    rospy.init_node(rosnode_name)
    
    try:
        # 创建控制器实例
        controller = DroneController(
            uav_id=int(sys.argv[1]),  # 无人机编号
            target_yaw=sys.argv[2],   # 偏航角参数
            target_pitch=sys.argv[3], # 俯仰角参数
            target_roll=sys.argv[4]   # 横滚角参数
        )
        
        # 等待有效首帧并锁存悬停位置
        if not controller.wait_for_initial_pose(timeout=10.0):
            sys.exit(1)

        # 进入OFFBOARD前连续预发布有效目标
        if not controller.prepublish_target(duration=1.2):
            sys.exit(1)

        # 发送控制指令并开始调整姿态
        controller.send_control_commands()
        if not controller.adjust_attitude(timeout=30.0):
            sys.exit(1)
        
    except rospy.ROSInterruptException:
        print("程序被中断")
