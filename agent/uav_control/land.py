#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from std_msgs.msg import String
import sys, select, os
import tty, termios

multirotor_num = int(sys.argv[1])

def land_uav():
    # 初始化ROS节点
    rospy.init_node('direct_land_controller', anonymous=True)
    
    # 从参数服务器获取无人机ID，如果没有设置则默认为0
    # uav_id = rospy.get_param('~uav_id', 0)
    uav_id = multirotor_num
    
    # 创建发布器，发布降落指令到对应无人机
    land_cmd = rospy.Publisher('/xtdrone/iris_{}/cmd'.format(uav_id), String, queue_size=10)
    
    # 等待连接建立
    rospy.sleep(1)
    
    # 创建降落指令消息
    cmd_msg = String()
    cmd_msg.data = 'AUTO.LAND'
    
    # 发布降落指令
    land_cmd.publish(cmd_msg)
    rospy.loginfo("Published LAND command to UAV {}".format(uav_id))
    
    # 短暂等待确保指令发送成功
    rospy.sleep(0.5)

if __name__ == '__main__':
    try:
        land_uav()
    except rospy.ROSInterruptException:
        pass