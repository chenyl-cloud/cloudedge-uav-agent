import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import math
from pyquaternion import Quaternion
import tf
import sys
import copy
import os
from gazebo_msgs.msg import ModelStates
from sensor_msgs.msg import Image

vehicle_num = sys.argv[1]
local_pose = PoseStamped()
local_pose_gps = PoseStamped()
local_camera_pose = PoseStamped()

local_odo = Odometry()

local_pose.header.frame_id = 'world'
local_pose_gps.header.frame_id = 'world'
local_camera_pose.header.frame_id = 'world'
local_odo.header.frame_id = 'world'



    
import yaml
# 测试你的YAML文件
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
config_path = os.path.join(PROJECT_ROOT, 'launch', 'config.yaml')
try:
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        BIAS = config.get('BIAS', [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        print("读取config的BIAS值为:", BIAS)
except Exception as e:
    print(f"警告: 读取配置文件时出错: {e}，使用默认BIAS值")
    BIAS = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]



# quaternion = tf.transformations.quaternion_from_euler(-math.pi/2, 0, -math.pi/2)
# q = Quaternion([quaternion[3],quaternion[0],quaternion[1],quaternion[2]])

# quaternion_gps = tf.transformations.quaternion_from_euler(-math.pi/2, 0, -math.pi/2)
# q_gps = Quaternion([quaternion_gps[3], quaternion_gps[0], quaternion_gps[1], quaternion_gps[2]])


def gazebo_callback(data):
    # 通过名字筛选模型（iris_0 或 iris_1）
    model_name = vehicle_num
    # print(f"vehicle_num是: {vehicle_num}")
    gazebo_index = data.name.index(model_name)
    # print(f"Gazebo中{model_name} 的序号是: {gazebo_index}")

    # iris_id = int(model_name.split('_')[1])
    # print(f"{model_name} 的ID是: {iris_id}")

    # rospy.loginfo(f"{vehicle_num} Orientation: x={orientation.x}, y={orientation.y}, z={orientation.z}, w={orientation.w}")

    # uav_pose
    local_pose.header.stamp = rospy.Time.now()

    local_pose.pose.position.x = data.pose[gazebo_index].position.x
    local_pose.pose.position.y = data.pose[gazebo_index].position.y
    local_pose.pose.position.z = data.pose[gazebo_index].position.z

    local_pose.pose.orientation.w = data.pose[gazebo_index].orientation.w
    local_pose.pose.orientation.x = data.pose[gazebo_index].orientation.x
    local_pose.pose.orientation.y = data.pose[gazebo_index].orientation.y
    local_pose.pose.orientation.z = data.pose[gazebo_index].orientation.z

    # uav_odo
    local_odo.header.stamp = rospy.Time.now()
    
    local_odo.pose.pose.position.x = data.pose[gazebo_index].position.x
    local_odo.pose.pose.position.y = data.pose[gazebo_index].position.y
    local_odo.pose.pose.position.z = data.pose[gazebo_index].position.z

    local_odo.pose.pose.orientation = data.pose[gazebo_index].orientation

    # camera_pose
    local_camera_pose.header.stamp = rospy.Time.now()

    local_camera_pose.pose.position.x = data.pose[gazebo_index].position.x
    local_camera_pose.pose.position.y = data.pose[gazebo_index].position.y
    local_camera_pose.pose.position.z = data.pose[gazebo_index].position.z

    quaternion = tf.transformations.quaternion_from_euler(-math.pi/2, 0, -math.pi/2)
    q = Quaternion([quaternion[3],quaternion[0],quaternion[1],quaternion[2]])
    q_= Quaternion([data.pose[gazebo_index].orientation.w,data.pose[gazebo_index].orientation.x,
                    data.pose[gazebo_index].orientation.y,data.pose[gazebo_index].orientation.z])
    q_ = q_*q
    local_camera_pose.pose.orientation.w = q_[0]
    local_camera_pose.pose.orientation.x = q_[1]
    local_camera_pose.pose.orientation.y = q_[2]
    local_camera_pose.pose.orientation.z = q_[3]
    

    
    
    



def gps_callback(data):    
    global global_odom, local_pose
    
    # 更新local_pose
    local_pose.pose.position.x = data.pose.pose.position.x + BIAS[0]
    local_pose.pose.position.y = data.pose.pose.position.y + BIAS[1]
    local_pose.pose.position.z = data.pose.pose.position.z + BIAS[2]
    # local_pose.pose.position.x = data.pose.pose.position.x 
    # local_pose.pose.position.y = data.pose.pose.position.y 
    # local_pose.pose.position.z = data.pose.pose.position.z 
    
    # 处理姿态
    q_ = Quaternion([data.pose.pose.orientation.w, 
                    data.pose.pose.orientation.x,
                    data.pose.pose.orientation.y,
                    data.pose.pose.orientation.z])
    # q_ = q_ * q_gps
    
    local_pose.pose.orientation.w = q_[0]
    local_pose.pose.orientation.x = q_[1]
    local_pose.pose.orientation.y = q_[2]
    local_pose.pose.orientation.z = q_[3]


def image_callback(msg):
    """
    深度图像回调函数，修改frame_id后重新发布
    """
    try:
        # 创建新的消息对象（或者直接修改原消息）
        modified_msg = Image()
        
        # 复制所有字段
        modified_msg.header = msg.header
        modified_msg.height = msg.height
        modified_msg.width = msg.width
        modified_msg.encoding = msg.encoding
        modified_msg.is_bigendian = msg.is_bigendian
        modified_msg.step = msg.step
        modified_msg.data = msg.data
        
        # 修改frame_id为"world"
        modified_msg.header.frame_id = "world"
        
        modified_msg.header.stamp = rospy.Time.now()
        
        # 发布修改后的消息
        img_pub.publish(modified_msg)
        
        # 可选：打印日志（频率不要太高）
        # rospy.loginfo_once("成功修改并发布深度图像，frame_id: world")
        
    except Exception as e:
        rospy.logerr(f"处理深度图像时出错: {e}")

rospy.init_node(vehicle_num+'_pose_transfer')
# rospy.Subscriber(vehicle_num+"/mavros/global_position/local", Odometry, gps_callback, queue_size=1)
rospy.Subscriber("/gazebo/model_states", ModelStates, gazebo_callback, queue_size=10)
rospy.Subscriber(f"/{vehicle_num}/realsense/depth_camera/depth/image_raw", Image, image_callback)
        


# position_pub = rospy.Publisher(vehicle_num+"/mavros/vision_pose/pose", PoseStamped, queue_size=1)
position_pub = rospy.Publisher(vehicle_num+"/mavros/vision_pose/pose", PoseStamped, queue_size=1)
camera_pos_pub = rospy.Publisher(vehicle_num+"/camera/pose", PoseStamped, queue_size=1)
odometry_pub = rospy.Publisher(vehicle_num+"/odometry", Odometry, queue_size=1)
img_pub = rospy.Publisher(f"/{vehicle_num}/realsense/depth_camera/depth/image_modified",  Image,  queue_size=10)

rate = rospy.Rate(60) 

try:
    while not rospy.is_shutdown():
        camera_pos_pub.publish(local_camera_pose)
        position_pub.publish(local_pose)
        odometry_pub.publish(local_odo)
        rate.sleep()
except rospy.ROSInterruptException:
    pass
