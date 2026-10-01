import rospy
from sensor_msgs.msg import Image
import numpy as np
# from transformers import OwlViTProcessor, OwlViTForObjectDetection
import torch
from PIL import Image as PILImage
from typing import List, Dict
import time
import cv2
import sys
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from pyquaternion import Quaternion
import tf
import math
import struct
import yaml
import os
import sys
import threading

from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 定义全局变量
DEPTH_THRESH = 15
color_image = None
depth_image = None
local_pose = PoseStamped()
local_pose.header.frame_id = 'world'

camera_intrinsics = np.array([[554.0, 0.0, 320.0], 
                                [0.0, 554.0, 240.5], 
                                [0.0, 0.0, 1.0]])

# 测试你的YAML文件
config_path = os.path.join(PROJECT_ROOT, 'launch', 'config.yaml')
try:
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        BIAS = config.get('BIAS', [0.0, 0.0, 0.0])  # 
        print("读取config的BIAS值为:", config.get('BIAS'))
except Exception as e:
    print(f"警告: 读取配置文件时出错: {e}，使用默认BIAS值")
    BIAS = [0.0, 0.0, 0.0]


gps = True

drone_num = None
object_descriptions = [None]

# 新增：发布检测结果图像的发布者
detect_result_pub = None

# YOLO 模型全局变量
yolo_model = None

# 默认保持原测试阈值；真实链路验收时可用环境变量临时覆盖
YOLO_CONFIDENCE = float(os.environ.get("CRACK_DETECTION_CONF", "0.01"))

# 输入元数据只记录一次，避免相机高频回调刷日志
color_input_info_logged = False
depth_input_info_logged = False

# CPU推理可能超过Timer周期，禁止同一模型并发推理并保证关闭时等待当前帧完成
processing_lock = threading.Lock()
shutdown_requested = False

def parse_arguments():
    """解析命令行参数"""
    global drone_num, object_descriptions

    if len(sys.argv) < 2:
        print("错误: 需要提供参数")
        return None, None
    
    # 获取所有参数（不包括脚本名）
    args = sys.argv[1:]
    
    # 将所有参数合并为一个字符串
    full_arg = " ".join(args)
    
    # 使用空格分割参数，第一个部分是无人机序号，其余部分是目标描述
    parts = full_arg.split()
    
    if len(parts) < 2:
        print("错误: 参数格式不正确，应为 '无人机序号 目标描述'")
        return None, None
    
    drone_num = parts[0]  # 无人机序号
    object_description = " ".join(parts[1:])  # 目标描述
    object_descriptions = [object_description]


parse_arguments()

# 日志文件路径
LOG_FILE_PATH = os.path.join(SCRIPT_DIR, f"current_detect_{drone_num}.log")

class FileLogger:
    """自定义文件日志记录器"""
    
    def __init__(self, log_file_path):
        self.log_file_path = log_file_path
        self._clear_log_file()
        
    def _clear_log_file(self):
        """清空日志文件"""
        try:
            with open(self.log_file_path, 'w', encoding='utf-8') as f:
                f.write("")  # 清空文件内容
        except Exception as e:
            print(f"清空日志文件失败: {e}")
    
    def _write_to_file(self, level, message):
        """将日志消息写入文件"""
        try:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            log_entry = f"[{timestamp}] [{level}] {message}\n"
            with open(self.log_file_path, 'a', encoding='utf-8') as f:
                f.write(log_entry)
        except Exception as e:
            print(f"写入日志文件失败: {e}")
    
    def info(self, message):
        """记录信息级别日志"""
        rospy.loginfo(message)
        self._write_to_file("INFO", message)
    
    def warn(self, message):
        """记录警告级别日志"""
        rospy.logwarn(message)
        self._write_to_file("WARN", message)
    
    def error(self, message):
        """记录错误级别日志"""
        rospy.logerr(message)
        self._write_to_file("ERROR", message)
    
    def debug(self, message):
        """记录调试级别日志"""
        rospy.logdebug(message)
        self._write_to_file("DEBUG", message)

# 创建全局日志记录器实例
logger = FileLogger(LOG_FILE_PATH)


        
def imgmsg_to_cv2(img_msg, encoding='bgr8'):
    """
    手动将ROS Image消息转换为OpenCV图像
    支持常见的图像编码格式
    """
    try:
        # 获取图像数据
        data = img_msg.data
        
        # 根据编码格式处理图像
        if encoding == 'bgr8' or encoding == 'rgb8':
            # RGB/BGR图像
            if img_msg.encoding == 'bgr8' or img_msg.encoding == 'rgb8' or img_msg.encoding == '8UC3':
                # 直接转换3通道图像
                cv_image = np.frombuffer(data, dtype=np.uint8).reshape(
                    img_msg.height, img_msg.width, 3)
                
                # 如果需要转换颜色空间
                if encoding == 'rgb8' and img_msg.encoding == 'bgr8':
                    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                elif encoding == 'bgr8' and img_msg.encoding == 'rgb8':
                    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
                    
            else:
                # rospy.logwarn(f"不支持的彩色图像编码: {img_msg.encoding}")
                logger.warn(f"不支持的彩色图像编码: {img_msg.encoding}")
                return None
        
        # d435i的深度相机深度单位是毫米
        elif encoding == '32FC1':
            # 32位浮点深度图像
            if img_msg.encoding == '32FC1':
                cv_image = np.frombuffer(data, dtype=np.float32).reshape(
                    img_msg.height, img_msg.width)
            elif img_msg.encoding == '16UC1':
                # 16UC1转换为32FC1（毫米转米）
                cv_image = np.frombuffer(data, dtype=np.uint16).reshape(
                    img_msg.height, img_msg.width)
                cv_image = cv_image.astype(np.float32) / 1000.0  # 毫米转米
            else:
                # rospy.logwarn(f"不支持的深度图像编码: {img_msg.encoding}")
                logger.warn(f"不支持的深度图像编码: {img_msg.encoding}")
                return None
                
        elif encoding == '16UC1':
            # 16位无符号整数深度图像
            if img_msg.encoding == '16UC1':
                cv_image = np.frombuffer(data, dtype=np.uint16).reshape(
                    img_msg.height, img_msg.width)
            elif img_msg.encoding == '32FC1':
                # 32FC1转换为16UC1（米转毫米）
                cv_image = np.frombuffer(data, dtype=np.float32).reshape(
                    img_msg.height, img_msg.width)
                cv_image = (cv_image * 1000.0).astype(np.uint16)  # 米转毫米
            else:
                # rospy.logwarn(f"不支持的深度图像编码: {img_msg.encoding}")
                logger.warn(f"不支持的深度图像编码: {img_msg.encoding}")
                return None
                
        elif encoding == 'mono8':
            # 单通道灰度图像
            if img_msg.encoding == 'mono8' or img_msg.encoding == '8UC1':
                cv_image = np.frombuffer(data, dtype=np.uint8).reshape(
                    img_msg.height, img_msg.width)
            else:
                logger.warn(f"不支持的灰度图像编码: {img_msg.encoding}")
                return None
                
        else:
            logger.warn(f"不支持的输出编码: {encoding}")
            return None
        
        return cv_image
        
    except Exception as e:
        logger.error(f"图像转换错误: {e}")
        return None




def cv2_to_imgmsg(cv_image, encoding="rgb8"):
    """
    将OpenCV图像转换为ROS Image消息
    """
    try:
        img_msg = Image()
        img_msg.height = cv_image.shape[0]
        img_msg.width = cv_image.shape[1]
        img_msg.encoding = encoding
        img_msg.is_bigendian = 0
        img_msg.header.stamp = rospy.Time.now()
        
        # 确保图像数据是连续的
        if not cv_image.flags['C_CONTIGUOUS']:
            cv_image = np.ascontiguousarray(cv_image)
        
        if len(cv_image.shape) == 3:  # 彩色图像
            img_msg.step = cv_image.shape[1] * cv_image.shape[2]
            # 确保是RGB顺序
            if encoding == "rgb8" and cv_image.shape[2] == 3:
                # 如果OpenCV图像是BGR，转换为RGB
                if cv_image.dtype == np.uint8:
                    # 检查通道顺序
                    if cv_image[0,0,0] == color_image[0,0,2]:  # 如果是BGR
                        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        else:  # 灰度图像
            img_msg.step = cv_image.shape[1]
            
        img_msg.data = cv_image.tobytes()
        return img_msg
        
    except Exception as e:
        logger.error(f"ROS图像消息创建错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None




def odo_callback(data):    
    global drone_num, object_descriptions, local_pose

    local_pose.pose.position.x = data.pose.position.x
    local_pose.pose.position.y = data.pose.position.y
    local_pose.pose.position.z = data.pose.position.z
    if gps == True:
        local_pose.pose.position.x = data.pose.position.x + BIAS[0]
        local_pose.pose.position.y = data.pose.position.y + BIAS[1]
        local_pose.pose.position.z = data.pose.position.z + BIAS[2]

    q_ = Quaternion([data.pose.orientation.w, 
                    data.pose.orientation.x,
                    data.pose.orientation.y,
                    data.pose.orientation.z])
    
    local_pose.pose.orientation.w = q_[0]
    local_pose.pose.orientation.x = q_[1]
    local_pose.pose.orientation.y = q_[2]
    local_pose.pose.orientation.z = q_[3]

def transform_camera_to_world(object_3d_coordinates, camera_pose, is_direction=False):

    # 将输入坐标转换为numpy数组方便计算
    object_cam_coords = np.array(object_3d_coordinates)
    print(object_cam_coords)
    
    # 提取相机位置并转换为numpy数组
    camera_position = np.array([
        camera_pose.pose.position.x,
        camera_pose.pose.position.y,
        camera_pose.pose.position.z
    ])
    
    # 提取相机姿态四元数
    q_w = camera_pose.pose.orientation.w
    q_x = camera_pose.pose.orientation.x
    q_y = camera_pose.pose.orientation.y
    q_z = camera_pose.pose.orientation.z
    
    # 创建四元数对象
    q_camera = Quaternion(q_w, q_x, q_y, q_z)
    
    # 获取旋转矩阵
    rotation_matrix = q_camera.rotation_matrix
    
    # 应用旋转和平移变换
    # 世界坐标 = 旋转矩阵 × 相机坐标 + 相机位置
    # object_world_coords = np.dot(rotation_matrix, object_cam_coords) + camera_position

    # 应用旋转和平移变换
    if is_direction:
        # 对于方向向量，只应用旋转，不应用平移
        object_world_coords = np.dot(rotation_matrix, object_cam_coords)
    else:
        # 对于位置坐标，应用旋转和平移，但是如果没有camerapose，这个输出就是0
        object_world_coords = np.dot(rotation_matrix, object_cam_coords) + camera_position
        # print("@@@")
        # print(object_world_coords)
    
    # 转换为列表形式返回
    return object_world_coords.tolist()


def detect_objects(image, object_descriptions: List[str]) -> List[Dict]:
    global yolo_model

    # ROS回调统一保存为RGB；Ultralytics接收numpy数组时使用OpenCV的BGR顺序
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # print(f"原始图像类型: {type(image)}")
    # print(f"原始图像形状: {image.shape}")
    results = yolo_model.predict(image_bgr, conf=YOLO_CONFIDENCE, iou=0.4)[0]
    names = results.names
    boxes = results.boxes.data.tolist()
    # print(results)
    # print("boxes: ", boxes)

    # pil_image = PILImage.fromarray(image)

    # inputs = processor(text=object_descriptions, images=pil_image, return_tensors="pt")

    # with torch.no_grad():
    #     outputs = model(**inputs)

    # target_sizes = torch.Tensor([pil_image.size[::-1]])

    # # results = processor.post_process_grounded_object_detection(
    # results = processor.post_process_object_detection(
    #     outputs=outputs, 
    #     threshold=confidence_threshold, 
    #     target_sizes=target_sizes
    # )

    detections = []

    for obj in boxes:
        left, top, right, bottom = int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3])
        confidence = obj[4]
        label = int(obj[5])

        class_name = names[label]

        detection = {
            "object_name": class_name,
            "bbox": [left, top, right, bottom],
            "confidence": float(confidence)
        }
        detections.append(detection)

        logger.info(f"检测结果：: {detections}")
        # print("检测结果：", detections)

    # for i, result in enumerate(results):
    #     boxes, scores, labels = result["boxes"], result["scores"], result["labels"]
    #     for box, score, label in zip(boxes, scores, labels):
    #         object_name = object_descriptions[label]
    #         box_coords = [round(coord, 2) for coord in box.tolist()]
    #         detection = {
    #             "object_name": object_name,
    #             "bbox": box_coords,
    #             "confidence": round(score.item(), 4)
    #         }
    #         detections.append(detection)

    return detections

def depth_to_3d(depth_image, bbox: List[int], camera_intrinsics: np.array) -> List[float]:
    """
    将深度图像和物体边界框转换为三维坐标
    """
    # 获取边界框中心
    xmin, ymin, xmax, ymax = bbox
    cx = int((xmin + xmax) / 2)
    cy = int((ymin + ymax) / 2)
    # print("box center:", cx, " ", cy)

    
    # 确保坐标在图像范围内
    height, width = depth_image.shape
    cx = max(0, min(cx, width - 1))
    cy = max(0, min(cy, height - 1))
    
    # 获取深度值
    depth_value = depth_image[cy, cx]
    # print("depth value:", depth_value)
    logger.info(f"物体中心的深度值: {depth_value}")
    # 检查深度值是否有效
    depth_valid = not (np.isnan(depth_value) or np.isinf(depth_value) or depth_value <= 0 or depth_value > DEPTH_THRESH)
    
    # # 使用深度信息计算三维坐标
    # x = (cx - camera_intrinsics[0, 2]) * depth_value / camera_intrinsics[0, 0]
    # y = (cy - camera_intrinsics[1, 2]) * depth_value / camera_intrinsics[1, 1]
    # z = depth_value

    # Xw = z
    # Yw = -x
    # Zw = -y
    
    # return [Xw, Yw, Zw]

    if depth_valid:
        # 使用深度信息计算三维坐标
        x = (cx - camera_intrinsics[0, 2]) * depth_value / camera_intrinsics[0, 0]
        y = (cy - camera_intrinsics[1, 2]) * depth_value / camera_intrinsics[1, 1]
        z = depth_value

        Xw = z
        Yw = -x
        Zw = -y
        
        return [Xw, Yw, Zw], True
    else:
        # 深度无效，计算单位方向向量
        x = (cx - camera_intrinsics[0, 2]) / camera_intrinsics[0, 0]
        y = (cy - camera_intrinsics[1, 2]) / camera_intrinsics[1, 1]
        z = 1.0
        
        # 归一化为单位向量
        norm = np.sqrt(x**2 + y**2 + z**2)
        x /= norm
        y /= norm
        z /= norm
        
        Xw = z
        Yw = -x
        Zw = -y
        
        return [Xw, Yw, Zw], False

def color_image_callback(color_image_msg: Image):
    global color_image, color_input_info_logged
    try:
        # 检查消息数据是否为空
        if not color_image_msg.data:
            logger.warn("彩色图像话题数据为空，没有接收到有效图像数据")
            return
        # 使用自定义转换函数
        cv_image = imgmsg_to_cv2(color_image_msg, 'rgb8')
        if cv_image is not None:
            color_image = cv_image
            if not color_input_info_logged:
                logger.info(
                    f"彩色图像输入: encoding={color_image_msg.encoding}, "
                    f"shape={color_image.shape}, dtype={color_image.dtype}"
                )
                color_input_info_logged = True
        else:
            logger.warn("彩色图像转换失败")
    except Exception as e:
        logger.error(f"彩色图像回调错误: {e}")

def depth_image_callback(depth_image_msg: Image):
    global depth_image, depth_input_info_logged
    try:
        if not depth_image_msg.data:
            logger.warn("深度图像话题数据为空，没有接收到有效图像数据")
            return
        # 使用自定义转换函数，支持16UC1编码
        cv_image = imgmsg_to_cv2(depth_image_msg, '32FC1')
        if cv_image is not None:
            depth_image = cv_image
            if not depth_input_info_logged:
                valid_depth = depth_image[np.isfinite(depth_image) & (depth_image > 0)]
                depth_range = (
                    f"[{valid_depth.min():.3f}, {valid_depth.max():.3f}]m"
                    if valid_depth.size else "无有效深度"
                )
                logger.info(
                    f"深度图像输入: encoding={depth_image_msg.encoding}, "
                    f"shape={depth_image.shape}, dtype={depth_image.dtype}, "
                    f"range={depth_range}"
                )
                depth_input_info_logged = True
        #     rospy.loginfo(f"深度图像转换成功，编码: {depth_image_msg.encoding}, 形状: {depth_image.shape}, 范围: [{depth_image.min():.3f}, {depth_image.max():.3f}]")
        # else:
        #     rospy.logwarn(f"深度图像转换失败，原始编码: {depth_image_msg.encoding}")
    except Exception as e:
        logger.error(f"深度图像回调错误: {e}")

def _process_images(_):
    """
    合并处理彩色图像和深度图像的逻辑，并发布检测结果图像
    """
    global color_image, depth_image, detect_result_pub
    
    # 添加调试信息
    # rospy.loginfo(f"回调触发 - 彩色图像: {color_image is not None}, 深度图像: {depth_image is not None}, 发布者: {detect_result_pub is not None}")
    
    if color_image is None or depth_image is None:
        if color_image is None:
            logger.warn("彩色图像为空，等待有效输入")
        if depth_image is None:
            logger.warn("深度图像为空，等待有效输入")
        return
    
    # 定义相机内参矩阵
    
    
    global drone_num, object_descriptions, local_pose
        
    # 检测物体
    start_time = time.time()
    detections = detect_objects(color_image, object_descriptions)
    run_time = time.time() - start_time
    logger.info(f"检测运行时间: {run_time:.2f}秒, 检测到 {len(detections)} 个物体")

    # 创建图像副本用于绘制检测框
    result_image = color_image.copy()

    # 如果检测到物体，则绘制框和标签
    for detection in detections:
        bbox = detection['bbox']
        label = detection['object_name']
        conf = detection['confidence']

        # 绘制边界框
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 添加标签文本
        text = f"{label} {conf:.2f}"
        cv2.putText(result_image, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 获取三维坐标
        object_coordinates, depth_valid = depth_to_3d(depth_image, bbox, camera_intrinsics)
        # logger.info(f"相机坐标系下物体 {label} 的三维坐标: {object_coordinates}")

        if depth_valid:
            world_coordinates = transform_camera_to_world(object_coordinates, local_pose, is_direction=False)
            logger.info(f"物体 {label} 的三维坐标: {world_coordinates}")
        else:
            world_direction = transform_camera_to_world(object_coordinates, local_pose, is_direction=True)
            drone_position = [
                local_pose.pose.position.x,
                local_pose.pose.position.y,
                local_pose.pose.position.z
            ]
            logger.info(f"深度无效，物体 {label} 的单位方向为: {world_direction}，当前无人机位置为: {drone_position}")

    # 将结果图像转换为ROS Image消息并发布
    if detect_result_pub is not None:
        # 使用自定义转换函数
        result_msg = cv2_to_imgmsg(result_image, "rgb8")
        # print(result_msg)
        if result_msg is not None:
            result_msg.header.frame_id = "camera_color_frame"
            detect_result_pub.publish(result_msg)
            # rospy.loginfo(f"成功发布检测结果图像，尺寸: {result_image.shape}")
        else:
            logger.warn("结果图像消息转换失败")
    else:
        logger.warn("检测结果发布者未初始化")


def image_processing_callback(event):
    """串行执行YOLO推理，避免rospy.Timer回调重入。"""
    if shutdown_requested:
        return
    if not processing_lock.acquire(blocking=False):
        return
    try:
        _process_images(event)
    except Exception as e:
        logger.error(f"图像处理错误: {e}")
    finally:
        processing_lock.release()


def shutdown_timer_callback(_):
    global shutdown_requested
    shutdown_requested = True
    logger.info("程序已运行10秒，正在关闭...")
    with processing_lock:
        pass
    rospy.signal_shutdown("运行时间达到10秒")


def main():
    global drone_num, object_descriptions, detect_result_pub
    global yolo_model

    # 初始化ROS节点
    
    # parse_arguments()

    node_name = f'crack_detection_node_{drone_num}'
    print(node_name)
    rospy.init_node(node_name)


    print('drone_num: ', drone_num)
    print('object_descriptions: ', object_descriptions)

    # 加载OWL-ViT模型和处理器
    # local_model_path = os.path.join(SCRIPT_DIR, "owlvit-base-patch32")
    # global processor, model
    # processor = OwlViTProcessor.from_pretrained(local_model_path)
    # model = OwlViTForObjectDetection.from_pretrained(local_model_path)

    yolo_model = YOLO(os.path.join(SCRIPT_DIR, "yolov8", "best.pt"), task="detect")
    logger.info("YOLOv8 模型加载完成")
    logger.info(f"YOLO检测置信度阈值: {YOLO_CONFIDENCE}")

    # 创建发布者
    detect_result_pub = rospy.Publisher(f'/iris_{drone_num}/detect_result', Image, queue_size=1)
    logger.info("发布者 /detect_result 已创建")

    # ROS订阅彩色图像和深度图像
    color_image_topic = f"/iris_{drone_num}/realsense/depth_camera/color/image_raw"
    depth_image_topic = f"/iris_{drone_num}/realsense/depth_camera/depth/image_raw"
    odometry_topic = f"/iris_{drone_num}/mavros/local_position/pose"

    logger.info(f"订阅话题: {color_image_topic}, {depth_image_topic}, {odometry_topic}")

    rospy.Subscriber(odometry_topic, PoseStamped, odo_callback, queue_size=1)
    rospy.Subscriber(color_image_topic, Image, color_image_callback)
    rospy.Subscriber(depth_image_topic, Image, depth_image_callback)

    # 定时回调处理彩色图像和深度图像
    rospy.Timer(rospy.Duration(1), image_processing_callback)  # 每1秒调用一次图像处理
    # 设置10秒后关闭节点的定时器
    rospy.Timer(rospy.Duration(10), shutdown_timer_callback, oneshot=True)

    logger.info("节点初始化完成，开始运行...")
    
    # 保持ROS节点运行
    rospy.spin()


if __name__ == "__main__":
    print("detect begin")
    main()
