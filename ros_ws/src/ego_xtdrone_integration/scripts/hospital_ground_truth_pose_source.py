#!/usr/bin/env python3
"""Publish hospital-specific Gazebo ground-truth body and camera poses."""

import copy
import math

import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Quaternion
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped


MODEL_NAME = "iris_0"
WORLD_FRAME = "world"
CAMERA_TRANSLATION = (0.10, 0.0, 0.035)
CAMERA_OPTICAL_ROTATION = (-0.5, 0.5, -0.5, 0.5)  # xyzw


def _normalized_quaternion(quaternion):
    components = (
        quaternion.x,
        quaternion.y,
        quaternion.z,
        quaternion.w,
    )
    if not all(math.isfinite(component) for component in components):
        return None

    norm = math.sqrt(sum(component * component for component in components))
    if norm < 1e-12:
        return None

    result = Quaternion()
    result.x = quaternion.x / norm
    result.y = quaternion.y / norm
    result.z = quaternion.z / norm
    result.w = quaternion.w / norm
    return result


def _rotate_vector(quaternion, vector):
    """Rotate a 3-vector by a normalized quaternion."""
    vx, vy, vz = vector
    tx = 2.0 * (quaternion.y * vz - quaternion.z * vy)
    ty = 2.0 * (quaternion.z * vx - quaternion.x * vz)
    tz = 2.0 * (quaternion.x * vy - quaternion.y * vx)
    return (
        vx + quaternion.w * tx + quaternion.y * tz - quaternion.z * ty,
        vy + quaternion.w * ty + quaternion.z * tx - quaternion.x * tz,
        vz + quaternion.w * tz + quaternion.x * ty - quaternion.y * tx,
    )


def _quaternion_multiply(lhs, rhs_xyzw):
    rhs_x, rhs_y, rhs_z, rhs_w = rhs_xyzw
    result = Quaternion()
    result.x = (
        lhs.w * rhs_x
        + lhs.x * rhs_w
        + lhs.y * rhs_z
        - lhs.z * rhs_y
    )
    result.y = (
        lhs.w * rhs_y
        - lhs.x * rhs_z
        + lhs.y * rhs_w
        + lhs.z * rhs_x
    )
    result.z = (
        lhs.w * rhs_z
        + lhs.x * rhs_y
        - lhs.y * rhs_x
        + lhs.z * rhs_w
    )
    result.w = (
        lhs.w * rhs_w
        - lhs.x * rhs_x
        - lhs.y * rhs_y
        - lhs.z * rhs_z
    )
    return result


class HospitalGroundTruthPoseSource:
    def __init__(self):
        self._odometry_pub = rospy.Publisher(
            "/iris_0/odometry", Odometry, queue_size=10
        )
        self._camera_pose_pub = rospy.Publisher(
            "/iris_0/camera/pose", PoseStamped, queue_size=10
        )
        rospy.Subscriber(
            "/gazebo/model_states", ModelStates, self._model_states_callback, queue_size=1
        )

    def _model_states_callback(self, msg):
        try:
            model_index = msg.name.index(MODEL_NAME)
        except ValueError:
            rospy.logwarn_throttle(
                5.0, "Hospital ground-truth source: model '%s' not found", MODEL_NAME
            )
            return

        if model_index >= len(msg.pose) or model_index >= len(msg.twist):
            rospy.logwarn_throttle(
                5.0,
                "Hospital ground-truth source: incomplete ModelStates entry for '%s'",
                MODEL_NAME,
            )
            return

        body_pose = msg.pose[model_index]
        body_orientation = _normalized_quaternion(body_pose.orientation)
        if body_orientation is None:
            rospy.logwarn_throttle(
                5.0,
                "Hospital ground-truth source: invalid quaternion for '%s'",
                MODEL_NAME,
            )
            return

        stamp = rospy.Time.now()

        odometry = Odometry()
        odometry.header.stamp = stamp
        odometry.header.frame_id = WORLD_FRAME
        odometry.pose.pose.position = copy.copy(body_pose.position)
        odometry.pose.pose.orientation = body_orientation
        odometry.twist.twist = copy.deepcopy(msg.twist[model_index])

        camera_offset_world = _rotate_vector(
            body_orientation, CAMERA_TRANSLATION
        )
        camera_pose = PoseStamped()
        camera_pose.header.stamp = stamp
        camera_pose.header.frame_id = WORLD_FRAME
        camera_pose.pose.position.x = body_pose.position.x + camera_offset_world[0]
        camera_pose.pose.position.y = body_pose.position.y + camera_offset_world[1]
        camera_pose.pose.position.z = body_pose.position.z + camera_offset_world[2]
        camera_pose.pose.orientation = _quaternion_multiply(
            body_orientation, CAMERA_OPTICAL_ROTATION
        )

        self._odometry_pub.publish(odometry)
        self._camera_pose_pub.publish(camera_pose)


def main():
    rospy.init_node("iris_0_hospital_ground_truth_pose_source")
    HospitalGroundTruthPoseSource()
    rospy.spin()


if __name__ == "__main__":
    main()
