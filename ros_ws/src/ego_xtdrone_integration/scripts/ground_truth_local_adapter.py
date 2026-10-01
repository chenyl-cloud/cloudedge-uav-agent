#!/usr/bin/env python3
"""Align Gazebo ground truth with the MAVROS local ENU frame for EGO Planner."""

import copy
import math
import statistics
import threading

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry


def _quaternion_norm(q):
    return math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)


def _yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def _quaternion_multiply(lhs, rhs):
    result = copy.copy(rhs)
    result.x = lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y
    result.y = lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x
    result.z = lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w
    result.w = lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z
    norm = _quaternion_norm(result)
    if norm > 0.0:
        result.x /= norm
        result.y /= norm
        result.z /= norm
        result.w /= norm
    return result


class GroundTruthLocalAdapter:
    def __init__(self):
        self._lock = threading.RLock()
        self._ground_truth = None
        self._camera_pose = None
        self._mavros_pose = None
        self._mavros_velocity = None
        self._velocity_receipt_time = rospy.Time(0)
        self._calibrated = False
        self._calibration_samples = []
        self._calibration_started_at = None
        self._yaw_offset = 0.0
        self._cos_yaw = 1.0
        self._sin_yaw = 0.0
        self._translation = (0.0, 0.0, 0.0)
        self._alignment_quaternion = None
        self._previous_position = None
        self._previous_stamp = None

        self._output_frame = rospy.get_param("~output_frame", "world")
        self._output_child_frame = rospy.get_param("~output_child_frame", "world")
        self._velocity_timeout = float(rospy.get_param("~velocity_timeout", 0.5))
        self._calibration_duration = float(
            rospy.get_param("~calibration_stable_duration", 2.0)
        )
        self._calibration_min_samples = int(
            rospy.get_param("~calibration_min_samples", 40)
        )
        self._calibration_max_speed = float(
            rospy.get_param("~calibration_max_speed", 0.15)
        )

        input_odometry = rospy.get_param("~input_odometry", "/iris_0/odometry")
        input_camera_pose = rospy.get_param("~input_camera_pose", "/iris_0/camera/pose")
        input_mavros_pose = rospy.get_param(
            "~input_mavros_pose", "/iris_0/mavros/local_position/pose"
        )
        input_mavros_velocity = rospy.get_param(
            "~input_mavros_velocity", "/iris_0/mavros/local_position/velocity_local"
        )

        output_fsm_odometry = rospy.get_param(
            "~output_fsm_odometry", "/vins_estimator/odometry"
        )
        output_grid_odometry = rospy.get_param(
            "~output_grid_odometry", "/xtdrone/iris_0/vins_estimator/odometry"
        )
        output_camera_pose = rospy.get_param(
            "~output_camera_pose", "/iris_0/camera_pose"
        )

        self._fsm_odometry_pub = rospy.Publisher(
            output_fsm_odometry, Odometry, queue_size=10
        )
        self._grid_odometry_pub = rospy.Publisher(
            output_grid_odometry, Odometry, queue_size=10
        )
        self._camera_pose_pub = rospy.Publisher(
            output_camera_pose, PoseStamped, queue_size=10
        )

        rospy.Subscriber(input_odometry, Odometry, self._ground_truth_callback, queue_size=10)
        rospy.Subscriber(
            input_camera_pose, PoseStamped, self._camera_pose_callback, queue_size=10
        )
        rospy.Subscriber(
            input_mavros_pose, PoseStamped, self._mavros_pose_callback, queue_size=10
        )
        rospy.Subscriber(
            input_mavros_velocity,
            TwistStamped,
            self._mavros_velocity_callback,
            queue_size=10,
        )

    def _try_calibrate_locked(self):
        if (
            self._calibrated
            or self._ground_truth is None
            or self._mavros_pose is None
            or self._mavros_velocity is None
        ):
            return

        gt_pose = self._ground_truth.pose.pose
        mav_pose = self._mavros_pose.pose
        if (
            _quaternion_norm(gt_pose.orientation) < 0.5
            or _quaternion_norm(mav_pose.orientation) < 0.5
        ):
            return

        gt_velocity = self._ground_truth.twist.twist.linear
        mav_velocity = self._mavros_velocity.twist.linear
        gt_speed = math.sqrt(
            gt_velocity.x * gt_velocity.x
            + gt_velocity.y * gt_velocity.y
            + gt_velocity.z * gt_velocity.z
        )
        mav_speed = math.sqrt(
            mav_velocity.x * mav_velocity.x
            + mav_velocity.y * mav_velocity.y
            + mav_velocity.z * mav_velocity.z
        )
        if max(gt_speed, mav_speed) > self._calibration_max_speed:
            self._calibration_samples.clear()
            self._calibration_started_at = None
            return

        gt_yaw = _yaw_from_quaternion(gt_pose.orientation)
        mav_yaw = _yaw_from_quaternion(mav_pose.orientation)
        yaw_offset = math.atan2(
            math.sin(mav_yaw - gt_yaw), math.cos(mav_yaw - gt_yaw)
        )
        cos_yaw = math.cos(yaw_offset)
        sin_yaw = math.sin(yaw_offset)

        rotated_x = cos_yaw * gt_pose.position.x - sin_yaw * gt_pose.position.y
        rotated_y = sin_yaw * gt_pose.position.x + cos_yaw * gt_pose.position.y
        translation = (
            mav_pose.position.x - rotated_x,
            mav_pose.position.y - rotated_y,
            mav_pose.position.z - gt_pose.position.z,
        )

        now = rospy.Time.now()
        if self._calibration_started_at is None:
            self._calibration_started_at = now
        self._calibration_samples.append(
            (math.sin(yaw_offset), math.cos(yaw_offset), *translation)
        )
        if (
            len(self._calibration_samples) < self._calibration_min_samples
            or (now - self._calibration_started_at).to_sec()
            < self._calibration_duration
        ):
            return

        self._yaw_offset = math.atan2(
            sum(sample[0] for sample in self._calibration_samples),
            sum(sample[1] for sample in self._calibration_samples),
        )
        self._cos_yaw = math.cos(self._yaw_offset)
        self._sin_yaw = math.sin(self._yaw_offset)
        self._translation = tuple(
            statistics.median(sample[index] for sample in self._calibration_samples)
            for index in range(2, 5)
        )

        self._alignment_quaternion = copy.copy(gt_pose.orientation)
        self._alignment_quaternion.x = 0.0
        self._alignment_quaternion.y = 0.0
        self._alignment_quaternion.z = math.sin(self._yaw_offset / 2.0)
        self._alignment_quaternion.w = math.cos(self._yaw_offset / 2.0)
        self._calibrated = True
        rospy.loginfo(
            "EGO ground-truth adapter calibrated: yaw_offset=%.6f rad, translation=(%.6f, %.6f, %.6f)",
            self._yaw_offset,
            self._translation[0],
            self._translation[1],
            self._translation[2],
        )

    def _transform_position(self, position):
        transformed = copy.copy(position)
        transformed.x = (
            self._cos_yaw * position.x
            - self._sin_yaw * position.y
            + self._translation[0]
        )
        transformed.y = (
            self._sin_yaw * position.x
            + self._cos_yaw * position.y
            + self._translation[1]
        )
        transformed.z = position.z + self._translation[2]
        return transformed

    def _message_stamp(self, stamp):
        return stamp if stamp != rospy.Time(0) else rospy.Time.now()

    def _linear_velocity_locked(self, position, stamp):
        now = rospy.Time.now()
        velocity_fresh = (
            self._mavros_velocity is not None
            and self._velocity_receipt_time != rospy.Time(0)
            and (now - self._velocity_receipt_time).to_sec() <= self._velocity_timeout
        )
        if velocity_fresh:
            linear = copy.copy(self._mavros_velocity.twist.linear)
            angular = copy.copy(self._mavros_velocity.twist.angular)
        else:
            linear = copy.copy(self._ground_truth.twist.twist.linear)
            angular = copy.copy(self._ground_truth.twist.twist.angular)
            if self._previous_position is not None and self._previous_stamp is not None:
                dt = (stamp - self._previous_stamp).to_sec()
                if 1e-4 < dt < 1.0:
                    linear.x = (position.x - self._previous_position.x) / dt
                    linear.y = (position.y - self._previous_position.y) / dt
                    linear.z = (position.z - self._previous_position.z) / dt

        self._previous_position = copy.copy(position)
        self._previous_stamp = stamp
        return linear, angular

    def _ground_truth_callback(self, msg):
        with self._lock:
            self._ground_truth = msg
            self._try_calibrate_locked()
            if not self._calibrated:
                return

            output = Odometry()
            output.header.stamp = self._message_stamp(msg.header.stamp)
            output.header.frame_id = self._output_frame
            output.child_frame_id = self._output_child_frame
            output.pose.pose.position = self._transform_position(msg.pose.pose.position)
            output.pose.pose.orientation = _quaternion_multiply(
                self._alignment_quaternion, msg.pose.pose.orientation
            )
            output.pose.covariance = msg.pose.covariance
            linear, angular = self._linear_velocity_locked(
                output.pose.pose.position, output.header.stamp
            )
            output.twist.twist.linear = linear
            output.twist.twist.angular = angular
            output.twist.covariance = msg.twist.covariance

        self._fsm_odometry_pub.publish(output)
        self._grid_odometry_pub.publish(output)

    def _camera_pose_callback(self, msg):
        with self._lock:
            self._camera_pose = msg
            if not self._calibrated:
                return

            output = PoseStamped()
            output.header.stamp = self._message_stamp(msg.header.stamp)
            output.header.frame_id = self._output_frame
            output.pose.position = self._transform_position(msg.pose.position)
            output.pose.orientation = _quaternion_multiply(
                self._alignment_quaternion, msg.pose.orientation
            )

        self._camera_pose_pub.publish(output)

    def _mavros_pose_callback(self, msg):
        with self._lock:
            self._mavros_pose = msg
            self._try_calibrate_locked()

    def _mavros_velocity_callback(self, msg):
        with self._lock:
            self._mavros_velocity = msg
            self._velocity_receipt_time = rospy.Time.now()


def main():
    rospy.init_node("ego_ground_truth_local_adapter")
    GroundTruthLocalAdapter()
    rospy.spin()


if __name__ == "__main__":
    main()
