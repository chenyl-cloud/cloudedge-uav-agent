#!/usr/bin/env python3
"""Feed the existing lifecycle gate with true world pose and velocity."""
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry


def on_odometry(message):
    if message.header.frame_id != 'world':
        rospy.logerr_throttle(1.0, 'Rejected non-world hospital odometry')
        return
    pose = PoseStamped()
    pose.header = message.header
    pose.pose = message.pose.pose
    velocity = TwistStamped()
    velocity.header = message.header
    velocity.twist = message.twist.twist
    pose_pub.publish(pose)
    velocity_pub.publish(velocity)


if __name__ == '__main__':
    rospy.init_node('hospital_world_gate_pose')
    pose_pub = rospy.Publisher('/hospital_runtime/world_pose', PoseStamped, queue_size=10)
    velocity_pub = rospy.Publisher('/hospital_runtime/world_velocity', TwistStamped, queue_size=10)
    rospy.Subscriber('/iris_0/odometry', Odometry, on_odometry, queue_size=10)
    rospy.spin()
