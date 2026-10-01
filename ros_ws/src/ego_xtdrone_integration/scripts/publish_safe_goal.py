#!/usr/bin/env python3
"""Publish one explicit EGO goal after the local obstacle map is populated."""

import math
import sys
import time

import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2


def _finite(value):
    return math.isfinite(value)


def main():
    rospy.init_node("ego_safe_goal_once")
    goal_x = float(rospy.get_param("~goal_x"))
    goal_y = float(rospy.get_param("~goal_y"))
    goal_z = float(rospy.get_param("~goal_z", 1.0))
    goal_topic = rospy.get_param("~goal_topic", "/move_base_simple/goal")
    map_topic = rospy.get_param(
        "~map_topic", "/iris_0_ego_planner_node/grid_map/occupancy_inflate"
    )
    map_timeout = float(rospy.get_param("~map_timeout", 30.0))
    min_obstacle_points = int(rospy.get_param("~min_obstacle_points", 1))

    if not all(_finite(value) for value in (goal_x, goal_y, goal_z)):
        rospy.logerr("Goal contains a non-finite coordinate")
        return 2

    deadline = time.monotonic() + map_timeout
    point_count = 0
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        remaining = max(0.1, min(1.0, deadline - time.monotonic()))
        try:
            cloud = rospy.wait_for_message(map_topic, PointCloud2, timeout=remaining)
        except rospy.ROSException:
            continue
        point_count = int(cloud.width) * int(cloud.height)
        if point_count >= min_obstacle_points:
            break

    if point_count < min_obstacle_points:
        rospy.logerr(
            "Obstacle map not ready: %d points on %s (required %d)",
            point_count,
            map_topic,
            min_obstacle_points,
        )
        return 3

    publisher = rospy.Publisher(goal_topic, PoseStamped, queue_size=1, latch=True)
    connection_deadline = time.monotonic() + 5.0
    while (
        not rospy.is_shutdown()
        and publisher.get_num_connections() == 0
        and time.monotonic() < connection_deadline
    ):
        rospy.sleep(0.05)
    if publisher.get_num_connections() == 0:
        rospy.logerr("Planner is not subscribed to %s", goal_topic)
        return 4

    goal = PoseStamped()
    goal.header.stamp = rospy.Time.now()
    goal.header.frame_id = "world"
    goal.pose.position.x = goal_x
    goal.pose.position.y = goal_y
    goal.pose.position.z = goal_z
    goal.pose.orientation.w = 1.0
    publisher.publish(goal)
    rospy.sleep(0.5)
    rospy.loginfo(
        "Published one EGO goal in world: (%.3f, %.3f, %.3f), map_points=%d",
        goal_x,
        goal_y,
        goal_z,
        point_count,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
