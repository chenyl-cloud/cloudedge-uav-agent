#!/usr/bin/env python3
"""Planning-only A* route → one safe waypoint → explicit EGO-local goal.

No MAVROS publisher, service client, arming, mode request, or flight command.
"""
import json
import math
import sys
from pathlib import Path

import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from nav_msgs.msg import Odometry, Path as RosPath
from std_msgs.msg import String

LOCAL = Path(__file__).resolve().parents[1] / 'hospital_astar/local'
sys.path.insert(0, str(LOCAL))
from astar_global.planning_map import PlanningMap
from astar_global.waypoint_manager import WaypointManager
from frame_handoff import WorldToEgo, yaw_of


class Handoff:
    def __init__(self):
        self.allow_armed = bool(rospy.get_param('~allow_armed', False))
        self.first_waypoint_only = bool(rospy.get_param('~first_waypoint_only', False))
        self.require_supervisor_authorization = bool(
            rospy.get_param('~require_supervisor_authorization', False))
        self.min_hover_z = float(rospy.get_param('~min_hover_z', 0.85))
        self.map = PlanningMap(rospy.get_param('~planning_map', str(LOCAL/'astar_global/voxels/planning')))
        route = json.loads(Path(rospy.get_param('~world_path')).read_text())
        if route.get('status') != 'success' or route.get('frame') != 'world' or route.get('map_sha256') != self.map.metadata['map_sha256']:
            raise ValueError('A* route status/frame/map SHA mismatch')
        self.path = route['world_path']
        self.waypoints = WaypointManager(
            self.map, self.path, lookahead_m=float(rospy.get_param('~lookahead_m', 2.0)))
        self.world = None
        self.ego = None
        self.state = None
        self.transform = None
        self.pairs = 0
        self.sent_count = 0
        self.last_status = None
        self.path_pub = rospy.Publisher('/hospital_astar/global_path_world', RosPath, queue_size=1, latch=True)
        self.world_goal_pub = rospy.Publisher('/hospital_astar/waypoint_world', PoseStamped, queue_size=1, latch=True)
        self.ego_goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1)
        self.status_pub = rospy.Publisher('/hospital_astar/handoff_status', String, queue_size=5, latch=True)
        rospy.Subscriber(rospy.get_param('~world_odom_topic', '/iris_0/odometry'),
                         Odometry, self.on_world, queue_size=5)
        rospy.Subscriber('/vins_estimator/odometry', Odometry, self.on_ego, queue_size=5)
        rospy.Subscriber('/iris_0/mavros/state', State, self.on_state, queue_size=5)
        rospy.Timer(rospy.Duration(.2), self.tick)
        self.publish_path()

    def status(self, value):
        if value != self.last_status:
            self.last_status = value
            self.status_pub.publish(value)
            rospy.loginfo('hospital A* handoff: %s', value)

    def on_world(self, msg):
        self.world = msg

    def on_ego(self, msg):
        self.ego = msg

    def on_state(self, msg):
        self.state = msg

    @staticmethod
    def xyz(p):
        return (p.x, p.y, p.z)

    @staticmethod
    def pose(point, yaw, frame):
        message = PoseStamped()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = frame
        message.pose.position.x, message.pose.position.y, message.pose.position.z = point
        message.pose.orientation.z = math.sin(yaw/2)
        message.pose.orientation.w = math.cos(yaw/2)
        return message

    def publish_path(self):
        message = RosPath()
        message.header.frame_id = 'world'
        message.header.stamp = rospy.Time.now()
        message.poses = [self.pose(p, 0., 'world') for p in self.path]
        self.path_pub.publish(message)

    def tick(self, _event):
        if not self.allow_armed and self.state is not None and (self.state.armed or self.state.mode == 'OFFBOARD'):
            self.status('blocked: ARM/OFFBOARD state')
            return
        if self.allow_armed and (self.state is None or not self.state.connected
                                 or not self.state.armed or self.state.mode != 'OFFBOARD'):
            self.status('waiting for connected armed OFFBOARD state')
            return
        if self.require_supervisor_authorization and not rospy.get_param('/hospital_astar/r2_authorized', False):
            self.status('waiting for stable-hover authorization')
            return
        if self.first_waypoint_only and self.sent_count:
            self.status('first waypoint sent; further handoff disabled')
            return
        if self.world is None or self.ego is None:
            self.status('waiting for paired world and EGO odometry')
            return
        now = rospy.Time.now().to_sec()
        ws, es = self.world.header.stamp.to_sec(), self.ego.header.stamp.to_sec()
        if max(now-ws, now-es) > .5 or abs(ws-es) > .08 or ws > now+.1 or es > now+.1:
            self.status('blocked: stale or unpaired odometry')
            return
        wp = self.xyz(self.world.pose.pose.position)
        ep = self.xyz(self.ego.pose.pose.position)
        if self.allow_armed and (self.world.header.frame_id != 'world' or
                                 not all(math.isfinite(value) for value in (*wp, *ep)) or
                                 wp[2] < self.min_hover_z or
                                 not self.map.is_free(*self.map.world_to_grid(*wp))):
            self.status('blocked: invalid or unsafe world hover pose')
            return
        candidate = WorldToEgo.from_pair(wp, yaw_of(self.world.pose.pose.orientation),
                                         ep, yaw_of(self.ego.pose.pose.orientation))
        if self.transform is None:
            self.transform = candidate
        else:
            residual = math.dist(self.transform.position(wp), ep)
            if residual > .03 or abs(math.remainder(candidate.yaw-self.transform.yaw, 2*math.pi)) > .03:
                self.status('blocked: frame transform changed')
                return
        self.pairs += 1
        if self.pairs < 5:
            self.status('calibrating world-to-EGO pair')
            return
        if self.ego_goal_pub.get_num_connections() == 0:
            self.status('waiting for EGO goal subscriber')
            return
        result = self.waypoints.update(wp, ws, now)
        if result['status'] != 'new_goal':
            self.status('waypoint: ' + result['status'])
            return
        index = result['path_index']
        goal_world = result['goal']
        previous = self.path[max(index-1, 0)]
        world_yaw = math.atan2(goal_world[1]-previous[1], goal_world[0]-previous[0])
        goal_ego = self.transform.position(goal_world)
        if abs(goal_ego[2]-1.0) > .02:
            self.status('blocked: EGO FSM hardcodes z=1.0, converted goal differs')
            return
        self.world_goal_pub.publish(self.pose(goal_world, world_yaw, 'world'))
        # The current EGO FSM consumes numeric x/y and ignores frame_id/yaw;
        # ego_local states the actual numeric contract instead of a fake world label.
        self.ego_goal_pub.publish(self.pose(goal_ego, self.transform.yaw_angle(world_yaw), 'ego_local'))
        rospy.set_param('/hospital_astar/handoff_result', json.dumps({
            'map_sha256': self.map.metadata['map_sha256'], 'world_goal': goal_world,
            'ego_goal': goal_ego, 'world_yaw': world_yaw,
            'ego_yaw': self.transform.yaw_angle(world_yaw),
            'world_to_ego_yaw': self.transform.yaw,
            'world_to_ego_translation': self.transform.translation,
            'path_index': index, 'world_stamp': ws, 'ego_stamp': es}))
        self.sent_count += 1
        self.status('safe subgoal %d sent; awaiting arrival' % self.sent_count)


if __name__ == '__main__':
    rospy.init_node('hospital_astar_handoff')
    Handoff()
    rospy.spin()
