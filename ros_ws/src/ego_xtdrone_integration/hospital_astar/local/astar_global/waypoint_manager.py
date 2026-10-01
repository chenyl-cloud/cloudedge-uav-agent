"""Independent segmented waypoint selection for the public handoff interface.

Only geometry is owned here. Flight authorization, EGO lifecycle and landing
remain in the existing ROS handoff/supervisor. No private source was copied.
"""
import math

from .path_safety import segment_safe


class WaypointManager:
    def __init__(self, map_, path, lookahead_m=3.0, arrival_m=0.25,
                 max_age_s=0.5, max_deviation_m=0.6, min_replan_distance_m=0.2):
        # Public constructor defaults obtained from the black-box callable
        # signature, not inferred from private implementation source.
        self.map = map_
        self.path = [list(map(float, point)) for point in path]
        self.lookahead_m = float(lookahead_m)
        self.min_replan_distance_m = float(min_replan_distance_m)
        self.arrival_tolerance_m = float(arrival_m)
        self.max_odom_age_s = float(max_age_s)
        self.off_route_distance_m = float(max_deviation_m)
        params = (self.lookahead_m, self.min_replan_distance_m,
                  self.arrival_tolerance_m, self.max_odom_age_s, self.off_route_distance_m)
        if (len(self.path) < 2 or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in self.path)
                or not all(math.isfinite(v) and v > 0 for v in params)
                or self.min_replan_distance_m > self.lookahead_m):
            raise ValueError('invalid world route or waypoint parameters')
        if not all(segment_safe(a, b, self.map) for a, b in zip(self.path, self.path[1:])):
            raise ValueError('unsafe world route')
        self.arc = [0.0]
        for a, b in zip(self.path, self.path[1:]):
            self.arc.append(self.arc[-1] + math.dist(a, b))
        self.active = None
        self.sequence = 0
        self.cursor = 0

    @staticmethod
    def _distance_to_segment(point, a, b):
        vector = [y-x for x, y in zip(a, b)]
        norm = sum(v*v for v in vector)
        t = (max(0.0, min(1.0, sum((p-x)*v for p, x, v in zip(point, a, vector))/norm))
             if norm else 0.0)
        return math.dist(point, [x+t*v for x, v in zip(a, vector)])

    def update(self, position, stamp, now, speed=0.0):
        try:
            position = list(map(float, position))
            if len(position) != 3 or not all(map(math.isfinite, position + [stamp, now, speed])):
                return {'status': 'invalid_odometry'}
            if not 0 <= now - stamp <= self.max_odom_age_s:
                return {'status': 'stale_odometry'}
            if speed < 0:
                return {'status': 'invalid_odometry'}
        except (TypeError, ValueError):
            return {'status': 'invalid_odometry'}
        distance = min(self._distance_to_segment(position, a, b)
                       for a, b in zip(self.path, self.path[1:]))
        if distance > self.off_route_distance_m:
            return {'status': 'off_route'}
        if not segment_safe(position, position, self.map):
            return {'status': 'unsafe_position'}
        if self.active is not None:
            if math.dist(position, self.path[self.active]) > self.arrival_tolerance_m or speed > 0.1:
                return {'status': 'tracking'}
            self.cursor = self.active
            self.active = None
        if self.cursor == len(self.path)-1:
            return {'status': 'complete'}
        # Start from current progress, not a mission-specific path index.
        closest = min(range(self.cursor, len(self.path)),
                      key=lambda i: math.dist(position, self.path[i]))
        self.cursor = max(self.cursor, closest)
        candidate = None
        for index in range(self.cursor+1, len(self.path)):
            if self.arc[index]-self.arc[self.cursor] > self.lookahead_m + 1e-9:
                break
            if segment_safe(position, self.path[index], self.map):
                candidate = index
        if candidate is None:
            return {'status': 'no_safe_goal'}
        tail = self.arc[-1]-self.arc[candidate]
        if (0 < tail < self.min_replan_distance_m and
                math.dist(position, self.path[-1]) <= self.lookahead_m + tail + 1e-9 and
                segment_safe(position, self.path[-1], self.map)):
            candidate = len(self.path)-1
        if math.dist(position, self.path[candidate]) < self.min_replan_distance_m:
            return {'status': 'replan_distance_too_short'}
        self.active = candidate
        self.sequence += 1
        return {'status': 'new_goal', 'sequence': self.sequence,
                'path_index': candidate, 'goal': list(self.path[candidate])}
