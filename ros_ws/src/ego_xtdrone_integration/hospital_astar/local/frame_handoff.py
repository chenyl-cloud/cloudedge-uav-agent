"""Explicit Gazebo-world to EGO-local rigid XY/yaw boundary (metres, radians).

The EGO core historically labels its local numerical frame ``world``.  This
module never treats that label as a transform.  Velocity and acceleration, if
needed later, rotate with the same yaw and have no translation.
"""
import math


def wrap(yaw):
    return math.atan2(math.sin(yaw), math.cos(yaw))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


class WorldToEgo:
    def __init__(self, yaw, translation):
        self.yaw = wrap(float(yaw))
        self.translation = tuple(float(v) for v in translation)
        if len(self.translation) != 3 or not all(math.isfinite(v) for v in (*self.translation, self.yaw)):
            raise ValueError('Finite 3-D translation and yaw required')
        self.c = math.cos(self.yaw)
        self.s = math.sin(self.yaw)

    @classmethod
    def from_pair(cls, world_position, world_yaw, ego_position, ego_yaw):
        yaw = wrap(ego_yaw - world_yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, z = world_position
        ex, ey, ez = ego_position
        return cls(yaw, (ex - c*x + s*y, ey - s*x - c*y, ez - z))

    def position(self, point):
        x, y, z = map(float, point)
        tx, ty, tz = self.translation
        return (self.c*x - self.s*y + tx, self.s*x + self.c*y + ty, z + tz)

    def inverse_position(self, point):
        x, y, z = (float(v)-t for v, t in zip(point, self.translation))
        return (self.c*x + self.s*y, -self.s*x + self.c*y, z)

    def vector(self, vector):
        x, y, z = map(float, vector)
        return (self.c*x - self.s*y, self.s*x + self.c*y, z)

    def yaw_angle(self, world_yaw):
        return wrap(float(world_yaw) + self.yaw)

    def inverse_yaw(self, ego_yaw):
        return wrap(float(ego_yaw) - self.yaw)
