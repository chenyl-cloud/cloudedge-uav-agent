"""Pure final-boundary conversion from true world PositionCommand to MAVROS local.

No ROS subscriber/publisher is created here. A caller must supply a fresh,
synchronized, jump-checked world→local transform before every conversion.
"""
import copy
import math

from quadrotor_msgs.msg import PositionCommand

from frame_handoff import WorldToEgo


def convert_world_command(command, transform, yaw_offset_rate=0.):
    if not isinstance(command, PositionCommand):
        raise TypeError('expected quadrotor_msgs/PositionCommand')
    if command.header.frame_id != 'world':
        raise ValueError('PositionCommand must contain true Gazebo world numbers')
    if not isinstance(transform, WorldToEgo) or not math.isfinite(yaw_offset_rate):
        raise ValueError('fresh finite world-to-local transform and yaw offset rate required')
    values = (command.position.x, command.position.y, command.position.z,
              command.velocity.x, command.velocity.y, command.velocity.z,
              command.acceleration.x, command.acceleration.y, command.acceleration.z,
              command.yaw)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite world PositionCommand')
    output = copy.deepcopy(command)
    output.header.frame_id = 'mavros_local_enu'
    output.position.x, output.position.y, output.position.z = transform.position(values[:3])
    output.velocity.x, output.velocity.y, output.velocity.z = transform.vector(values[3:6])
    output.acceleration.x, output.acceleration.y, output.acceleration.z = transform.vector(values[6:9])
    output.yaw = transform.yaw_angle(command.yaw)
    output.yaw_dot = command.yaw_dot + yaw_offset_rate if math.isfinite(command.yaw_dot) else float('nan')
    return output
