cmake_minimum_required(VERSION 3.0.2)
project(ego_xtdrone_integration)

find_package(catkin REQUIRED COMPONENTS
  gazebo_msgs
  geometry_msgs
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
  std_srvs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/hospital_ground_truth_pose_source.py
  scripts/ground_truth_local_adapter.py
  scripts/publish_safe_goal.py
  scripts/ego_trajectory_lifecycle_gate.py
  scripts/position_command_to_mavros.py
  scripts/phase6_low_risk_flight_supervisor.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
