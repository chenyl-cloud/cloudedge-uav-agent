cmake_minimum_required(VERSION 2.8.3)
project(bspline_opt)

set(CMAKE_BUILD_TYPE "Release")
ADD_COMPILE_OPTIONS(-std=c++11 )
ADD_COMPILE_OPTIONS(-std=c++14 )
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

find_package(Eigen3 REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(PCL 1.7 REQUIRED)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  visualization_msgs
  plan_env
  cv_bridge
  traj_utils
  path_searching
)

catkin_package(
 INCLUDE_DIRS include
 LIBRARIES bspline_opt
 CATKIN_DEPENDS plan_env 
#  DEPENDS system_lib
)

include_directories( 
    SYSTEM 
    include 
    ${catkin_INCLUDE_DIRS}
    ${Eigen3_INCLUDE_DIRS} 
    ${PCL_INCLUDE_DIRS}
    ${OPENSSL_INCLUDE_DIR}
)

add_library( bspline_opt 
    src/uniform_bspline.cpp 
    src/bspline_optimizer.cpp 
    src/gradient_descent_optimizer.cpp
    )
target_link_libraries( bspline_opt
    ${catkin_LIBRARIES}
    ${OPENSSL_CRYPTO_LIBRARY} 
    )  


# Explicit test-only target. Production targets and source files are unchanged.
option(BUILD_REBOUND_REPLAY_A "Build standalone baseline snapshot replay" OFF)
if(BUILD_REBOUND_REPLAY_A)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "Replay accessor requires GCC -fno-access-control")
  endif()
  set(REPLAY_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/replay_include")
  file(MAKE_DIRECTORY "${REPLAY_INCLUDE}/plan_env")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../plan_env/include/plan_env/grid_map.h" REPLAY_MAP_HEADER)
  # GridMap's unused default NodeHandle starts ROS. Omit only this member in
  # a separate test compilation; all numerical/query methods remain verbatim.
  string(REPLACE "\n  ros::NodeHandle node_;" "\n  // Test-only: no ROS NodeHandle lifecycle." REPLAY_MAP_HEADER "${REPLAY_MAP_HEADER}")
  file(WRITE "${REPLAY_INCLUDE}/plan_env/grid_map.h" "${REPLAY_MAP_HEADER}")
  add_executable(rebound_snapshot_replay
    test/rebound_snapshot_replay.cpp
    src/bspline_optimizer.cpp src/uniform_bspline.cpp src/gradient_descent_optimizer.cpp
    ../path_searching/src/dyn_a_star.cpp)
  target_include_directories(rebound_snapshot_replay BEFORE PRIVATE "${REPLAY_INCLUDE}" test)
  target_compile_options(rebound_snapshot_replay PRIVATE -fno-access-control -ffunction-sections -fdata-sections)
  target_link_libraries(rebound_snapshot_replay ${roscpp_LIBRARIES} ${OPENSSL_CRYPTO_LIBRARY} opencv_core)
  set_target_properties(rebound_snapshot_replay PROPERTIES LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
  add_dependencies(rebound_snapshot_replay ${catkin_EXPORTED_TARGETS})
endif()
