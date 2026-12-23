cmake_minimum_required(VERSION 3.16)
project(sub_sim_sensors)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(stonefish_ros2 REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sub_driver_interfaces REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2 REQUIRED)

add_library(${PROJECT_NAME}_components SHARED
  src/sim_dvl_remapper.cpp
  src/sim_imu_remapper.cpp
  src/sim_pressure_to_depth.cpp
  src/sim_kill_switch.cpp
  src/sim_torpedo_launcher.cpp
  src/sim_dropper.cpp
  src/sim_grabber.cpp
  src/sim_thrusters.cpp
)
target_include_directories(${PROJECT_NAME}_components PRIVATE include)
ament_target_dependencies(${PROJECT_NAME}_components
  rclcpp
  rclcpp_components
  stonefish_ros2
  std_msgs
  std_srvs
  sensor_msgs
  geometry_msgs
  sub_control_interfaces
  sub_driver_interfaces
  nav_msgs
  tf2
)

rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimDVLRemapper" EXECUTABLE sim_dvl_remapper)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimIMURemapper" EXECUTABLE sim_imu_remapper)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimPressureToDepth" EXECUTABLE sim_pressure_to_depth)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimKillSwitch" EXECUTABLE sim_kill_switch)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimTorpedoLauncher" EXECUTABLE sim_torpedo_launcher)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimDropper" EXECUTABLE sim_dropper)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimGrabber" EXECUTABLE sim_grabber)
rclcpp_components_register_node(${PROJECT_NAME}_components
  PLUGIN "SimThrusters" EXECUTABLE sim_thrusters)

install(TARGETS ${PROJECT_NAME}_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  # Discovery off, as in sub_serial_drivers: other tests' processes are not its business.
  ament_add_gtest(${PROJECT_NAME}_test
    test/test_actuators_and_depth.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 120)
  target_include_directories(${PROJECT_NAME}_test PRIVATE include)
  target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME}_components)
  ament_target_dependencies(${PROJECT_NAME}_test
    geometry_msgs
    nav_msgs
    rclcpp
    sensor_msgs
    std_msgs
    std_srvs
    stonefish_ros2
    sub_driver_interfaces
    tf2
  )
endif()

ament_package()
