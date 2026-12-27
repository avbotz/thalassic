cmake_minimum_required(VERSION 3.16)
project(sub_sim_sensors)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(generate_parameter_library REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rmw REQUIRED)
find_package(stonefish_ros2 REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sub_driver_interfaces REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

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
target_include_directories(${PROJECT_NAME}_components PUBLIC include)
generate_parameter_library(sim_thrusters_parameters src/sim_thrusters_parameters.yaml)
# Of stonefish_ros2 only its messages: its other target is the whole simulator.
target_link_libraries(${PROJECT_NAME}_components PUBLIC
  geometry_msgs::geometry_msgs
  nav_msgs::nav_msgs
  rclcpp::rclcpp
  rclcpp_components::component
  rmw::rmw
  sensor_msgs::sensor_msgs
  sim_thrusters_parameters
  std_msgs::std_msgs
  std_srvs::std_srvs
  stonefish_ros2::stonefish_ros2__rosidl_typesupport_cpp
  sub_control_interfaces::sub_control_interfaces
  sub_driver_interfaces::sub_driver_interfaces
  tf2::tf2
  tf2_geometry_msgs::tf2_geometry_msgs)

rclcpp_components_register_nodes(${PROJECT_NAME}_components
  "sub_sim_sensors::SimDVLRemapper"
  "sub_sim_sensors::SimIMURemapper"
  "sub_sim_sensors::SimPressureToDepth"
  "sub_sim_sensors::SimKillSwitch"
  "sub_sim_sensors::SimTorpedoLauncher"
  "sub_sim_sensors::SimDropper"
  "sub_sim_sensors::SimGrabber"
  "sub_sim_sensors::SimThrusters")

install(TARGETS ${PROJECT_NAME}_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(Eigen3 REQUIRED)
  find_package(rosgraph_msgs REQUIRED)
  # Discovery off, as in sub_serial_drivers: other tests' processes are not its business.
  ament_add_gtest(${PROJECT_NAME}_test
    test/test_sensors.cpp
    test/test_actuators.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 120)
  target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME}_components Eigen3::Eigen rosgraph_msgs::rosgraph_msgs)
endif()

ament_package()
