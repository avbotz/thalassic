cmake_minimum_required(VERSION 3.16)
project(sub_sim_drivers)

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
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(sub_driver_interfaces REQUIRED)
find_package(sub_serial_drivers REQUIRED)

generate_parameter_library(sim_sub_low_parameters src/sim_sub_low_parameters.yaml)

add_library(${PROJECT_NAME} SHARED src/sim_sub_low.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC include)
target_link_libraries(${PROJECT_NAME} PUBLIC
  rclcpp::rclcpp
  rclcpp_components::component
  sensor_msgs::sensor_msgs
  sim_sub_low_parameters
  std_msgs::std_msgs
  sub_control_interfaces::sub_control_interfaces
  sub_driver_interfaces::sub_driver_interfaces
  sub_serial_drivers::depth_publisher)

rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN "sub_sim_drivers::SimSubLow" EXECUTABLE sim_sub_low)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(Eigen3 REQUIRED)
  find_package(nav_msgs REQUIRED)
  find_package(rosgraph_msgs REQUIRED)
  ament_add_gtest(${PROJECT_NAME}_test test/test_sim_sub_low.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 120)
  target_link_libraries(${PROJECT_NAME}_test
    ${PROJECT_NAME} Eigen3::Eigen nav_msgs::nav_msgs rosgraph_msgs::rosgraph_msgs)
endif()

ament_package()
