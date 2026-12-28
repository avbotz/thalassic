cmake_minimum_required(VERSION 3.16)
project(sub_control)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(diagnostic_updater REQUIRED)
find_package(generate_parameter_library REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rmw REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(robot_localization REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(THRUST_TABLE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_custom_command(
  OUTPUT ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp
  COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_thrust_table
    ${CMAKE_CURRENT_SOURCE_DIR}/data/t200_thrust.csv ${CMAKE_CURRENT_SOURCE_DIR}/data/t200_current.csv
    ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp
  DEPENDS scripts/generate_thrust_table data/t200_thrust.csv data/t200_current.csv
  VERBATIM)

add_library(${PROJECT_NAME}_core STATIC
  src/allocator.cpp
  src/arming.cpp
  src/controller.cpp
  src/hindrance.cpp
  src/odom_frame.cpp
  src/reference_generator.cpp
  src/rotations.cpp
  src/run_marker.cpp
  src/thruster_curve.cpp
  src/thrusters.cpp
  ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp)
target_include_directories(${PROJECT_NAME}_core PUBLIC include PRIVATE ${THRUST_TABLE_DIR})
target_link_libraries(${PROJECT_NAME}_core PUBLIC Eigen3::Eigen)
set_target_properties(${PROJECT_NAME}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

generate_parameter_library(${PROJECT_NAME}_parameters src/sub_control_parameters.yaml)

add_library(${PROJECT_NAME}_node SHARED
  src/parameters.cpp
  src/reports.cpp
  src/state_estimate.cpp
  src/sub_control.cpp)
target_link_libraries(${PROJECT_NAME}_node PUBLIC ${PROJECT_NAME}_core ${PROJECT_NAME}_parameters
  diagnostic_msgs::diagnostic_msgs diagnostic_updater::diagnostic_updater geometry_msgs::geometry_msgs
  nav_msgs::nav_msgs rclcpp::rclcpp rclcpp_components::component rmw::rmw robot_localization::robot_localization
  sensor_msgs::sensor_msgs std_msgs::std_msgs std_srvs::std_srvs sub_control_interfaces::sub_control_interfaces
  tf2::tf2 tf2_eigen::tf2_eigen tf2_ros::tf2_ros)

rclcpp_components_register_node(${PROJECT_NAME}_node
  PLUGIN "sub_control::SubControl" EXECUTABLE ${PROJECT_NAME})

add_executable(ekf_node src/ekf_node.cpp)
target_link_libraries(ekf_node lifecycle_msgs::lifecycle_msgs rclcpp::rclcpp robot_localization::rl_lib)
install(TARGETS ekf_node DESTINATION lib/${PROJECT_NAME})

install(TARGETS ${PROJECT_NAME}_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(PROGRAMS scripts/identify_model DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY data DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_gtest(${PROJECT_NAME}_test test/test_thrust.cpp test/test_motion_math.cpp)
  target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME}_core)
  ament_add_gtest(${PROJECT_NAME}_pool_test
    test/pool.cpp test/test_flight.cpp test/test_stopping.cpp test/test_new_frames.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 300)
  target_link_libraries(${PROJECT_NAME}_pool_test ${PROJECT_NAME}_node)
  target_compile_definitions(${PROJECT_NAME}_pool_test PRIVATE
    CONTROL_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/../../sub_bringup/config/control")
  ament_add_pytest_test(identify_model_test test/test_identify_model.py
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 60)
endif()

ament_package()
