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

# Thrust and current tables generated from the CSVs, the thrust one the simulator's too.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(THRUST_TABLE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_custom_command(
  OUTPUT ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp
  COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_thrust_table
    ${CMAKE_CURRENT_SOURCE_DIR}/data/t200_thrust.csv ${CMAKE_CURRENT_SOURCE_DIR}/data/t200_current.csv
    ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp
  DEPENDS scripts/generate_thrust_table data/t200_thrust.csv data/t200_current.csv
  VERBATIM)

# Free of ROS so the unit tests can drive it directly.
add_library(${PROJECT_NAME}_core STATIC
  src/allocator.cpp
  src/controller.cpp
  src/reference_generator.cpp
  src/safety.cpp
  src/utils.cpp
  ${THRUST_TABLE_DIR}/sub_control/thrust_table.hpp)
target_include_directories(${PROJECT_NAME}_core PUBLIC include PRIVATE ${THRUST_TABLE_DIR})
target_link_libraries(${PROJECT_NAME}_core PUBLIC Eigen3::Eigen)
set_target_properties(${PROJECT_NAME}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

generate_parameter_library(${PROJECT_NAME}_parameters src/sub_control_parameters.yaml)

add_library(${PROJECT_NAME}_node SHARED src/sub_control.cpp)
target_link_libraries(${PROJECT_NAME}_node PUBLIC ${PROJECT_NAME}_core ${PROJECT_NAME}_parameters)
ament_target_dependencies(${PROJECT_NAME}_node PUBLIC rclcpp rclcpp_components rmw sub_control_interfaces
  geometry_msgs nav_msgs sensor_msgs std_msgs std_srvs robot_localization tf2 tf2_eigen tf2_ros diagnostic_msgs
  diagnostic_updater)

rclcpp_components_register_node(${PROJECT_NAME}_node
  PLUGIN "sub_control::SubControl" EXECUTABLE ${PROJECT_NAME})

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
  # OFF: this node and a stack that is running are not to hear each other.
  ament_add_gtest(${PROJECT_NAME}_pool_test
    test/pool.cpp test/test_flight.cpp test/test_stopping.cpp test/test_new_frames.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 300)
  target_link_libraries(${PROJECT_NAME}_pool_test ${PROJECT_NAME}_node)
  # The settings that the vehicle flies with, which are in a package that needs this one.
  target_compile_definitions(${PROJECT_NAME}_pool_test PRIVATE
    CONTROL_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/../../sub_bringup/config/control")
  ament_add_pytest_test(identify_model_test test/test_identify_model.py
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 60)
endif()

ament_package()
