cmake_minimum_required(VERSION 3.16)
project(sub_serial_drivers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

foreach(parameters depth_publisher_parameters serial_node_parameters sub_low_parameters)
  generate_parameter_library(${parameters} src/${parameters}.yaml)
endforeach()

add_library(depth_publisher SHARED src/depth_publisher.cpp)
target_include_directories(depth_publisher PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(depth_publisher PUBLIC nav_msgs::nav_msgs rclcpp::rclcpp tf2::tf2
  PRIVATE depth_publisher_parameters)

add_library(${PROJECT_NAME} SHARED
  src/serial_port.cpp
  src/serial_node.cpp
  src/depth_zero.cpp
  src/kill_watch.cpp
  src/maritime_protocol.cpp
  src/sub_low.cpp
  src/naviguider_imu.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC include)
target_link_libraries(${PROJECT_NAME} depth_publisher serial_node_parameters sub_low_parameters
  diagnostic_msgs::diagnostic_msgs diagnostic_updater::diagnostic_updater rclcpp::rclcpp rclcpp_components::component
  sensor_msgs::sensor_msgs std_msgs::std_msgs sub_control_interfaces::sub_control_interfaces
  sub_driver_interfaces::sub_driver_interfaces)

rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN "sub_serial_drivers::SubLow" EXECUTABLE sub_low)
rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN "sub_serial_drivers::NaviGuiderImu" EXECUTABLE naviguider_imu_driver)

install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)
install(TARGETS depth_publisher EXPORT ${PROJECT_NAME}Targets LIBRARY DESTINATION lib)
install(FILES include/${PROJECT_NAME}/depth_publisher.hpp include/${PROJECT_NAME}/service.hpp
  DESTINATION include/${PROJECT_NAME})
ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)
ament_export_dependencies(nav_msgs rclcpp tf2)

if(BUILD_TESTING)
  ament_auto_find_test_dependencies()
  ament_add_gtest(${PROJECT_NAME}_test
    test/test_serial_port.cpp
    test/test_sub_low.cpp
    test/test_naviguider_imu.cpp
    ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF
    TIMEOUT 120)
  target_link_libraries(${PROJECT_NAME}_test ${PROJECT_NAME} util)
endif()

ament_package()
