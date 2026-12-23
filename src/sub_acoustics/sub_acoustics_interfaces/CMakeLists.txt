cmake_minimum_required(VERSION 3.16)
project(sub_acoustics_interfaces)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/HydrophoneBlock.msg"
  "msg/Ping.msg"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_package()
