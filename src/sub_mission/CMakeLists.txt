cmake_minimum_required(VERSION 3.16)
project(sub_mission)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(sub_vision_interfaces REQUIRED)
find_package(tf2 REQUIRED)

# Everything but main(): the mission executable and the tests link it.
add_library(mission_core STATIC
    src/mission_clock.cpp
    src/mission_node.cpp
    src/nodes/motion.cpp
    src/nodes/props.cpp
    src/resources.cpp
    src/vehicle.cpp
)
target_include_directories(mission_core PUBLIC include)
ament_target_dependencies(mission_core PUBLIC
    "rclcpp"
    "ament_index_cpp"
    "behaviortree_cpp"
    "nav_msgs"
    "std_msgs"
    "sub_control_interfaces"
    "sub_vision_interfaces"
    "tf2"
)

add_executable(mission src/main.cpp)
target_link_libraries(mission PRIVATE mission_core)

# Only watches the kill switch and runs `mission` in a child process.
add_executable(restart src/restart.cpp src/resources.cpp)
target_include_directories(restart PRIVATE include)
ament_target_dependencies(restart PUBLIC "rclcpp" "ament_index_cpp" "std_msgs")

install(TARGETS
    mission
    restart
    DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_mission test/test_mission.cpp)
    target_link_libraries(test_mission mission_core)
    target_compile_definitions(test_mission PRIVATE SUB_MISSION_RESOURCES="${CMAKE_CURRENT_SOURCE_DIR}/resources")
endif()

install(DIRECTORY
    resources
    DESTINATION share/${PROJECT_NAME}
)

ament_package()
