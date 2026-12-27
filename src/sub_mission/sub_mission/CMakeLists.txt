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
find_package(rmw REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sub_control_interfaces REQUIRED)
find_package(sub_driver_interfaces REQUIRED)
find_package(sub_mission_interfaces REQUIRED)
find_package(sub_vision_interfaces REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# Everything but main(): the mission executable and the tests link it.
add_library(mission_core STATIC
    src/checkpoint.cpp
    src/mission_clock.cpp
    src/mission_node.cpp
    src/nodes/actuators.cpp
    src/nodes/motion.cpp
    src/nodes/props.cpp
    src/nodes/task.cpp
    src/parameters.cpp
    src/props.cpp
    src/resources.cpp
    src/route.cpp
    src/vehicle.cpp
)
target_include_directories(mission_core PUBLIC include)
target_link_libraries(mission_core PUBLIC nlohmann_json::nlohmann_json)
ament_target_dependencies(mission_core PUBLIC
    "rclcpp"
    "rmw"
    "ament_index_cpp"
    "behaviortree_cpp"
    "nav_msgs"
    "std_msgs"
    "sub_control_interfaces"
    "sub_driver_interfaces"
    "sub_mission_interfaces"
    "sub_vision_interfaces"
    "tf2"
    "tf2_geometry_msgs"
    "tf2_ros"
)

add_executable(mission src/main.cpp)
target_link_libraries(mission PRIVATE mission_core)

# Only follows the runs and keeps `mission` going in a child process.
add_library(supervisor_core STATIC src/supervisor.cpp src/checkpoint.cpp src/parameters.cpp)
target_include_directories(supervisor_core PUBLIC include)
target_link_libraries(supervisor_core PUBLIC nlohmann_json::nlohmann_json)
ament_target_dependencies(supervisor_core PUBLIC
    "rclcpp"
    "ament_index_cpp"
    "std_msgs"
    "sub_control_interfaces"
    "sub_mission_interfaces"
)

add_executable(restart src/restart.cpp)
target_link_libraries(restart PRIVATE supervisor_core)

install(TARGETS
    mission
    restart
    DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    find_package(yaml-cpp REQUIRED)
    # OFF: these nodes and a stack that is running are not to hear each other.
    ament_add_gtest(test_course
        test/course.cpp test/fixture.cpp test/game.cpp test/hull.cpp test/referee.cpp test/scenario.cpp test/vision.cpp
        test/test_course.cpp test/test_interruptions.cpp test/test_nodes.cpp test/test_route.cpp test/test_trees.cpp
        TIMEOUT 600 ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
    target_link_libraries(test_course mission_core yaml-cpp::yaml-cpp)
    target_compile_definitions(test_course PRIVATE
        SUB_MISSION_RESOURCES="${CMAKE_CURRENT_SOURCE_DIR}/resources"
        GAME_FILE="${CMAKE_CURRENT_SOURCE_DIR}/../../sub_description/games/robosub_2026.yaml")
    ament_add_gtest(test_restart test/test_restart.cpp TIMEOUT 120 ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
    target_link_libraries(test_restart supervisor_core)
endif()

install(DIRECTORY
    resources
    DESTINATION share/${PROJECT_NAME}
)

ament_package()
