cmake_minimum_required(VERSION 3.16)
project(sub_mission)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake_auto REQUIRED)
find_package(nlohmann_json REQUIRED)
ament_auto_find_build_dependencies()

add_library(mission_core STATIC
    src/checkpoint.cpp
    src/lane.cpp
    src/mission.cpp
    src/mission_clock.cpp
    src/mission_node.cpp
    src/nodes/actuators.cpp
    src/nodes/motion.cpp
    src/nodes/move.cpp
    src/nodes/props.cpp
    src/nodes/spin.cpp
    src/nodes/spiral.cpp
    src/nodes/surface.cpp
    src/nodes/task.cpp
    src/parameters.cpp
    src/payload.cpp
    src/props.cpp
    src/resources.cpp
    src/route.cpp
    src/surroundings.cpp
    src/tasks.cpp
    src/trees.cpp
    src/vehicle.cpp
)
target_include_directories(mission_core PUBLIC include)
target_link_libraries(mission_core PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(mission_core PUBLIC
    rclcpp::rclcpp
    rmw::rmw
    ament_index_cpp::ament_index_cpp
    behaviortree_cpp::behaviortree_cpp
    nav_msgs::nav_msgs
    std_msgs::std_msgs
    sub_control_interfaces::sub_control_interfaces
    sub_driver_interfaces::sub_driver_interfaces
    sub_mission_interfaces::sub_mission_interfaces
    sub_vision_interfaces::sub_vision_interfaces
    tf2::tf2
    tf2_geometry_msgs::tf2_geometry_msgs
    tf2_ros::tf2_ros
)

add_executable(mission src/main.cpp)
target_link_libraries(mission PRIVATE mission_core)
install(TARGETS mission DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
    ament_auto_find_test_dependencies()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    set(GAME_FILE ${CMAKE_CURRENT_SOURCE_DIR}/../../sub_description/games/robosub_2026.yaml)
    set(SIZES_FILE ${CMAKE_CURRENT_BINARY_DIR}/sizes.txt)
    add_custom_command(OUTPUT ${SIZES_FILE}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/print_sizes.py ${GAME_FILE} ${SIZES_FILE}
        DEPENDS test/print_sizes.py ${GAME_FILE}
        VERBATIM)

    ament_add_gtest(test_course
        test/course.cpp test/fixture.cpp test/game.cpp test/hull.cpp test/referee.cpp test/scenario.cpp test/vision.cpp
        test/test_course.cpp test/test_interruptions.cpp test/test_nodes.cpp test/test_restart.cpp test/test_route.cpp
        test/test_trees.cpp ${SIZES_FILE}
        TIMEOUT 600 ENV ROS_AUTOMATIC_DISCOVERY_RANGE=OFF)
    target_link_libraries(test_course mission_core yaml-cpp::yaml-cpp)
    target_compile_definitions(test_course PRIVATE
        MISSION_EXECUTABLE="$<TARGET_FILE:mission>"
        SUB_MISSION_RESOURCES="${CMAKE_CURRENT_SOURCE_DIR}/resources"
        GAME_FILE="${GAME_FILE}"
        SIZES_FILE="${SIZES_FILE}")
endif()

install(DIRECTORY resources DESTINATION share/${PROJECT_NAME})

ament_package()
