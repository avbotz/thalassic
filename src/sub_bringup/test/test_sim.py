"""The whole stack against the headless simulator; takes a minute or two."""

import os
import re
import unittest

import launch_testing
import launch_testing.actions
import pytest
import rclpy
from composition_interfaces.srv import ListNodes, UnloadNode
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare

# Its own domain and port, so a simulator already running is left alone.
os.environ["ROS_DOMAIN_ID"] = str(150 + os.getpid() % 50)
FOXGLOVE_PORT = str(20000 + os.getpid() % 10000)

MISSION_TIMEOUT = 240.0  # [s]; the mission takes about 60


@pytest.mark.launch_test
def generate_test_description():
    sim = IncludeLaunchDescription(
        FindPackageShare("sub_bringup") / "launch" / "sim_launch.py",
        launch_arguments={
            "headless": "true",
            "seed": "3",
            "mission": "pid_tuning",
            "groot_port": "0",
            "foxglove_port": FOXGLOVE_PORT,
        }.items(),
    )
    return LaunchDescription([sim, launch_testing.actions.ReadyToTest()])


class TestSimulatedRun(unittest.TestCase):
    def test_run(self, proc_output):
        proc_output.assertWaitFor(re.compile(r"sub_control\]: armed$", re.MULTILINE), timeout=90)
        proc_output.assertWaitFor(
            "Mission 'pid_tuning' finished with SUCCESS", timeout=MISSION_TIMEOUT
        )

        # The DVL's vertical velocity carries the depth on; only without both does it float up.
        unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_pressure_to_depth")
        proc_output.assertWaitFor("no depth for 2 s: z goes on by the DVL alone", timeout=20)
        self.assertFalse(said(proc_output, "floating up"))
        unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_dvl_remapper")
        proc_output.assertWaitFor("(no depth?): z feedback off, floating up", timeout=20)

        unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_imu_remapper")
        proc_output.assertWaitFor("no IMU for 1.00 s: thrusters off", timeout=20)


def said(proc_output, text: str) -> bool:
    return any(text in event.text.decode() for event in proc_output)


def unload_component(container: str, node_name: str) -> None:
    rclpy.init()
    try:
        node = rclpy.create_node("test_sim_unloader")
        listing = call(node, ListNodes, f"{container}/_container/list_nodes", ListNodes.Request())
        unique_id = dict(zip(listing.full_node_names, listing.unique_ids, strict=True))[node_name]
        result = call(
            node,
            UnloadNode,
            f"{container}/_container/unload_node",
            UnloadNode.Request(unique_id=unique_id),
        )
        assert result.success, result.error_message
        node.destroy_node()
    finally:
        rclpy.shutdown()


def call(node, service_type, name: str, request, timeout: float = 30.0):
    client = node.create_client(service_type, name)
    assert client.wait_for_service(timeout_sec=timeout), f"{name} not available"
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    assert future.done(), f"{name} did not answer"
    return future.result()
