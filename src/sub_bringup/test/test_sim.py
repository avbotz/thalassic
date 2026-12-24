"""The whole stack against the headless simulator; takes a minute or two."""

import rclpy
from composition_interfaces.srv import ListNodes, UnloadNode

LAUNCH = {"mission": "pid_tuning"}
MISSION_TIMEOUT = 240.0  # [s]; the mission takes about 60


def test_run(simulation):
    simulation.wait_for(r"sub_control\]: armed$", timeout=90)
    simulation.wait_for("Mission 'pid_tuning' finished with SUCCESS", timeout=MISSION_TIMEOUT)

    # The DVL's vertical velocity carries the depth on; only without both does it float up.
    unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_pressure_to_depth")
    simulation.wait_for("no depth for 2 s: z goes on by the DVL alone", timeout=20)
    assert "floating up" not in simulation.said()
    unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_dvl_remapper")
    simulation.wait_for(r"\(no depth\?\): z feedback off, floating up", timeout=20)

    unload_component("/marlin_v3/sim_sensors_container", "/marlin_v3/sim_imu_remapper")
    simulation.wait_for("no IMU for 1.00 s: thrusters off", timeout=20)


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
