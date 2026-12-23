"""Runs a camera's driver, and ends it when no more pictures come, for launch to start it again.

    python -m sub_bringup.watch_camera /marlin_v3/down_camera/camera_info -- <driver> <its arguments>

The Blackfly's driver does not see that its camera has rebooted: it goes on trying to start it by a
handle that is dead. A camera that has not sent any picture yet may take its time, as its driver
looks for it by itself.
"""

import argparse
import ctypes
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo

# [s] for the driver to end by itself: with a dead handle it may never
PATIENCE = 5.0
LIBC, PR_SET_PDEATHSIG = ctypes.CDLL(None), 1


def _end_with_parent() -> None:
    LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def end(driver: subprocess.Popen) -> None:
    driver.send_signal(signal.SIGINT)
    try:
        driver.wait(PATIENCE)
    except subprocess.TimeoutExpired:
        driver.kill()
        driver.wait()


def watch(topic: str, command: list[str], silence: float) -> int:
    """The driver's exit status, or 1 if it had to be ended."""
    # In a session of its own a Ctrl-C reaches it once, from here
    driver = subprocess.Popen(command, start_new_session=True, preexec_fn=_end_with_parent)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda received, _: driver.send_signal(received))

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    namespace, camera, _ = topic.rsplit("/", 2)
    node = rclpy.create_node(f"{camera}_watch", namespace=namespace)
    last: float | None = None

    def on_info(_: CameraInfo) -> None:
        nonlocal last
        last = time.monotonic()

    node.create_subscription(CameraInfo, topic, on_info, qos_profile_sensor_data)
    while driver.poll() is None:
        rclpy.spin_once(node, timeout_sec=0.5)
        if last is not None and time.monotonic() - last > silence:
            node.get_logger().error(f"no picture for {silence:.0f} s: starting its driver again")
            end(driver)
            return 1
    return driver.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], usage="%(prog)s [--silence S] TOPIC -- COMMAND..."
    )
    parser.add_argument("topic", help="its camera_info, with every namespace")
    parser.add_argument("--silence", type=float, default=10.0, help="how long is too long [s]")
    own, command = sys.argv[1:], []
    if "--" in own:
        split = own.index("--")
        own, command = own[:split], own[split + 1 :]
    args = parser.parse_args(own)
    if not command:
        parser.error("no command to run")
    sys.exit(watch(args.topic, command, args.silence))


if __name__ == "__main__":
    main()
