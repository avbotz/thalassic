"""watch_camera around a driver that stops sending, one that never began, and one that is stopped."""

import signal
import subprocess
import sys
import textwrap
import time

import pytest

TOPIC = "/test_robot/down_camera/camera_info"
# Sends for a while once somebody listens, says when it is asked to end, and may take no notice of
# that
DRIVER = textwrap.dedent("""
    import signal, sys, time
    import rclpy
    from sensor_msgs.msg import CameraInfo
    sending, stubborn = float(sys.argv[1]), sys.argv[2] == "stubborn"

    def asked(*_):
        print("asked to end", flush=True)
        if not stubborn:
            sys.exit(0)

    rclpy.init(args=[], signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, asked)
    node = rclpy.create_node("driver")
    publisher = node.create_publisher(CameraInfo, sys.argv[3], 10)
    print("started", flush=True)
    while not publisher.get_subscription_count():
        time.sleep(0.1)
    began = time.monotonic()
    while True:
        if time.monotonic() - began < sending:
            publisher.publish(CameraInfo())
        time.sleep(0.1)
""")


@pytest.fixture
def watched(tmp_path, own_domain):
    """Starts a driver that sends for so long [s] under watch_camera; ends both afterwards."""
    script = tmp_path / "driver.py"
    script.write_text(DRIVER)
    started = []

    def start(sending: float, manner: str = "obedient") -> subprocess.Popen:
        command = [sys.executable, "-m", "sub_bringup.watch_camera", TOPIC, "--silence", "2", "--"]
        process = subprocess.Popen(
            [*command, sys.executable, str(script), str(sending), manner, TOPIC],
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(process)
        assert process.stdout.readline() == "started\n"
        return process

    yield start
    for process in started:
        process.kill()
        process.wait()


@pytest.mark.parametrize("manner", ["obedient", "stubborn"])
def test_a_driver_that_falls_silent_is_ended(watched, manner):
    process = watched(3.0, manner)
    assert process.wait(30.0) == 1
    assert process.stdout.read() == "asked to end\n"


def test_a_camera_that_never_sent_is_waited_for(watched):
    process = watched(0.0)
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(5.0)


def test_an_interrupt_ends_the_driver_in_order(watched):
    process = watched(60.0)
    time.sleep(1.0)
    process.send_signal(signal.SIGINT)
    assert process.wait(10.0) == 0
    assert process.stdout.read() == "asked to end\n"
