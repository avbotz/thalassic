import subprocess
import sys
import textwrap


def test_a_signal_ends_a_node_between_two_messages():
    """Not in the middle of one: Python's own handler would raise KeyboardInterrupt wherever it is."""
    code = """
        import os, signal, time
        from rclpy.node import Node
        from std_msgs.msg import String
        from sub_description.node import spin

        class Busy(Node):
            def __init__(self):
                super().__init__("busy")
                self.out = self.create_publisher(String, "topic", 10)
                self.create_subscription(String, "topic", self.on_message, 10)
                self.create_timer(0.05, lambda: self.out.publish(String()))

            def on_message(self, _):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.1)
                print("done with the message", flush=True)

        spin(Busy)
        print("ended", flush=True)
    """
    command = [sys.executable, "-c", textwrap.dedent(code)]
    ended = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert (ended.returncode, ended.stderr) == (0, "")
    said = ended.stdout.splitlines()
    assert "done with the message" in said and said[-1] == "ended"
