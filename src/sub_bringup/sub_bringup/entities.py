"""The launch arguments and bag recorder the launch files share."""

import os
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_context import LaunchContext
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathSubstitution
from launch_ros.substitutions import FindPackageShare


def common_launch_arguments(
    use_sim_time: str = "false",
    foxglove_compression: str = "true",
    restart: str = "false",
    vision_device: str = "auto",
) -> list[DeclareLaunchArgument]:
    """Declared by every launch file; the first to declare them sets the defaults."""
    return [
        DeclareLaunchArgument(
            "robot_name",
            default_value="marlin_v3",
            description="Vehicle to launch",
        ),
        DeclareLaunchArgument(
            "mission",
            default_value="",
            description="Mission tree to execute (name or path)",
        ),
        DeclareLaunchArgument(
            "role",
            default_value="SURVEY",
            choices=["SURVEY", "SEARCH"],
            description="Mission vision role",
        ),
        DeclareLaunchArgument(
            "restart",
            default_value=restart,
            description="Restart the mission when the kill switch is cycled",
        ),
        DeclareLaunchArgument(
            "groot_port",
            default_value="5555",
            description="Port of the mission's Groot2 live view; 0 turns it off",
        ),
        DeclareLaunchArgument(
            "foxglove_port",
            default_value="8765",
            description="Websocket port for the Foxglove bridge; change it to run two stacks",
        ),
        DeclareLaunchArgument(
            "foxglove_compression",
            default_value=foxglove_compression,
            description=(
                "Deflate the Foxglove bridge's messages, saving bandwidth but "
                "increasing CPU usage and latency"
            ),
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value=use_sim_time,
            description="Run every node on the simulator's /clock instead of the wall clock",
        ),
        DeclareLaunchArgument(
            "jpeg_quality",
            default_value="85",
            description="JPEG quality (1-100) of the cameras' compressed images",
        ),
        DeclareLaunchArgument(
            "vision_device",
            default_value=vision_device,
            choices=["auto", "gpu", "cpu"],
            description="Where sub_vision runs its models; auto falls back to the CPU, gpu does not",
        ),
        DeclareLaunchArgument(
            "vision_depth",
            default_value="false",
            description="Run Depth Anything on the front camera and publish its depth maps",
        ),
        DeclareLaunchArgument(
            "record",
            default_value="false",
            description="Record the run into an MCAP bag under bag_dir",
        ),
        DeclareLaunchArgument(
            "bag_dir",
            default_value=PathSubstitution(
                EnvironmentVariable("PIXI_PROJECT_ROOT", default_value=".")
            )
            / "bags",
            description="Folder containing bag files",
        ),
    ]


# Saved in the bag's metadata.
_RUN_ARGUMENTS = (
    "robot_name",
    "mission",
    "role",
    "gains",
    "seed",
    "course",
    "sensor_noise",
    "DX",
    "DY",
    "DZ",
    "DYAW",
)


def _git_describe() -> str | None:
    workspace = os.environ.get("PIXI_PROJECT_ROOT", ".")
    try:
        return subprocess.run(
            ["git", "-C", workspace, "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def recorder(exclude: Sequence[str]) -> OpaqueFunction:
    """`exclude`: regexes matched against topic name endings."""

    def record(context: LaunchContext):
        config = context.launch_configurations
        sim = IfCondition(LaunchConfiguration("use_sim_time")).evaluate(context)
        run = [
            datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            "sim" if sim else config["robot_name"],
            Path(config["mission"]).stem,
        ]
        bag = Path(config["bag_dir"]).expanduser().absolute() / "_".join(filter(None, run))

        custom_data = [f"{key}={config[key]}" for key in _RUN_ARGUMENTS if config.get(key)]
        if commit := _git_describe():
            custom_data.append(f"commit={commit}")

        topics = "|".join(exclude)
        # fmt: off
        command = [
            "ros2", "bag", "record", "--all-topics",
            "--exclude-regex", rf"/(compressedDepth|theora|zstd)$|/({topics})$",
            "--output", str(bag),
            "--storage", "mcap",
            "--storage-config-file", FindPackageShare("sub_bringup") / "config" / "mcap_writer.yaml",
            "--disable-keyboard-controls",
            "--log-level", "warn",
        ]
        # fmt: on
        if sim:
            command.append("--use-sim-time")
        if custom_data:
            command += ["--custom-data", *custom_data]

        return [
            LogInfo(msg=f"Recording this run to {bag}"),
            ExecuteProcess(name="recorder", output="screen", cmd=command),
        ]

    return OpaqueFunction(function=record, condition=IfCondition(LaunchConfiguration("record")))
