from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch.launch_context import LaunchContext


def refuse_unknown_arguments(description: LaunchDescription) -> LaunchDescription:
    """launch ignores an argument that nothing declares: `rol:=SEARCH` would run as SURVEY."""
    declared = {argument.name for argument in description.get_launch_arguments()}

    def check(context: LaunchContext) -> None:
        given = {argument.partition(":=")[0] for argument in context.argv}
        # ros2 launch's own options, which it passes on as arguments
        given -= {"launch-prefix", "launch-prefix-filter"}
        if unknown := given - declared:
            raise ValueError(
                f"unknown launch arguments: {', '.join(sorted(unknown))}. Known: {', '.join(sorted(declared))}"
            )

    return LaunchDescription([OpaqueFunction(function=check), *description.entities])
