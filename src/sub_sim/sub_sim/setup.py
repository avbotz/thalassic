import os
from glob import glob

from setuptools import find_packages, setup

package_name = "sub_sim"


setup(
    name=package_name,
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*_launch.py")),
        *(
            (f"share/{package_name}/{os.path.dirname(file)}", [file])
            for folder in ("config", "data", "scenarios")
            for file in glob(f"{folder}/**", recursive=True)
            if os.path.isfile(file)
        ),
    ],
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "course_map = sub_sim.course_map:main",
            "replay = sub_sim.replay:main",
            "score = sub_sim.score:main",
            "sim_perception = sub_sim.perception_node:main",
            "sim_referee = sub_sim.referee_node:main",
        ],
    },
)
