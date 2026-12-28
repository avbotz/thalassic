from glob import glob

from setuptools import find_packages, setup

package_name = "sub_vision"

setup(
    name=package_name,
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/templates", glob("templates/*.png")),
    ],
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "sub_vision = sub_vision.vision_node:main",
            "benchmark = sub_vision.benchmark:main",
            "calibrate = sub_vision.calibrate:main",
            "detect = sub_vision.detect:main",
        ],
    },
)
