from glob import glob

from setuptools import find_packages, setup

package_name = "sub_bringup"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*_launch.py")),
        (f"share/{package_name}/config", glob("config/*.*")),
        (f"share/{package_name}/config/control", glob("config/control/*.yaml")),
        (f"share/{package_name}/config/devices", glob("config/devices/*.yaml")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="AVBotz",
    maintainer_email="software@avbotz.com",
    description="Launch files and settings of the vehicle's stack, its recorder and the checks before a dive",
    license="MIT",
    entry_points={
        "console_scripts": [
            "preflight = sub_bringup.preflight:main",
            "record_bag = sub_bringup.record_bag:main",
            "recorder = sub_bringup.recorder:main",
        ],
    },
)
