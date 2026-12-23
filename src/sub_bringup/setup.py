import os
from glob import glob

from setuptools import find_packages, setup

package_name = "sub_bringup"


# Source - https://stackoverflow.com/a/65432634
def generate_data_files(data_dir: str) -> list[tuple[str, list[str]]]:
    data_files: list[tuple[str, list[str]]] = []
    for path, _dirs, files in os.walk(data_dir):
        install_dir = f"share/{package_name}/" + path
        list_entry = (install_dir, [os.path.join(path, f) for f in files if not f.startswith(".")])
        data_files.append(list_entry)

    return data_files


setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*_launch.py")),
        *generate_data_files("config"),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="AVBotz",
    maintainer_email="software@avbotz.com",
    description="Launch and configuration files",
    license="MIT",
    entry_points={
        "console_scripts": [
            "calibrate = sub_bringup.calibrate:main",
            "preflight = sub_bringup.preflight:main",
            "recorder = sub_bringup.recorder:main",
            "replay = sub_bringup.replay:main",
            "run_config = sub_bringup.run_config:main",
        ],
    },
)
