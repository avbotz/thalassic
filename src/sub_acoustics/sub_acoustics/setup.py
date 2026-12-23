from setuptools import find_packages, setup

package_name = "sub_acoustics"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="AVBotz",
    maintainer_email="software@avbotz.com",
    description="Finds the pinger with a hydrophone array",
    license="MIT",
    entry_points={
        "console_scripts": [
            "calibrate = sub_acoustics.calibrate:main",
            "ping_detector = sub_acoustics.ping_detector:main",
            "pinger_locator = sub_acoustics.pinger_locator:main",
        ],
    },
)
