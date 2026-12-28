import os
from glob import glob

from setuptools import find_packages, setup

package_name = "sub_description"


setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        *(
            (f"share/{package_name}/{os.path.dirname(file)}", [file])
            for folder in ("games", "vehicles")
            for file in glob(f"{folder}/**", recursive=True)
            if os.path.isfile(file)
        ),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="AVBotz",
    maintainer_email="software@avbotz.com",
    description="Vehicle and game descriptions",
    license="MIT",
)
