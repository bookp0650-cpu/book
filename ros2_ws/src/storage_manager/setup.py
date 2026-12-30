
import os
from glob import glob
from setuptools import find_packages, setup

package_name = "storage_manager"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),

    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py"),
        ),
    ],

    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,

    maintainer="book",
    maintainer_email="book@example.com",

    description="Book storage sequence manager",
    license="TODO: License declaration",

    tests_require=["pytest"],

    entry_points={
        "console_scripts": [
            "storage_list_trigger_node = "
            "storage_manager.storage_list_trigger_node:main",
        ],
    },
)
