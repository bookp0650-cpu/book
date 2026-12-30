#!/bin/bash

PROJECT=/home/book/pro_book_SAM3/pro_hand_book_python

source /opt/ros/humble/setup.bash
source "$PROJECT/ros2_ws/install/setup.bash"

export ROS_DOMAIN_ID=20
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

exec "$PROJECT/.pro_hand_book_fixed/bin/python" "$@"
