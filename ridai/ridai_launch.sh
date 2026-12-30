#!/usr/bin/env bash
# 理大祭用の launch。READYになっても、開始の合図(ridai_go.sh で Enter)が来るまで、ロボットは動き出さない。
# 従来どおり自動で動き出させたいときは、これではなく、元の ros2 launch をそのまま実行する。
WS=/home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source "$WS/ros2_ws/install/setup.bash"
export RIDAI_WAIT_START=1
exec ros2 launch retrieval_manager retrieval_ridaisai.launch.py "$@"
