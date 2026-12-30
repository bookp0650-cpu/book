#!/usr/bin/env bash
# ロボットとゲームをつなぐ(Enterで、ロボットとタイマーを同時にスタート)。launch とは別の端末で実行する。
# 使い方: ./ridai_go.sh [--game ゲームPCのIP] [--books 3] [--no-ros]
WS=/home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source "$WS/ros2_ws/install/setup.bash" 2>/dev/null
exec python3 "$WS/ridai/ridai_bridge.py" "$@"
