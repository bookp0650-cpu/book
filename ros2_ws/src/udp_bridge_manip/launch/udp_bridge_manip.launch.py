
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from launch import LaunchDescription
from launch_ros.actions import Node

import os
import signal
import time
import yaml


# ========================================
# 設定
# ========================================

PARAM_FILE = (
    '/home/book/pro_book_SAM3/'
    'pro_hand_book_python/Retrieval_integration.yaml'
)

NODE_DIR = (
    '/home/book/pro_book_SAM3/'
    'pro_hand_book_python/ros2_ws/'
    'install/udp_bridge_manip/lib/udp_bridge_manip/'
)

# 管理対象の7ノード
NODE_NAMES = [
    'shelf_id_sender',
    'navigation_goal_receiver',
    'navigation_goal_final_receiver',
    'error_x_sender',
    'wall_distance_receiver',
    'wall_yaw_deg_receiver',
    'cmd_vel_sender',
]

# 古いプロセスの終了待機時間
CLEANUP_TIMEOUT = 3.0

# ROS2 Launch終了時のタイムアウト
SIGTERM_TIMEOUT = '3.0'
SIGKILL_TIMEOUT = '2.0'


# ========================================
# 残存プロセスの検索
# ========================================

def find_old_processes():

    found = {}
    self_pid = os.getpid()

    for entry in os.listdir('/proc'):

        if not entry.isdigit():
            continue

        pid = int(entry)

        if pid == self_pid:
            continue

        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmdline = f.read().split(b'\0')

            args = [
                arg.decode('utf-8', errors='replace')
                for arg in cmdline if arg
            ]

            if not args:
                continue

            # ROS2のPython実行形式に対応
            candidates = args[:2]

            for node_name in NODE_NAMES:

                expected = NODE_DIR + node_name

                if expected in candidates:
                    found[pid] = node_name
                    break

        except (OSError, PermissionError):
            continue

    return found


# ========================================
# 残存プロセスの終了（正常時ログなし）
# ========================================

def cleanup_old_processes():

    old = find_old_processes()

    if not old:
        return

    # まずSIGTERMで終了要求
    for pid, name in old.items():

        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    # 正常終了を最大3秒待つ
    deadline = time.monotonic() + CLEANUP_TIMEOUT

    while time.monotonic() < deadline:

        remaining = find_old_processes()

        if not any(
            remaining.get(pid) == name
            for pid, name in old.items()
        ):
            break

        time.sleep(0.1)

    # 残っているプロセスだけSIGKILL
    remaining = find_old_processes()

    for pid, name in old.items():

        if remaining.get(pid) != name:
            continue

        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # 最終確認
    time.sleep(0.2)

    remaining = find_old_processes()

    if any(
        remaining.get(pid) == name
        for pid, name in old.items()
    ):
        raise RuntimeError(
            '残存ノードを終了できませんでした。'
            'TCPポートを確認してください。'
        )


# ========================================
# ROS2 Launch
# ========================================

def generate_launch_description():

    # 古い残存ノードを起動前に自動終了
    cleanup_old_processes()

    # YAML読み込み
    with open(PARAM_FILE, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # AMR PCの接続先IP
    target_ip = config['target_ip']

    # ノード固有のパラメータ取得
    def get_params(node_name):
        return dict(
            config.get(node_name, {}).get(
                'ros__parameters', {}
            )
        )

    # ====================================
    # book PC → AMR PC
    # ====================================

    shelf_id_params = get_params('shelf_id_sender')
    shelf_id_params['target_ip'] = target_ip

    error_x_params = get_params('error_x_sender')
    error_x_params['target_ip'] = target_ip

    cmd_vel_params = get_params('cmd_vel_sender')
    cmd_vel_params['target_ip'] = target_ip

    # ====================================
    # ノード生成共通関数
    # ====================================

    def make_node(executable, params):

        return Node(
            package='udp_bridge_manip',
            executable=executable,
            name=executable,
            parameters=[params],
            output='screen',
            sigterm_timeout=SIGTERM_TIMEOUT,
            sigkill_timeout=SIGKILL_TIMEOUT,
        )

    # ====================================
    # 7ノード起動
    # ====================================

    return LaunchDescription([

        # ① shelf_id：book → AMR
        make_node(
            'shelf_id_sender',
            shelf_id_params
        ),

        # ② navigation_goal：AMR → book
        make_node(
            'navigation_goal_receiver',
            get_params('navigation_goal_receiver')
        ),

        # ③ navigation_goal_final：AMR → book
        make_node(
            'navigation_goal_final_receiver',
            get_params('navigation_goal_final_receiver')
        ),

        # ④ error_x：book → AMR
        make_node(
            'error_x_sender',
            error_x_params
        ),

        # ⑤ wall_distance：AMR → book
        make_node(
            'wall_distance_receiver',
            get_params('wall_distance_receiver')
        ),

        # ⑥ wall_yaw_deg：AMR → book
        make_node(
            'wall_yaw_deg_receiver',
            get_params('wall_yaw_deg_receiver')
        ),

        # ⑦ cmd_vel：book → AMR
        make_node(
            'cmd_vel_sender',
            cmd_vel_params
        ),
    ])
