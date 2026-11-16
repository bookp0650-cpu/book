
from launch import LaunchDescription
from launch_ros.actions import Node
import yaml


PARAM_FILE = (
    '/home/book/pro_book_SAM3/'
    'pro_hand_book_python/Retrieval_integration.yaml'
)


def generate_launch_description():

    # YAMLを読み込む
    with open(PARAM_FILE, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # AMR PCの接続先IPを取得
    target_ip = config['target_ip']

    # 各ノード固有のパラメータを取得する関数
    def get_params(node_name):
        return dict(
            config.get(node_name, {}).get('ros__parameters', {})
        )

    # book PC → AMR PC の送信ノード
    shelf_id_params = get_params('shelf_id_sender')
    shelf_id_params['target_ip'] = target_ip

    error_x_params = get_params('error_x_sender')
    error_x_params['target_ip'] = target_ip

    cmd_vel_params = get_params('cmd_vel_sender')
    cmd_vel_params['target_ip'] = target_ip

    return LaunchDescription([

        # ① shelf_id：book → AMR
        Node(
            package='udp_bridge_manip',
            executable='shelf_id_sender',
            name='shelf_id_sender',
            parameters=[shelf_id_params],
            output='screen'
        ),

        # ② navigation_goal：AMR → book
        Node(
            package='udp_bridge_manip',
            executable='navigation_goal_receiver',
            name='navigation_goal_receiver',
            parameters=[get_params('navigation_goal_receiver')],
            output='screen'
        ),

        # ③ navigation_goal_final：AMR → book
        Node(
            package='udp_bridge_manip',
            executable='navigation_goal_final_receiver',
            name='navigation_goal_final_receiver',
            parameters=[get_params('navigation_goal_final_receiver')],
            output='screen'
        ),

        # ④ error_x：book → AMR
        Node(
            package='udp_bridge_manip',
            executable='error_x_sender',
            name='error_x_sender',
            parameters=[error_x_params],
            output='screen'
        ),

        # ⑤ wall_distance：AMR → book
        Node(
            package='udp_bridge_manip',
            executable='wall_distance_receiver',
            name='wall_distance_receiver',
            parameters=[get_params('wall_distance_receiver')],
            output='screen'
        ),

        # ⑥ wall_yaw_deg：AMR → book
        Node(
            package='udp_bridge_manip',
            executable='wall_yaw_deg_receiver',
            name='wall_yaw_deg_receiver',
            parameters=[get_params('wall_yaw_deg_receiver')],
            output='screen'
        ),

        # ⑦ cmd_vel：book → AMR
        Node(
            package='udp_bridge_manip',
            executable='cmd_vel_sender',
            name='cmd_vel_sender',
            parameters=[cmd_vel_params],
            output='screen'
        )
    ])
