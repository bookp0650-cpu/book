#!/usr/bin/env python3
import socket
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class TcpSender(Node):
    def __init__(self):
        super().__init__('cmd_vel_sender')
        self.declare_parameter('target_ip', '192.168.0.200')
        self.declare_parameter('tcp_port', 5065)
        self.declare_parameter('retry_interval', 1.0)
        self.declare_parameter('topic_name', '/cmd_vel')
        self.declare_parameter('decimal_places', 3)
        self.target_ip = str(self.get_parameter('target_ip').value)
        self.tcp_port = int(self.get_parameter('tcp_port').value)
        self.retry_interval = float(self.get_parameter('retry_interval').value)
        self.topic_name = str(self.get_parameter('topic_name').value)
        self.decimal_places = int(self.get_parameter('decimal_places').value)
        self.sock = None
        self.connect()
        if self.sock is not None:
            self.sub = self.create_subscription(Twist, self.topic_name, self.callback, 10)

    def connect(self):
        # 接続待機中はログを表示しない。失敗したソケットは毎回閉じる。
        while rclpy.ok():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            try:
                sock.connect((self.target_ip, self.tcp_port))
                sock.settimeout(None)
                self.sock = sock
                self.get_logger().info(
                    f'[TCP ⑦ cmd_vel] CONNECTED -> {self.target_ip}:{self.tcp_port}'
                )
                return
            except OSError:
                sock.close()
                time.sleep(self.retry_interval)

    def callback(self, msg):
        if self.sock is None:
            return
        n = self.decimal_places
        payload = (f"{msg.linear.x:.{n}f},{msg.angular.z:.{n}f}\n").encode("utf-8")
        try:
            self.sock.sendall(payload)
        except OSError as e:
            self.get_logger().error(f'[TCP ⑦ cmd_vel] DISCONNECTED: {e}')
            self.close()
            # 安全のため切断後の自動再接続や指令再送は行わない。

    def close(self):
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
            self.sock = None


def main():
    rclpy.init()
    node = None
    try:
        node = TcpSender()
        if rclpy.ok():
            rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
