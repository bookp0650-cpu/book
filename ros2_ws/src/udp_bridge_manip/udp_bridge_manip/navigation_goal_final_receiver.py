#!/usr/bin/env python3
import socket
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class TcpReceiver(Node):
    def __init__(self):
        super().__init__('navigation_goal_final_receiver')
        self.declare_parameter('tcp_port', 5015)
        self.declare_parameter('topic_name', '/navigation_goal_final')
        self.declare_parameter('buffer_size', 1024)
        self.tcp_port = int(self.get_parameter('tcp_port').value)
        self.topic_name = str(self.get_parameter('topic_name').value)
        self.buf_size = int(self.get_parameter('buffer_size').value)
        self.pub = self.create_publisher(Bool, self.topic_name, 10)
        self.running = True
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('', self.tcp_port))
        self.server.listen(1)
        self.server.settimeout(1.0)
        self.threads = []
        self.accept_thread = threading.Thread(target=self.accept_loop, daemon=True)
        self.accept_thread.start()

    def accept_loop(self):
        while self.running and rclpy.ok():
            try:
                conn, addr = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.get_logger().info(f'[TCP ③ navigation_goal_final] CONNECTED <- {addr[0]}:{addr[1]}')
            thread = threading.Thread(target=self.handle_client, args=(conn, addr), daemon=True)
            thread.start()
            self.threads.append(thread)

    def handle_client(self, conn, addr):
        pending = ''
        with conn:
            conn.settimeout(1.0)
            while self.running and rclpy.ok():
                try:
                    data = conn.recv(self.buf_size)
                except socket.timeout:
                    continue
                except OSError as e:
                    if self.running:
                        self.get_logger().error(f'[TCP ③ navigation_goal_final] ERROR: {e}')
                    break
                if not data:
                    break
                pending += data.decode('utf-8', errors='replace')
                while '\n' in pending:
                    line, pending = pending.split('\n', 1)
                    if not line.strip():
                        continue
                    try:
                        self.publish_line(line)
                    except (ValueError, OverflowError) as e:
                        self.get_logger().warn(f'[TCP ③ navigation_goal_final] INVALID DATA: {e}')
        if self.running:
            self.get_logger().warn(f'[TCP ③ navigation_goal_final] DISCONNECTED <- {addr[0]}:{addr[1]}')

    def publish_line(self, line):
        value = line.strip().lower()
        if value in ('1', 'true', 'start', 'go'):
            result = True
        elif value in ('0', 'false', 'stop'):
            result = False
        else:
            raise ValueError(f'Unknown boolean: {line!r}')
        msg = Bool()
        msg.data = result
        self.pub.publish(msg)

    def close(self):
        self.running = False
        self.server.close()
        self.accept_thread.join(timeout=2.0)


def main():
    rclpy.init()
    node = None
    try:
        node = TcpReceiver()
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
