#!/usr/bin/env python3
import socket
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class TcpReceiver(Node):
    def __init__(self):
        super().__init__('wall_distance_receiver')
        self.declare_parameter('tcp_port', 5025)
        self.declare_parameter('topic_name', '/wall_distance')
        self.declare_parameter('buffer_size', 1024)
        self.tcp_port = int(self.get_parameter('tcp_port').value)
        self.topic_name = str(self.get_parameter('topic_name').value)
        self.buf_size = int(self.get_parameter('buffer_size').value)
        self.pub = self.create_publisher(Float32, self.topic_name, 10)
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
            self.get_logger().info(f'[TCP ⑤ wall_distance] CONNECTED <- {addr[0]}:{addr[1]}')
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
                        self.get_logger().error(f'[TCP ⑤ wall_distance] ERROR: {e}')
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
                        self.get_logger().warn(f'[TCP ⑤ wall_distance] INVALID DATA: {e}')
        if self.running:
            self.get_logger().warn(f'[TCP ⑤ wall_distance] DISCONNECTED <- {addr[0]}:{addr[1]}')

    def publish_line(self, line):
        msg = Float32()
        msg.data = float(line.strip())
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
