import json
import math
import time
import uuid
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String, Bool


class TargetPublisher(Node):
    def __init__(self):
        super().__init__('target_publisher')
        self.publisher_ = self.create_publisher(Float32, '/target_mm', 10)
        self.subscription = self.create_subscription(String, '/input', self.callback, 10)
        self.tracked_pub = self.create_publisher(String, '/lift_target_request', 10)
        self.status_sub = self.create_subscription(String, '/lift_move_status', self._status_cb, 10)
        self.estop_sub = self.create_subscription(Bool, '/emergency_stop', self._estop_cb, 10)
        self._request_id = None
        self._target_mm = None
        self._status = None
        self._sent_at = None
        self._estop = False
        self.get_logger().info('TargetPublisher node started')

    def callback(self, msg):
        self.publish_target_mm(300.0)

    def _estop_cb(self, msg):
        self._estop = bool(msg.data)
        if self._estop and self._request_id is not None:
            self._status = {'state': 'failed', 'error': 'Emergency stop received'}

    def _status_cb(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get('request_id') != self._request_id or self._request_id is None:
                return
            if self._status and self._status.get('state') == 'failed':
                return
            if data.get('state') == 'failed':
                self._status = data
                return
            target = float(data['target_mm'])
            if not math.isfinite(target) or abs(target - self._target_mm) > 0.01:
                raise ValueError('target mismatch')
            self._status = data
        except Exception as exc:
            self._status = {'state': 'failed', 'error': str(exc)}

    def publish_target_mm(self, value_mm):
        # Legacy calls (including home return) remain unchanged.
        value = float(value_mm)
        if not math.isfinite(value):
            raise ValueError('invalid lift target')
        self._request_id = None
        self._status = None
        self.publisher_.publish(Float32(data=value))
        self.get_logger().info(f'published /target_mm: {value}')

    def publish_tracked_target_mm(self, value_mm):
        target = float(value_mm)
        if not math.isfinite(target):
            raise ValueError('invalid lift target')
        if self._estop:
            raise RuntimeError('Lift emergency stop active')
        if self.tracked_pub.get_subscription_count() == 0:
            raise RuntimeError('IAI tracked target subscriber not connected')
        self._request_id = uuid.uuid4().hex
        self._target_mm = target
        self._status = None
        self._sent_at = time.monotonic()
        self.tracked_pub.publish(String(data=json.dumps({
            'request_id': self._request_id, 'target_mm': target,
        })))
        return self._request_id

    def wait_until_reached(self, executor, request_id, check_safety=None, timeout_sec=40.0):
        # Timeout is a fault watchdog, not a fixed delay.
        while rclpy.ok():
            if check_safety is not None:
                check_safety()
            if self._estop or request_id != self._request_id:
                raise RuntimeError('Lift wait cancelled')
            status = self._status or {}
            if status.get('state') == 'failed':
                raise RuntimeError(f"Lift movement failed: {status.get('error')}")
            if status.get('state') == 'done':
                pos = float(status['current_mm'])
                if not math.isfinite(pos) or abs(pos - self._target_mm) > 1.0:
                    raise RuntimeError('Lift measured position mismatch')
                self.get_logger().info(f'[LIFT] reached and stable: {pos:.2f} mm')
                return pos
            if time.monotonic() - self._sent_at >= timeout_sec:
                raise TimeoutError('Lift completion notification timeout')
            executor.spin_once(timeout_sec=0.05)
        raise RuntimeError('ROS shutdown while waiting lift')


def main(args=None):
    rclpy.init(args=args)
    node = TargetPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
