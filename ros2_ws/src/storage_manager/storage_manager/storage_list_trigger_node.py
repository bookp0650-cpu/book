
#!/usr/bin/env python3

import json
import time
from pathlib import Path

import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)
from std_msgs.msg import Bool, Int32, String


DEFAULT_CONFIG_PATH = (
    "/home/book/pro_book_SAM3/pro_hand_book_python/"
    "Retrieval_integration.yaml"
)


class StorageListTriggerNode(Node):

    STATE_INITIAL_WAIT = "INITIAL_WAIT"
    STATE_WAIT_READY = "WAIT_READY"
    STATE_WAIT_DONE = "WAIT_DONE"
    STATE_ALL_DONE = "ALL_DONE"
    STATE_HALTED = "HALTED"

    # 既存の統合コードで次の試行へ進む結果
    CONTINUE_RESULTS = {
        "storage_completed",
        "recognition_failed",
        "empty_grasp_fail",
        "current_threshold_fail",
    }

    def __init__(self):
        super().__init__("storage_list_trigger_node")

        # ==========================================
        # Parameters
        # ==========================================
        self.declare_parameter(
            "config_path",
            DEFAULT_CONFIG_PATH,
        )

        self.declare_parameter(
            "initial_wait_sec",
            2.0,
        )

        self.config_path = Path(
            self.get_parameter("config_path").value
        ).expanduser().resolve()

        self.initial_wait_sec = float(
            self.get_parameter("initial_wait_sec").value
        )

        # ==========================================
        # YAML / master JSON
        # ==========================================
        with self.config_path.open(
            "r", encoding="utf-8"
        ) as f:
            self.config = yaml.safe_load(f)

        master_path = Path(
            self.config["books"]["master_file"]
        ).expanduser()

        if not master_path.is_absolute():
            master_path = (
                self.config_path.parent / master_path
            )

        self.master_path = master_path.resolve()

        with self.master_path.open(
            "r", encoding="utf-8"
        ) as f:
            self.books = json.load(f)

        if not isinstance(self.books, list):
            raise RuntimeError(
                "Master JSON must be a list."
            )

        self.total_books = len(self.books)

        # ==========================================
        # QoS
        # ==========================================
        retained_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # ==========================================
        # State
        # ==========================================
        self.index = 0
        self.stage = "IDLE"
        self.book_info = {}

        self.success_count = 0
        self.failure_count = 0

        self.system_ready = False
        self.state = self.STATE_INITIAL_WAIT

        self.start_time = time.monotonic()
        self.last_log_time = 0.0

        # ==========================================
        # Publishers
        # ==========================================
        self.book_index_pub = self.create_publisher(
            Int32,
            "/storage_book_index",
            retained_qos,
        )

        self.stage_pub = self.create_publisher(
            String,
            "/storage_stage",
            retained_qos,
        )

        self.book_info_pub = self.create_publisher(
            String,
            "/storage_book_info",
            retained_qos,
        )

        self.navigation_goal_final_pub = (
            self.create_publisher(
                Bool,
                "/navigation_goal_final",
                10,
            )
        )

        # ==========================================
        # Subscribers
        # ==========================================
        self.system_ready_sub = self.create_subscription(
            Bool,
            "/storage_system_ready",
            self.system_ready_callback,
            retained_qos,
        )

        self.stage_update_sub = self.create_subscription(
            String,
            "/storage_stage_update",
            self.stage_update_callback,
            10,
        )

        self.book_info_update_sub = (
            self.create_subscription(
                String,
                "/storage_book_info_update",
                self.book_info_update_callback,
                10,
            )
        )

        self.result_sub = self.create_subscription(
            String,
            "/storage_result",
            self.result_callback,
            10,
        )

        # ==========================================
        # Timer
        # ==========================================
        self.timer = self.create_timer(
            0.1,
            self.timer_callback,
        )

        self.publish_stage("IDLE")
        self.publish_book_info()

        self.get_logger().info(
            "========================================"
        )
        self.get_logger().info(
            "StorageListTriggerNode started"
        )
        self.get_logger().info(
            f"Config YAML: {self.config_path}"
        )
        self.get_logger().info(
            f"Master JSON: {self.master_path}"
        )
        self.get_logger().info(
            f"Total trials: {self.total_books}"
        )
        self.get_logger().info(
            "========================================"
        )

    # ==============================================
    # Publish helpers
    # ==============================================
    def publish_book_index(self):
        msg = Int32()
        msg.data = self.index
        self.book_index_pub.publish(msg)

        self.get_logger().info(
            f"[INDEX] {self.index} "
            f"({self.index + 1}/{self.total_books})"
        )

    def publish_stage(self, stage):
        self.stage = str(stage)

        msg = String()
        msg.data = self.stage
        self.stage_pub.publish(msg)

        self.get_logger().info(
            f"[STAGE] index={self.index}: {self.stage}"
        )

    def publish_book_info(self):
        msg = String()
        msg.data = json.dumps(
            self.book_info,
            ensure_ascii=False,
        )
        self.book_info_pub.publish(msg)

    # ==============================================
    # JSON validation
    # ==============================================
    def parse_current_message(self, msg):
        try:
            data = json.loads(msg.data)

            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")

            if type(data.get("book_index")) is not int:
                raise ValueError("Invalid book_index")

        except (ValueError, TypeError) as exc:
            self.get_logger().warn(
                f"[INVALID MESSAGE] {exc}"
            )
            return None

        if self.state != self.STATE_WAIT_DONE:
            return None

        if data["book_index"] != self.index:
            self.get_logger().warn(
                "[INDEX MISMATCH] "
                f"received={data['book_index']}, "
                f"expected={self.index}"
            )
            return None

        return data

    # ==============================================
    # READY callback
    # ==============================================
    def system_ready_callback(self, msg):

        if self.state != self.STATE_WAIT_READY:
            return

        self.system_ready = bool(msg.data)

        self.get_logger().info(
            f"[READY] {self.system_ready}"
        )

    # ==============================================
    # Stage callback
    # ==============================================
    def stage_update_callback(self, msg):

        data = self.parse_current_message(msg)

        if data is None:
            return

        stage = data.get("stage")

        if not isinstance(stage, str) or not stage.strip():
            return

        if stage != self.stage:
            self.publish_stage(stage)

    # ==============================================
    # Book information callback
    # ==============================================
    def book_info_update_callback(self, msg):

        data = self.parse_current_message(msg)

        if data is None:
            return

        self.book_info = dict(data)
        self.publish_book_info()

        self.get_logger().info(
            "[BOOK INFO]\n"
            + json.dumps(
                self.book_info,
                ensure_ascii=False,
                indent=2,
            )
        )

    # ==============================================
    # Prepare next trial
    # ==============================================
    def prepare_next_trial(self):

        self.system_ready = False

        if self.index >= self.total_books:
            self.state = self.STATE_ALL_DONE
            self.print_summary()
            return

        self.state = self.STATE_WAIT_READY

        self.book_info = {
            "book_index": self.index,
        }

        self.publish_book_info()
        self.publish_stage("IDLE")
        self.publish_book_index()

        self.last_log_time = 0.0

        self.get_logger().info(
            "[WAIT] Waiting for storage system READY"
        )

    # ==============================================
    # Result callback
    # ==============================================
    def result_callback(self, msg):

        data = self.parse_current_message(msg)

        if data is None:
            return

        result = data.get("result")

        self.get_logger().info(
            "========================================"
        )
        self.get_logger().info(
            "[RESULT]\n"
            + json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
            )
        )

        # 想定外の異常・中断時は次の試行へ進まない
        if (
            not isinstance(result, str)
            or result not in self.CONTINUE_RESULTS
        ):
            self.system_ready = False
            self.state = self.STATE_HALTED

            self.get_logger().error(
                f"[HALTED] result={result!r}, "
                f"last_stage={self.stage}"
            )
            return

        if result == "storage_completed":
            self.success_count += 1
            self.publish_stage("BOOK_DONE")
        else:
            self.failure_count += 1

            self.get_logger().warn(
                f"[FAILED] last_stage={self.stage}"
            )

            self.publish_stage("BOOK_FAILED")

        self.get_logger().info(
            f"[PROGRESS] "
            f"{self.index + 1}/{self.total_books}, "
            f"success={self.success_count}, "
            f"failure={self.failure_count}"
        )

        self.index += 1

        self.prepare_next_trial()

    # ==============================================
    # Summary
    # ==============================================
    def print_summary(self):

        completed = (
            self.success_count + self.failure_count
        )

        success_rate = (
            100.0 * self.success_count / completed
            if completed > 0 else 0.0
        )

        self.get_logger().info(
            "========================================"
        )
        self.get_logger().info(
            "All storage trials finished."
        )
        self.get_logger().info(
            f"Total trials : {self.total_books}"
        )
        self.get_logger().info(
            f"Success      : {self.success_count}"
        )
        self.get_logger().info(
            f"Failure      : {self.failure_count}"
        )
        self.get_logger().info(
            f"Success rate : {success_rate:.1f}%"
        )
        self.get_logger().info(
            "========================================"
        )

    # ==============================================
    # Periodic log
    # ==============================================
    def log_wait(self, message):

        now = time.monotonic()

        if now - self.last_log_time >= 2.0:
            self.get_logger().info(message)
            self.last_log_time = now

    # ==============================================
    # Main state machine
    # ==============================================
    def timer_callback(self):

        now = time.monotonic()

        if self.state == self.STATE_INITIAL_WAIT:

            if (
                now - self.start_time
                < self.initial_wait_sec
            ):
                return

            self.prepare_next_trial()
            return

        if self.state == self.STATE_WAIT_READY:

            if not self.system_ready:
                self.log_wait(
                    "Waiting for "
                    "/storage_system_ready = True"
                )
                return

            count = (
                self.navigation_goal_final_pub
                .get_subscription_count()
            )

            if count <= 0:
                self.log_wait(
                    "Waiting for subscriber: "
                    "/navigation_goal_final"
                )
                return

            # READYを消費する
            self.system_ready = False

            # 先に状態を変更してから開始指令を送信
            self.state = self.STATE_WAIT_DONE
            self.last_log_time = 0.0

            msg = Bool()
            msg.data = True

            self.navigation_goal_final_pub.publish(msg)

            self.get_logger().info(
                "========================================"
            )
            self.get_logger().info(
                "[START] "
                f"Trial {self.index + 1}/"
                f"{self.total_books}"
            )
            self.get_logger().info(
                "Published /navigation_goal_final=True"
            )
            self.get_logger().info(
                "========================================"
            )

            return

        if self.state == self.STATE_WAIT_DONE:

            self.log_wait(
                f"[WAIT RESULT] "
                f"index={self.index}, "
                f"stage={self.stage}"
            )
            return

        # ALL_DONE / HALTEDでは何も送信しない


def main(args=None):

    rclpy.init(args=args)
    node = None

    try:
        node = StorageListTriggerNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
