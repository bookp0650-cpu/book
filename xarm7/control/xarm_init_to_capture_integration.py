#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import yaml
import threading
import time
from enum import Enum
from pathlib import Path
from typing import List
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from xarm7.control.shelf_id_manager import ShelfIDManager
from xarm7.control.xarm7 import XArm7
from xarm7.control.xarm_monitor import safe_motion
from std_msgs.msg import Float32


# ==========================
# Utility
# ==========================
def deg2rad_list(deg_list: List[float]) -> List[float]:
    return [math.radians(d) for d in deg_list]


# ==========================
# Waypoint State
# ==========================
class WaypointState(Enum):
    IDLE = 0
    PLAYING = 1
    SUCCEEDED = 2
    FAILED = 3


# ==========================
# WaypointPlayer ROS Node
# ==========================
class WaypointPlayerNode(Node):

    def __init__(
        self,
        *,
        node_name: str,
        arm: XArm7,
        yaml_path: str | Path,
        monitor,  
        speed: float = 1.0,
        accel: float = 1.0,
    ):
        super().__init__(node_name)

        self.arm = arm
        self.yaml_path = Path(yaml_path).expanduser()
        self.speed = speed
        self.accel = accel
        self.monitor = monitor
        self._lock = threading.Lock()
        self._state = WaypointState.IDLE
        self._error_msg: str | None = None
        self._capture_ik_applied_dz = None
        self.shelf_manager = ShelfIDManager(self)
        # capture_to_init 用トピック
        self.create_subscription(
            Bool,
            "/navigation_goal_final",
            self.goal_cb,
            10,
        )
        # 上下機構ターゲット
        self.target_pub = self.create_publisher(
            Float32,
            "/target_mm",
            10
        )
        self.get_logger().info(
            "WaypointPlayerNode ready (state=IDLE)"
        )

    # ======================
    # Subscriber callback
    # ======================
    def goal_cb(self, msg: Bool):
        if not msg.data:
            return

        # shelf_id がまだ来てなかったら何もしない
        if not self.shelf_manager.is_received():
            self.get_logger().warn("Shelf ID not received yet")
            return

        side = self.shelf_manager.get_side()    
        height = self.shelf_manager.get_height()
        if side == "right":
            yaml_file = "~/pro_book_SAM3/pro_hand_book_python/ros2_ws/src/xarm7_teaching/config/init_to_capture_v2_integration_right.yaml"
        elif side == "left":
            yaml_file = "~/pro_book_SAM3/pro_hand_book_python/ros2_ws/src/xarm7_teaching/config/init_to_capture_v2_integration_left.yaml"
        else:
            self.get_logger().error("Invalid side")
            return

        self.get_logger().info(f"Playing YAML for side: {side}")
        self.publish_target_mm(height)
        self.play_direct(yaml_file)

    # ======================
    # Worker thread
    # ======================
    def _play_thread(self, final_z_offset_mm: float = 0.0):
        try:
            # --- スレッド開始時に状態を固定 ---
            with self._lock:
                yaml_path = self.yaml_path

            if not yaml_path.exists():
                raise FileNotFoundError(f"YAML not found: {yaml_path}")

            with yaml_path.open("r") as f:
                data = yaml.safe_load(f)

            waypoints = data.get("waypoints", [])

            self.get_logger().info(
                f"Loaded {len(waypoints)} waypoints from {yaml_path}"
            )

            import os

            q_dynamic = None
            dz = None
            ik_kind = None

            # ==========================================
            # コンテナ収納姿勢のZ方向補正
            # 補正量は呼び出し元から受け取る（単位: mm）
            # ==========================================
            container_dz = float(final_z_offset_mm)
            if not math.isfinite(container_dz):
                raise ValueError("Invalid final Z offset")

            container_yaml_names = {
                f"container_offset_{i:.1f}.yaml"
                for i in range(30, 331, 30)
            }

            if abs(container_dz) > 1e-6:
                if yaml_path.name not in container_yaml_names:
                    raise ValueError(
                        f"Z offset not supported for {yaml_path.name}"
                    )

                if not waypoints:
                    raise RuntimeError("Container waypoints are empty")

                from xarm7.control.capture_pose_ik import solve_capture_joints

                # コントローラ異常時は計算・移動しない
                code, err_warn = self.arm.arm.get_err_warn_code()
                if code != 0 or any(err_warn):
                    raise RuntimeError(f"Controller abnormal: {err_warn}")

                t0 = time.perf_counter()
                # YAMLの最終姿勢を基準にZだけ補正する
                # IK失敗時は元の姿勢へフォールバックせず中断
                q_dynamic = list(solve_capture_joints(
                    self.arm.arm,
                    waypoints[-1]["q"],
                    container_dz,
                ))
                if len(q_dynamic) != 7 or not all(
                    math.isfinite(q) for q in q_dynamic
                ):
                    raise RuntimeError("Invalid container IK joint angles")

                code, err_warn = self.arm.arm.get_err_warn_code()
                if code != 0 or any(err_warn):
                    raise RuntimeError(f"Controller abnormal: {err_warn}")

                dz = container_dz
                ik_kind = "CONTAINER"
                self.get_logger().info(
                    f"[CONTAINER IK] {yaml_path.name}: "
                    f"Z offset={dz:+.1f} mm, "
                    f"q={q_dynamic}, "
                    f"time={time.perf_counter()-t0:.3f}s"
                )

            # 出庫の撮影姿勢のみ対象
            if (
                os.environ.get("BOOK_CAPTURE_IK", "1") == "1"
                and self.get_name() == "xarm_init_to_capture"
                and yaml_path.name in (
                    "init_to_capture_v2_integration_right.yaml",
                    "init_to_capture_v2_integration_left.yaml",
                )
                and waypoints
            ):
                side = self.shelf_manager.get_side()
                dz = float(
                    self.shelf_manager.get_tcp_z_offset()
                )

                if not math.isfinite(dz):
                    raise RuntimeError("Invalid TCP Z offset")

                if abs(dz) > 1e-6:
                    try:
                        from xarm7.control.capture_pose_ik import (
                            solve_capture_joints,
                        )

                        t0 = time.perf_counter()

                        q_new = solve_capture_joints(
                            self.arm.arm,
                            waypoints[-1]["q"],
                            dz,
                        )

                        self.get_logger().info(
                            f"[CAPTURE IK] side={side}, "
                            f"dz={dz} mm, "
                            f"q={q_new}, "
                            f"time={time.perf_counter()-t0:.3f}s"
                        )

                        # 棚段ごとのZ補正値を自動適用
                        q_dynamic = q_new
                        ik_kind = "CAPTURE"

                    except Exception as e:
                        self.get_logger().warn(
                            f"[CAPTURE IK FALLBACK] {e}"
                        )

                    # コントローラ異常時は移動しない
                    code, err_warn = (
                        self.arm.arm.get_err_warn_code()
                    )

                    if code != 0 or any(err_warn):
                        raise RuntimeError(
                            f"Controller abnormal: {err_warn}"
                        )

            for wp in waypoints:
                name = wp.get("name", "?")
                dynamic_final = (
                    q_dynamic is not None
                    and wp is waypoints[-1]
                )

                q_rad = deg2rad_list(
                    q_dynamic if dynamic_final else wp["q"]
                )

                wait = True if dynamic_final else wp.get("wait", True)
                sleep_t = wp.get("sleep", 0.0)

                self.get_logger().info(
                    f"Move to {name} (wait={wait}, sleep={sleep_t})"
                )
                
                if dynamic_final:
                    self.get_logger().info(
                        f"[{ik_kind} IK APPLY] {name}, dz={dz}"
                    )

                    motion_ok = []

                    def move_dynamic():
                        # 通常のWaypoint速度で移動
                        ret = self.arm.arm.set_servo_angle(
                            angle=q_rad,
                            speed=self.speed,
                            mvacc=self.accel,
                            is_radian=True,
                            wait=True,
                        )

                        if ret != 0:
                            raise RuntimeError(
                                f"Dynamic waypoint failed: {ret}"
                            )

                        motion_ok.append(True)
                        return ret

                    safe_motion(
                        move_dynamic,
                        self.monitor,
                        f"dynamic_waypoint_{name}",
                    )

                    if not motion_ok:
                        raise RuntimeError(
                            "Dynamic waypoint was not executed"
                        )

                    # 実際の関節角度を確認
                    code, actual = self.arm.arm.get_servo_angle(
                        is_radian=False
                    )

                    if (
                        code != 0
                        or len(actual) != len(q_dynamic)
                        or any(
                            not math.isfinite(a)
                            or abs(a-b) > 1.0
                            for a, b in zip(actual, q_dynamic)
                        )
                    ):
                        raise RuntimeError(
                            "Dynamic waypoint arrival check failed"
                        )

                else:
                    safe_motion(
                        lambda: self.arm.arm.set_servo_angle(
                            angle=q_rad,
                            speed=self.speed,
                            mvacc=self.accel,
                            is_radian=True,
                            wait=wait,
                        ),
                        self.monitor,
                        f"waypoint_{name}"
                    )

                if self.monitor.is_abnormal():
                    with self._lock:
                        self._state = WaypointState.FAILED
                        self._error_msg = "Monitor detected abnormal state"
                    return

                if sleep_t > 0.0:
                    time.sleep(sleep_t)

            with self._lock:
                self._capture_ik_applied_dz = (
                    dz if ik_kind == "CAPTURE" and q_dynamic is not None else None
                )
                self._state = WaypointState.SUCCEEDED

            self.get_logger().info("Waypoint trajectory succeeded")

        except Exception as e:
            with self._lock:
                self._state = WaypointState.FAILED
                self._error_msg = str(e)

            self.get_logger().error(f"Waypoint failed: {e}")

    # ======================
    # External API
    # ======================
    def play_direct(
        self,
        yaml_path: str | Path,
        *,
        final_z_offset_mm: float = 0.0,
    ) -> bool:
        """
        YAML軌道の直呼びトリガ。
        final_z_offset_mm: コンテナ収納用の最終姿勢Z補正量 [mm]
        未指定時は従来通り（コンテナ補正なし）。
        """
        final_z_offset_mm = float(final_z_offset_mm)
        if not math.isfinite(final_z_offset_mm):
            raise ValueError("Invalid final Z offset")

        with self._lock:
            if self._state != WaypointState.IDLE:
                self.get_logger().warn(
                    f"play_direct ignored (state={self._state.name})"
                )
                return False

            self.yaml_path = Path(yaml_path).expanduser()
            self._state = WaypointState.PLAYING
            self._error_msg = None
            self._capture_ik_applied_dz = None

        self.get_logger().info(
            f"Direct play start: {self.yaml_path}"
        )

        threading.Thread(
            target=self._play_thread,
            kwargs={"final_z_offset_mm": final_z_offset_mm},
            daemon=True,
        ).start()
        return True
    
    def publish_target_mm(self, value_mm: float):
        msg = Float32()
        msg.data = float(value_mm)
        self.target_pub.publish(msg)
        self.get_logger().info(f"published /target_mm: {msg.data}")

    def reset(self):
        with self._lock:
            self._state = WaypointState.IDLE
            self._error_msg = None
            self._capture_ik_applied_dz = None
        self.get_logger().info("Waypoint state reset to IDLE")

    def get_applied_capture_offset(self):
        with self._lock:
            return self._capture_ik_applied_dz

    def is_finished(self) -> bool:
        with self._lock:
            return self._state in (
                WaypointState.SUCCEEDED,
                WaypointState.FAILED,
            )

    def is_succeeded(self) -> bool:
        with self._lock:
            return self._state == WaypointState.SUCCEEDED

    def is_failed(self) -> bool:
        with self._lock:
            return self._state == WaypointState.FAILED

    def error_message(self) -> str | None:
        with self._lock:
            return self._error_msg

    # ======================
    # Shutdown
    # ======================
    def destroy_node(self):
        self.get_logger().info("Destroy WaypointPlayerNode")
        super().destroy_node()
