import json
import os
import os

os.environ["BOOK_CAPTURE_ROOT"] = (
    "/home/book/pro_book_SAM3/"
    "pro_hand_book_python/"
    "captures_strage"
)
os.environ["BOOK_OCR_ANGLES"] = "0"
from detection.pro_handbook.sam3_runtime.integration_service_manager import (
    Sam3ServiceSession,
)

from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width_storage import (
    run_capture_and_pca_sam3_refined_sam2_width, container_camera_warmup,
)
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import math
from scipy.spatial.transform import Rotation
from xarm7.control.tracking import (
    ReachingBookTracker, HANDEYE_JSON_PATH, HANDEYE_KEY_FOR_TCP_FROM_CAMERA,
)

REPROJECTION_MAX_X_CORRECTION_MM = 10.0
REPROJECTION_MIN_CORRECTION_MM = 0.10
REPROJECTION_X_AXIS_MIN_ALIGNMENT = 0.90
REPROJECTION_MOVE_VELOCITY_MM_S = 20.0
REPROJECTION_MOVE_ACCELERATION_MM_S2 = 30.0

import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Int32, String
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from xarm7.control.xarm7 import (
    XArm7, INSERT_DZ, LAST_BOOK_EXTRA_Z_MM,
    RETRIEVAL_DX,
    TCP_VEL_1,
    TCP_ACC_1,
)
from xarm7.control.xarm_monitor import XArmMonitor, safe_motion
from xarm7.control.xarm_init_to_capture_integration import WaypointPlayerNode
from xarm7.control.shelf_id_manager import ShelfIDManager
from linear_lift import TargetPublisher
from xarm7.control.robot_base_coordinate import (
    cam_mm_to_robot_mm,
    print_camera_debug_info,
)

from Dynamixel_win_pro_hand_book.dynamixel_worker_client import DynamixelWorkerClient
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from detection.pro_handbook.sam_py_demo.bar_code.book_barcode import (
    identify_book_isbn_at_current_pose,
    BarcodeNotFoundError,
    WaypointPlayer,
    CONFIG_DIR,
)


from storage.storage_cycle_image_merge import (
    store_held_book, IMAGE_MERGE_CAMERA_FPS,
)

# ============================================================
# PATH / CONFIG
# ============================================================
PROJECT_DIR = Path("/home/book/pro_book_SAM3/pro_hand_book_python")
CONFIG_PATH = Path(os.environ.get(
    "BOOK_STORAGE_CONFIG_PATH", str(PROJECT_DIR / "Retrieval_integration.yaml")
)).expanduser().resolve()

INIT_TO_CONTAINER_CAPTURE_YAML = Path(
    "/home/book/pro_book_SAM3/pro_hand_book_python/"
    "ros2_ws/src/xarm7_teaching/config/init_to_container_capture.yaml"
)

STORAGE_CAPTURE_TO_BARCODE_YAML = Path(
    "/home/book/pro_book_SAM3/pro_hand_book_python/"
    "ros2_ws/src/xarm7_teaching/config/strage_capture_to_barcode.yaml"
)

BARCODE_CAPTURE_YAML = Path(
    "/home/book/pro_book_SAM3/pro_hand_book_python/"
    "ros2_ws/src/xarm7_teaching/config/barcode_to_capture.yaml"
)

BARCODE_RIGHT_TO_CAPTURE_YAML = (
        CONFIG_DIR / "rightside_to_capture.yaml"
)

# ユーザー指定のコンテナ撮影姿勢 p7
CONTAINER_CAPTURE_P7_DEG = [
    -71.1,
    -46.7,
    186.4,
    63.1,
    -152.9,
    77.1,
    151.7
]

P7_MOVEJ_VELOCITY = 1.0
P7_MOVEJ_ACCELERATION = 2.0
MAX_RECOGNITION_ATTEMPTS = 3
RECOGNITION_FAILURE_LIFT_DELAY_SEC = 0.0
# 実機コンテナ高さ。実際の指令値は必ずconfigから読む。
EXPECTED_CONTAINER_HEIGHT_MM = 1100.0
CONTAINER_HEIGHT_TOLERANCE_MM = 1.0

# JSONは出庫と同じく上から順に処理する。
# 現在の前半テストは先頭(0番目)から開始。
START_BOOK_INDEX = 0
CONTAINER_PICK_SIDE = "right"
MAX_STORAGE_INSERT_RETRIES = 3

# Container only. Shelf insertion and current thresholds are unchanged.
CONTAINER_INSERT_VELOCITY_MM_S = 40.0
CONTAINER_INSERT_ACCELERATION_MM_S2 = 50.0
CONTAINER_RETRACT_VELOCITY_MM_S = 330.0
CONTAINER_RETRACT_ACCELERATION_MM_S2 = 220.0
CONTAINER_RETRY_PHOTO_DZ_MM = 250.0

# Existing final retreat / interrupted-insertion recovery only.
CONTAINER_RETRY_UP_MM = 150.0
CONTAINER_RETRY_Y_MM = 80.0
# 退避速度・加速度
CONTAINER_RETRY_UP_VELOCITY = 100.0
CONTAINER_RETRY_UP_ACCELERATION = 100.0

# 書架空きスペース認識
SECOND_CAPTURE_DY_MM = -170.0
STORAGE_SPACE_MOVE_VELOCITY = 40.0
STORAGE_SPACE_MOVE_ACCELERATION = 40.0

EMPTY_GRASP_POSITION_MIN = 3200
EMPTY_GRASP_POSITION_MAX = 4000

# ============================================================
# GLOBALS
# ============================================================
arm = None
lift_estop_pub = None
_hand_worker = None
_sam3_service_session = None
_lift_estop_sent = False
_lift_stop_requested = threading.Event()


# ============================================================
# CONFIG
# ============================================================
def load_config(config_path: Path):
    config_path = Path(config_path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)
    return config


def resolve_config_relative_path(config, raw_path):
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = Path(config.get("_config_dir", PROJECT_DIR)) / path
    return path.resolve()


def load_books_master(config):
    master_file = resolve_config_relative_path(
        config,
        config["books"]["master_file"],
    )

    print(f"[MASTER] loaded: {master_file}")

    with master_file.open("r", encoding="utf-8") as f:
        books_master = json.load(f)

    if not isinstance(books_master, list):
        raise RuntimeError("books master JSON must be a list")

    return books_master


# ============================================================
# IAI E-STOP
# ============================================================
def emergency_stop_linear_lift():
    _lift_stop_requested.set()
    global _lift_estop_sent

    if _lift_estop_sent:
        print("[LIFT E-STOP] already sent")
        return True

    pub = globals().get("lift_estop_pub")
    if pub is None:
        print("[LIFT E-STOP] publisher is not initialized")
        return False

    try:
        msg = Bool()
        msg.data = True

        print("[LIFT E-STOP] publishing /emergency_stop=True")

        for _ in range(3):
            pub.publish(msg)
            time.sleep(0.05)

        _lift_estop_sent = True
        print("[LIFT E-STOP] emergency stop command sent")
        return True

    except Exception as e:
        print(f"[LIFT E-STOP] failed: {type(e).__name__}: {e}")
        return False


def release_linear_lift_estop():
    global _lift_estop_sent

    pub = globals().get("lift_estop_pub")
    if pub is None:
        print("[LIFT E-STOP RELEASE] publisher is not initialized")
        return False

    try:
        msg = Bool()
        msg.data = False

        print("\n========================================")
        print("[LIFT E-STOP RELEASE] releasing...")
        print("========================================")

        for _ in range(3):
            pub.publish(msg)
            time.sleep(0.1)

        _lift_estop_sent = False
        _lift_stop_requested.clear()
        print("[LIFT E-STOP RELEASE] /emergency_stop=False sent")
        return True

    except Exception as e:
        print(f"[LIFT E-STOP RELEASE] failed: {type(e).__name__}: {e}")
        return False


# ============================================================
# SYSTEM E-STOP
# ============================================================
def system_emergency_stop(reason: str):
    print("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    print("[SYSTEM E-STOP]")
    print(f"reason: {reason}")
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

    try:
        emergency_stop_linear_lift()
    except Exception as e:
        print(f"[SYSTEM E-STOP] lift stop failed: {e}")

    try:
        current_arm = globals().get("arm")
        if current_arm is not None:
            current_arm.emergency_stop()
    except Exception as e:
        print(f"[SYSTEM E-STOP] xArm stop failed: {e}")


def monitor_emergency_stop(msg):
    print(f"[SYSTEM E-STOP] XArmMonitor detected abnormal: {msg}")
    emergency_stop_linear_lift()


def sigint_handler(sig, frame):
    print("\nCtrl+C detected -> EMERGENCY STOP")
    system_emergency_stop("Ctrl+C")

    service_session = globals().get("_sam3_service_session")
    if service_session is not None:
        try:
            service_session.stop_if_owned()
        except Exception as e:
            print(f"[SAM3] cleanup failed: {e}")

    time.sleep(0.2)
    os._exit(1)


signal.signal(signal.SIGINT, sigint_handler)


# ============================================================
# xArm CHECK
# ============================================================
def assert_xarm_normal(node, where: str):
    state = arm.get_state()
    err, warn = arm.get_err_warn()

    node.get_logger().info(
        f"[XARM CHECK] {where}: state={state}, err={err}, warn={warn}"
    )

    if state in (4, 5) or err != 0:
        raise RuntimeError(
            f"xArm abnormal at {where}: "
            f"state={state}, err={err}, warn={warn}"
        )


# ============================================================
# YAML PLAYER
# MoveJ / MoveL / MoveL Relative
# ============================================================
def _ret_code(ret):
    if isinstance(ret, (list, tuple)):
        return ret[0] if ret else None
    return ret


def _parallel_approach(move_arm, executor, tp, height_mm, deadline):
    """Only the main thread spins ROS and issues the tracked lift request."""
    def check_stop():
        if _lift_stop_requested.is_set() or _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Shelf approach cancelled")

    check_stop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="barcode_arm") as pool:
        try:
            motion = pool.submit(move_arm)
            sent = False
            while True:
                check_stop()
                done = motion.done()
                if done:
                    motion.result()  # propagate a failed waypoint before publishing
                remaining = deadline - time.monotonic()
                if not sent and remaining <= 0:
                    check_stop()
                    if motion.done():
                        motion.result()
                    request_id = tp.publish_tracked_target_mm(height_mm)
                    sent = True
                    print(f"[STORAGE LIFT] target sent {height_mm:.1f} mm, "
                          f"deadline lag={time.monotonic()-deadline:.3f}s", flush=True)
                if sent and done:
                    return request_id
                executor.spin_once(timeout_sec=0.02 if sent else min(0.02, remaining))
        except BaseException:
            # Stop before the executor waits for a blocking MoveJ to return.
            system_emergency_stop("Barcode arm or delayed shelf lift interrupted")
            raise


def play_motion_yaml_safely(node, monitor, yaml_path, *, final_q_deg=None):
    yaml_path = Path(yaml_path).expanduser().resolve()

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data or not isinstance(data.get("waypoints"), list):
        raise RuntimeError(f"waypointsがありません: {yaml_path}")

    waypoints = data["waypoints"]
    if final_q_deg is not None:
        final_q_deg = np.asarray(final_q_deg, dtype=float)
        if final_q_deg.shape != (7,) or not np.all(np.isfinite(final_q_deg)):
            raise RuntimeError("Invalid shelf sweep IK joints")
        if str(waypoints[-1].get("type", "movej")).lower() not in ("movej", "joint", "j"):
            raise RuntimeError("Shelf sweep requires a final MoveJ waypoint")
        # Change only the in-memory final waypoint; leave all earlier motions and YAML unchanged.
        waypoints[-1] = dict(waypoints[-1], q=final_q_deg.tolist())

    node.get_logger().info(
        f"[YAML PLAYER] loaded {len(waypoints)} waypoints: {yaml_path}"
    )

    for index, wp in enumerate(waypoints, start=1):
        if _lift_stop_requested.is_set() or not rclpy.ok():
            raise RuntimeError("Waypoint cancelled by stop request")
        name = str(wp.get("name", "")).strip()
        if not name:
            raise RuntimeError(f"nameがないWaypointがあります: {wp}")

        move_type = str(wp.get("type", "movej")).strip().lower()
        waypoint_wait = bool(wp.get("wait", True))
        sleep_sec = float(wp.get("sleep", 0.0))

        node.get_logger().info(
            f"[YAML PLAYER] {index}/{len(waypoints)} "
            f"name={name}, type={move_type}, wait={waypoint_wait}"
        )

        if move_type in ("movej", "joint", "j"):
            q_deg = wp.get("q")
            if q_deg is None or len(q_deg) != 7:
                raise RuntimeError(
                    f"{name}: MoveJ qは7要素必要です: {q_deg}"
                )

            q_rad = np.radians(
                [float(v) for v in q_deg]
            ).tolist()

            speed = float(wp.get("speed", 0.5))
            accel = float(wp.get("accel", 1.0))

            def _movej():
                ret = arm.arm.set_servo_angle(
                    angle=q_rad,
                    speed=speed,
                    mvacc=accel,
                    is_radian=True,
                    wait=waypoint_wait,
                )

                code = _ret_code(ret)
                if (not waypoint_wait and code != 0) or (isinstance(code, int) and code not in (0, 3)):
                    raise RuntimeError(
                        f"{name}: MoveJ failed ret={ret}"
                    )
                return ret

            safe_motion(
                _movej,
                monitor,
                f"yaml_movej_{name}",
            )

        elif move_type in ("movel", "linear", "l"):
            pose = wp.get("pose")
            if pose is None or len(pose) != 6:
                raise RuntimeError(
                    f"{name}: MoveL poseは6要素必要です: {pose}"
                )

            x, y, z, roll, pitch, yaw = [
                float(v) for v in pose
            ]

            speed = float(wp.get("speed", 50.0))
            accel = float(wp.get("accel", 200.0))

            def _movel():
                ret = arm.arm.set_position(
                    x=x,
                    y=y,
                    z=z,
                    roll=roll,
                    pitch=pitch,
                    yaw=yaw,
                    speed=speed,
                    mvacc=accel,
                    is_radian=False,
                    wait=waypoint_wait,
                )

                code = _ret_code(ret)
                if isinstance(code, int) and code not in (0, 3):
                    raise RuntimeError(
                        f"{name}: MoveL failed ret={ret}"
                    )
                return ret

            safe_motion(
                _movel,
                monitor,
                f"yaml_movel_{name}",
            )

        elif move_type in (
                "movel_relative",
                "movel-relative",
                "move_l_relative",
                "linear_relative",
                "relative",
                "lr",
        ):
            pose = wp.get("pose", wp.get("delta"))
            if pose is None or len(pose) != 6:
                raise RuntimeError(
                    f"{name}: MoveL Relative poseは6要素必要です: {pose}"
                )

            relative_pose = [float(v) for v in pose]
            velocity = float(wp.get("speed", 50.0))
            acceleration = float(wp.get("accel", 200.0))

            # 相対移動は現在地基準なので、既定では必ず同期実行。
            # YAML wait:false を明示した時だけ asynchronous=True。
            safe_motion(
                lambda: arm.moveL_relative(
                    relative_pose,
                    velocity=velocity,
                    acceleration=acceleration,
                    asynchronous=(not waypoint_wait),
                ),
                monitor,
                f"yaml_movel_relative_{name}",
            )

        else:
            raise RuntimeError(
                f"{name}: 不明なmotion typeです: {move_type}"
            )

        # 非同期を指定したWaypoint直後に相対移動を置くと危険なので、
        # 今回の入庫YAMLでは基本 wait:true を推奨。
        assert_xarm_normal(node, f"after yaml waypoint {name}")

        if sleep_sec > 0.0:
            time.sleep(sleep_sec)

    node.get_logger().info("[YAML PLAYER] completed")


# ============================================================
# P7
# ============================================================
def move_to_container_capture_p7(node, monitor):
    q_rad = np.radians(CONTAINER_CAPTURE_P7_DEG).tolist()

    node.get_logger().info("[P7] move to container capture pose")

    def _motion():
        ret = arm.arm.set_servo_angle(
            angle=q_rad,
            speed=P7_MOVEJ_VELOCITY,
            mvacc=P7_MOVEJ_ACCELERATION,
            is_radian=True,
            wait=True,
        )

        if isinstance(ret, (list, tuple)):
            code = ret[0] if ret else None
        else:
            code = ret

        if isinstance(code, int) and code not in (0, 3):
            raise RuntimeError(f"p7 MoveJ failed: ret={ret}")

        return ret

    safe_motion(
        _motion,
        monitor,
        "return_container_capture_p7",
    )

    assert_xarm_normal(node, "after p7 MoveJ")


def return_to_capture_tcp_pose(node, monitor, capture_pose, label):
    node.get_logger().info(f"[RETURN CAPTURE] {label}")

    safe_motion(
        lambda: arm._moveL(
            capture_pose,
            velocity=150,
            acceleration=80,
            asynchronous=False,
        ),
        monitor,
        label,
    )

    assert_xarm_normal(node, f"after {label}")


# ============================================================
# HAND
# ============================================================
def safe_hand_open(hand_worker, book_width):
    try:
        print(f"[HAND] OPEN book_width={book_width:.2f} mm")

        updated_worker = hand_worker.open_until_width(
            float(book_width),
            gravity=False,
        )

        if updated_worker is None:
            raise RuntimeError("open_until_width returned None")

        print("[HAND] OPEN completed")
        return updated_worker

    except Exception as e:
        system_emergency_stop(
            f"Dynamixel OPEN error: {type(e).__name__}: {e}"
        )
        raise


def safe_hand_grasp(hand_worker):
    try:
        print("[HAND] GRASP / CLOSE")
        result = hand_worker.grasp()
        print(f"[HAND] GRASP result: {result}")
        return result

    except Exception as e:
        system_emergency_stop(
            f"Dynamixel GRASP error: {type(e).__name__}: {e}"
        )
        raise


def return_to_capture_with_hand_close(
        node,
        monitor,
        hand_worker,
        capture_pose,
        label,
):
    """
    撮影姿勢へ戻るのと同時にハンドをCLOSEする。
    """

    hand_errors = []

    def _close_hand():
        try:
            safe_hand_grasp(hand_worker)
        except Exception as e:
            hand_errors.append(e)

    print("\n========================================")
    print("[RETRY] return capture + hand CLOSE")
    print("========================================")

    hand_thread = threading.Thread(
        target=_close_hand,
        daemon=True,
    )

    hand_thread.start()

    try:
        return_to_capture_tcp_pose(
            node,
            monitor,
            capture_pose,
            label,
        )
    finally:
        hand_thread.join()

    if hand_errors:
        raise hand_errors[0]

    print("[RETRY] capture pose reached + hand CLOSED")


def raise_for_container_retry(node, monitor, capture_pose, label, *, move_y=True):
    """挿入前への退避完了後、通常リトライ時は+Z/+Yへ同時に直線移動する。"""
    if _lift_estop_sent or not rclpy.ok():
        raise RuntimeError("Container retry retreat cancelled")

    assert_xarm_normal(node, f"before {label}")
    current = np.asarray(
        arm.get_tcp_pose(is_radian=True), dtype=float
    ).reshape(6)
    capture_z = float(capture_pose[2])
    if not np.all(np.isfinite(current)) or not math.isfinite(capture_z):
        raise RuntimeError("Invalid container retry retreat pose")

    up_mm = float(CONTAINER_RETRY_UP_MM)
    y_mm = float(CONTAINER_RETRY_Y_MM) if move_y else 0.0
    if not math.isfinite(up_mm) or up_mm <= 0:
        raise RuntimeError("Invalid container retry upward distance")
    if not math.isfinite(y_mm):
        raise RuntimeError("Invalid container retry Y distance")

    # 挿入前への退避位置からY/Zを同時に指定する。Xと姿勢角は維持。
    final_target = current.copy()
    final_target[1] += y_mm
    final_target[2] += up_mm

    # 撮影高さまでの範囲で上昇量を調整し、復帰を継続する。
    if current[2] > capture_z:
        raise RuntimeError("Current TCP already exceeds capture Z")
    if final_target[2] > capture_z:
        final_target[2] = capture_z
        up_mm = float(final_target[2] - current[2])
        node.get_logger().warn(
            f"[RETRY] upward distance adjusted to {up_mm:.2f} mm"
        )

    def move_and_verify(target, step):
        step_label = f"{label}_{step}"
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError(f"Container retry {step} retreat cancelled")
        assert_xarm_normal(node, f"before {step_label}")
        ret = safe_motion(
            lambda: arm._moveL(
                target.tolist(),
                velocity=CONTAINER_RETRY_UP_VELOCITY,
                acceleration=CONTAINER_RETRY_UP_ACCELERATION,
                asynchronous=False,
            ),
            monitor,
            step_label,
        )
        if ret is not None and _ret_code(ret) != 0:
            raise RuntimeError(f"Container retry {step} retreat failed: {ret}")
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError(f"Container retry {step} retreat interrupted")
        assert_xarm_normal(node, f"after {step_label}")

        actual = np.asarray(
            arm.get_tcp_pose(is_radian=True), dtype=float
        ).reshape(6)
        if (not np.all(np.isfinite(actual))
                or np.linalg.norm(actual[:3] - target[:3]) > 1.5
                or np.max(np.abs(np.rad2deg(np.arctan2(
                    np.sin(actual[3:] - target[3:]),
                    np.cos(actual[3:] - target[3:]))))) > 1.0):
            raise RuntimeError(f"Container retry {step} retreat target not reached")
        return actual

    # P7経由の復帰ではZのみを使用。
    step = "yz" if y_mm != 0.0 else "z"
    node.get_logger().info(
        f"[RETRY MOVE LINEAR] X={current[0]:.2f}, "
        f"Y={current[1]:.2f} -> {final_target[1]:.2f} mm, "
        f"Z={current[2]:.2f} -> {final_target[2]:.2f} mm "
        f"(dY={y_mm:+.2f} mm, dZ={up_mm:+.2f} mm)"
    )
    actual = move_and_verify(final_target, step)

    node.get_logger().info("[RETRY RETREAT] target reached")
    return actual.tolist()


# ============================================================
# RECOGNITION
# ============================================================
class ContainerRecognitionError(RuntimeError):
    """Container title recognition exhausted its existing retry limit."""


def organize_container_capture(shot_dir):
    """Group a newly generated container recognition's files below its own folder."""
    shot_dir = Path(shot_dir)
    destination = shot_dir / "container_from_retrieval"
    if destination.exists():
        raise FileExistsError(f"Container capture folder already exists: {destination}")

    # Snapshot only the recognition outputs before creating the child folder.
    # Barcode and shelf storage will continue to use the original shot_dir.
    entries = list(shot_dir.iterdir())
    if any(item.name == "book_barcode" or item.name.startswith("shelf_storage_")
           for item in entries):
        raise RuntimeError(f"Expected a new container recognition folder: {shot_dir}")
    destination.mkdir()
    moved = []
    try:
        for item in entries:
            target = destination / item.name
            item.rename(target)
            moved.append((item, target))
    except BaseException:
        for original, target in reversed(moved):
            target.rename(original)
        destination.rmdir()
        raise
    print(f"[CONTAINER CAPTURE] recognition outputs: {destination}")
    return destination


def retry_photo_tcp(monitor, expected):
    verify_container_idle(monitor)
    if arm.arm.mode != 0:
        raise RuntimeError("Position mode required for container retry")
    actual = checked_pose(arm.get_tcp_pose(is_radian=True)).copy()
    require_pose(actual, expected)
    return actual


def lift_for_retry_photo(node, monitor, pre):
    """Robot-base +Z from this attempt's measured pre-insertion position."""
    start = retry_photo_tcp(monitor, pre)
    dz = float(CONTAINER_RETRY_PHOTO_DZ_MM)
    if not 0 < dz <= 250.0:
        raise ValueError("Invalid container retry photo rise")
    target = start.copy()
    target[2] += dz
    api = arm.arm
    # Pointwise reachability only. Cannot detect external obstacles.
    for distance in np.linspace(0., dz, math.ceil(dz/50.) + 1)[1:]:
        verify_container_idle(monitor)
        point = start.copy()
        point[2] += distance
        code, limited = api.is_tcp_limit(point.tolist(), is_radian=True)
        if code != 0 or limited is None or limited:
            raise RuntimeError(f"Retry TCP limit query failed or limited at +{distance} mm")
        code, q = api.get_inverse_kinematics(point.tolist(), input_is_radian=True,
                                             return_is_radian=True)
        q = np.asarray(q, dtype=float)
        if code != 0 or q.shape != (7,) or not np.isfinite(q).all():
            raise RuntimeError(f"Retry Z IK unavailable at +{distance} mm")
        code, limited = api.is_joint_limit(q.tolist(), is_radian=True)
        if code != 0 or limited is None or limited:
            raise RuntimeError(f"Retry joint limits invalid at +{distance} mm")
    retry_photo_tcp(monitor, start)
    print(f"[RETRY PHOTO] base Z {start[2]:.2f} -> {target[2]:.2f} mm "
          f"(+{dz:.1f} mm), XY/RPY unchanged", flush=True)
    ret = safe_motion(
        lambda: arm._moveL(target.tolist(), velocity=CONTAINER_RETRY_UP_VELOCITY,
                           acceleration=CONTAINER_RETRY_UP_ACCELERATION, asynchronous=False),
        monitor, "container_retry_z_photo")
    if _ret_code(ret) != 0:
        raise RuntimeError(f"Retry Z lift failed: {ret}")
    return retry_photo_tcp(monitor, target)


def retry_home_p7(node, monitor, p7):
    verify_container_idle(monitor)
    return_to_capture_tcp_pose(node, monitor, p7, "storage_retry_return_capture")
    retry_photo_tcp(monitor, p7)
    move_to_container_capture_p7(node, monitor)
    verify_container_p7(monitor)


def retry_last_book(shot_dir, was_last):
    # P7's fixed pixel bounds are not valid in the raised view.
    info = json.loads((Path(shot_dir) / "mask_refinement_result.json").read_text(encoding="utf-8"))
    count = info.get("sam3_book_candidate_count")
    if (info.get("selection_mode") != "rightmost" or type(count) is not int or count < 1
            or (was_last and count != 1)):
        raise ContainerRecognitionError("Uncertain retry view / last-book classification")
    return bool(was_last)


def recognize_container_book(node, warm_camera=None):
    last_exception = None

    for attempt in range(1, MAX_RECOGNITION_ATTEMPTS + 1):
        node.get_logger().info(
            f"[RECOGNITION] attempt={attempt}/{MAX_RECOGNITION_ATTEMPTS}, "
            "selection=rightmost"
        )

        try:
            raw_roll, p_xmax, book_width, shot_dir = (
                run_capture_and_pca_sam3_refined_sam2_width(
                    query=None,
                    sam_device="gpu",
                    target_height_m=0.1,
                    depth_processing_mode="measured_only",
                    selection_mode="rightmost",
                    warm_camera=warm_camera if attempt == 1 else None,
                )
            )

            if p_xmax is None:
                raise RuntimeError("Recognition failed: p_xmax is None")

            p_xmax = np.asarray(p_xmax, dtype=np.float64).reshape(3)
            book_width = float(book_width)
            shot_dir = Path(shot_dir)
            organize_container_capture(shot_dir)
            print("[STORAGE LOG DIR] " + json.dumps(str(shot_dir.resolve())), flush=True)

            print("\n========== CONTAINER RECOGNITION ==========")
            print(f"raw roll [deg] : {np.degrees(raw_roll):.2f}")
            print(f"p_xmax [m]     : {p_xmax.tolist()}")
            print(f"book_width mm  : {book_width:.2f}")
            print(f"shot_dir       : {shot_dir}")
            print("===========================================\n")

            return float(raw_roll), p_xmax, book_width, shot_dir

        except Exception as e:
            last_exception = e
            node.get_logger().error(
                f"[RECOGNITION] failed {attempt}/{MAX_RECOGNITION_ATTEMPTS}: "
                f"{type(e).__name__}: {e}"
            )
            traceback.print_exc()

            if attempt < MAX_RECOGNITION_ATTEMPTS:
                time.sleep(1.0)

    raise ContainerRecognitionError(
        f"Container recognition failed {MAX_RECOGNITION_ATTEMPTS} times: "
        f"{last_exception}"
    ) from last_exception


def adjust_roll_like_retrieval(raw_roll):
    roll_deg = float(np.degrees(raw_roll))

    if roll_deg > 90.0:
        adjusted = -(raw_roll - np.radians(90.0))
    elif roll_deg < -90.0:
        adjusted = -(raw_roll + np.radians(90.0))
    else:
        adjusted = 0.0

    print(
        f"[ROLL] raw={roll_deg:.2f} deg, "
        f"adjusted={np.degrees(adjusted):.2f} deg"
    )

    return float(adjusted)


# ============================================================
# RETRIEVE AFTER GRASP
# ============================================================
def retrieve_book_from_container(node, monitor, side):
    current_pose = [
        float(v)
        for v in arm.get_tcp_pose(is_radian=True)
    ]

    target_pose = list(current_pose)

    if side == "right":
        target_pose[0] -= RETRIEVAL_DX
    elif side == "left":
        target_pose[0] += RETRIEVAL_DX
    else:
        raise RuntimeError(f"invalid side: {side}")

    node.get_logger().info(
        f"[CONTAINER RETRIEVE] X={current_pose[0]:.2f} "
        f"-> {target_pose[0]:.2f} mm"
    )

    safe_motion(
        lambda: arm._moveL(
            target_pose,
            velocity=TCP_VEL_1,
            acceleration=TCP_ACC_1,
            asynchronous=False,
        ),
        monitor,
        "container_retrieving_book",
    )

    assert_xarm_normal(node, "after container retrieving")


# ============================================================
# WAYPOINT WAIT
# ============================================================
def wait_waypoint_finished(node, executor, waypoint_node):
    while rclpy.ok() and not waypoint_node.is_finished():
        executor.spin_once(timeout_sec=0.1)

    if not rclpy.ok():
        raise RuntimeError("ROS shutdown while waiting waypoint")

    if waypoint_node.is_failed():
        raise RuntimeError(
            "Waypoint failed: "
            f"{waypoint_node.error_message()}"
        )

    node.get_logger().info(
        "[WAYPOINT] init_to_container_capture completed"
    )


# ============================================================
# INPUT
# ============================================================
def wait_user_action():
    print("\n========================================")
    print(" ハンドOPEN完了")
    print("")
    print(" Enter  : 挿入 -> 把持 -> p7撮影姿勢へ戻る")
    print(" Ctrl+D : 挿入せず p7撮影姿勢へ戻る -> ハンドCLOSE")
    print(" Ctrl+C : 全系非常停止")
    print("========================================\n")

    while True:
        try:
            value = input("操作を選択してください: ")
        except EOFError:
            print("\n[INPUT] Ctrl+D detected")
            return "ctrl_d"

        if value.strip() == "":
            print("[INPUT] Enter detected")
            return "enter"

        print("Enter または Ctrl+D を使用してください。")


def _plan_tcp_reprojection_x_correction(measurement, roll_deg, tcp_pose):
    """Derive signed robot-base X correction from TCP/book reprojection.

    Display image is rotated 180deg, hence display +u means camera -X.
    A positive (TCP-display-u minus book-display-u) error requires moving the
    TCP in camera +X. We map that camera axis to robot base X using the same
    handeye convention as robot_base_coordinate.py.

    Requested magnitude is signed perpendicular gap / cos(book roll); the
    handeye-derived camera-X X sign determines the robot X direction.
    """
    if measurement.get('measurement_type') != 'tcp_reprojection_to_tracked_book_parallel_gap':
        raise RuntimeError('Reprojection measurement type mismatch; correction cancelled')
    tcp = measurement.get('tcp_projection') or {}
    if not tcp.get('valid'):
        raise RuntimeError('TCP reprojection invalid; correction cancelled')
    signed_gap = float(measurement['signed_mean_perpendicular_distance_mm'])
    if not math.isfinite(signed_gap):
        raise RuntimeError('Nonfinite signed reprojection error')
    cos_roll = math.cos(math.radians(float(roll_deg)))
    if not math.isfinite(cos_roll) or abs(cos_roll) < 0.5:
        raise RuntimeError(f'Book roll={roll_deg:.2f} deg makes cos correction unsafe')
    # The roll argument is the adjusted roll actually passed to reaching.
    # It is NOT the raw PCA angle, which may exceed 90 degrees.
    magnitude_signed_mm = signed_gap / abs(cos_roll)

    pose = np.asarray(tcp_pose, np.float64).reshape(6)
    if not np.all(np.isfinite(pose)):
        raise RuntimeError('TCP pose is invalid')
    data = json.loads(Path(HANDEYE_JSON_PATH).read_text(encoding='utf-8'))
    T_tcp_from_camera = np.asarray(data[HANDEYE_KEY_FOR_TCP_FROM_CAMERA], np.float64)
    if T_tcp_from_camera.shape != (4, 4) or not np.all(np.isfinite(T_tcp_from_camera)):
        raise RuntimeError('Invalid handeye matrix for direction mapping')
    R_base_from_tcp = Rotation.from_euler('xyz', pose[3:], degrees=False).as_matrix()
    camera_x_base = R_base_from_tcp @ T_tcp_from_camera[:3, :3] @ np.array([1., 0., 0.])
    x_projection = float(camera_x_base[0])
    if abs(x_projection) < REPROJECTION_X_AXIS_MIN_ALIGNMENT:
        raise RuntimeError(f'Camera +X not aligned with robot X (X component={x_projection:.3f}); correction cancelled')

    # Positive TCP-vs-book display gap -> move TCP in camera +X.
    delta_x_mm = float(magnitude_signed_mm * (1 if x_projection > 0 else -1))
    if abs(delta_x_mm) > REPROJECTION_MAX_X_CORRECTION_MM:
        raise RuntimeError(
            f'Reprojection correction {delta_x_mm:+.2f} mm exceeds {REPROJECTION_MAX_X_CORRECTION_MM:.1f} mm limit')
    return {
        'signed_tcp_to_book_perpendicular_mm': signed_gap,
        'reaching_adjusted_roll_deg': float(roll_deg),
        'cos_reaching_adjusted_roll': cos_roll,
        'signed_div_cos_mm': magnitude_signed_mm,
        'camera_plus_x_in_robot_x': x_projection,
        'delta_robot_x_mm': delta_x_mm,
        'handeye_json': str(HANDEYE_JSON_PATH),
        'source_measurement': 'tcp_reprojection_to_tracked_book_parallel_gap',
        'note': 'Camera-X to robot-X sign comes from handeye/TCP rotation; magnitude uses fixed assumed depth and book-roll cosine.'
    }


# 1280x720、撮影姿勢固定。背表紙の左境界（赤点の座標ではない）
LEFT_MIN, LEFT_MAX = 75, 115


def is_last_book(shot_dir, side, roll):
    from PIL import Image
    root = Path(shot_dir)
    info = json.loads((root / "mask_refinement_result.json").read_text(encoding="utf-8"))
    n = info.get("sam3_book_candidate_count")
    if info.get("selection_mode") != "rightmost" or type(n) is not int or n < 1:
        raise RuntimeError("Missing rightmost candidate count. Check sam3_book_candidate_count in recognition results")
    if n > 1:
        print(f"[CONTAINER] candidates={n} normal tracking")
        return False
    with Image.open(root / "selected_mask_refined.png") as im:
        if im.size != (1280,720):
            raise RuntimeError("Unexpected mask size")
        mask = np.asarray(im.convert("L")) > 0
    rows = mask[270:450]
    rows = rows[rows.any(axis=1)]
    if len(rows) < 135:
        raise RuntimeError("Insufficient central spine mask")
    left = rows.argmax(axis=1)
    width = 1280 - rows[:, ::-1].argmax(axis=1) - left
    x = float(np.median(left))
    w = float(np.median(width))
    print(f"[CONTAINER] candidates=1 left_x={x} width={w}")
    if x > LEFT_MAX:
        return False
    if (x < LEFT_MIN or not 15 <= w <= 80 or np.ptp(np.percentile(left,[10,90])) > 25
            or side != "right" or not np.isfinite(roll) or abs(roll) >= np.pi/2):
        raise RuntimeError("Single left spine uncertain; approach cancelled")
    print("[LAST BOOK] fixed TCP approach")
    return True


def reach_while_opening(node, monitor, hand_worker, book_width, move, label):
    """コンテナ専用。アームはメインスレッド、開動作だけ並列化する。"""
    if not np.isfinite(book_width) or book_width <= 0:
        raise ValueError("Invalid container book width")

    def check():
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Container approach cancelled")

    def open_hand():
        check()
        return safe_hand_open(hand_worker, book_width + 10.0)

    check()
    assert_xarm_normal(node, label)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="container_open") as pool:
        opening = pool.submit(open_hand)

        def guarded_move():
            check()
            if opening.done():
                opening.result()
            ret = move()
            if _ret_code(ret) != 0:
                raise RuntimeError(f"{label}: MoveL failed: {ret}")
            return ret

        try:
            safe_motion(guarded_move, monitor, label)
            check()
            assert_xarm_normal(node, label)
            updated = opening.result()
            check()
            assert_xarm_normal(node, label)
            return updated
        except BaseException:
            opening.cancel()
            raise


def container_reaching(node, monitor, hand_worker, p_robot_mm,
                       adjusted_roll, side, book_width, shot_dir, label, *, retry_fixed=None):
    """Use P7 pixel criteria only on the original P7 image."""
    fixed = is_last_book(shot_dir, side, adjusted_roll) if retry_fixed is None else retry_fixed
    if not fixed:
        result = tracked_container_reaching(
            node, monitor, hand_worker, p_robot_mm, adjusted_roll, side,
            book_width, shot_dir, label)
        return (*result, False)

    def check():
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Last book approach cancelled")
        assert_xarm_normal(node, label)

    if not np.isfinite(book_width) or book_width <= 0:
        raise RuntimeError("Invalid book width")
    check()
    (Path(shot_dir) / "adjusted_roll.json").write_text(json.dumps({
        "mode": "last_book_fixed",
        "adjusted_roll_rad": float(adjusted_roll),
        "adjusted_roll_deg": float(np.degrees(adjusted_roll))
    }, indent=2), encoding="utf-8")
    hand_worker = reach_while_opening(
        node, monitor, hand_worker, book_width,
        lambda: arm.move_to_storage_last_book_container(), label + "_last_book",
    )
    pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
    if not np.isfinite(pose).all():
        raise RuntimeError("Invalid last book TCP")
    return hand_worker, pose.tolist(), "enter", True


def tracked_container_reaching(node, monitor, hand_worker, p_robot_mm,
                               adjusted_roll, side, book_width, shot_dir, label):
    (Path(shot_dir) / "adjusted_roll.json").write_text(
        json.dumps({"adjusted_roll_rad": float(adjusted_roll),
                    "adjusted_roll_deg": float(np.degrees(adjusted_roll))}, indent=2),
        encoding="utf-8",
    )
    tracker = ReachingBookTracker(shot_dir=shot_dir).start()
    tracker_stopped = False
    try:
        hand_worker = reach_while_opening(
            node, monitor, hand_worker, book_width,
            lambda: arm.move_to_storage_target_xyz_and_roll_container(
                p_robot_mm=p_robot_mm, d_roll_rad=adjusted_roll, side=side),
            label,
        )
        result = tracker.measure()
        # 2回目は補正後の現在画像で再計測する。リーチングは繰り返さない。
        initial_x = float(np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float)[0])
        correction_dir = Path(shot_dir) / "tracking" / "reprojection_corrections" / label
        correction_dir.mkdir(parents=True, exist_ok=True)

        for pass_index in (1, 2):
            if _lift_estop_sent or not rclpy.ok():
                raise RuntimeError("Container correction cancelled")
            assert_xarm_normal(node, f"before correction {pass_index}")

            if pass_index == 2:
                # 同じカメラ・光学フローを維持したまま、補正後の新規フレームを取得。
                # stop() の既存の最終計測を2回目として使用する。
                result = tracker.stop()
                if tracker._thread is not None and tracker._thread.is_alive():
                    raise RuntimeError("Tracking worker did not stop")
                tracker_stopped = True
                if result.get("error"):
                    raise RuntimeError(f"Tracking failed: {result['error']}")

            measurement = result.get("reference_measurement") or {}
            if measurement.get("mean_absolute_perpendicular_distance_mm") is None:
                raise RuntimeError(f"Tracking measurement failed: {measurement}")
            pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
            correction = _plan_tcp_reprojection_x_correction(
                measurement, np.degrees(adjusted_roll), pose)
            dx = correction["delta_robot_x_mm"]
            correction["pose_before_mm_rad"] = pose.tolist()
            correction["status"] = "planned"
            correction["pass_index"] = pass_index
            correction["label"] = label
            if abs(float(pose[0] + dx - initial_x)) > REPROJECTION_MAX_X_CORRECTION_MM:
                raise RuntimeError("Cumulative X correction exceeds original safety limit")
            log_path = correction_dir / f"reprojection_x_correction_{pass_index}.json"

            def save():
                log_path.write_text(json.dumps(correction, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

            save()
            print(f"[TRACK MEASURE {pass_index}/2] planned base-X correction: {dx:+.2f} mm")

            if abs(dx) >= REPROJECTION_MIN_CORRECTION_MM:
                target = pose.copy()
                target[0] += dx
                try:
                    safe_motion(lambda: arm._moveL(
                        target.tolist(), velocity=REPROJECTION_MOVE_VELOCITY_MM_S,
                        acceleration=REPROJECTION_MOVE_ACCELERATION_MM_S2,
                        asynchronous=False), monitor, "tcp_reprojection_x_correction")
                    assert_xarm_normal(node, "after X correction")
                    actual = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
                    correction["pose_after_mm_rad"] = actual.tolist()
                    correction["actual_delta_robot_x_mm"] = float(actual[0] - pose[0])
                    if not np.all(np.isfinite(actual)) or np.linalg.norm(actual[:3] - target[:3]) > 1.5:
                        raise RuntimeError("X correction target mismatch")
                    correction["status"] = "completed"
                    pose = actual
                except Exception as exc:
                    correction["status"] = "failed"
                    correction["error"] = str(exc)
                    raise
                finally:
                    save()
            else:
                correction["status"] = "skipped_below_threshold"
                save()
    finally:
        if not tracker_stopped:
            tracker.stop()
    # 従来のログ名には最後の補正結果を保存する。
    legacy_log = Path(shot_dir) / "tracking" / "reprojection_x_correction.json"
    legacy_log.parent.mkdir(parents=True, exist_ok=True)
    legacy_log.write_text(json.dumps(correction, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print("[REPROJECTION CORRECTION] X correction complete; confirm insertion")

    ######################input外したいときは直後コメントアウト外す###################################
    # return hand_worker, pose.tolist(), wait_user_action()
    ######################input外したいとき以下コメントアウトする###################################
    if _lift_estop_sent or not rclpy.ok():
        raise RuntimeError("Container insertion cancelled")

    assert_xarm_normal(node, "before automatic container insertion")

    if correction["status"] not in (
            "completed", "skipped_below_threshold"
    ):
        raise RuntimeError("X correction not completed")

    print("[REPROJECTION CORRECTION] X correction complete; automatic insertion")
    return hand_worker, pose.tolist(), "enter"


##################################################################################################


class FrozenTcpArm:
    """
    cam_mm_to_robot_mm() に、
    現在TCPではなく保存済みTCPを使わせるためのラッパー。
    """

    def __init__(self, arm, tcp_pose):
        self._arm = arm
        self._tcp_pose = np.asarray(
            tcp_pose,
            dtype=np.float64,
        ).reshape(6).copy()

    def get_tcp_pose(self, is_radian=True):
        pose = self._tcp_pose.copy()

        if not is_radian:
            pose[3:6] = np.degrees(
                pose[3:6]
            )

        return pose.tolist()

    def __getattr__(self, name):
        return getattr(
            self._arm,
            name,
        )


def solve_storage_capture_yz(api, taught_q_deg, sweep_mm, dz_mm):
    """Read-only FK-based local IK: final Y and Z in robot base coordinates.

    The continuation steps are numerical only, not robot waypoints.
    Endpoint checks do not establish collision clearance of the MoveJ/lift path.
    """
    from scipy.optimize import least_squares
    from storage.sweep_capture_ik import fk_mm_rad, pose_error, assert_pose_close

    q0 = np.asarray(taught_q_deg, dtype=float)
    step, dz = float(sweep_mm), float(dz_mm)
    if q0.shape != (7,) or not np.all(np.isfinite(q0)):
        raise ValueError("Invalid taught capture joints")
    if not math.isfinite(step) or not 0 < step <= 80.0 or not math.isfinite(dz):
        raise ValueError("Invalid shelf capture offset")
    taught = fk_mm_rad(api, q0)
    center = taught.copy()
    center[2] += dz
    goal = center.copy()
    goal[1] -= step
    delta = goal[:3] - taught[:3]
    n = int(math.ceil(np.linalg.norm(delta) / 20.0))
    q = q0.copy()
    for i in range(1, n + 1):
        target = taught.copy()
        target[:3] += delta * (i / n)
        seed = q.copy()
        lower = np.maximum(seed - 15.0, q0 - 30.0)
        upper = np.minimum(seed + 15.0, q0 + 30.0)

        def residual(candidate):
            dp, dr = pose_error(fk_mm_rad(api, candidate), target)
            return np.r_[dp, dr * 150.0, (candidate - seed) * 0.005]

        sol = least_squares(residual, seed, bounds=(lower, upper),
                            diff_step=1e-4, max_nfev=80, ftol=1e-7, xtol=1e-7)
        q = np.asarray(sol.x, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise RuntimeError("Invalid capture IK result")
        assert_pose_close(fk_mm_rad(api, q), target, f"YZ IK step {i}/{n}",
                          xyz_tol_mm=0.5, rot_tol_deg=0.3)
    assert_pose_close(fk_mm_rad(api, q), goal, "final capture YZ IK",
                      xyz_tol_mm=0.5, rot_tol_deg=0.3)
    if hasattr(api, "is_joint_limit"):
        code, limited = api.is_joint_limit(q.tolist(), is_radian=False)
        if code == 0 and limited:
            raise RuntimeError("Capture IK target exceeds joint limit")
        if code != 0:
            print(f"[STORAGE CAPTURE IK] joint-limit query unavailable: code={code}")
    return q, center


def wait_xarm_motion_done(timeout=10.0):
    start_time = time.monotonic()
    moving_detected = False

    while True:
        result = arm.arm.get_is_moving()

        if isinstance(result, bool):
            moving = result

        elif isinstance(result, (tuple, list)) and len(result) >= 2:
            code = int(result[0])

            if code != 0:
                raise RuntimeError(
                    f"get_is_moving failed: {result}"
                )

            moving = bool(result[1])

        else:
            raise RuntimeError(
                f"unexpected get_is_moving result: {result}"
            )

        if moving:
            moving_detected = True

        if moving_detected and not moving:
            return

        elapsed = time.monotonic() - start_time

        # moving=Trueを取り逃した場合
        if elapsed >= 1.0 and not moving_detected and not moving:
            return

        if elapsed >= timeout:
            raise RuntimeError(
                f"xArm motion timeout: {elapsed:.1f} sec"
            )

        time.sleep(0.02)


# ============================================================
# STORAGE MANAGER COMMUNICATION (no robot motion here)
# ============================================================
class StorageManagerLink:
    def __init__(self, node):
        self.node = node
        self.latest_index = None
        retained = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.index_sub = node.create_subscription(
            Int32, "/storage_book_index", self._index_callback, retained,
        )
        self.ready_pub = node.create_publisher(
            Bool, "/storage_system_ready", retained,
        )
        self.stage_pub = node.create_publisher(String, "/storage_stage_update", 10)
        self.info_pub = node.create_publisher(String, "/storage_book_info_update", 10)
        self.result_pub = node.create_publisher(String, "/storage_result", 10)
        self.ready(False)

    def _index_callback(self, msg):
        self.latest_index = int(msg.data)

    def ready(self, value):
        self.ready_pub.publish(Bool(data=bool(value)))

    def wait_index(self, executor, expected):
        self.node.get_logger().info(f"[MANAGER] waiting for index={expected}")
        while rclpy.ok() and not _lift_estop_sent:
            if self.latest_index == expected:
                return self.latest_index
            if self.latest_index is not None and self.latest_index > expected:
                raise RuntimeError("Unexpected storage manager index; restart not supported")
            executor.spin_once(timeout_sec=0.1)
        raise RuntimeError("Storage index wait cancelled")

    @staticmethod
    def _publish_json(pub, data):
        pub.publish(String(data=json.dumps(data, ensure_ascii=False, default=str)))

    def stage(self, index, stage):
        self._publish_json(self.stage_pub, {"book_index": int(index), "stage": stage})

    def book_info(self, index, **fields):
        self._publish_json(self.info_pub, {"book_index": int(index), **fields})

    def result(self, data):
        self._publish_json(self.result_pub, data)
        # Humble may expose wait_for_all_acked depending on the rclpy build.
        # This is only DDS delivery confirmation, not a robot command or recovery.
        wait_ack = getattr(self.result_pub, "wait_for_all_acked", None)
        if wait_ack is not None:
            from rclpy.duration import Duration
            if not wait_ack(Duration(seconds=2.0)):
                self.node.get_logger().warn("[MANAGER] result DDS ACK timeout")


# ============================================================
# SEQUENCE
# ============================================================
def return_to_init_and_lift_home(
        config,
        node,
        executor,
        tp,
        monitor,
        lift_delay_sec=0.0,
        return_side=None,
        check_hand_safety=None,
):
    """Return via shelf capture_to_init, or init.yaml for container recovery."""

    def check_parallel_hand():
        if check_hand_safety is not None:
            try:
                check_hand_safety()
            except BaseException:
                system_emergency_stop("SP_LIN failure during home return")
                raise

    check_parallel_hand()

    if _lift_estop_sent or not rclpy.ok():
        raise RuntimeError("Home return cancelled")

    assert_xarm_normal(node, "before home return")

    home_mm = float(config["linear_lift"]["home_mm"])

    if not math.isfinite(home_mm) or not 0.0 <= home_mm <= EXPECTED_CONTAINER_HEIGHT_MM:
        raise ValueError(f"Invalid linear_lift.home_mm: {home_mm}")

    lift_delay_sec = float(lift_delay_sec)

    if not math.isfinite(lift_delay_sec) or lift_delay_sec < 0.0:
        raise ValueError(f"Invalid lift_delay_sec: {lift_delay_sec}")

    if return_side is None:
        init_path = PROJECT_DIR / "ros2_ws/src/xarm7_teaching/config/init.yaml"
    else:
        if return_side not in ("right", "left"):
            raise ValueError(f"Invalid return_side: {return_side}")
        init_path = resolve_config_relative_path(
            config, config["paths"]["waypoint"]["capture_to_init"][return_side]
        )

    if not init_path.is_file():
        raise FileNotFoundError(init_path)

    # Compare measured joints with the taught p0, not a transient "stopped" flag.
    if not math.isclose(home_mm, 140.0, abs_tol=1e-6):
        raise ValueError(f"Expected linear_lift.home_mm=140.0, got {home_mm}")
    with (PROJECT_DIR / "ros2_ws/src/xarm7_teaching/config/init.yaml").open(encoding="utf-8") as src:
        expected_home_q = np.asarray(yaml.safe_load(src)["waypoints"][-1]["q"], dtype=float)
    if expected_home_q.shape != (7,) or not np.isfinite(expected_home_q).all():
        raise RuntimeError("Invalid init.yaml home joint angles")

    def check_home_safety():
        check_parallel_hand()
        if _lift_stop_requested.is_set() or _lift_estop_sent or not rclpy.ok() or waypoint_node.is_failed():
            raise RuntimeError("Home return interrupted")
        if time.monotonic() >= deadline:
            raise TimeoutError("Home return timed out; next book blocked")
        state = arm.get_state()
        err, _ = arm.get_err_warn()
        if state in (4, 5) or err != 0:
            raise RuntimeError(f"Arm fault during home return: {state=}, {err=}")

    waypoint_node = WaypointPlayerNode(
        node_name="xarm_storage_return_init",
        arm=arm,
        monitor=monitor,
        yaml_path=str(init_path),
        speed=1.8,
        accel=1.8,
    )

    executor.add_node(waypoint_node)

    try:
        node.get_logger().info(f"[HOME RETURN] play {init_path}")

        check_parallel_hand()
        waypoint_node.reset()
        waypoint_node.play_direct(str(init_path))

        # ============================================
        # 上下機構の下降開始を遅らせる
        # 待機中もWaypoint再生を継続する
        # ============================================
        delay_start = time.monotonic()

        node.get_logger().info(
            f"[HOME RETURN] lift delay = {lift_delay_sec:.1f} sec"
        )

        while time.monotonic() - delay_start < lift_delay_sec:
            check_parallel_hand()

            if (
                    _lift_estop_sent
                    or not rclpy.ok()
                    or waypoint_node.is_failed()
            ):
                raise RuntimeError("Home return interrupted during delay")

            executor.spin_once(timeout_sec=0.02)

        # ============================================
        # 上下機構をhomeへ移動
        # ============================================
        if (
                _lift_estop_sent
                or not rclpy.ok()
                or waypoint_node.is_failed()
        ):
            raise RuntimeError("Home return cancelled before lift command")

        check_parallel_hand()
        assert_xarm_normal(node, "before lift home command")

        if _lift_stop_requested.is_set():
            raise RuntimeError("Home return cancelled before lift request")
        home_request_id = tp.publish_tracked_target_mm(home_mm)
        if home_request_id is None:
            raise RuntimeError("Missing lift home request ID")
        executor.spin_once(timeout_sec=0.1)

        node.get_logger().info(
            f"[HOME RETURN] lift home target = {home_mm:.1f} mm"
        )

        # ============================================
        # xArmの初期姿勢復帰完了待ち
        # ============================================
        deadline = time.monotonic() + 60.0

        while rclpy.ok() and not waypoint_node.is_finished():
            check_home_safety()

            if _lift_estop_sent or waypoint_node.is_failed():
                raise RuntimeError("Home return interrupted")

            if time.monotonic() >= deadline:
                raise TimeoutError(f"{init_path.name} return timeout")

            executor.spin_once(timeout_sec=0.1)

        if (
                _lift_estop_sent
                or not rclpy.ok()
                or waypoint_node.is_failed()
        ):
            raise RuntimeError(
                f"{init_path.name} return failed: {waypoint_node.error_message()}"
            )

        check_parallel_hand()
        assert_xarm_normal(node, f"after {init_path.name} return")

        check_home_safety()
        node.get_logger().info("[HOME RETURN] arm trajectory finished; waiting for stable 140 mm")
        actual_mm = float(tp.wait_until_reached(
            executor, home_request_id, check_safety=check_home_safety))
        check_home_safety()
        if not math.isfinite(actual_mm) or abs(actual_mm - home_mm) > 0.5:
            raise RuntimeError(f"Lift not at home: {actual_mm} mm; next book blocked")

        # Ensure the arm is still stopped at p0 after both motions.
        while True:
            check_home_safety()
            code, q = arm.arm.get_servo_angle(is_radian=False)
            q = np.asarray(q, dtype=float)
            if code != 0 or q.shape != (7,) or not np.isfinite(q).all():
                raise RuntimeError("Cannot verify arm home joints")
            max_error = float(np.max(np.abs(q - expected_home_q)))
            if arm.get_state() == 2 and max_error <= 1.0:
                break
            executor.spin_once(timeout_sec=0.05)
        check_home_safety()
        node.get_logger().info(
            f"[HOME RETURN] BOTH VERIFIED: lift={actual_mm:.2f} mm, "
            f"max joint error={max_error:.3f} deg; next book allowed")
    except BaseException:
        system_emergency_stop("Home return not verified; next book blocked")
        raise
    finally:
        executor.remove_node(waypoint_node)
        waypoint_node.destroy_node()


# ============================================================
# Image-merge-only background I/O (no robot commands in workers)
# ============================================================
def _timed_background(label, fn):
    started = time.perf_counter()
    print(f"[PARALLEL] {label} start", flush=True)
    try:
        return fn()
    finally:
        print(f"[PARALLEL] {label} elapsed={time.perf_counter()-started:.3f}s", flush=True)


@contextmanager
def _prepare_shelf_recognition():
    # Warm up only after container tracking has ended and barcode camera is released.
    # One session is handed to the existing storage cycle; no second pipeline.
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    session = RealSensePersistentSession(width=1280, height=720, fps=IMAGE_MERGE_CAMERA_FPS)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="storage_prepare") as pool:
        camera_future = pool.submit(_timed_background, "RealSense warmup", session.start)
        try:
            yield session, camera_future
        except BaseException:
            # Do not wait for background I/O before initiating the existing E-STOP.
            system_emergency_stop("Shelf preparation/storage interrupted")
            raise
        finally:
            # No stop/start race, even if motion or setup fails.
            for future in (camera_future,):
                try:
                    future.result()
                except Exception as exc:
                    print(f"[PARALLEL] preparation worker error: {exc}", flush=True)
            if session.is_started:
                session.stop()


_ocr_warmup_thread = None


def _start_barcode_ocr_warmup():
    """One isolated probe per process. No camera or robot API calls."""
    global _ocr_warmup_thread
    if _ocr_warmup_thread is not None:
        return

    def warmup():
        t0 = time.monotonic()
        try:
            import cv2
            import tempfile
            from detection.pro_handbook.sam_py_demo.ocr_worker_client import run_barcode_ocr_worker
            with tempfile.TemporaryDirectory(prefix="book_ocr_warmup_") as tmp:
                folder = Path(tmp)
                probe = folder / "probe.png"
                image = np.full((540, 960, 3), 255, dtype=np.uint8)
                cv2.putText(image, "OCR WARMUP 012345", (50, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
                if not cv2.imwrite(str(probe), image):
                    raise RuntimeError("Cannot write OCR warmup image")
                # Never feed probe text into ISBN selection or the book master.
                run_barcode_ocr_worker(image_path=probe, target="", out_dir=folder, timeout=15.0)
            print(f"[OCR PRELOAD] probe finished in {time.monotonic()-t0:.3f}s", flush=True)
        except Exception as exc:
            print(f"[OCR PRELOAD] skipped: {type(exc).__name__}: {exc}; normal barcode path retained", flush=True)

    worker = threading.Thread(target=warmup, name="barcode_ocr_preload", daemon=True)
    worker.start()
    _ocr_warmup_thread = worker
    print("[OCR PRELOAD] started after container retract", flush=True)


def _finish_barcode_ocr_warmup():
    # Do not race a pending worker startup with a second OCR request.
    t0 = time.monotonic()
    while _ocr_warmup_thread is not None and _ocr_warmup_thread.is_alive():
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Barcode preparation cancelled")
        if time.monotonic()-t0 > 16.0:
            raise RuntimeError("OCR worker startup still pending; refusing concurrent OCR requests")
        _ocr_warmup_thread.join(timeout=0.05)
    print(f"[OCR PRELOAD] remaining wait={time.monotonic()-t0:.3f}s", flush=True)


def _stop_barcode_ocr():
    global _ocr_warmup_thread
    if _ocr_warmup_thread is None:
        return
    _ocr_warmup_thread.join(timeout=16.0)
    if _ocr_warmup_thread.is_alive():
        raise RuntimeError("OCR preload still active during cleanup")
    from detection.pro_handbook.sam_py_demo.ocr_worker_client import shutdown_ocr_worker
    t0 = time.monotonic()
    if shutdown_ocr_worker() is False:
        raise RuntimeError("OCR worker shutdown failed")
    _ocr_warmup_thread = None
    print(f"[OCR BARCODE] shutdown returned in {time.monotonic()-t0:.3f}s", flush=True)


# 同じ launch セッションの挿入中だけ再開可能。把持後の再実行は禁止。
def resume_path():
    path = os.environ.get("BOOK_INSERT_STATE")
    return Path(path) if path else None


def mark_insert(index, retries, pre, capture, last, height):
    path = resume_path()
    if path is None:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(stage="INSERT", index=index, retries=retries,
                                   job=_job_hash, pre=checked_pose(pre).tolist(),
                                   capture=checked_pose(capture).tolist(), last=bool(last),
                                   dz=INSERT_DZ + (LAST_BOOK_EXTRA_Z_MM if last else 0),
                                   height=float(height)), allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def end_insert():
    path = resume_path()
    if path is not None:
        path.unlink(missing_ok=True)


def read_resume():
    if os.environ.get("BOOK_RESUME_INSERT") != "1":
        return None
    state = json.loads(resume_path().read_text(encoding="utf-8"))
    if (state.get("stage") != "INSERT" or state.get("job") != _job_hash
            or type(state["index"]) is not int or state["index"] < 0
            or type(state["retries"]) is not int
            or not 0 <= state["retries"] < MAX_STORAGE_INSERT_RETRIES):
        raise RuntimeError("No matching insertion checkpoint or retry limit reached")
    return state


def verify_container_idle(monitor=None):
    if (_lift_stop_requested.is_set() or _lift_estop_sent or not rclpy.ok()
            or (monitor is not None and monitor.is_abnormal())):
        raise RuntimeError("Container recovery interrupted")
    state = arm.get_state()
    err, warn = arm.get_err_warn()
    if state != 2 or err != 0 or warn != 0:
        raise RuntimeError(f"Expected idle: state={state}, err={err}, warn={warn}")


def verify_container_p7(monitor=None):
    verify_container_idle(monitor)
    code, q = arm.arm.get_servo_angle(is_radian=False)
    q = np.asarray(q, dtype=float)
    if (code != 0 or q.shape != (7,) or not np.isfinite(q).all()
            or np.max(np.abs(q - CONTAINER_CAPTURE_P7_DEG)) > 1.0):
        raise RuntimeError("P7 not verified. No automatic motion from unknown pose.")


def checked_pose(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError("Invalid TCP pose")
    return pose


def require_pose(actual, expected, tol=1.5):
    actual, expected = checked_pose(actual), checked_pose(expected)
    rot = (Rotation.from_euler("xyz", expected[3:]).inv()
           * Rotation.from_euler("xyz", actual[3:]))
    if np.linalg.norm(actual[:3]-expected[:3]) > tol or np.degrees(rot.magnitude()) > 1:
        raise RuntimeError("TCP outside verified recovery path")


def validate_segment(record, current):
    pre = checked_pose(record["pre"])
    capture = checked_pose(record["capture"])
    cur = checked_pose(current)
    if type(record["last"]) is not bool:
        raise RuntimeError("Invalid insertion variant")
    dz = INSERT_DZ + (LAST_BOOK_EXTRA_Z_MM if record["last"] else 0)
    vector = np.array([dz * (4.0/15.0), 0., -dz])
    if (not math.isfinite(dz) or dz <= 0 or dz != record["dz"]
            or pre[2] + CONTAINER_RETRY_UP_MM > capture[2]):
        raise RuntimeError("Changed insertion geometry or insufficient Z clearance")
    fraction = np.dot(cur[:3]-pre[:3], vector) / np.dot(vector, vector)
    nearest = pre.copy()
    nearest[:3] += np.clip(fraction, 0., 1.) * vector
    require_pose(cur, nearest)
    return pre, capture


def check_lift_readonly(node, executor, record):
    from std_srvs.srv import Trigger
    client = node.create_client(Trigger, "/storage_recovery_lift_position")
    try:
        if not client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError("Missing read-only lift service")
        future = client.call_async(Trigger.Request())
        executor.spin_until_future_complete(future, timeout_sec=2.0)
        if not future.done() or future.cancelled():
            raise RuntimeError("Lift read timeout")
        response = future.result()
        if not response.success:
            raise RuntimeError(f"Lift not ready: {response.message}")
        height = float(response.message)
        if (not np.isfinite([height, record["height"]]).all()
                or abs(height - record["height"]) > CONTAINER_HEIGHT_TOLERANCE_MM
                or abs(height - EXPECTED_CONTAINER_HEIGHT_MM) > CONTAINER_HEIGHT_TOLERANCE_MM):
            raise RuntimeError("Lift height changed")
        return height
    finally:
        node.destroy_client(client)


def confirm_job(link, record):
    if (link.latest_index != record["index"] or link.index_sub.get_publisher_count() != 1
            or read_resume() != record):
        raise RuntimeError("Manager index or checkpoint mismatch")


def authorize_resume(record, link, executor, books):
    import secrets
    index = record["index"]
    if link is None or index >= len(books):
        raise RuntimeError("Missing storage manager or invalid index")
    token = f"RESUME {index} {secrets.token_hex(3)}"
    print(f"[RESUME WAIT] index={index} 停止原因を除去し設備の停止解除を確認。"
          "ハンド開・空、引っ掛かりなし、AMR・コンテナ位置不変、リフト停止、"
          "退避経路と作業域の安全を確認して再開する場合のみ入力: " + token, flush=True)
    with open("/dev/tty", "r", encoding="utf-8") as tty:
        if tty.readline().strip() != token:
            raise RuntimeError("Resume not approved")
    for _ in range(10):
        executor.spin_once(timeout_sec=0.1)
    confirm_job(link, record)
    verify_container_idle()
    validate_segment(record, arm.get_tcp_pose(is_radian=True))


def return_from_interrupted_insert(node, monitor, record, link, executor):
    def check():
        check_lift_readonly(node, executor, record)
        confirm_job(link, record)
        verify_container_idle(monitor)
        if arm.arm.mode != 0:
            raise RuntimeError("Position mode required")
        return checked_pose(arm.get_tcp_pose(is_radian=True))

    def linear(target, label):
        verify_container_idle(monitor)
        ret = safe_motion(lambda: arm._moveL(target.tolist(), velocity=10.0,
                          acceleration=20.0, asynchronous=False), monitor, label)
        if _ret_code(ret) != 0:
            raise RuntimeError(f"Recovery MoveL failed: {label} ret={ret}")
        require_pose(check(), target)

    monitor.confirm_retry_idle()
    cur = check()
    pre, capture = validate_segment(record, cur)
    print("[INSERT RESUME] reverse to measured pre-insert TCP", flush=True)
    if np.linalg.norm(cur[:3]-pre[:3]) > 0.1:
        linear(pre, "resume_reverse_insertion")
    else:
        require_pose(cur, pre)
    high = pre.copy()
    high[2] += CONTAINER_RETRY_UP_MM
    linear(high, "resume_clear_container")
    # The gripper process may initialize hardware. Start only above the container.
    global _hand_worker
    _hand_worker = DynamixelWorkerClient()
    require_pose(check(), high)
    closed = safe_hand_grasp(_hand_worker)
    if (not isinstance(closed, dict) or "position" not in closed
            or not EMPTY_GRASP_POSITION_MIN <= int(closed["position"]) <= EMPTY_GRASP_POSITION_MAX):
        raise RuntimeError("Empty gripper not confirmed after recovery lift")
    require_pose(check(), high)
    linear(capture, "resume_capture_tcp")
    move_to_container_capture_p7(node, monitor)
    require_pose(check(), capture)
    verify_container_p7(monitor)
    print("[INSERT RESUME] verified P7; recapture same index", flush=True)


# TCP payload in kg and mm, from the book-in-hand Studio measurement.
SPACER_INSERT_TCP_LOAD = (3.0, (-250.0, 15.35, 37.12))
BOOK_TCP_LOAD = (2.942, (-126.42, 15.35, 37.12))


class BookPayload:
    def __init__(self, robot, publish):
        self.robot = robot
        self.publish = publish
        self.previous = None

    def read(self):
        raw = self.robot.arm.tcp_load
        mass, xyz = raw
        values = (float(mass), *map(float, xyz))
        if len(values) != 4 or not all(map(math.isfinite, values)) or values[0] <= 0:
            raise RuntimeError(f"Invalid TCP payload report: {raw!r}. Check rich reports and empty-hand setup.")
        return values[0], values[1:]

    def require_idle(self):
        state = self.robot.get_state()
        err, warn = self.robot.get_err_warn()
        if state != 2 or err != 0 or warn != 0:
            raise RuntimeError(f"TCP payload change blocked: {state=}, {err=}, {warn=}")

    def apply(self, target, label):
        self.require_idle()
        mass, xyz = target
        print(f"[TCP LOAD] {label} kg={mass} xyz_mm={xyz}", flush=True)
        code = self.robot.arm.set_tcp_load(mass, list(xyz))
        if code != 0:
            raise RuntimeError(f"set_tcp_load failed: {label}, code={code!r}")
        deadline = time.monotonic() + 2.0
        while True:
            actual = self.read()
            if (abs(actual[0] - mass) <= 0.001 and
                    all(abs(a-b) <= 0.05 for a, b in zip(actual[1], xyz))):
                self.require_idle()
                print(f"[TCP LOAD] {label} verified: {actual}", flush=True)
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(f"TCP payload not confirmed: expected={target}, actual={actual}")
            time.sleep(0.025)

    def grasped(self):
        self.require_idle()
        self.previous = self.read()
        print(f"[TCP LOAD] before grasp switch: {self.previous}", flush=True)
        self.apply(BOOK_TCP_LOAD, "BOOK_HELD")

    def during_open(self, operation, **kwargs):
        # One simultaneous SP_ROT opening and Y/Roll motion. No writes on fault.
        if kwargs["xarm7"] is not self.robot:
            raise RuntimeError("Unexpected xArm for spacer opening")
        angle = float(kwargs["spacer_command_angle_deg"])
        if not math.isfinite(angle) or angle < 0:
            raise RuntimeError("Invalid SP_ROT angle")
        if angle == 0:
            return operation(**kwargs)
        if self.previous is None:
            raise RuntimeError("Book payload has not been initialized")
        try:
            self.apply(SPACER_INSERT_TCP_LOAD, "SP_ROT_OPEN")
            result = operation(**kwargs)
            # Hold the same load through reverse rotation, first insertion
            # and final XZ push. Only confirmed release restores the saved load.
            self.require_idle()
            mass, xyz = SPACER_INSERT_TCP_LOAD
            actual = self.read()
            if (abs(actual[0] - mass) > 0.001 or
                    any(abs(a-b) > 0.05 for a, b in zip(actual[1], xyz))):
                raise RuntimeError(f"Pre-insertion payload mismatch: {actual}")
            print(f"[TCP LOAD] SP_INSERT_HOLD verified: {actual}", flush=True)
            return result
        except BaseException:
            print("[TCP LOAD] SP_ROT interrupted. Verify actual load and TCP payload before resuming.", flush=True)
            raise

    def stage(self, name):
        # storage_cycle_image_merge emits this after confirmed opening, before retreat.
        if name == "STORAGE_INSERT_DONE" and self.previous is not None:
            self.apply(self.previous, "BOOK_RELEASED")
            self.previous = None
        self.publish(name)


def run_sequence(
        config,
        books_master,
        book_index,
        node,
        executor,
        shelf_manager,
        tp,
        monitor,
        hand_worker,
        manager_link=None,
        resume=None,
):
    def publish_stage(stage):
        if manager_link is not None:
            manager_link.stage(book_index, stage)

    # --------------------------------------------------------
    if resume is None:
        # この時点でxArmは必ず初期姿勢
        # --------------------------------------------------------
        assert_xarm_normal(
            node,
            "sequence start at init pose",
        )

        # 今回の入庫開始指令だけを受け付ける。
        navigation_goal_received = False

        def navigation_goal_callback(msg):
            nonlocal navigation_goal_received
            if msg.data:
                navigation_goal_received = True

        navigation_goal_sub = node.create_subscription(
            Bool,
            "/navigation_goal_final",
            navigation_goal_callback,
            10,
        )

        node.get_logger().info(
            "Waiting for /navigation_goal_final ..."
        )

        try:
            if manager_link is not None:
                # Index was received before this subscriber was created.
                # The manager waits for READY and a matched start subscriber.
                manager_link.ready(True)
            while rclpy.ok() and not navigation_goal_received:
                if _lift_estop_sent:
                    raise RuntimeError("Emergency stop detected")
                executor.spin_once(timeout_sec=0.1)

            if not rclpy.ok() or _lift_estop_sent:
                raise RuntimeError("Storage sequence cancelled")
        finally:
            if manager_link is not None:
                manager_link.ready(False)
            node.destroy_subscription(navigation_goal_sub)

        assert_xarm_normal(node, "after navigation_goal_final")
        publish_stage("BOOK_START")
        node.get_logger().info(
            "[START] navigation_goal_final received"
        )

    else:
        verify_container_p7(monitor)
        if manager_link.latest_index != book_index or resume["index"] != book_index:
            raise RuntimeError("Index changed before resume")
        print(f"[RESUME] P7 -> CONTAINER_RECOGNITION index={book_index}")

    # コンテナ取り出し方向は固定。実機の方向に合わせる。
    side = CONTAINER_PICK_SIDE
    shelf_id = None

    # --------------------------------------------------------
    # 対象本は書架ID一致では選ばない。
    #
    # JSONインデックスは試行回数の上限・ログ参照用のみ。
    #   books_master[0]
    #   books_master[1]
    #   books_master[2]
    #   ...
    #
    # 入庫先書架IDはバーコード認識後に解決する。
    # --------------------------------------------------------
    if (
            book_index < 0
            or book_index >= len(books_master)
    ):
        raise RuntimeError(
            "book_index out of range: "
            f"{book_index}, "
            f"book_count={len(books_master)}"
        )

    book = books_master[
        book_index
    ]

    if not isinstance(
            book,
            dict,
    ):
        raise RuntimeError(
            "book JSON entry must be dict: "
            f"index={book_index}"
        )

    book_name = "UNKNOWN"  # identity is unknown until barcode recognition

    json_bookshelf_id = str(
        book.get(
            "bookshelf_ID",
            "",
        )
    ).strip()

    print("")
    print(
        "========================================"
    )
    print(
        "[BOOK ORDER] JSON top-to-bottom"
    )
    print(
        f"[BOOK ORDER] index = "
        f"{book_index}"
    )
    print(
        f"[BOOK ORDER] book = "
        f"{book_index + 1}/"
        f"{len(books_master)}"
    )
    print(
        f"[BOOK ORDER] book_name = "
        f"{book_name!r}"
    )
    print(
        f"[BOOK ORDER] JSON row bookshelf_ID (not destination) = "
        f"{json_bookshelf_id!r}"
    )
    print(
        f"[BOOK ORDER] container pick side = {side!r}"
    )
    print(
        "[BOOK ORDER] "
        "bookshelf_ID equality check = DISABLED"
    )
    print(
        "========================================"
    )

    node.get_logger().info(
        "[BOOK TARGET] "
        f"index={book_index}, "
        f"name={book_name!r}"
    )

    # --------------------------------------------------------
    # まず上下機構をコンテナ高さへ移動開始
    #
    # 値は固定値を指令せず、
    # Retrieval_integration.yaml の
    #   linear_lift.move_to_container
    # を唯一の指令元として使う。
    # --------------------------------------------------------
    publish_stage("CONTAINER_APPROACH")
    lift_target_mm = float(
        config["linear_lift"]["move_to_container"]
    )

    print("")
    print(
        "========================================"
    )
    print(
        "[LIFT] move_to_container command"
    )
    print(
        f"[LIFT] config target = "
        f"{lift_target_mm:.1f} mm"
    )
    print(
        f"[LIFT] expected container height = "
        f"{EXPECTED_CONTAINER_HEIGHT_MM:.1f} mm"
    )
    print(
        "========================================"
    )

    # コンテナ高さ設定ミスを検出したら、
    # 間違った高さへ動かす前に停止する。
    if abs(
            lift_target_mm
            - EXPECTED_CONTAINER_HEIGHT_MM
    ) > CONTAINER_HEIGHT_TOLERANCE_MM:
        raise RuntimeError(
            "linear_lift.move_to_container が"
            "実機コンテナ高さ1100 mmと一致しません: "
            f"config={lift_target_mm:.1f} mm"
        )

    if resume is None:
        container_lift_id = tp.publish_tracked_target_mm(lift_target_mm)
        if container_lift_id is None:
            raise RuntimeError("Missing container lift request ID")
        executor.spin_once(timeout_sec=0.1)
    else:
        verify_container_p7(monitor)

    def recognition_failed_return(exc):
        node.get_logger().error(
            f"[RECOGNITION FAILED] {exc} -> init/home return"
        )

        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError(
                "Recognition recovery cancelled"
            ) from exc

        assert_xarm_normal(
            node,
            "before recognition failure return",
        )

        # p7撮影姿勢の確認
        code, actual_q = arm.arm.get_servo_angle(
            is_radian=False
        )

        actual_q = np.asarray(actual_q, dtype=float)
        expected_q = np.asarray(
            CONTAINER_CAPTURE_P7_DEG,
            dtype=float,
        )

        if (
                code != 0
                or actual_q.shape != (7,)
                or not np.all(np.isfinite(actual_q))
                or np.max(np.abs(actual_q - expected_q)) > 1.0
        ):
            raise RuntimeError(
                "Recognition recovery requires p7 capture pose"
            ) from exc

        # ============================================
        # 初期姿勢へ復帰
        # 上下機構は2秒遅れてhomeへ移動
        # ============================================
        return_to_init_and_lift_home(
            config,
            node,
            executor,
            tp,
            monitor,
            lift_delay_sec=RECOGNITION_FAILURE_LIFT_DELAY_SEC,
        )

        print("[RECOGNITION FAILED] home return completed")

        return {
            "result": "recognition_failed",
            "book_index": book_index,
            "book_name": book_name,
            "json_bookshelf_ID": json_bookshelf_id,
            "shelf_id": shelf_id,
            "recognition_attempts": MAX_RECOGNITION_ATTEMPTS,
            "error": str(exc),
            "init_return_completed": True,
            "lift_home_commanded": True,
        }

    try:
        with container_camera_warmup() as warm_camera:
            try:
                if resume is None:
                    play_motion_yaml_safely(
                        node,
                        monitor,
                        INIT_TO_CONTAINER_CAPTURE_YAML,
                    )
                    assert_xarm_normal(node, "after init_to_container_capture")

                    # YAML最終点がp7でも、ここで指定p7へ確実に合わせる
                    move_to_container_capture_p7(node, monitor)
                else:
                    verify_container_p7(monitor)
                def check_approach():
                    if _lift_stop_requested.is_set() or _lift_estop_sent or not rclpy.ok():
                        raise RuntimeError("Container approach interrupted")
                    state = arm.get_state()
                    err, _ = arm.get_err_warn()
                    if state in (4, 5) or err != 0:
                        raise RuntimeError("Arm fault during container approach")
                if resume is None:
                    height = float(tp.wait_until_reached(executor, container_lift_id, check_safety=check_approach))
                else:
                    height = check_lift_readonly(node, executor, resume)
                check_approach()
                code, angles = arm.arm.get_servo_angle(is_radian=False)
                q = np.asarray(angles, dtype=float)
                if (not math.isfinite(height) or abs(height-lift_target_mm)>CONTAINER_HEIGHT_TOLERANCE_MM
                        or code != 0 or q.shape != (7,) or not np.isfinite(q).all()
                        or np.max(np.abs(q-CONTAINER_CAPTURE_P7_DEG)) > 1.0 or arm.get_state()!=2):
                    raise RuntimeError("Container capture pose or lift height not verified")
                print(f"[P7 CAMERA] pose verified; lift={height:.2f} mm", flush=True)
            except BaseException:
                system_emergency_stop("Container preparation interrupted")
                raise

            # p7のTCPを戻り先として保存
            capture_pose = [
                float(v)
                for v in arm.get_tcp_pose(is_radian=True)
            ]

            print(
                "[CAPTURE POSE] saved TCP: "
                f"X={capture_pose[0]:.2f}, "
                f"Y={capture_pose[1]:.2f}, "
                f"Z={capture_pose[2]:.2f}, "
                f"R={np.degrees(capture_pose[3]):.2f}, "
                f"P={np.degrees(capture_pose[4]):.2f}, "
                f"Yaw={np.degrees(capture_pose[5]):.2f}"
            )

            # --------------------------------------------------------
            # コンテナ内の右端書籍を認識。書籍IDは把持後のISBNで決定。
            node.get_logger().info("[CONTAINER PICK] selection=rightmost; OCR disabled")

            if resume is not None:
                if (manager_link.latest_index != book_index or
                        manager_link.index_sub.get_publisher_count() != 1):
                    raise RuntimeError("Manager index changed at P7")
                verify_container_p7(monitor)
                end_insert()
            publish_stage("CONTAINER_RECOGNITION")
            raw_roll, p_xmax, book_width, shot_dir = recognize_container_book(node, warm_camera)
    except ContainerRecognitionError as exc:
        return recognition_failed_return(exc)

    node.get_logger().info(
        "[CONTAINER PICK] rightmost mask recognized"
    )

    adjusted_roll = adjust_roll_like_retrieval(raw_roll)

    p_max_mm = 1000.0 * p_xmax
    print_camera_debug_info(arm, p_max_mm)

    p_robot_mm = np.asarray(
        cam_mm_to_robot_mm(arm, p_max_mm),
        dtype=np.float64,
    ).reshape(3)

    print(
        "[ROBOT TARGET] "
        f"X={p_robot_mm[0]:.2f} mm, "
        f"Y={p_robot_mm[1]:.2f} mm, "
        f"Z={p_robot_mm[2]:.2f} mm"
    )

    initial_container_target = p_robot_mm.copy()
    retry_x_tolerance = min(10.0, float(book_width) / 2.0)
    publish_stage("CONTAINER_PICK_STARTED")
    hand_worker, reaching_pose, action, last_book = container_reaching(
        node, monitor, hand_worker, p_robot_mm, adjusted_roll, side,
        book_width, Path(shot_dir) / "container_from_retrieval",
        "storage_book_positioning",
    )
    first_reaching_robot_x_mm = float(reaching_pose[0])
    first_recognition_robot_y_mm = float(p_robot_mm[1])

    # --------------------------------------------------------
    # Ctrl+D
    # --------------------------------------------------------
    if action == "ctrl_d":
        node.get_logger().warn(
            "[CTRL+D] insertion SKIP -> return p7 -> hand close"
        )

        # 本正面から保存したp7 TCPへ直線退避
        return_to_capture_tcp_pose(
            node,
            monitor,
            capture_pose,
            "ctrl_d_return_capture_pose",
        )

        # p7関節姿勢へ確実に合わせる
        move_to_container_capture_p7(node, monitor)

        # p7へ戻ってから閉じる
        safe_hand_grasp(hand_worker)

        print("\n========================================")
        print(" Ctrl+D sequence completed")
        print(" p7 capture pose + hand CLOSED")
        print("========================================")

        return {
            "result": "ctrl_d",
            "book_index": book_index,
            "book_name": book_name,
            "json_bookshelf_ID": json_bookshelf_id,
            "shelf_id": shelf_id,
            "book_width": book_width,
            "shot_dir": str(shot_dir),
        }

    # --------------------------------------------------------
    # Enter -> INSERT
    # --------------------------------------------------------
    node.get_logger().info("[ENTER] start insertion")

    storage_retry_count = 0 if resume is None else resume["retries"] + 1

    while True:

        # ====================================================
        # 書籍への挿入
        # ====================================================
        # 挿入直前の実測姿勢を保存する。
        # 電流閾値超過時はこの姿勢へ逆向きに退避させる。
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Container insertion cancelled")
        assert_xarm_normal(node, "before container insertion")
        pre_insert_pose = np.asarray(
            arm.get_tcp_pose(is_radian=True), dtype=float
        ).reshape(6).tolist()
        if not np.all(np.isfinite(pre_insert_pose)):
            raise RuntimeError("Invalid pre-insertion pose")

        print(f"[CONTAINER INSERT] speed={CONTAINER_INSERT_VELOCITY_MM_S} mm/s "
              f"acc={CONTAINER_INSERT_ACCELERATION_MM_S2} mm/s^2", flush=True)
        mark_insert(book_index, storage_retry_count, pre_insert_pose, capture_pose, last_book, height)
        insert_result = (
            arm.moveL_to_storage_insert_z_with_current_monitor(
                last_book=last_book,
                retry_cancelled=lambda: (_lift_stop_requested.is_set() or _lift_estop_sent
                                         or not rclpy.ok() or monitor.is_abnormal()),
                velocity=CONTAINER_INSERT_VELOCITY_MM_S,
                acceleration=CONTAINER_INSERT_ACCELERATION_MM_S2,
                j1_threshold=2.8,
                j2_threshold=8.0,
                j2_drop_threshold=2.0,
                j4_drop_threshold=0.8,
                retry_capture_pose=pre_insert_pose,
                retry_reaching_x_mm=pre_insert_pose[0],
                retry_x_offset_mm=0.0,
                log_dir=Path(shot_dir) / "container_from_retrieval" / "container_insert_currents",
                roll_deg=float(np.degrees(adjusted_roll)),
            )
        )

        end_insert()  # 把持前に必ず失効
        if not isinstance(insert_result, dict):
            raise RuntimeError(
                f"insert_result is not dict: {insert_result}"
            )

        # 挿入・把持の失敗を共通の試行回数で管理する。
        grasp_position = None
        if insert_result.get("ok", False):
            assert_xarm_normal(node, "after container insertion")
            grasp_result = safe_hand_grasp(hand_worker)
            if not isinstance(grasp_result, dict) or "position" not in grasp_result:
                raise RuntimeError(f"Invalid grasp result: {grasp_result!r}")
            grasp_position = int(grasp_result["position"])
            print(f"[GRASP CHECK] position={grasp_position}")
            if not (EMPTY_GRASP_POSITION_MIN <= grasp_position <= EMPTY_GRASP_POSITION_MAX):
                print(f"[GRASP SUCCESS] position={grasp_position}")
                payload = BookPayload(arm, publish_stage)
                payload.grasped()
                break

            failure_reason = "empty_grasp"
            print(f"[EMPTY GRASP] position={grasp_position}")
            # 空把持時はまだ挿入位置にいる。まず挿入前の実測TCPへ
            # 逆経路で退避する。電流超過時の退避済み姿勢とは区別する。
            retry_pose = list(pre_insert_pose)
            if not np.all(np.isfinite(retry_pose)):
                raise RuntimeError("Invalid pre-insertion retreat pose")
            if _lift_estop_sent or not rclpy.ok():
                raise RuntimeError("Empty grasp retreat cancelled")
            assert_xarm_normal(node, "before empty grasp retreat")
            ret = safe_motion(
                lambda: arm._moveL(
                    retry_pose, velocity=80.0, acceleration=40.0,
                    asynchronous=False,
                ),
                monitor,
                "storage_empty_grasp_retreat",
            )
            if ret is not None and _ret_code(ret) != 0:
                raise RuntimeError(f"Empty grasp retreat failed: {ret}")
        elif insert_result.get("reason") == "current_threshold":
            failure_reason = "current_threshold"
            retry_pose = insert_result.get("retry_target_pose")
            if not isinstance(retry_pose, (list, tuple)) or len(retry_pose) != 6:
                raise RuntimeError(f"Invalid retry_target_pose: {retry_pose}")
            retry_pose = [float(v) for v in retry_pose]
            # 低レベル関数の退避先が挿入前の姿勢になっていることも確認する。
            expected_pre = np.asarray(pre_insert_pose, dtype=float)
            reported = np.asarray(retry_pose, dtype=float)
            if (not np.all(np.isfinite(reported))
                    or np.linalg.norm(reported[:3] - expected_pre[:3]) > 1.5
                    or np.max(np.abs(np.rad2deg(np.arctan2(
                        np.sin(reported[3:] - expected_pre[3:]),
                        np.cos(reported[3:] - expected_pre[3:]))))) > 1.0):
                raise RuntimeError("Current-threshold retreat did not target pre-insertion pose")
            node.get_logger().warn(
                f"[STORAGE RETRY] current threshold: {insert_result.get('trigger_joint', 'UNKNOWN')}"
            )
        else:
            raise RuntimeError(f"Container insertion failed: {insert_result}")

        # 挿入前への退避完了を実測で確認する。
        assert_xarm_normal(node, "after container retry retreat")
        actual = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
        expected = np.asarray(retry_pose, dtype=float).reshape(6)
        if (not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected))
                or np.linalg.norm(actual[:3] - expected[:3]) > 1.5
                or np.max(np.abs(np.rad2deg(np.arctan2(
                    np.sin(actual[3:] - expected[3:]),
                    np.cos(actual[3:] - expected[3:]))))) > 1.0):
            raise RuntimeError("Container retry retreat target not reached")

        if failure_reason == "current_threshold":
            monitor.confirm_retry_idle()

        is_last_attempt = storage_retry_count >= MAX_STORAGE_INSERT_RETRIES
        print(
            f"[STORAGE RETRY] reason={failure_reason}, attempt={storage_retry_count + 1}/{MAX_STORAGE_INSERT_RETRIES + 1}")
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Container retry recovery cancelled")

        if is_last_attempt:
            # No more captures. Preserve the original capped retreat and P7 return.
            raise_for_container_retry(node, monitor, capture_pose,
                                      f"storage_{failure_reason}_final_up", move_y=False)
            safe_hand_grasp(hand_worker)
            retry_home_p7(node, monitor, capture_pose)
            # 既存のp7確認付き初期姿勢復帰を再利用する。
            result = recognition_failed_return(
                RuntimeError(f"{failure_reason}: retry limit exceeded")
            )
            result.pop("recognition_attempts", None)
            result.update(
                result=f"{failure_reason}_fail",
                storage_attempts=storage_retry_count + 1,
                storage_retry_count=storage_retry_count,
                grasp_position=grasp_position,
            )
            return result

        storage_retry_count += 1
        photo_target = lift_for_retry_photo(node, monitor, pre_insert_pose)
        closed = safe_hand_grasp(hand_worker)
        if (not isinstance(closed, dict) or "position" not in closed or
                not EMPTY_GRASP_POSITION_MIN <= int(closed["position"]) <= EMPTY_GRASP_POSITION_MAX):
            raise RuntimeError("Retry capture blocked: empty gripper not confirmed")
        time.sleep(0.5)
        photo_tcp = retry_photo_tcp(monitor, photo_target)
        photo_arm = FrozenTcpArm(arm, photo_tcp)
        node.get_logger().info(f"[STORAGE RETRY] recognition retry={storage_retry_count} "
                               f"TCP={photo_tcp.tolist()}")
        publish_stage("CONTAINER_RECOGNITION")
        try:
            raw_roll, p_xmax, book_width, shot_dir = recognize_container_book(node)
            retry_photo_tcp(monitor, photo_tcp)
            retry_fixed = retry_last_book(Path(shot_dir) / "container_from_retrieval", last_book)
            if not np.isfinite(np.r_[raw_roll, p_xmax, book_width]).all() or book_width <= 0 or p_xmax[2] <= 0:
                raise ContainerRecognitionError("Invalid retry recognition")
            adjusted_roll = adjust_roll_like_retrieval(raw_roll)
            p_max_mm = 1000.0 * p_xmax
            print_camera_debug_info(photo_arm, p_max_mm)
            observed = np.asarray(cam_mm_to_robot_mm(photo_arm, p_max_mm), dtype=float).reshape(3)
            # A cropped view may call an adjacent spine the rightmost one.
            if (not np.isfinite(observed).all() or
                    abs(observed[0]-initial_container_target[0]) > retry_x_tolerance or
                    np.linalg.norm(observed[1:]-initial_container_target[1:]) > 20.0):
                raise ContainerRecognitionError(f"Retry target changed: {observed} vs {initial_container_target}")
            p_robot_mm = observed
        except ContainerRecognitionError as exc:
            retry_photo_tcp(monitor, photo_tcp)
            retry_home_p7(node, monitor, capture_pose)
            return recognition_failed_return(exc)
        retry_photo_tcp(monitor, photo_tcp)

        print(
            "[RETRY ROBOT TARGET] "
            f"X={p_robot_mm[0]:.2f} mm, "
            f"Y={p_robot_mm[1]:.2f} mm, "
            f"Z={p_robot_mm[2]:.2f} mm"
        )

        publish_stage("CONTAINER_PICK_STARTED")
        hand_worker, reaching_pose, retry_action, last_book = container_reaching(
            node, monitor, hand_worker, p_robot_mm, adjusted_roll, side,
            book_width, Path(shot_dir) / "container_from_retrieval",
            f"storage_retry_positioning_{storage_retry_count}", retry_fixed=retry_fixed,
        )
        first_reaching_robot_x_mm = float(reaching_pose[0])
        first_recognition_robot_y_mm = float(p_robot_mm[1])

        # ----------------------------------------------------
        # Ctrl+D
        # 再挿入をやめてp7へ戻る
        # ----------------------------------------------------
        if retry_action == "ctrl_d":
            node.get_logger().warn(
                "[STORAGE RETRY] "
                "Ctrl+D -> retry insertion cancelled"
            )

            return_to_capture_tcp_pose(
                node,
                monitor,
                capture_pose,
                "retry_ctrl_d_return_capture",
            )

            move_to_container_capture_p7(
                node,
                monitor,
            )

            # p7でハンドCLOSE
            safe_hand_grasp(
                hand_worker
            )

            print("\n========================================")
            print(" STORAGE RETRY cancelled")
            print(" p7 capture pose + hand CLOSED")
            print("========================================")

            return {
                "result": "ctrl_d_retry",
                "book_index": book_index,
                "book_name": book_name,
                "json_bookshelf_ID": json_bookshelf_id,
                "shelf_id": shelf_id,
                "book_width": book_width,
                "shot_dir": str(shot_dir),
                "storage_retry_count": storage_retry_count,
            }

        # ----------------------------------------------------
        # Enter
        #
        # while先頭へ戻って再挿入
        # ----------------------------------------------------
        node.get_logger().info(
            f"[STORAGE RETRY] "
            f"Enter -> retry insertion "
            f"{storage_retry_count}"
        )

        continue

    assert_xarm_normal(
        node,
        "after container insertion",
    )

    # 斜め引き抜き。移動量は xarm7.py 側の計算を使用する。
    print(f"[CONTAINER RETRACT] speed={CONTAINER_RETRACT_VELOCITY_MM_S} mm/s "
          f"acc={CONTAINER_RETRACT_ACCELERATION_MM_S2} mm/s^2", flush=True)
    safe_motion(
        lambda: arm.moveL_to_storage_retract_z(
            velocity=CONTAINER_RETRACT_VELOCITY_MM_S,
            acceleration=CONTAINER_RETRACT_ACCELERATION_MM_S2,
            asynchronous=False,
        ),
        monitor,
        "storage_retract_z",
    )

    assert_xarm_normal(node, "after storage retract")
    verify_container_idle(monitor)

    # 書籍を把持したまま、保存済み撮影TCPを経由してP7へ復帰する。
    node.get_logger().info("[P7 RETURN] returning with held book")
    return_to_capture_tcp_pose(
        node, monitor, capture_pose, "storage_retract_return_capture",
    )
    retry_photo_tcp(monitor, capture_pose)
    move_to_container_capture_p7(node, monitor)
    verify_container_p7(monitor)
    node.get_logger().info("[P7 RETURN] verified; proceed to barcode")

    publish_stage("CONTAINER_PICK_DONE")
    publish_stage("BARCODE_RECOGNITION_STARTED")
    _start_barcode_ocr_warmup()

    # --------------------------------------------------------
    # バーコード読み取り姿勢へ
    # --------------------------------------------------------
    node.get_logger().info(
        "[BARCODE] move from storage capture pose to barcode pose"
    )

    play_motion_yaml_safely(
        node,
        monitor,
        STORAGE_CAPTURE_TO_BARCODE_YAML,
    )

    assert_xarm_normal(
        node,
        "after storage_capture_to_barcode",
    )

    node.get_logger().info(
        "[BARCODE] barcode reading pose reached"
    )

    # ========================================================
    # 出庫と同じバーコード認識
    #
    # 複数フレームpyzbar
    # -> 全滅ならPP-OCRv5
    # ========================================================
    book_barcode_shot_dir = (
            Path(shot_dir)
            / "book_barcode"
    )
    barcode_capture_path = BARCODE_CAPTURE_YAML
    _finish_barcode_ocr_warmup()
    barcode_t0 = time.monotonic()
    try:
        # 従来どおり左面バーコード認識
        (
            detected_isbn,
            matched_book,
            barcode_method,
        ) = identify_book_isbn_at_current_pose(
            books_master=books_master,
            shot_dir=book_barcode_shot_dir,
            num_frames=5,
        )

    except BarcodeNotFoundError:
        node.get_logger().warn(
            "[BARCODE] left failed -> right side"
        )

        # 左面撮影位置から退避（出庫と同じ）
        safe_motion(
            lambda: arm.moveL_relative(
                [75.0, -350.0, -30.0, 0.0, 0.0, 0.0]
            ),
            monitor,
            "barcode_left_retract",
        )
        assert_xarm_normal(node, "after barcode retract")

        # 右面撮影姿勢へ移動（出庫と同じ）
        safe_motion(
            lambda: WaypointPlayer.play_with_arm(
                arm=arm,
                yaml_path=(
                        CONFIG_DIR / "leftside_to_rightside_v1.yaml"
                ),
                start_name="p2",
                end_name="p3",
                speed=1.0,
                accel=1.0,
                wait=True,
            ),
            monitor,
            "barcode_left_to_right",
        )
        assert_xarm_normal(node, "after barcode left to right")

        # 右面バーコード再認識
        try:
            (
                detected_isbn,
                matched_book,
                barcode_method,
            ) = identify_book_isbn_at_current_pose(
                books_master=books_master,
                shot_dir=book_barcode_shot_dir / "right",
                num_frames=5,
            )

        except BarcodeNotFoundError:
            node.get_logger().warn(
                "[BARCODE] both sides failed -> default shelf 1-1-1-1"
            )
            matched_book = {"bookshelf_ID": "1-1-1-1", "book_name": "UNKNOWN"}
            detected_isbn = ""
            barcode_method = "fallback_default_shelf"

        barcode_capture_path = BARCODE_RIGHT_TO_CAPTURE_YAML

    # ========================================================
    # OCRはコンテナ認識でも起動しない
    # ========================================================
    print(f"[BARCODE TIME] identification={time.monotonic()-barcode_t0:.3f}s method={barcode_method}", flush=True)
    _stop_barcode_ocr()
    # ========================================================
    # 入庫先書架ID
    # ========================================================
    destination_bookshelf_id = str(
        matched_book.get(
            "bookshelf_ID",
            "",
        )
    ).strip()

    detected_book_name = str(
        matched_book.get(
            "book_name",
            "",
        )
    ).strip()

    if not destination_bookshelf_id:
        raise RuntimeError(
            "JSONのbookshelf_IDが空です: "
            f"ISBN={detected_isbn}"
        )

    # ========================================================
    # 入庫先 bookshelf_ID
    # -> ShelfIDManager
    # -> side / lift height / TCP offset
    # ========================================================
    (
        destination_side,
        destination_lift_height_mm,
        destination_tcp_z_offset_mm,
    ) = shelf_manager.resolve_shelf_id(
        destination_bookshelf_id
    )

    node.get_logger().info(
        "[STORAGE DESTINATION] "
        f"bookshelf_ID={destination_bookshelf_id}, "
        f"side={destination_side}, "
        f"lift={destination_lift_height_mm:.1f} mm, "
        f"tcp_offset="
        f"{destination_tcp_z_offset_mm:.1f} mm"
    )

    print("")
    print("========================================")
    print("[STORAGE DESTINATION]")
    print(
        f"method       = "
        f"{barcode_method}"
    )
    print(
        f"ISBN         = "
        f"{detected_isbn}"
    )
    print(
        f"book_name    = "
        f"{detected_book_name}"
    )
    print(
        f"bookshelf_ID = "
        f"{destination_bookshelf_id}"
    )
    print("========================================")

    if manager_link is not None:
        manager_link.book_info(
            book_index,
            detected_isbn=detected_isbn,
            book_name=detected_book_name,
            destination_bookshelf_ID=destination_bookshelf_id,
            barcode_method=barcode_method,
            book_width_mm=float(book_width),
            recognition_success=bool(detected_isbn) and barcode_method != "fallback_default_shelf",
        )
    publish_stage("BARCODE_RECOGNITION_DONE")
    lift_start_at = time.monotonic() + 3.0  # seconds after barcode recognition

    # --------------------------------------------------------
    # バーコード認識完了後
    # barcode_to_capture.yaml を再生
    # --------------------------------------------------------
    if destination_side != "right":
        raise RuntimeError("Storage module supports right shelf only")
    if not math.isfinite(destination_lift_height_mm) or not 0 <= destination_lift_height_mm <= 1100:
        raise ValueError("Invalid destination lift height")
    if not math.isfinite(destination_tcp_z_offset_mm):
        raise ValueError("Invalid destination TCP Z offset")
    assert_xarm_normal(node, "before early shelf lift")
    if _lift_estop_sent or not rclpy.ok():
        raise RuntimeError("Lift movement cancelled")
    publish_stage("SHELF_APPROACH")
    try:
        from storage.sweep_capture_ik import solve_sweep_start, assert_pose_close
        sweep_enabled = True
        sweep_mm = 80.0
        if not math.isfinite(sweep_mm) or not 0 < sweep_mm <= 80.0:
            raise ValueError("BOOK_STORAGE_SWEEP_MM must be in (0, 80] mm")
        with barcode_capture_path.open("r", encoding="utf-8") as f:
            final_wp = yaml.safe_load(f)["waypoints"][-1]
        expected_q = np.asarray(final_wp["q"], dtype=float)
        sweep_center_pose = None
        dz_mm = float(destination_tcp_z_offset_mm)
        if not math.isfinite(dz_mm):
            raise ValueError("Invalid destination TCP Z offset")
        # Direct Y/Z IK is the default. Verify clearance of the entire MoveJ + lift
        # path before hardware use, especially at upper shelves.
        # Set BOOK_STORAGE_DIRECT_CAPTURE_IK=0 to restore the legacy path explicitly.
        direct_mode = os.environ.get("BOOK_STORAGE_DIRECT_CAPTURE_IK", "1")
        if direct_mode not in ("0", "1"):
            raise ValueError("BOOK_STORAGE_DIRECT_CAPTURE_IK must be 0 or 1")
        direct_z = sweep_enabled and direct_mode == "1"
        print(f"[STORAGE CAPTURE MODE] {'DIRECT_YZ_IK' if direct_z else 'LEGACY_Z_MOVE'}")
        if sweep_enabled:
            assert_xarm_normal(node, "before shelf sweep IK")
            t0 = time.perf_counter()
            if direct_z:
                expected_q, sweep_center_pose = solve_storage_capture_yz(
                    arm.arm, expected_q, sweep_mm, dz_mm)
                print(f"[STORAGE CAPTURE IK] direct Y={-sweep_mm:+.1f} mm, Z={dz_mm:+.1f} mm, "
                      f"q_deg={expected_q.tolist()}, elapsed={time.perf_counter()-t0:.3f}s")
            else:
                expected_q, sweep_center_pose = solve_sweep_start(arm.arm, expected_q, sweep_mm)
                print(f"[SHELF SWEEP IK] Y offset={-sweep_mm:+.1f} mm, q_deg={expected_q.tolist()}, elapsed={time.perf_counter()-t0:.3f}s")
            assert_xarm_normal(node, "after shelf sweep IK")
    except BaseException:
        system_emergency_stop("Early shelf lift or IK preparation interrupted")
        raise
    with _prepare_shelf_recognition() as (shelf_camera, camera_future):
        if _lift_estop_sent or not rclpy.ok():
            raise RuntimeError("Lift movement cancelled")
        assert_xarm_normal(node, "before barcode_to_capture motion")
        node.get_logger().info(
            "[BARCODE] barcode recognition completed "
            "-> play barcode_to_capture.yaml"
        )

        def run_barcode_arm():
            play_motion_yaml_safely(
                node,
                monitor,
                barcode_capture_path,
                final_q_deg=expected_q if sweep_enabled else None,
            )

            assert_xarm_normal(node, "after barcode_to_capture command")

            if _lift_estop_sent or not rclpy.ok():
                raise RuntimeError("Lift movement cancelled")

            wait_xarm_motion_done()
            assert_xarm_normal(node, "after barcode_to_capture motion")

        lift_request_id = _parallel_approach(
            run_barcode_arm, executor, tp, destination_lift_height_mm, lift_start_at)

        # 停止だけでなく最終関節姿勢への到達も確認する
        code, actual_q = arm.arm.get_servo_angle(is_radian=False)
        actual_q = np.asarray(actual_q, dtype=float)
        if (code != 0 or actual_q.shape != (7,)
                or not np.all(np.isfinite(actual_q))
                or np.max(np.abs(actual_q - expected_q)) > 1.0):
            raise RuntimeError("Barcode capture final joint pose not reached")

        if sweep_enabled:
            expected_start = sweep_center_pose.copy()
            expected_start[1] -= sweep_mm
            assert_pose_close(arm.get_tcp_pose(is_radian=True), expected_start, "direct sweep start" if direct_z else "sweep start before Z adjustment")
        node.get_logger().info("[BARCODE] barcode_to_capture motion completed")

        # xArmの撮影姿勢と今回の上下機構指令の到達を両方確認する。
        def check_storage_lift_safety():
            if _lift_estop_sent or not rclpy.ok():
                raise RuntimeError("Lift movement cancelled")
            state = arm.get_state()
            err, _ = arm.get_err_warn()
            if state in (4, 5) or err != 0:
                raise RuntimeError(f"xArm abnormal while waiting lift: state={state}, err={err}")

        node.get_logger().info("[STORAGE LIFT] waiting for target arrival")
        actual_lift_mm = tp.wait_until_reached(
            executor,
            lift_request_id,
            check_safety=check_storage_lift_safety,
        )
        check_storage_lift_safety()
        assert_xarm_normal(node, "before storage capture")

        # Direct IK already includes Z: never issue the relative Z move twice.
        if direct_z:
            node.get_logger().info(f"[STORAGE TCP OFFSET SKIP] already applied by IK: {dz_mm:+.1f} mm")
        elif dz_mm != 0.0:
            node.get_logger().info(
                f"[STORAGE TCP OFFSET] "
                f"Z = {destination_tcp_z_offset_mm:+.1f} mm"
            )

            safe_motion(
                lambda: arm.moveL_tcp_z_offset(
                    destination_tcp_z_offset_mm
                ),
                monitor,
                "storage_tcp_z_offset",
            )

            time.sleep(1.0)

            assert_xarm_normal(node, "after storage tcp z offset")

        if sweep_enabled:
            sweep_center_pose = sweep_center_pose.copy()
            if not direct_z:
                sweep_center_pose[2] += dz_mm
            expected_start = sweep_center_pose.copy()
            expected_start[1] -= sweep_mm
            assert_pose_close(arm.get_tcp_pose(is_radian=True), expected_start, "final sweep start after lift arrival")
        node.get_logger().info(
            f"[STORAGE LIFT] reached {actual_lift_mm:.2f} mm -> start storage recognition"
        )

        # ========================================================
        # 書架への入庫：撮影姿勢・把持済み状態からモジュール実行
        # ========================================================
        # Camera preparation must finish before shelf acquisition/inference.
        wait_started = time.perf_counter()
        camera_future.result()
        check_storage_lift_safety()
        print(f"[PARALLEL] shelf preparation remaining={time.perf_counter()-wait_started:.3f}s")
        storage_completed = store_held_book(
            hand_worker=hand_worker,
            xarm7=arm,
            book_width_mm=book_width,
            destination_side=destination_side,
            capture_root=shot_dir,
            cycle_index=book_index + 1,
            camera_session=shelf_camera,
            sweep_center_pose=sweep_center_pose,
            sweep_mm=sweep_mm,
            on_stage_update=payload.stage,
            during_spacer_open=payload.during_open,
            on_capture_return=lambda check_safety: return_to_init_and_lift_home(
                config, node, executor, tp, monitor,
                return_side=destination_side,
                check_hand_safety=check_safety,
            ),
        )
    if not storage_completed:
        raise RuntimeError("Storage cycle cancelled; further motion blocked")
    assert_xarm_normal(node, "after shelf storage cycle")

    return {
        "result": "storage_completed",
        "book_index": book_index,
        "book_name": detected_book_name,
        "json_bookshelf_ID": json_bookshelf_id,
        "shelf_id": shelf_id,
        "book_width": book_width,
        "shot_dir": str(shot_dir),
        "grasp_result": grasp_result,
        "insert_result": insert_result,
        "detected_isbn": detected_isbn,
        "detected_book_name": detected_book_name,
        "destination_bookshelf_ID": destination_bookshelf_id,
        "destination_side": destination_side,
        "barcode_method": barcode_method,
    }


# ============================================================
# MAIN
# ============================================================
def main():
    global arm
    global lift_estop_pub
    global _hand_worker

    global _job_hash
    config = load_config(CONFIG_PATH)
    print(f"[CONFIG] loaded: {config['_config_path']}")

    books_master = load_books_master(config)
    import hashlib
    _job_hash = hashlib.sha256(json.dumps([config, books_master], sort_keys=True, default=str).encode()).hexdigest()
    resume = read_resume()

    if not INIT_TO_CONTAINER_CAPTURE_YAML.exists():
        raise FileNotFoundError(
            "init_to_container_capture.yaml not found: "
            f"{INIT_TO_CONTAINER_CAPTURE_YAML}"
        )

    if not STORAGE_CAPTURE_TO_BARCODE_YAML.exists():
        raise FileNotFoundError(
            "strage_capture_tobarcode.yaml not found: "
            f"{STORAGE_CAPTURE_TO_BARCODE_YAML}"
        )

    if not BARCODE_CAPTURE_YAML.exists():
        raise FileNotFoundError(
            "barcode_capture.yaml not found: "
            f"{BARCODE_CAPTURE_YAML}"
        )

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = rclpy.create_node(
        "book_storage_container_pick_test"
    )

    executor = None
    tp = None
    shelf_manager = None
    manager_link = None
    managed_mode = os.environ.get("BOOK_STORAGE_MANAGED", "0") == "1"

    try:
        if managed_mode:
            manager_link = StorageManagerLink(node)
        # IAI E-STOP publisher
        lift_estop_pub = node.create_publisher(
            Bool,
            "/emergency_stop",
            10,
        )
        globals()["lift_estop_pub"] = lift_estop_pub

        # DDS discovery
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.1)

        # 新規起動時のみ従来の初期化。再開時には停止解除を送らない。
        if resume is None:
            release_linear_lift_estop()

        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.1)

        # xArm
        xarm_host = config["robot"]["xarm"]["host"]
        arm = XArm7(
            node=node,
            host=xarm_host,
            initialize_controller=(resume is None),
        )
        globals()["arm"] = arm

        # Executor
        executor = SingleThreadedExecutor()
        executor.add_node(node)

        if resume is not None:
            authorize_resume(resume, manager_link, executor, books_master)

        # xArm monitor
        monitor = XArmMonitor(
            arm,
            check_period=0.5,
            auto_stop=True,
            on_emergency=monitor_emergency_stop,
        )

        # ----------------------------------------------------
        # 上下機構
        # ----------------------------------------------------
        tp = TargetPublisher()
        executor.add_node(tp)

        # ----------------------------------------------------
        # バーコード認識後の書架ID解決用。
        # 入庫開始は /navigation_goal_final で制御する。
        # ----------------------------------------------------
        shelf_manager = ShelfIDManager(
            node
        )

        # Dynamixel worker
        try:
            if resume is None:
                _hand_worker = DynamixelWorkerClient()
            else:
                return_from_interrupted_insert(node, monitor, resume, manager_link, executor)
        except Exception as e:
            system_emergency_stop(
                f"Storage setup/recovery error: {type(e).__name__}: {e}"
            )
            raise

        print("[DXL] worker initialized")

        # ----------------------------------------------------
        if resume is not None:
            verify_container_p7(monitor)
            book_index = resume["index"]
        else:
            # ★ 起動後、最初に必ず初期姿勢へ
            #
            # /navigation_goal_final を待つ前に初期姿勢へ移動しておく。
            # その後、初期姿勢で待機する。
            # ----------------------------------------------------
            node.get_logger().info(
                "[STARTUP] moving xArm to initial pose"
            )

            safe_motion(
                lambda: arm.moveJ_to_init_Q_DEG(),
                monitor,
                "startup_init_pose",
            )

            assert_xarm_normal(
                node,
                "after startup init pose",
            )

            node.get_logger().info(
                "[STARTUP] initial pose reached"
            )

            # ----------------------------------------------------
            # 出庫と同じくJSONは上から順番。
            #
            # このstage1では「コンテナから1冊掴んでp7へ戻る」
            # ところまでなので、まず先頭1冊を処理して終了する。
            # 棚への入庫完了まで実装した段階で、
            # book_indexを0,1,2,...と進めればそのまま全冊ループ化できる。
            # ----------------------------------------------------
            book_index = 0 if managed_mode else int(START_BOOK_INDEX)

        if (
                book_index < 0
                or book_index >= len(books_master)
        ):
            raise RuntimeError(
                "START_BOOK_INDEX out of range: "
                f"{book_index}, "
                f"book_count={len(books_master)}"
            )

        node.get_logger().info(
            "[BOOK ORDER] "
            f"start JSON index={book_index}"
        )

        # ========================================================
        # 全書籍の連続入庫シーケンス
        # ========================================================
        while rclpy.ok() and book_index < len(books_master):

            if _lift_estop_sent:
                raise RuntimeError("Emergency stop detected")

            if manager_link is not None:
                book_index = manager_link.wait_index(executor, book_index)

            print(f"[STORAGE LOG BEGIN] {book_index}", flush=True)

            print("\n========================================")
            print(f"[BOOK ORDER] index = {book_index}")
            print(f"[BOOK ORDER] {book_index + 1}/{len(books_master)}")
            print("========================================")

            result = run_sequence(
                config=config,
                books_master=books_master,
                book_index=book_index,
                node=node,
                executor=executor,
                shelf_manager=shelf_manager,
                tp=tp,
                monitor=monitor,
                hand_worker=_hand_worker,
                manager_link=manager_link,
                resume=resume,
            )
            resume = None

            print("\n[RESULT]")
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )

            result_type = result.get("result")

            # ====================================================
            # 入庫成功または認識失敗
            # 初期姿勢への復帰後、次の本へ進む
            # ====================================================
            if result_type in (
                    "storage_completed",
                    "recognition_failed",
                    "empty_grasp_fail",
                    "current_threshold_fail",
            ):
                assert_xarm_normal(node, "before next storage cycle")

                if _lift_estop_sent or not rclpy.ok():
                    raise RuntimeError("Next storage cycle cancelled")

                if manager_link is not None:
                    # Result is the only event that advances the manager.
                    # Local +1 below is only the expected next index for the handshake.
                    manager_link.result(result)

                book_index += 1

                if book_index >= len(books_master):
                    print("[BOOK ORDER] all books processed")
                    break

                print("\n========================================")
                print(f"[NEXT BOOK] index = {book_index}")
                print("[NEXT BOOK] waiting for new /navigation_goal_final")
                print("========================================")

                continue

            # Ctrl+Dなどの場合は連続動作を終了
            if manager_link is not None:
                manager_link.result(result)
            print(f"[SEQUENCE END] result={result_type}")
            break

    except KeyboardInterrupt:
        system_emergency_stop("KeyboardInterrupt")

    except Exception as e:
        print("\n========================================")
        print("[FATAL ERROR]")
        print(f"{type(e).__name__}: {e}")
        print("========================================")
        traceback.print_exc()

        system_emergency_stop(
            f"{type(e).__name__}: {e}"
        )
        raise

    finally:
        try:
            _stop_barcode_ocr()
        except Exception as exc:
            print(f"[OCR BARCODE] cleanup warning: {exc}", flush=True)
        if manager_link is not None:
            try:
                manager_link.ready(False)
            except Exception:
                pass
        try:
            if _hand_worker is not None:
                _hand_worker.close()
        except Exception as e:
            print(
                f"[DXL] cleanup warning: "
                f"{type(e).__name__}: {e}"
            )

        try:
            if tp is not None:
                tp.destroy_node()
        except Exception:
            pass

        try:
            node.destroy_node()
        except Exception:
            pass

        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    _sam3_service_session = Sam3ServiceSession()
    with _sam3_service_session:
        main()