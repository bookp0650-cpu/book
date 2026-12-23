#!/usr/bin/env python3
"""Experiment worker, copied from the capture-loop base; launch via retrieval_100test.py.
Base SHA-256: 0cdeaf5676b7e4cf0f5323e73901d044632844456e8d9701fd51d69a7b7a6aaa
"""
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))
if __name__ == '__main__':
    # The inherited flock prevents a second controller even if the supervisor dies.
    if 'BOOK_100TEST_LOCK_FD' not in os.environ:
        raise SystemExit('Launch retrieval_100test.py; direct worker execution is disabled')
    _lock_fd = int(os.environ['BOOK_100TEST_LOCK_FD'])
    _experiment_root = Path(os.environ['BOOK_100TEST_RESULTS_ROOT']).resolve()
    if os.fstat(_lock_fd).st_ino != (_experiment_root / '.experiment.lock').stat().st_ino:
        raise SystemExit('Invalid experiment lock descriptor')
    os.chdir(PROJECT_ROOT)
    # Validate frozen 75 mm provenance before importing any hardware/model modules.
    from experiment_conditions import validate_prepared, record_service_state
    validate_prepared(_experiment_root)
    # Process-local SDK/diagnostic destinations, before importing their clients.
    os.environ["ROS_LOG_DIR"] = str(_experiment_root / "logs/ros")
    os.environ["BOOK_GPU_PHASE_LOG"] = str(_experiment_root / "logs/gpu_phases.jsonl")
from experiment_runtime import Session, TrialLog as _RetrievalAttemptLog
from experiment_runtime import ExperimentHalt, ExperimentComplete, ExperimentPaused, configure
import experiment_logs
import experiment_ocr_client
from experiment_shutdown import cleanup_main, worker_lifecycle, ShutdownError
from retry_capture import (return_to_initial_capture, retreat_before_insertion,
                           CorrectionLimitExceeded)
_EXPERIMENT = None

import os

# ============================================================
# GPUメモリ管理
# ============================================================

# PaddleOCRを常駐させない。
# 1回の認識が終わったらOCR workerを終了し、
# OCRモデルが使用していたGPUメモリを解放する。
os.environ["BOOK_OCR_RELOAD_EACH_SEQUENCE"] = "1"

# GPUメモリ最適化:
# SAM3、PaddleOCRともにGPUで実行する。
# OCRとSAM3は並列のままでよい。
os.environ["BOOK_OCR_DEVICE"] = "gpu"

# GPUモードへ戻した場合のキャッシュ解放用
os.environ["BOOK_OCR_GPU_SAFE"] = "1"


from xarm7.control.xarm7 import CAPTURE_RIGHT
from experiment_arm import XArm7
from storage.config import STORAGE_CAPTURE_Z_OFFSET_MM

from rs_d435i.get_book_position import GetBookSpinePosition

import experiment_hand as HandBook_retrieval
import Dynamixel_win_pro_hand_book.HandBook_Storage as HandBook_storage

from pathlib import Path
from typing import Any, cast

from detection.pro_handbook.sam3_runtime.integration_service_manager import (
    Sam3ServiceSession,
)
from experiment_recognition import (
    CAPTURES_DIR as RETRIEVAL_CAPTURES_DIR,
    run_capture_and_pca_sam3_refined_sam2_width,
)
if __name__ == '__main__':
    RETRIEVAL_CAPTURES_DIR = _experiment_root / 'raw_captures'
from xarm7.control.move_to_container_test import Move_to_Container
from xarm7.control.shelf_id_manager import ShelfIDManager
from detection.pro_handbook.sam_py_demo.bar_code.book_barcode import book_barcode_sequence
from detection.pro_handbook.sam_py_demo.bar_code.bookshelf_barcode import bookshelf_barcode_sequence
from xarm7.control.book_return_sequence import storage_sequence
from detection.pro_handbook.sam_py_demo.Storage import run_capture_and_pca_depth_space
from linear_lift import TargetPublisher
import rclpy
import cv2
import numpy as np
import json
from xarm7.control.robot_base_coordinate import PoseChain
from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm
import traceback
import time
from rclpy.executors import MultiThreadedExecutor
from xarm7.control.xarm_init_to_capture_integration import WaypointPlayerNode
import signal
import math
import sys
from xarm7.control.xarm_monitor import XArmMonitor, safe_motion
from experiment_tracking import ReachingBookTracker
from xarm7.control.tracking import (
    HANDEYE_JSON_PATH, HANDEYE_KEY_FOR_TCP_FROM_CAMERA,
)
from scipy.spatial.transform import Rotation
from datetime import datetime
from std_msgs.msg import Bool
import yaml
import ezodf
from xarm7.control.robot_base_coordinate import print_camera_debug_info
from detection.pro_handbook.sam_py_demo.bar_code.code_1_pic_ros2_editing import (
    capture_barcode_and_x_offset,
    WallDistanceWatcher,
    BoolPulseWatcher,
    BoolLatchWatcher
)
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)
from std_msgs.msg import Bool



SCRIPT_DIR = PROJECT_ROOT
CONFIG_PATH = "/home/book/pro_book_SAM3/pro_hand_book_python/Retrieval_integration.yaml"

# 電流閾値・空把持・補正量上限超過で共有する最大試行回数（初回を含む）
# 4回すべて失敗した場合は、その本を失敗扱いにして次の本へ進む。
MAX_CURRENT_INSERT_ATTEMPTS = 4
# Reprojection Y correction (mm) after reaching; verify physical sign on a free-space test.
REPROJECTION_MAX_Y_CORRECTION_MM = 10.0  # At/above limit => fresh recognition retry, never clip.
REPROJECTION_MIN_CORRECTION_MM = 0.10
REPROJECTION_Y_AXIS_MIN_ALIGNMENT = 0.35
REPROJECTION_MOVE_VELOCITY_MM_S = 20.0
REPROJECTION_MOVE_ACCELERATION_MM_S2 = 30.0

def _sample_tcp_for_experiment(arm):
    """Additional read-only sample; failure cannot cancel or repeat a motion."""
    try:
        pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(pose)):
            raise ValueError("Nonfinite TCP pose")
        return pose.tolist()
    except Exception as exc:
        print(f"[EXPERIMENT LOG ERROR] TCP sample unavailable: {exc}")
        _EXPERIMENT.halt(f"TCP logging sample unavailable: {exc}")



EMPTY_GRASP_POSITION_MIN = 3200
EMPTY_GRASP_POSITION_MAX = 3800
LOG_HEADER = [
    "timestamp",
    "book_name",
    "shelf_id",
    "roll_deg",
    "estimated_book_width_mm",
    "master_book_width_mm",
    "width_error_mm",
    "camera_x_mm",
    "camera_y_mm",
    "camera_z_mm",
    "robot_x_mm",
    "robot_y_mm",
    "robot_z_mm",
    "side",
    "height_mm",
    "result",
    "shot_dir",
    "memo",
]



def _require_float(value: Any, name: str) -> float:
    if value is None:
        raise RuntimeError(
            f"{name} is None"
        )
    return float(value)


def _optional_float(value):
    """Return a finite float, or None when the value is blank/invalid."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _csv_value(value):
    """Write missing values as an empty CSV cell instead of the text 'None'."""
    return "" if value is None else value


def _xyz_csv_values(point_mm):
    """Return XYZ as three CSV-safe floats, or three empty cells."""
    if point_mm is None:
        return ["", "", ""]
    try:
        xyz = np.asarray(point_mm, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return ["", "", ""]
    if not np.all(np.isfinite(xyz)):
        return ["", "", ""]
    return [float(xyz[0]), float(xyz[1]), float(xyz[2])]


def _resolve_config_relative_path(
    config: dict[str, Any],
    raw_path: Any,
) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        config_dir = Path(config.get("_config_dir", SCRIPT_DIR))
        path = config_dir / path
    return path.resolve()


def _width_error_values(estimated_width_mm, master_width_mm):
    estimated = _optional_float(estimated_width_mm)
    master = _optional_float(master_width_mm)
    if estimated is None or master is None:
        return estimated, master, None
    error = estimated - master
    return estimated, master, error


def _short_shot_dir(shot_dir):
    """Return only the path beginning with /captures for CSV output."""
    if shot_dir is None or str(shot_dir).strip() in {"", "None"}:
        return ""

    path = Path(str(shot_dir)).expanduser()
    parts = path.parts

    # Keep the suffix from the first 'captures' component.
    try:
        captures_index = parts.index("captures")
    except ValueError:
        return str(path)

    suffix = Path(*parts[captures_index:]).as_posix()
    return f"/{suffix}"

def _ods_safe_value(value):
    """ODSへ書き込める値に変換する。"""
    if value is None:
        return ""

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float) and not math.isfinite(value):
        return ""

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _find_next_ods_row(sheet, column_count):
    """
    データが入っている最終行の次の行番号を返す。
    行番号は0始まり。
    """
    check_columns = min(column_count, sheet.ncols())

    for row_index in range(sheet.nrows() - 1, -1, -1):
        for col_index in range(check_columns):
            value = sheet[row_index, col_index].value

            if value is not None and str(value).strip() != "":
                return row_index + 1

    return 0

def write_log(
    config,
    book_name,
    shelf_id,
    roll_deg,
    estimated_book_width_mm,
    master_book_width_mm,
    camera_point_mm,
    robot_point_mm,
    side,
    height,
    result,
    shot_dir,
    memo,
):
    """Append this formal experiment's diagnostic CSV only."""


    estimated, master, error = _width_error_values(
        estimated_book_width_mm,
        master_book_width_mm,
    )

    camera_xyz = _xyz_csv_values(camera_point_mm)
    robot_xyz = _xyz_csv_values(robot_point_mm)

    # 現在のCSVと同じ18列
    row = [
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        book_name,
        shelf_id,
        _csv_value(_optional_float(roll_deg)),
        _csv_value(estimated),
        _csv_value(master),
        _csv_value(error),
        *camera_xyz,
        *robot_xyz,
        side,
        height,
        result,
        _short_shot_dir(shot_dir),
        "" if memo is None else str(memo),
    ]

    experiment_logs.append_csv(
        'retrieval_log.csv',
        ['timestamp', 'book_name', 'shelf_id', 'roll_deg', 'estimated_book_width_mm',
         'master_book_width_mm', 'width_error_mm', 'camera_x_mm', 'camera_y_mm',
         'camera_z_mm', 'robot_x_mm', 'robot_y_mm', 'robot_z_mm', 'side', 'height',
         'result', 'shot_dir', 'memo'], row)


def load_config(
    config_path: str | Path,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()

    with config_path.open("r", encoding="utf-8") as f:
        loaded: Any = yaml.safe_load(f)

    if not isinstance(loaded, dict):
        raise RuntimeError(
            "Retrieval_integration.yaml root must be dict: "
            f"{config_path}"
        )

    config: dict[str, Any] = cast(
        dict[str, Any],
        loaded,
    )

    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)

    return config


def sigint_handler(sig, frame):
    print("Ctrl+C detected → FORCE KILL")
    try:
        arm = globals().get("arm", None)
        if arm:
            arm.emergency_stop()
    except Exception:
        pass
    try:
        hand = globals().get('_formal_hand')
        if hand is not None:
            hand.disable_torque(HandBook_retrieval.GRIPPER_ID)
    except Exception as exc:
        print(f'[FORMAL HAND STOP ERROR] {exc}', flush=True)
    try:
        experiment_ocr_client.abort_owned_worker()
    except Exception as exc:
        print(f'[FORMAL OCR STOP ERROR] {exc}', flush=True)
    service_session = globals().get("_sam3_service_session")
    if service_session is not None:
        try:
            service_session.stop_if_owned()
        except Exception as e:
            print(f"[SAM3] owned service cleanup failed: {e}")
    os._exit(1)

signal.signal(signal.SIGINT, sigint_handler)

def hard_disconnect(arm):
    print("disconnect xArm NOW")
    try:
        try:
            arm.emergency_stop()
        except Exception:
            pass

        arm.disconnect()
    except Exception as e:
        print(f"disconnect failed: {e}")
        
def _plan_tcp_reprojection_y_correction(measurement, roll_deg, tcp_pose):
    """Derive signed robot-base Y correction from TCP/book reprojection.

    Display image is rotated 180deg, hence display +u means camera -X.
    A positive (TCP-display-u minus book-display-u) error requires moving the
    TCP in camera +X. We map that camera axis to robot base Y using the same
    handeye convention as robot_base_coordinate.py.

    Requested magnitude is signed perpendicular gap / cos(book roll); the
    handeye-derived camera-X Y sign determines the robot Y direction.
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
    y_projection = float(camera_x_base[1])
    if not math.isfinite(y_projection) or abs(y_projection) < REPROJECTION_Y_AXIS_MIN_ALIGNMENT:
        raise RuntimeError(f'Camera +X not aligned with robot Y (Y component={y_projection:.3f}); correction cancelled')

    # Positive TCP-vs-book display gap -> move TCP in camera +X.
    delta_y_mm = float(magnitude_signed_mm * (1 if y_projection > 0 else -1))
    if not math.isfinite(delta_y_mm):
        raise RuntimeError('Nonfinite robot Y correction; retry forbidden')
    correction = {
        'signed_tcp_to_book_perpendicular_mm': signed_gap,
        'reaching_adjusted_roll_deg': float(roll_deg),
        'cos_reaching_adjusted_roll': cos_roll,
        'signed_div_cos_mm': magnitude_signed_mm,
        'camera_plus_x_in_robot_y': y_projection,
        'delta_robot_y_mm': delta_y_mm,
        'handeye_json': str(HANDEYE_JSON_PATH),
        'source_measurement': 'tcp_reprojection_to_tracked_book_parallel_gap',
        'note': 'Camera-X to robot-Y sign comes from handeye/TCP rotation; magnitude uses fixed assumed depth and book-roll cosine.'
    }
    if abs(delta_y_mm) >= REPROJECTION_MAX_Y_CORRECTION_MM:
        raise CorrectionLimitExceeded(correction, REPROJECTION_MAX_Y_CORRECTION_MM)
    return correction


def main_sequence(
    config,
    book_name: str,
    barcode_number: str,
    bookshelf_ID: str,
    book_width_offset: float,
    master_book_width_mm: float | None,
    tp: TargetPublisher,
    node,
    arm: XArm7,
    executor,
    shelf_manager: ShelfIDManager,
    monitor: XArmMonitor,
    done_pub,
    capture_home_pose,
    HandMotors_retrieval,
):
    # Values below are updated as the sequence progresses. The abnormal-motion
    # callback reads this state so a safe_stop row contains the latest result.
    runtime_log = {
        "roll_deg": None,
        "estimated_book_width_mm": None,
        "camera_point_mm": None,
        "robot_point_mm": None,
        "shot_dir": None,
        "safe_stop_logged": False,
        "error_logged": False,
    }
    side = None
    height = None
    shelf_id = bookshelf_ID
    shot_dir = None
    roll = None
    p_xmax = None
    book_width = None
    attempt_log = None
    def return_to_capture_pose(reason: str):
        target_pose = np.asarray(
            capture_home_pose,
            dtype=np.float64,
        ).reshape(6).tolist()

        node.get_logger().info(
            "[CAPTURE RETURN] "
            f"reason={reason} -> saved capture pose"
        )

        safe_motion(
            lambda: arm._moveL(
                target_pose,
                velocity=80.0,
                acceleration=40.0,
                asynchronous=False,
            ),
            monitor,
            f"return_capture_{reason}",
        )

        actual_pose = np.asarray(
            arm.get_tcp_pose(is_radian=True),
            dtype=np.float64,
        ).reshape(6)

        position_error_mm = float(
            np.linalg.norm(
                actual_pose[:3]
                - np.asarray(target_pose[:3], dtype=np.float64)
            )
        )

        node.get_logger().info(
            "[CAPTURE RETURN] "
            f"position_error={position_error_mm:.2f} mm"
        )

        if attempt_log is not None:
            attempt_log.record_recovery(reason, target_pose, actual_pose.tolist(), position_error_mm)
        if position_error_mm > 5.0:
            raise RuntimeError(
                "撮影姿勢への復帰誤差が大きいです: "
                f"{position_error_mm:.2f} mm"
            )

    try:
        print("start sequence")

        # ==================================================
        # 書架情報はmaster JSONのbookshelf_IDから直接解決する。
        # /shelf_id や /navigation_goal_final は待たない。
        # ==================================================
        (
            side,
            height,
            tcp_offset,
        ) = shelf_manager.resolve_shelf_id(
            bookshelf_ID
        )

        shelf_id = bookshelf_ID

        node.get_logger().info(
            "[CAPTURE LOOP SHELF] "
            f"id={shelf_id}, "
            f"side={side}, "
            f"height={height:.1f} mm, "
            f"tcp_offset={tcp_offset:.1f} mm"
        )

        def on_abnormal(msg):
            if attempt_log is not None:
                attempt_log.entry['details']['insert_diagnostics'] = getattr(arm, '_experiment_insert_diagnostics', None)
                attempt_log.entry['details'].setdefault('recovery_events', []).append({
                    'reason': str(msg), 'status': 'monitor_emergency_stop_requested',
                    'arrival_verified': False})
                attempt_log.fail("safe_stop", str(msg))
                attempt_log.end_motion()
            # Some motion errors can call the callback more than once.
            if runtime_log["safe_stop_logged"]:
                return
            try:
                write_log(
                    config=config,
                    book_name=book_name,
                    shelf_id=shelf_id,
                    roll_deg=runtime_log["roll_deg"],
                    estimated_book_width_mm=runtime_log[
                        "estimated_book_width_mm"
                    ],
                    master_book_width_mm=master_book_width_mm,
                    camera_point_mm=runtime_log["camera_point_mm"],
                    robot_point_mm=runtime_log["robot_point_mm"],
                    side=side,
                    height=height,
                    result="safe_stop",
                    shot_dir=runtime_log["shot_dir"],
                    memo=msg,
                )
                runtime_log["safe_stop_logged"] = True
                runtime_log["error_logged"] = True
            except Exception as log_exc:
                print(
                    f"[CSV LOG ERROR] "
                    f"safe_stop logging failed: {log_exc}"
                )
            finally:
                # XArmMonitor has already emergency-stopped the devices and will
                # request immediate SIGINT exit after this callback. Do not wait
                # for copying, and do not copy while this process can still write.
                if attempt_log is not None and getattr(monitor, "auto_stop", False):
                    if attempt_log.motion_called and attempt_log.row["correction_status"] == "planned":
                        attempt_log.row["correction_status"] = "failed"
                        attempt_log.row["correction_motion_time_s"] = None
                        stopped_pose = _sample_tcp_for_experiment(arm)
                        if stopped_pose is not None:
                            attempt_log.after_pose(stopped_pose)
                    attempt_log.finish(background=True, wait_for_exit=True)

        monitor.on_abnormal = on_abnormal

        print("Shelf side:", side)
        print("Lift height metadata:", height)
        print("xarm ready")
        print(
            "[CAPTURE LOOP] "
            "init pose / init->capture waypoint are disabled"
        )

        # 実験版ではリフトもhomeへ戻さない。
        # 現在のリフト高さを維持したまま連続処理する。
        # height はログ・棚情報としてのみ使用する。

        # 毎冊開始時に基準撮影姿勢へ揃える
        return_to_capture_pose("book_start")

        # この本についてTCP補正は最初の1回だけ
        print("TCP調整開始")


        time.sleep(1.0)

        # J1電流・空把持retry時の基準撮影姿勢
        capture_pose_for_retry = [
            float(v)
            for v in arm.get_tcp_pose(
                is_radian=True
            )
        ]

        # 最初の認識で得た本のY
        first_recognition_robot_y_mm = _EXPERIMENT.resume_value("first_recognition_robot_y_mm")

        # 本正面へ移動したときのY
        reaching_y_mm = None
        next_retry = None

        # 連続実験なので手動の「本に傾きをつける」待ちは行わない。

        try:
            # 右側書架では、電流閾値を検知した場合に撮影姿勢へ戻り、
            # 同じ本の認識からやり直す。
            for insert_attempt in range(1, MAX_CURRENT_INSERT_ATTEMPTS + 1):
                arm._experiment_insert_diagnostics = None
                attempt_log = _RetrievalAttemptLog(book_name, insert_attempt, RETRIEVAL_CAPTURES_DIR)
                if hasattr(attempt_log, 'record_execution_stage'):
                    attempt_log.record_execution_stage('before_retrieval_motion')
                print(
                    f"[RETRIEVAL] recognition/insert attempt "
                    f"{insert_attempt}/{MAX_CURRENT_INSERT_ATTEMPTS}"
                )

                # 前回の認識結果を残さない
                runtime_log["roll_deg"] = None
                runtime_log["estimated_book_width_mm"] = None
                runtime_log["camera_point_mm"] = None
                runtime_log["robot_point_mm"] = None
                shot_dir = attempt_log.shot_dir
                runtime_log["shot_dir"] = shot_dir

                # The first capture follows this per-book measured pose.
                # Keep the original retreats unchanged; return only after they finish.
                attempt_log.manifest['details']['initial_capture_pose_mm_rad'] = capture_pose_for_retry
                if next_retry is not None:
                    try:
                        return_to_initial_capture(
                            arm, monitor, safe_motion, capture_pose_for_retry, next_retry,
                            _EXPERIMENT.checked_stopped, attempt_log.record_retry_return)
                    except BaseException as exc:
                        attempt_log.fail('retry_capture_return_failed', str(exc))
                        raise
                roll = p_xmax = book_width = p_robot_mm = None
                tracker = tracking_result = measurement = correction = planned_dy = None
                # Requested height is distinct from the selected point-cloud height.
                attempt_log.entry['details']['requested_target_height_m'] = 0.075
                attempt_log.entry['details']['target_height_definition'] = 'PCA longitudinal axis from estimated book bottom, metres'
                attempt_log.begin_capture()

                # ================== 認識 ==================
                print("認識開始（目標高さ：書籍下端から長手方向75 mm）")
                start = time.perf_counter()

                try:
                    roll, p_xmax, book_width, shot_dir = (
                        run_capture_and_pca_sam3_refined_sam2_width(
                            query=book_name,
                            sam_device="gpu",
                            target_height_m=0.075,
                            shot_dir=shot_dir,
                            capture_request_id=attempt_log.capture_request_id,
                        )
                    )
                    recognition_returned = time.perf_counter()
                    attempt_log.complete_capture(shot_dir, recognition_returned - start)

                    if roll is None:
                        raise RuntimeError(
                            "Recognition failed: roll is None"
                        )
                    roll = _require_float(roll, "roll")

                    shot_dir = Path(shot_dir)

                    runtime_log["roll_deg"] = float(np.degrees(roll))
                    runtime_log["estimated_book_width_mm"] = float(book_width)
                    attempt_log.record_recognition_geometry(book_width, runtime_log["roll_deg"])
                    runtime_log["shot_dir"] = shot_dir

                    print(
                        f"""
                        ===== PCA RESULT =====
                        roll        : {roll}
                        p_xmax      : {p_xmax}
                        book_width  : {book_width}
                        ======================
                        """
                    )

                    if p_xmax is None:
                        raise RuntimeError(
                            "Recognition failed: p_xmax is None"
                        )

                    # p_xmaxはカメラ座標系[m]。ログでは[mm]にする。
                    runtime_log["camera_point_mm"] = (
                        np.asarray(
                            p_xmax,
                            dtype=np.float64,
                        ).reshape(3)
                        * 1000.0
                    )

                except Exception as e:
                    attempt_log.fail("recognition_failed", f"{type(e).__name__}: {e}")
                    print(
                        f" recognition failed -> "
                        f"skip this book: {e}"
                    )
                    write_log(
                        config=config,
                        book_name=book_name,
                        shelf_id=shelf_id,
                        roll_deg=runtime_log["roll_deg"],
                        estimated_book_width_mm=runtime_log[
                            "estimated_book_width_mm"
                        ],
                        master_book_width_mm=master_book_width_mm,
                        camera_point_mm=runtime_log[
                            "camera_point_mm"
                        ],
                        robot_point_mm=runtime_log[
                            "robot_point_mm"
                        ],
                        side=side,
                        height=height,
                        result="recognition_fail",
                        shot_dir=runtime_log["shot_dir"],
                        memo=f"{type(e).__name__}: {e}",
                    )
                    traceback.print_exc()

                    # 認識失敗でも初期姿勢へは戻さない。
                    # 基準撮影姿勢へ戻して次の本へ進む。
                    return_to_capture_pose("recognition_fail")
                    attempt_log.end_motion()
                    shelf_manager.received = False

                    done_msg = Bool()
                    done_msg.data = True
                    done_pub.publish(done_msg)
                    rclpy.spin_once(node, timeout_sec=0.1)
                    return 0.0

                end = time.perf_counter()
                attempt_log.row["recognition_time_s"] = recognition_returned - start
                attempt_log.checkpoint()
                print(f"{end - start} sec.")

                print("roll (deg) =", np.degrees(roll))
                raw_pca_book_roll_deg = float(np.degrees(roll))  # diagnostic only; not used in correction

                if np.degrees(roll) > 90.0:
                    roll = -(roll - np.radians(90.0))
                elif np.degrees(roll) < -90.0:
                    roll = -(roll + np.radians(90.0))
                else:
                    roll = 0.0

                recognized_book_roll_deg = float(np.degrees(roll))  # use THE SAME roll as reaching
                # Import is hardware-free and also available in AST-only mocks.
                from experiment_backlash import validate_recognition_angles
                try:
                    validate_recognition_angles(raw_pca_book_roll_deg, recognized_book_roll_deg)
                except (ValueError, TypeError) as angle_exc:
                    _EXPERIMENT.halt(f'Invalid backlash recognition context: {angle_exc}')

                out = {
                    "adjusted_roll_rad": _require_float(roll, "roll"),
                    "adjusted_roll_deg": float(
                        np.degrees(roll)
                    ),
                }
                (shot_dir / "adjusted_roll.json").write_text(
                    json.dumps(
                        out,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                print(
                    "adjusted roll (deg) =",
                    np.degrees(roll),
                )
                runtime_log["roll_deg"] = float(
                    np.degrees(roll)
                )

                p_max = 1000 * p_xmax

                print_camera_debug_info(
                    arm,
                    p_max,
                )

                # ロボット座標系での対象点[mm]
                p_robot_mm = cam_mm_to_robot_mm(
                    arm,
                    p_max,
                )
                if first_recognition_robot_y_mm is None:
                    first_recognition_robot_y_mm = float(
                        p_robot_mm[1]
                    )

                runtime_log["camera_point_mm"] = np.asarray(
                    p_max,
                    dtype=np.float64,
                ).reshape(3).copy()
                runtime_log["robot_point_mm"] = np.asarray(
                    p_robot_mm,
                    dtype=np.float64,
                ).reshape(3).copy()
                
                attempt_log.manifest["details"]["first_recognition_robot_y_mm"] = first_recognition_robot_y_mm
                attempt_log.record_target(p_robot_mm, recognized_book_roll_deg, side)

                # ================== SAM3 -> RealSense tracking ==================
                # tracking.py reads the original SAM3 RGB, candidate NPZ masks
                # and the final.png target marker directly from shot_dir.
                # Tracking supplies the reprojection measurement for Y correction.
                tracker = None
                attempt_log.row["correction_status"] = "tracking_failed"
                attempt_log.checkpoint()
                try:
                    tracker = ReachingBookTracker(shot_dir=shot_dir)
                    attempt_log.tracker = tracker
                    tracking_started = time.perf_counter()
                    tracker.start()
                    print(f"[TRACK] started: {shot_dir / 'tracking'}")
                except Exception as tracking_exc:
                    print(f"[TRACK ERROR] cannot start: {tracking_exc}")
                    # For this tracking-validation experiment, never execute
                    # reaching if the selected book's tracking did not start.
                    raise RuntimeError(
                        'Tracking initialization failed; reaching was cancelled'
                    ) from tracking_exc

                # トラッキング開始後はEnterを待たず、自動でリーチングへ進む。
                print('[REACHING] 自動開始 → 計測 → TCP再投影Y補正')

                try:
                    if hasattr(attempt_log, 'record_execution_stage'):
                        attempt_log.record_execution_stage('reaching')
                    safe_motion(
                        lambda: arm.move_to_target_xyz_and_roll(
                            p_robot_mm=p_robot_mm,
                            d_roll_rad=_require_float(roll, 'roll'),
                            side=side,
                            diagnostic_callback=attempt_log.record_reaching_diagnostics,
                        ),
                        monitor,
                        'insertz_before',
                    )

                    reaching_pose = arm.get_tcp_pose(is_radian=True)
                    reaching_y_mm = float(reaching_pose[1])

                    attempt_log.record_gripper_opening(book_width, completed=False)
                    try:
                        opening = HandBook_retrieval.open_until_width(
                            HandMotors_retrieval, book_width, gravity=False,
                            monitor=monitor, log_path=shot_dir / 'gripper_opening.json',
                            opening_context=dict(
                                raw_pca_roll_deg=raw_pca_book_roll_deg,
                                recognized_book_roll_deg=recognized_book_roll_deg,
                                tcp_pose_before_opening_mm_rad=[float(v) for v in reaching_pose],
                                reaching_diagnostics=attempt_log.entry['details'].get('tcp_reaching_diagnostics'),
                                side=side),
                        )
                        if not opening.get('success') or opening.get('status') != 'completed':
                            raise RuntimeError('Opening did not confirm physical completion')
                        attempt_log.record_gripper_opening(book_width, completed=True, evidence=opening)
                        _EXPERIMENT.checked_stopped()
                    except Exception as opening_exc:
                        _EXPERIMENT.halt(f'Hand opening failed: {opening_exc}')
                finally:
                    # Always save the final frame before the insertion input,
                    # including when reaching or gripper action raises.
                    if tracker is not None:
                        tracking_result = tracker.stop()
                        tracking_stopped = time.perf_counter()
                        if tracker._thread.is_alive():
                            _EXPERIMENT.halt('Tracking camera did not stop; correction/insertion forbidden')
                        if not tracker._thread.is_alive():
                            attempt_log.row["tracking_time_s"] = tracking_stopped - tracking_started
                        print(f'[TRACK] result: {tracking_result}')
                        # Do not allow an unmeasured or invalid tracking result into insertion.
                        measurement = tracking_result.get('reference_measurement') or {}
                        if measurement.get('mean_absolute_perpendicular_distance_mm') is None:
                            raise RuntimeError(
                                '[TRACK MEASURE] measurement failed; insertion cancelled: '
                                + str(measurement.get('error', tracking_result.get('error'))))
                        print('[TRACK MEASURE] TCP reprojection signed gap: '
                              f'{measurement["signed_mean_perpendicular_distance_mm"]:+.2f} mm')
                        attempt_log.row["correction_status"] = "not_reached"

                # After reaching and hand opening, correct Y before insertion.
                # Keep the same TCP orientation and X/Z; move only robot-base Y.
                attempt_log.row["error_px"] = _optional_float(
                    measurement.get('signed_mean_perpendicular_distance_px'))
                attempt_log.row["correction_status"] = "calculation_failed"
                calculation_started = time.perf_counter()
                correction_pose_before = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
                limit_exceeded = False
                try:
                    correction = _plan_tcp_reprojection_y_correction(
                        measurement, recognized_book_roll_deg, correction_pose_before
                    )
                except CorrectionLimitExceeded as exc:
                    correction = exc.correction
                    limit_exceeded = True
                calculation_completed = time.perf_counter()
                attempt_log.row["correction_calculation_time_s"] = calculation_completed - calculation_started
                attempt_log.row["tracking_to_correction_time_s"] = calculation_completed - tracking_started
                planned_dy = float(correction['delta_robot_y_mm'])
                attempt_log.correction = correction
                correction['planning_pose_mm_rad'] = correction_pose_before.tolist()
                attempt_log.row["commanded_delta_y_mm"] = planned_dy
                attempt_log.row["correction_status"] = "planned"
                if limit_exceeded:
                    if (tracker._thread.is_alive() or tracking_result.get('status') != 'TRACKING'
                            or tracking_result.get('error')):
                        attempt_log.fail('tracking_failed', 'Tracking did not finish successfully; recognition retry forbidden')
                        raise RuntimeError('Tracking did not finish successfully; recognition retry forbidden')
                    attempt_log.record_correction_limit(REPROJECTION_MAX_Y_CORRECTION_MM)
                    print(f'[RETRY] correction_limit_exceeded: requested Y={planned_dy:+.6f} mm; '
                          f'attempt={insert_attempt}/{MAX_CURRENT_INSERT_ATTEMPTS}; no correction/insertion')
                    if attempt_log.entry['details'].get('gripper_opening', {}).get('status') != 'completed':
                        raise RuntimeError('Hand opening completion not verified; retry forbidden')
                    retreat_pose = retreat_before_insertion(
                        arm, monitor, safe_motion, capture_pose_for_retry,
                        correction_pose_before,
                        attempt_log.entry['details'].get('tcp_reaching_diagnostics', {}),
                        side, _EXPERIMENT.checked_stopped,
                        lambda: HandBook_retrieval.grasp(HandMotors_retrieval),
                        attempt_log.record_correction_retreat)
                    attempt_log.end_motion()
                    next_retry = {
                        'retry_reason': 'correction_limit_exceeded',
                        'source_attempt_id': insert_attempt,
                        'retreat_target_pose_mm_rad': retreat_pose,
                    }
                    if insert_attempt >= MAX_CURRENT_INSERT_ATTEMPTS:
                        # Final failure still returns safely, but reserves no fifth attempt.
                        try:
                            return_to_initial_capture(
                                arm, monitor, safe_motion, capture_pose_for_retry, next_retry,
                                _EXPERIMENT.checked_stopped, attempt_log.record_retry_return)
                        except BaseException as exc:
                            attempt_log.fail('retry_capture_return_failed', str(exc))
                            raise
                        attempt_log.end_motion()
                        shelf_manager.received = False
                        done_msg = Bool()
                        done_msg.data = True
                        done_pub.publish(done_msg)
                        rclpy.spin_once(node, timeout_sec=0.1)
                        return 0.0
                    attempt_log.finish(retry=True)
                    continue
                attempt_log.save_correction()
                print(f'[REPROJECTION CORRECTION] TCP-book gap={correction["signed_tcp_to_book_perpendicular_mm"]:+.2f} mm, '
                      f'raw_PCA_roll={raw_pca_book_roll_deg:.2f} deg, '
                      f'reaching_roll={recognized_book_roll_deg:.2f} deg, '
                      f'gap/cos={correction["signed_div_cos_mm"]:+.2f} mm, '
                      f'base-Y correction={planned_dy:+.2f} mm')

                # Experiment mode skips correction and insertion confirmations.
                print(f"【自動Y補正】予定Y補正量: {planned_dy:+.2f} mm。Enter待機を省略し、自動実行します。")

                if abs(planned_dy) >= REPROJECTION_MIN_CORRECTION_MM:
                    target_pose = correction_pose_before.copy()
                    target_pose[1] += planned_dy
                    try:
                        def correction_move():
                            # Sampling/logging must not change the planned target.
                            attempt_log.before_pose(_sample_tcp_for_experiment(arm))
                            attempt_log.motion_called = True
                            motion_started = time.perf_counter()
                            result = arm._moveL(
                                target_pose.tolist(),
                                velocity=REPROJECTION_MOVE_VELOCITY_MM_S,
                                acceleration=REPROJECTION_MOVE_ACCELERATION_MM_S2,
                                asynchronous=False,
                            )
                            motion_completed = time.perf_counter()
                            # Retain the same return value for safe_motion's checks.
                            if result is not False and not (
                                isinstance(result, int) and not isinstance(result, bool) and result != 0
                            ):
                                attempt_log.motion_completed = True
                                attempt_log.row["correction_motion_time_s"] = motion_completed - motion_started
                            return result

                        safe_motion(
                            correction_move,
                            monitor,
                            'tcp_reprojection_y_correction',
                        )
                        corrected_pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
                        # Even failed moves can have a measured displacement.
                        if attempt_log.motion_called:
                            attempt_log.after_pose(corrected_pose)
                        if abs(corrected_pose[1] - target_pose[1]) > 1.5:
                            raise RuntimeError(f'Y correction target mismatch: {corrected_pose[1] - target_pose[1]:+.2f} mm')
                        if not attempt_log.motion_called:
                            attempt_log.row["correction_status"] = 'not_executed'
                        elif not attempt_log.motion_completed or runtime_log["safe_stop_logged"]:
                            attempt_log.row["correction_status"] = 'failed'
                            attempt_log.row["correction_motion_time_s"] = None
                        else:
                            attempt_log.row["correction_status"] = 'completed'
                        reaching_y_mm = float(corrected_pose[1])
                    except Exception as correction_exc:
                        attempt_log.row["correction_status"] = (
                            'failed' if attempt_log.motion_called else 'not_executed')
                        attempt_log.row["correction_motion_time_s"] = None
                        correction['error'] = str(correction_exc)
                        if attempt_log.motion_called and attempt_log.row["tcp_y_after_mm"] is None:
                            failed_pose = _sample_tcp_for_experiment(arm)
                            if failed_pose is not None:
                                attempt_log.after_pose(failed_pose)
                        raise
                    finally:
                        attempt_log.save_correction()
                else:
                    attempt_log.row["correction_status"] = 'skipped_below_threshold'
                    attempt_log.before_pose(_sample_tcp_for_experiment(arm))
                    attempt_log.save_correction()
                    print('[REPROJECTION CORRECTION] below minimum correction; no motion')

                # Existing tracker/correction checks above remain prerequisites.
                # The input was not a safety interlock. Preserve monitor gating,
                # including its fail-closed behavior when it is not ready.
                if attempt_log.row["correction_status"] not in ('completed', 'skipped_below_threshold'):
                    raise RuntimeError('Insertion blocked: correction not completed')
                if monitor.is_abnormal():
                    raise RuntimeError('Insertion blocked: monitor abnormal')
                state, error, warning = monitor.get_status()
                if state is None or state in (4, 5) or error != 0:
                    raise RuntimeError('Insertion blocked: monitor not ready or unsafe')
                # Keep the post-correction safety gate independently of photography.
                _EXPERIMENT.checked_stopped()
                attempt_log.entry['details']['post_correction_capture'] = {
                    'enabled': False, 'status': 'disabled_by_protocol',
                    'reason': 'pilot_v2: no additional post-correction RGB acquisition',
                    'additional_capture_time_s': None,
                }
                attempt_log.checkpoint()
                print('【自動挿入】Y補正完了。既存の安全条件を確認して挿入へ進みます。')


                # ================== 挿入・取り出し ==================
                # 連続実験なので手動Enter待ちは行わない
                time.sleep(1.0)
                if hasattr(attempt_log, 'record_execution_stage'):
                    attempt_log.record_execution_stage('inserting')
                if side == "right":
                    # この関数内で通常と同じmoveL挿入を開始し、
                    # 挿入中だけJ1電流を監視する。
                    insert_result = arm.moveL_to_insert_right_with_current_monitor(
                        side=side,
                        retry_capture_pose=capture_pose_for_retry,
                        retry_capture_y_mm=first_recognition_robot_y_mm,
                        retry_y_offset_mm=0.0,
                        log_dir=shot_dir,             # ログ保存先（認識時に使ったshot_dirを流用）
                        roll_deg=runtime_log["roll_deg"],  # 記録済みのroll角
                    )
                    attempt_log.entry['details']['insert_diagnostics'] = getattr(arm, '_experiment_insert_diagnostics', None)
                    attempt_log.record_insert_result(insert_result)

                    if not insert_result["ok"]:
                        reason = insert_result.get(
                            "reason",
                            "unknown",
                        )

                        if reason == "current_threshold":
                            attempt_log.fail("current_threshold", "J1 current threshold detected")
                            print(
                                "[RETRY] J1電流閾値を検知。"
                                "既存の退避後、初回撮影姿勢へ復帰して"
                                "同じ本を再認識します。"
                            )

                            # 電流検知時、アームはCAPTURE_RIGHTへ戻るが、
                            # ハンドはopen_until_width()で開いた状態のままになる。
                            # そのままcontinueすると、再認識中もハンドが開いたままに
                            # なるため、再試行前に必ずgrasp()で閉じて初期状態へ戻す。
                            print(
                                "[HAND RETRY] 後退位置を維持したまま、"
                                "再認識前にハンドを閉じます。"
                            )
                            try:
                                HandBook_retrieval.grasp(
                                    HandMotors_retrieval
                                )
                                attempt_log.end_motion()
                            except Exception as hand_exc:
                                raise RuntimeError(
                                    "電流検知後のハンド閉鎖に失敗しました: "
                                    f"{hand_exc}"
                                ) from hand_exc

                            time.sleep(1.0)
                            print(
                                "[HAND RETRY] ハンド閉鎖指令完了。"
                                "同じ本の再認識へ進みます。"
                            )

                            if (
                                insert_attempt
                                >= MAX_CURRENT_INSERT_ATTEMPTS
                            ):
                                print(
                                    "[SKIP] J1電流閾値を"
                                    f"{MAX_CURRENT_INSERT_ATTEMPTS}"
                                    "回連続で検知しました。"
                                    "この本を失敗扱いにして次の本へ進みます。"
                                )

                                # 監視付き挿入関数の復帰先に依存せず、
                                # 次の本へ行く前に必ず基準撮影姿勢へ揃える。
                                return_to_capture_pose(
                                    "current_threshold_fail"
                                )
                                attempt_log.end_motion()

                                shelf_manager.received = False

                                write_log(
                                    config=config,
                                    book_name=book_name,
                                    shelf_id=shelf_id,
                                    roll_deg=runtime_log["roll_deg"],
                                    estimated_book_width_mm=runtime_log[
                                        "estimated_book_width_mm"
                                    ],
                                    master_book_width_mm=master_book_width_mm,
                                    camera_point_mm=runtime_log[
                                        "camera_point_mm"
                                    ],
                                    robot_point_mm=runtime_log[
                                        "robot_point_mm"
                                    ],
                                    side=side,
                                    height=height,
                                    result="current_threshold_fail",
                                    shot_dir=runtime_log["shot_dir"],
                                    memo=(
                                        "J1 current threshold detected "
                                        f"{MAX_CURRENT_INSERT_ATTEMPTS} times; "
                                        "return to capture and skip this book"
                                    ),
                                )

                                done_msg = Bool()
                                done_msg.data = True
                                done_pub.publish(done_msg)
                                rclpy.spin_once(node, timeout_sec=0.1)

                                return 0.0

                            # Archive this attempt before reserving the next one.
                            # The next iteration verifies retreat and returns to the first capture pose.
                            next_retry = {
                                'retry_reason': 'current_threshold', 'source_attempt_id': insert_attempt,
                                'retreat_target_pose_mm_rad': insert_result.get('retry_target_pose'),
                            }
                            attempt_log.finish(retry=True)
                            continue

                        raise RuntimeError(
                            "右挿入に失敗しました: "
                            f"{insert_result}"
                        )
                    
                    grasp_result = HandBook_retrieval.grasp(
                        HandMotors_retrieval
                    )

                    grasp_position = int(
                        grasp_result["position"]
                    )

                    attempt_log.record_grasp(
                        grasp_result,
                        EMPTY_GRASP_POSITION_MIN <= grasp_position <= EMPTY_GRASP_POSITION_MAX,
                    )
                    print(
                        "[GRASP CHECK] "
                        f"position={grasp_position}"
                    )

                    if (
                        EMPTY_GRASP_POSITION_MIN
                        <= grasp_position
                        <= EMPTY_GRASP_POSITION_MAX
                    ):
                        attempt_log.fail("empty_grasp", f"Empty grasp: position={grasp_position}")
                        print(
                            "[EMPTY GRASP] "
                            "空把持なので再試行します"
                        )

                        retry_pose = [
                            float(v)
                            for v in capture_pose_for_retry
                        ]

                        retry_pose[1] = float(
                            reaching_y_mm
                        )

                        safe_motion(
                            lambda: arm._moveL(
                                retry_pose,
                                velocity=80.0,
                                acceleration=40.0,
                                asynchronous=False,
                            ),
                            monitor,
                            "empty_grasp_retry",
                        )
                        attempt_log.entry['details'].setdefault('recovery_events', []).append({
                            'reason': 'empty_grasp_retry', 'target_pose_mm_rad': retry_pose,
                            'status': 'safe_motion_returned', 'arrival_verified': False})
                        attempt_log.end_motion()

                        if (
                            insert_attempt
                            >= MAX_CURRENT_INSERT_ATTEMPTS
                        ):
                            print(
                                "[EMPTY GRASP] "
                                "最大回数なのでこの本をスキップ"
                            )

                            return_to_capture_pose(
                                "empty_grasp_fail"
                            )
                            attempt_log.end_motion()

                            shelf_manager.received = False

                            done_msg = Bool()
                            done_msg.data = True
                            done_pub.publish(done_msg)

                            rclpy.spin_once(
                                node,
                                timeout_sec=0.1,
                            )

                            return 0.0

                        next_retry = {
                            'retry_reason': 'empty_grasp', 'source_attempt_id': insert_attempt,
                            'retreat_target_pose_mm_rad': retry_pose,
                        }
                        attempt_log.finish(retry=True)
                        continue

                    if hasattr(attempt_log, 'record_execution_stage'):
                        attempt_log.record_execution_stage('extracting')
                    safe_motion(
                        lambda: arm.moveL_post_grasp_right(),
                        monitor,
                        "retreave_right",
                    )
                    
                    

                else:
                    safe_motion(
                        lambda: arm.moveL_to_insert_left(),
                        monitor,
                        "insert_left",
                    )
                    left_grasp_result = HandBook_retrieval.grasp(
                        HandMotors_retrieval
                    )
                    attempt_log.record_grasp(left_grasp_result, None)
                    if hasattr(attempt_log, 'record_execution_stage'):
                        attempt_log.record_execution_stage('extracting')
                    safe_motion(
                        lambda: arm.moveL_post_grasp_left(),
                        monitor,
                        "retreave_left",
                    )

                # 挿入・取り出し成功
                if hasattr(attempt_log, 'record_execution_stage'):
                    attempt_log.record_execution_stage('extraction_returned')
                break

            time.sleep(1.0)
            HandBook_retrieval.open_until_full(
                HandMotors_retrieval
            )
            time.sleep(1.0)
            HandBook_retrieval.grasp(
                HandMotors_retrieval
            )

            # 本を離したら、次の本のため撮影基準姿勢へ戻す
            return_to_capture_pose("after_retrieval")
            attempt_log.end_motion()


        except EOFError:
            if attempt_log is not None:
                attempt_log.fail("operator_skip", "EOFError: operator skipped this book")
            print(
                "\n[Ctrl+D] この本をスキップ -> 撮影姿勢へ戻ります"
            )

            # 挿入前なので、そのまま基準撮影姿勢へ戻す
            return_to_capture_pose("ctrl_d")

            # 次の認識に備えてハンドを閉じる
            HandBook_retrieval.grasp(
                HandMotors_retrieval
            )

            attempt_log.end_motion()
            shelf_manager.received = False
            memo = 0

            write_log(
                config=config,
                book_name=book_name,
                shelf_id=shelf_id,
                roll_deg=runtime_log["roll_deg"],
                estimated_book_width_mm=runtime_log[
                    "estimated_book_width_mm"
                ],
                master_book_width_mm=master_book_width_mm,
                camera_point_mm=runtime_log["camera_point_mm"],
                robot_point_mm=runtime_log["robot_point_mm"],
                side=side,
                height=height,
                result="ctrl+d",
                shot_dir=runtime_log["shot_dir"],
                memo=memo,
            )

            done_msg = Bool()
            done_msg.data = True
            done_pub.publish(done_msg)
            rclpy.spin_once(
                node,
                timeout_sec=0.1,
            )

            return 0.0


        except Exception as e:
            if attempt_log is not None:
                attempt_log.entry['details']['insert_diagnostics'] = getattr(arm, '_experiment_insert_diagnostics', None)
                failure_status = attempt_log.row["correction_status"]
                if failure_status not in ("tracking_failed", "calculation_failed"):
                    failure_status = "motion_error"
                attempt_log.fail(failure_status, f"{type(e).__name__}: {e}")
            print("xArm7 error")
            if not runtime_log["error_logged"]:
                write_log(
                    config=config,
                    book_name=book_name,
                    shelf_id=shelf_id,
                    roll_deg=runtime_log["roll_deg"],
                    estimated_book_width_mm=runtime_log[
                        "estimated_book_width_mm"
                    ],
                    master_book_width_mm=master_book_width_mm,
                    camera_point_mm=runtime_log["camera_point_mm"],
                    robot_point_mm=runtime_log["robot_point_mm"],
                    side=side,
                    height=height,
                    result="motion_error",
                    shot_dir=runtime_log["shot_dir"],
                    memo=f"{type(e).__name__}: {e}",
                )
                runtime_log["error_logged"] = True
            raise
        
        # after_retrieval で既に撮影姿勢へ復帰済み
        shelf_manager.received = False
        memo = 0

        if attempt_log is not None and attempt_log.row["retrieval_status"] == "in_progress":
            attempt_log.row["retrieval_status"] = "success"

        write_log(
            config=config,
            book_name=book_name,
            shelf_id=shelf_id,
            roll_deg=runtime_log["roll_deg"],
            estimated_book_width_mm=runtime_log[
                "estimated_book_width_mm"
            ],
            master_book_width_mm=master_book_width_mm,
            camera_point_mm=runtime_log["camera_point_mm"],
            robot_point_mm=runtime_log["robot_point_mm"],
            side=side,
            height=height,
            result="success",
            shot_dir=runtime_log["shot_dir"],
            memo=memo,
        )

        print(
            "[CAPTURE LOOP] sequence done "
            "-> capture pose restored -> next book"
        )

        done_msg = Bool()
        done_msg.data = True
        done_pub.publish(done_msg)
        rclpy.spin_once(node, timeout_sec=0.1)

        return book_width

    except Exception as e:
        if attempt_log is not None:
            attempt_log.fail("fatal_error", f"{type(e).__name__}: {e}")
        print("Abort sequence due to exception")
        traceback.print_exc()

        # Avoid a duplicate fatal row when XArmMonitor already wrote safe_stop.
        if not runtime_log["error_logged"]:
            try:
                write_log(
                    config=config,
                    book_name=book_name,
                    shelf_id=shelf_id,
                    roll_deg=runtime_log["roll_deg"],
                    estimated_book_width_mm=runtime_log[
                        "estimated_book_width_mm"
                    ],
                    master_book_width_mm=master_book_width_mm,
                    camera_point_mm=runtime_log["camera_point_mm"],
                    robot_point_mm=runtime_log["robot_point_mm"],
                    side=side,
                    height=height,
                    result="fatal_error",
                    shot_dir=runtime_log["shot_dir"],
                    memo=f"{type(e).__name__}: {e}",
                )
            except Exception as log_exc:
                print(f"[CSV LOG ERROR] fatal logging failed: {log_exc}")

        if HandMotors_retrieval is not None:
            try:
                HandMotors_retrieval.disable_torque(
                    HandBook_retrieval.GRIPPER_ID
                )
                HandMotors_retrieval.close_port()
            except Exception:
                pass
        # The existing SIGINT handler uses os._exit, bypassing finally blocks.
        # Hand off copies after existing log/cleanup writers, without delaying stop.
        if attempt_log is not None:
            attempt_log.finish(background=True, wait_for_exit=True)
        os.kill(os.getpid(), signal.SIGINT)
        return None

    finally:
        if attempt_log is not None:
            diagnostics = getattr(arm, '_experiment_insert_diagnostics', None)
            if diagnostics is not None:
                attempt_log.entry['details']['insert_diagnostics'] = diagnostics
            pending_error = sys.exc_info()[1]
            if pending_error is not None:
                attempt_log.fail("interrupted", f"{type(pending_error).__name__}: {pending_error}")
            attempt_log.finish()

        
def main():
    config = load_config(CONFIG_PATH)
    print(f"[CONFIG] loaded: {config['_config_path']}")
    print(
        "[CONFIG] retrieval log: "
        f"{experiment_logs.log_path('retrieval_log.csv')}"
    )

    # ==============================
    # マスターデータ読み込み
    # ==============================
    master_file = _resolve_config_relative_path(
        config,
        config["books"]["master_file"],
    )
    print(f"[MASTER] loaded: {master_file}")
    with master_file.open("r", encoding="utf-8") as f:
        books_master = json.load(f)
    _EXPERIMENT.register_master(books_master, MAX_CURRENT_INSERT_ATTEMPTS)

    retrieved_book_width_list = [0.0]

    # ==============================
    # ROS2 初期化
    # ==============================
    rclpy.init()

    # ==============================
    # メイン制御ノード
    # ==============================
    node = rclpy.create_node("book_retrieval_main")

    # /retrieval_done
    done_pub = node.create_publisher(
        Bool,
        "/retrieval_done",
        10,
    )

    # ==============================
    # /retrieval_system_ready
    # ==============================
    ready_qos = QoSProfile(
        depth=1,
    )

    ready_qos.reliability = (
        ReliabilityPolicy.RELIABLE
    )

    ready_qos.durability = (
        DurabilityPolicy.TRANSIENT_LOCAL
    )

    system_ready_pub = node.create_publisher(
        Bool,
        "/retrieval_system_ready",
        ready_qos,
    )

    XARM_HOST = config["robot"]["xarm"]["host"]

    arm = XArm7(
        node=node,
        host=XARM_HOST,
    )
    globals()["arm"] = arm
    _EXPERIMENT.bind_hardware(arm)
    # ★ MultiThreadedExecutor 推奨
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    monitor = XArmMonitor(arm)
    # ==============================
    # リニアリフト
    # ==============================
    tp = TargetPublisher()
    executor.add_node(tp)

    # ==================================================
    # 撮影姿勢固定ループ用
    # WaypointPlayerNodeは作らない。
    # → /navigation_goal_final が来てもxArmを動かさない。
    # ==================================================
    shelf_manager = ShelfIDManager(node)

    # Dynamixelは全書籍で1回だけ初期化
    HandMotors_retrieval = HandBook_retrieval.init_dynamixels()
    globals()['_formal_hand'] = HandMotors_retrieval
    _EXPERIMENT.bind_hardware(arm, HandMotors_retrieval,
                              HandBook_retrieval.GRIPPER_ID, HandBook_retrieval.VELOCITY_THRESHOLD)
    print("[DXL] initialized for capture-loop mode")

    # Enter後に正規の出庫撮影姿勢へ移動し、
    # 到達後の実TCP姿勢を全書籍共通の撮影基準姿勢として保存する。
    print("")
    print("========================================")
    print("[CAPTURE LOOP MODE]")
    print("Enterを押すと出庫撮影姿勢へ移動します。")
    print("撮影姿勢への移動完了後、自動で認識を開始します。")
    print("========================================")

    print("[CAPTURE START] moveJ_to_capture_right_strage")
    ret = arm.moveJ_to_capture_right_strage(
        asynchronous=False
    )
    print(
        "[CAPTURE START] "
        f"moveJ_to_capture_right_strage ret={ret}"
    )

    if ret != 0:
        raise RuntimeError(
            "撮影姿勢への移動に失敗しました: "
            f"ret={ret}"
        )
    # 入庫ROCと共通のZ補正は初回だけ適用する。
    # 補正後のTCPを保存し、ループ中はその絶対姿勢へ復帰する。
    ret = arm.moveL_z_offset(
        z_offset=STORAGE_CAPTURE_Z_OFFSET_MM,
        asynchronous=False,
    )
    if ret != 0:
        raise RuntimeError(f"Z下降失敗: ret={ret}")

    time.sleep(0.5)

    capture_home_pose = np.asarray(
        arm.get_tcp_pose(is_radian=True),
        dtype=np.float64,
    ).reshape(6).tolist()
    # MoveJ完了直後の実姿勢を取得する前に少し安定待ち
    time.sleep(0.5)

    capture_home_pose = np.asarray(
        arm.get_tcp_pose(is_radian=True),
        dtype=np.float64,
    ).reshape(6).tolist()

    print(
        "[CAPTURE HOME] "
        f"X={capture_home_pose[0]:.2f}, "
        f"Y={capture_home_pose[1]:.2f}, "
        f"Z={capture_home_pose[2]:.2f} mm, "
        f"Roll={np.degrees(capture_home_pose[3]):.2f}, "
        f"Pitch={np.degrees(capture_home_pose[4]):.2f}, "
        f"Yaw={np.degrees(capture_home_pose[5]):.2f} deg"
    )

    # ==================================================
    # 固定撮影姿勢モード
    # lift height は無視する。
    # xArmも上下機構も現在位置を基準として使用する。
    # sideだけは全書籍で同一か確認する。
    # ==================================================
    resolved_shelves = [
        (
            b["bookshelf_ID"],
            *shelf_manager.resolve_shelf_id(b["bookshelf_ID"]),
        )
        for b in books_master
    ]

    unique_sides = {
        item[1]
        for item in resolved_shelves
    }

    if len(unique_sides) != 1:
        raise RuntimeError(
            "CAPTURE LOOP MODEでは全書籍を同一sideにしてください。 "
            f"sides={sorted(unique_sides)}"
        )

    print(
        "[CAPTURE LOOP CHECK] "
        f"side={next(iter(unique_sides))}, "
        "lift height = IGNORE"
    )
    # ==============================
    # 出庫システム READY
    # ==============================
    ready_msg = Bool()
    ready_msg.data = True

    system_ready_pub.publish(
        ready_msg
    )

    node.get_logger().info(
        "========================================"
    )

    node.get_logger().info(
        "/retrieval_system_ready = true"
    )

    node.get_logger().info(
        "Capture-loop system READY"
    )

    node.get_logger().info(
        "========================================"
    )

    input("Enter: 撮影姿勢へ移動して認識を開始 ")
    # ==============================
    # メインループ
    # ==============================
    try:
        while not _EXPERIMENT.complete:
            book_index = _EXPERIMENT.cursor["book_index"]
            _EXPERIMENT.current_book_index = book_index
            b = books_master[book_index]
            book_width_offset = sum(retrieved_book_width_list)

            node.get_logger().info(
                "========================================"
            )
            node.get_logger().info(
                f"[CAPTURE LOOP] book={book_index + 1}/{len(books_master)} "
                f"name={b.get('book_name')!r}"
            )
            node.get_logger().info(
                "========================================"
            )

            retrieved_book_width = main_sequence(
                config=config,
                book_name=b["book_name"],
                barcode_number=b["ISBN_number"],
                bookshelf_ID=b["bookshelf_ID"],
                book_width_offset=book_width_offset,
                master_book_width_mm=_optional_float(b.get("book_width")),
                tp=tp,
                node=node,
                arm=arm,
                executor=executor,
                shelf_manager=shelf_manager,
                monitor=monitor,
                done_pub=done_pub,
                capture_home_pose=capture_home_pose,
                HandMotors_retrieval=HandMotors_retrieval,
            )

            if retrieved_book_width is None:
                node.get_logger().error(
                    "Fatal error detected. Stop processing further books."
                )
                raise ExperimentHalt('Main sequence failed; worker exit is not normal')

            retrieved_book_width_list.append(retrieved_book_width)

    except KeyboardInterrupt:
        node.get_logger().warn("Interrupted by user")
        raise

    finally:
        # Preserve the cleanup order, attempt all steps, and propagate failures.
        cleanup_main(_EXPERIMENT.root, HandMotors_retrieval,
                     HandBook_retrieval.GRIPPER_ID, tp, node, rclpy)


if __name__ == '__main__':
    def run_experiment():
        global _EXPERIMENT, _sam3_service_session
        _EXPERIMENT = Session(
            _experiment_root,
            abort_worker_fn=lambda: os.kill(os.getpid(), signal.SIGINT),
        )
        _EXPERIMENT.preflight()
        configure(_EXPERIMENT)
        experiment_logs.configure(_experiment_root)
        experiment_ocr_client.configure_owner(_experiment_root)
        _sam3_service_session = Sam3ServiceSession()
        with _sam3_service_session:
            record_service_state(_experiment_root, _sam3_service_session)
            main()
    try:
        worker_lifecycle(run_experiment, experiment_ocr_client.shutdown_ocr_worker,
                         _experiment_root)
    except ExperimentHalt as exc:
        print(f'[EXPERIMENT] stopped with an unfinished/saving result: {exc}')
        raise SystemExit(2)
    except ShutdownError as exc:
        print(f'[EXPERIMENT SHUTDOWN FAILED] {exc}', file=sys.stderr, flush=True)
        raise SystemExit(2)
