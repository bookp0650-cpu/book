import os

# ============================================================
# GPUメモリ管理
# ============================================================

# PaddleOCRを常駐させない。
# 1回の認識が終わったらOCR workerを終了し、
# OCRモデルが使用していたGPUメモリを解放する。
os.environ["BOOK_OCR_RELOAD_EACH_SEQUENCE"] = "1"

# GPUメモリ最適化:
# SAM3はGPU、PaddleOCRはCPUで実行する。
# OCRとSAM3は並列のままでよい。
os.environ["BOOK_OCR_DEVICE"] = "gpu"

# GPUモードへ戻した場合のキャッシュ解放用
os.environ["BOOK_OCR_GPU_SAFE"] = "1"


from xarm7.control.xarm7 import XArm7, CAPTURE_RIGHT
from storage.config import STORAGE_CAPTURE_Z_OFFSET_MM

from rs_d435i.get_book_position import GetBookSpinePosition

import Dynamixel_win_pro_hand_book.HandBook_Retrieval as HandBook_retrieval
import Dynamixel_win_pro_hand_book.HandBook_Storage as HandBook_storage

from pathlib import Path
from typing import Any, cast

from detection.pro_handbook.sam3_runtime.integration_service_manager import (
    Sam3ServiceSession,
)
from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width import (
    CAPTURES_DIR as RETRIEVAL_CAPTURES_DIR,
    run_capture_and_pca_sam3_refined_sam2_width,
)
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
from xarm7.control.tracking import ReachingBookTracker
from xarm7.control.tracking import (
    HANDEYE_JSON_PATH, HANDEYE_KEY_FOR_TCP_FROM_CAMERA,
)
from scipy.spatial.transform import Rotation
from datetime import datetime
from std_msgs.msg import Bool
import yaml
import ezodf
from retrieval_experiment_logging import _RetrievalAttemptLog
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



SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = "/home/book/pro_book_SAM3/pro_hand_book_python/Retrieval_integration.yaml"

# J1電流閾値を検知した場合の最大試行回数（初回を含む）
# 4回すべて失敗した場合は、その本を失敗扱いにして次の本へ進む。
MAX_CURRENT_INSERT_ATTEMPTS = 4
# Reprojection Y correction (mm) after reaching; verify physical sign on a free-space test.
REPROJECTION_MAX_Y_CORRECTION_MM = 20.0  # Larger error => ABORT, never silently clip.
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
        return None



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
    """retrieval_log.odsへ出庫結果を1行追記する。"""

    log_file = _resolve_config_relative_path(
        config,
        config["paths"]["log"]["retrieval"],
    )

    if not log_file.exists():
        raise FileNotFoundError(
            f"ODSログファイルが見つかりません: {log_file}"
        )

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

    # ODSを開く
    document = ezodf.opendoc(str(log_file))

    if len(document.sheets) == 0:
        raise RuntimeError(
            f"ODS内にシートがありません: {log_file}"
        )

    # YAMLにretrieval_sheetがあればそのシートを使用
    sheet_name = (
        config.get("paths", {})
        .get("log", {})
        .get("retrieval_sheet")
    )

    if sheet_name:
        try:
            sheet = document.sheets[sheet_name]
        except KeyError:
            raise KeyError(
                f"ODS内にシート '{sheet_name}' がありません。"
                f"シート一覧: {list(document.sheets.names())}"
            )
    else:
        # 指定がない場合は一番左のシート
        sheet = document.sheets[0]

    required_columns = len(LOG_HEADER)

    # 18列未満なら列を追加
    if sheet.ncols() < required_columns:
        sheet.append_columns(
            required_columns - sheet.ncols()
        )

    # 行が存在しない場合
    if sheet.nrows() == 0:
        sheet.append_rows(1)

    # シートが完全に空なら1行目へヘッダを書く
    first_row_values = [
        sheet[0, col].value
        for col in range(required_columns)
    ]

    if not any(
        value is not None and str(value).strip() != ""
        for value in first_row_values
    ):
        for col, header in enumerate(LOG_HEADER):
            sheet[0, col].set_value(header)

    # 最後のデータ行の次を取得
    target_row = _find_next_ods_row(
        sheet,
        required_columns,
    )

    # 足りない行を追加
    if target_row >= sheet.nrows():
        sheet.append_rows(
            target_row - sheet.nrows() + 1
        )

    # 18列を書き込む
    for col, value in enumerate(row):
        sheet[target_row, col].set_value(
            _ods_safe_value(value)
        )

    # 元ファイルへ保存
    document.save()

    print(f"[ODS LOG] saved: result={result}")
    print(f"[ODS LOG] path: {log_file}")
    print(f"[ODS LOG] sheet: {sheet.name}")
    print(f"[ODS LOG] row: {target_row + 1}")
    print(
        "[ODS LOG] width: "
        f"estimated={estimated}, master={master}, error={error}"
    )
    print(f"[ODS LOG] camera XYZ [mm]: {camera_xyz}")
    print(f"[ODS LOG] robot XYZ [mm]: {robot_xyz}")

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
    if abs(y_projection) < REPROJECTION_Y_AXIS_MIN_ALIGNMENT:
        raise RuntimeError(f'Camera +X not aligned with robot Y (Y component={y_projection:.3f}); correction cancelled')

    # Positive TCP-vs-book display gap -> move TCP in camera +X.
    delta_y_mm = float(magnitude_signed_mm * (1 if y_projection > 0 else -1))
    if abs(delta_y_mm) > REPROJECTION_MAX_Y_CORRECTION_MM:
        raise RuntimeError(f'Reprojection correction {delta_y_mm:+.2f} mm exceeds {REPROJECTION_MAX_Y_CORRECTION_MM:.1f} mm limit')
    return {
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
                attempt_log.fail("safe_stop", str(msg))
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
        first_recognition_robot_y_mm = None

        # 本正面へ移動したときのY
        reaching_y_mm = None

        # 連続実験なので手動の「本に傾きをつける」待ちは行わない。

        try:
            # 右側書架では、電流閾値を検知した場合に撮影姿勢へ戻り、
            # 同じ本の認識からやり直す。
            for insert_attempt in range(1, MAX_CURRENT_INSERT_ATTEMPTS + 1):
                attempt_log = _RetrievalAttemptLog(book_name, insert_attempt, RETRIEVAL_CAPTURES_DIR)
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

                # ================== 認識 ==================
                print("認識開始")
                start = time.perf_counter()

                try:
                    roll, p_xmax, book_width, shot_dir = (
                        run_capture_and_pca_sam3_refined_sam2_width(
                            query=book_name,
                            sam_device="gpu",
                            target_height_m=0.09,
                            shot_dir=shot_dir,
                        )
                    )

                    if roll is None:
                        raise RuntimeError(
                            "Recognition failed: roll is None"
                        )
                    roll = _require_float(roll, "roll")

                    shot_dir = Path(shot_dir)

                    runtime_log["roll_deg"] = float(np.degrees(roll))
                    runtime_log["estimated_book_width_mm"] = float(book_width)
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
                    shelf_manager.received = False

                    done_msg = Bool()
                    done_msg.data = True
                    done_pub.publish(done_msg)
                    rclpy.spin_once(node, timeout_sec=0.1)
                    return 0.0

                end = time.perf_counter()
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
                
                # ================== SAM3 -> RealSense tracking ==================
                # tracking.py reads the original SAM3 RGB, candidate NPZ masks
                # and the final.png target marker directly from shot_dir.
                # Tracking supplies the reprojection measurement for Y correction.
                tracker = None
                attempt_log.row["correction_status"] = "tracking_failed"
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

                # トラッカーを維持したままY補正を2回実施する（入庫と同じ計測方式）。
                print('[REACHING] 自動開始 → 計測1 → Y補正1 → 再計測2 → Y補正2')
                tracker_stopped = False
                correction_passes = []
                try:
                    if not callable(getattr(tracker, 'measure', None)):
                        raise RuntimeError('tracking.py does not support measure(); insertion cancelled')
                    safe_motion(
                        lambda: arm.move_to_target_xyz_and_roll(
                            p_robot_mm=p_robot_mm,
                            d_roll_rad=_require_float(roll, 'roll'),
                            side=side,
                        ),
                        monitor,
                        'insertz_before',
                    )
                    if runtime_log['safe_stop_logged'] or not rclpy.ok():
                        raise RuntimeError('Reaching cancelled; insertion cancelled')

                    HandBook_retrieval.open_until_width(
                        HandMotors_retrieval, book_width, gravity=False,
                    )
                    initial_pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
                    if not np.all(np.isfinite(initial_pose)):
                        raise RuntimeError('Invalid initial TCP pose')
                    reaching_y_mm = float(initial_pose[1])
                    initial_y = reaching_y_mm
                    correction_dir = Path(shot_dir) / 'tracking' / 'reprojection_corrections'
                    correction_dir.mkdir(parents=True, exist_ok=True)
                    total_commanded_dy = 0.0
                    total_calculation_time = 0.0
                    total_motion_time = 0.0
                    any_motion = False
                    aggregate = None

                    for pass_index in (1, 2):
                        if runtime_log['safe_stop_logged'] or not rclpy.ok():
                            raise RuntimeError('Correction cancelled; insertion cancelled')
                        attempt_log.row['correction_status'] = 'tracking_failed'
                        if pass_index == 1:
                            # 計測のみ。トラッカーは停止しない。
                            tracking_result = tracker.measure()
                        else:
                            # 1回目の補正後に新しい画像で再計測し、追跡を終了する。
                            tracking_result = tracker.stop()
                            if tracker._thread is not None and tracker._thread.is_alive():
                                raise RuntimeError('Tracking worker did not stop')
                            tracker_stopped = True
                            attempt_log.row['tracking_time_s'] = time.perf_counter() - tracking_started
                        if not isinstance(tracking_result, dict) or tracking_result.get('error'):
                            raise RuntimeError(f'Tracking failed: {tracking_result}')
                        measurement = tracking_result.get('reference_measurement') or {}
                        if measurement.get('mean_absolute_perpendicular_distance_mm') is None:
                            raise RuntimeError(f'Tracking measurement failed: {measurement}')
                        if pass_index == 1:
                            attempt_log.row['error_px'] = _optional_float(
                                measurement.get('signed_mean_perpendicular_distance_px'))

                        attempt_log.row['correction_status'] = 'calculation_failed'
                        calculation_started = time.perf_counter()
                        pose = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
                        correction = _plan_tcp_reprojection_y_correction(
                            measurement, recognized_book_roll_deg, pose)
                        calculation_completed = time.perf_counter()
                        total_calculation_time += calculation_completed - calculation_started
                        attempt_log.row['correction_calculation_time_s'] = total_calculation_time
                        if pass_index == 1:
                            attempt_log.row['tracking_to_correction_time_s'] = calculation_completed - tracking_started
                        dy = float(correction['delta_robot_y_mm'])
                        correction.update({
                            'pass_index': pass_index,
                            'planning_pose_mm_rad': pose.tolist(),
                            'status': 'planned',
                        })
                        correction_passes.append(correction)
                        if aggregate is None:
                            aggregate = dict(correction)
                            aggregate['passes'] = correction_passes
                            aggregate['planning_pose_mm_rad'] = initial_pose.tolist()
                            attempt_log.correction = aggregate
                            attempt_log.before_pose(_sample_tcp_for_experiment(arm))
                        log_path = correction_dir / f'reprojection_y_correction_{pass_index}.json'
                        def save_pass():
                            log_path.write_text(json.dumps(correction, ensure_ascii=False, indent=2), encoding='utf-8')
                            aggregate['delta_robot_y_mm'] = total_commanded_dy
                            aggregate['status'] = attempt_log.row['correction_status']
                            aggregate['passes'] = correction_passes
                            attempt_log.save_correction()

                        try:
                            # 2回に増やしても、元の開始位置からの安全上限は10 mmのまま。
                            if abs(float(pose[1]) - initial_y) > REPROJECTION_MAX_Y_CORRECTION_MM or abs(float(pose[1]) + dy - initial_y) > REPROJECTION_MAX_Y_CORRECTION_MM:
                                raise RuntimeError('Cumulative Y correction exceeds original safety limit')
                            attempt_log.row['correction_status'] = 'planned'
                            save_pass()
                            print(f'[TRACK MEASURE {pass_index}/2] TCP-book gap={correction["signed_tcp_to_book_perpendicular_mm"]:+.2f} mm, base-Y correction={dy:+.2f} mm')

                            if abs(dy) >= REPROJECTION_MIN_CORRECTION_MM:
                                if runtime_log['safe_stop_logged'] or not rclpy.ok():
                                    raise RuntimeError('Correction cancelled before motion')
                                target = pose.copy()
                                target[1] += dy
                                move_ok = False
                                def correction_move():
                                    nonlocal move_ok, total_commanded_dy, total_motion_time, any_motion
                                    attempt_log.motion_called = True
                                    attempt_log.motion_completed = False
                                    any_motion = True
                                    total_commanded_dy += dy
                                    attempt_log.row['commanded_delta_y_mm'] = total_commanded_dy
                                    motion_started = time.perf_counter()
                                    result = arm._moveL(
                                        target.tolist(),
                                        velocity=REPROJECTION_MOVE_VELOCITY_MM_S,
                                        acceleration=REPROJECTION_MOVE_ACCELERATION_MM_S2,
                                        asynchronous=False,
                                    )
                                    total_motion_time += time.perf_counter() - motion_started
                                    move_ok = result is not False and not (
                                        isinstance(result, int) and not isinstance(result, bool) and result != 0)
                                    return result
                                safe_motion(correction_move, monitor, 'tcp_reprojection_y_correction')
                                actual = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
                                if not np.all(np.isfinite(actual)):
                                    raise RuntimeError('Invalid TCP pose after Y correction')
                                attempt_log.after_pose(actual)
                                correction['pose_after_mm_rad'] = actual.tolist()
                                correction['actual_delta_robot_y_mm'] = float(actual[1] - pose[1])
                                if not move_ok or runtime_log['safe_stop_logged'] or not rclpy.ok():
                                    raise RuntimeError('Y correction did not complete; insertion cancelled')
                                if abs(float(actual[1]) - initial_y) > REPROJECTION_MAX_Y_CORRECTION_MM:
                                    raise RuntimeError('Actual cumulative Y correction exceeds safety limit')
                                if np.linalg.norm(actual[:3] - target[:3]) > 1.5:
                                    raise RuntimeError('Y correction target mismatch')
                                attempt_log.motion_completed = True
                                attempt_log.row['correction_motion_time_s'] = total_motion_time
                                reaching_y_mm = float(actual[1])
                                correction['status'] = 'completed'
                                attempt_log.row['correction_status'] = 'completed'
                            else:
                                correction['status'] = 'skipped_below_threshold'
                                correction['pose_after_mm_rad'] = pose.tolist()
                                correction['actual_delta_robot_y_mm'] = 0.0
                                reaching_y_mm = float(pose[1])
                                attempt_log.row['correction_status'] = 'completed' if any_motion else 'skipped_below_threshold'
                                print(f'[REPROJECTION CORRECTION {pass_index}/2] below minimum; no motion')
                            print(f'[REPROJECTION CORRECTION {pass_index}/2] status={correction["status"]}')
                        except Exception as correction_exc:
                            correction['status'] = 'failed'
                            correction['error'] = str(correction_exc)
                            attempt_log.row['correction_status'] = 'failed'
                            attempt_log.row['correction_motion_time_s'] = None
                            attempt_log.motion_completed = False
                            raise
                        finally:
                            save_pass()

                    attempt_log.row['commanded_delta_y_mm'] = total_commanded_dy
                    aggregate['actual_delta_robot_y_mm'] = reaching_y_mm - initial_y
                    aggregate['completed_passes'] = 2
                    attempt_log.save_correction()
                    if runtime_log['safe_stop_logged'] or not rclpy.ok():
                        raise RuntimeError('Correction sequence cancelled; insertion cancelled')
                    print('[REPROJECTION CORRECTION] two measurements completed; proceed to insertion')
                finally:
                    # 途中で例外が発生してもトラッカーを停止する。
                    if not tracker_stopped:
                        try:
                            tracker.stop()
                            if tracker._thread is not None and tracker._thread.is_alive():
                                raise RuntimeError('Tracking worker did not stop during cleanup')
                        except Exception as cleanup_exc:
                            print(f'[TRACK CLEANUP ERROR] {cleanup_exc}')

                # ================== 挿入・取り出し ==================
                # 連続実験なので手動Enter待ちは行わない
                time.sleep(1.0)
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

                    if not insert_result["ok"]:
                        reason = insert_result.get(
                            "reason",
                            "unknown",
                        )

                        if reason == "current_threshold":
                            attempt_log.fail("current_threshold", "J1 current threshold detected")
                            print(
                                "[RETRY] J1電流閾値を検知。"
                                "後退した再撮影位置から"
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

                            # forループの先頭へ戻り、
                            # TCP高さ補正→同じ本の認識を再実行する。
                            attempt_log.finish()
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

                            shelf_manager.received = False

                            done_msg = Bool()
                            done_msg.data = True
                            done_pub.publish(done_msg)

                            rclpy.spin_once(
                                node,
                                timeout_sec=0.1,
                            )

                            return 0.0

                        attempt_log.finish()
                        continue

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
                    HandBook_retrieval.grasp(
                        HandMotors_retrieval
                    )
                    safe_motion(
                        lambda: arm.moveL_post_grasp_left(),
                        monitor,
                        "retreave_left",
                    )

                # 挿入・取り出し成功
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
            attempt_log.finish(background=True)
        os.kill(os.getpid(), signal.SIGINT)
        return None

    finally:
        if attempt_log is not None:
            pending_error = sys.exc_info()[1]
            if pending_error is not None:
                attempt_log.fail("interrupted", f"{type(pending_error).__name__}: {pending_error}")
            attempt_log.finish()

        
def main():
    config = load_config(CONFIG_PATH)
    print(f"[CONFIG] loaded: {config['_config_path']}")
    print(
        "[CONFIG] retrieval log: "
        f"{_resolve_config_relative_path(config, config['paths']['log']['retrieval'])}"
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

    #input("Enter: 撮影姿勢へ移動して認識を開始 ")
    # ==============================
    # メインループ
    # ==============================
    try:
        for book_index, b in enumerate(books_master):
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
                break

            retrieved_book_width_list.append(retrieved_book_width)

    except KeyboardInterrupt:
        node.get_logger().warn("Interrupted by user")

    finally:
        # ==============================
        # 終了処理（順番大事）
        # ==============================
        node.get_logger().info("Shutting down nodes...")

        try:
            HandMotors_retrieval.disable_torque(
                HandBook_retrieval.GRIPPER_ID
            )
        except Exception:
            pass

        try:
            HandMotors_retrieval.close_port()
        except Exception:
            pass

        try:
            tp.destroy_node()
        except Exception:
            pass

        try:
            node.destroy_node()
        except Exception:
            pass

        rclpy.shutdown()


if __name__ == '__main__':
    _sam3_service_session = Sam3ServiceSession()
    with _sam3_service_session:
        main()
