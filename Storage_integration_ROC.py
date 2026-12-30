"""ROC recognition followed by the canonical 0911 storage motion.

ROC owns capture, GT/artificial-mask geometry, and target selection.  Once the
target is frozen, all motion primitives, constants, waits, and safety checks
come from :mod:`Storage_by_Detection0911`; no recognition is re-run here.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import time
import numpy as np
import sys
import traceback
import threading
from contextlib import redirect_stdout, redirect_stderr
import Storage_by_Detection0911 as storage_0911
from Dynamixel_win_pro_hand_book.spacer_virtual_tcp import (
    calculate_spacer_tip_position_robot,
)

from storage.motion import (
    validate_spacer_virtual_tcp_runtime_configuration,
    _read_spacer_virtual_tcp_state,
    _spacer_virtual_tcp_status_record,
    _record_left_tilted_virtual_tcp_rotation,
    _save_storage_0911_motion_log,
    move_storage_0911_absolute_approach,
    move_storage_0911_relative_x,
    require_sp_lin_retraction_confirmed,
)

from storage.planner import (
    validate_storage_0911_depth_constants,
    build_storage_0911_depth_plan,
    apply_tilted_reach_y_correction,
)

from xarm7.control.xarm_monitor import assert_xarm_normal
from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm
from storage.planner import (
    build_tilted_book_high_reach_target_robot,
)

from storage.models import (
    TriangularSpacerGeometry,
    TriangularForwardPlan,
    StorageSpacerPlan,
)

from storage.config import (
    # 書籍・スペーサ基本設定
    SPACER_EFFECTIVE_LENGTH_MM,
    # アーム位置・姿勢補正
    STORAGE_CAPTURE_Z_OFFSET_MM,
    LEFT_BOOK_LATERAL_SHIFT_MM,
    # 撮影・認識
    STORAGE_CAPTURE_ROOT,
    AUTO_RUN,
    STORAGE_TERMINAL_LOG_FILENAME,
    # ハンド・スペーサ制御
    SPACER_ROTATION_START_DELAY_SEC,
    SPACER_ROTATION_RESET_ADVANCE_SEC,
    SPACER_ROTATION_RESET_BASE_WAIT_SEC,
    SPACER_RESET_OVERSHOOT_DEG,
    SPACER_ROTATION_RESET_WAIT_SEC,
    SPACER_EXPANSION_WAIT_SEC,
    ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC,
    STORAGE_PRE_INSERT_YAW_DEG,
    LEFT_BOOK_TILTED_REACH_PITCH_DEG,
    RIGHT_TILTED_INSERT_Y_MM,
    STORAGE_INSERT_XYZ_TOLERANCE_MM,
    STORAGE_INSERT_YAW_TOLERANCE_DEG,
    LEFT_TILTED_PRE_INSERT_YAW_VELOCITY_MM_S,
    LEFT_TILTED_PRE_INSERT_YAW_ACCELERATION_MM_S2,
    # リーチング・入庫深さ
    TCP_TO_BOOK_REAR_MM,
    APPROACH_BACKOFF_MM,
    INSERT_WITH_SPACER_MM,
    FINAL_BOOK_PUSH_MM,
    STORAGE_POST_RELEASE_RETREAT_X_MM,
    STORAGE_POST_RELEASE_LOWER_Z_MM,
    STORAGE_RELEASE_LOWER_Z_MM,
    # 入庫時の速度・加速度
    TILTED_SPACER_INSERT_VELOCITY_MM_S,
    TILTED_SPACER_INSERT_ACCELERATION_MM_S2,
    FINAL_BOOK_PUSH_VELOCITY_MM_S,
    FINAL_BOOK_PUSH_ACCELERATION_MM_S2,
    # 実行・安全設定
    ENABLE_XARM_LATERAL_CORRECTION,
    ENABLE_SPACER_VIRTUAL_TCP,
    SPACER_VIRTUAL_TCP_GEOMETRY,
    XARM_HOST,
    SHUTDOWN_SETTLE_WAIT_SEC,
    XARM_MOTION_DONE_TIMEOUT_SEC,
    XARM_MOTION_IDLE_CONFIRM_SEC,
    XARM_MOTION_POLL_INTERVAL_SEC,
)

# Motion source of truth.  Capture/recognition settings above remain ROC-owned;
# only post-target motion names are rebound to the exact current 0911 module.
validate_storage_0911_depth_constants = (
    storage_0911.validate_storage_0911_depth_constants
)
validate_spacer_virtual_tcp_runtime_configuration = (
    storage_0911.validate_spacer_virtual_tcp_runtime_configuration
)
_read_spacer_virtual_tcp_state = storage_0911._read_spacer_virtual_tcp_state
_spacer_virtual_tcp_status_record = storage_0911._spacer_virtual_tcp_status_record
_record_left_tilted_virtual_tcp_rotation = (
    storage_0911._record_left_tilted_virtual_tcp_rotation
)
_save_storage_0911_motion_log = storage_0911._save_storage_0911_motion_log
move_storage_0911_absolute_approach = (
    storage_0911.move_storage_0911_absolute_approach
)
move_storage_0911_relative_x = storage_0911.move_storage_0911_relative_x
move_storage_0911_tilted_lower = storage_0911.move_storage_0911_tilted_lower
execute_right_tilted_support_plan = storage_0911.execute_right_tilted_support_plan
reset_spacer_rotation_before_linear_retraction = (
    storage_0911.reset_spacer_rotation_before_linear_retraction
)
should_use_right_tilted_sp_lin_partial_expansion = (
    storage_0911.should_use_right_tilted_sp_lin_partial_expansion
)
build_storage_0911_depth_plan = storage_0911.build_storage_0911_depth_plan
apply_tilted_reach_y_correction = storage_0911.apply_tilted_reach_y_correction
build_tilted_book_high_reach_target_robot = (
    storage_0911.build_tilted_book_high_reach_target_robot
)

AUTO_RUN = storage_0911.AUTO_RUN
ENABLE_XARM_LATERAL_CORRECTION = storage_0911.ENABLE_XARM_LATERAL_CORRECTION
ENABLE_SPACER_VIRTUAL_TCP = storage_0911.ENABLE_SPACER_VIRTUAL_TCP
SPACER_VIRTUAL_TCP_GEOMETRY = storage_0911.SPACER_VIRTUAL_TCP_GEOMETRY
LEFT_BOOK_LATERAL_SHIFT_MM = storage_0911.LEFT_BOOK_LATERAL_SHIFT_MM
SPACER_ROTATION_START_DELAY_SEC = storage_0911.SPACER_ROTATION_START_DELAY_SEC
SPACER_ROTATION_RESET_ADVANCE_SEC = storage_0911.SPACER_ROTATION_RESET_ADVANCE_SEC
SPACER_ROTATION_RESET_BASE_WAIT_SEC = (
    storage_0911.SPACER_ROTATION_RESET_BASE_WAIT_SEC
)
SPACER_ROTATION_RESET_WAIT_SEC = storage_0911.SPACER_ROTATION_RESET_WAIT_SEC
ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC = storage_0911.ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC
TCP_TO_BOOK_REAR_MM = storage_0911.TCP_TO_BOOK_REAR_MM
APPROACH_BACKOFF_MM = storage_0911.APPROACH_BACKOFF_MM
INSERT_WITH_SPACER_MM = storage_0911.INSERT_WITH_SPACER_MM
FINAL_BOOK_PUSH_MM = storage_0911.FINAL_BOOK_PUSH_MM


class FrozenTcpArm:
    """Use the saved capture-time TCP for camera-to-robot conversion."""

    def __init__(self, arm: Any, tcp_pose: Any) -> None:
        self._arm = arm
        self._tcp_pose = np.asarray(
            tcp_pose,
            dtype=np.float64,
        ).reshape(6).copy()

    def get_tcp_pose(self, is_radian: bool = True) -> list[float]:
        pose = self._tcp_pose.copy()
        if not is_radian:
            pose[3:6] = np.degrees(pose[3:6])
        return pose.tolist()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._arm, name)


def log_triangular_spacer_geometry(
    geometry: TriangularSpacerGeometry,
    *,
    selected_space_width_info: dict[str, Any] | None = None,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE TRIANGULAR SPACER GEOMETRY]")
    print(f"classification = {geometry.classification}")
    print(f"real-world tilted side = {geometry.real_world_tilted_side}")
    print(f"book width = {geometry.book_width_mm:.2f} mm")
    print(f"storage clearance = {geometry.clearance_mm:.2f} mm")
    print(
        "base required opening = "
        f"{geometry.base_required_opening_mm:.2f} mm"
    )
    print(
        "triangular extra opening calibration = "
        f"{geometry.triangular_extra_opening_mm:.2f} mm"
    )
    print(
        "calibrated required opening = "
        f"{geometry.calibrated_required_opening_mm:.2f} mm"
    )
    print(f"book height = {geometry.book_height_mm:.2f} mm")
    print(
        "spacer contact height = "
        f"{geometry.spacer_contact_height_mm:.2f} mm"
    )
    print(
        "boundary tilt from vertical = "
        f"{geometry.boundary_tilt_deg:.2f} deg"
    )
    print(
        "spacer axis offset from held-book right edge = "
        f"{geometry.spacer_axis_right_of_held_book_right_edge_mm:.2f} mm"
    )
    print(
        "geometry offset angle = "
        f"{geometry.geometry_offset_angle_deg:.2f} deg"
    )
    print(f"contact angle = {geometry.contact_angle_deg:.2f} deg")
    displacement_label = (
        "selected-space max physical width used for angle"
        if geometry.classification == "triangular_left_tilted"
        else "selected-space max physical width used for angle"
    )
    print(f"{displacement_label} = {geometry.push_displacement_mm:.2f} mm")
    print(
        "spacer effective length = "
        f"{geometry.spacer_effective_length_mm:.2f} mm"
    )
    print(
        "maximum remaining horizontal capacity = "
        f"{geometry.maximum_remaining_horizontal_capacity_mm:.2f} mm"
    )
    print(f"asin argument = {geometry.asin_argument:.6f}")
    print(
        "command angle magnitude = "
        f"{fmt(geometry.command_angle_magnitude_deg)} deg"
    )
    signed = geometry.signed_command_angle_deg
    signed_text = "n/a" if signed is None else f"{signed:+.2f}"
    print(f"signed spacer command = {signed_text} deg")
    print(
        "xArm lateral correction enabled = "
        f"{ENABLE_XARM_LATERAL_CORRECTION}"
    )
    print(f"feasible = {geometry.feasible}")
    print(f"reason = {geometry.reason}")
    if geometry.classification == "triangular_left_tilted":
        plan = geometry.right_tilted_support_plan
        if plan is None:
            raise RuntimeError("RIGHT tilted support plan is missing")
        print("\n[RIGHT-TILTED CONTROL PLAN]")
        print("classification = triangular_left_tilted")
        print("real-world tilted side = RIGHT")
        print(f"alpha from image-left boundary = {plan.boundary_tilt_deg:.2f} deg")
        print(f"contact height h = {plan.contact_height_mm:.2f} mm")
        print(
            "arm total RIGHT movement = 210*sin(abs(alpha)) = "
            f"{plan.arm_right_total_mm:.2f} mm"
        )
        print("arm direction = real-world RIGHT / robot -Y")
        print(f"G_max = {plan.max_space_width_mm:.2f} mm")
        print(f"spacer effective length = {plan.spacer_effective_length_mm:.2f} mm")
        print("SP_ROT angle method = fixed +90 deg")
        print(f"SP_ROT angle = {plan.spacer_angle_deg:+.2f} deg")
        print("SP_ROT direction = same as LEFT tilted / positive")
        print(f"high reach offset = +{plan.high_reach_offset_mm:.2f} mm")
        print("book width used for angle = False")
        print("clearance used for angle = False")
        print("boundary tilt used for SP_ROT angle = True")
    elif geometry.classification == "triangular_right_tilted":
        if selected_space_width_info is None:
            raise RuntimeError(
                "selected-space physical row widths are required for "
                f"{geometry.classification} logging"
            )
        print("\n[STORAGE SPACER GMAX ANGLE]")
        print(f"classification = {geometry.classification}")
        print(
            "real-world tilted side = "
            f"{geometry.real_world_tilted_side}"
        )
        print(
            "selected-space valid row count = "
            f"{selected_space_width_info['valid_row_count']}"
        )
        print(
            "selected-space min width = "
            f"{selected_space_width_info['row_width_min_mm']:.2f} mm"
        )
        print(
            "selected-space median width = "
            f"{selected_space_width_info['row_width_median_mm']:.2f} mm"
        )
        print(
            "G_max = "
            f"{selected_space_width_info['row_width_max_mm']:.2f} mm"
        )
        print(
            "spacer effective length = "
            f"{geometry.spacer_effective_length_mm:.2f} mm"
        )
        print("angle method = fixed +90 deg (G_max is diagnostic)")
        print("angle model = fixed +90 deg; G_max remains diagnostic")
        print(f"raw ratio = G_max / L = {geometry.asin_argument:.6f}")
        print(
            "90-degree saturation = "
            f"{geometry.push_displacement_mm >= geometry.spacer_effective_length_mm}"
        )
        print(
            "angle magnitude = "
            f"{fmt(geometry.command_angle_magnitude_deg)} deg"
        )
        signed = geometry.signed_command_angle_deg
        signed_text = "n/a" if signed is None else f"{signed:+.2f}"
        rotation_sign = (
            "negative" if signed is not None and signed < 0.0 else "positive"
        )
        print(f"rotation sign = {rotation_sign}")
        print(f"command angle = {signed_text} deg")
        print(f"boundary tilt = {geometry.boundary_tilt_deg:.2f} deg")
        print("boundary tilt used for final angle = False")
        print("book width used for final angle = False")
        print("clearance used for final angle = False")
        print("extra opening used for final angle = False")


def log_triangular_forward_plan(plan: TriangularForwardPlan) -> None:
    print("\n[STORAGE PRE-ROTATION FORWARD]")
    print(
        "pre-rotation forward = "
        f"{plan.pre_rotation_forward_mm:.2f} mm"
    )
    print(
        "original total forward = "
        f"{plan.original_total_forward_mm:.2f} mm"
    )
    print(
        "remaining forward after spacer rotation = "
        f"{plan.remaining_forward_mm:.2f} mm"
    )
    print("robot direction = base +X")


def log_storage_spacer_plan(
    plan: StorageSpacerPlan,
    *,
    rectangular_bottleneck_info: dict[str, Any] | None = None,
    selected_space_width_info: dict[str, Any] | None = None,
    diagnostic_current_opening_mm: float | None = None,
) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    print("\n[STORAGE SPACER PLAN]")
    print(f"test book width = {plan.book_width_mm:.2f} mm")
    print(f"clearance = {plan.clearance_mm:.2f} mm")
    print(f"required opening = {plan.required_opening_mm:.2f} mm")
    print(f"classification = {plan.classification}")
    print(f"bottleneck percentile = {fmt(plan.bottleneck_percentile)}")
    print(f"valid row count = {plan.valid_row_count}")
    print(f"bottleneck opening = {fmt(plan.bottleneck_opening_mm)} mm")
    if rectangular_bottleneck_info is not None:
        print(
            "row width stats [mm] = "
            f"min={rectangular_bottleneck_info['row_width_min_mm']:.2f}, "
            f"median={rectangular_bottleneck_info['row_width_median_mm']:.2f}, "
            f"max={rectangular_bottleneck_info['row_width_max_mm']:.2f}"
        )
    if plan.triangular_geometry is None:
        print(
            "required additional opening = "
            f"{fmt(plan.required_additional_opening_mm)} mm"
        )
    else:
        print(
            "selected-space max physical width used for angle = "
            f"{fmt(plan.required_additional_opening_mm)} mm"
        )
    print(f"spacer effective length = {SPACER_EFFECTIVE_LENGTH_MM:.2f} mm")
    print(f"angle magnitude = {fmt(plan.spacer_angle_magnitude_deg)} deg")
    print(f"signed spacer command = {fmt(plan.spacer_command_angle_deg)} deg")
    print(f"spacer required = {plan.spacer_required}")
    print(
        "diagnostic current opening at 100 mm = "
        f"{fmt(diagnostic_current_opening_mm)} mm"
    )
    print(
        "current opening used for angle calculation = "
        f"{plan.current_opening_used_for_angle_calculation}"
    )
    print(
        "xArm lateral correction enabled = "
        f"{ENABLE_XARM_LATERAL_CORRECTION}"
    )
    print(f"feasible = {plan.feasible}")
    print(f"decision = {plan.decision}")
    print(f"reason = {plan.reason}")
    if plan.triangular_geometry is not None:
        log_triangular_spacer_geometry(
            plan.triangular_geometry,
            selected_space_width_info=selected_space_width_info,
        )


ROC_STORAGE_CAPTURE_Z_OFFSET_MM = float(STORAGE_CAPTURE_Z_OFFSET_MM)
ROC_CAPTURE_Z_TOLERANCE_MM = 2.0

if ROC_STORAGE_CAPTURE_Z_OFFSET_MM != -80.0:
    raise RuntimeError(
        "ROC storage requires STORAGE_CAPTURE_Z_OFFSET_MM=-80.0, "
        f"got {ROC_STORAGE_CAPTURE_Z_OFFSET_MM}"
    )


class Tee:
    """Write the ROC terminal stream to both terminal and trial log."""

    def __init__(self, terminal: Any, logfile: Any) -> None:
        self.terminal = terminal
        self.logfile = logfile

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.logfile.write(message)
        self.logfile.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.logfile.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()


def prepare_roc_storage_capture_pose(
    *,
    hand_worker: Any,
    xarm7: Any,
    condition: str,
    input_fn: Any = input,
) -> tuple[float, ...]:
    """Prepare held/ungrasp state, apply one -80 mm move, and freeze TCP."""
    if condition not in {"with_held_book", "without_held_book"}:
        raise RuntimeError(f"unknown ROC storage condition: {condition!r}")

    if condition == "with_held_book":
        hand_worker.open_until_full(asynchronous=False)
        input_fn(
            "Place the storage book between the open gripper fingers.\n"
            "Press Enter when the book is correctly positioned..."
        )
        hand_worker.grasp()
    else:
        input_fn(
            "Confirm that no book is held for the non-grasp RGB-D capture.\n"
            "Press Enter to move to the storage capture pose..."
        )

    capture_pose_ret = xarm7.moveJ_to_capture_right_strage(asynchronous=False)
    print("[ROC STORAGE] capture pose MoveJ ret =", capture_pose_ret)
    if capture_pose_ret != 0:
        raise RuntimeError(
            f"ROC storage capture pose move failed: ret={capture_pose_ret}"
        )

    before = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=np.float64
    ).reshape(6)
    offset_ret = xarm7.moveL_z_offset(
        z_offset=ROC_STORAGE_CAPTURE_Z_OFFSET_MM,
        asynchronous=False,
    )
    after = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=np.float64
    ).reshape(6)
    state = xarm7.get_state()
    error = int(xarm7.arm.error_code)
    warn = int(xarm7.arm.warn_code)
    actual_delta_z = float(after[2] - before[2])

    print("\n[ROC STORAGE CAPTURE OFFSET]")
    print(f"condition = {condition}")
    print(f"capture Z offset = {ROC_STORAGE_CAPTURE_Z_OFFSET_MM:.2f} mm")
    print("direction = robot -Z")
    print("before offset TCP =", before.tolist())
    print("after offset TCP =", after.tolist())
    print(f"actual delta Z = {actual_delta_z:.3f} mm")
    print("MoveL return code =", offset_ret)
    print(f"state = {state}")
    print(f"error = {error}")
    print(f"warn = {warn}")

    if offset_ret != 0:
        raise RuntimeError(f"ROC storage capture Z offset failed: ret={offset_ret}")
    if state in (4, 5) or error != 0:
        raise RuntimeError(
            "xArm abnormal after ROC storage capture Z offset: "
            f"state={state}, error={error}, warn={warn}"
        )
    if abs(actual_delta_z - ROC_STORAGE_CAPTURE_Z_OFFSET_MM) > ROC_CAPTURE_Z_TOLERANCE_MM:
        raise RuntimeError(
            "ROC storage capture Z delta is outside tolerance: "
            f"expected={ROC_STORAGE_CAPTURE_Z_OFFSET_MM:.3f} mm, "
            f"actual={actual_delta_z:.3f} mm, "
            f"tolerance={ROC_CAPTURE_Z_TOLERANCE_MM:.3f} mm"
        )

    capture_tcp_pose = tuple(float(value) for value in after)
    print("[ROC STORAGE] post-offset TCP =", capture_tcp_pose)
    return capture_tcp_pose


def capture_and_build_roc_storage_view1(
    *,
    camera_session: Any,
    shot_dir: Path,
    capture_tcp_pose: tuple[float, ...],
    roc_live_module: Any,
    roc_geometry_module: Any,
    roc_spine_module: Any,
    timing_sink: dict[str, float],
) -> Any:
    """Capture once; use artificial segmentation plus one spine-only plane."""
    shot_dir.mkdir(parents=True, exist_ok=False)
    print("\n========== ROC STORAGE VIEW1 ONLY ==========")
    print("[ROC STORAGE] RGB-D capture count = 1")
    print("[ROC STORAGE] View2/View3 and best-view selection = disabled")
    print("[ROC STORAGE] SAM3 book spine inference = 1; book end = 0; OCR = 0")
    if not camera_session.is_started:
        raise RuntimeError("ROC persistent RealSense session is not started")
    session_stream = (
        int(camera_session.width),
        int(camera_session.height),
        int(camera_session.fps),
    )
    if session_stream != (1280, 720, 6):
        raise RuntimeError(
            "ROC storage camera stream mismatch: "
            f"session={session_stream}, expected=(1280, 720, 6)"
        )

    capture_started = time.perf_counter()
    rgb_bgr, depth_u16, intr, depth_scale, _ = camera_session.capture(
        shot_dir,
        depth_filter=roc_geometry_module.depth_filter_like_viewer,
        save_capture_artifacts=False,
    )
    timing_sink["capture_time_s"] = time.perf_counter() - capture_started

    artificial_mask, trial_directory = (
        roc_live_module.prepare_storage_single_view_artificial_mask(
            np.asarray(rgb_bgr, dtype=np.uint8),
            np.asarray(depth_u16, dtype=np.uint16),
        )
    )
    recognition_started = time.perf_counter()
    condition = roc_live_module.storage_condition()
    if condition not in {"with_held_book", "without_held_book"}:
        raise RuntimeError(f"unknown ROC storage condition: {condition!r}")
    spine_plane_result = roc_spine_module.infer_non_held_spine_plane(
        np.asarray(rgb_bgr, dtype=np.uint8),
        np.asarray(depth_u16, dtype=np.uint16),
        intr,
        float(depth_scale),
        held_book_present=(condition == "with_held_book"),
        shot_dir=shot_dir,
        timing_sink=timing_sink,
    )
    result = roc_geometry_module.calculate_from_artificial_mask(
        np.asarray(rgb_bgr, dtype=np.uint8),
        np.asarray(depth_u16, dtype=np.uint16),
        intr,
        float(depth_scale),
        np.asarray(artificial_mask, dtype=bool),
        spine_plane_result=spine_plane_result,
        shot_dir=shot_dir,
        timing_sink=timing_sink,
    )
    timing_sink["recognition_time_s"] = time.perf_counter() - recognition_started
    candidate = roc_geometry_module.evaluate_candidate(
        label="View1",
        capture_index=1,
        result=result,
        capture_tcp_pose=capture_tcp_pose,
        book_width_mm=roc_live_module.storage_book_width_mm(),
    )
    roc_live_module.record_storage_single_view_geometry(
        directory=trial_directory,
        shot_dir=shot_dir,
        capture_tcp_pose=capture_tcp_pose,
        geometry_metadata=result[2],
    )
    return candidate


def run_one_storage_cycle(
    *,
    hand_worker: Any,
    xarm7: Any,
    cycle_index: int,
    capture_cycle_root: Path,
    camera_session: Any,
) -> bool:
    """Run one ROC target calculation followed by canonical 0911 motion."""
    from Dynamixel_win_pro_hand_book.HandBook_Storage import (
        RIGHT_TILTED_SP_LIN_REDUCTION_STEPS,
        SP_LIN_FRONT,
        SP_LIN_RIGHT_TILTED_FRONT,
    )
    from detection.pro_handbook.thesis import roc_live
    from detection.pro_handbook.thesis import roc_storage_geometry
    from detection.pro_handbook.thesis import roc_storage_spine
    from xarm7.control.xarm7 import TCP_ACC_1, TCP_ACC_2, TCP_VEL_1, TCP_VEL_2

    try:
        validate_storage_0911_depth_constants()
        validate_spacer_virtual_tcp_runtime_configuration()
        print(
            "\n"
            "==================================================\n"
            f" ROC STORAGE CYCLE {cycle_index} START\n"
            "=================================================="
        )
        condition = roc_live.storage_condition()
        if condition is None:
            raise RuntimeError("ROC storage context is not active")
        roc_non_grasp = condition == "without_held_book"

        prepare_roc_storage_capture_pose(
            hand_worker=hand_worker,
            xarm7=xarm7,
            condition=condition,
        )
        capture_tcp_pose = tuple(
            float(value)
            for value in np.asarray(
                xarm7.get_tcp_pose(is_radian=True), dtype=np.float64
            ).reshape(6)
        )
        print(
            "[ROC STORAGE] frozen post-offset TCP immediately before RGB-D =",
            capture_tcp_pose,
        )
        shot_dir = capture_cycle_root / "view1"
        view1_timing: dict[str, float] = {}
        selected_candidate = capture_and_build_roc_storage_view1(
            camera_session=camera_session,
            shot_dir=shot_dir,
            capture_tcp_pose=capture_tcp_pose,
            roc_live_module=roc_live,
            roc_geometry_module=roc_storage_geometry,
            roc_spine_module=roc_storage_spine,
            timing_sink=view1_timing,
        )
        if (
            selected_candidate.result is None
            or selected_candidate.decision is None
            or selected_candidate.spacer_plan is None
            or selected_candidate.capture_tcp_pose is None
        ):
            raise RuntimeError(
                "artificial-mask ROC View1 candidate is not motion-valid: "
                f"planning_error={selected_candidate.planning_error}"
            )
        if not selected_candidate.usable:
            raise RuntimeError(
                "artificial-mask ROC View1 candidate is unusable: "
                f"{selected_candidate.failure_reason}"
            )

        angle_rad, first_target_cam, res = selected_candidate.result
        decision = selected_candidate.decision
        spacer_plan = selected_candidate.spacer_plan
        rectangular_bottleneck_info = selected_candidate.rectangular_bottleneck_info
        selected_space_width_info = selected_candidate.selected_space_width_info
        diagnostic_current_opening_mm = selected_candidate.diagnostic_current_opening_mm
        coordinate_transform_arm = FrozenTcpArm(
            xarm7,
            selected_candidate.capture_tcp_pose,
        )
        recognition_source = "View1 artificial mask"
        print(
            "[ROC STORAGE] coordinate transform uses frozen View1 "
            "post-offset capture TCP"
        )

        log_storage_spacer_plan(
            spacer_plan,
            rectangular_bottleneck_info=rectangular_bottleneck_info,
            selected_space_width_info=selected_space_width_info,
            diagnostic_current_opening_mm=diagnostic_current_opening_mm,
        )
        if ENABLE_XARM_LATERAL_CORRECTION:
            raise RuntimeError(
                "ENABLE_XARM_LATERAL_CORRECTION must remain False for this "
                "standalone geometry-based spacer experiment"
            )
        if not spacer_plan.feasible:
            raise RuntimeError(
                "storage spacer plan aborted before reaching/spacer motion: "
                f"decision={spacer_plan.decision}, reason={spacer_plan.reason}"
            )
        spacer_angle_magnitude_deg = spacer_plan.spacer_angle_magnitude_deg
        spacer_command_angle_deg = spacer_plan.spacer_command_angle_deg

        # Keep the ROC-selected target/geometry unchanged, but consume the
        # spacer plan exactly as 0911 does.  Do not derive a second motion-only
        # SP_ROT angle here.

        # 認識画像 final_space_target_point.png の点をそのまま使用
        # 分類ごとの左右境界への目標点変更は行わない
        motion_target_cam = np.asarray(
            first_target_cam,
            dtype=np.float64,
        ).reshape(3).copy()

        right_side_target_info = None
        left_boundary_target_info = None

        print("\n[STORAGE RAW RECOGNITION TARGET]")
        print("target method = raw recognition point")
        print(f"recognition camera XYZ [m] = {first_target_cam.tolist()}")
        print(f"motion camera XYZ [m] = {motion_target_cam.tolist()}")
        print("additional camera target shift = 0 mm")

        angle_deg = float(np.degrees(angle_rad))
        oblique_line = float(res.get("guide_edge_length_mm", 0.0))
        dy = -oblique_line * np.cos(angle_rad) / 2.0

        print("========== run_capture_and_pca result ==========")
        print(f"[RESULT] angle_rad = {angle_rad:.6f} rad")
        print(f"[RESULT] angle_deg = {angle_deg:.2f} deg")
        print(f"[RESULT] recognition_source = {recognition_source}")
        print(f"[RESULT] pair_indices = {res.get('pair_indices')}")
        print(f"[RESULT] line_p0 = {res.get('line_p0')}")
        print(f"[RESULT] line_p1 = {res.get('line_p1')}")
        print(f"[RESULT] guide_side = {res.get('guide_side')}")
        print(f"[RESULT] target pixel = {res.get('first_target_px_selected')}")
        print(f"[RESULT] target depth source = {res.get('target_depth_source')}")
        print(f"[RESULT] target 3D mode = {res.get('target_3d_mode')}")
        print(f"[RESULT] target camera XYZ [m] = {first_target_cam.tolist()}")
        print(f"[RESULT] target camera Z [m] = {float(first_target_cam[2])}")
        print("================================================")

        if (
            left_boundary_target_info is not None
            and decision.classification == "triangular_left_tilted"
        ):
            print("\n[RIGHT-TILTED REACH TARGET]")
            print("classification = triangular_left_tilted")
            print("image tilted side = left boundary")
            print("real-world tilted side = RIGHT")
            print("reach boundary = real-world LEFT")
            print("image boundary = right")
            print("target method = image-right selected-space boundary")
            print(
                "original target px = "
                f"{left_boundary_target_info['original_target_px']}"
            )
            print(
                "modified boundary target px = "
                f"{left_boundary_target_info['modified_target_px']}"
            )
            print(
                "selected mask row run = "
                f"{left_boundary_target_info['selected_row_run_xy']}, "
                "inside_mask="
                f"{left_boundary_target_info['target_inside_selected_space_mask']}"
            )
            print(
                "original target cam [m] = "
                f"{left_boundary_target_info['original_target_cam_m']}"
            )
            print(
                "modified target cam [m] = "
                f"{left_boundary_target_info['modified_target_cam_m']}"
            )
        elif (
            right_side_target_info is not None
            and decision.classification == "triangular_right_tilted"
        ):
            print("\n[LEFT-BOOK-TILTED STORAGE]")
            print(f"classification = {decision.classification}")
            print("image tilted side = right boundary")
            print("real-world tilted side = left book")
            print("target side = real-world right")
            print("target method = existing right-side target")
            print(
                "selected right-side target = image-left side of selected "
                "space (real-world right-book side)"
            )
            print(
                "original target px = "
                f"{right_side_target_info['original_target_px']}"
            )
            print(
                "modified target px = "
                f"{right_side_target_info['modified_target_px']}"
            )
            print(
                "selected mask row run = "
                f"{right_side_target_info['selected_row_run_xy']}, "
                f"inset={right_side_target_info['target_inset_px']} px, "
                "inside_mask="
                f"{right_side_target_info['target_inside_selected_space_mask']}"
            )
            print(
                "original target cam [m] = "
                f"{right_side_target_info['original_target_cam_m']}"
            )
            print(
                "modified target cam [m] = "
                f"{right_side_target_info['modified_target_cam_m']}"
            )
            print(
                "spacer command angle = "
                f"{spacer_command_angle_deg:+.2f} deg (absolute)"
            )
            print(f"xArm d_roll = {decision.xarm_d_roll_rad:+.6f} rad")
        elif (
            right_side_target_info is not None
            and decision.classification == "direct_insert"
        ):
            print("\n[STORAGE DIRECT INSERT]")
            print("classification = direct_insert")
            print("source = ambiguous physical bottleneck fallback")
            print("target side = real-world right")
            print("target method = existing image-left right-side target")
            print(
                "original target px = "
                f"{right_side_target_info['original_target_px']}"
            )
            print(
                "modified target px = "
                f"{right_side_target_info['modified_target_px']}"
            )
            print(
                "target inside selected-space mask = "
                f"{right_side_target_info['target_inside_selected_space_mask']}"
            )
            print("normal target height = True")
            print("high reach +60 mm = False")
            print("spacer required = False")
            print(f"xArm d_roll = {decision.xarm_d_roll_rad:+.6f} rad")

        first_target_cam_mm = 1000.0 * np.asarray(
            motion_target_cam,
            dtype=np.float64,
        ).reshape(3)
        first_target_robot_mm = cam_mm_to_robot_mm(
            coordinate_transform_arm,
            first_target_cam_mm,
        )
        surface_robot_xyz = np.asarray(
            first_target_robot_mm,
            dtype=np.float64,
        ).reshape(3).copy()
        print("[STORAGE 0911] surface_robot_xyz =", surface_robot_xyz)
        depth_plan = build_storage_0911_depth_plan(surface_robot_xyz)
        normal_reach_target_xyz = np.asarray(
            depth_plan["reach_target_xyz_mm"],
            dtype=np.float64,
        ).reshape(3)
        before_reach_y_mm = float(normal_reach_target_xyz[1])
        normal_reach_target_xyz = apply_tilted_reach_y_correction(
            normal_reach_target_xyz,
            decision.classification,
        )
        if decision.classification in {
            "triangular_left_tilted",
            "triangular_right_tilted",
        }:
            reach_y_correction_mm = (
                float(normal_reach_target_xyz[1]) - before_reach_y_mm
            )
            real_world_direction = (
                "LEFT" if reach_y_correction_mm > 0.0 else "RIGHT"
            )
            print("\n[TILTED REACH Y CORRECTION]")
            print(f"space_type = {decision.classification}")
            print(f"before Y = {before_reach_y_mm:.3f} mm")
            print(
                f"correction = {reach_y_correction_mm:+.1f} mm "
                f"(real-world {real_world_direction})"
            )
            print(
                f"after Y = {float(normal_reach_target_xyz[1]):.3f} mm"
            )
        reach_target_xyz = normal_reach_target_xyz.copy()
        tilted_reach_z_offset_mm: float | None = None
        if decision.classification in {
            "triangular_left_tilted",
            "triangular_right_tilted",
        }:
            reach_target_xyz, tilted_reach_z_offset_mm = (
                build_tilted_book_high_reach_target_robot(
                    normal_reach_target_xyz,
                )
            )
            print("\n[0911 TILTED HIGH REACH]")
            print(f"classification = {decision.classification}")
            print("normal reach target XYZ [mm] =", normal_reach_target_xyz)
            print(
                "high reach Z offset = "
                f"{tilted_reach_z_offset_mm:+.2f} mm"
            )
            print("high reach target XYZ [mm] =", reach_target_xyz)
        else:
            print(
                "[STORAGE 0911] normal-height reach retained for "
                f"classification={decision.classification}"
            )
        depth_plan["classification"] = decision.classification
        depth_plan["normal_reach_target_xyz_mm"] = (
            normal_reach_target_xyz.tolist()
        )
        depth_plan["reach_target_xyz_mm"] = reach_target_xyz.tolist()
        depth_plan["tilted_high_reach_offset_mm"] = (
            tilted_reach_z_offset_mm
        )
        motion_records: list[dict[str, Any]] = [
            {"type": "depth_plan", **depth_plan},
            _spacer_virtual_tcp_status_record(decision.classification),
        ]
        motion_log_path = (
            capture_cycle_root / "storage_0911_motion_log.json"
        )
        _save_storage_0911_motion_log(motion_log_path, motion_records)
        print(f"[STORAGE 0911] motion log = {motion_log_path}")

        # Match the canonical 0911 recognition-to-reach dwell exactly.
        time.sleep(5.0)
        roc_live.confirm_pre_motion(
            "storage",
            calculated_storage_position={
                "camera_m": np.asarray(motion_target_cam).tolist(),
                "robot_surface_mm": surface_robot_xyz.tolist(),
                "normal_reach_target_mm": normal_reach_target_xyz.tolist(),
                "reach_target_mm": reach_target_xyz.tolist(),
                "classification": decision.classification,
            },
            validity={
                "candidate_usable": selected_candidate.usable,
                "planning_error": selected_candidate.planning_error,
                "selection_source": recognition_source,
                "segmentation_source": "artificial_mask",
                "sam3_status": "book_spine_only",
                "sam3_book_end_inference": False,
                "target_depth_source": "ransac_plane",
            },
            prompt_for_motion=not roc_non_grasp,
        )
        if roc_non_grasp:
            # Target is frozen here.  This setup contains no capture,
            # segmentation, target selection, or target recalculation.
            roc_live.prepare_non_grasp_insertion_book(hand_worker)

        print(
            f"xArm7 approaches the 0911 point derived from "
            f"{recognition_source}, then advances +X with unchanged RPY"
        )
        approach_pose = move_storage_0911_absolute_approach(
            xarm7=xarm7,
            reach_target_xyz=depth_plan["reach_target_xyz_mm"],
            records=motion_records,
            log_path=motion_log_path,
            velocity=TCP_VEL_1,
            acceleration=TCP_ACC_1,
        )
        reach_pose = move_storage_0911_relative_x(
            xarm7=xarm7,
            distance_mm=APPROACH_BACKOFF_MM,
            label="0911 REACH FORWARD",
            records=motion_records,
            log_path=motion_log_path,
            velocity=TCP_VEL_1,
            acceleration=TCP_ACC_1,
        )

        if AUTO_RUN:
            print("[AUTO RUN] reaching completed -> proceed to spacer")
        else:
            try:
                input(
                    "After reaching: Enter: operate spacer and insert / "
                    "Ctrl+D: return : "
                )
            except EOFError:
                print("[INFO] Ctrl+D detected after reaching")
                try:
                    xarm7.moveJ_to_capture_right(asynchronous=False)
                except Exception as exc:
                    print("[WARN] moveJ_to_capture_right failed:", exc)
                return False

        spacer_required = spacer_plan.spacer_required
        if spacer_required:
            if spacer_command_angle_deg is None:
                raise RuntimeError("geometry-based spacer command is missing")
            if should_use_right_tilted_sp_lin_partial_expansion(
                decision.classification
            ):
                print("\n[RIGHT-TILTED SP_LIN PARTIAL EXPANSION]")
                print("classification = triangular_left_tilted")
                print("real-world tilted side = right")
                print(f"normal SP_LIN target = {SP_LIN_FRONT}")
                print(
                    "reduction = "
                    f"{RIGHT_TILTED_SP_LIN_REDUCTION_STEPS} step"
                )
                print(
                    "partial SP_LIN target = "
                    f"{SP_LIN_RIGHT_TILTED_FRONT}"
                )
                print("estimated normal stroke = approx. 240 mm")
                print("estimated reduction = approx. 30 mm")
                print("SP_LIN partial expansion start")
                hand_worker.expand_sp_lin_right_tilted(
                    asynchronous=True,
                )
            else:
                print(
                    "[SP_LIN] use normal expansion target = "
                    f"{SP_LIN_FRONT}"
                )
                print("[DEBUG] before expand_sp_lin")
                hand_worker.expand_sp_lin(asynchronous=True)
                print("[DEBUG] after expand_sp_lin")
            time.sleep(14.0)
            if should_use_right_tilted_sp_lin_partial_expansion(
                decision.classification
            ):
                print("SP_LIN partial expansion completed")

            print(
                "[STORAGE SPACER] correct tilted neighbor: "
                f"side={decision.tilted_side}, "
                f"angle={spacer_command_angle_deg:.2f} deg"
            )
            if decision.classification == "triangular_left_tilted":
                print(
                    "[STORAGE SIDE MAPPING] image-left tilted boundary = "
                    "real-world right tilted book"
                )
                if spacer_angle_magnitude_deg is None:
                    raise RuntimeError(
                        "RIGHT tilted G_max angle magnitude is missing"
                    )
                if spacer_command_angle_deg <= 0.0:
                    raise RuntimeError(
                        "RIGHT tilted SP_ROT command must be positive: "
                        f"{spacer_command_angle_deg}"
                    )
                right_tilted_support_plan = (
                    None
                    if spacer_plan.triangular_geometry is None
                    else spacer_plan.triangular_geometry
                    .right_tilted_support_plan
                )
                if right_tilted_support_plan is None:
                    raise RuntimeError(
                        "RIGHT tilted support plan is missing"
                    )
                execute_right_tilted_support_plan(
                    hand_worker=hand_worker,
                    xarm7=xarm7,
                    plan=right_tilted_support_plan,
                    sp_lin_target_steps=SP_LIN_RIGHT_TILTED_FRONT,
                    records=motion_records,
                    log_path=motion_log_path,
                )
            elif decision.classification == "triangular_right_tilted":
                print(
                    "[STORAGE SIDE MAPPING] image-right tilted boundary = "
                    "real-world left tilted book"
                )
                print("\n[STORAGE SPACER TIMING]")
                print(
                    "rotation start delay = "
                    f"{SPACER_ROTATION_START_DELAY_SEC:.3f} sec"
                )
                print(
                    "rotation reset advance = "
                    f"{SPACER_ROTATION_RESET_ADVANCE_SEC:.3f} sec"
                )
                left_virtual_initial_state = None
                left_virtual_initial_pose = None
                left_virtual_initial_tip = None
                if ENABLE_SPACER_VIRTUAL_TCP:
                    if SPACER_VIRTUAL_TCP_GEOMETRY is None:
                        raise RuntimeError(
                            "spacer virtual TCP geometry disappeared at runtime"
                        )
                    left_virtual_initial_state = (
                        _read_spacer_virtual_tcp_state()
                    )
                    left_virtual_initial_pose = np.asarray(
                        xarm7.get_tcp_pose(is_radian=True),
                        dtype=np.float64,
                    ).reshape(6)
                    left_virtual_initial_tip = (
                        calculate_spacer_tip_position_robot(
                            left_virtual_initial_pose,
                            SPACER_VIRTUAL_TCP_GEOMETRY,
                            sp_lin_position_steps=(
                                left_virtual_initial_state
                                .sp_lin_position_steps
                            ),
                            sp_rot_angle_deg=(
                                left_virtual_initial_state.sp_rot_angle_deg
                            ),
                        )
                    )
                time.sleep(SPACER_ROTATION_START_DELAY_SEC)
                hand_worker.rotate_spacer(spacer_command_angle_deg)
                if ENABLE_SPACER_VIRTUAL_TCP:
                    if (
                        left_virtual_initial_state is None
                        or left_virtual_initial_pose is None
                        or left_virtual_initial_tip is None
                    ):
                        raise RuntimeError(
                            "LEFT virtual TCP diagnostic state is incomplete"
                        )
                    _record_left_tilted_virtual_tcp_rotation(
                        xarm7=xarm7,
                        initial_tcp_pose=left_virtual_initial_pose,
                        initial_state=left_virtual_initial_state,
                        initial_tip_robot_mm=left_virtual_initial_tip,
                        sp_lin_target_steps=SP_LIN_FRONT,
                        records=motion_records,
                        log_path=motion_log_path,
                    )
            print(
                "[STORAGE SPACER] do not issue reset while inserting; "
                "keep SP_LIN/SP_ROT deployed through +50 mm and Z lowering"
            )
        else:
            print(
                "[STORAGE SPACER] opening is sufficient: skip spacer "
                "expansion/rotation; rotate_spacer(0) is not called"
            )

        if decision.classification == "triangular_right_tilted":
            if ENABLE_XARM_LATERAL_CORRECTION:
                lateral_start_pose = np.asarray(
                    xarm7.get_tcp_pose(is_radian=True),
                    dtype=np.float64,
                ).reshape(6)
                lateral_target_pose = lateral_start_pose.copy()
                lateral_target_pose[1] += LEFT_BOOK_LATERAL_SHIFT_MM
                print("\n[LEFT-BOOK-TILTED LATERAL PUSH]")
                print("real-world direction = left")
                print(
                    "robot-base delta = "
                    f"dX=+0.00 mm, dY={LEFT_BOOK_LATERAL_SHIFT_MM:+.2f} mm, "
                    "dZ=+0.00 mm, dRoll=dPitch=dYaw=0"
                )
                print("start pose =", lateral_start_pose.tolist())
                print("target pose =", lateral_target_pose.tolist())
                lateral_ret = xarm7.moveL_y_offset(
                    y_offset=LEFT_BOOK_LATERAL_SHIFT_MM,
                    velocity=TCP_VEL_2,
                    acceleration=TCP_ACC_2,
                    asynchronous=False,
                )
                print(
                    "[LEFT-BOOK-TILTED LATERAL PUSH] MoveL ret =",
                    lateral_ret,
                )
                if lateral_ret != 0:
                    raise RuntimeError(
                        f"left-book lateral push failed: ret={lateral_ret}"
                    )
                lateral_after_pose = np.asarray(
                    xarm7.get_tcp_pose(is_radian=True),
                    dtype=np.float64,
                ).reshape(6)
                lateral_position_error_mm = (
                    lateral_after_pose[:3] - lateral_target_pose[:3]
                )
                lateral_position_error_norm_mm = float(
                    np.linalg.norm(lateral_position_error_mm)
                )
                print("after pose =", lateral_after_pose.tolist())
                print(
                    "position error [mm] = "
                    f"{lateral_position_error_mm.tolist()}, "
                    f"norm={lateral_position_error_norm_mm:.3f}"
                )
                lateral_xarm_state = xarm7.get_state()
                lateral_xarm_error = int(xarm7.arm.error_code)
                lateral_xarm_warn = int(xarm7.arm.warn_code)
                print(
                    "[LEFT-BOOK-TILTED LATERAL PUSH] xArm check: "
                    f"state={lateral_xarm_state}, "
                    f"error={lateral_xarm_error}, warn={lateral_xarm_warn}"
                )
                if (
                    lateral_xarm_state in (4, 5)
                    or lateral_xarm_error != 0
                ):
                    raise RuntimeError(
                        "xArm abnormal after left-book lateral push: "
                        f"state={lateral_xarm_state}, "
                        f"error={lateral_xarm_error}, "
                        f"warn={lateral_xarm_warn}"
                    )
            else:
                print(
                    "[STORAGE SPACER ANGLE EXPERIMENT] xArm +Y 5 mm "
                    "lateral correction disabled; start +50 mm insertion"
                )

        spacer_insert_velocity = (
            15
            if decision.classification == "triangular_right_tilted"
            else TCP_VEL_2
        )
        spacer_insert_acceleration = (
            15
            if decision.classification == "triangular_right_tilted"
            else TCP_ACC_2
        )
        spacer_insert_pose = move_storage_0911_relative_x(
            xarm7=xarm7,
            distance_mm=INSERT_WITH_SPACER_MM,
            label="0911 SPACER INSERT",
            records=motion_records,
            log_path=motion_log_path,
            velocity=spacer_insert_velocity,
            acceleration=spacer_insert_acceleration,
        )

        tilted_lower_pose: np.ndarray | None = None
        if decision.classification in {
            "triangular_left_tilted",
            "triangular_right_tilted",
        }:
            if tilted_reach_z_offset_mm is None:
                raise RuntimeError("tilted high-reach Z offset is missing")
            tilted_lower_pose = move_storage_0911_tilted_lower(
                xarm7=xarm7,
                classification=decision.classification,
                normal_target_z_mm=normal_reach_target_xyz[2],
                high_reach_target_z_mm=reach_target_xyz[2],
                records=motion_records,
                log_path=motion_log_path,
                velocity=TCP_VEL_2,
                acceleration=TCP_ACC_2,
            )

        spacer_rotation_reset = False
        if spacer_required:
            print("\n[STORAGE SPACER TIMING]")
            print(
                "rotation reset advance = "
                f"{SPACER_ROTATION_RESET_ADVANCE_SEC:.3f} sec"
            )
            print(
                "reset wait = "
                f"{SPACER_ROTATION_RESET_BASE_WAIT_SEC:.3f} -> "
                f"{SPACER_ROTATION_RESET_WAIT_SEC:.3f} sec"
            )
            time.sleep(SPACER_ROTATION_RESET_WAIT_SEC)
            reset_spacer_rotation_before_linear_retraction(hand_worker)
            spacer_rotation_reset = True
            if not spacer_rotation_reset:
                raise RuntimeError(
                    "one-shot SP_LIN retraction requested without rotation "
                    "reset"
                )
            print("\n[STORAGE SPACER ONE-SHOT RETRACT]")
            print("rotation reset completed = True")
            print("retract sequence = current -> BACK")
            print("contract_sp_lin_1 used = False")
            print(
                "SP_LIN BACK timeout = "
                f"{ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC:.1f} sec"
            )
            print("contract_sp_lin_2 start")
            sp_lin_retraction = hand_worker.contract_sp_lin_2(
                asynchronous=False,
                timeout_sec=ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC,
            )
            require_sp_lin_retraction_confirmed(sp_lin_retraction)
            print("[DEBUG] after one-shot contract_sp_lin_2")
        else:
            time.sleep(SPACER_ROTATION_RESET_BASE_WAIT_SEC)
            print(
                "[STORAGE SPACER] no-spacer classification: "
                "skip reset_rot and SP_LIN retraction"
            )

        final_tcp_pose = move_storage_0911_relative_x(
            xarm7=xarm7,
            distance_mm=FINAL_BOOK_PUSH_MM,
            label="0911 FINAL PUSH",
            records=motion_records,
            log_path=motion_log_path,
            velocity=15,
            acceleration=15,
        )
        actual_book_rear_x = final_tcp_pose[0] + TCP_TO_BOOK_REAR_MM
        actual_insertion_depth = actual_book_rear_x - surface_robot_xyz[0]
        print("\n[STORAGE 0911 ACTUAL DEPTH]")
        print(
            "final actual TCP XYZ = "
            f"[{final_tcp_pose[0]:.3f}, {final_tcp_pose[1]:.3f}, "
            f"{final_tcp_pose[2]:.3f}] mm"
        )
        print(f"actual book rear X = {actual_book_rear_x:.3f} mm")
        print(
            "actual insertion depth = "
            f"{actual_insertion_depth:.3f} mm"
        )
        motion_records.append(
            {
                "type": "actual_depth_summary",
                "approach_actual_tcp_pose_mm_rad": approach_pose.tolist(),
                "reach_actual_tcp_pose_mm_rad": reach_pose.tolist(),
                "spacer_insert_actual_tcp_pose_mm_rad": (
                    spacer_insert_pose.tolist()
                ),
                "tilted_lower_actual_tcp_pose_mm_rad": (
                    None
                    if tilted_lower_pose is None
                    else tilted_lower_pose.tolist()
                ),
                "final_actual_tcp_pose_mm_rad": final_tcp_pose.tolist(),
                "actual_book_rear_x_mm": float(actual_book_rear_x),
                "actual_insertion_depth_mm": float(actual_insertion_depth),
            }
        )
        _save_storage_0911_motion_log(motion_log_path, motion_records)

        time.sleep(0.5)
        print("[STORAGE RELEASE] open gripper with position/velocity check")
        release_ok = hand_worker.open_for_storage_release()
        if release_ok is not True:
            raise RuntimeError(
                "storage gripper release was not confirmed; "
                "xArm retreat is prohibited"
            )
        print("[STORAGE RELEASE] gripper release confirmed")
        ret = xarm7.moveL_to_post_storage(
            velocity=TCP_VEL_1,
            acceleration=TCP_ACC_1,
            asynchronous=False,
        )
        print("[DEBUG] moveL_to_post_storage ret =", ret)
        if ret != 0:
            raise RuntimeError(
                f"post-storage retreat failed: ret={ret}"
            )
        ret = xarm7.moveJ_to_capture_right(asynchronous=False)
        print("[DEBUG] moveJ_to_capture_right ret =", ret)
        if ret != 0:
            raise RuntimeError(
                f"capture-side return failed at cycle end: ret={ret}"
            )
        print("[ROC STORAGE] 1シーケンス完了")
        roc_live.record_manual_success("storage")
        return False


    except BaseException:
        raise


def main() -> bool:
    """Own one hardware lifecycle and one ROC storage plan row."""
    validate_spacer_virtual_tcp_runtime_configuration()

    # Hardware/ROS imports are lazy: importing this module starts nothing.
    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import (
        DynamixelWorkerClient,
    )
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    from xarm7.control.xarm7 import XArm7
    import rclpy

    hand_worker = None
    xarm7 = None
    node = None
    camera_session = None
    try:
        camera_session = RealSensePersistentSession(width=1280, height=720, fps=6)
        print("[DXL] starting Dynamixel worker")
        hand_worker = DynamixelWorkerClient()
        rclpy.init()
        node = rclpy.create_node("roc_upright_storage_node")
        xarm7 = XArm7(node=node, host=XARM_HOST)

        capture_cycle_name = (
            f"roc_cycle_0001_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
        )
        capture_cycle_root = STORAGE_CAPTURE_ROOT / capture_cycle_name
        capture_cycle_root.mkdir(parents=True, exist_ok=False)
        log_path = capture_cycle_root / STORAGE_TERMINAL_LOG_FILENAME

        camera_session.start()
        with open(log_path, "x", encoding="utf-8", buffering=1) as logfile:
            with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(
                Tee(sys.stderr, logfile)
            ):
                print(f"[ROC STORAGE LOG] {log_path}")
                run_one_storage_cycle(
                    hand_worker=hand_worker,
                    xarm7=xarm7,
                    cycle_index=1,
                    capture_cycle_root=capture_cycle_root,
                    camera_session=camera_session,
                )
        return False
    except KeyboardInterrupt:
        print("\nCtrl+C detected")
        if hand_worker is not None:
            try:
                hand_worker.emergency_stop_sp_lin()
                print("[EMERGENCY] SP_LIN Torque Enable=0 verified")
            except Exception as stop_exc:
                print(f"[DANGER] SP_LIN STOP NOT VERIFIED: {stop_exc}")
        if xarm7 is not None:
            try:
                xarm7.emergency_stop()
            except Exception as stop_exc:
                print("[WARN] xArm emergency_stop failed:", stop_exc)
        return False
    except Exception as exc:
        print(f"[ROC STORAGE ABORT] {type(exc).__name__}: {exc}")
        traceback.print_exc()
        if hand_worker is not None:
            try:
                hand_worker.emergency_stop_sp_lin()
            except Exception as stop_exc:
                print(f"[DANGER] SP_LIN STOP NOT VERIFIED: {stop_exc}")
        if xarm7 is not None:
            try:
                xarm7.emergency_stop()
            except Exception as stop_exc:
                print("[WARN] xArm emergency_stop failed:", stop_exc)
        raise
    finally:
        if camera_session is not None:
            try:
                camera_session.stop()
            except Exception as exc:
                print("[WARN] persistent RealSense stop failed:", exc)
        if hand_worker is not None:
            try:
                hand_worker.close()
            except Exception as exc:
                print("[WARN] Dynamixel worker close failed:", exc)
        time.sleep(SHUTDOWN_SETTLE_WAIT_SEC)
        try:
            if xarm7 is not None:
                xarm7.disconnect()
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as exc:
            print("[WARN] cleanup failed:", exc)


if __name__ == "__main__":
    main()

