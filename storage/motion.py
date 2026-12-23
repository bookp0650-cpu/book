from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from Dynamixel_win_pro_hand_book.spacer_virtual_tcp import (
    SpacerVirtualTcpGeometry,
    SpacerVirtualTcpMechanismState,
    calculate_right_tilted_desired_tip_position,
    calculate_sp_lin_displacement_mm,
    calculate_spacer_tip_position_robot,
    calculate_virtual_tcp_solution,
)

from xarm7.control.xarm_monitor import assert_xarm_normal

from storage.config import (
    RIGHT_REACH_MICRO_CALIB_SCALE_MM,
    RIGHT_REACH_MICRO_CALIB_MIN_FACTOR,
    RIGHT_REACH_MICRO_CALIB_REFERENCE_DEG,
    RIGHT_REACH_POSITION_CALIB_QUADRATIC,
    RIGHT_REACH_POSITION_CALIB_LINEAR,
    RIGHT_REACH_POSITION_CALIB_CONSTANT_MM,
    RIGHT_REACH_POSITION_CALIB_BASE_OFFSET_MM,
    RIGHT_REACH_ROLL_CALIB_QUADRATIC_RAD,
    RIGHT_REACH_ROLL_CALIB_LINEAR_RAD,
    RIGHT_REACH_ROLL_CALIB_CONSTANT_RAD,
    TILTED_SPACER_INSERT_VELOCITY_MM_S,
    TILTED_SPACER_INSERT_ACCELERATION_MM_S2,
    SPACER_ROTATION_RESET_ADVANCE_SEC,
    XARM_MOTION_DONE_TIMEOUT_SEC,
    XARM_MOTION_IDLE_CONFIRM_SEC,
    XARM_MOTION_POLL_INTERVAL_SEC,
    LEFT_TILTED_PRE_INSERT_YAW_VELOCITY_MM_S,
    LEFT_TILTED_PRE_INSERT_YAW_ACCELERATION_MM_S2,
    TILTED_PRE_INSERT_ROLL_FACTOR,
    STORAGE_INSERT_XYZ_TOLERANCE_MM,
    STORAGE_INSERT_YAW_TOLERANCE_DEG,
    INSERT_WITH_SPACER_MM,
    RIGHT_TILTED_INSERT_Y_MM,
    FINAL_BOOK_PUSH_MM,
    STORAGE_RELEASE_LOWER_Z_MM,
    LEFT_BOOK_TILTED_REACH_PITCH_DEG,
    FINAL_BOOK_PUSH_VELOCITY_MM_S,
    FINAL_BOOK_PUSH_ACCELERATION_MM_S2,
    SPACER_RESET_OVERSHOOT_DEG,
    SP_ROT_REVERSE_AFTER_INSERT_SEC,
    MAX_SP_ROT_OVERSHOOT_DEG,
    SP_ROT_ZERO_AFTER_LIN_START_SEC,
    SP_LIN_BACK_START_TIMEOUT_SEC,
    ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC,
    RIGHT_TILTED_SYNC_STEP_DEG,
    RIGHT_TILTED_SIMULTANEOUS_VELOCITY_MM_S,
    RIGHT_TILTED_SIMULTANEOUS_ACCELERATION_MM_S2,
    RIGHT_TILTED_SIMULTANEOUS_Y_POSITION_TOLERANCE_MM,
    RIGHT_TILTED_SIMULTANEOUS_Z_POSITION_TOLERANCE_MM,
    RIGHT_TILTED_SIMULTANEOUS_YAW_TOLERANCE_DEG,
    SPACER_ROTATION_START_DELAY_SEC,
    SPACER_ROTATION_RESET_ADVANCE_SEC,
    APPROACH_BACKOFF_MM,
    STORAGE_TILTED_LOWER_MM,
    ENABLE_SPACER_VIRTUAL_TCP,
    SPACER_VIRTUAL_TCP_GEOMETRY,
    SPACER_VIRTUAL_TCP_STATE_READER,
    SPACER_VIRTUAL_TCP_UNAVAILABLE_REASON,
)

from storage.models import RightTiltedSupportPlan

from storage.planner import plan_right_tilted_rotation_steps


def reset_spacer_rotation_before_linear_retraction(
    hand_worker: Any,
) -> None:
    """Synchronously restore SP_ROT_0 before any linear retraction."""

    print(
        "[STORAGE SPACER] "
        "reset rotation before linear retraction"
    )
    print("[STORAGE SPACER] reset_rot start")

    hand_worker.reset_rot(
        asynchronous=False
    )

    print("[STORAGE SPACER] reset_rot done")


def open_right_tilted_with_y(
    *,
    hand_worker: Any,
    xarm7: Any,
    command_angle_deg: float,
    travel_y_mm: float,
    yaw_offset_deg: float = 6.0,
) -> None:
    """Start positive SP_ROT opening and base -Y/+Yaw translation concurrently.

    No angle/position step synchronization. Both operations must finish
    successfully before the insertion phase may begin.
    """
    angle = float(command_angle_deg)
    travel_y = float(travel_y_mm)
    yaw_offset = float(yaw_offset_deg)
    if not math.isfinite(yaw_offset) or yaw_offset <= 0.0:
        raise RuntimeError(f"invalid RIGHT tilted +Yaw offset: {yaw_offset}")
    if not math.isfinite(angle) or angle <= 0.0:
        raise RuntimeError(f"RIGHT tilted SP_ROT must be positive: {angle}")
    if not math.isfinite(travel_y) or travel_y >= 0.0:
        raise RuntimeError(f"RIGHT tilted Y travel must be negative: {travel_y}")

    before_pose = np.asarray(xarm7.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
    rotation_errors: list[Exception] = []

    def rotate() -> None:
        try:
            hand_worker.rotate_spacer(angle)
        except Exception as exc:
            rotation_errors.append(exc)

    print("\n[RIGHT-TILTED SIMULTANEOUS OPEN + Y/YAW]")
    print(f"SP_ROT opening target = {angle:+.2f} deg")
    print(f"xArm base Y travel = {travel_y:+.2f} mm")
    print(f"xArm Yaw offset = {yaw_offset:+.2f} deg")
    thread = threading.Thread(target=rotate, name="right_tilted_open", daemon=False)
    thread.start()
    arm_error: Exception | None = None
    ret: Any = None
    try:
        ret = xarm7.moveL_relative(
            [0.0, travel_y, 0.0, 0.0, 0.0, math.radians(yaw_offset)],
            velocity=RIGHT_TILTED_SIMULTANEOUS_VELOCITY_MM_S,
            acceleration=RIGHT_TILTED_SIMULTANEOUS_ACCELERATION_MM_S2,
            asynchronous=False,
        )
    except Exception as exc:
        arm_error = exc
    finally:
        thread.join()

    if rotation_errors or arm_error is not None or ret != 0:
        raise RuntimeError(
            "RIGHT tilted simultaneous opening failed; abort before insertion: "
            f"SP_ROT={rotation_errors!r}, xArm_exception={arm_error!r}, "
            f"xArm_ret={ret!r}"
        )
    state = xarm7.get_state()
    error = int(xarm7.arm.error_code)
    if state in (4, 5) or error != 0:
        raise RuntimeError(
            f"xArm abnormal after RIGHT opening: state={state}, error={error}"
        )
    after_pose = np.asarray(xarm7.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
    actual_delta_y = float(after_pose[1] - before_pose[1])
    actual_delta_z = float(after_pose[2] - before_pose[2])
    actual_delta_yaw_deg = math.degrees(math.atan2(
        math.sin(after_pose[5] - before_pose[5]),
        math.cos(after_pose[5] - before_pose[5]),
    ))
    print(
        "[RIGHT-TILTED OPEN COMPLETE] "
        f"actual xArm dY={actual_delta_y:+.3f} mm, "
        f"dZ={actual_delta_z:+.3f} mm, "
        f"dYaw={actual_delta_yaw_deg:+.3f} deg"
    )
    if (abs(actual_delta_y - travel_y) > RIGHT_TILTED_SIMULTANEOUS_Y_POSITION_TOLERANCE_MM
            or abs(actual_delta_z) > RIGHT_TILTED_SIMULTANEOUS_Z_POSITION_TOLERANCE_MM
            or abs(actual_delta_yaw_deg - yaw_offset) > RIGHT_TILTED_SIMULTANEOUS_YAW_TOLERANCE_DEG):
        raise RuntimeError(
            "RIGHT tilted Y/Yaw target not reached; abort before insertion: "
            f"commanded dY={travel_y:+.3f} mm, dYaw={yaw_offset:+.3f} deg, "
            f"measured dY={actual_delta_y:+.3f} mm, dZ={actual_delta_z:+.3f} mm, "
            f"dYaw={actual_delta_yaw_deg:+.3f} deg"
        )


def execute_right_tilted_support_plan(
    *,
    hand_worker: Any,
    xarm7: Any,
    plan: RightTiltedSupportPlan,
    step_deg: float = RIGHT_TILTED_SYNC_STEP_DEG,
    sp_lin_target_steps: float | None = None,
    records: list[dict[str, Any]] | None = None,
    log_path: Path | None = None,
) -> float:
    """Synchronize SP_ROT with legacy TCP-Y or calibrated tip motion."""
    virtual_tcp_enabled = bool(ENABLE_SPACER_VIRTUAL_TCP)
    if virtual_tcp_enabled:
        validate_spacer_virtual_tcp_runtime_configuration()
        if sp_lin_target_steps is None or records is None or log_path is None:
            raise RuntimeError(
                "virtual TCP RIGHT sync requires SP_LIN target and motion log"
            )
        if SPACER_VIRTUAL_TCP_GEOMETRY is None:
            raise RuntimeError("spacer virtual TCP geometry disappeared at runtime")

    steps = plan_right_tilted_rotation_steps(
        plan.spacer_angle_deg,
        plan.arm_right_total_mm,
        step_deg=step_deg,
    )

    initial_virtual_state: SpacerVirtualTcpMechanismState | None = None
    initial_virtual_tip: np.ndarray | None = None
    if virtual_tcp_enabled:
        initial_virtual_state = _read_spacer_virtual_tcp_state()
        initial_virtual_pose = np.asarray(
            xarm7.get_tcp_pose(is_radian=True),
            dtype=np.float64,
        ).reshape(6)
        initial_virtual_tip = calculate_spacer_tip_position_robot(
            initial_virtual_pose,
            _require_spacer_virtual_tcp_geometry(),
            sp_lin_position_steps=initial_virtual_state.sp_lin_position_steps,
            sp_rot_angle_deg=initial_virtual_state.sp_rot_angle_deg,
        )

    print("\n[RIGHT-TILTED CONTROL PLAN]")
    print("classification = triangular_left_tilted")
    print("real-world tilted side = RIGHT")
    print(f"boundary tilt alpha = {plan.boundary_tilt_deg:.2f} deg")
    print(f"contact height h = {plan.contact_height_mm:.2f} mm")
    movement_subject = "tip" if virtual_tcp_enabled else "arm"
    print(
        f"{movement_subject} total RIGHT movement = h*tan(abs(alpha)) = "
        f"{plan.arm_right_total_mm:.2f} mm"
    )
    print("arm direction = real-world RIGHT / robot -Y")
    print(f"G_max = {plan.max_space_width_mm:.2f} mm")
    print(f"spacer effective length L = {plan.spacer_effective_length_mm:.2f} mm")
    print("SP_ROT angle method = fixed +90 deg")
    print(f"SP_ROT target = {plan.spacer_angle_deg:+.2f} deg")
    print("SP_ROT direction = same as LEFT tilted / positive")
    print(f"high reach offset = +{plan.high_reach_offset_mm:.2f} mm")
    print(f"synchronized step = {float(step_deg):.2f} deg")
    print("\n[STORAGE SPACER TIMING]")
    print(
        "rotation start delay = "
        f"{SPACER_ROTATION_START_DELAY_SEC:.3f} sec"
    )
    print(
        "rotation reset advance = "
        f"{SPACER_ROTATION_RESET_ADVANCE_SEC:.3f} sec"
    )

    for index, rotation_step in enumerate(steps, start=1):
        print("\n[RIGHT-TILTED ROTATE + ARM STEP]")
        print(f"step = {index}/{len(steps)}")
        print(f"angle prev = {rotation_step.angle_prev_deg:.2f} deg")
        print(f"angle next = {rotation_step.angle_next_deg:.2f} deg")
        print(f"final angle = {plan.spacer_angle_deg:.2f} deg")
        print(f"rotation progress = {rotation_step.rotation_progress:.6f}")
        print(
            "SP_ROT command = "
            f"{rotation_step.spacer_command_angle_deg:+.2f} deg"
        )
        print(
            f"{movement_subject} total RIGHT target = "
            f"{plan.arm_right_total_mm:.2f} mm"
        )
        print(
            "arm cumulative RIGHT = "
            f"{rotation_step.arm_cumulative_right_mm:.2f} mm"
        )
        print(
            "robot cumulative dY = "
            f"{rotation_step.robot_cumulative_y_mm:+.2f} mm"
        )
        print(f"robot step dY = {rotation_step.robot_delta_y_mm:+.2f} mm")

        rotation_errors: list[Exception] = []

        virtual_solution = None
        virtual_before_pose: np.ndarray | None = None
        virtual_before_state: SpacerVirtualTcpMechanismState | None = None
        virtual_before_tip: np.ndarray | None = None
        virtual_desired_tip: np.ndarray | None = None
        if virtual_tcp_enabled:
            if initial_virtual_tip is None:
                raise RuntimeError("virtual TCP initial tip is missing")
            virtual_before_state = _read_spacer_virtual_tcp_state()
            virtual_before_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True),
                dtype=np.float64,
            ).reshape(6)
            virtual_before_tip = calculate_spacer_tip_position_robot(
                virtual_before_pose,
                _require_spacer_virtual_tcp_geometry(),
                sp_lin_position_steps=(
                    virtual_before_state.sp_lin_position_steps
                ),
                sp_rot_angle_deg=virtual_before_state.sp_rot_angle_deg,
            )
            virtual_desired_tip = calculate_right_tilted_desired_tip_position(
                initial_virtual_tip,
                contact_height_mm=plan.contact_height_mm,
                boundary_tilt_deg=plan.boundary_tilt_deg,
                rotation_progress=rotation_step.rotation_progress,
            )
            virtual_solution = calculate_virtual_tcp_solution(
                virtual_before_pose,
                virtual_desired_tip,
                _require_spacer_virtual_tcp_geometry(),
                sp_lin_position_steps=(
                    virtual_before_state.sp_lin_position_steps
                ),
                sp_rot_angle_deg=rotation_step.angle_next_deg,
            )

        rotation_delay_sec = (
            SPACER_ROTATION_START_DELAY_SEC if index == 1 else 0.0
        )

        def rotate_at_this_step() -> None:
            try:
                if rotation_delay_sec > 0.0:
                    time.sleep(rotation_delay_sec)
                hand_worker.rotate_spacer(
                    float(rotation_step.spacer_command_angle_deg)
                )
            except Exception as exc:
                rotation_errors.append(exc)

        rotation_thread = threading.Thread(
            target=rotate_at_this_step,
            name=f"right_tilted_sp_rot_step_{index}",
            daemon=False,
        )
        xarm_exception: Exception | None = None
        xarm_ret: Any = None
        rotation_thread.start()
        try:
            if virtual_tcp_enabled:
                if virtual_solution is None:
                    raise RuntimeError("virtual TCP solution is missing")
                compensation = list(
                    virtual_solution.tcp_compensation_robot_mm
                )
                xarm_ret = xarm7.moveL_relative(
                    compensation + [0.0, 0.0, 0.0],
                    asynchronous=False,
                )
            else:
                xarm_ret = xarm7.moveL_y_offset(
                    y_offset=rotation_step.robot_delta_y_mm,
                    asynchronous=False,
                )
        except Exception as exc:
            xarm_exception = exc
        finally:
            rotation_thread.join()

        if rotation_errors and xarm_exception is not None:
            raise RuntimeError(
                "SP_ROT and xArm both failed during RIGHT tilted sync: "
                f"SP_ROT={rotation_errors[0]!r}, xArm={xarm_exception!r}"
            ) from rotation_errors[0]
        if rotation_errors:
            raise RuntimeError(
                "SP_ROT failed during RIGHT tilted sync: "
                f"{rotation_errors[0]}"
            ) from rotation_errors[0]
        if xarm_exception is not None:
            raise RuntimeError(
                "xArm MoveL failed during RIGHT tilted sync"
            ) from xarm_exception
        if xarm_ret != 0:
            raise RuntimeError(
                "xArm MoveL returned an error during RIGHT tilted sync: "
                f"ret={xarm_ret}"
            )
        xarm_state = xarm7.get_state()
        xarm_error = int(xarm7.arm.error_code)
        xarm_warn = int(xarm7.arm.warn_code)
        print(
            "[RIGHT-TILTED ROTATE + ARM STEP] completed: "
            f"state={xarm_state}, error={xarm_error}, warn={xarm_warn}"
        )
        if xarm_state in (4, 5) or xarm_error != 0:
            raise RuntimeError(
                "xArm abnormal after RIGHT tilted synchronized step: "
                f"state={xarm_state}, error={xarm_error}, warn={xarm_warn}"
            )

        if virtual_tcp_enabled:
            if (
                records is None
                or log_path is None
                or sp_lin_target_steps is None
                or initial_virtual_tip is None
                or virtual_before_pose is None
                or virtual_before_state is None
                or virtual_before_tip is None
                or virtual_desired_tip is None
                or virtual_solution is None
            ):
                raise RuntimeError("virtual TCP logging state is incomplete")
            after_state = _read_spacer_virtual_tcp_state()
            after_pose = np.asarray(
                xarm7.get_tcp_pose(is_radian=True),
                dtype=np.float64,
            ).reshape(6)
            after_tip = calculate_spacer_tip_position_robot(
                after_pose,
                _require_spacer_virtual_tcp_geometry(),
                sp_lin_position_steps=after_state.sp_lin_position_steps,
                sp_rot_angle_deg=after_state.sp_rot_angle_deg,
            )
            tip_error = after_tip - virtual_desired_tip
            desired_cumulative_right = float(
                initial_virtual_tip[1] - virtual_desired_tip[1]
            )
            actual_cumulative_right = float(
                initial_virtual_tip[1] - after_tip[1]
            )
            records.append(
                {
                    "type": "spacer_virtual_tcp",
                    "phase": "right_tilted_synchronized_step",
                    "classification": "triangular_left_tilted",
                    "calibration_id": (
                        _require_spacer_virtual_tcp_geometry().calibration_id
                    ),
                    "step": index,
                    "step_count": len(steps),
                    "rotation_progress": rotation_step.rotation_progress,
                    "sp_lin_position_steps": (
                        after_state.sp_lin_position_steps
                    ),
                    "sp_lin_target_steps": float(sp_lin_target_steps),
                    "sp_lin_displacement_mm": (
                        calculate_sp_lin_displacement_mm(
                            _require_spacer_virtual_tcp_geometry(),
                            after_state.sp_lin_position_steps,
                        )
                    ),
                    "sp_rot_command_angle_deg": (
                        rotation_step.spacer_command_angle_deg
                    ),
                    "sp_rot_measured_angle_before_deg": (
                        virtual_before_state.sp_rot_angle_deg
                    ),
                    "sp_rot_measured_angle_deg": (
                        after_state.sp_rot_angle_deg
                    ),
                    "tcp_before_mm_rad": virtual_before_pose.tolist(),
                    "tcp_after_mm_rad": after_pose.tolist(),
                    "tip_offset_tcp_mm": list(
                        virtual_solution.tip_offset_tcp_mm
                    ),
                    "tip_before_robot_mm": virtual_before_tip.tolist(),
                    "predicted_tip_without_compensation_robot_mm": list(
                        virtual_solution.current_tip_robot_mm
                    ),
                    "desired_tip_robot_mm": virtual_desired_tip.tolist(),
                    "required_tcp_robot_mm": list(
                        virtual_solution.required_tcp_robot_mm
                    ),
                    "tcp_compensation_dxyz_mm": list(
                        virtual_solution.tcp_compensation_robot_mm
                    ),
                    "tip_after_robot_mm": after_tip.tolist(),
                    "tip_error_after_mm": tip_error.tolist(),
                    "tip_error_after_norm_mm": float(
                        np.linalg.norm(tip_error)
                    ),
                    "desired_cumulative_tip_right_mm": (
                        desired_cumulative_right
                    ),
                    "actual_cumulative_tip_right_mm": (
                        actual_cumulative_right
                    ),
                }
            )
            _save_storage_0911_motion_log(log_path, records)
            print(
                "[SPACER VIRTUAL TCP] RIGHT step "
                f"{index}/{len(steps)} desired/actual cumulative RIGHT = "
                f"{desired_cumulative_right:.3f}/"
                f"{actual_cumulative_right:.3f} mm, "
                f"tip error norm={np.linalg.norm(tip_error):.3f} mm"
            )

    robot_delta_y = -plan.arm_right_total_mm
    print("[RIGHT-TILTED CONTROL DONE]")
    print(f"final SP_ROT = {plan.spacer_angle_deg:+.2f} deg")
    if virtual_tcp_enabled:
        print(
            "tip target method = -Y h*tan(abs(alpha)); xArm dXYZ includes "
            "SP_ROT virtual-TCP compensation"
        )
    else:
        print(f"final robot Y shift = {robot_delta_y:+.2f} mm")
        print("xArm total method = -h*tan(abs(alpha)); L*sin(theta) not used")
    print("continue insertion without Y recenter = True")
    return robot_delta_y




def _save_storage_0911_motion_log(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    """Atomically persist the plan and every measured TCP checkpoint."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        f".{path.name}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)


def _record_storage_0911_tcp(
    *,
    xarm7: Any,
    label: str,
    phase: str,
    records: list[dict[str, Any]],
    log_path: Path,
) -> np.ndarray:

    pose = np.asarray(
        xarm7.get_tcp_pose(
            is_radian=True
        ),
        dtype=np.float64,
    ).reshape(6)

    if not np.isfinite(pose).all():
        raise RuntimeError(
            f"non-finite TCP pose at "
            f"{label}/{phase}"
        )

    records.append(
        {
            "type": "tcp_checkpoint",
            "label": label,
            "phase": phase,
            "tcp_pose_mm_rad": pose.tolist(),
        }
    )

    _save_storage_0911_motion_log(
        log_path,
        records,
    )

    print(
        f"[{label}] {phase} TCP XYZ = "
        f"[{pose[0]:.3f}, "
        f"{pose[1]:.3f}, "
        f"{pose[2]:.3f}] mm"
    )

    return pose

def move_storage_0911_absolute_approach(
    *,
    xarm7: Any,
    reach_target_xyz: Any,
    roll_offset_rad: float,
    apply_roll: bool,
    records: list[dict[str, Any]],
    log_path: Path,
    velocity: float,
    acceleration: float,
    rpy_offsets_rad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    backoff_mm: float = APPROACH_BACKOFF_MM,
) -> np.ndarray:
    """書架右側専用：X/Y/Roll補正付きアプローチ。"""

    label = "0911 APPROACH"
    side = "right"

    before = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="before",
        records=records,
        log_path=log_path,
    )

    original_target_xyz = np.asarray(
        reach_target_xyz,
        dtype=np.float64,
    ).reshape(3)

    if not np.isfinite(original_target_xyz).all():
        raise RuntimeError("non-finite reach target")

    if not math.isfinite(roll_offset_rad):
        raise RuntimeError("invalid roll offset")

    # Set backoff_mm=0 to reach the recognition target in one MoveL.
    if not math.isfinite(backoff_mm) or backoff_mm < 0.0:
        raise RuntimeError(f"invalid approach backoff: {backoff_mm}")
    approach_target_xyz = original_target_xyz.copy()
    approach_target_xyz[0] -= float(backoff_mm)

    # 補正量を初期化
    x_offset_mm = 0.0
    y_offset_mm = 0.0
    calib_rad = 0.0

    if apply_roll and abs(roll_offset_rad) > 1e-8:
        d_roll_rad = float(roll_offset_rad)

        # ===== 書架右側の既存補正式 =====
        roll_micro_calib_mm = (
            RIGHT_REACH_MICRO_CALIB_SCALE_MM * max(
                RIGHT_REACH_MICRO_CALIB_MIN_FACTOR,
                abs(d_roll_rad) / np.deg2rad(RIGHT_REACH_MICRO_CALIB_REFERENCE_DEG)
            )
        )

        roll_calib_right = (
            RIGHT_REACH_POSITION_CALIB_QUADRATIC * d_roll_rad**2
            + RIGHT_REACH_POSITION_CALIB_LINEAR * d_roll_rad
            + RIGHT_REACH_POSITION_CALIB_CONSTANT_MM
            - roll_micro_calib_mm
        )

        target_position_calib_right = 0.0

        calib_rad_roll = (
            RIGHT_REACH_ROLL_CALIB_QUADRATIC_RAD * d_roll_rad**2
            + RIGHT_REACH_ROLL_CALIB_LINEAR_RAD * d_roll_rad
            + RIGHT_REACH_ROLL_CALIB_CONSTANT_RAD
        )

        calib_rad_y = 0.0

        u_offset_mm = (
            roll_calib_right
            + target_position_calib_right
            + RIGHT_REACH_POSITION_CALIB_BASE_OFFSET_MM
        )

        calib_rad = calib_rad_roll + calib_rad_y

        y_offset_mm = (
            u_offset_mm / np.cos(d_roll_rad)
        )

    # ===== 目標TCP姿勢 =====
    target_pose = before.copy()

    target_pose[0] = approach_target_xyz[0] + x_offset_mm
    target_pose[1] = approach_target_xyz[1] + y_offset_mm
    target_pose[2] = approach_target_xyz[2]

    if apply_roll:
        target_pose[3] = (
            before[3] + roll_offset_rad + calib_rad
        )
    extra_rpy = np.asarray(rpy_offsets_rad, dtype=np.float64).reshape(3)
    if not np.isfinite(extra_rpy).all():
        raise RuntimeError("non-finite approach RPY offsets")
    target_pose[3:6] += extra_rpy

    if not np.isfinite(target_pose).all():
        raise RuntimeError("non-finite calibrated target pose")

    print(f"\n[{label}]")
    print(f"side = {side}")
    print(f"apply_roll = {apply_roll}")

    print(
        f"recognition Roll offset = "
        f"{np.degrees(roll_offset_rad):+.3f} deg"
    )

    print(f"X correction = {x_offset_mm:+.3f} mm")
    print(f"Y correction = {y_offset_mm:+.3f} mm")

    print(
        f"Roll calibration = "
        f"{np.degrees(calib_rad):+.3f} deg"
    )

    print(
        f"approach backoff = "
        f"{backoff_mm:.3f} mm"
    )

    print(
        f"original target XYZ = "
        f"{original_target_xyz.tolist()}"
    )

    print(
        f"target TCP pose = "
        f"{target_pose.tolist()}"
    )

    records.append({
        "type": "motion_command",
        "label": label,
        "side": side,
        "apply_roll": bool(apply_roll),
        "original_reach_target_xyz_mm":
            original_target_xyz.tolist(),
        "approach_backoff_mm":
            float(backoff_mm),
        "roll_offset_rad":
            float(roll_offset_rad),
        "roll_calibration_rad":
            float(calib_rad),
        "x_offset_mm":
            float(x_offset_mm),
        "y_offset_mm":
            float(y_offset_mm),
        "rpy_offsets_rad": extra_rpy.tolist(),
        "target_tcp_pose_mm_rad":
            target_pose.tolist(),
        "velocity_mm_s":
            float(velocity),
        "acceleration_mm_s2":
            float(acceleration),
    })

    _save_storage_0911_motion_log(
        log_path,
        records,
    )

    # ===== xArm移動 =====
    public_move_l = getattr(xarm7, "moveL", None)

    if callable(public_move_l):
        ret = public_move_l(
            target_pose.tolist(),
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=False,
        )
    else:
        ret = xarm7._moveL(
            target_pose.tolist(),
            velocity,
            acceleration,
            False,
        )

    print(f"[{label}] MoveL ret = {ret}")

    if ret != 0:
        raise RuntimeError(
            f"0911 absolute approach failed: ret={ret}"
        )

    after = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="after",
        records=records,
        log_path=log_path,
    )

    position_error = target_pose[:3] - after[:3]
    error_norm = float(np.linalg.norm(position_error))

    print(
        f"[{label}] position error = "
        f"{position_error.tolist()} mm"
    )

    print(
        f"[{label}] position error norm = "
        f"{error_norm:.3f} mm"
    )

    print(
        f"[{label}] actual Roll = "
        f"{np.degrees(after[3]):+.3f} deg"
    )

    return after

def move_storage_post_release(
    *,
    xarm7: Any,
    retreat_x_mm: float,
    lower_z_mm: float = 0.0,
    velocity: float,
    acceleration: float,
) -> int:
    """書籍開放後のX方向退避・Z方向下降。"""

    curr_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True),
        dtype=np.float64,
    ).reshape(6)

    target_pose = curr_pose.copy()

    target_pose[0] -= retreat_x_mm
    target_pose[2] -= lower_z_mm

    print("[POST STORAGE] before =", curr_pose.tolist())
    print("[POST STORAGE] target =", target_pose.tolist())
    print(f"[POST STORAGE] retreat X = {-retreat_x_mm:+.1f} mm")
    print(f"[POST STORAGE] lower Z = {-lower_z_mm:+.1f} mm")

    ret = xarm7._moveL(
        target_pose.tolist(),
        velocity,
        acceleration,
        False,
    )

    if ret != 0:
        raise RuntimeError(f"post-storage motion failed: ret={ret}")

    return ret


def require_sp_lin_retraction_confirmed(result: Any) -> dict[str, Any]:
    """Fail closed unless 1011 absolute-position retraction is proven."""
    if not isinstance(result, dict):
        raise RuntimeError(
            f"SP_LIN retraction returned no verifiable result: {result!r}"
        )
    if result.get("retraction_confirmed") is not True:
        raise RuntimeError(
            "SP_LIN retraction was not confirmed; final book push and release "
            f"are prohibited: {result!r}"
        )
    if (
        result.get("completion_method") != "1011_absolute_position"
        or result.get("reason") != "absolute_sp_lin_back_reached"
    ):
        raise RuntimeError(
            "SP_LIN retraction used an unverified completion method; final "
            f"book push and release are prohibited: {result!r}"
        )
    try:
        target = int(result["target_position"])
        measured = int(result["measured_position"])
        reported_error = int(result["position_error"])
        tolerance = int(result["position_tolerance"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "SP_LIN retraction position evidence is incomplete; final book "
            f"push and release are prohibited: {result!r}"
        ) from exc
    actual_error = abs(measured - target)
    if tolerance < 0 or reported_error != actual_error or actual_error > tolerance:
        raise RuntimeError(
            "SP_LIN retraction position evidence is inconsistent; final book "
            f"push and release are prohibited: {result!r}"
        )
    return result


def move_storage_0911_relative_x(
    *,
    xarm7: Any,
    distance_mm: float,
    label: str,
    records: list[dict[str, Any]],
    log_path: Path,
    velocity: float,
    acceleration: float,
) -> np.ndarray:

    before = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="before",
        records=records,
        log_path=log_path,
    )

    delta = [
        float(distance_mm),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    print(
        f"[{label}] command dX = "
        f"{float(distance_mm):+.1f} mm"
    )

    print(
        f"[{label}] relative MoveL = "
        f"{delta}"
    )

    records.append(
        {
            "type": "motion_command",
            "label": label,
            "delta_pose_mm_rad": delta,
            "velocity_mm_s": float(
                velocity
            ),
            "acceleration_mm_s2": float(
                acceleration
            ),
        }
    )

    _save_storage_0911_motion_log(
        log_path,
        records,
    )

    ret = xarm7.moveL_relative(
        delta,
        velocity=velocity,
        acceleration=acceleration,
        asynchronous=False,
    )

    after = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="after",
        records=records,
        log_path=log_path,
    )

    print(
        f"[{label}] MoveL ret = {ret}"
    )

    print(
        f"[{label}] actual X movement = "
        f"{after[0] - before[0]:+.3f} mm"
    )

    if ret != 0:
        raise RuntimeError(
            f"{label} failed: ret={ret}"
        )

    return after

def move_storage_0911_tilted_lower(
    *,
    xarm7: Any,
    classification: str,
    normal_target_z_mm: float,
    high_reach_target_z_mm: float,
    records: list[dict[str, Any]],
    log_path: Path,
    velocity: float,
    acceleration: float,
) -> np.ndarray:
    """55mm挿入後、設定した量だけZ方向へ下降する。"""

    label = "0911 TILTED LOWER"

    if classification not in {
        "triangular_left_tilted",
        "triangular_right_tilted",
    }:
        raise RuntimeError(
            f"tilted lowering requested for {classification}"
        )

    lowering_amount = float(STORAGE_TILTED_LOWER_MM)

    if not math.isfinite(lowering_amount) or lowering_amount < 0.0:
        raise RuntimeError(
            f"invalid lowering amount: {lowering_amount}"
        )

    normal_target_z = float(normal_target_z_mm)
    high_reach_target_z = float(high_reach_target_z_mm)

    before = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="before",
        records=records,
        log_path=log_path,
    )

    # 現在位置から指定量だけ下げる
    final_target_z = float(before[2]) - lowering_amount

    print(f"\n[{label}]")
    print(f"[{label}] classification = {classification}")
    print(f"[{label}] normal target Z = {normal_target_z:.3f} mm")
    print(f"[{label}] high reach target Z = {high_reach_target_z:.3f} mm")
    print(f"[{label}] configured lowering = {lowering_amount:.3f} mm")
    print(f"[{label}] current Z = {before[2]:.3f} mm")
    print(f"[{label}] final target Z = {final_target_z:.3f} mm")

    records.append({
        "type": "motion_command",
        "label": label,
        "classification": classification,
        "normal_target_z_mm": normal_target_z,
        "high_reach_target_z_mm": high_reach_target_z,
        "lowering_amount_mm": lowering_amount,
        "final_target_z_mm": final_target_z,
        "delta_z_mm": -lowering_amount,
        "velocity_mm_s": float(velocity),
        "acceleration_mm_s2": float(acceleration),
        "skipped": lowering_amount == 0.0,
    })

    _save_storage_0911_motion_log(log_path, records)

    # 0mmなら移動命令を出さない
    if lowering_amount == 0.0:
        print(f"[{label}] skipped: lowering = 0 mm")
        return before

    # 設定量だけZ方向へ下降
    ret = xarm7.moveL_z_offset(
        z_offset=-lowering_amount,
        velocity=velocity,
        acceleration=acceleration,
        asynchronous=False,
    )

    print(f"[{label}] MoveL ret = {ret}")

    if ret != 0:
        raise RuntimeError(
            f"{label} failed: ret={ret}"
        )

    after = _record_storage_0911_tcp(
        xarm7=xarm7,
        label=label,
        phase="after",
        records=records,
        log_path=log_path,
    )

    print(
        f"[{label}] actual Z movement = "
        f"{after[2] - before[2]:+.3f} mm"
    )

    return after


def _require_spacer_virtual_tcp_geometry() -> SpacerVirtualTcpGeometry:
    """Return measured spacer geometry or fail closed."""
    geometry = SPACER_VIRTUAL_TCP_GEOMETRY

    if geometry is None:
        raise RuntimeError(
            "spacer virtual TCP geometry is unavailable: "
            f"{SPACER_VIRTUAL_TCP_UNAVAILABLE_REASON}"
        )

    return geometry


def validate_spacer_virtual_tcp_runtime_configuration() -> None:
    """Fail closed before motion when virtual-TCP inputs are incomplete."""
    if not ENABLE_SPACER_VIRTUAL_TCP:
        return
    if SPACER_VIRTUAL_TCP_GEOMETRY is None:
        raise RuntimeError(
            "spacer virtual TCP is enabled without measured geometry: "
            f"{SPACER_VIRTUAL_TCP_UNAVAILABLE_REASON}"
        )
    if not callable(SPACER_VIRTUAL_TCP_STATE_READER):
        raise RuntimeError(
            "spacer virtual TCP is enabled without a measured SP_LIN/SP_ROT "
            "state reader; commanded targets must not be used as actual state"
        )


def _read_spacer_virtual_tcp_state() -> SpacerVirtualTcpMechanismState:
    validate_spacer_virtual_tcp_runtime_configuration()
    state = SPACER_VIRTUAL_TCP_STATE_READER()
    if not isinstance(state, SpacerVirtualTcpMechanismState):
        raise RuntimeError(
            "SPACER_VIRTUAL_TCP_STATE_READER must return "
            "SpacerVirtualTcpMechanismState"
        )
    return state


def _spacer_virtual_tcp_status_record(
    classification: str,
) -> dict[str, Any]:
    """Describe why reach/control is active or safely left unchanged."""
    enabled = bool(ENABLE_SPACER_VIRTUAL_TCP)
    calibrated = SPACER_VIRTUAL_TCP_GEOMETRY is not None
    state_reader_available = callable(SPACER_VIRTUAL_TCP_STATE_READER)
    return {
        "type": "spacer_virtual_tcp",
        "phase": "configuration",
        "classification": classification,
        "enabled": enabled,
        "calibrated": calibrated,
        "measured_state_reader_available": state_reader_available,
        "initial_reach_virtual_tcp_applied": False,
        "initial_reach_reason": (
            "the recognition-derived reach target is not proven to be a "
            "spacer-tip contact target"
        ),
        "reason": (
            None
            if enabled and calibrated and state_reader_available
            else SPACER_VIRTUAL_TCP_UNAVAILABLE_REASON
        ),
    }


def _record_left_tilted_virtual_tcp_rotation(
    *,
    xarm7: Any,
    initial_tcp_pose: np.ndarray,
    initial_state: SpacerVirtualTcpMechanismState,
    initial_tip_robot_mm: np.ndarray,
    sp_lin_target_steps: float,
    records: list[dict[str, Any]],
    log_path: Path,
) -> None:
    """Log LEFT-tilted tip drift without introducing a lateral trajectory."""
    if SPACER_VIRTUAL_TCP_GEOMETRY is None:
        raise RuntimeError("spacer virtual TCP geometry disappeared at runtime")
    after_state = _read_spacer_virtual_tcp_state()
    after_tcp_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True),
        dtype=np.float64,
    ).reshape(6)
    after_tip = calculate_spacer_tip_position_robot(
        after_tcp_pose,
        _require_spacer_virtual_tcp_geometry(),
        sp_lin_position_steps=after_state.sp_lin_position_steps,
        sp_rot_angle_deg=after_state.sp_rot_angle_deg,
    )
    hold_solution = calculate_virtual_tcp_solution(
        after_tcp_pose,
        initial_tip_robot_mm,
        _require_spacer_virtual_tcp_geometry(),
        sp_lin_position_steps=after_state.sp_lin_position_steps,
        sp_rot_angle_deg=after_state.sp_rot_angle_deg,
    )
    tip_error = after_tip - initial_tip_robot_mm
    records.append(
        {
            "type": "spacer_virtual_tcp",
            "phase": "left_tilted_rotation_diagnostic",
            "classification": "triangular_right_tilted",
            "calibration_id": _require_spacer_virtual_tcp_geometry().calibration_id,
            "lateral_trajectory_applied": False,
            "lateral_trajectory_reason": (
                "a unique LEFT-tilted desired lateral tip path is not defined"
            ),
            "sp_lin_position_steps": after_state.sp_lin_position_steps,
            "sp_lin_target_steps": float(sp_lin_target_steps),
            "sp_lin_displacement_mm": calculate_sp_lin_displacement_mm(
                _require_spacer_virtual_tcp_geometry(),
                after_state.sp_lin_position_steps,
            ),
            "sp_rot_angle_before_deg": initial_state.sp_rot_angle_deg,
            "sp_rot_angle_after_deg": after_state.sp_rot_angle_deg,
            "tcp_before_mm_rad": initial_tcp_pose.tolist(),
            "tcp_after_mm_rad": after_tcp_pose.tolist(),
            "tip_before_robot_mm": initial_tip_robot_mm.tolist(),
            "tip_offset_tcp_mm": list(hold_solution.tip_offset_tcp_mm),
            "tip_after_robot_mm": after_tip.tolist(),
            "diagnostic_hold_tip_robot_mm": initial_tip_robot_mm.tolist(),
            "diagnostic_required_tcp_robot_mm": list(
                hold_solution.required_tcp_robot_mm
            ),
            "diagnostic_compensation_dxyz_mm": list(
                hold_solution.tcp_compensation_robot_mm
            ),
            "tip_error_after_mm": tip_error.tolist(),
            "tip_error_after_norm_mm": float(np.linalg.norm(tip_error)),
        }
    )
    _save_storage_0911_motion_log(log_path, records)
    print(
        "[SPACER VIRTUAL TCP] LEFT-tilted diagnostic only; "
        f"tip error={tip_error.tolist()} mm"
    )


# Storage-cycle fine-grained motion and hand handling; call from main.


def wait_xarm_motion_done(xarm7: Any, timeout: float = XARM_MOTION_DONE_TIMEOUT_SEC) -> None:
    start_time = time.monotonic()
    moving_detected = False
    while True:
        result = xarm7.arm.get_is_moving()
        if isinstance(result, bool):
            moving = result
        elif isinstance(result, (tuple, list)) and len(result) >= 2:
            if int(result[0]) != 0:
                raise RuntimeError(f"get_is_moving failed: {result}")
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
        if elapsed >= XARM_MOTION_IDLE_CONFIRM_SEC and not moving_detected and not moving:
            return
        if elapsed >= timeout:
            raise RuntimeError(
                f"xArm motion timeout: {elapsed:.1f} sec"
            )
        time.sleep(XARM_MOTION_POLL_INTERVAL_SEC)


def restore_tilted_pre_insert_rpy(
    *, xarm7: Any, classification: str, spacer_required: bool,
    image_guide_angle_deg: float, pre_insert_original_pose: np.ndarray,
    motion_records: list[dict[str, Any]], motion_log_path: Path,
) -> float:
    """Restore left/right tilted insertion Roll/Yaw, preserving XYZ and Pitch."""
    # 実世界RIGHT傾斜はRoll維持、LEFT傾斜は基準Roll-abs(alpha)/2。
    # XYZは固定し、Pitchは現在値を維持。Yawは既存の基準値へ復帰。
    if spacer_required and classification in {
        "triangular_left_tilted", "triangular_right_tilted"
    }:
        if pre_insert_original_pose is None:
            raise RuntimeError("Tilted pre-insert original pose is missing")

        restore_start_pose = np.asarray(
            xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
        ).reshape(6)
        restore_target_pose = restore_start_pose.copy()  # hold current XYZ
        # SP_ROTにも使用した傾斜角の1/2をRollに適用する。
        # 同一の値を使うことで回転角と挿入姿勢の補正を揃える。
        left_book_tilt_deg = abs(
            90.0 - float(image_guide_angle_deg)
        )
        if classification == "triangular_left_tilted":
            # 実世界RIGHT傾斜：Rollは復元動作で変更しない。
            restore_roll_offset_deg = 0.0
            restore_target_pose[3] = float(restore_start_pose[3])
        else:
            # 実世界LEFT傾斜：基準Roll - |alpha|/2。
            restore_roll_offset_deg = left_book_tilt_deg * TILTED_PRE_INSERT_ROLL_FACTOR
            restore_target_pose[3] = (
                float(pre_insert_original_pose[3])
                - np.deg2rad(restore_roll_offset_deg)
            )
        restore_target_pose[4] = float(restore_start_pose[4])  # 1回目はPitch維持
        restore_target_pose[5] = float(pre_insert_original_pose[5])

        print("\n[LEFT-BOOK PRE-INSERT RPY RESTORE]")
        print("start pose =", restore_start_pose.tolist())
        print("target pose =", restore_target_pose.tolist())
        motion_records.append({
            "type": "motion_command",
            "label": "TILTED PRE-INSERT RPY RESTORE (XYZ fixed)",
            "start_tcp_pose_mm_rad": restore_start_pose.tolist(),
            "target_tcp_pose_mm_rad": restore_target_pose.tolist(),
            "velocity_mm_s": float(LEFT_TILTED_PRE_INSERT_YAW_VELOCITY_MM_S),
            "acceleration_mm_s2": float(LEFT_TILTED_PRE_INSERT_YAW_ACCELERATION_MM_S2),
        })
        _save_storage_0911_motion_log(motion_log_path, motion_records)

        restore_ret = xarm7._moveL(
            restore_target_pose.tolist(),
            float(LEFT_TILTED_PRE_INSERT_YAW_VELOCITY_MM_S),
            float(LEFT_TILTED_PRE_INSERT_YAW_ACCELERATION_MM_S2),
            False,
        )
        if restore_ret != 0:
            raise RuntimeError(
                f"Tilted pre-insert RPY restore failed: ret={restore_ret}"
            )
        wait_xarm_motion_done(xarm7)
        time.sleep(0.5)  # 姿勢整定待ち
        assert_xarm_normal(xarm7)
        restored_pose = np.asarray(
            xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
        ).reshape(6)
        xyz_error_mm = restored_pose[:3] - restore_target_pose[:3]
        rpy_error_deg = np.rad2deg(np.arctan2(
            np.sin(restored_pose[3:6] - restore_target_pose[3:6]),
            np.cos(restored_pose[3:6] - restore_target_pose[3:6]),
        ))
        print("XYZ restoration error [mm] =", xyz_error_mm.tolist())
        print("RPY restoration error [deg] =", rpy_error_deg.tolist())
        if np.any(np.abs(xyz_error_mm) > STORAGE_INSERT_XYZ_TOLERANCE_MM):
            raise RuntimeError("Tilted XYZ changed during RPY restore")
        if np.any(np.abs(rpy_error_deg) > STORAGE_INSERT_YAW_TOLERANCE_DEG):
            raise RuntimeError("Tilted RPY restore incomplete")
        print("[TILTED BOOK] RPY restored; ready for +X insertion")
    return restore_roll_offset_deg


def reverse_sp_rot_one_second_after_insert(
    *, hand_worker: Any, insertion_command_started: threading.Event,
    insertion_reverse_cancel: threading.Event, insertion_reverse_done: threading.Event,
    insertion_reverse_errors: list[Exception],
) -> None:
    try:
        insertion_command_started.wait()
        if insertion_reverse_cancel.wait(SP_ROT_REVERSE_AFTER_INSERT_SEC):
            return
        angle = float(SPACER_RESET_OVERSHOOT_DEG)
        if not (np.isfinite(angle) and 0.0 < angle <= MAX_SP_ROT_OVERSHOOT_DEG):
            raise ValueError(f"invalid SP_ROT reverse angle: {angle}")
        print(f"[INSERT +1s] SP_ROT reverse to {-angle:+.2f} deg")
        hand_worker.rotate_spacer(-angle)
        print("[INSERT +1s] SP_ROT reverse complete")
    except Exception as exc:
        insertion_reverse_errors.append(exc)
    finally:
        insertion_reverse_done.set()


def execute_storage_first_insert(
    *, xarm7: Any, classification: str, spacer_required: bool,
    pre_insert_original_pose: np.ndarray,
    restore_roll_offset_deg: float,
    tilted_reach_z_offset_mm: float | None,
    normal_reach_target_xyz: np.ndarray,
    reach_target_xyz: np.ndarray,
    spacer_insert_velocity: float, spacer_insert_acceleration: float,
    motion_records: list[dict[str, Any]], motion_log_path: Path,
    on_start: Any,
    first_insert_y_restore_mm: float = 0.0,  # 嶋崎改良：1回目に前倒しするY復帰量
) -> np.ndarray:
    """Execute first +X insertion with the same XYZ/RPY guards and start gate."""
    start_insert_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
    ).reshape(6)
    insert_end_pose = start_insert_pose.copy()
    insert_end_pose[0] += float(INSERT_WITH_SPACER_MM)
    # 2回目の挿入では、高いリーチ姿勢からのZ下降を+X挿入と同じMoveLに統合する。
    if classification in {
        "triangular_left_tilted",
        "triangular_right_tilted",
    }:
        if tilted_reach_z_offset_mm is None:
            raise RuntimeError("tilted high-reach Z offset is missing")
        insert_end_pose[2] += float(
            normal_reach_target_xyz[2] - reach_target_xyz[2]
        )
    # Right-side tilted book only: advance +X and +Y simultaneously.
    # LEFT-book tilt has already restored RPY before this MoveL.
    if classification == "triangular_left_tilted":
        insert_end_pose[1] += RIGHT_TILTED_INSERT_Y_MM
    # 嶋崎改良 開始：実世界左側書籍の傾斜時のみY復帰の一部を1回目に前倒し
    early_y_restore_mm = float(first_insert_y_restore_mm)
    if not np.isfinite(early_y_restore_mm):
        raise RuntimeError("nonfinite first insertion Y restoration")
    if spacer_required and classification == "triangular_right_tilted":
        insert_end_pose[1] += early_y_restore_mm
    elif early_y_restore_mm != 0.0:
        raise RuntimeError("first insertion Y restoration is not valid for this classification")
    # 嶋崎改良 終了
    # LEFT-book tilt: hold restored Roll/Pitch/Yaw during +X.
    # RIGHT-book tilt: restore Yaw only (Pitch was not modified).

    if classification == "triangular_left_tilted":
        # 実世界RIGHT傾斜：1回目挿入でも現在のRollを維持。
        insert_end_pose[3] = float(start_insert_pose[3])
    elif classification == "triangular_right_tilted":
        # 実世界LEFT傾斜：従来の目標角度を維持。
        insert_end_pose[3] = (
            float(pre_insert_original_pose[3])
            - np.deg2rad(restore_roll_offset_deg)
        )

    # 1回目の挿入では左右ともPitchを変更しない。
    if classification in {
        "triangular_left_tilted",
        "triangular_right_tilted",
    }:
        insert_end_pose[4] = float(start_insert_pose[4])

    insert_end_pose[5] = float(pre_insert_original_pose[5])

    print("\n[0911 SPACER INSERT WITH YAW RESTORE]")
    print("start pose =", start_insert_pose.tolist())
    print("target pose =", insert_end_pose.tolist())
    print("robot +X distance [mm] =", float(INSERT_WITH_SPACER_MM))
    # 嶋崎改良：実際に指令するY移動量を表示
    print("robot +Y distance [mm] =", float(insert_end_pose[1] - start_insert_pose[1]))
    roll_info = ("held (no Roll change)" if classification == "triangular_left_tilted"
                 else "base-abs(alpha)/2")
    print(f"First insertion: Pitch held; Roll={roll_info}; Yaw restored")
    motion_records.append({
        "type": "motion_command",
        "label": "0911 SPACER INSERT WITH YAW RESTORE",
        "start_tcp_pose_mm_rad": start_insert_pose.tolist(),
        "target_tcp_pose_mm_rad": insert_end_pose.tolist(),
        "velocity_mm_s": float(spacer_insert_velocity),
        "acceleration_mm_s2": float(spacer_insert_acceleration),
    })
    _save_storage_0911_motion_log(motion_log_path, motion_records)
    if spacer_required:
        on_start()
    ret = xarm7._moveL(
        insert_end_pose.tolist(),
        float(spacer_insert_velocity),
        float(spacer_insert_acceleration),
        False,
    )
    if ret != 0:
        raise RuntimeError(f"Yaw-restoring insertion failed: ret={ret}")
    spacer_insert_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=np.float64,
    ).reshape(6)
    final_yaw_error = np.arctan2(
        np.sin(spacer_insert_pose[5] - pre_insert_original_pose[5]),
        np.cos(spacer_insert_pose[5] - pre_insert_original_pose[5]),
    )
    print("after insert TCP =", spacer_insert_pose.tolist())
    position_error_xyz = insert_end_pose[:3] - spacer_insert_pose[:3]
    print("insertion XYZ target error [mm] =", position_error_xyz.tolist())
    xarm_state = xarm7.get_state()
    xarm_error = int(xarm7.arm.error_code)
    if xarm_state in (4, 5) or xarm_error != 0:
        raise RuntimeError(
            f"xArm abnormal after insertion: state={xarm_state}, error={xarm_error}"
        )
    if np.any(np.abs(position_error_xyz) > STORAGE_INSERT_XYZ_TOLERANCE_MM):
        raise RuntimeError(
            "Insertion XYZ target not reached; stop before spacer reset/retraction: "
            f"error_xyz_mm={position_error_xyz.tolist()}"
        )
    # 1回目の挿入でPitchが開始時の角度を維持したことを確認する。
    if classification in {
        "triangular_left_tilted", "triangular_right_tilted"
    }:
        first_pitch_error = np.arctan2(
            np.sin(spacer_insert_pose[4] - start_insert_pose[4]),
            np.cos(spacer_insert_pose[4] - start_insert_pose[4]),
        )
        print(
            "[FIRST INSERT] Pitch hold error = "
            f"{np.rad2deg(first_pitch_error):+.3f} deg"
        )
        if abs(np.rad2deg(first_pitch_error)) > STORAGE_INSERT_YAW_TOLERANCE_DEG:
            raise RuntimeError("Pitch changed during first insertion")

    print(f"Yaw restoration error = {np.rad2deg(final_yaw_error):+.3f} deg")
    if abs(np.rad2deg(final_yaw_error)) > STORAGE_INSERT_YAW_TOLERANCE_DEG:
        raise RuntimeError("Yaw did not return to the pre-tilt angle")
    return spacer_insert_pose


def execute_storage_final_push_with_z_lowering(
    *, xarm7: Any, classification: str, spacer_required: bool,
    pre_insert_original_pose: np.ndarray | None,
    motion_records: list[dict[str, Any]], motion_log_path: Path,
    tilted_pre_insert_y_mm: float = 0.0,
) -> np.ndarray:
    start_pose = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=float,
    ).reshape(6)
    target_pose = start_pose.copy()
    target_pose[0] += float(FINAL_BOOK_PUSH_MM)
    # 嶋崎改良：呼び出し側から受け取る未復帰分だけを最後に相殺する。
    # triangular_right_tilted = physical LEFT book tilted.
    y_restore_mm = (
        -float(tilted_pre_insert_y_mm)
        if spacer_required and classification == "triangular_right_tilted"
        else 0.0
    )
    if not np.isfinite(y_restore_mm):
        raise RuntimeError("nonfinite tilted pre-insert Y restoration")
    target_pose[1] += y_restore_mm
    target_pose[2] -= float(STORAGE_RELEASE_LOWER_Z_MM)
    # 2回目の挿入(+X/-Z)と同時にPitchを従来の復帰目標へ戻す。
    if spacer_required and pre_insert_original_pose is not None:
        if classification == "triangular_right_tilted":
            target_pose[4] = float(pre_insert_original_pose[4])
        elif classification == "triangular_left_tilted":
            target_pose[4] = (
                float(pre_insert_original_pose[4])
                - np.deg2rad(LEFT_BOOK_TILTED_REACH_PITCH_DEG)
            )
    print("\n[0911 FINAL PUSH + RELEASE Z SIMULTANEOUS]")
    print("start pose =", start_pose.tolist())
    print("target pose =", target_pose.tolist())
    print(f"command dX={FINAL_BOOK_PUSH_MM:+.2f} mm, "
          f"dY={y_restore_mm:+.2f} mm, "
          f"dZ={-STORAGE_RELEASE_LOWER_Z_MM:+.2f} mm")
    motion_records.append({
        "type": "motion_command",
        "label": "0911 FINAL PUSH + RELEASE Z SIMULTANEOUS",
        "start_tcp_pose_mm_rad": start_pose.tolist(),
        "target_tcp_pose_mm_rad": target_pose.tolist(),
        "y_restoration_mm": y_restore_mm,
        "velocity_mm_s": float(FINAL_BOOK_PUSH_VELOCITY_MM_S),
        "acceleration_mm_s2": float(FINAL_BOOK_PUSH_ACCELERATION_MM_S2),
    })
    _save_storage_0911_motion_log(motion_log_path, motion_records)
    ret = xarm7._moveL(
        target_pose.tolist(),
        float(FINAL_BOOK_PUSH_VELOCITY_MM_S),
        float(FINAL_BOOK_PUSH_ACCELERATION_MM_S2),
        False,
    )
    if ret != 0:
        raise RuntimeError(f"final simultaneous XZ MoveL failed: ret={ret}")
    actual = np.asarray(
        xarm7.get_tcp_pose(is_radian=True), dtype=float,
    ).reshape(6)
    xyz_error = target_pose[:3] - actual[:3]
    state = xarm7.get_state()
    error = int(xarm7.arm.error_code)
    print("[FINAL XZ] actual pose =", actual.tolist())
    print("[FINAL XZ] XYZ target error [mm] =", xyz_error.tolist())
    if spacer_required and classification in {
        "triangular_left_tilted", "triangular_right_tilted"
    }:
        pitch_error_deg = float(np.rad2deg(np.arctan2(
            np.sin(actual[4] - target_pose[4]),
            np.cos(actual[4] - target_pose[4]),
        )))
        print(f"[SECOND INSERT] Pitch restoration error = {pitch_error_deg:+.3f} deg")
        if abs(pitch_error_deg) > STORAGE_INSERT_YAW_TOLERANCE_DEG:
            raise RuntimeError(
                f"Second insertion Pitch restoration failed: {pitch_error_deg:+.3f} deg"
            )
    if (state in (4, 5) or error != 0
            or np.any(np.abs(xyz_error) > STORAGE_INSERT_XYZ_TOLERANCE_MM)):
        raise RuntimeError("final XZ pose was not reached: "
                           f"state={state}, error={error}, "
                           f"xyz_error={xyz_error.tolist()}")
    return actual


def reset_then_retract_during_final_push(
    *, hand_worker: Any, start_gate: threading.Event,
    insertion_reverse_done: threading.Event,
    insertion_reverse_errors: list[Exception],
    insertion_reverse_cancel: threading.Event,
    mechanism_status: dict[str, bool], mechanism_errors: list[Exception],
    rotation_overtravel_done: threading.Event, rotation_home_done: threading.Event,
) -> None:
    try:
        start_gate.wait()
        angle = float(SPACER_RESET_OVERSHOOT_DEG)
        hold_sec = SP_ROT_ZERO_AFTER_LIN_START_SEC  # from worker acknowledgment
        if not (np.isfinite(angle) and 0.0 < angle <= MAX_SP_ROT_OVERSHOOT_DEG):
            raise ValueError(f"invalid SP_ROT reverse overshoot: {angle}")
        if not (np.isfinite(hold_sec) and hold_sec >= 0.0):
            raise ValueError(f"invalid SP_ROT overshoot hold: {hold_sec}")

        # Reversal was initiated during insertion; do not command it twice.
        if not insertion_reverse_done.wait(timeout=ONE_SHOT_SP_LIN_BACK_TIMEOUT_SEC):
            raise RuntimeError("timed out waiting for insertion-time SP_ROT reverse")
        if insertion_reverse_errors:
            raise RuntimeError(
                f"insertion-time SP_ROT reverse failed: {insertion_reverse_errors[0]!r}"
            )
        if insertion_reverse_cancel.is_set():
            raise RuntimeError("insertion-time SP_ROT reverse was cancelled")
        mechanism_status["rotation_overtravel"] = True
        rotation_overtravel_done.set()

        # SP_ROT -15°の完了を確認した直後にSP_LIN収縮を開始する。
        print("[PARALLEL DXL] SP_ROT -15 done -> start SP_LIN BACK")
        print("[SP_LIN BACK] starting retraction and PWM detection")

        started = hand_worker.contract_sp_lin_2_start(
            timeout_sec=SP_LIN_BACK_START_TIMEOUT_SEC,
        )

        if started is not True:
            raise RuntimeError("SP_LIN background start failed")

        mechanism_status["linear_command_sent"] = True
        lin_start_ack_time = time.monotonic()
        print("[SP_LIN BACK] background start acknowledged")

        # 正常開始を確認できた場合だけ、1秒後にSP_ROTを0°へ戻す。
        # SP_LINの収縮/PWM監視はworker内で並列実行される。
        remaining = hold_sec - (time.monotonic() - lin_start_ack_time)
        if remaining > 0:
            time.sleep(remaining)

        status = hand_worker.sp_lin_task_status()
        if status["failed"]:
            raise RuntimeError(
                f"SP_LIN failed before SP_ROT reset: {status['error']}"
            )
        if not status["running"] and not status["completed"]:
            raise RuntimeError(
                f"SP_LIN state unknown before SP_ROT reset: {status}"
            )

        print("[PARALLEL DXL] SP_LIN start +1s -> SP_ROT reset to 0")
        hand_worker.reset_rot(asynchronous=False)
        mechanism_status["rotation_reset"] = True
        rotation_home_done.set()
        print("[PARALLEL DXL] SP_ROT zero restored")

    except Exception as exc:
        mechanism_errors.append(exc)
        rotation_overtravel_done.set()
        rotation_home_done.set()
        print(f"[PARALLEL DXL] ERROR: {exc!r}")


def open_left_tilted_spacer_with_y(
    *, hand_worker: Any, xarm7: Any, spacer_command_angle_deg: float,
    tilted_pre_insert_y_mm: float, sp_lin_front_steps: float,
    motion_records: list[dict[str, Any]], motion_log_path: Path,
) -> None:
    """Open SP_ROT, then apply pre-insertion Y shift for physical left tilt."""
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
                _require_spacer_virtual_tcp_geometry(),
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

    # 実世界左傾き：従来どおりSP_ROT回転後、1回目挿入前にYだけ移動。
    # RPY、X、Zは変更しない。
    hand_worker.rotate_spacer(float(spacer_command_angle_deg))
    assert_xarm_normal(xarm7)
    if abs(tilted_pre_insert_y_mm) > 1e-6:
        pre_y_pose = np.asarray(
            xarm7.get_tcp_pose(is_radian=True), dtype=np.float64
        ).reshape(6)
        target_y_pose = pre_y_pose.copy()
        target_y_pose[1] += float(tilted_pre_insert_y_mm)
        print(
            "[LEFT-TILTED PRE-INSERT Y] "
            f"dY={tilted_pre_insert_y_mm:+.2f}mm "
            "(XYZ: Y only, RPY unchanged)"
        )
        motion_records.append({
            "type": "motion_command",
            "label": "LEFT-TILTED PRE-INSERT Y",
            "start_tcp_pose_mm_rad": pre_y_pose.tolist(),
            "target_tcp_pose_mm_rad": target_y_pose.tolist(),
            "velocity_mm_s": float(TILTED_SPACER_INSERT_VELOCITY_MM_S),
            "acceleration_mm_s2": float(TILTED_SPACER_INSERT_ACCELERATION_MM_S2),
        })
        _save_storage_0911_motion_log(motion_log_path, motion_records)
        ret_y = xarm7._moveL(
            target_y_pose.tolist(),
            float(TILTED_SPACER_INSERT_VELOCITY_MM_S),
            float(TILTED_SPACER_INSERT_ACCELERATION_MM_S2),
            False,
        )
        if ret_y != 0:
            raise RuntimeError(f"LEFT-TILTED PRE-INSERT Y failed: ret={ret_y}")
        assert_xarm_normal(xarm7)
    print(
        "[LEFT-TILTED SPACER] "
        f"SP_ROT={spacer_command_angle_deg:+.2f}deg, "
        f"xArm dY={tilted_pre_insert_y_mm:+.2f}mm completed"
    )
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
            sp_lin_target_steps=sp_lin_front_steps,
            records=motion_records,
            log_path=motion_log_path,
        )
