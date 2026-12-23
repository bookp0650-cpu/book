"""Offline-audited 2026-10-11 motion primitives for the paired storage ROC.

This module deliberately imports neither xArm nor Dynamixel packages.  A live
adapter may inject already-created clients, but only the primitives corroborated
by the 2026-10-11 source snapshots and saved terminal/motion logs are exposed.
The incomplete storage sequence therefore remains fail-closed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import glob
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence


STATUS_SOURCE_IMPLEMENTED = "1011ソース一致・実装済み"
STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS = (
    "1011ソース一致・実装済み・実機成功も確認済み"
)
STATUS_SOURCE_UNKNOWN = "1011ソースを特定できず未実装"
# Compatibility name used by the baseline report and older callers.
STATUS_CONFIRMED = STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS

CAPTURE_RIGHT_STORAGE_JOINTS_DEG = (
    88.2, -55.2, 171.3, 65.1, 40.1, 11.6, 44.4,
)
VIEW1_JOINT_VELOCITY = 1.0
VIEW1_JOINT_ACCELERATION = 2.0
# The paired 50-scene storage-recognition collection used the normal storage
# offset (-80 mm) plus its experiment-local +35 mm raise.  Keep that final
# capture command explicit here; this must not change insertion or storage
# target heights later in the 1011 motion sequence.
NORMAL_STORAGE_CAPTURE_Z_OFFSET_MM = -80.0
PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM = 35.0
VIEW1_Z_OFFSET_MM = (
    NORMAL_STORAGE_CAPTURE_Z_OFFSET_MM
    + PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM
)
VIEW1_Z_VELOCITY_MM_S = 40.0
VIEW1_Z_ACCELERATION_MM_S2 = 40.0
# Match the paired 50-scene storage-recognition collection.  These constants
# affect capture views only; later storage-target and insertion motion remains
# independent of them.
VIEW2_DY_MM = -70.0
VIEW3_DY_FROM_VIEW1_MM = 70.0
VIEW2_VELOCITY_MM_S = 150.0
VIEW2_ACCELERATION_MM_S2 = 100.0
VIEW3_VELOCITY_MM_S = 40.0
VIEW3_ACCELERATION_MM_S2 = 40.0
APPROACH_BACKOFF_MM = 50.0
APPROACH_VELOCITY_MM_S = 180.0
APPROACH_ACCELERATION_MM_S2 = 180.0
SP_LIN_BACK_ABSOLUTE = 4003
SP_LIN_TIMEOUT_SEC = 20.0
SP_ROT_1011_ZERO = 468
SP_ROT_1011_THRESHOLD = 20
SP_LIN_FRONT_1011 = -143997
SP_LIN_RIGHT_TILTED_FRONT_1011 = -123997
SP_LIN_RIGHT_TILTED_REDUCTION_1011 = 20000
SPACER_EXPANSION_WAIT_SEC = 14.0
SPACER_ROTATION_START_DELAY_SEC = 0.3
SPACER_ROTATION_RESET_WAIT_SEC = 1.7
INSERT_WITH_SPACER_MM = 55.0
TILTED_INSERT_VELOCITY_MM_S = 15.0
TILTED_INSERT_ACCELERATION_MM_S2 = 15.0
NORMAL_INSERT_VELOCITY_MM_S = 40.0
NORMAL_INSERT_ACCELERATION_MM_S2 = 40.0
PRE_INSERT_YAW_DEG = -6.0
PRE_INSERT_YAW_VELOCITY_MM_S = 10.0
PRE_INSERT_YAW_ACCELERATION_MM_S2 = 50.0
YAW_TOLERANCE_DEG = 0.3
RIGHT_OPEN_Y_TOLERANCE_MM = 3.0
RIGHT_OPEN_Z_TOLERANCE_MM = 3.0
FINAL_PUSH_MM = 100.0
FINAL_PUSH_VELOCITY_MM_S = 15.0
FINAL_PUSH_ACCELERATION_MM_S2 = 15.0
# This is a post-command safety validation from the current storage code, not
# a claim about the historical 1011 command.  The 1011 command itself had no
# persisted position-tolerance criterion and its only saved attempt did not
# move.  Requiring the current 2 mm criterion prevents ret=0 alone from being
# treated as success.
FINAL_PUSH_POSITION_TOLERANCE_MM = 2.0
POST_RELEASE_RETREAT_X_MM = 50.0
POST_RELEASE_LOWER_Z_MM = 0.0
CAPTURE_RIGHT_JOINTS_DEG = (86.0, -55.5, 173.8, 65.6, 38.9, 9.4, 43.9)
PROJECT_ROOT = Path(__file__).resolve().parents[6]


class Unverified1011Motion(RuntimeError):
    """Raised before a command whose 1011 equivalence is not established."""


class MotionCommandFailure(RuntimeError):
    """A motion failed after producing evidence that must be persisted."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class MotionStep:
    number: int
    name: str
    status: str
    command: str
    target: str
    velocity_acceleration: str
    order: str
    evidence: str
    limitation: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


MOTION_STEPS: tuple[MotionStep, ...] = (
    MotionStep(
        1, "view1への移動", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "moveJ_to_capture_right_strage(..., asynchronous=False) -> "
        "moveL_z_offset(-45, ..., asynchronous=False)",
        f"joint(deg)={list(CAPTURE_RIGHT_STORAGE_JOINTS_DEG)}, then dZ=-45 mm",
        "MoveJ velocity=1.0 rad/s, acceleration=2.0 rad/s^2; "
        "MoveL velocity=40 mm/s, acceleration=40 mm/s^2",
        "storage capture joint pose, then -Z capture-height offset",
        "50-scene paired storage-recognition code and saved capture TCP metadata",
        "Only capture dZ is aligned to the paired collection; later 1011 motion is unchanged",
    ),
    MotionStep(
        2, "view2への移動", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "moveL_y_offset(view1_y-70-current_y, ..., asynchronous=True), "
        "then wait until idle",
        "Y=view1_y-70 mm",
        "velocity=150 mm/s, acceleration=100 mm/s^2",
        "view1 capture, asynchronous Y move, motion completion, view2 capture",
        "50-scene paired storage-recognition code and saved capture TCP metadata",
        "Only capture Y is aligned to the paired collection; later 1011 motion is unchanged",
    ),
    MotionStep(
        3, "必要時のview3への移動", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "moveL_y_offset(view1_y+70-current_y, ..., "
        "asynchronous=True), then wait until idle",
        "Y=view1_y+70 mm (from view2 this is dY=+140 mm)",
        "velocity=40 mm/s, acceleration=40 mm/s^2",
        "only when view1 and view2 are both unusable",
        "50-scene paired storage-recognition code and saved capture TCP metadata",
        "Only capture Y is aligned to the paired collection; conditional rule is unchanged",
    ),
    MotionStep(
        4, "収納目標位置への接近", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "moveL absolute to reach_xyz with X-50, preserving RPY; then "
        "moveL_relative([+50,0,0,0,0,0])",
        "recognition reach XYZ minus 50 mm X, then +50 mm X",
        "both velocity=180 mm/s, acceleration=180 mm/s^2",
        "absolute approach, then reach-forward",
        "8/8 saved motion logs contain matching commands and reached checkpoints",
        "14:09 orchestration fixes apply_roll=False; helper Roll branch is tested separately",
    ),
    MotionStep(
        5, "途中挿入", STATUS_SOURCE_IMPLEMENTED,
        "14:10 source: optional pre-Yaw, then +X 55 mm and Yaw restore in one MoveL",
        "+55 mm X",
        "triangular_right_tilted=15/15 after pre-Yaw 10/50; all other branches=40/40",
        "after spacer deployment, before reset/retraction",
        "10/11 source/history and logs",
        "14:10 commands are restored; observed 14:10 attempts returned ret=1 or missed Yaw",
    ),
    MotionStep(
        6, "SP_LIN/SP_ROTの展開", STATUS_SOURCE_IMPLEMENTED,
        "14:10 source: partial/full SP_LIN, then classification-specific SP_ROT/xArm sequence",
        "triangular_left: SP_LIN -123997 and SP_ROT angle + xArm -Y/+Yaw6; "
        "triangular_right: SP_LIN -143997 then SP_ROT angle",
        "triangular_left xArm uses moveL_relative defaults 180/180; DXL profile values are not issued",
        "after reach-forward and before intermediate insertion",
        "qBGC/iB7O/jiU6/4AS8 histories + 10/11 logs",
        "fixed to the 14:09/14:10 Y+Yaw snapshot; earlier Y and Y+Z variants are excluded",
    ),
    MotionStep(
        7, "SP_ROTの回転復帰", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "historical reset_rot(asynchronous=False)",
        "absolute position 468, threshold 20; logged completion at 460",
        "no per-command DXL velocity/acceleration in source/log",
        "after intermediate insertion, before SP_LIN retraction",
        "10/09 DXL config + 10/11 source + one successful 10/11 log",
        "historical values are diagnostic only; runtime uses the current YAML zero/threshold",
    ),
    MotionStep(
        8, "SP_LINの収縮（絶対位置4003）", STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        "contract_sp_lin_2(asynchronous=False, timeout_sec=20.0), validate result",
        "absolute position 4003; logged completion at 4005",
        "no per-command DXL velocity/acceleration; position wait tolerance is worker-configured",
        "only after SP_ROT has independently been confirmed returned",
        "10/09 DXL config + 10/11 source + successful 10/11 terminal log",
        "source order requires a confirmed SP_ROT reset first",
    ),
    MotionStep(
        9, "最終押込み", STATUS_SOURCE_IMPLEMENTED,
        "intended moveL_relative([+100,0,0,0,0,0])",
        "+100 mm X",
        "velocity=15 mm/s, acceleration=15 mm/s^2",
        "after SP_LIN retraction",
        "10/11 source and one attempted terminal log",
        "only attempt returned ret=1 with actual X movement 0.000 mm",
    ),
    MotionStep(
        10, "書籍解放後のxArm退避", STATUS_SOURCE_IMPLEMENTED,
        "intended move_storage_post_release(-X 50, -Z 0, 180/180), then "
        "moveJ_to_capture_right(asynchronous=False)",
        "first dX=-50 mm, dZ=0; then CAPTURE_RIGHT joint pose",
        "retreat velocity=180 mm/s, acceleration=180 mm/s^2; joint defaults 1.0/2.0",
        "only after release confirmation",
        "14:09 orchestration + 14:10 motion helper + 10/09 xArm constants",
        "no 10/11 run reached release or either retreat command",
    ),
)


def comparison_report() -> dict[str, Any]:
    counts = {status: 0 for status in (
        STATUS_SOURCE_IMPLEMENTED,
        STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        STATUS_SOURCE_UNKNOWN,
    )}
    for step in MOTION_STEPS:
        counts[step.status] += 1
    return {
        "baseline": "2026-10-11 14:09:40 orchestration + 14:10:44 motion snapshot",
        "hand_motion_in_scope": False,
        "full_sequence_callable": True,
        "live_execution_blocked_by_historical_log_gaps": False,
        "live_execution_requires_current_safety_gates": True,
        "selected_snapshot": {
            "orchestration": "6Hxx.py at 2026-10-11T14:09:40+09:00",
            "motion": "4AS8.py at 2026-10-11T14:10:44+09:00",
            "nearest_run": "cycle_0001_20261011_141053_1791695453488003241",
            "nearest_run_limit": (
                "runtime contains an additional pre-insert +6 degree Yaw command "
                "not present in 6Hxx for triangular_left_tilted; it is execution "
                "evidence, not silently merged into the selected source snapshot"
            ),
        },
        "same_day_variant_timeline": [
            {"time": "13:37:03", "motion": "SP_ROT + xArm Y"},
            {"time": "13:54:29", "motion": "SP_ROT + xArm Y+Z"},
            {"time": "14:09:09/14:10:44", "motion": "SP_ROT + xArm Y+Yaw"},
        ],
        "same_day_function_identity": {
            "reset_spacer_rotation_before_linear_retraction": (
                "sha256 738ecd3b857afb5a... identical in qBGC/iB7O/jiU6/4AS8"
            ),
            "move_storage_0911_relative_x": (
                "sha256 194ca6f7eb79bbc4... identical in qBGC/iB7O/jiU6/4AS8"
            ),
            "move_storage_post_release": (
                "sha256 194718df65507833... identical in qBGC/iB7O/jiU6/4AS8"
            ),
        },
        "final_push_failure_analysis": {
            "commanded_target_xyz_mm": [537.0554500000001, -446.590302, -88.213867],
            "start_xyz_mm": [437.05545, -446.590302, -88.213867],
            "api_return": 1,
            "actual_dx_mm": 0.0,
            "sdk_meaning": (
                "in the currently installed xArm SDK 1.17.3, return 1 is "
                "APIState.HAS_ERROR / controller has an uncleared error"
            ),
            "root_cause_limit": (
                "the terminal log did not persist the controller error_code at "
                "the failing call, so collision, reachability, and other causes "
                "cannot be distinguished"
            ),
        },
        "counts": counts,
        "steps": [step.as_dict() for step in MOTION_STEPS],
        "evidence_files": {
            "orchestration_history": "/home/book/.config/Code/User/History/43e09d99/6Hxx.py",
            "motion_history": "/home/book/.config/Code/User/History/43e09d99/4AS8.py",
            "motion_history_y": "/home/book/.config/Code/User/History/43e09d99/qBGC.py",
            "motion_history_y_z": "/home/book/.config/Code/User/History/43e09d99/iB7O.py",
            "motion_history_y_yaw": "/home/book/.config/Code/User/History/43e09d99/jiU6.py",
            "xarm_history": "/home/book/.config/Code/User/History/-310a583a/m8vh.py",
            "config_history": "/home/book/.config/Code/User/History/36589e8d/002N.py",
            "dxl_config_history": "/home/book/.config/Code/User/History/547f4a85/3433.yaml",
            "terminal_logs": str(PROJECT_ROOT / "captures/strage/*20261011*/terminal_log.txt"),
            "motion_logs": str(PROJECT_ROOT / "captures/strage/*20261011*/storage_0911_motion_log.json"),
            "nearest_run_terminal": str(
                PROJECT_ROOT / "captures/strage/cycle_0001_20261011_141053_1791695453488003241/terminal_log.txt"
            ),
        },
        "evidence_sha256": {
            "6Hxx.py": "1011f6291eed4f9daf35a474915861fa3adf2451e6bb779488d65f0fb3ed3f13",
            "4AS8.py": "462d73507e6e8227d8520621575c59603afaac7cf3026b47067823cc3b11ade2",
            "qBGC.py": "bf2b559e989c8dfe3650a12bd22484c3dee9b1c022d01a783a4debf65f91559c",
            "iB7O.py": "092415c03ef554b92f60fea375145d90f450d5dae48d0b702ce94faace9c53a1",
            "jiU6.py": "462d73507e6e8227d8520621575c59603afaac7cf3026b47067823cc3b11ade2",
            "m8vh.py": "5af61f29a7a0ae1cce15ddfb276fb9d6a5766ba94fcfe3da66fd2c8440d019bb",
            "002N.py": "eb332e8579afb901f3d183a0c95382bb333a8b33b1b25807d9f4eb7ed150ed32",
            "3433.yaml": "036968d6cd89d1d2fd23ea40549edb14993030c6f774397d406f3ac97cd5122c",
            "141053_terminal_log.txt": "8fb397d747f35938d2a6ee1f652b99eb7890aa24c1302dc7404a3a584f76e6f1",
        },
    }


def _require_zero_return(value: Any, label: str) -> None:
    if value != 0:
        raise RuntimeError(f"{label} failed: ret={value!r}")


def _pose6(value: Sequence[float], label: str) -> list[float]:
    pose = [float(item) for item in value]
    if len(pose) != 6 or not all(math.isfinite(item) for item in pose):
        raise ValueError(f"{label} must contain six finite values")
    return pose


def _wrapped_angle_error_deg(actual: float, target: float) -> float:
    return math.degrees(math.atan2(math.sin(actual - target), math.cos(actual - target)))


@dataclass(frozen=True)
class SpacerDeployment1011:
    classification: str
    spacer_required: bool
    pre_insert_original_pose: tuple[float, ...] | None
    sp_lin_target_position: int | None
    spacer_command_angle_deg: float | None
    right_arm_travel_y_mm: float | None
    snapshot: str = "2026-10-11T14:10:44+09:00"


class Verified1011MotionPrimitives:
    """Narrow injectable bridge for only the corroborated 10/11 primitives."""

    def __init__(
        self,
        *,
        xarm: Any | None = None,
        spacer: Any | None = None,
        wait_for_xarm_motion: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        sp_rot_zero_position: int | None = None,
        sp_rot_position_threshold: int | None = None,
        sp_rot_safety_confirmed: bool = False,
    ) -> None:
        self._xarm = xarm
        self._spacer = spacer
        self._wait_for_xarm_motion = wait_for_xarm_motion
        self._sleep = sleep
        self._sp_rot_zero_position = sp_rot_zero_position
        self._sp_rot_position_threshold = sp_rot_position_threshold
        self._sp_rot_safety_confirmed = sp_rot_safety_confirmed is True
        self._deployment: SpacerDeployment1011 | None = None
        self._intermediate_insert_complete = False
        self._sp_rot_reset_confirmed = False
        self._sp_lin_retracted = False
        self._final_push_complete = False

    def _arm(self) -> Any:
        if self._xarm is None:
            raise RuntimeError("xArm client was not injected")
        return self._xarm

    def _wait(self) -> None:
        if self._wait_for_xarm_motion is None:
            raise RuntimeError("1011 asynchronous capture move requires an injected wait callback")
        self._wait_for_xarm_motion()

    def _spacer_client(self) -> Any:
        if self._spacer is None:
            raise RuntimeError("spacer client was not injected")
        return self._spacer

    def _assert_arm_normal(self) -> None:
        arm = self._arm()
        state = arm.get_state()
        error = int(arm.arm.error_code)
        if state in (4, 5) or error != 0:
            raise RuntimeError(f"xArm abnormal: state={state}, error={error}")

    def controller_snapshot(self) -> dict[str, Any]:
        """Read-only xArm evidence for the enclosing motion logger."""
        arm = self._arm()
        return {
            "state": arm.get_state(),
            "error_code": int(arm.arm.error_code),
            "warn_code": int(getattr(arm.arm, "warn_code", 0)),
            "tcp_pose": _pose6(arm.get_tcp_pose(is_radian=True), "diagnostic pose"),
        }

    def restore_controlled_test_state(
        self,
        *,
        completed_operational_stages: Sequence[int],
        deployment: dict[str, Any] | None,
    ) -> None:
        """Restore only ordering flags for one-stage-at-a-time motion tests.

        This is not used by the formal ROC runner.  The staged runner validates
        its append-only checkpoint and current hardware readiness before calling
        this method; no motor command is issued here.
        """
        stages = {int(value) for value in completed_operational_stages}
        if 5 in stages:
            if not isinstance(deployment, dict):
                raise Unverified1011Motion(
                    "motion-test checkpoint lacks stage-5 deployment context"
                )
            self._deployment = SpacerDeployment1011(**deployment)
        if 6 in stages:
            if self._deployment is None:
                raise Unverified1011Motion(
                    "stage 6 cannot be restored without stage-5 deployment"
                )
            self._intermediate_insert_complete = True
        if 7 in stages:
            self._sp_rot_reset_confirmed = True
        if 8 in stages:
            self._sp_lin_retracted = True
        if 9 in stages:
            self._final_push_complete = True

    def controlled_test_deployment(self) -> SpacerDeployment1011:
        if self._deployment is None:
            raise Unverified1011Motion("no restored spacer deployment is available")
        return self._deployment

    def move_to_view1(self) -> dict[str, Any]:
        arm = self._arm()
        ret = arm.moveJ_to_capture_right_strage(
            velocity=VIEW1_JOINT_VELOCITY,
            acceleration=VIEW1_JOINT_ACCELERATION,
            asynchronous=False,
        )
        _require_zero_return(ret, "1011 view1 MoveJ")
        before_z_move = _pose6(
            arm.get_tcp_pose(is_radian=True),
            "view1 TCP pose before capture Z offset",
        )
        ret_z = arm.moveL_z_offset(
            z_offset=VIEW1_Z_OFFSET_MM,
            velocity=VIEW1_Z_VELOCITY_MM_S,
            acceleration=VIEW1_Z_ACCELERATION_MM_S2,
            asynchronous=False,
        )
        _require_zero_return(ret_z, "1011 view1 Z offset")
        after_z_move = _pose6(
            arm.get_tcp_pose(is_radian=True),
            "view1 TCP pose after capture Z offset",
        )
        measured_z_delta = after_z_move[2] - before_z_move[2]
        print(
            "[STORAGE ROC CAPTURE HEIGHT] "
            f"commanded dZ={VIEW1_Z_OFFSET_MM:+.3f} mm, "
            f"measured dZ={measured_z_delta:+.3f} mm, "
            f"before TCP={before_z_move}, after TCP={after_z_move}"
        )
        return {
            "step": 1, "status": STATUS_CONFIRMED,
            "api_returns": {"moveJ": ret, "moveL_z": ret_z},
            "joint_target_deg": list(CAPTURE_RIGHT_STORAGE_JOINTS_DEG),
            "z_offset_mm": VIEW1_Z_OFFSET_MM,
            "normal_storage_z_offset_mm": NORMAL_STORAGE_CAPTURE_Z_OFFSET_MM,
            "paired_collection_z_raise_mm": PAIRED_COLLECTION_CAPTURE_Z_RAISE_MM,
            "commanded_z_offset_mm": VIEW1_Z_OFFSET_MM,
            "measured_z_delta_mm": measured_z_delta,
            "before_z_move_tcp_pose": before_z_move,
            "after_z_move_tcp_pose": after_z_move,
            "actual_tcp_pose": after_z_move,
        }

    def move_to_view2(
        self,
        *,
        view1_tcp_pose: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        arm = self._arm()
        current = _pose6(
            arm.get_tcp_pose(is_radian=True),
            "current_tcp_pose before view2",
        )
        view1 = (
            current
            if view1_tcp_pose is None
            else _pose6(view1_tcp_pose, "view1_tcp_pose")
        )
        target_y = view1[1] + VIEW2_DY_MM
        commanded_dy = target_y - current[1]
        target = list(current)
        target[1] = target_y
        ret = arm.moveL_y_offset(
            commanded_dy,
            velocity=VIEW2_VELOCITY_MM_S,
            acceleration=VIEW2_ACCELERATION_MM_S2,
            asynchronous=True,
        )
        _require_zero_return(ret, "1011 view2 MoveL")
        self._wait()
        actual = _pose6(
            arm.get_tcp_pose(is_radian=True),
            "actual view2 TCP pose",
        )
        measured_view1_dy = actual[1] - view1[1]
        measured_command_dy = actual[1] - current[1]
        y_error = measured_command_dy - commanded_dy
        print(
            "[STORAGE ROC VIEW2] "
            f"target Y={target_y:+.3f} mm, "
            f"commanded dY={commanded_dy:+.3f} mm, "
            f"measured view1 dY={measured_view1_dy:+.3f} mm, "
            f"dY error={y_error:+.3f} mm, actual TCP={actual}"
        )
        return {
            "step": 2, "status": STATUS_CONFIRMED,
            "view1_tcp_pose": view1,
            "before_tcp_pose": current,
            "target_tcp_pose": target,
            "actual_tcp_pose": actual,
            "target_y_mm": target_y,
            "view1_target_dy_mm": VIEW2_DY_MM,
            "dy_mm": commanded_dy,
            "commanded_dy_mm": commanded_dy,
            "measured_view1_dy_mm": measured_view1_dy,
            "measured_command_dy_mm": measured_command_dy,
            "y_error_mm": y_error,
            "api_return": ret,
        }

    def move_to_view3(
        self,
        *,
        view1_tcp_pose: Sequence[float],
        current_tcp_pose: Sequence[float],
    ) -> dict[str, Any]:
        view1 = _pose6(view1_tcp_pose, "view1_tcp_pose")
        current = _pose6(current_tcp_pose, "current_tcp_pose")
        target_y = view1[1] + VIEW3_DY_FROM_VIEW1_MM
        commanded_dy = target_y - current[1]
        target = list(current)
        target[1] = target_y
        arm = self._arm()
        ret = arm.moveL_y_offset(
            commanded_dy,
            velocity=VIEW3_VELOCITY_MM_S,
            acceleration=VIEW3_ACCELERATION_MM_S2,
            asynchronous=True,
        )
        _require_zero_return(ret, "1011 view3 MoveL")
        self._wait()
        actual = _pose6(
            arm.get_tcp_pose(is_radian=True),
            "actual view3 TCP pose",
        )
        measured_view1_dy = actual[1] - view1[1]
        measured_command_dy = actual[1] - current[1]
        y_error = measured_command_dy - commanded_dy
        print(
            "[STORAGE ROC VIEW3] "
            f"target Y={target_y:+.3f} mm, "
            f"commanded dY={commanded_dy:+.3f} mm, "
            f"measured view1 dY={measured_view1_dy:+.3f} mm, "
            f"dY error={y_error:+.3f} mm, actual TCP={actual}"
        )
        return {
            "step": 3, "status": STATUS_CONFIRMED,
            "view1_tcp_pose": view1,
            "before_tcp_pose": current,
            "target_tcp_pose": target,
            "actual_tcp_pose": actual,
            "target_y_mm": target_y,
            "view1_target_dy_mm": VIEW3_DY_FROM_VIEW1_MM,
            "dy_mm": commanded_dy,
            "commanded_dy_mm": commanded_dy,
            "measured_view1_dy_mm": measured_view1_dy,
            "measured_command_dy_mm": measured_command_dy,
            "y_error_mm": y_error,
            "api_return": ret,
        }

    def approach_target_without_roll(
        self,
        *,
        reach_target_xyz_mm: Sequence[float],
    ) -> dict[str, Any]:
        """Execute only the apply_roll=False branch seen in all saved logs."""
        return self.approach_target_source_helper(
            reach_target_xyz_mm=reach_target_xyz_mm,
            roll_offset_rad=0.0,
            apply_roll=False,
        )

    def approach_target_source_helper(
        self,
        *,
        reach_target_xyz_mm: Sequence[float],
        roll_offset_rad: float,
        apply_roll: bool,
    ) -> dict[str, Any]:
        """Reproduce both branches of the 4AS8 approach helper.

        The 6Hxx orchestration sets ``apply_roll=False`` unconditionally.  The
        True branch is retained for source-parity testing, not enabled by the
        ROC live boundary.
        """
        arm = self._arm()
        xyz = [float(item) for item in reach_target_xyz_mm]
        if len(xyz) != 3 or not all(math.isfinite(item) for item in xyz):
            raise ValueError("reach_target_xyz_mm must contain three finite values")
        roll = float(roll_offset_rad)
        if not math.isfinite(roll):
            raise ValueError("roll_offset_rad must be finite")
        before = _pose6(arm.get_tcp_pose(is_radian=True), "current TCP pose")
        target = before.copy()
        x_offset_mm = 0.0
        y_offset_mm = 0.0
        roll_calibration_rad = 0.0
        if apply_roll and abs(roll) > 1e-8:
            roll_micro_calib_mm = 1.5 * max(0.7, abs(roll) / math.radians(60.0))
            roll_calib_right = (
                -2.6618 * roll**2 - 1.3218 * roll + 2.5725
                - roll_micro_calib_mm
            )
            roll_calibration_rad = 0.0016 * roll**2 + 0.0036 * roll - 0.0294
            x_offset_mm = -8.0
            y_offset_mm = (roll_calib_right - 2.0) / math.cos(roll)
        target[:3] = [
            xyz[0] - APPROACH_BACKOFF_MM + x_offset_mm,
            xyz[1] + y_offset_mm,
            xyz[2],
        ]
        if apply_roll:
            target[3] = before[3] + roll + roll_calibration_rad
        public_move_l = getattr(arm, "moveL", None)
        if callable(public_move_l):
            ret = public_move_l(
                target,
                velocity=APPROACH_VELOCITY_MM_S,
                acceleration=APPROACH_ACCELERATION_MM_S2,
                asynchronous=False,
            )
        else:
            ret = arm._moveL(
                target, APPROACH_VELOCITY_MM_S,
                APPROACH_ACCELERATION_MM_S2, False,
            )
        _require_zero_return(ret, "1011 absolute approach")
        delta = [APPROACH_BACKOFF_MM, 0.0, 0.0, 0.0, 0.0, 0.0]
        ret_forward = arm.moveL_relative(
            delta,
            velocity=APPROACH_VELOCITY_MM_S,
            acceleration=APPROACH_ACCELERATION_MM_S2,
            asynchronous=False,
        )
        _require_zero_return(ret_forward, "1011 reach forward")
        actual = _pose6(arm.get_tcp_pose(is_radian=True), "approach actual pose")
        return {
            "step": 4, "status": STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
            "apply_roll": bool(apply_roll),
            "roll_offset_rad": roll,
            "roll_calibration_rad": roll_calibration_rad,
            "x_offset_mm": x_offset_mm,
            "y_offset_mm": y_offset_mm,
            "approach_target_tcp_pose": target,
            "reach_forward_delta": delta,
            "api_returns": {"absolute_approach": ret, "reach_forward": ret_forward},
            "target_tcp_pose": [target[index] + delta[index] for index in range(6)],
            "actual_tcp_pose": actual,
            "target_error_xyz_mm": [
                target[index] + delta[index] - actual[index] for index in range(3)
            ],
        }

    def deploy_spacer_1011(
        self,
        *,
        classification: str,
        spacer_required: bool,
        spacer_command_angle_deg: float | None = None,
        right_arm_travel_y_mm: float | None = None,
        enable_virtual_tcp: bool = False,
    ) -> SpacerDeployment1011:
        """Reproduce the single 14:10 SP_LIN/SP_ROT deployment snapshot."""
        if enable_virtual_tcp:
            raise Unverified1011Motion(
                "14:10 runtime logs have virtual TCP disabled; no live state source "
                "was available for that diagnostic branch"
            )
        if not spacer_required:
            context = SpacerDeployment1011(
                classification=classification,
                spacer_required=False,
                pre_insert_original_pose=None,
                sp_lin_target_position=None,
                spacer_command_angle_deg=None,
                right_arm_travel_y_mm=None,
            )
            self._deployment = context
            return context
        if classification not in {
            "triangular_left_tilted", "triangular_right_tilted",
        }:
            raise ValueError(f"unsupported 14:10 spacer classification: {classification}")
        if spacer_command_angle_deg is None:
            raise ValueError("spacer_command_angle_deg is required")
        angle = float(spacer_command_angle_deg)
        if not math.isfinite(angle) or angle <= 0.0:
            raise ValueError(f"invalid positive SP_ROT angle: {angle}")

        spacer = self._spacer_client()
        if classification == "triangular_left_tilted":
            spacer.expand_sp_lin_right_tilted(asynchronous=True)
            sp_lin_target = SP_LIN_RIGHT_TILTED_FRONT_1011
        else:
            spacer.expand_sp_lin(asynchronous=True)
            sp_lin_target = SP_LIN_FRONT_1011
        self._sleep(SPACER_EXPANSION_WAIT_SEC)

        original_pose: tuple[float, ...] | None = None
        travel_y: float | None = None
        if classification == "triangular_left_tilted":
            if right_arm_travel_y_mm is None:
                raise ValueError("right_arm_travel_y_mm is required")
            travel_y = float(right_arm_travel_y_mm)
            if not math.isfinite(travel_y) or travel_y >= 0.0:
                raise ValueError("14:10 RIGHT-book xArm travel must be negative Y")
            arm = self._arm()
            before = _pose6(arm.get_tcp_pose(is_radian=True), "pre-deployment pose")
            original_pose = tuple(before)
            rotation_errors: list[BaseException] = []

            def rotate() -> None:
                try:
                    spacer.rotate_spacer(angle)
                except BaseException as exc:  # propagate after joining the source-order thread
                    rotation_errors.append(exc)

            thread = threading.Thread(target=rotate, name="right_tilted_open", daemon=False)
            thread.start()
            arm_error: BaseException | None = None
            ret: Any = None
            try:
                ret = arm.moveL_relative(
                    [0.0, travel_y, 0.0, 0.0, 0.0, math.radians(6.0)],
                    asynchronous=False,
                )
            except BaseException as exc:
                arm_error = exc
            finally:
                thread.join()
            if rotation_errors or arm_error is not None or ret != 0:
                raise RuntimeError(
                    "14:10 simultaneous SP_ROT/Y/Yaw deployment failed: "
                    f"rotation={rotation_errors!r}, arm={arm_error!r}, ret={ret!r}"
                )
            self._assert_arm_normal()
            after = _pose6(arm.get_tcp_pose(is_radian=True), "post-deployment pose")
            actual_dy = after[1] - before[1]
            actual_dz = after[2] - before[2]
            actual_dyaw = _wrapped_angle_error_deg(after[5], before[5])
            if (
                abs(actual_dy - travel_y) > RIGHT_OPEN_Y_TOLERANCE_MM
                or abs(actual_dz) > RIGHT_OPEN_Z_TOLERANCE_MM
                or abs(actual_dyaw - 6.0) > YAW_TOLERANCE_DEG
            ):
                raise RuntimeError(
                    "14:10 RIGHT-book Y/Yaw target not reached: "
                    f"dY={actual_dy}, dZ={actual_dz}, dYaw={actual_dyaw}"
                )
        else:
            self._sleep(SPACER_ROTATION_START_DELAY_SEC)
            spacer.rotate_spacer(angle)

        context = SpacerDeployment1011(
            classification=classification,
            spacer_required=True,
            pre_insert_original_pose=original_pose,
            sp_lin_target_position=sp_lin_target,
            spacer_command_angle_deg=angle,
            right_arm_travel_y_mm=travel_y,
        )
        self._deployment = context
        return context

    def intermediate_insert_1011(
        self,
        *,
        classification: str,
        deployment: SpacerDeployment1011,
    ) -> dict[str, Any]:
        """Reproduce 14:10 pre-Yaw and +55 mm insertion branch ordering."""
        if deployment.classification != classification:
            raise ValueError("deployment classification does not match insertion")
        if deployment is not self._deployment:
            raise Unverified1011Motion(
                "intermediate insertion requires deployment from the same 1011 adapter"
            )
        arm = self._arm()
        original_pose = deployment.pre_insert_original_pose

        if deployment.spacer_required and classification == "triangular_right_tilted":
            original = _pose6(arm.get_tcp_pose(is_radian=True), "pre-Yaw pose")
            original_pose = tuple(original)
            tilted = original.copy()
            tilted[5] += math.radians(PRE_INSERT_YAW_DEG)
            ret = arm._moveL(
                tilted,
                PRE_INSERT_YAW_VELOCITY_MM_S,
                PRE_INSERT_YAW_ACCELERATION_MM_S2,
                False,
            )
            _require_zero_return(ret, "1011 pre-insert Yaw")
            actual = _pose6(arm.get_tcp_pose(is_radian=True), "actual pre-Yaw pose")
            if abs(_wrapped_angle_error_deg(actual[5], tilted[5])) > YAW_TOLERANCE_DEG:
                raise RuntimeError("1011 pre-insert Yaw target was not reached")

        velocity = (
            TILTED_INSERT_VELOCITY_MM_S
            if classification == "triangular_right_tilted"
            else NORMAL_INSERT_VELOCITY_MM_S
        )
        acceleration = (
            TILTED_INSERT_ACCELERATION_MM_S2
            if classification == "triangular_right_tilted"
            else NORMAL_INSERT_ACCELERATION_MM_S2
        )
        if original_pose is not None:
            start = _pose6(arm.get_tcp_pose(is_radian=True), "insert start pose")
            target = start.copy()
            target[0] += INSERT_WITH_SPACER_MM
            target[5] = original_pose[5]
            ret = arm._moveL(target, velocity, acceleration, False)
            _require_zero_return(ret, "1011 Yaw-restoring insertion")
            actual = _pose6(arm.get_tcp_pose(is_radian=True), "insert actual pose")
            yaw_error = _wrapped_angle_error_deg(actual[5], original_pose[5])
            if abs(yaw_error) > YAW_TOLERANCE_DEG:
                raise RuntimeError("1011 insertion did not restore Yaw")
        else:
            target = None
            ret = arm.moveL_relative(
                [INSERT_WITH_SPACER_MM, 0.0, 0.0, 0.0, 0.0, 0.0],
                velocity=velocity,
                acceleration=acceleration,
                asynchronous=False,
            )
            _require_zero_return(ret, "1011 direct intermediate insertion")
            actual = _pose6(arm.get_tcp_pose(is_radian=True), "insert actual pose")
            yaw_error = None
        self._intermediate_insert_complete = True
        return {
            "step": 5,
            "status": STATUS_SOURCE_IMPLEMENTED,
            "classification": classification,
            "target_tcp_pose": target,
            "actual_tcp_pose": actual,
            "velocity_mm_s": velocity,
            "acceleration_mm_s2": acceleration,
            "yaw_error_deg": yaw_error,
            "tilted_lower_mm": 0.0,
            "api_return": ret,
        }

    def reset_sp_rot_1011(self) -> dict[str, Any]:
        """Reset SP_ROT with current YAML values after runtime safety checks.

        Historical 468/20 values are logged for diagnosis only.  They are not
        an execution condition and are never substituted for the injected
        current configuration.
        """
        if not self._sp_rot_safety_confirmed:
            raise Unverified1011Motion(
                "current SP_ROT mechanical zero and safe range are unconfirmed; "
                "runtime motion is blocked"
            )
        if not isinstance(self._sp_rot_zero_position, int):
            raise Unverified1011Motion("current SP_ROT zero is unavailable")
        if (
            not isinstance(self._sp_rot_position_threshold, int)
            or self._sp_rot_position_threshold < 0
        ):
            raise Unverified1011Motion("current SP_ROT threshold is invalid")
        if not self._intermediate_insert_complete:
            raise Unverified1011Motion(
                "1011 order requires intermediate insertion before SP_ROT reset"
            )
        self._sleep(SPACER_ROTATION_RESET_WAIT_SEC)
        result = self._spacer_client().reset_rot(asynchronous=False)
        self._sp_rot_reset_confirmed = True
        return {
            "step": 7,
            "status": STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
            "historical_1011_target_position": SP_ROT_1011_ZERO,
            "historical_1011_position_threshold": SP_ROT_1011_THRESHOLD,
            "target_position": self._sp_rot_zero_position,
            "position_threshold": self._sp_rot_position_threshold,
            "coordinate_mode": "current_runtime_config",
            "historical_difference_is_execution_gate": False,
            "worker_result": str(result),
            "actual_position": None,
            "actual_position_note": (
                "current worker blocks until its configured threshold is met but "
                "does not return the final SP_ROT encoder position"
            ),
        }

    def retract_sp_lin_absolute_4003(self) -> dict[str, Any]:
        """Call and verify the sole corroborated 1011 linear retraction."""
        if not self._sp_rot_reset_confirmed:
            raise Unverified1011Motion(
                "1011 order requires confirmed SP_ROT reset before SP_LIN retraction"
            )
        result = self._spacer_client().contract_sp_lin_2(
            asynchronous=False,
            timeout_sec=SP_LIN_TIMEOUT_SEC,
        )
        if not isinstance(result, dict):
            raise RuntimeError(f"SP_LIN result is not evidence-bearing: {result!r}")
        required = {
            "retraction_confirmed": True,
            "target_position": SP_LIN_BACK_ABSOLUTE,
            "completion_method": "1011_absolute_position",
        }
        mismatch = {
            key: {"expected": expected, "actual": result.get(key)}
            for key, expected in required.items() if result.get(key) != expected
        }
        measured = result.get("measured_position")
        tolerance = result.get("position_tolerance")
        if not isinstance(measured, int) or not isinstance(tolerance, int):
            mismatch["measurement"] = {
                "expected": "integer measured_position and position_tolerance",
                "actual": [measured, tolerance],
            }
        elif abs(measured - SP_LIN_BACK_ABSOLUTE) > tolerance:
            mismatch["position_error"] = {
                "expected": f"<= {tolerance}",
                "actual": abs(measured - SP_LIN_BACK_ABSOLUTE),
            }
        if mismatch:
            raise RuntimeError(f"1011 SP_LIN retraction not confirmed: {mismatch}")
        self._sp_lin_retracted = True
        return {
            "step": 8,
            "status": STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
            "worker_result": result,
        }

    def final_push_1011(self, *, spacer_required: bool) -> dict[str, Any]:
        """Issue the 14:10 +100 mm command; no live success is claimed."""
        if not self._intermediate_insert_complete:
            raise Unverified1011Motion(
                "1011 order requires intermediate insertion before final push"
            )
        if spacer_required and not self._sp_lin_retracted:
            raise Unverified1011Motion(
                "1011 spacer branch requires SP_ROT reset and SP_LIN retraction "
                "before final push"
            )
        arm = self._arm()
        before = _pose6(arm.get_tcp_pose(is_radian=True), "final-push start pose")
        target = before.copy()
        target[0] += FINAL_PUSH_MM
        state_before = arm.get_state()
        error_before = int(arm.arm.error_code)
        ret = arm.moveL_relative(
            [FINAL_PUSH_MM, 0.0, 0.0, 0.0, 0.0, 0.0],
            velocity=FINAL_PUSH_VELOCITY_MM_S,
            acceleration=FINAL_PUSH_ACCELERATION_MM_S2,
            asynchronous=False,
        )
        after = _pose6(arm.get_tcp_pose(is_radian=True), "final-push actual pose")
        actual_dx = after[0] - before[0]
        state_after = arm.get_state()
        error_after = int(arm.arm.error_code)
        target_error = [target[index] - after[index] for index in range(3)]
        reached = all(
            abs(value) <= FINAL_PUSH_POSITION_TOLERANCE_MM
            for value in target_error
        )
        if ret != 0:
            stop_reason = "xarm_api_nonzero_return"
        elif state_after in (4, 5) or error_after != 0:
            stop_reason = "xarm_controller_abnormal"
        elif not reached:
            stop_reason = "target_position_not_reached"
        else:
            stop_reason = "completed_and_target_verified"
        diagnostics = {
            "step": 9,
            "status": STATUS_SOURCE_IMPLEMENTED,
            "api_return": ret,
            "controller_state_before": state_before,
            "controller_error_before": error_before,
            "controller_state_after": state_after,
            "controller_error_after": error_after,
            "before_tcp_pose": before,
            "command_target_tcp_pose": target,
            "after_tcp_pose": after,
            "command_dx_mm": FINAL_PUSH_MM,
            "actual_dx_mm": actual_dx,
            "target_error_xyz_mm": target_error,
            "position_tolerance_mm": FINAL_PUSH_POSITION_TOLERANCE_MM,
            "target_reached": reached,
            "stop_reason": stop_reason,
            "validation_policy": (
                "1011_command_plus_current_2mm_post_command_safety_check"
            ),
            "velocity_mm_s": FINAL_PUSH_VELOCITY_MM_S,
            "acceleration_mm_s2": FINAL_PUSH_ACCELERATION_MM_S2,
        }
        if stop_reason != "completed_and_target_verified":
            raise MotionCommandFailure(
                "1011 final push failed: "
                f"ret={ret!r}, error={error_after}, "
                f"actual_dx_mm={actual_dx:.3f}, stop_reason={stop_reason}",
                diagnostics,
            )
        self._final_push_complete = True
        return diagnostics

    def post_release_retreat_1011(self, *, release_confirmed: bool) -> dict[str, Any]:
        """Reproduce source retreat order without implementing hand release."""
        if release_confirmed is not True:
            raise Unverified1011Motion(
                "1011 source prohibits xArm retreat before external release confirmation"
            )
        if not self._final_push_complete:
            raise Unverified1011Motion(
                "1011 order requires a completed final push before release retreat"
            )
        arm = self._arm()
        current = _pose6(arm.get_tcp_pose(is_radian=True), "post-release start pose")
        target = current.copy()
        target[0] -= POST_RELEASE_RETREAT_X_MM
        target[2] -= POST_RELEASE_LOWER_Z_MM
        ret_cartesian = arm._moveL(
            target,
            APPROACH_VELOCITY_MM_S,
            APPROACH_ACCELERATION_MM_S2,
            False,
        )
        _require_zero_return(ret_cartesian, "1011 post-release Cartesian retreat")
        ret_joint = arm.moveJ_to_capture_right(asynchronous=False)
        _require_zero_return(ret_joint, "1011 capture-side joint return")
        return {
            "step": 10,
            "status": STATUS_SOURCE_IMPLEMENTED,
            "retreat_target_tcp_pose": target,
            "retreat_dx_mm": -POST_RELEASE_RETREAT_X_MM,
            "retreat_dz_mm": -POST_RELEASE_LOWER_Z_MM,
            "retreat_velocity_mm_s": APPROACH_VELOCITY_MM_S,
            "retreat_acceleration_mm_s2": APPROACH_ACCELERATION_MM_S2,
            "capture_right_joints_deg": list(CAPTURE_RIGHT_JOINTS_DEG),
            "api_returns": {
                "cartesian_retreat": ret_cartesian,
                "capture_side_joint_return": ret_joint,
            },
        }

    def execute_full_storage_motion(self, *_args: Any, **_kwargs: Any) -> None:
        raise Unverified1011Motion(
            "use execute_1011_motion_sequence: live permission is evaluated from "
            "the current hardware declaration and device state, not historical logs"
        )


def evidence_paths_exist() -> dict[str, bool]:
    """Read-only evidence presence check; it does not initialize hardware."""
    paths = comparison_report()["evidence_files"]
    return {
        key: (bool(glob.glob(value)) if "*" in value else Path(value).exists())
        for key, value in paths.items()
    }


def verify_evidence_integrity() -> dict[str, Any]:
    """Verify the fixed local-history snapshots used for the comparison."""
    report = comparison_report()
    expected = report["evidence_sha256"]
    named_paths = {
        "6Hxx.py": report["evidence_files"]["orchestration_history"],
        "4AS8.py": report["evidence_files"]["motion_history"],
        "qBGC.py": report["evidence_files"]["motion_history_y"],
        "iB7O.py": report["evidence_files"]["motion_history_y_z"],
        "jiU6.py": report["evidence_files"]["motion_history_y_yaw"],
        "m8vh.py": report["evidence_files"]["xarm_history"],
        "002N.py": report["evidence_files"]["config_history"],
        "3433.yaml": report["evidence_files"]["dxl_config_history"],
        "141053_terminal_log.txt": report["evidence_files"]["nearest_run_terminal"],
    }
    actual: dict[str, str | None] = {}
    for name, value in named_paths.items():
        path = Path(value)
        actual[name] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        )
    mismatches = {
        name: {"expected": digest, "actual": actual.get(name)}
        for name, digest in expected.items() if actual.get(name) != digest
    }
    presence = evidence_paths_exist()
    return {
        "ok": not mismatches and all(presence.values()),
        "presence": presence,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "mismatches": mismatches,
    }
