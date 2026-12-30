"""Hardware-test modes whose artifacts never enter the formal ROC records."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .motion_1011_verified import Verified1011MotionPrimitives
from .plan import RESULTS_ROOT, validate_plan
from .safety import (
    READINESS_PATH,
    SP_ROT_CALIBRATION_PATH,
    assert_sp_rot_config_unchanged,
    confirm_runtime_safety,
    confirm_sp_rot_command_range,
    current_sp_rot_config,
)


HARDWARE_TEST_ROOT = RESULTS_ROOT.parent / "hardware_tests"


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _xarm_snapshot(xarm: Any) -> dict[str, Any]:
    state = xarm.get_state()
    arm = xarm.arm
    return {
        "state": state,
        "error_code": int(arm.error_code),
        "warn_code": int(getattr(arm, "warn_code", 0)),
        "tcp_pose": list(xarm.get_tcp_pose(is_radian=True)),
    }


def assert_xarm_currently_ready(xarm: Any) -> dict[str, Any]:
    snapshot = _xarm_snapshot(xarm)
    if snapshot["state"] not in (0, 2) or snapshot["error_code"] != 0:
        raise RuntimeError(
            "xArm current state is abnormal: "
            f"state={snapshot['state']}, error={snapshot['error_code']}"
        )
    return snapshot


def assert_spacer_currently_ready(spacer: Any) -> dict[str, Any]:
    spacer.ping_all()
    status = spacer.sp_lin_task_status()
    if not isinstance(status, dict):
        raise RuntimeError(f"Dynamixel worker returned invalid status: {status!r}")
    required = {"running", "thread_alive", "failed", "error"}
    missing = sorted(required - set(status))
    if missing:
        raise RuntimeError(f"Dynamixel worker status is incomplete: {missing}")
    if (
        status.get("running") is not False
        or status.get("thread_alive") is not False
        or status.get("failed") is not False
        or status.get("error") not in (None, "")
    ):
        raise RuntimeError(f"SP_LIN is active or abnormal: {status}")
    return status


def _logged_operation(
    *,
    name: str,
    xarm: Any,
    operation: Callable[[], Any],
) -> dict[str, Any]:
    started_at = _now()
    started = time.monotonic()
    before = assert_xarm_currently_ready(xarm)
    try:
        result = operation()
        after = assert_xarm_currently_ready(xarm)
    except BaseException as exc:
        after: dict[str, Any]
        try:
            after = _xarm_snapshot(xarm)
        except Exception as state_exc:
            after = {"state_read_error": f"{type(state_exc).__name__}: {state_exc}"}
        return {
            "name": name,
            "started_at": started_at,
            "completed_at": _now(),
            "duration_sec": time.monotonic() - started,
            "completed": False,
            "before": before,
            "after": after,
            "result": getattr(exc, "diagnostics", {}),
            "api_return": getattr(exc, "diagnostics", {}).get("api_return"),
            "controller_error": after.get("error_code"),
            "target_position": getattr(exc, "diagnostics", {}).get(
                "command_target_tcp_pose"
            ),
            "actual_position": after.get("tcp_pose"),
            "target_error": getattr(exc, "diagnostics", {}).get(
                "target_error_xyz_mm"
            ),
            "stop_reason": f"{type(exc).__name__}: {exc}",
            "exception": exc,
        }
    mapping = result if isinstance(result, dict) else {}
    return {
        "name": name,
        "started_at": started_at,
        "completed_at": _now(),
        "duration_sec": time.monotonic() - started,
        "completed": True,
        "before": before,
        "after": after,
        "result": result,
        "api_return": mapping.get("api_return", 0),
        "controller_error": after["error_code"],
        "target_position": (
            mapping.get("command_target_tcp_pose")
            or mapping.get("target_tcp_pose")
            or mapping.get("approach_target_tcp_pose")
            or mapping.get("target_position")
            or mapping.get("target_y_mm")
        ),
        "actual_position": (
            mapping.get("actual_position")
            or mapping.get("actual_tcp_pose")
            or mapping.get("after_tcp_pose")
            or after["tcp_pose"]
        ),
        "target_error": (
            mapping.get("target_error_xyz_mm")
            or mapping.get("yaw_error_deg")
        ),
        "stop_reason": "completed_and_post_state_normal",
    }


@dataclass
class CaptureResources:
    rclpy: Any
    node: Any
    xarm: Any
    camera: Any

    def close(self) -> None:
        for action in (
            self.camera.stop,
            self.xarm.disconnect,
            self.node.destroy_node,
        ):
            try:
                action()
            except Exception:
                pass
        if self.rclpy.ok():
            self.rclpy.shutdown()


def initialize_capture_resources() -> CaptureResources:
    """Import/construct only xArm, ROS and RealSense for capture-test."""
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import RealSensePersistentSession
    from storage.config import XARM_HOST
    from xarm7.control.xarm7 import XArm7
    import rclpy

    rclpy.init()
    node = rclpy.create_node("storage_roc_capture_test")
    try:
        xarm = XArm7(node=node, host=XARM_HOST)
        assert_xarm_currently_ready(xarm)
        camera = RealSensePersistentSession(width=1280, height=720, fps=6)
        return CaptureResources(rclpy, node, xarm, camera)
    except BaseException:
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
        raise


def run_capture_test(
    *,
    include_view3: bool,
    hardware_confirmed: bool = False,
    readiness_path: Path = READINESS_PATH,
    output_root: Path = HARDWARE_TEST_ROOT,
    resource_factory: Callable[[], CaptureResources] = initialize_capture_resources,
    depth_filter: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Move/capture view candidates without SAM, hand, spacer, or insertion."""
    validate_plan()
    runtime_safety = confirm_runtime_safety(
        mode="capture", hardware_confirmed=hardware_confirmed,
    )
    run_dir = output_root / "capture-test" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "mode": "capture-test",
        "formal_roc_result": False,
        "started_at": _now(),
        "include_view3": bool(include_view3),
        "runtime_safety": runtime_safety,
        "steps": [],
        "status": "running",
    }
    _atomic_json(run_dir / "capture_test.json", report)
    resources: CaptureResources | None = None
    try:
        resources = resource_factory()
        from storage.motion import wait_xarm_motion_done
        motion = Verified1011MotionPrimitives(
            xarm=resources.xarm,
            wait_for_xarm_motion=lambda: wait_xarm_motion_done(resources.xarm),
        )
        if not resources.camera.is_started:
            resources.camera.start()
        if depth_filter is None:
            from detection.pro_handbook.sam_py_demo.Storage_rev import depth_filter_like_viewer
            active_depth_filter = depth_filter_like_viewer
        else:
            active_depth_filter = depth_filter
        view1_pose: list[float] | None = None
        views = ["view1", "view2"] + (["view3"] if include_view3 else [])
        for view_id in views:
            if view_id == "view1":
                operation = motion.move_to_view1
            elif view_id == "view2":
                if view1_pose is None:
                    raise RuntimeError("view1 pose is unavailable")
                operation = lambda: motion.move_to_view2(
                    view1_tcp_pose=view1_pose,
                )
            else:
                if view1_pose is None:
                    raise RuntimeError("view1 pose is unavailable")
                operation = lambda: motion.move_to_view3(
                    view1_tcp_pose=view1_pose,
                    current_tcp_pose=resources.xarm.get_tcp_pose(is_radian=True),
                )
            item = _logged_operation(name=view_id, xarm=resources.xarm, operation=operation)
            serializable = {key: value for key, value in item.items() if key != "exception"}
            report["steps"].append(serializable)
            _atomic_json(run_dir / "capture_test.json", report)
            if not item["completed"]:
                raise item["exception"]
            if view_id == "view1":
                view1_pose = list(resources.xarm.get_tcp_pose(is_radian=True))
            capture_dir = run_dir / view_id
            capture_dir.mkdir()
            resources.camera.capture(
                capture_dir,
                depth_filter=active_depth_filter,
                save_capture_artifacts=True,
            )
        report["status"] = "completed"
        report["completed_at"] = _now()
        _atomic_json(run_dir / "capture_test.json", report)
        return {**report, "test_directory": str(run_dir)}
    except BaseException as exc:
        report["status"] = "failed"
        report["completed_at"] = _now()
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        _atomic_json(run_dir / "capture_test.json", report)
        raise
    finally:
        if resources is not None:
            resources.close()


@dataclass
class MotionResources:
    rclpy: Any
    node: Any
    xarm: Any
    spacer: Any

    def close(self) -> None:
        for action in (self.spacer.close, self.xarm.disconnect, self.node.destroy_node):
            try:
                action()
            except Exception:
                pass
        if self.rclpy.ok():
            self.rclpy.shutdown()


def initialize_motion_resources() -> MotionResources:
    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import DynamixelWorkerClient
    from storage.config import XARM_HOST
    from xarm7.control.xarm7 import XArm7
    import rclpy

    rclpy.init()
    node = rclpy.create_node("storage_roc_motion_test")
    try:
        xarm = XArm7(node=node, host=XARM_HOST)
        assert_xarm_currently_ready(xarm)
        spacer = DynamixelWorkerClient()
        assert_spacer_currently_ready(spacer)
        return MotionResources(rclpy, node, xarm, spacer)
    except BaseException:
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
        raise


def _allowed_next(completed: list[int]) -> set[int]:
    if not completed:
        return {1}
    last = completed[-1]
    if last == 1:
        return {2}
    if last == 2:
        return {3, 4}
    if last == 3:
        return {4}
    if 4 <= last < 10:
        return {last + 1}
    return set()


def _context_hash(context: dict[str, Any]) -> str:
    stable = {key: value for key, value in context.items() if key != "release_confirmed"}
    encoded = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_motion_test_stage(
    *,
    stage: int,
    session: str,
    context: dict[str, Any],
    hardware_confirmed: bool = False,
    readiness_path: Path = READINESS_PATH,
    calibration_path: Path = SP_ROT_CALIBRATION_PATH,
    output_root: Path = HARDWARE_TEST_ROOT,
    resource_factory: Callable[[], MotionResources] = initialize_motion_resources,
    release_confirmed: bool = False,
) -> dict[str, Any]:
    """Execute exactly one operational stage and persist its checkpoint."""
    if stage not in range(1, 11):
        raise ValueError("motion-test stage must be 1..10")
    validate_plan()
    current = current_sp_rot_config()
    runtime_safety = confirm_runtime_safety(
        mode="motion",
        hardware_confirmed=hardware_confirmed,
        sp_rot_config=current,
    )
    spacer_required = bool(context.get("spacer_required", False))
    sp_rot_range_confirmation: dict[str, Any] | None = None
    if stage == 5 and spacer_required:
        angle = context.get("spacer_command_angle_deg")
        if angle is None:
            raise RuntimeError("spacer-required stage has no SP_ROT command angle")
        sp_rot_range_confirmation = confirm_sp_rot_command_range(
            angle_deg=float(angle),
            hardware_confirmed=hardware_confirmed,
            sp_rot_config=current,
        )
    session_dir = output_root / "motion-test" / session
    state_path = session_dir / "state.json"
    session_dir.mkdir(parents=True, exist_ok=True)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("context_sha256") != _context_hash(context):
            raise RuntimeError("motion-test context changed within the session")
    else:
        state = {
            "mode": "motion-test",
            "formal_roc_result": False,
            "session": session,
            "created_at": _now(),
            "context_sha256": _context_hash(context),
            "completed_operational_stages": [],
            "records": [],
            "deployment": None,
            "runtime_safety": runtime_safety,
        }
    completed = [int(value) for value in state["completed_operational_stages"]]
    if stage not in _allowed_next(completed):
        raise RuntimeError(
            f"stage {stage} is not the single allowed next step; "
            f"completed={completed}, allowed={sorted(_allowed_next(completed))}"
        )
    resources: MotionResources | None = None
    try:
        resources = resource_factory()
        initial_xarm_state = assert_xarm_currently_ready(resources.xarm)
        initial_spacer_state = assert_spacer_currently_ready(resources.spacer)
        current = assert_sp_rot_config_unchanged(current)
        from storage.motion import wait_xarm_motion_done
        motion = Verified1011MotionPrimitives(
            xarm=resources.xarm,
            spacer=resources.spacer,
            wait_for_xarm_motion=lambda: wait_xarm_motion_done(resources.xarm),
            sp_rot_zero_position=current["zero"],
            sp_rot_position_threshold=current["threshold"],
            sp_rot_safety_confirmed=True,
        )
        motion.restore_controlled_test_state(
            completed_operational_stages=completed,
            deployment=state.get("deployment"),
        )
        classification = str(context.get("classification", "direct_insert"))
        if stage == 1:
            operation = motion.move_to_view1
        elif stage == 2:
            operation = lambda: motion.move_to_view2(
                view1_tcp_pose=context.get("view1_tcp_pose"),
            )
        elif stage == 3:
            operation = lambda: motion.move_to_view3(
                view1_tcp_pose=context["view1_tcp_pose"],
                current_tcp_pose=resources.xarm.get_tcp_pose(is_radian=True),
            )
        elif stage == 4:
            operation = lambda: motion.approach_target_without_roll(
                reach_target_xyz_mm=context["reach_target_xyz_mm"])
        elif stage == 5:
            operation = lambda: motion.deploy_spacer_1011(
                classification=classification,
                spacer_required=spacer_required,
                spacer_command_angle_deg=context.get("spacer_command_angle_deg"),
                right_arm_travel_y_mm=context.get("right_arm_travel_y_mm"),
            )
        elif stage == 6:
            operation = lambda: motion.intermediate_insert_1011(
                classification=classification,
                deployment=motion.controlled_test_deployment(),
            )
        elif stage == 7:
            operation = (
                motion.reset_sp_rot_1011 if spacer_required
                else lambda: {"skipped": "spacer_not_required"}
            )
        elif stage == 8:
            operation = (
                motion.retract_sp_lin_absolute_4003 if spacer_required
                else lambda: {"skipped": "spacer_not_required"}
            )
        elif stage == 9:
            operation = lambda: motion.final_push_1011(
                spacer_required=spacer_required)
        else:
            if release_confirmed is not True:
                raise RuntimeError("stage 10 requires current release_confirmed=true")
            operation = lambda: motion.post_release_retreat_1011(
                release_confirmed=True)
        item = _logged_operation(
            name=f"operational_stage_{stage}", xarm=resources.xarm,
            operation=operation,
        )
        serializable = {key: value for key, value in item.items() if key != "exception"}
        serializable["operational_stage"] = stage
        serializable["initial_spacer_state"] = initial_spacer_state
        serializable["initial_xarm_state"] = initial_xarm_state
        if sp_rot_range_confirmation is not None:
            serializable["sp_rot_range_confirmation"] = sp_rot_range_confirmation
        serializable["historical_source_stage"] = 6 if stage == 5 else 5 if stage == 6 else stage
        state["records"].append(serializable)
        if not item["completed"]:
            state["status"] = "stopped_on_error"
            _atomic_json(state_path, state)
            raise item["exception"]
        completed.append(stage)
        state["completed_operational_stages"] = completed
        if stage == 5:
            deployment = item["result"]
            state["deployment"] = dict(deployment.__dict__)
            state["records"][-1]["result"] = state["deployment"]
        state["status"] = "completed" if stage == 10 else "awaiting_explicit_next_stage"
        state["updated_at"] = _now()
        _atomic_json(state_path, state)
        return {**state, "state_path": str(state_path)}
    finally:
        if resources is not None:
            resources.close()
