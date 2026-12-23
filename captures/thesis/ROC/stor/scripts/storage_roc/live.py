"""Fail-closed live orchestration for current recognition and 1011 motion."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .baseline import (
    verify_1011_motion_contract,
    verify_current_recognition_contract,
    verify_live_api_contract,
)
from .current_adapter import CurrentRecognition1011Adapter
from .motion_1011_verified import Verified1011MotionPrimitives
from .operator import confirm_experiment_start
from .pipeline import run_trial
from .plan import (
    MANIFEST_PATH,
    MASTER_PATH,
    PLAN_PATH,
    PROJECT_ROOT,
    RESULTS_ROOT,
    read_plan,
    validate_plan,
)
from .records import (
    append_event,
    append_trial_result,
    latest_results,
    next_resumable_trial,
    now_iso,
)
from .safety import (
    DXL_CONFIG_PATH,
    READINESS_PATH,
    SP_ROT_CALIBRATION_PATH,
    assert_sp_rot_config_unchanged,
    confirm_runtime_safety,
    confirm_sp_rot_command_range,
    current_sp_rot_config,
    readiness_diagnostics,
)
from .staged import assert_spacer_currently_ready, assert_xarm_currently_ready


class LiveExecutionBlocked(RuntimeError):
    pass


def _dependency_diagnostics() -> dict[str, Any]:
    modules = ("numpy", "cv2", "rclpy", "pyrealsense2")
    available: dict[str, bool] = {}
    for name in modules:
        try:
            available[name] = importlib.util.find_spec(name) is not None
        except (ImportError, AttributeError, ValueError):
            available[name] = False
    return {
        "available": available,
        "missing": sorted(name for name, ok in available.items() if not ok),
        "imported": False,
        "note": "ROS environment may need to be sourced before live invocation",
    }


def preflight_before_hardware(
    *,
    readiness_path: Path = READINESS_PATH,
    calibration_path: Path = SP_ROT_CALIBRATION_PATH,
    require_live_ready: bool = False,
    enforce_dependencies: bool = False,
) -> dict[str, Any]:
    """Validate immutable/static inputs before any hardware dependency import."""
    plan = validate_plan()
    recognition = verify_current_recognition_contract()
    if not recognition["ok"]:
        raise LiveExecutionBlocked(
            "current recognition contract markers are missing: "
            f"{recognition['missing_markers']}"
        )
    motion = verify_1011_motion_contract()
    if not motion["source_markers_ok"]:
        raise LiveExecutionBlocked(
            "1011 motion evidence mismatch: " f"{motion['missing_markers']}"
        )
    live_api = verify_live_api_contract()
    if not live_api["ok"]:
        raise LiveExecutionBlocked(f"live class API mismatch: {live_api['missing']}")
    current_sp_rot = current_sp_rot_config()
    report: dict[str, Any] = {
        "plan": plan.as_dict(),
        "recognition": recognition,
        "motion_1011": motion,
        "live_api": live_api,
        "recognition_1011_match_required": False,
        "hardware_modules_imported": False,
        "pre_hardware_ready": True,
        "live_ready": False,
        "live_ready_reason": (
            "current-invocation operator and device checks are required before motion"
        ),
        "dependencies": _dependency_diagnostics(),
        "hardware_readiness_json_required": False,
        "sp_rot_calibration_json_required": False,
        "sp_rot_runtime_config": current_sp_rot,
        "sp_rot_historical_difference_is_execution_gate": False,
        "historical_execution_gates": {
            "missing_successful_full_cycle": "warning_only",
            "missing_intermediate_insert_success": "warning_only",
            "missing_retreat_success": "warning_only",
            "incomplete_original_source": "warning_only_when_fixed_snapshot_contract_passes",
        },
        "safety_diagnostics": readiness_diagnostics(
            readiness_path=readiness_path,
            calibration_path=calibration_path,
        ),
    }
    if require_live_ready:
        if enforce_dependencies and report["dependencies"]["missing"]:
            raise LiveExecutionBlocked(
                "Current recognition is accepted and the 1011 source-parity primitives exist. "
                "0911 motion fallback is prohibited. Hand open/close/grasp is outside "
                "this motion integration and its existing safety gate is unchanged. "
                "Live dependencies are unavailable before hardware initialization: "
                f"{report['dependencies']['missing']}"
            )
    return report


@dataclass
class LiveResources:
    rclpy: Any
    node: Any
    xarm: Any
    spacer: Any
    camera: Any
    sam3_runtime: Any

    def close(self) -> None:
        errors: list[str] = []
        for label, action in (
            ("camera", self.camera.stop),
            ("sam3", self.sam3_runtime.close),
            ("spacer", self.spacer.close),
            ("xarm", self.xarm.disconnect),
            ("ros_node", self.node.destroy_node),
        ):
            try:
                action()
            except Exception as exc:
                errors.append(f"{label}: {exc}")
        try:
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception as exc:
            errors.append(f"rclpy: {exc}")
        if errors:
            append_event("cleanup_error", message="; ".join(errors))


def _initialize_live_resources() -> LiveResources:
    """The only function that imports and constructs hardware/live services."""
    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import DynamixelWorkerClient
    from detection.pro_handbook.sam_py_demo.Storage_SAM3 import StorageSam3Runtime
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import RealSensePersistentSession
    from storage.config import XARM_HOST
    from xarm7.control.xarm7 import XArm7
    import rclpy

    node = None
    xarm = None
    spacer = None
    camera = None
    runtime = None
    try:
        rclpy.init()
        node = rclpy.create_node("storage_roc_paired_1011")
        xarm = XArm7(node=node, host=XARM_HOST)
        # Do not initialize the spacer, camera, or SAM3 after a current xArm
        # controller error.  Historical errors do not block; present errors do.
        assert_xarm_currently_ready(xarm)
        spacer = DynamixelWorkerClient()
        camera = RealSensePersistentSession(width=1280, height=720, fps=6)
        runtime = StorageSam3Runtime()
        return LiveResources(
            rclpy=rclpy,
            node=node,
            xarm=xarm,
            spacer=spacer,
            camera=camera,
            sam3_runtime=runtime,
        )
    except BaseException:
        for value, method in (
            (camera, "stop"), (runtime, "close"), (spacer, "close"),
            (xarm, "disconnect"), (node, "destroy_node"),
        ):
            if value is not None:
                try:
                    getattr(value, method)()
                except Exception:
                    pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        raise


def _select_trial(trial_id: str | None, resume: bool) -> dict[str, str]:
    if trial_id and resume:
        raise ValueError("use either --trial-id or --resume")
    if trial_id:
        if str(trial_id).isdigit():
            number = int(trial_id)
            if not 1 <= number <= 100:
                raise ValueError("--trial must be in 1..100")
            trial_id = f"T{number:03d}"
        row = next((item for item in read_plan() if item["trial_id"] == trial_id), None)
        if row is None:
            raise ValueError(f"trial is not in fixed plan: {trial_id}")
        if latest_results().get(trial_id, {}).get("status") in {"success", "failure"}:
            raise RuntimeError(f"trial already has an official result: {trial_id}")
        return row
    row = next_resumable_trial()
    if row is None:
        raise RuntimeError("all 100 planned trials have official results")
    return row


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ask_layout_restore(row: dict[str, str], read: Callable[[str], str]) -> tuple[bool, str]:
    if row["pair_order"] != "2":
        return False, "not required for first pair member"
    answer = read(
        f"{row['pair_id']} layout {row['shelf_layout_id']} restored; "
        "enter evidence note (q to interrupt) > "
    ).strip()
    if answer.lower() == "q" or not answer:
        raise KeyboardInterrupt("layout restoration was not confirmed")
    return True, answer


def _ask_success(read: Callable[[str], str]) -> tuple[bool, str, str]:
    answer = read("Record actual storage outcome: s=success / f=task failure / q=interrupt > ").strip().lower()
    if answer == "q":
        raise KeyboardInterrupt("outcome entry interrupted")
    if answer not in {"s", "f"}:
        raise ValueError("outcome accepts only s, f, or q")
    success = answer == "s"
    reason = ""
    if not success:
        reason = read("Describe the observed task failure (q to interrupt) > ").strip()
        if reason.lower() == "q" or not reason:
            raise KeyboardInterrupt("task-failure reason entry interrupted")
    return (
        success,
        "manual_operator_label; formal physical criterion remains unconfirmed",
        reason,
    )


def run_live_trial(
    *,
    trial_id: str | None = None,
    resume: bool = False,
    hardware_confirmed: bool = False,
    readiness_path: Path = READINESS_PATH,
    calibration_path: Path = SP_ROT_CALIBRATION_PATH,
    read: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Run one attempt after invocation-local safety and device checks."""
    preflight = preflight_before_hardware(
        readiness_path=readiness_path,
        calibration_path=calibration_path,
        require_live_ready=True,
        enforce_dependencies=True,
    )
    row = _select_trial(trial_id, resume)
    runtime_safety = confirm_runtime_safety(
        mode="run",
        hardware_confirmed=hardware_confirmed,
        sp_rot_config=preflight["sp_rot_runtime_config"],
    )
    confirm_experiment_start(row, read=read)
    restored, restore_evidence = _ask_layout_restore(row, read)
    started_at = now_iso()
    attempt_root = RESULTS_ROOT / "trials" / row["trial_id"] / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    attempt_root.mkdir(parents=True, exist_ok=False)
    append_event("trial_started", trial_id=row["trial_id"], pair_id=row["pair_id"])
    resources: LiveResources | None = None
    pipeline_result: dict[str, Any] | None = None
    try:
        resources = _initialize_live_resources()
        current_arm = assert_xarm_currently_ready(resources.xarm)
        current_spacer = assert_spacer_currently_ready(resources.spacer)
        current_sp_rot = assert_sp_rot_config_unchanged(
            preflight["sp_rot_runtime_config"]
        )

        def condition_setup(context: dict[str, str]) -> None:
            phase = context.get("phase", "capture")
            prompt = (
                f"{context['condition']} / {phase}: externally prepare the hand/book "
                "without changing this program's hand safety logic; Enter / q > "
            )
            answer = read(prompt).strip().lower()
            if answer == "q":
                raise KeyboardInterrupt("external hand/book preparation interrupted")
            if answer:
                raise ValueError("preparation accepts Enter or q")

        def release_confirmation() -> bool:
            answer = read("External book release completed and visually confirmed? Enter / q > ").strip().lower()
            if answer == "q":
                return False
            if answer:
                raise ValueError("release confirmation accepts Enter or q")
            return True

        def sp_rot_range_confirmation(angle_deg: float) -> dict[str, Any]:
            return confirm_sp_rot_command_range(
                angle_deg=angle_deg,
                hardware_confirmed=hardware_confirmed,
                sp_rot_config=current_sp_rot,
            )

        from storage.motion import wait_xarm_motion_done

        motion = Verified1011MotionPrimitives(
            xarm=resources.xarm,
            spacer=resources.spacer,
            wait_for_xarm_motion=lambda: wait_xarm_motion_done(resources.xarm),
            sp_rot_zero_position=current_sp_rot["zero"],
            sp_rot_position_threshold=current_sp_rot["threshold"],
            sp_rot_safety_confirmed=True,
        )
        adapter = CurrentRecognition1011Adapter(
            xarm=resources.xarm,
            spacer=resources.spacer,
            camera_session=resources.camera,
            motion=motion,
            trial_directory=attempt_root,
            release_confirmation=release_confirmation,
            condition_setup=condition_setup,
            sp_rot_range_confirmation=sp_rot_range_confirmation,
            sam3_runtime=resources.sam3_runtime,
        )
        pipeline_result = run_trial(
            row,
            adapter,
            execute_motion=True,
            artifact_dir=attempt_root / "masks",
        )
        success, outcome_source, failure_reason = _ask_success(read)
        artifacts = pipeline_result["mask_artifacts"]
        source_shot = Path(pipeline_result["source_capture_metadata"]["shot_dir"])
        capture_root = source_shot.parent
        metadata_path = attempt_root / "trial_metadata.json"
        metadata_tmp = metadata_path.with_suffix(".json.tmp")
        metadata_tmp.write_text(
            json.dumps(pipeline_result, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        metadata_tmp.replace(metadata_path)
        result = {
            **row,
            "status": "success" if success else "failure",
            "result_status": "valid",
            "started_at": started_at,
            "completed_at": now_iso(),
            "selected_view": pipeline_result["selected_view"],
            "captured_view_ids": pipeline_result["captured_view_ids"],
            "view3_captured": pipeline_result["view3_captured"],
            "method_e_executed": pipeline_result["method_e"]["executed"],
            "method_e_false_positive": pipeline_result["method_e"]["false_positive"],
            "method_e_ransac_excluded_indices": pipeline_result["method_e"]["ransac_excluded_indices"],
            "iou_bin": row["target_iou_bin"],
            "iou_actual": pipeline_result["actual_iou"],
            "geometry_usable": pipeline_result["geometry_usable"],
            "motion_executed": pipeline_result["motion_executed"],
            "layout_restore_confirmed": str(restored).lower(),
            "layout_restore_evidence": restore_evidence,
            "rgb_path": str(capture_root / "after_init_rgb.png"),
            "depth_path": str(capture_root / "after_init_depth.npy"),
            "gt_mask_path": artifacts.get("gt_mask_path", ""),
            "artificial_mask_path": artifacts.get("artificial_mask_path", ""),
            "motion_log_path": str(attempt_root / "motion_1011.json"),
            "trial_directory": str(attempt_root),
            "metadata_path": str(metadata_path),
            "motion_state_json": pipeline_result["motion_result"],
            "artifact_paths_json": artifacts,
            "code_hashes_json": {
                str(path.relative_to(PROJECT_ROOT)): _sha256(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("current_adapter.py"),
                    Path(__file__).with_name("motion_1011_verified.py"),
                    Path(__file__).with_name("motion_sequence.py"),
                    Path(__file__).with_name("pipeline.py"),
                    Path(__file__).with_name("masks.py"),
                    Path(__file__).with_name("method_e.py"),
                    Path(__file__).with_name("records.py"),
                    PROJECT_ROOT / "Strage_by_Detection1006.py",
                    PROJECT_ROOT / "detection" / "pro_handbook" / "sam_py_demo" / "Storage_SAM3.py",
                    PROJECT_ROOT / "storage" / "planner.py",
                )
            },
            "configuration_hashes_json": {
                str(DXL_CONFIG_PATH.relative_to(PROJECT_ROOT)): _sha256(DXL_CONFIG_PATH),
                str(PLAN_PATH.relative_to(PROJECT_ROOT)): _sha256(PLAN_PATH),
                str(MANIFEST_PATH.relative_to(PROJECT_ROOT)): _sha256(MANIFEST_PATH),
                str(MASTER_PATH.relative_to(PROJECT_ROOT)): _sha256(MASTER_PATH),
            },
            "outcome_source": outcome_source,
            "failure_reason": failure_reason,
            "actual_motion_json": {
                "initial_xarm_state": current_arm,
                "initial_spacer_state": current_spacer,
                "runtime_safety": runtime_safety,
                "sp_rot_runtime_config": current_sp_rot,
                "steps": pipeline_result["motion_result"].get("steps", []),
            },
        }
        append_trial_result(result)
        append_event("trial_completed", trial_id=row["trial_id"], pair_id=row["pair_id"])
        return result
    except KeyboardInterrupt as exc:
        append_trial_result({
            **row,
            "status": "interrupted",
            "started_at": started_at,
            "completed_at": now_iso(),
            "iou_bin": row["target_iou_bin"],
            "failure_reason": str(exc),
            "trial_directory": str(attempt_root),
        })
        append_event("trial_interrupted", trial_id=row["trial_id"], pair_id=row["pair_id"], message=str(exc))
        raise
    except BaseException as exc:
        append_trial_result({
            **row,
            "status": "technical_invalid",
            "started_at": started_at,
            "completed_at": now_iso(),
            "iou_bin": row["target_iou_bin"],
            "iou_actual": "" if pipeline_result is None else pipeline_result.get("actual_iou", ""),
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "trial_directory": str(attempt_root),
            "motion_log_path": str(attempt_root / "motion_1011.json"),
        })
        append_event("trial_technical_invalid", trial_id=row["trial_id"], pair_id=row["pair_id"], message=str(exc))
        raise
    finally:
        if resources is not None:
            resources.close()
