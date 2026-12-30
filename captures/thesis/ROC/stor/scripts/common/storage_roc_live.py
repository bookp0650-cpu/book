#!/usr/bin/env python3
"""Explicitly gated live adapter for one storage ROC trial.

Importing this module is hardware-free.  ``run_live_trial`` resolves and
validates all live imports and settings before its interactive hardware
initialization confirmation, but constructs no hardware object until after
that confirmation.  The final insertion sequence is reused
from the dedicated ROC storage integration; this adapter replaces only its
single-view acquisition hook with the already frozen GT-selected artificial
candidate.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from storage_roc_common import (
    BOOK_COUNT,
    TRIALS_PER_BOOK,
    QuitRequested,
    condition_paths,
    next_attempt_id,
    now_iso,
    record_attempt,
    validate_trial_book_fields,
    write_json_atomic,
)
from storage_roc_pipeline import (
    AnnotationHeld,
    _safe_candidate,
    annotate_view,
    load_view_manifest,
    initial_with_views_require_view3,
    process_trial,
    read_depth,
    read_mask,
)
from detection.pro_handbook.thesis.roc_experiment import CandidateGenerationError


@dataclass(frozen=True)
class LiveDependencies:
    DynamixelWorkerClient: Any
    RealSensePersistentSession: Any
    XArm7: Any
    rclpy: Any
    wait_xarm_motion_done: Any
    second_capture_dy_mm: float
    storage_capture_z_offset_mm: float
    capture_shift_velocity_mm_s: float
    capture_shift_acceleration_mm_s2: float
    third_capture_velocity_mm_s: float
    third_capture_acceleration_mm_s2: float
    settle_after_grasp_sec: float
    settle_after_move_sec: float
    xarm_host: str
    # No hand-clearance sensor/interlock exists in the current repository.
    # Tests may inject a verifier; live preflight deliberately leaves it unset.
    auto_grasp_safety_interlock: Any = None


def preflight_live_dependencies(condition: str) -> LiveDependencies:
    """Resolve live imports/settings without initializing any hardware."""
    if condition not in {"with_held_book", "without_held_book"}:
        raise ValueError(f"unsupported storage ROC condition: {condition!r}")

    from Dynamixel_win_pro_hand_book.dynamixel_worker_client import (
        DynamixelWorkerClient,
    )
    from detection.pro_handbook.sam_py_demo.modules.realsense_persistent_session import (
        RealSensePersistentSession,
    )
    from storage.config import (
        SECOND_CAPTURE_DY_MM,
        STORAGE_CAPTURE_Z_OFFSET_MM,
        STORAGE_SETTLE_AFTER_GRASP_SEC,
        STORAGE_SETTLE_AFTER_MOVE_SEC,
        XARM_HOST,
    )
    from storage.motion import wait_xarm_motion_done
    from xarm7.control.xarm7 import XArm7
    import Storage_by_Detection0911 as storage_0911
    import rclpy

    numeric_settings = {
        "SECOND_CAPTURE_DY_MM": SECOND_CAPTURE_DY_MM,
        "STORAGE_CAPTURE_Z_OFFSET_MM": STORAGE_CAPTURE_Z_OFFSET_MM,
        "CAPTURE_SHIFT_VELOCITY_MM_S": (
            storage_0911.CAPTURE_SHIFT_VELOCITY_MM_S
        ),
        "CAPTURE_SHIFT_ACCELERATION_MM_S2": (
            storage_0911.CAPTURE_SHIFT_ACCELERATION_MM_S2
        ),
        "THIRD_CAPTURE_VELOCITY_MM_S": (
            storage_0911.THIRD_CAPTURE_VELOCITY_MM_S
        ),
        "THIRD_CAPTURE_ACCELERATION_MM_S2": (
            storage_0911.THIRD_CAPTURE_ACCELERATION_MM_S2
        ),
        "STORAGE_SETTLE_AFTER_GRASP_SEC": STORAGE_SETTLE_AFTER_GRASP_SEC,
        "STORAGE_SETTLE_AFTER_MOVE_SEC": STORAGE_SETTLE_AFTER_MOVE_SEC,
    }
    for name, raw_value in numeric_settings.items():
        value = float(raw_value)
        if not np.isfinite(value):
            raise RuntimeError(f"nonfinite live setting {name}: {raw_value!r}")
    for name in (
        "CAPTURE_SHIFT_VELOCITY_MM_S",
        "CAPTURE_SHIFT_ACCELERATION_MM_S2",
        "THIRD_CAPTURE_VELOCITY_MM_S",
        "THIRD_CAPTURE_ACCELERATION_MM_S2",
    ):
        if float(numeric_settings[name]) <= 0.0:
            raise RuntimeError(
                f"live motion speed/acceleration must be positive: "
                f"{name}={numeric_settings[name]!r}"
            )
    for name in (
        "STORAGE_SETTLE_AFTER_GRASP_SEC",
        "STORAGE_SETTLE_AFTER_MOVE_SEC",
    ):
        if float(numeric_settings[name]) < 0.0:
            raise RuntimeError(
                f"live wait must be nonnegative: {name}={numeric_settings[name]!r}"
            )
    if not isinstance(XARM_HOST, str) or not XARM_HOST.strip():
        raise RuntimeError(f"invalid XARM_HOST: {XARM_HOST!r}")

    return LiveDependencies(
        DynamixelWorkerClient=DynamixelWorkerClient,
        RealSensePersistentSession=RealSensePersistentSession,
        XArm7=XArm7,
        rclpy=rclpy,
        wait_xarm_motion_done=wait_xarm_motion_done,
        second_capture_dy_mm=float(SECOND_CAPTURE_DY_MM),
        storage_capture_z_offset_mm=float(STORAGE_CAPTURE_Z_OFFSET_MM),
        capture_shift_velocity_mm_s=float(
            storage_0911.CAPTURE_SHIFT_VELOCITY_MM_S
        ),
        capture_shift_acceleration_mm_s2=float(
            storage_0911.CAPTURE_SHIFT_ACCELERATION_MM_S2
        ),
        third_capture_velocity_mm_s=float(
            storage_0911.THIRD_CAPTURE_VELOCITY_MM_S
        ),
        third_capture_acceleration_mm_s2=float(
            storage_0911.THIRD_CAPTURE_ACCELERATION_MM_S2
        ),
        settle_after_grasp_sec=float(STORAGE_SETTLE_AFTER_GRASP_SEC),
        settle_after_move_sec=float(STORAGE_SETTLE_AFTER_MOVE_SEC),
        xarm_host=XARM_HOST,
    )


def _read_operator_input(prompt: str, *, where: str) -> str:
    """Read one operator response and normalize terminal interruptions."""
    try:
        return input(prompt).strip()
    except EOFError as exc:
        raise QuitRequested(f"{where} (EOF)") from exc
    except KeyboardInterrupt as exc:
        print()
        raise QuitRequested(f"{where} (Ctrl+C)") from exc


def _format_iou_bin(row: dict[str, Any]) -> str:
    maximum_bracket = (
        "]" if str(row.get("target_iou_max_inclusive", "")).lower() == "true"
        else ")"
    )
    return (
        f"Bin {row.get('target_iou_bin', '?')} "
        f"[{row.get('target_iou_min', '?')}, "
        f"{row.get('target_iou_max', '?')}{maximum_bracket}"
    )


def _confirm_step(
    *, row: dict[str, Any], condition: str, current_step: str,
    next_action: str,
) -> None:
    """Require an explicit safe-wait confirmation without a magic phrase."""
    trial_id = int(row["trial_id"])
    while True:
        print("=" * 48)
        print("Storage ROC Experiment")
        print(f"Condition : {condition}")
        print(f"Trial     : {trial_id:03d} / 100")
        print(f"IoU Bin   : {_format_iou_bin(row)}")
        print(f"Error     : {row.get('error_type', '?')}")
        print("=" * 48)
        print()
        print(f"Current step : {current_step}")
        print(f"Next action  : {next_action}")
        print()
        print("Enter : Continue")
        print("q     : Quit safely")
        answer = _read_operator_input("> ", where=current_step)
        if answer == "":
            return
        if answer.lower() == "q":
            raise QuitRequested(current_step)
        print("Invalid input. Press Enter to continue, or q to quit safely.")


def _confirm_book_ready(*, row: dict[str, Any], condition: str) -> None:
    """Confirm the trial-number-derived book before hardware initialization."""
    book = validate_trial_book_fields(row)
    trial = int(row["trial_id"])
    first_trial = (book.book_index - 1) * TRIALS_PER_BOOK + 1
    last_trial = first_trial + TRIALS_PER_BOOK - 1
    boundary = trial == first_trial and book.book_index > 1
    while True:
        print("=" * 48)
        if boundary:
            print("BOOK CHANGE REQUIRED")
            print()
            print(f"Completed book : {book.book_index - 1:02d} / {BOOK_COUNT}")
            print()
            print(f"Next book      : {book.book_index:02d} / {BOOK_COUNT}")
            print(f"Book Name      : {book.book_name}")
            print(f"ISBN           : {book.ISBN_number}")
            print(f"Book Width     : {book.book_width_mm:.1f} mm")
            print()
            print(f"Next trials    : {first_trial:03d} - {last_trial:03d}")
            instruction = (
                "Please replace the book and confirm\n"
                "that the robot is in a safe state."
            )
        else:
            print("Storage ROC Experiment")
            print(f"Condition : {condition}")
            print()
            print(f"Book      : {book.book_index:02d} / {BOOK_COUNT}")
            print(f"Book Name : {book.book_name}")
            print(f"ISBN      : {book.ISBN_number}")
            print(f"Book Width: {book.book_width_mm:.1f} mm")
            print()
            print(f"Trials    : {first_trial:03d} - {last_trial:03d}")
            print(f"Current   : {trial:03d} / 100")
            instruction = "Please prepare the specified book."
        print("=" * 48)
        print()
        print(instruction)
        print(
            "Hardware note: the repository has no validated physical "
            "book-thickness range; verify gripper/spacer compatibility before live use."
        )
        print()
        print("Enter : Book ready / Continue")
        print("q     : Quit safely")
        answer = _read_operator_input("> ", where="Book preparation confirmation")
        if answer == "":
            return
        if answer.lower() == "q":
            raise QuitRequested("Book preparation confirmation")
        print("Invalid input. Press Enter to continue, or q to quit safely.")


AUTO_GRASP_DELAY_SEC = 5.0


def _confirm_experiment_start(*, row: dict[str, Any], condition: str) -> None:
    """The single pre-initialization CLI confirmation for a live trial."""
    book = validate_trial_book_fields(row)
    trial = int(row["trial_id"])
    first_trial = (book.book_index - 1) * TRIALS_PER_BOOK + 1
    book_change = trial == first_trial and book.book_index > 1
    while True:
        print("=" * 48)
        print("Storage ROC Experiment")
        print()
        print(f"Condition  : {condition}")
        print(f"Trial      : {trial:03d} / 100")
        print(f"Book       : {book.book_name}")
        print(f"ISBN       : {book.ISBN_number}")
        print(f"Book Width : {book.book_width_mm:.1f} mm")
        print(f"IoU Bin    : {_format_iou_bin(row)}")
        print(f"Error      : {row.get('error_type', '?')}")
        if book_change:
            print(f"Book Change: required ({book.book_index:02d} / {BOOK_COUNT})")
        print("=" * 48)
        print()
        print("Enter : Start experiment (including hardware initialization)")
        print("q     : Quit safely")
        answer = _read_operator_input("> ", where="Experiment start")
        if answer == "":
            return
        if answer.lower() == "q":
            raise QuitRequested("Experiment start")
        print("Invalid input. Press Enter to start, or q to quit safely.")


def _confirm_gripper_open(*, row: dict[str, Any]) -> None:
    """The single book-loading confirmation; closing itself is interlocked."""
    book = validate_trial_book_fields(row)
    while True:
        print("=" * 48)
        print("GRIPPER PREPARATION")
        print()
        print(f"Book       : {book.book_name}")
        print(f"Book Width : {book.book_width_mm:.1f} mm")
        print()
        print("Next action: Open gripper.")
        print("After verified opening, automatic closing is scheduled 5 seconds later.")
        print("Closing occurs only if the hand-clearance safety interlock is verified.")
        print()
        print("Enter : Open gripper")
        print("q     : Quit safely")
        answer = _read_operator_input("> ", where="Gripper preparation")
        if answer == "":
            return
        if answer.lower() == "q":
            raise QuitRequested("Gripper preparation")
        print("Invalid input. Press Enter to open, or q to quit safely.")


def _open_wait_and_grasp(
    *, hand_worker: Any, row: dict[str, Any],
    safety_interlock: Any,
    monotonic: Any = None,
    sleep: Any = None,
) -> dict[str, Any]:
    """Open synchronously, wait from completion, then close only if interlocked."""
    monotonic = time.monotonic if monotonic is None else monotonic
    sleep = time.sleep if sleep is None else sleep
    _confirm_gripper_open(row=row)
    hand_worker.open_until_full(asynchronous=False)
    opened_at = float(monotonic())
    deadline = opened_at + AUTO_GRASP_DELAY_SEC
    while True:
        remaining = deadline - float(monotonic())
        if remaining <= 0.0:
            break
        sleep(remaining)

    if safety_interlock is None:
        raise RuntimeError(
            "automatic grasp prohibited: no validated hand-clearance safety "
            "interlock is available"
        )
    try:
        clearance_verified = safety_interlock()
    except Exception as exc:
        raise RuntimeError(
            f"automatic grasp prohibited: safety interlock error: {exc}"
        ) from exc
    if clearance_verified is not True:
        raise RuntimeError(
            "automatic grasp prohibited: hand-clearance safety interlock "
            f"was not verified ({clearance_verified!r})"
        )

    grasp_started_at = float(monotonic())
    grasp_result = hand_worker.grasp()
    if not isinstance(grasp_result, dict):
        raise RuntimeError(
            f"grasp completion was not verifiable: {grasp_result!r}"
        )
    if grasp_result.get("reason") != "object_detected":
        raise RuntimeError(
            "grasped book was not detected before full close: "
            f"{grasp_result!r}"
        )
    return {
        "open_completed_monotonic": opened_at,
        "grasp_started_monotonic": grasp_started_at,
        "auto_grasp_delay_sec": AUTO_GRASP_DELAY_SEC,
        "hand_clearance_interlock_verified": True,
        "grasp_result": grasp_result,
    }


def _prompt_choice(message: str, *, choices: set[str], where: str) -> str:
    """Read a non-motion result choice while retaining q/EOF/Ctrl+C safety."""
    while True:
        answer = _read_operator_input(message, where=where).lower()
        if answer == "q":
            raise QuitRequested(where)
        if answer in choices:
            return answer
        print(f"Invalid input. Choose one of: {', '.join(sorted(choices))}; q quits safely.")


def _prompt_text(message: str, *, where: str) -> str:
    answer = _read_operator_input(message, where=where)
    if answer.lower() == "q":
        raise QuitRequested(where)
    return answer


def _print_safe_interruption(row: dict[str, Any], *, attempt_started: bool) -> None:
    trial_id = int(row["trial_id"])
    print("Storage ROC experiment interrupted by operator.")
    if attempt_started:
        print(f"Trial {trial_id:03d} remains incomplete.")
    else:
        print(f"Trial {trial_id:03d} remains NOT_STARTED.")
    print("You can resume with --resume.")


def _save_capture(
    *, camera_session: Any, xarm7: Any, view_id: str, directory: Path,
) -> tuple[Path, tuple[float, ...]]:
    from detection.pro_handbook.sam_py_demo import Storage_rev

    directory.mkdir(parents=True, exist_ok=False)
    rgb, depth, intr, depth_scale, capture_metadata = camera_session.capture(
        directory,
        depth_filter=Storage_rev.depth_filter_like_viewer,
        save_capture_artifacts=False,
    )
    rgb_bgr = np.asarray(rgb, dtype=np.uint8)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = np.asarray(depth, dtype=np.uint16)
    pose = tuple(
        float(value)
        for value in np.asarray(xarm7.get_tcp_pose(is_radian=True), float).reshape(6)
    )
    rgb_path = directory / "input_rgb.npy"
    depth_path = directory / "depth_u16_raw.npy"
    intrinsics_path = directory / "camera_intrinsics.json"
    np.save(rgb_path, rgb, allow_pickle=False)
    np.save(depth_path, depth, allow_pickle=False)
    cv2.imwrite(str(directory / "input_rgb.png"), rgb_bgr)
    write_json_atomic(intrinsics_path, {
        "width": int(intr.width), "height": int(intr.height),
        "fx": float(intr.fx), "fy": float(intr.fy),
        "ppx": float(intr.ppx), "ppy": float(intr.ppy),
        "model": str(intr.model),
        "coeffs": [float(value) for value in intr.coeffs],
        "depth_scale": float(depth_scale),
        "view_id": view_id,
        "capture_tcp_pose_mm_rad": pose,
        "capture_metadata": capture_metadata,
    })
    print(f"[{view_id}] RGB-D and capture TCP saved: {directory}")
    manifest = annotate_view(
        view_id=view_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        camera_intrinsics_path=intrinsics_path,
        capture_tcp_pose=list(pose),
        output_dir=directory / "manual_gt",
    )
    return manifest, pose


def _evaluate_gt_candidates(
    manifests: list[Path], directory: Path, *, condition: str,
    book_width_mm: float,
    capture_index_start: int = 1,
) -> list[Any]:
    candidates = []
    for offset, manifest_path in enumerate(manifests):
        index = capture_index_start + offset
        view = load_view_manifest(manifest_path)
        mask = read_mask(view.storage_space_gt_mask_path, read_depth(view.depth_path).shape)
        candidates.append(_safe_candidate(
            view,
            mask,
            directory / view.view_id,
            capture_index=index,
            label=view.view_id,
            condition=condition,
            mask_role="gt",
            book_width_mm=book_width_mm,
        ))
    summary = {
        "view1_usable": candidates[0].usable,
        "view1_reason": None if candidates[0].usable else candidates[0].failure_reason,
        "view3_required": (
            len(candidates) >= 2
            and not any(candidate.usable for candidate in candidates[:2])
        ),
    }
    if len(candidates) >= 2:
        summary.update({
            "view2_usable": candidates[1].usable,
            "view2_reason": (
                None if candidates[1].usable else candidates[1].failure_reason
            ),
        })
    write_json_atomic(directory / "gt_preselection.json", summary)
    return candidates


def _patch_motion_bridge(
    *, condition: str, candidate: Any, metadata: dict[str, Any],
    metadata_path: Path, trial_id: str,
    auto_grasp_safety_interlock: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Patch only the ROC acquisition/result callbacks, never motion helpers."""
    import Storage_integration_ROC as integration
    from detection.pro_handbook.thesis import roc_live

    old: dict[str, Any] = {
        "prepare": integration.prepare_roc_storage_capture_pose,
        "capture": integration.capture_and_build_roc_storage_view1,
        "condition": roc_live.storage_condition,
        "confirm": roc_live.confirm_pre_motion,
        "prepare_book": roc_live.prepare_non_grasp_insertion_book,
        "record": roc_live.record_manual_success,
    }
    outcome: dict[str, Any] = {"status": None, "reason": ""}
    pending_pre_motion: dict[str, Any] = {}

    def no_second_capture_setup(**_kwargs: Any) -> tuple[float, ...]:
        print("[ROC BRIDGE] capture/GT/selection already completed; no extra pose motion")
        return tuple(candidate.capture_tcp_pose)

    def frozen_candidate(**_kwargs: Any) -> Any:
        print(
            "[ROC BRIDGE] use frozen artificial candidate: "
            f"view={metadata['selected_view']} space={metadata['selected_space_id']}"
        )
        return candidate

    def authorize_motion(values: dict[str, Any]) -> None:
        print(json.dumps(values, ensure_ascii=False, indent=2, default=str))
        validity = values.get("validity")
        if not isinstance(validity, dict):
            raise RuntimeError("pre-motion validity metadata is missing")
        if validity.get("candidate_usable") is not True:
            raise RuntimeError(f"pre-motion candidate is not usable: {validity!r}")
        planning_error = validity.get("planning_error")
        if planning_error is not None and planning_error != "":
            raise RuntimeError(f"pre-motion planning failed: {validity!r}")
        metadata["motion_authorized_at"] = now_iso()
        metadata["calculated_storage_position"] = values.get(
            "calculated_storage_position"
        )
        metadata["pre_motion_validity"] = values.get("validity")
        metadata["robot_motion_executed"] = True
        write_json_atomic(metadata_path, metadata)

    def confirm_pre_motion(_task: str, **values: Any) -> None:
        pending_pre_motion.clear()
        pending_pre_motion.update(values)
        if condition == "with_held_book":
            authorize_motion(pending_pre_motion)

    def prepare_without_book(hand_worker: Any) -> None:
        if condition != "without_held_book":
            return
        print("[WITHOUT] target is frozen; no recapture or recalculation follows")
        grasp_metadata = _open_wait_and_grasp(
            hand_worker=hand_worker,
            row=metadata,
            safety_interlock=auto_grasp_safety_interlock,
        )
        metadata["gripper_preparation"] = grasp_metadata
        metadata["without_book_grasp_completed_after_target_freeze"] = True
        write_json_atomic(metadata_path, metadata)
        if not pending_pre_motion:
            raise RuntimeError("pre-motion target metadata was not frozen")
        authorize_motion(pending_pre_motion)

    def record_result(_task: str) -> bool:
        answer = _prompt_choice(
            "Storage success? [y/n] (q=hold): ",
            choices={"y", "n"},
            where="Storage result entry",
        )
        outcome["status"] = "success" if answer == "y" else "failure"
        if answer == "n":
            outcome["reason"] = _prompt_text(
                "Failure reason: ", where="Storage failure reason entry"
            )
        return answer == "y"

    integration.prepare_roc_storage_capture_pose = no_second_capture_setup
    integration.capture_and_build_roc_storage_view1 = frozen_candidate
    roc_live.storage_condition = lambda: condition
    roc_live.confirm_pre_motion = confirm_pre_motion
    roc_live.prepare_non_grasp_insertion_book = prepare_without_book
    roc_live.record_manual_success = record_result
    return (integration, roc_live), {"old": old, "outcome": outcome}


def _restore_motion_bridge(modules: tuple[Any, Any], state: dict[str, Any]) -> None:
    integration, roc_live = modules
    old = state["old"]
    integration.prepare_roc_storage_capture_pose = old["prepare"]
    integration.capture_and_build_roc_storage_view1 = old["capture"]
    roc_live.storage_condition = old["condition"]
    roc_live.confirm_pre_motion = old["confirm"]
    roc_live.prepare_non_grasp_insertion_book = old["prepare_book"]
    roc_live.record_manual_success = old["record"]


def run_live_trial(
    *, condition: str, row: dict[str, Any],
    severity_config: dict[str, Any] | None, max_attempts: int,
) -> int:
    """Run one guarded live trial.  Never called by dry-run commands."""
    if not sys.stdin.isatty():
        raise RuntimeError("live storage ROC requires an interactive terminal")
    dependencies = preflight_live_dependencies(condition)
    trial_id = str(row["trial_id"])
    try:
        _confirm_experiment_start(row=row, condition=condition)
    except QuitRequested:
        _print_safe_interruption(row, attempt_started=False)
        return 130

    attempt_id = next_attempt_id(condition, trial_id)
    root = condition_paths(condition)["captures"] / f"trial_{trial_id}" / attempt_id
    root.mkdir(parents=True, exist_ok=False)
    metadata_path = root / "trial_metadata.json"
    hand_worker = None
    xarm7 = None
    node = None
    camera_session = None
    motion_authorized = False
    bridge_modules = None
    bridge_state = None
    metadata: dict[str, Any] = {
        **row,
        "attempt_id": attempt_id,
        "condition": condition,
        "started_at": now_iso(),
        "attempt_directory": str(root),
        "metadata_path": str(metadata_path),
        "robot_motion_executed": False,
        "sam3_inference_executed": False,
        "auto_grasp_safety_interlock_available": (
            dependencies.auto_grasp_safety_interlock is not None
        ),
    }
    write_json_atomic(metadata_path, metadata)
    try:
        camera_session = dependencies.RealSensePersistentSession(
            width=1280, height=720, fps=6
        )
        hand_worker = dependencies.DynamixelWorkerClient()
        dependencies.rclpy.init()
        node = dependencies.rclpy.create_node("storage_roc_experiment_node")
        xarm7 = dependencies.XArm7(node=node, host=dependencies.xarm_host)

        ret = xarm7.moveJ_to_capture_right_strage(asynchronous=False)
        if ret != 0:
            raise RuntimeError(f"capture pose move failed: ret={ret}")
        ret = xarm7.moveL_z_offset(
            z_offset=dependencies.storage_capture_z_offset_mm,
            asynchronous=False,
        )
        if ret != 0:
            raise RuntimeError(f"capture Z offset failed: ret={ret}")
        if condition == "with_held_book":
            metadata["gripper_preparation"] = _open_wait_and_grasp(
                hand_worker=hand_worker,
                row=row,
                safety_interlock=dependencies.auto_grasp_safety_interlock,
            )
            write_json_atomic(metadata_path, metadata)
            time.sleep(dependencies.settle_after_grasp_sec)

        camera_session.start()
        manifests: list[Path] = []
        gt_candidates: list[Any] | None = None
        manifest1, pose1 = _save_capture(
            camera_session=camera_session, xarm7=xarm7,
            view_id="view1", directory=root / "view1" / "capture",
        )
        manifests.append(manifest1)

        if condition == "with_held_book":
            ret = xarm7.moveL_y_offset(
                dependencies.second_capture_dy_mm,
                velocity=dependencies.capture_shift_velocity_mm_s,
                acceleration=dependencies.capture_shift_acceleration_mm_s2,
                asynchronous=True,
            )
            if ret != 0:
                raise RuntimeError(f"view2 move failed: ret={ret}")
            dependencies.wait_xarm_motion_done(xarm7)
            time.sleep(dependencies.settle_after_move_sec)
            manifest2, _pose2 = _save_capture(
                camera_session=camera_session, xarm7=xarm7,
                view_id="view2", directory=root / "view2" / "capture",
            )
            manifests.append(manifest2)
            gt_candidates = _evaluate_gt_candidates(
                manifests,
                root / "gt_preselection",
                condition=condition,
                book_width_mm=float(row["book_width_mm"]),
            )
            if initial_with_views_require_view3(gt_candidates):
                current = np.asarray(xarm7.get_tcp_pose(is_radian=True), float).reshape(6)
                third_target_y = (
                    float(pose1[1]) - dependencies.second_capture_dy_mm
                )
                dy = third_target_y - float(current[1])
                ret = xarm7.moveL_y_offset(
                    dy,
                    velocity=dependencies.third_capture_velocity_mm_s,
                    acceleration=dependencies.third_capture_acceleration_mm_s2,
                    asynchronous=True,
                )
                if ret != 0:
                    raise RuntimeError(f"view3 move failed: ret={ret}")
                dependencies.wait_xarm_motion_done(xarm7)
                time.sleep(dependencies.settle_after_move_sec)
                manifest3, _pose3 = _save_capture(
                    camera_session=camera_session, xarm7=xarm7,
                    view_id="view3", directory=root / "view3" / "capture",
                )
                manifests.append(manifest3)
                gt_candidates.extend(
                    _evaluate_gt_candidates(
                        [manifest3],
                        root / "gt_preselection_view3",
                        condition=condition,
                        book_width_mm=float(row["book_width_mm"]),
                        capture_index_start=3,
                    )
                )

        processed, artificial_candidate = process_trial(
            condition=condition,
            row=row,
            manifest_paths=manifests,
            attempt_dir=root / "processed",
            max_attempts=max_attempts,
            severity_config=severity_config,
            precomputed_gt_candidates=gt_candidates,
        )
        metadata.update(processed)
        metadata["attempt_id"] = attempt_id
        metadata["metadata_path"] = str(metadata_path)
        metadata["attempt_directory"] = str(root)
        write_json_atomic(metadata_path, metadata)

        if processed["status"] == "held":
            metadata["status"] = "held"
            record_attempt(condition, metadata)
            return 2
        if not processed["geometry_succeeded"]:
            metadata["status"] = "failure"
            metadata["reason"] = processed["reason"]
            record_attempt(condition, metadata)
            return 2
        assert artificial_candidate is not None

        (root / "motion").mkdir(parents=True, exist_ok=False)
        bridge_modules, bridge_state = _patch_motion_bridge(
            condition=condition,
            candidate=artificial_candidate,
            metadata=metadata,
            metadata_path=metadata_path,
            trial_id=trial_id,
            auto_grasp_safety_interlock=(
                dependencies.auto_grasp_safety_interlock
            ),
        )
        integration, _roc_live = bridge_modules
        integration.run_one_storage_cycle(
            hand_worker=hand_worker,
            xarm7=xarm7,
            cycle_index=int(trial_id),
            capture_cycle_root=root / "motion",
            camera_session=camera_session,
        )
        motion_authorized = bool(metadata.get("robot_motion_executed"))
        outcome = bridge_state["outcome"]
        if outcome["status"] not in {"success", "failure"}:
            raise RuntimeError("motion completed without a manual success/failure label")
        metadata["status"] = outcome["status"]
        metadata["reason"] = outcome["reason"]
        metadata["finished_at"] = now_iso()
        write_json_atomic(metadata_path, metadata)
        record_attempt(condition, metadata)
        return 0
    except QuitRequested as exc:
        metadata.update({
            "status": "interrupted",
            "reason": f"operator safe quit: {exc.where}",
            "finished_at": now_iso(),
        })
        write_json_atomic(metadata_path, metadata)
        record_attempt(condition, metadata)
        _print_safe_interruption(row, attempt_started=True)
        return 130
    except CandidateGenerationError as exc:
        metadata.update({
            "status": "held",
            "reason": f"assigned-bin artificial mask generation failed: {exc}",
            "finished_at": now_iso(),
        })
        write_json_atomic(metadata_path, metadata)
        record_attempt(condition, metadata)
        return 2
    except AnnotationHeld as exc:
        metadata.update({
            "status": "held",
            "reason": str(exc),
            "finished_at": now_iso(),
        })
        write_json_atomic(metadata_path, metadata)
        record_attempt(condition, metadata)
        return 2
    except BaseException as exc:
        motion_authorized = motion_authorized or bool(metadata.get("robot_motion_executed"))
        metadata.update({
            "status": "invalid",
            "reason": f"{type(exc).__name__}: {exc}",
            "finished_at": now_iso(),
        })
        write_json_atomic(metadata_path, metadata)
        record_attempt(condition, metadata)
        if motion_authorized:
            if hand_worker is not None:
                try:
                    hand_worker.emergency_stop_sp_lin()
                except Exception as stop_exc:
                    print(f"[DANGER] SP_LIN stop not verified: {stop_exc}")
            if xarm7 is not None:
                try:
                    xarm7.emergency_stop()
                except Exception as stop_exc:
                    print(f"[WARN] xArm emergency stop failed: {stop_exc}")
        raise
    finally:
        if bridge_modules is not None and bridge_state is not None:
            _restore_motion_bridge(bridge_modules, bridge_state)
        if camera_session is not None:
            try:
                camera_session.stop()
            except Exception as exc:
                print(f"[WARN] RealSense stop failed: {exc}")
        if hand_worker is not None:
            try:
                hand_worker.close()
            except Exception as exc:
                print(f"[WARN] Dynamixel worker close failed: {exc}")
        if xarm7 is not None:
            try:
                xarm7.disconnect()
            except Exception as exc:
                print(f"[WARN] xArm disconnect failed: {exc}")
        if node is not None:
            node.destroy_node()
        try:
            if dependencies.rclpy.ok():
                dependencies.rclpy.shutdown()
        except Exception:
            pass

