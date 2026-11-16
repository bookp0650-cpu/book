"""Stateful 14:10 motion-chain adapter with append-safe JSON evidence.

The historical source numbers insertion as stage 5 and spacer deployment as
stage 6, but the source call order is deployment before insertion.  This
module preserves that call order and never substitutes the 0911 sequence.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .motion_1011_verified import (
    MotionCommandFailure,
    Verified1011MotionPrimitives,
)


def _now() -> str:
    return datetime.now().astimezone().isoformat()


class MotionSequenceFailure(RuntimeError):
    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def execute_1011_motion_sequence(
    motion: Verified1011MotionPrimitives,
    *,
    reach_target_xyz_mm: list[float],
    classification: str,
    spacer_required: bool,
    spacer_command_angle_deg: float | None,
    right_arm_travel_y_mm: float | None,
    release_confirmation: Callable[[], bool],
    log_path: Path,
    prior_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the recovered source order, persisting after every boundary.

    Hand actuation is intentionally absent.  The caller must independently
    release the book and return ``True`` from ``release_confirmation`` before
    stage 10 can run.
    """
    report: dict[str, Any] = {
        "baseline": "2026-10-11T14:09:40+09:00/14:10:44+09:00",
        "started_at": _now(),
        "source_stage_numbers": [1, 2, 3, 4, 6, 5, 7, 8, 9, 10],
        "actual_call_order": [
            "view1", "view2", "conditional_view3",
            "approach", "spacer_deployment", "intermediate_insert",
            "sp_rot_reset_if_required", "sp_lin_retract_if_required",
            "final_push", "external_release_confirmation", "retreat",
        ],
        "hand_motion_executed": False,
        "steps": list(prior_steps or []),
        "status": "running",
    }
    _write_report(log_path, report)

    def record(name: str, value: Any, *, duration_sec: float | None = None) -> None:
        item = {"name": name, "recorded_at": _now(), "result": value}
        if duration_sec is not None:
            item["duration_sec"] = duration_sec
        report["steps"].append(item)
        _write_report(log_path, report)

    def invoke(name: str, operation: Callable[[], Any]) -> Any:
        started = time.monotonic()
        before = motion.controller_snapshot()
        try:
            value = operation()
            after = motion.controller_snapshot()
        except BaseException as exc:
            duration = time.monotonic() - started
            diagnostics = getattr(exc, "diagnostics", None)
            try:
                after = motion.controller_snapshot()
            except Exception as state_exc:
                after = {"state_read_error": f"{type(state_exc).__name__}: {state_exc}"}
            record(name, {
                "completed": False,
                "api_return": None if diagnostics is None else diagnostics.get("api_return"),
                "controller_error": (
                    None if diagnostics is None
                    else diagnostics.get("controller_error_after")
                ),
                "stop_reason": (
                    f"{type(exc).__name__}: {exc}" if diagnostics is None
                    else diagnostics.get("stop_reason", str(exc))
                ),
                "diagnostics": diagnostics or {},
                "before": before,
                "after": after,
            }, duration_sec=duration)
            raise
        mapping = value if isinstance(value, dict) else {}
        record(name, value, duration_sec=time.monotonic() - started)
        report["steps"][-1].update({
            "api_return": mapping.get("api_return", 0),
            "controller_error": after["error_code"],
            "target_position": (
                mapping.get("command_target_tcp_pose")
                or mapping.get("target_tcp_pose")
                or mapping.get("approach_target_tcp_pose")
                or mapping.get("target_position")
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
            "before": before,
            "after": after,
            "stop_reason": mapping.get(
                "stop_reason", "completed_and_post_state_normal"
            ),
        })
        _write_report(log_path, report)
        return value

    try:
        invoke(
            "stage_4_approach",
            lambda: motion.approach_target_without_roll(
                reach_target_xyz_mm=reach_target_xyz_mm),
        )
        deployment = invoke(
            "stage_6_spacer_deployment",
            lambda: motion.deploy_spacer_1011(
                classification=classification,
                spacer_required=spacer_required,
                spacer_command_angle_deg=spacer_command_angle_deg,
                right_arm_travel_y_mm=right_arm_travel_y_mm,
            ),
        )
        # Replace the dataclass object persisted by invoke with its stable data.
        report["steps"][-1]["result"] = deployment.__dict__
        _write_report(log_path, report)
        invoke(
            "stage_5_intermediate_insert",
            lambda: motion.intermediate_insert_1011(
                classification=classification,
                deployment=deployment,
            ),
        )
        if spacer_required:
            invoke("stage_7_sp_rot_reset", motion.reset_sp_rot_1011)
            invoke(
                "stage_8_sp_lin_absolute_4003",
                motion.retract_sp_lin_absolute_4003,
            )
        else:
            record("stage_7_sp_rot_reset", {"skipped": "spacer_not_required"})
            record("stage_8_sp_lin_absolute_4003", {"skipped": "spacer_not_required"})
        invoke(
            "stage_9_final_push",
            lambda: motion.final_push_1011(spacer_required=spacer_required),
        )
        released = release_confirmation() is True
        record("external_release_confirmation", {"confirmed": released})
        if not released:
            raise RuntimeError("external book release was not confirmed")
        invoke(
            "stage_10_post_release_retreat",
            lambda: motion.post_release_retreat_1011(release_confirmed=True),
        )
    except BaseException as exc:
        if isinstance(exc, MotionCommandFailure):
            record("failed_command_diagnostics", exc.diagnostics)
        report["status"] = "failed"
        report["failed_at"] = _now()
        report["failure_type"] = type(exc).__name__
        report["failure_reason"] = str(exc)
        _write_report(log_path, report)
        raise MotionSequenceFailure(str(exc), report) from exc

    report["status"] = "completed"
    report["completed_at"] = _now()
    _write_report(log_path, report)
    return report
