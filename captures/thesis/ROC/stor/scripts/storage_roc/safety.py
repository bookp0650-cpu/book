"""Static and runtime safety gates for staged storage ROC runs.

This module never imports ROS, xArm, RealSense, SAM3, or Dynamixel modules.
Past 2026-10-11 execution evidence is deliberately informational; live
permission is based on the current configuration, explicit checks made during
the invocation, and current device state.  Legacy JSON records are retained as
diagnostic inputs only and never authorize motion.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .plan import PROJECT_ROOT, RESULTS_ROOT


DXL_CONFIG_PATH = (
    PROJECT_ROOT / "Dynamixel_win_pro_hand_book" / "config" / "Dynamixel_config.yaml"
)
READINESS_PATH = RESULTS_ROOT / "hardware_readiness.json"
SP_ROT_CALIBRATION_PATH = RESULTS_ROOT / "calibration" / "sp_rot_calibration.json"
HISTORICAL_SP_ROT = {"zero": 468, "threshold": 20}

READINESS_FIELDS = {
    "capture": (
        "emergency_stop_verified",
        "workspace_clear",
        "capture_path_clear",
    ),
    "motion": (
        "emergency_stop_verified",
        "workspace_clear",
        "shelf_interference_checked",
        "retreat_path_clear",
        "spacer_state_known_safe",
        "hand_book_fit_verified",
        "book_spacer_fit_verified",
    ),
    "run": (
        "emergency_stop_verified",
        "workspace_clear",
        "capture_path_clear",
        "shelf_interference_checked",
        "retreat_path_clear",
        "spacer_state_known_safe",
        "hand_book_fit_verified",
        "book_spacer_fit_verified",
    ),
}

RUNTIME_OPERATOR_FIELDS = {
    "capture": (
        ("emergency_stop_verified", "emergency stop is connected, reachable, and verified"),
        ("workspace_clear", "robot workspace is clear"),
        ("capture_path_clear", "all capture-view paths are clear"),
    ),
    "motion": (
        ("emergency_stop_verified", "emergency stop is connected, reachable, and verified"),
        ("workspace_clear", "robot workspace is clear"),
        ("shelf_interference_checked", "shelf interference has been checked"),
        ("retreat_path_clear", "post-release retreat path is clear"),
        ("spacer_state_known_safe", "current spacer state is known and safe"),
        ("hand_book_fit_verified", "hand and book fit has been verified"),
        (
            "sp_rot_mechanical_zero_verified",
            "configured SP_ROT zero matches the physical mechanical zero",
        ),
        (
            "sp_rot_safe_range_verified",
            "the complete SP_ROT range needed by this experiment is mechanically safe",
        ),
    ),
    "run": (
        ("emergency_stop_verified", "emergency stop is connected, reachable, and verified"),
        ("workspace_clear", "robot workspace is clear"),
        ("capture_path_clear", "all capture-view paths are clear"),
        ("shelf_interference_checked", "shelf interference has been checked"),
        ("retreat_path_clear", "post-release retreat path is clear"),
        ("spacer_state_known_safe", "current spacer state is known and safe"),
        ("hand_book_fit_verified", "hand and book fit has been verified"),
        (
            "sp_rot_mechanical_zero_verified",
            "configured SP_ROT zero matches the physical mechanical zero",
        ),
        (
            "sp_rot_safe_range_verified",
            "the complete SP_ROT range needed by this experiment is mechanically safe",
        ),
    ),
}


class SafetyGateError(RuntimeError):
    """A present-state safety or calibration gate is not satisfied."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sp_rot_config(path: Path = DXL_CONFIG_PATH) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    zero_match = re.search(r"(?ms)^\s*spacer_rot:\s*\n\s*zero:\s*(-?\d+)", text)
    threshold_match = re.search(r"(?m)^\s*spacer_rot_pos:\s*(\d+)", text)
    if zero_match is None or threshold_match is None:
        raise SafetyGateError("cannot read current SP_ROT zero/threshold")
    return {
        "zero": int(zero_match.group(1)),
        "threshold": int(threshold_match.group(1)),
        "config_path": str(path),
        "config_sha256": sha256_file(path),
    }


def confirm_runtime_safety(
    *,
    mode: str,
    hardware_confirmed: bool,
    sp_rot_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record the invocation-local ``--confirm-hardware`` declaration.

    Nothing is written to disk and no JSON file can satisfy this gate.  The
    declaration covers only conditions the operator must check before launch.
    Device connectivity, emergency-stop/controller state, and errors are
    checked separately from live clients and cannot be overridden here.
    """
    if mode not in RUNTIME_OPERATOR_FIELDS:
        raise ValueError(f"unknown runtime safety mode: {mode}")
    if hardware_confirmed is not True:
        raise SafetyGateError(
            f"{mode} requires explicit --confirm-hardware; motion is blocked"
        )
    current = dict(sp_rot_config or current_sp_rot_config())
    confirmations = {
        field: {
            "confirmed": True,
            "description": description,
            "source": "--confirm-hardware_operator_declaration",
        }
        for field, description in RUNTIME_OPERATOR_FIELDS[mode]
    }
    return {
        "mode": mode,
        "checked_at": datetime.now().astimezone().isoformat(),
        "source": "noninteractive_confirm_hardware_declaration",
        "json_authorization_used": False,
        "interactive_input_used": False,
        "device_checks_still_required": True,
        "sp_rot_config": current,
        "confirmations": confirmations,
    }


def assert_sp_rot_config_unchanged(
    expected: dict[str, Any],
    *,
    path: Path = DXL_CONFIG_PATH,
) -> dict[str, Any]:
    """Re-read the YAML and stop if the worker/runtime configuration drifted."""
    current = current_sp_rot_config(path)
    mismatches = {
        key: {"expected": expected.get(key), "actual": current.get(key)}
        for key in ("zero", "threshold", "config_sha256")
        if expected.get(key) != current.get(key)
    }
    if mismatches:
        raise SafetyGateError(
            f"SP_ROT configuration changed after safety confirmation: {mismatches}"
        )
    return current


def confirm_sp_rot_command_range(
    *,
    angle_deg: float,
    hardware_confirmed: bool,
    sp_rot_config: dict[str, Any],
) -> dict[str, Any]:
    """Validate and record the derived angle without an interactive prompt."""
    if hardware_confirmed is not True:
        raise SafetyGateError(
            "SP_ROT command range requires explicit --confirm-hardware; motion is blocked"
        )
    angle = float(angle_deg)
    if not math.isfinite(angle):
        raise SafetyGateError(f"SP_ROT command angle is not finite: {angle_deg!r}")
    return {
        "confirmed": True,
        "source": "--confirm-hardware_operator_declaration",
        "interactive_input_used": False,
        "angle_deg": angle,
        "sp_rot_zero": int(sp_rot_config["zero"]),
        "sp_rot_threshold": int(sp_rot_config["threshold"]),
        "config_sha256": str(sp_rot_config["config_sha256"]),
    }


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SafetyGateError(f"{label} record is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyGateError(f"invalid {label} record: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SafetyGateError(f"{label} record must be a JSON object: {path}")
    return value


def validate_readiness(
    path: Path = READINESS_PATH,
    *,
    mode: str,
) -> dict[str, Any]:
    if mode not in READINESS_FIELDS:
        raise ValueError(f"unknown readiness mode: {mode}")
    value = _read_json(path, "hardware readiness")
    missing: list[str] = []
    for field in READINESS_FIELDS[mode]:
        entry = value.get(field)
        if not isinstance(entry, dict):
            missing.append(field)
            continue
        if entry.get("confirmed") is not True:
            missing.append(field)
            continue
        if not str(entry.get("evidence", "")).strip():
            missing.append(field)
    if not str(value.get("operator", "")).strip():
        missing.append("operator")
    if not str(value.get("checked_at", "")).strip():
        missing.append("checked_at")
    if missing:
        raise SafetyGateError(
            f"current {mode} readiness is incomplete: {sorted(set(missing))}"
        )
    return value


def validate_sp_rot_calibration(
    path: Path = SP_ROT_CALIBRATION_PATH,
    *,
    config_path: Path = DXL_CONFIG_PATH,
) -> dict[str, Any]:
    """Validate an evidence record mapping 1011 coordinates to this mechanism.

    The record does not alter the Dynamixel YAML.  It must explicitly state
    that the historical 468/20 reference and the current zero/threshold have
    been physically compared, and it is invalidated by any YAML change.
    """
    value = _read_json(path, "SP_ROT calibration")
    current = current_sp_rot_config(config_path)
    errors: list[str] = []
    if value.get("mapping_verified") is not True:
        errors.append("mapping_verified")
    if value.get("approved_for_motion") is not True:
        errors.append("approved_for_motion")
    if value.get("historical_1011") != HISTORICAL_SP_ROT:
        errors.append("historical_1011")
    runtime = value.get("runtime", {})
    if not isinstance(runtime, dict):
        runtime = {}
    if runtime.get("zero") != current["zero"]:
        errors.append("runtime.zero")
    if runtime.get("threshold") != current["threshold"]:
        errors.append("runtime.threshold")
    if value.get("dxl_config_sha256") != current["config_sha256"]:
        errors.append("dxl_config_sha256")
    for field in (
        "calibration_id", "checked_at", "operator", "method",
        "physical_evidence", "safe_position_min", "safe_position_max",
    ):
        if value.get(field) in (None, ""):
            errors.append(field)
    try:
        low = int(value.get("safe_position_min"))
        high = int(value.get("safe_position_max"))
        zero = int(current["zero"])
        if not low <= zero <= high:
            errors.append("runtime.zero_outside_safe_range")
    except (TypeError, ValueError):
        errors.append("safe_position_range")
    if errors:
        raise SafetyGateError(
            "SP_ROT calibration does not authorize motion: "
            + ", ".join(sorted(set(errors)))
        )
    return {**value, "current_config": current}


def readiness_diagnostics(
    *,
    readiness_path: Path = READINESS_PATH,
    calibration_path: Path = SP_ROT_CALIBRATION_PATH,
    modes: Iterable[str] = ("capture", "motion", "run"),
) -> dict[str, Any]:
    current = current_sp_rot_config()
    report: dict[str, Any] = {
        "authorization_source": "current_invocation_runtime_checks",
        "json_file_required": False,
        "current_sp_rot": current,
        "historical_1011_sp_rot": HISTORICAL_SP_ROT,
        "historical_difference_is_execution_gate": False,
        "historical_values_match_current": (
            current["zero"] == HISTORICAL_SP_ROT["zero"]
            and current["threshold"] == HISTORICAL_SP_ROT["threshold"]
        ),
        "readiness": {},
        "sp_rot_calibration": {
            "ok": False,
            "reason": "physical zero and safe range must be confirmed at runtime",
            "used_for_authorization": False,
        },
        "legacy_files": {
            "hardware_readiness": {
                "path": str(readiness_path),
                "exists": readiness_path.is_file(),
                "used_for_authorization": False,
            },
            "sp_rot_calibration": {
                "path": str(calibration_path),
                "exists": calibration_path.is_file(),
                "used_for_authorization": False,
            },
        },
    }
    for mode in modes:
        report["readiness"][mode] = {
            "ok": False,
            "reason": "pending current-invocation operator and device checks",
            "json_file_required": False,
            "pending_operator_fields": [
                field for field, _description in RUNTIME_OPERATOR_FIELDS[mode]
            ],
        }
    return report
