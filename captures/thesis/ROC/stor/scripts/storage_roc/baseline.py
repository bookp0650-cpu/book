"""Static contracts for current recognition and the 1011 motion baseline."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

from .plan import PROJECT_ROOT
from .motion_1011_verified import (
    STATUS_SOURCE_IMPLEMENTED,
    STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
    comparison_report,
    verify_evidence_integrity,
)


ENTRYPOINT = PROJECT_ROOT / "Strage_by_Detection1006.py"
STORAGE_SAM3 = (
    PROJECT_ROOT / "detection" / "pro_handbook" / "sam_py_demo" / "Storage_SAM3.py"
)
STORAGE_PLANNER = PROJECT_ROOT / "storage" / "planner.py"
STORAGE_MOTION = PROJECT_ROOT / "storage" / "motion.py"
XARM_SOURCE = PROJECT_ROOT / "xarm7" / "control" / "xarm7.py"
DXL_CLIENT_SOURCE = (
    PROJECT_ROOT / "Dynamixel_win_pro_hand_book" / "dynamixel_worker_client.py"
)
HISTORICAL_STORAGE_ROOT = PROJECT_ROOT / "captures" / "strage"

CURRENT_RECOGNITION_ENTRYPOINT_MARKERS = (
    "moveJ_to_capture_right_strage",
    "STORAGE_CAPTURE_Z_OFFSET_MM",
    "SECOND_CAPTURE_DY_MM",
    "run_capture_and_pca_depth_space",
    "evaluate_storage_capture_candidate",
    "select_best_storage_capture",
    "3rd target is symmetric about 1st capture",
)
CURRENT_RECOGNITION_SAM3_MARKERS = (
    "detect_held_book_method_e",
    "HeldBookDetectionConfig",
    "held_book_application_policy",
    "held_book_use_limited_to_ransac_exclusion",
    "selected_space_mask_override",
    "run_from_rgbd",
)
CURRENT_RECOGNITION_PLANNER_MARKERS = (
    "def evaluate_storage_capture_candidate",
    "def select_best_storage_capture",
    "larger physical bottleneck",
    "deterministic first-capture tie-break",
)

MOTION_1011_ENTRYPOINT_MARKERS = (
    "reset_then_retract_during_final_push",
    "execute_storage_final_push_with_z_lowering",
    "open_for_storage_release",
    "move_storage_post_release",
    "moveJ_to_capture_right(asynchronous=False)",
    "sp_lin_task_status",
    "linear_retracted",
)
MOTION_1011_MODULE_MARKERS = (
    "def reset_then_retract_during_final_push",
    "def move_storage_post_release",
    "contract_sp_lin_2_start",
)


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _class_methods(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


def verify_live_api_contract() -> dict[str, Any]:
    """AST-only API check; importing these classes would initialize dependencies."""
    required_xarm = {
        "moveJ_to_capture_right_strage", "moveL_z_offset", "moveL_y_offset",
        "get_tcp_pose", "_moveL", "moveL_relative",
        "moveJ_to_capture_right", "get_state", "disconnect",
    }
    required_dxl = {
        "expand_sp_lin", "expand_sp_lin_right_tilted", "rotate_spacer",
        "reset_rot", "contract_sp_lin_2", "sp_lin_task_status", "ping_all",
        "close",
    }
    xarm = _class_methods(XARM_SOURCE, "XArm7")
    dxl = _class_methods(DXL_CLIENT_SOURCE, "DynamixelWorkerClient")
    missing = {
        "XArm7": sorted(required_xarm - xarm),
        "DynamixelWorkerClient": sorted(required_dxl - dxl),
    }
    return {
        "ok": not any(missing.values()),
        "hardware_imported": False,
        "required": {
            "XArm7": sorted(required_xarm),
            "DynamixelWorkerClient": sorted(required_dxl),
        },
        "missing": missing,
        "source_paths": [str(XARM_SOURCE), str(DXL_CLIENT_SOURCE)],
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _missing(text: str, markers: tuple[str, ...], prefix: str) -> list[str]:
    return [f"{prefix}:{marker}" for marker in markers if marker not in text]


def verify_current_recognition_contract() -> dict[str, Any]:
    """Verify the current worktree recognition API; no 1011 comparison is made."""
    entrypoint_text = ENTRYPOINT.read_text(encoding="utf-8")
    sam3_text = STORAGE_SAM3.read_text(encoding="utf-8")
    planner_text = STORAGE_PLANNER.read_text(encoding="utf-8")
    missing = _missing(
        entrypoint_text, CURRENT_RECOGNITION_ENTRYPOINT_MARKERS, "entrypoint"
    )
    missing += _missing(sam3_text, CURRENT_RECOGNITION_SAM3_MARKERS, "Storage_SAM3")
    missing += _missing(planner_text, CURRENT_RECOGNITION_PLANNER_MARKERS, "planner")
    if "run_one_storage_cycle" not in _function_names(ENTRYPOINT):
        missing.append("entrypoint:def run_one_storage_cycle")
    return {
        "ok": not missing,
        "baseline": "current_worktree_storage_recognition",
        "compared_with_1011": False,
        "missing_markers": missing,
        "source_paths": {
            "entrypoint": str(ENTRYPOINT),
            "recognition": str(STORAGE_SAM3),
            "planner": str(STORAGE_PLANNER),
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in (ENTRYPOINT, STORAGE_SAM3, STORAGE_PLANNER)
        },
        "flow": {
            "views": "view1, view2, then symmetric view3 only when both unusable",
            "method_e": "current detect_held_book_method_e path",
            "selection": "current physical candidate evaluation and stable ranking",
            "target_geometry": "current Storage_SAM3 depth/RANSAC target calculation",
        },
    }


def verify_1011_motion_contract() -> dict[str, Any]:
    """Verify fixed 10/11 evidence and report the deliberately partial adapter."""
    comparison = comparison_report()
    integrity = verify_evidence_integrity()
    terminal_logs = sorted(
        HISTORICAL_STORAGE_ROOT.glob("*20261011*/terminal_log.txt")
    )
    terminal_texts = [path.read_text(encoding="utf-8", errors="replace") for path in terminal_logs]
    motion_logs = sorted(
        HISTORICAL_STORAGE_ROOT.glob("*20261011*/storage_0911_motion_log.json")
    )
    log_counts = {
        "terminal_logs": len(terminal_logs),
        "motion_logs": len(motion_logs),
        "completed_cycles": sum("STORAGE CYCLE 1 COMPLETED" in text for text in terminal_texts),
        "gripper_release_confirmed": sum(
            "[STORAGE RELEASE] gripper released" in text for text in terminal_texts
        ),
        "post_release_retreat_confirmed": sum(
            "move_storage_post_release ret" in text for text in terminal_texts
        ),
        "sp_lin_back_target_4003": sum(
            "[SP_LIN BACK] start: target=4003" in text for text in terminal_texts
        ),
        "sp_lin_back_completed": sum(
            "[SP_LIN BACK] done" in text for text in terminal_texts
        ),
        "final_push_ret_0": sum(
            "[0911 FINAL PUSH] MoveL ret = 0" in text for text in terminal_texts
        ),
        "view3_arrivals": sum(
            "arrived at 3rd capture position" in text for text in terminal_texts
        ),
        "sp_rot_reset_468_completed": sum(
            "current=460, target=468" in text for text in terminal_texts
        ),
    }
    source_markers_ok = bool(integrity["ok"])
    unconfirmed = [
        "successful 14:10 intermediate insertion",
        "SP_ROT reset through the current worker using runtime YAML values",
        "successful final push",
        "book release and post-release retreat",
    ]
    live_success_steps = [
        item["number"] for item in comparison["steps"]
        if item["status"] == STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS
    ]
    source_implemented_steps = [
        item["number"] for item in comparison["steps"]
        if item["status"] in {
            STATUS_SOURCE_IMPLEMENTED,
            STATUS_SOURCE_IMPLEMENTED_LIVE_SUCCESS,
        }
    ]
    return {
        "source_markers_ok": source_markers_ok,
        "live_ready": False,
        "live_ready_meaning": (
            "historical/source evidence alone is not live approval; current-invocation "
            "operator and device checks are required by live.run"
        ),
        "historical_log_gaps_are_fixed_live_blockers": False,
        "baseline": "fixed_2026_10_11_history_and_saved_live_logs",
        "missing_markers": [] if source_markers_ok else ["1011 evidence integrity mismatch"],
        "evidence_integrity": integrity,
        "recoverable_identity": (
            "the 2026-10-11 terminal logs name Strage_by_Detection1006.py and "
            "their traceback line numbers match the recovered 6Hxx.py history snapshot"
        ),
        "history_limit": (
            "the exact orchestration and storage/motion local-history snapshots are "
            "recoverable, but same-day edits produced multiple spacer-deployment variants; "
            "the 10/12 config snapshot is corroborative rather than byte-identical 10/11 proof"
        ),
        "historical_log_evidence": {
            "root": str(HISTORICAL_STORAGE_ROOT),
            "counts": log_counts,
            "confirmed": [
                "view1/view2 commands and one conditional view3 arrival",
                "eight non-Roll approach and +50 mm reach-forward command sequences",
                "one SP_ROT reset targeted 468 and completed at 460",
                "one SP_LIN BACK command targeted 4003 and completed at 4005",
            ],
            "not_confirmed": [
                "successful final push",
                "book release",
                "post-release retreat",
                "a completed end-to-end storage cycle",
            ],
            "representative_failure": (
                "cycle_0001_20261011_135504_1791694504577305041: "
                "final push ret=1 and actual X movement=0.000 mm"
            ),
        },
        "comparison": comparison,
        "source_implemented_step_numbers": source_implemented_steps,
        "live_success_confirmed_step_numbers": live_success_steps,
        "unconfirmed_live_motion": unconfirmed,
        "safety_blockers": [
            "source-parity primitives do not authorize a live motion chain",
            (
                "current SP_ROT zero/threshold must be loaded from YAML and its "
                "mechanical zero/safe range confirmed at runtime; historical "
                "468/20 difference is diagnostic only"
            ),
            "stages 5 and 9 failed in saved runs; stage 10 has no execution record",
            "RealSense, ROS, xArm, Dynamixel, and live SAM3 were not exercised",
        ],
    }


def verify_source_contract() -> dict[str, Any]:
    """Compatibility report used by the CLI and older offline tests."""
    recognition = verify_current_recognition_contract()
    motion = verify_1011_motion_contract()
    live_api = verify_live_api_contract()
    return {
        "ok": recognition["ok"] and motion["source_markers_ok"] and live_api["ok"],
        "recognition": recognition,
        "motion_1011": motion,
        "live_api": live_api,
        "recognition_1011_match_required": False,
        "live_ready": bool(recognition["ok"] and motion["live_ready"]),
        "missing_markers": recognition["missing_markers"] + motion["missing_markers"],
    }
