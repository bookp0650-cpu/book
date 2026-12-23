"""Append-only result/event records; the immutable plan is never rewritten."""
from __future__ import annotations

import csv
import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .plan import PLAN_PATH, RESULTS_ROOT, read_plan, validate_plan


TRIALS_PATH = RESULTS_ROOT / "trials.csv"
EVENTS_PATH = RESULTS_ROOT / "events.csv"
TRIAL_FIELDS = (
    "attempt_id", "trial_id", "pair_id", "scene_id", "book_id",
    "condition", "status", "result_status", "started_at", "completed_at",
    "selected_view", "captured_view_ids",
    "view3_captured", "method_e_executed", "method_e_false_positive",
    "method_e_ransac_excluded_indices", "iou_bin", "iou_actual",
    "error_type", "random_seed", "geometry_usable", "motion_executed",
    "success", "failure_reason", "layout_restore_confirmed",
    "layout_restore_evidence", "rgb_path", "depth_path", "gt_mask_path",
    "artificial_mask_path", "motion_log_path", "trial_directory", "metadata_path",
    "motion_state_json", "actual_motion_json", "artifact_paths_json",
    "code_hashes_json", "configuration_hashes_json", "outcome_source",
)
EVENT_FIELDS = (
    "event_id", "timestamp", "trial_id", "pair_id", "event_type",
    "message", "details_json",
)
TERMINAL_STATUSES = {"success", "failure"}
ATTEMPT_STATUSES = TERMINAL_STATUSES | {"technical_invalid", "interrupted"}
RESULT_STATUS_BY_STATUS = {
    "success": "valid",
    "failure": "valid",
    "technical_invalid": "technical_invalid",
    "interrupted": "interrupted",
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _append_row(path: Path, fields: tuple[str, ...], row: dict[str, Any]) -> None:
    unknown = set(row).difference(fields)
    if unknown:
        raise ValueError(f"unknown {path.name} fields: {sorted(unknown)}")
    with _locked(path):
        exists = path.is_file() and path.stat().st_size > 0
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
            if not exists:
                writer.writeheader()
            encoded = {
                field: (
                    json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list, tuple)) else
                    "" if value is None else value
                )
                for field, value in row.items()
            }
            writer.writerow(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def append_event(
    event_type: str,
    *,
    trial_id: str = "",
    pair_id: str = "",
    message: str = "",
    details: dict[str, Any] | None = None,
    path: Path = EVENTS_PATH,
) -> None:
    existing = read_rows(path)
    _append_row(path, EVENT_FIELDS, {
        "event_id": f"E{len(existing) + 1:06d}",
        "timestamp": now_iso(),
        "trial_id": trial_id,
        "pair_id": pair_id,
        "event_type": event_type,
        "message": message,
        "details_json": details or {},
    })


def _plan_row(trial_id: str) -> dict[str, str]:
    row = next((item for item in read_plan(PLAN_PATH) if item["trial_id"] == trial_id), None)
    if row is None:
        raise ValueError(f"trial is not present in immutable plan: {trial_id}")
    return row


def append_trial_result(
    result: dict[str, Any],
    *,
    path: Path = TRIALS_PATH,
) -> None:
    """Append one attempt after cross-checking fixed plan assignments."""
    validate_plan()
    result = dict(result)
    if "iou_bin" not in result and "target_iou_bin" in result:
        result["iou_bin"] = result["target_iou_bin"]
    if "iou_actual" not in result and "actual_iou" in result:
        result["iou_actual"] = result["actual_iou"]
    if "completed_at" not in result and "finished_at" in result:
        result["completed_at"] = result["finished_at"]
    trial_id = str(result["trial_id"])
    planned = _plan_row(trial_id)
    aliases = {
        "pair_id": "pair_id",
        "condition": "condition",
        "error_type": "error_type",
        "random_seed": "random_seed",
        "iou_bin": "target_iou_bin",
    }
    for result_field, plan_field in aliases.items():
        if str(result[result_field]) != planned[plan_field]:
            raise ValueError(
                f"result differs from immutable plan for {trial_id}: {result_field}"
            )
    for result_field, plan_field in {
        "scene_id": "shelf_layout_id",
        "book_id": "book_id",
    }.items():
        actual = str(result.get(result_field, planned[plan_field]))
        if actual != planned[plan_field]:
            raise ValueError(
                f"result differs from immutable plan for {trial_id}: {result_field}"
            )
    status = str(result["status"])
    if status not in ATTEMPT_STATUSES:
        raise ValueError(f"unknown trial attempt status: {status}")
    expected_result_status = RESULT_STATUS_BY_STATUS[status]
    if str(result.get("result_status", expected_result_status)) != expected_result_status:
        raise ValueError("result_status is inconsistent with status")
    if status in TERMINAL_STATUSES:
        actual = float(result["iou_actual"])
        low, high = float(planned["target_iou_min"]), float(planned["target_iou_max"])
        inclusive = planned["target_iou_max_inclusive"] == "true"
        if not (low <= actual <= high if inclusive else low <= actual < high):
            raise ValueError("terminal result IoU is outside the assigned bin")
        if planned["pair_order"] == "2":
            restored = str(result.get("layout_restore_confirmed", "")).lower()
            evidence = str(result.get("layout_restore_evidence", "")).strip()
            if restored != "true" or not evidence:
                raise ValueError(
                    "second pair member requires confirmed shelf-layout restoration evidence"
                )
    payload = {field: result.get(field, "") for field in TRIAL_FIELDS}
    payload["trial_id"] = trial_id
    payload["pair_id"] = planned["pair_id"]
    payload["scene_id"] = planned["shelf_layout_id"]
    payload["book_id"] = planned["book_id"]
    payload["condition"] = planned["condition"]
    payload["iou_bin"] = planned["target_iou_bin"]
    payload["error_type"] = planned["error_type"]
    payload["random_seed"] = planned["random_seed"]
    payload["result_status"] = expected_result_status
    payload["success"] = (
        "true" if status == "success" else "false" if status == "failure" else ""
    )
    # Duplicate detection and append share one lock; two resume processes can
    # never create two official terminal rows for the same trial.
    with _locked(path):
        rows = read_rows(path)
        attempts = [row for row in rows if row.get("trial_id") == trial_id]
        if any(row.get("status") in TERMINAL_STATUSES for row in attempts):
            raise RuntimeError(f"trial already has a terminal result: {trial_id}")
        payload["attempt_id"] = f"{trial_id}-A{len(attempts) + 1:02d}"
        exists = path.is_file() and path.stat().st_size > 0
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRIAL_FIELDS, extrasaction="raise")
            if not exists:
                writer.writeheader()
            writer.writerow({
                field: (
                    json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list, tuple)) else
                    "" if value is None else value
                )
                for field, value in payload.items()
            })
            handle.flush()
            os.fsync(handle.fileno())


def latest_results(path: Path = TRIALS_PATH) -> dict[str, dict[str, str]]:
    latest: dict[str, dict[str, str]] = {}
    for row in read_rows(path):
        latest[row["trial_id"]] = row
    return latest


def next_resumable_trial() -> dict[str, str] | None:
    """Return the first nonterminal plan row; interrupted/error attempts resume."""
    validate_plan()
    latest = latest_results()
    for row in read_plan():
        result = latest.get(row["trial_id"])
        if result is None or result.get("status") not in TERMINAL_STATUSES:
            return row
    return None


def status_summary() -> dict[str, Any]:
    report = validate_plan()
    results = read_rows(TRIALS_PATH)
    latest = latest_results()
    completed = sum(
        row.get("status") in TERMINAL_STATUSES for row in latest.values()
    )
    interrupted = sum(row.get("status") == "interrupted" for row in results)
    errors = sum(row.get("status") == "technical_invalid" for row in results)
    next_row = next_resumable_trial()
    return {
        "plan": report.as_dict(),
        "completed_trials": completed,
        "remaining_trials": 100 - completed,
        "attempt_count": len(results),
        "interrupted_attempt_count": interrupted,
        "technical_invalid_attempt_count": errors,
        "next_trial": None if next_row is None else next_row["trial_id"],
        "experiment_plan_mutated_by_results": False,
    }
