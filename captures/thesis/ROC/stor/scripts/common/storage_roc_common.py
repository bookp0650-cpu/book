#!/usr/bin/env python3
"""Shared, hardware-free state management for the storage ROC experiments.

The two conditions intentionally use separate result roots.  This module has
no RealSense, ROS, xArm, Dynamixel, SAM3 model, or motion imports.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[6]
STORAGE_ROC_ROOT = PROJECT_ROOT / "captures" / "thesis" / "ROC" / "stor"
BOOK_MASTER_PATH = PROJECT_ROOT / "master_json" / "master_20260216.json"
BOOK_COUNT = 20
TRIALS_PER_BOOK = 5

CONDITIONS = {
    "with_held_book": "w_HeldBook",
    "without_held_book": "w-o_HeldBook",
}
ERROR_TYPES = (
    "expansion",
    "shrink",
    "partial_holes",
    "local_region_addition",
)
IOU_BINS = (
    (1, 0.30, 0.45, False),
    (2, 0.45, 0.60, False),
    (3, 0.60, 0.75, False),
    (4, 0.75, 0.90, False),
    (5, 0.90, 1.00, True),
)

PLAN_FIELDS = [
    "trial_id", "scene_id", "condition", "target_iou_bin",
    "target_iou_min", "target_iou_max", "target_iou_max_inclusive",
    "error_type", "random_seed", "status", "completed", "success",
    "valid_attempt_id", "attempt_count", "updated_at",
    "book_index", "book_name", "ISBN_number", "bookshelf_ID",
    "book_width_mm", "book_master_path", "book_master_sha256",
]
ATTEMPT_FIELDS = [
    "attempt_id", "trial_id", "scene_id", "condition", "status",
    "valid_for_roc", "success", "reason", "target_iou_bin", "actual_iou",
    "error_type", "random_seed", "selected_view", "selected_space_id",
    "view3_added", "view3_reason", "geometry_succeeded",
    "robot_motion_executed", "attempt_directory", "metadata_path",
    "started_at", "finished_at", "book_index", "book_name",
    "ISBN_number", "bookshelf_ID", "book_width_mm", "book_master_path",
    "book_master_sha256", "storage_space_physical_width_mm",
    "storage_space_bottleneck_width_mm", "clearance_mm", "spacer_plan",
]
TRIAL_FIELDS = [
    "trial_id", "scene_id", "condition", "attempt_id", "actual_iou",
    "target_iou_bin", "error_type", "random_seed", "success",
    "failure_reason", "selected_view", "selected_space_id",
    "robot_motion_executed", "attempt_directory", "metadata_path",
    "finished_at", "book_index", "book_name", "ISBN_number",
    "bookshelf_ID", "book_width_mm", "book_master_path",
    "book_master_sha256", "storage_space_physical_width_mm",
    "storage_space_bottleneck_width_mm", "clearance_mm", "spacer_plan",
]
INVALIDATED_TRIAL_FIELDS = TRIAL_FIELDS + ["invalidated_at", "invalidation_reason"]


def now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Tokyo")).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass(frozen=True)
class BookRecord:
    book_index: int
    book_name: str
    ISBN_number: str
    bookshelf_ID: str
    book_width_mm: float
    book_master_path: str
    book_master_sha256: str

    def as_plan_fields(self) -> dict[str, Any]:
        return {
            "book_index": self.book_index,
            "book_name": self.book_name,
            "ISBN_number": self.ISBN_number,
            "bookshelf_ID": self.bookshelf_ID,
            "book_width_mm": self.book_width_mm,
            "book_master_path": self.book_master_path,
            "book_master_sha256": self.book_master_sha256,
        }


def load_book_master(path: Path = BOOK_MASTER_PATH) -> list[BookRecord]:
    """Load and strictly validate the ordered 20-book experiment master."""
    resolved = path.resolve()
    try:
        raw = resolved.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"book master is missing: {resolved}") from None
    digest = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid book master JSON: {resolved}: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != BOOK_COUNT:
        raise ValueError(
            f"book master must contain exactly {BOOK_COUNT} objects: "
            f"got {len(payload) if isinstance(payload, list) else type(payload).__name__}"
        )
    required = {"book_name", "ISBN_number", "bookshelf_ID", "book_width"}
    books: list[BookRecord] = []
    seen_isbn: set[str] = set()
    for zero_index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"book master item {zero_index + 1} is not an object")
        missing = sorted(required - set(item))
        if missing:
            raise ValueError(
                f"book master item {zero_index + 1} missing keys: {missing}"
            )
        isbn = str(item["ISBN_number"]).strip()
        if not isbn:
            raise ValueError(f"book master item {zero_index + 1} has empty ISBN")
        if isbn in seen_isbn:
            raise ValueError(f"duplicate ISBN in book master: {isbn}")
        seen_isbn.add(isbn)
        try:
            width = float(item["book_width"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"book master item {zero_index + 1} has nonnumeric book_width: "
                f"{item['book_width']!r}"
            ) from exc
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError(
                f"book master item {zero_index + 1} has invalid book_width: {width}"
            )
        name = str(item["book_name"]).strip()
        shelf = str(item["bookshelf_ID"]).strip()
        if not name or not shelf:
            raise ValueError(
                f"book master item {zero_index + 1} has an empty required value"
            )
        books.append(BookRecord(
            book_index=zero_index + 1,
            book_name=name,
            ISBN_number=isbn,
            bookshelf_ID=shelf,
            book_width_mm=width,
            book_master_path=str(resolved),
            book_master_sha256=digest,
        ))
    return books


def book_for_trial(
    trial_number: int, books: list[BookRecord] | None = None,
) -> BookRecord:
    trial = int(trial_number)
    if not 1 <= trial <= BOOK_COUNT * TRIALS_PER_BOOK:
        raise ValueError(f"trial number must be within 1..100: {trial}")
    records = load_book_master() if books is None else books
    if len(records) != BOOK_COUNT:
        raise ValueError(f"expected {BOOK_COUNT} validated books, got {len(records)}")
    return records[(trial - 1) // TRIALS_PER_BOOK]


def validate_trial_book_fields(row: dict[str, Any]) -> BookRecord:
    """Verify plan/master identity before any live hardware import or setup."""
    trial = int(row["trial_id"])
    book = book_for_trial(trial)
    expected = book.as_plan_fields()
    for key, value in expected.items():
        actual = row.get(key)
        if key == "book_width_mm":
            try:
                matches = math.isclose(float(actual), float(value), abs_tol=1e-12)
            except (TypeError, ValueError):
                matches = False
        elif key == "book_index":
            try:
                matches = int(actual) == int(value)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = str(actual) == str(value)
        if not matches:
            raise RuntimeError(
                f"trial {trial:03d} book/master mismatch for {key}: "
                f"plan={actual!r}, master={value!r}"
            )
    return book


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_atomic(
    path: Path, rows: Iterable[dict[str, Any]], fields: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for source in rows:
            row = dict(source)
            for key, value in row.items():
                if isinstance(value, (dict, list, tuple)):
                    row[key] = json.dumps(json_safe(value), ensure_ascii=False)
                elif value is None:
                    row[key] = ""
            writer.writerow(row)
    temporary.replace(path)


def condition_paths(condition: str) -> dict[str, Path]:
    try:
        directory_name = CONDITIONS[condition]
    except KeyError as exc:
        raise ValueError(f"unknown storage ROC condition: {condition!r}") from exc
    root = STORAGE_ROC_ROOT / directory_name
    return {
        "root": root,
        "results": root / "results",
        "captures": root / "captures",
        "dry_runs": root / "dry_runs",
        "plan": root / "results" / "experiment_plan.csv",
        "plan_metadata": root / "results" / "experiment_plan_metadata.json",
        "attempts": root / "results" / "attempts.csv",
        "trials": root / "results" / "trials.csv",
        "invalidated_trials": root / "results" / "invalidated_trials.csv",
        "history": root / "results" / "history.jsonl",
    }


def ensure_layout(condition: str) -> dict[str, Path]:
    paths = condition_paths(condition)
    for name in ("results", "captures", "dry_runs"):
        paths[name].mkdir(parents=True, exist_ok=True)
    return paths


def bin_definition(bin_id: int) -> tuple[int, float, float, bool]:
    for item in IOU_BINS:
        if item[0] == int(bin_id):
            return item
    raise ValueError(f"unknown IoU bin: {bin_id}")


def iou_is_in_bin(value: float, bin_id: int) -> bool:
    _, low, high, inclusive = bin_definition(bin_id)
    return low <= value and (value <= high if inclusive else value < high)


def generate_plan(condition: str, seed: int) -> list[dict[str, Any]]:
    """Create 20 consecutive five-trial book blocks with balanced conditions."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown storage ROC condition: {condition!r}")
    rng = np.random.default_rng(int(seed))
    books = load_book_master()
    errors_by_bin: dict[int, list[str]] = {}
    for bin_id, *_ in IOU_BINS:
        errors = [kind for kind in ERROR_TYPES for _ in range(5)]
        rng.shuffle(errors)
        errors_by_bin[bin_id] = errors
    rows: list[dict[str, Any]] = []
    for book_zero_index, book in enumerate(books):
        bins = [item[0] for item in IOU_BINS]
        rng.shuffle(bins)
        for within_book, bin_id in enumerate(bins):
            trial_number = book_zero_index * TRIALS_PER_BOOK + within_book + 1
            error_type = errors_by_bin[bin_id][book_zero_index]
            _, low, high, inclusive = bin_definition(bin_id)
            rows.append({
                "trial_id": f"{trial_number:04d}",
                "scene_id": f"{trial_number:04d}",
                "condition": condition,
                "target_iou_bin": bin_id,
                "target_iou_min": low,
                "target_iou_max": high,
                "target_iou_max_inclusive": str(inclusive).lower(),
                "error_type": error_type,
                "random_seed": int(rng.integers(0, 2**32 - 1)),
                "status": "not_started",
                "completed": "false",
                "success": "",
                "valid_attempt_id": "",
                "attempt_count": 0,
                "updated_at": "",
                **book.as_plan_fields(),
            })
    return rows


def create_plan(condition: str, seed: int, *, force: bool = False) -> Path:
    paths = ensure_layout(condition)
    if paths["plan"].exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing plan: {paths['plan']}")
    if force and (read_csv(paths["attempts"]) or read_csv(paths["trials"])):
        raise RuntimeError(
            "refusing to replace a plan after attempts/results exist; create a new "
            "condition result root or archive the current experiment first"
        )
    rows = generate_plan(condition, seed)
    write_csv_atomic(paths["plan"], rows, PLAN_FIELDS)
    write_json_atomic(paths["plan_metadata"], {
        "condition": condition,
        "plan_random_seed": int(seed),
        "created_at": now_iso(),
        "trial_count": 100,
        "design": "20 ordered books x 5 consecutive trials; one of each IoU bin per book",
        "book_master_path": rows[0]["book_master_path"],
        "book_master_sha256": rows[0]["book_master_sha256"],
        "book_count": BOOK_COUNT,
        "trials_per_book": TRIALS_PER_BOOK,
        "iou_bins": [
            {
                "id": bin_id,
                "minimum": low,
                "maximum": high,
                "maximum_inclusive": inclusive,
            }
            for bin_id, low, high, inclusive in IOU_BINS
        ],
        "error_types": list(ERROR_TYPES),
    })
    return paths["plan"]


def validate_plan_balance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_bin = {bin_id: 0 for bin_id, *_ in IOU_BINS}
    by_error = {kind: 0 for kind in ERROR_TYPES}
    by_pair = {(bin_id, kind): 0 for bin_id, *_ in IOU_BINS for kind in ERROR_TYPES}
    by_book = {index: 0 for index in range(1, BOOK_COUNT + 1)}
    book_bins = {index: [] for index in range(1, BOOK_COUNT + 1)}
    book_assignment_errors: list[str] = []
    for row in rows:
        bin_id = int(row["target_iou_bin"])
        error_type = row["error_type"]
        by_bin[bin_id] += 1
        by_error[error_type] += 1
        by_pair[(bin_id, error_type)] += 1
        try:
            book_index = int(row["book_index"])
            expected_book = (int(row["trial_id"]) - 1) // TRIALS_PER_BOOK + 1
            if book_index != expected_book:
                book_assignment_errors.append(
                    f"trial {row['trial_id']}: book {book_index} != {expected_book}"
                )
            by_book[book_index] += 1
            book_bins[book_index].append(bin_id)
        except (KeyError, TypeError, ValueError) as exc:
            book_assignment_errors.append(f"invalid book assignment: {exc}")
    valid = (
        len(rows) == 100
        and set(by_bin.values()) == {20}
        and set(by_error.values()) == {25}
        and set(by_pair.values()) == {5}
        and set(by_book.values()) == {TRIALS_PER_BOOK}
        and all(sorted(values) == [1, 2, 3, 4, 5] for values in book_bins.values())
        and not book_assignment_errors
    )
    return {
        "valid": valid,
        "trial_count": len(rows),
        "by_bin": by_bin,
        "by_error": by_error,
        "by_bin_and_error": {
            f"bin{bin_id}:{kind}": count
            for (bin_id, kind), count in by_pair.items()
        },
        "by_book": by_book,
        "book_bins": book_bins,
        "book_assignment_errors": book_assignment_errors,
    }


def resolve_trial(
    condition: str, trial_id: int | None, *, resume: bool,
) -> dict[str, str]:
    paths = condition_paths(condition)
    rows = read_csv(paths["plan"])
    if not rows:
        raise FileNotFoundError(f"experiment plan is missing or empty: {paths['plan']}")
    if resume:
        for row in rows:
            if row.get("completed", "").lower() != "true":
                validate_trial_book_fields(row)
                return row
        raise RuntimeError("all 100 trials are complete")
    if trial_id is None:
        raise ValueError("--trial-id is required unless --resume is used")
    wanted = f"{int(trial_id):04d}"
    row = next((item for item in rows if item["trial_id"] == wanted), None)
    if row is None:
        raise ValueError(f"trial is not in the plan: {wanted}")
    if row.get("completed", "").lower() == "true":
        raise RuntimeError(f"trial {wanted} is complete; refusing to rerun it")
    validate_trial_book_fields(row)
    return row


def next_attempt_id(condition: str, trial_id: str) -> str:
    attempts = read_csv(condition_paths(condition)["attempts"])
    number = 1 + sum(item.get("trial_id") == trial_id for item in attempts)
    return f"{trial_id}-a{number:02d}"


def append_history(condition: str, event: dict[str, Any]) -> None:
    path = ensure_layout(condition)["history"]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(event), ensure_ascii=False) + "\n")


def record_attempt(condition: str, metadata: dict[str, Any]) -> None:
    """Record one attempt and complete a plan row only for valid ROC labels."""
    paths = ensure_layout(condition)
    status = str(metadata.get("status", "")).strip().lower()
    if status not in {"success", "failure", "invalid", "held", "interrupted"}:
        raise ValueError(f"unsupported attempt status: {status!r}")
    valid = status in {"success", "failure"}
    success: bool | None = True if status == "success" else False if valid else None
    trial_id = str(metadata["trial_id"])
    attempt_id = str(metadata["attempt_id"])

    plan = read_csv(paths["plan"])
    plan_row = next((row for row in plan if row["trial_id"] == trial_id), None)
    if plan_row is None:
        raise RuntimeError(f"trial disappeared from plan: {trial_id}")
    validate_trial_book_fields(plan_row)
    for key in (
        "book_index", "book_name", "ISBN_number", "bookshelf_ID",
        "book_width_mm", "book_master_path", "book_master_sha256",
    ):
        if str(metadata.get(key, "")) != str(plan_row.get(key, "")):
            raise ValueError(
                f"attempt book metadata mismatch for {key}: "
                f"{metadata.get(key)!r} / {plan_row.get(key)!r}"
            )
    if valid:
        if metadata.get("actual_iou") in {None, ""}:
            raise ValueError("a valid result requires actual_iou")
        if not iou_is_in_bin(
            float(metadata["actual_iou"]), int(plan_row["target_iou_bin"]),
        ):
            raise ValueError(
                "a valid result cannot be recorded outside its assigned IoU bin"
            )
        existing_trials = read_csv(paths["trials"])
        if any(item["trial_id"] == trial_id for item in existing_trials):
            raise FileExistsError(f"valid trial result already recorded: {trial_id}")

    attempts = read_csv(paths["attempts"])
    if any(item["attempt_id"] == attempt_id for item in attempts):
        raise FileExistsError(f"attempt already recorded: {attempt_id}")
    attempt_row = {
        key: metadata.get(key, "") for key in ATTEMPT_FIELDS
    }
    attempt_row.update({
        "condition": condition,
        "status": status,
        "valid_for_roc": str(valid).lower(),
        "success": "" if success is None else str(success).lower(),
        "finished_at": metadata.get("finished_at") or now_iso(),
    })
    attempts.append(attempt_row)
    write_csv_atomic(paths["attempts"], attempts, ATTEMPT_FIELDS)

    plan_row["attempt_count"] = str(int(plan_row.get("attempt_count") or 0) + 1)
    plan_row["updated_at"] = attempt_row["finished_at"]
    plan_row["status"] = status if valid else f"pending_after_{status}"
    if valid:
        plan_row["completed"] = "true"
        plan_row["success"] = str(success).lower()
        plan_row["valid_attempt_id"] = attempt_id
    write_csv_atomic(paths["plan"], plan, PLAN_FIELDS)

    if valid:
        trials = existing_trials
        trial_row = {
            "trial_id": trial_id,
            "scene_id": metadata.get("scene_id", plan_row["scene_id"]),
            "condition": condition,
            "attempt_id": attempt_id,
            "actual_iou": metadata["actual_iou"],
            "target_iou_bin": plan_row["target_iou_bin"],
            "error_type": plan_row["error_type"],
            "random_seed": plan_row["random_seed"],
            "success": str(success).lower(),
            "failure_reason": "" if success else metadata.get("reason", ""),
            "selected_view": metadata.get("selected_view", ""),
            "selected_space_id": metadata.get("selected_space_id", ""),
            "robot_motion_executed": str(
                bool(metadata.get("robot_motion_executed", False))
            ).lower(),
            "attempt_directory": metadata.get("attempt_directory", ""),
            "metadata_path": metadata.get("metadata_path", ""),
            "finished_at": attempt_row["finished_at"],
        }
        for key in (
            "book_index", "book_name", "ISBN_number", "bookshelf_ID",
            "book_width_mm", "book_master_path", "book_master_sha256",
            "storage_space_physical_width_mm",
            "storage_space_bottleneck_width_mm", "clearance_mm", "spacer_plan",
        ):
            trial_row[key] = metadata.get(key, plan_row.get(key, ""))
        trials.append(trial_row)
        trials.sort(key=lambda row: int(row["trial_id"]))
        write_csv_atomic(paths["trials"], trials, TRIAL_FIELDS)

    append_history(condition, {
        "event": "attempt_recorded",
        "timestamp": attempt_row["finished_at"],
        "trial_id": trial_id,
        "attempt_id": attempt_id,
        "status": status,
        "valid_for_roc": valid,
        "reason": metadata.get("reason", ""),
    })


def status_summary(condition: str) -> dict[str, Any]:
    paths = condition_paths(condition)
    plan = read_csv(paths["plan"])
    attempts = read_csv(paths["attempts"])
    trials = read_csv(paths["trials"])
    completed = sum(row.get("completed", "").lower() == "true" for row in plan)
    return {
        "condition": condition,
        "plan_exists": paths["plan"].is_file(),
        "planned": len(plan),
        "completed": completed,
        "remaining": max(0, len(plan) - completed),
        "attempt_count": len(attempts),
        "valid_result_count": len(trials),
        "next_trial_id": next(
            (row["trial_id"] for row in plan if row.get("completed", "").lower() != "true"),
            None,
        ),
    }


def invalidate_trial(condition: str, trial_id: int, reason: str) -> None:
    """Reopen one completed row while preserving its former result verbatim."""
    if not reason.strip():
        raise ValueError("invalidation requires a non-empty reason")
    paths = condition_paths(condition)
    wanted = f"{int(trial_id):04d}"
    plan = read_csv(paths["plan"])
    plan_row = next((row for row in plan if row["trial_id"] == wanted), None)
    if plan_row is None:
        raise ValueError(f"trial is not in the plan: {wanted}")
    if plan_row.get("completed", "").lower() != "true":
        raise RuntimeError(f"trial {wanted} is not complete and cannot be invalidated")
    trials = read_csv(paths["trials"])
    active = next((row for row in trials if row["trial_id"] == wanted), None)
    if active is None:
        raise RuntimeError(f"completed trial {wanted} has no active trials.csv row")
    invalidated_at = now_iso()
    archive = read_csv(paths["invalidated_trials"])
    archive.append({
        **active,
        "invalidated_at": invalidated_at,
        "invalidation_reason": reason.strip(),
    })
    write_csv_atomic(
        paths["invalidated_trials"], archive, INVALIDATED_TRIAL_FIELDS,
    )
    write_csv_atomic(
        paths["trials"],
        [row for row in trials if row["trial_id"] != wanted],
        TRIAL_FIELDS,
    )
    previous_attempt = plan_row.get("valid_attempt_id", "")
    plan_row.update({
        "status": "pending_after_invalidation",
        "completed": "false",
        "success": "",
        "valid_attempt_id": "",
        "updated_at": invalidated_at,
    })
    write_csv_atomic(paths["plan"], plan, PLAN_FIELDS)
    append_history(condition, {
        "event": "valid_result_invalidated",
        "timestamp": invalidated_at,
        "trial_id": wanted,
        "attempt_id": previous_attempt,
        "reason": reason.strip(),
    })


def _roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[list[dict[str, float]], float | None]:
    if scores.size == 0 or np.unique(labels).size < 2:
        return [], None
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    points: list[dict[str, float]] = []
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int(np.count_nonzero(predicted & labels))
        fp = int(np.count_nonzero(predicted & ~labels))
        tpr = tp / positives
        fpr = fp / negatives
        points.append({
            "threshold": float(threshold),
            "fpr": float(fpr),
            "tpr": float(tpr),
            "youden_j": float(tpr - fpr),
        })
    ordered = sorted(points, key=lambda item: (item["fpr"], item["tpr"]))
    auc = float(np.trapz(
        [item["tpr"] for item in ordered],
        [item["fpr"] for item in ordered],
    ))
    return points, auc


def analyze(condition: str) -> dict[str, Any]:
    """Analyze only valid success/failure rows for one condition."""
    import matplotlib.pyplot as plt

    paths = ensure_layout(condition)
    rows = read_csv(paths["trials"])
    valid = [
        row for row in rows
        if row.get("success", "").lower() in {"true", "false"}
        and row.get("actual_iou", "") != ""
    ]
    if not valid:
        raise RuntimeError("trials.csv has no valid success/failure rows")
    scores = np.asarray([float(row["actual_iou"]) for row in valid], float)
    labels = np.asarray([row["success"].lower() == "true" for row in valid], bool)
    points, auc = _roc_points(scores, labels)
    finite_points = [
        item for item in points if math.isfinite(float(item["threshold"]))
    ]
    best = (
        max(finite_points, key=lambda item: item["youden_j"])
        if finite_points else None
    )

    confusion = None
    if best is not None:
        predicted = scores >= best["threshold"]
        tp = int(np.count_nonzero(predicted & labels))
        fp = int(np.count_nonzero(predicted & ~labels))
        tn = int(np.count_nonzero(~predicted & ~labels))
        fn = int(np.count_nonzero(~predicted & labels))
        confusion = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": tp / max(1, tp + fn),
            "specificity": tn / max(1, tn + fp),
            "accuracy": (tp + tn) / max(1, len(valid)),
        }

    bin_rows: list[dict[str, Any]] = []
    for bin_id, low, high, inclusive in IOU_BINS:
        group = [row for row in valid if int(row["target_iou_bin"]) == bin_id]
        success_count = sum(row["success"].lower() == "true" for row in group)
        bin_rows.append({
            "iou_bin": bin_id,
            "range": f"[{low:.2f}, {high:.2f}{']' if inclusive else ')'}",
            "valid_trial_count": len(group),
            "success_count": success_count,
            "failure_count": len(group) - success_count,
            "success_rate": success_count / len(group) if group else None,
        })
    error_rows: list[dict[str, Any]] = []
    for error_type in ERROR_TYPES:
        group = [row for row in valid if row["error_type"] == error_type]
        success_count = sum(row["success"].lower() == "true" for row in group)
        error_rows.append({
            "error_type": error_type,
            "valid_trial_count": len(group),
            "success_count": success_count,
            "failure_count": len(group) - success_count,
            "success_rate": success_count / len(group) if group else None,
        })

    write_csv_atomic(paths["results"] / "roc_points.csv", points, [
        "threshold", "fpr", "tpr", "youden_j",
    ])
    write_csv_atomic(paths["results"] / "iou_bin_success_rates.csv", bin_rows, [
        "iou_bin", "range", "valid_trial_count", "success_count",
        "failure_count", "success_rate",
    ])
    write_csv_atomic(paths["results"] / "error_type_success_rates.csv", error_rows, [
        "error_type", "valid_trial_count", "success_count", "failure_count",
        "success_rate",
    ])

    plt.figure(figsize=(6, 6))
    if points:
        ordered = sorted(points, key=lambda item: (item["fpr"], item["tpr"]))
        plt.plot(
            [item["fpr"] for item in ordered],
            [item["tpr"] for item in ordered],
            marker="o", label=f"AUC={auc:.3f}",
        )
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Storage ROC: {condition}")
    plt.grid(True, alpha=0.3)
    if points:
        plt.legend()
    plt.tight_layout()
    plt.savefig(paths["results"] / "roc_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    rates = [row["success_rate"] if row["success_rate"] is not None else 0.0 for row in bin_rows]
    plt.bar([f"Bin {row['iou_bin']}" for row in bin_rows], rates)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Storage success rate")
    plt.title(f"Success rate by IoU bin: {condition}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(paths["results"] / "success_rate_by_iou_bin.png", dpi=180)
    plt.close()

    summary = {
        "condition": condition,
        "generated_at": now_iso(),
        "score": "actual_iou",
        "positive_label": "storage_success",
        "valid_trial_count": len(valid),
        "excluded_attempt_count": sum(
            row.get("valid_for_roc", "").lower() != "true"
            for row in read_csv(paths["attempts"])
        ),
        "success_count": int(labels.sum()),
        "failure_count": int((~labels).sum()),
        "auc": auc,
        "youden_optimal_threshold": None if best is None else best["threshold"],
        "youden_j": None if best is None else best["youden_j"],
        "confusion_matrix": confusion,
        "iou_bins": bin_rows,
        "error_types": error_rows,
        "note": (
            "Invalid, held, interrupted, annotation, generation, communication, "
            "and pre-error candidate failures are excluded from ROC."
        ),
    }
    write_json_atomic(paths["results"] / "analysis_summary.json", summary)
    return summary


@dataclass(frozen=True)
class QuitRequested(Exception):
    where: str

