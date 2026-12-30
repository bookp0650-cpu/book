"""Immutable current-recognition / 1011-motion paired experiment plan.

This module has no hardware imports.  The plan is always validated before a
live adapter may be imported or initialized.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[6]
STOR_ROOT = PROJECT_ROOT / "captures" / "thesis" / "ROC" / "stor"
RESULTS_ROOT = STOR_ROOT / "results" / "paired_1011_formal"
PLAN_PATH = RESULTS_ROOT / "experiment_plan.csv"
MANIFEST_PATH = RESULTS_ROOT / "manifest.json"
MASTER_PATH = PROJECT_ROOT / "master_json" / "master_20260216.json"

IOU_BINS = {
    1: (0.30, 0.45, False),
    2: (0.45, 0.60, False),
    3: (0.60, 0.75, False),
    4: (0.75, 0.90, False),
    5: (0.90, 1.00, True),
}
ERROR_TYPES = (
    "expansion",
    "shrink",
    "partial_holes",
    "local_region_addition",
)
CONDITIONS = ("without_held_book", "with_held_book")
PLAN_SEED = 20261011
CURRENT_CAPTURE_VIEW_POLICY = "current_common_view1_view2_then_conditional_view3"
CURRENT_VIEW1_POSE_SOURCE = (
    "current:Strage_by_Detection1006.moveJ_to_capture_right_strage+"
    "STORAGE_CAPTURE_Z_OFFSET_MM"
)
CURRENT_VIEW2_POSE_SOURCE = "current:view1+SECOND_CAPTURE_DY_MM"
CURRENT_VIEW3_RULE = "capture_only_if_view1_and_view2_unusable;symmetric_about_view1"
PLAN_FIELDS = (
    "trial_id",
    "pair_id",
    "pair_order",
    "condition",
    "book_index",
    "book_id",
    "book_name",
    "ISBN_number",
    "book_width_mm",
    "bookshelf_ID",
    "shelf_layout_id",
    "target_iou_bin",
    "target_iou_min",
    "target_iou_max",
    "target_iou_max_inclusive",
    "error_type",
    "random_seed",
    "capture_view_policy",
    "view1_pose_source",
    "view2_pose_source",
    "view3_rule",
)


class PlanValidationError(RuntimeError):
    """The immutable experiment plan or its manifest is invalid."""


@dataclass(frozen=True)
class PlanReport:
    plan_sha256: str
    trial_count: int
    pair_count: int
    condition_counts: dict[str, int]
    bin_trial_counts: dict[int, int]
    error_pair_counts: dict[str, int]
    first_condition_counts: dict[str, int]
    book_pair_counts: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "plan_sha256": self.plan_sha256,
            "trial_count": self.trial_count,
            "pair_count": self.pair_count,
            "condition_counts": self.condition_counts,
            "bin_trial_counts": self.bin_trial_counts,
            "error_pair_counts": self.error_pair_counts,
            "first_condition_counts": self.first_condition_counts,
            "book_pair_counts": self.book_pair_counts,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_books(path: Path = MASTER_PATH) -> list[dict[str, Any]]:
    books = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(books, list) or len(books) < 10:
        raise PlanValidationError("master JSON must contain at least 10 books")
    required = {"book_name", "ISBN_number", "book_width", "bookshelf_ID"}
    selected: list[dict[str, Any]] = []
    for index, raw in enumerate(books[:10], 1):
        missing = required.difference(raw)
        if missing:
            raise PlanValidationError(
                f"master book {index} is missing fields: {sorted(missing)}"
            )
        width = float(raw["book_width"])
        if width <= 0.0:
            raise PlanValidationError(f"invalid book width at index {index}: {width}")
        selected.append({
            "book_index": index,
            "book_id": f"B{index:02d}",
            "book_name": str(raw["book_name"]),
            "ISBN_number": str(raw["ISBN_number"]),
            "book_width_mm": f"{width:.1f}",
            "bookshelf_ID": str(raw["bookshelf_ID"]),
        })
    return selected


def generate_plan(seed: int = PLAN_SEED) -> list[dict[str, str]]:
    """Return 100 fixed rows; pair members share all assigned factors."""
    books = _load_books()
    rng = random.Random(int(seed))
    rows: list[dict[str, str]] = []
    trial_number = 1
    pair_number = 1
    for book_zero, book in enumerate(books):
        for bin_id in IOU_BINS:
            # Each book contains every error type.  The duplicate cycles across
            # books, yielding exactly 13/13/12/12 pairs.  Every bin receives a
            # rotated 3/3/2/2 split, avoiding a bin-specific concentration.
            error_type = ERROR_TYPES[(book_zero + bin_id - 1) % len(ERROR_TYPES)]
            low, high, inclusive = IOU_BINS[bin_id]
            pair_id = f"P{pair_number:03d}"
            first = "without_held_book" if pair_number % 2 else "with_held_book"
            second = "with_held_book" if first == "without_held_book" else "without_held_book"
            pair_seed = rng.randrange(0, 2**32)
            shared = {
                **{key: str(value) for key, value in book.items()},
                "pair_id": pair_id,
                "shelf_layout_id": f"L-{book['book_id']}-BIN{bin_id}",
                "target_iou_bin": str(bin_id),
                "target_iou_min": f"{low:.2f}",
                "target_iou_max": f"{high:.2f}",
                "target_iou_max_inclusive": str(inclusive).lower(),
                "error_type": error_type,
                "random_seed": str(pair_seed),
                "capture_view_policy": CURRENT_CAPTURE_VIEW_POLICY,
                "view1_pose_source": CURRENT_VIEW1_POSE_SOURCE,
                "view2_pose_source": CURRENT_VIEW2_POSE_SOURCE,
                "view3_rule": CURRENT_VIEW3_RULE,
            }
            for order, condition in enumerate((first, second), 1):
                rows.append({
                    "trial_id": f"T{trial_number:03d}",
                    "pair_order": str(order),
                    "condition": condition,
                    **shared,
                })
                trial_number += 1
            pair_number += 1
    return rows


def read_plan(path: Path = PLAN_PATH) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PLAN_FIELDS:
            raise PlanValidationError(
                f"plan columns differ from fixed schema: {reader.fieldnames!r}"
            )
        return list(reader)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanValidationError(message)


def _semantic_validation(rows: list[dict[str, str]]) -> PlanReport:
    _require(len(rows) == 100, f"expected 100 trials, found {len(rows)}")
    _require(len({row["trial_id"] for row in rows}) == 100, "trial IDs are not unique")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["pair_id"]].append(row)
        _require(
            row["capture_view_policy"] == CURRENT_CAPTURE_VIEW_POLICY,
            f"{row['trial_id']} does not use the current capture policy",
        )
        _require(
            row["view1_pose_source"] == CURRENT_VIEW1_POSE_SOURCE
            and row["view2_pose_source"] == CURRENT_VIEW2_POSE_SOURCE
            and row["view3_rule"] == CURRENT_VIEW3_RULE,
            f"{row['trial_id']} does not use the current view definitions",
        )
    _require(len(grouped) == 50, f"expected 50 pairs, found {len(grouped)}")

    master_by_id = {book["book_id"]: book for book in _load_books()}
    condition_counts: Counter[str] = Counter()
    bin_trial_counts: Counter[int] = Counter()
    error_pair_counts: Counter[str] = Counter()
    first_counts: Counter[str] = Counter()
    book_pair_counts: Counter[str] = Counter()
    book_bins: dict[str, set[int]] = defaultdict(set)
    book_errors: dict[str, set[str]] = defaultdict(set)
    pair_shared = (
        "pair_id", "book_index", "book_id", "book_name", "ISBN_number",
        "book_width_mm", "bookshelf_ID", "shelf_layout_id", "target_iou_bin",
        "target_iou_min", "target_iou_max", "target_iou_max_inclusive",
        "error_type", "random_seed", "capture_view_policy", "view1_pose_source",
        "view2_pose_source", "view3_rule",
    )
    for pair_id, pair in grouped.items():
        _require(len(pair) == 2, f"{pair_id} must contain exactly two trials")
        by_order = sorted(pair, key=lambda row: int(row["pair_order"]))
        _require([row["pair_order"] for row in by_order] == ["1", "2"], f"{pair_id} order invalid")
        _require({row["condition"] for row in pair} == set(CONDITIONS), f"{pair_id} conditions invalid")
        for field in pair_shared:
            _require(pair[0][field] == pair[1][field], f"{pair_id} differs in {field}")
        first_counts[by_order[0]["condition"]] += 1
        bin_id = int(pair[0]["target_iou_bin"])
        _require(bin_id in IOU_BINS, f"{pair_id} unknown IoU bin {bin_id}")
        low, high, inclusive = IOU_BINS[bin_id]
        _require(float(pair[0]["target_iou_min"]) == low, f"{pair_id} minimum mismatch")
        _require(float(pair[0]["target_iou_max"]) == high, f"{pair_id} maximum mismatch")
        _require(pair[0]["target_iou_max_inclusive"] == str(inclusive).lower(), f"{pair_id} inclusivity mismatch")
        error = pair[0]["error_type"]
        _require(error in ERROR_TYPES, f"{pair_id} unknown error type {error}")
        error_pair_counts[error] += 1
        book_id = pair[0]["book_id"]
        _require(book_id in master_by_id, f"{pair_id} book not in first ten master rows")
        expected = master_by_id[book_id]
        for field in ("book_index", "book_name", "ISBN_number", "book_width_mm", "bookshelf_ID"):
            _require(pair[0][field] == str(expected[field]), f"{pair_id} master mismatch: {field}")
        book_pair_counts[book_id] += 1
        book_bins[book_id].add(bin_id)
        book_errors[book_id].add(error)
        for row in pair:
            condition_counts[row["condition"]] += 1
            bin_trial_counts[bin_id] += 1

    _require(condition_counts == Counter({condition: 50 for condition in CONDITIONS}), f"condition counts invalid: {condition_counts}")
    _require(bin_trial_counts == Counter({bin_id: 20 for bin_id in IOU_BINS}), f"bin trial counts invalid: {bin_trial_counts}")
    _require(error_pair_counts == Counter({"expansion": 13, "shrink": 13, "partial_holes": 12, "local_region_addition": 12}), f"error pair counts invalid: {error_pair_counts}")
    _require(first_counts == Counter({condition: 25 for condition in CONDITIONS}), f"first-condition counts invalid: {first_counts}")
    for book_id in master_by_id:
        _require(book_pair_counts[book_id] == 5, f"{book_id} must have five pairs")
        _require(book_bins[book_id] == set(IOU_BINS), f"{book_id} must contain every bin")
        _require(book_errors[book_id] == set(ERROR_TYPES), f"{book_id} must contain every error type")
    return PlanReport(
        plan_sha256="",
        trial_count=len(rows),
        pair_count=len(grouped),
        condition_counts=dict(sorted(condition_counts.items())),
        bin_trial_counts=dict(sorted(bin_trial_counts.items())),
        error_pair_counts={kind: error_pair_counts[kind] for kind in ERROR_TYPES},
        first_condition_counts=dict(sorted(first_counts.items())),
        book_pair_counts=dict(sorted(book_pair_counts.items())),
    )


def validate_plan(
    plan_path: Path = PLAN_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> PlanReport:
    """Verify hash and allocation before any hardware module is imported."""
    if not plan_path.is_file() or not manifest_path.is_file():
        raise PlanValidationError("paired plan or manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = sha256_file(plan_path)
    expected_hash = str(manifest.get("experiment_plan_sha256", ""))
    _require(actual_hash == expected_hash, "experiment plan SHA-256 mismatch; refusing hardware initialization")
    _require(manifest.get("plan_locked") is True, "manifest does not lock experiment plan")
    report = _semantic_validation(read_plan(plan_path))
    return PlanReport(actual_hash, report.trial_count, report.pair_count, report.condition_counts, report.bin_trial_counts, report.error_pair_counts, report.first_condition_counts, report.book_pair_counts)


def render_plan_csv(rows: Iterable[dict[str, str]]) -> str:
    """Render deterministic UTF-8 CSV text for review/fixture creation."""
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=PLAN_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
