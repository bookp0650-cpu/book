#!/usr/bin/env python3
"""Offline validation for every ROC error type and IoU bin."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from detection.pro_handbook.thesis.roc_experiment import (
    ERROR_TYPES,
    IOU_BINS,
    PROJECT_ROOT,
    generate_for_bin,
)


DEFAULT_CONFIG = PROJECT_ROOT / "captures/thesis/ROC/severity_config_common.json"
DEFAULT_SAVED_ROOT = PROJECT_ROOT / "captures/thesis/ROC/ret/captures"


def _mask_metrics(mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        raise ValueError("GT mask is empty")
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    return {
        "width": width,
        "height": height,
        "area": int(mask.sum()),
        "aspect": float(width / height),
    }


def _read_mask(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"failed to read GT mask: {path}")
    mask = image > 0
    _mask_metrics(mask)
    return mask


def _representative_saved_masks(
    root: Path,
    *,
    all_saved: bool,
) -> list[tuple[str, np.ndarray]]:
    entries: list[tuple[Path, np.ndarray, dict[str, float]]] = []
    for path in sorted(root.glob("*/gt_mask.png")):
        mask = _read_mask(path)
        entries.append((path, mask, _mask_metrics(mask)))
    if all_saved:
        selected = entries
    elif entries:
        selected_by_path = {
            min(entries, key=lambda item: item[2]["aspect"])[0]: min(
                entries, key=lambda item: item[2]["aspect"]
            ),
            max(entries, key=lambda item: item[2]["aspect"])[0]: max(
                entries, key=lambda item: item[2]["aspect"]
            ),
            min(entries, key=lambda item: item[2]["area"])[0]: min(
                entries, key=lambda item: item[2]["area"]
            ),
            max(entries, key=lambda item: item[2]["area"])[0]: max(
                entries, key=lambda item: item[2]["area"]
            ),
            entries[-1][0]: entries[-1],
        }
        selected = [selected_by_path[path] for path in sorted(selected_by_path)]
    else:
        selected = []
    return [
        (f"saved:{path.parent.name}", mask)
        for path, mask, _metrics in selected
    ]


def _synthetic_masks() -> list[tuple[str, np.ndarray]]:
    specs = {
        "synthetic:very_thin_vertical": (12, 180),
        "synthetic:thick_vertical": (70, 180),
        "synthetic:horizontal": (180, 30),
        "synthetic:small": (20, 30),
        "synthetic:large": (160, 160),
    }
    cases = []
    for name, (width, height) in specs.items():
        mask = np.zeros((256, 256), dtype=bool)
        x0 = (mask.shape[1] - width) // 2
        y0 = (mask.shape[0] - height) // 2
        mask[y0:y0 + height, x0:x0 + width] = True
        cases.append((name, mask))
    return cases


def validate(
    cases: list[tuple[str, np.ndarray]],
    severity_config: dict[str, Any],
    *,
    base_seed: int,
    max_attempts: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_index, (case_name, gt_mask) in enumerate(cases):
        for error_index, error_type in enumerate(ERROR_TYPES):
            for bin_id, low, high, high_inclusive in IOU_BINS:
                seed = int(base_seed + case_index * 100 + error_index * 10 + bin_id)
                try:
                    result = generate_for_bin(
                        gt_mask,
                        error_type,
                        bin_id,
                        seed,
                        severity_ranges=severity_config,
                        max_attempts=max_attempts,
                    )
                    in_bin = low <= result.iou and (
                        result.iou <= high
                        if high_inclusive
                        else result.iou < high
                    )
                    row = {
                        "case": case_name,
                        "error_type": error_type,
                        "bin": bin_id,
                        "status": "success" if in_bin else "failure",
                        "actual_iou": result.iou,
                        "candidate_attempt": result.attempts,
                        "generation_mode": result.parameters.get(
                            "generation_mode", "legacy_random"
                        ),
                        "message": "" if in_bin else "IoU outside target bin",
                    }
                except Exception as exc:
                    row = {
                        "case": case_name,
                        "error_type": error_type,
                        "bin": bin_id,
                        "status": "failure",
                        "actual_iou": None,
                        "candidate_attempt": None,
                        "generation_mode": None,
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                print(
                    f"{row['case']},{row['error_type']},Bin{row['bin']},"
                    f"{row['status']},{row['actual_iou']},"
                    f"{row['candidate_attempt']},{row['generation_mode']}"
                )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--severity-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--saved-root", type=Path, default=DEFAULT_SAVED_ROOT)
    parser.add_argument("--all-saved", action="store_true")
    parser.add_argument("--no-saved", action="store_true")
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--max-attempts", type=int, default=64)
    args = parser.parse_args()

    severity_config = json.loads(args.severity_config.read_text(encoding="utf-8"))
    cases = _synthetic_masks()
    if not args.no_saved:
        cases.extend(_representative_saved_masks(
            args.saved_root,
            all_saved=bool(args.all_saved),
        ))
    print("case,error_type,bin,status,actual_iou,candidate_attempt,generation_mode")
    rows = validate(
        cases,
        severity_config,
        base_seed=args.seed,
        max_attempts=args.max_attempts,
    )
    failures = [row for row in rows if row["status"] != "success"]
    print(
        f"summary: cases={len(cases)}, combinations={len(rows)}, "
        f"success={len(rows) - len(failures)}, failure={len(failures)}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
