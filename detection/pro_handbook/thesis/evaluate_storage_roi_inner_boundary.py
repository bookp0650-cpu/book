#!/usr/bin/env python3
"""Offline comparison of saved storage logs against the short-edge ROI.

The program reuses saved RGB-D and SAM instance NPZ files.  It never starts
SAM3, RealSense, ROS, xArm, or Dynamixel and never writes into official scene,
RGB, CVAT, GT, or ROC locations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
VIEWS = ("view1", "view2", "view3")
NEW_ROI_METHOD = "stable short edge of row-wise book-end inner boundaries"
NEW_BOUNDARY_METHOD = "rowwise_inner_boundary_short_edge_after_tukey_iqr"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _uses_new_roi_method(roi_determination: dict[str, Any]) -> bool:
    """Recognize the new ROI even when the single-end summary is generic."""
    if roi_determination.get("horizontal_boundary_method") == NEW_ROI_METHOD:
        return True
    return any(
        isinstance(roi_determination.get(key), dict)
        and roi_determination[key].get("method") == NEW_BOUNDARY_METHOD
        for key in ("left_book_end_boundary", "right_book_end_boundary")
    )


def _write_json(path: Path, value: Any) -> None:
    base._write_json(path, value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = tuple(rows[0].keys()) if rows else ("status",)
    base._write_csv(path, rows, fields)


def _shot(scene: Path, view: str) -> Path | None:
    parent = scene / view
    if not parent.is_dir():
        return None
    shots = sorted(path for path in parent.iterdir() if path.is_dir())
    if len(shots) != 1:
        raise RuntimeError(f"expected exactly one shot: {parent} ({len(shots)})")
    return shots[0]


def _official_hashes() -> dict[str, str]:
    paths: list[Path] = []
    for condition in CONDITIONS:
        root = STORAGE_ROOT / condition
        for scene in sorted(root.glob("scene_[0-9][0-9][0-9][0-9]")):
            paths.extend(path for path in scene.rglob("*") if path.is_file())
        rgb_root = root / "RGB"
        if rgb_root.is_dir():
            paths.extend(path for path in rgb_root.rglob("*") if path.is_file())
    cvat = STORAGE_ROOT / "cvat"
    if cvat.is_dir():
        paths.extend(path for path in cvat.rglob("*") if path.is_file())
    archive = STORAGE_ROOT / "storage_1-50.zip"
    if archive.is_file():
        paths.append(archive)
    return {
        str(path.relative_to(PROJECT_ROOT)): _sha256(path)
        for path in sorted(set(paths))
    }


def _old_candidate_records(
    scene_metadata: dict[str, Any] | None,
    scene46_legacy: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if scene_metadata:
        records.update(
            {
                str(item["view_id"]): dict(item.get("candidate", {}))
                for item in scene_metadata.get("views", [])
                if item.get("view_id")
            }
        )
    if scene46_legacy:
        for view, item in scene46_legacy.get("views", {}).items():
            records[view] = {
                "usable": item.get("usable"),
                "failure_reason": item.get("failure_reason"),
                "classification": item.get("classification"),
                "physical_bottleneck_mm": item.get("physical_bottleneck_mm"),
            }
    return records


def _old_view_summary(
    shot: Path,
    candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    metadata = _read_json(shot / "storage_recognition_metadata.json")
    mask_path = shot / "storage_masks.npz"
    selected_mask: np.ndarray | None = None
    if mask_path.is_file():
        with np.load(mask_path, allow_pickle=False) as archive:
            if "selected_space_mask" in archive.files:
                selected_mask = np.asarray(archive["selected_space_mask"], dtype=bool)
    roi_determination = metadata.get("roi_determination", {})
    return {
        "roi": metadata.get("roi_xyxy"),
        "roi_determination": roi_determination,
        "roi_method": roi_determination.get("horizontal_boundary_method"),
        "roi_uses_new_method": _uses_new_roi_method(roi_determination),
        "space_candidate_count": metadata.get("space_candidate_count"),
        "selected_space_id": metadata.get("selected_space_id"),
        "selected_mask": selected_mask,
        "selected_mask_area_px": (
            int(np.count_nonzero(selected_mask))
            if selected_mask is not None
            else None
        ),
        "usable": None if candidate is None else candidate.get("usable"),
        "failure_reason": None if candidate is None else candidate.get("failure_reason"),
        "classification": None if candidate is None else candidate.get("classification"),
        "physical_bottleneck_mm": (
            None if candidate is None else candidate.get("physical_bottleneck_mm")
        ),
    }


def _new_view_summary(
    candidate: Any,
    summary: dict[str, Any],
    result_2d: Any,
) -> dict[str, Any]:
    return {
        **summary,
        "roi": None if result_2d is None else result_2d.roi,
        "roi_error": None if result_2d is None else result_2d.roi_error,
        "roi_determination": (
            {} if result_2d is None else result_2d.roi_determination
        ),
        "space_candidate_count": (
            None if result_2d is None else len(result_2d.spaces)
        ),
        "selected_space_id": (
            None if result_2d is None else result_2d.selected_space_id
        ),
        "selected_mask": (
            None if result_2d is None else result_2d.selected_space_mask
        ),
        "candidate_object": candidate,
    }


def _mask_metrics(
    old_mask: np.ndarray | None,
    new_mask: np.ndarray | None,
    old_roi: list[int] | None,
) -> dict[str, Any]:
    if old_mask is None and new_mask is None:
        return {
            "selected_mask_iou": 1.0,
            "new_selected_pixels_outside_old_roi": 0,
        }
    if old_mask is None or new_mask is None or old_mask.shape != new_mask.shape:
        return {
            "selected_mask_iou": None,
            "new_selected_pixels_outside_old_roi": None,
        }
    intersection = int(np.count_nonzero(old_mask & new_mask))
    union = int(np.count_nonzero(old_mask | new_mask))
    iou = float(intersection / union) if union else 1.0
    outside = np.ones(new_mask.shape, dtype=bool)
    if old_roi is not None:
        x1, y1, x2, y2 = (int(value) for value in old_roi)
        outside[y1:y2, x1:x2] = False
    return {
        "selected_mask_iou": iou,
        "new_selected_pixels_outside_old_roi": int(
            np.count_nonzero(new_mask & outside)
        ),
    }


def _legacy_scene46(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return _read_json(path).get("result")


def _old_scene_state(
    scene_metadata: dict[str, Any] | None,
    scene46: dict[str, Any] | None,
) -> tuple[str, str | None, bool | None]:
    if scene_metadata and scene_metadata.get("selected_view"):
        return (
            "success",
            str(scene_metadata["selected_view"]),
            bool(scene_metadata.get("view3_used", False)),
        )
    if scene46:
        return (
            str(scene46.get("status", "failure")),
            scene46.get("selected_view"),
            bool(scene46.get("view3_required", False)),
        )
    return "unknown", None, None


def _fmt_scene(condition: str, scene_id: int) -> str:
    return f"{condition}:scene_{scene_id:04d}"


def run(
    output_dir: Path,
    legacy_scene46_manifest: Path | None,
) -> dict[str, Any]:
    if (output_dir / "scene_comparison.csv").exists():
        raise FileExistsError(output_dir / "scene_comparison.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    official_before = _official_hashes()
    legacy46 = _legacy_scene46(legacy_scene46_manifest)
    scene_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    scenes: list[tuple[str, int, Path]] = []
    for condition in CONDITIONS:
        for scene in sorted(
            (STORAGE_ROOT / condition).glob("scene_[0-9][0-9][0-9][0-9]")
        ):
            scenes.append((condition, int(scene.name.split("_")[1]), scene))
    _write_json(
        output_dir / "inventory.json",
        {
            "generated_at": datetime.now().astimezone().isoformat(),
            "condition_scene_count": len(scenes),
            "scenes": [
                {
                    "condition": condition,
                    "scene_id": scene_id,
                    "views": {
                        view: (
                            None
                            if _shot(scene, view) is None
                            else str(_shot(scene, view).relative_to(PROJECT_ROOT))
                        )
                        for view in VIEWS
                    },
                }
                for condition, scene_id, scene in scenes
            ],
        },
    )
    for number, (condition, scene_id, scene) in enumerate(scenes, start=1):
        print(
            f"[ROI EVAL {number}/{len(scenes)}] {condition} scene_{scene_id:04d}",
            flush=True,
        )
        scene_metadata_path = scene / "scene_metadata.json"
        scene_metadata = (
            _read_json(scene_metadata_path)
            if scene_metadata_path.is_file()
            else None
        )
        this_legacy = (
            legacy46
            if condition == "without_HeldBook" and scene_id == 46
            else None
        )
        old_records = _old_candidate_records(scene_metadata, this_legacy)
        old_status, old_selected, old_view3_required = _old_scene_state(
            scene_metadata,
            this_legacy,
        )
        old_by_view: dict[str, dict[str, Any]] = {}
        new_by_view: dict[str, dict[str, Any]] = {}
        candidates: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(
            prefix=f"roi-short-edge-{condition}-{scene_id:04d}-"
        ) as temporary:
            temp_root = Path(temporary)
            for view in VIEWS:
                shot = _shot(scene, view)
                if shot is None:
                    continue
                old = _old_view_summary(shot, old_records.get(view))
                candidate, summary, result_2d = base._evaluate_view(
                    condition=condition,
                    view=view,
                    shot=shot,
                    policy_name="B",
                    policy_value=base.POLICIES["B"],
                    temp_root=temp_root,
                    scene_metadata=scene_metadata,
                )
                new = _new_view_summary(candidate, summary, result_2d)
                candidates[view] = candidate
                old_by_view[view] = old
                new_by_view[view] = new
                mask_metrics = _mask_metrics(
                    old["selected_mask"],
                    new["selected_mask"],
                    old["roi"],
                )
                view_rows.append(
                    {
                        "condition": condition,
                        "scene_id": scene_id,
                        "view": view,
                        "old_roi": old["roi"],
                        "new_roi": new["roi"],
                        "old_roi_method": old["roi_method"],
                        "old_roi_uses_new_method": old["roi_uses_new_method"],
                        "new_roi_method": new["roi_determination"].get(
                            "horizontal_boundary_method"
                        ),
                        "roi_changed": old["roi"] != new["roi"],
                        "old_space_candidate_count": old["space_candidate_count"],
                        "new_space_candidate_count": new["space_candidate_count"],
                        "old_selected_space_id": old["selected_space_id"],
                        "new_selected_space_id": new["selected_space_id"],
                        "old_selected_mask_area_px": old["selected_mask_area_px"],
                        "new_selected_mask_area_px": new.get("selected_mask_area_px"),
                        "selected_mask_iou": mask_metrics["selected_mask_iou"],
                        "new_selected_pixels_outside_old_roi": mask_metrics[
                            "new_selected_pixels_outside_old_roi"
                        ],
                        "old_usable": old["usable"],
                        "new_usable": new["usable"],
                        "old_failure_reason": old["failure_reason"],
                        "new_failure_reason": new["failure_reason"],
                        "new_classification": new.get("classification"),
                        "new_physical_bottleneck_mm": new.get(
                            "physical_bottleneck_mm"
                        ),
                        "aligned_gt_available": False,
                        "gt_note": (
                            "storage_1-50.zip has no proven mapping to these "
                            "November condition/view captures"
                        ),
                    }
                )
                serializable = {
                    key: value
                    for key, value in new.items()
                    if key not in {"candidate_object", "selected_mask"}
                }
                _write_json(
                    output_dir
                    / "view_results"
                    / condition
                    / f"scene_{scene_id:04d}"
                    / f"{view}.json",
                    serializable,
                )

            first_two = [
                candidates.get("view1"),
                candidates.get("view2"),
            ]
            first_two = [candidate for candidate in first_two if candidate is not None]
            selected, selection_reason = base._select(first_two)
            new_view3_required = selected is None
            if new_view3_required and candidates.get("view3") is not None:
                selected, selection_reason = base._select(
                    first_two + [candidates["view3"]]
                )
            new_status = "success" if selected is not None else "failure"
            new_selected = None if selected is None else selected.label
            new_view3_missing = bool(
                new_view3_required and candidates.get("view3") is None
            )
            if selected is not None:
                base._persist_selected_artifacts(
                    output_dir=output_dir,
                    condition=condition,
                    scene_id=scene_id,
                    policy_name="new_roi",
                    candidate=selected,
                    summary=new_by_view[selected.label],
                )

        changed_views = []
        potential_false_positive = False
        old_baseline_is_new_roi = bool(old_by_view) and all(
            old.get("roi_uses_new_method", False)
            for old in old_by_view.values()
        )
        for row in view_rows:
            if row["condition"] != condition or row["scene_id"] != scene_id:
                continue
            mask_changed = (
                row["selected_mask_iou"] is None
                or float(row["selected_mask_iou"]) < 1.0
            )
            count_changed = (
                row["old_space_candidate_count"]
                != row["new_space_candidate_count"]
            )
            selected_id_changed = (
                row["old_selected_space_id"] != row["new_selected_space_id"]
            )
            usable_changed = row["old_usable"] != row["new_usable"]
            if mask_changed or count_changed or selected_id_changed or usable_changed:
                changed_views.append(str(row["view"]))
            if (
                row["new_space_candidate_count"] is not None
                and row["old_space_candidate_count"] is not None
                and int(row["new_space_candidate_count"])
                > int(row["old_space_candidate_count"])
            ) or mask_changed:
                potential_false_positive = True

        if old_baseline_is_new_roi:
            classification = "unjudgeable"
            reason = (
                "official result already uses the new ROI; no pre-change "
                "baseline exists for old/new comparison"
            )
        elif old_status == "success" and new_status == "failure":
            classification = "worse"
            reason = "previously successful scene became unsuccessful"
        elif old_status == "failure" and new_status == "success":
            classification = "improved"
            reason = "previously unsuccessful scene became successful"
        elif old_status == "success" and new_status == "success":
            if not changed_views and old_selected == new_selected:
                classification = "equal"
                reason = "view results and selected view are unchanged"
            else:
                classification = "unjudgeable"
                reason = (
                    "recognition changed but no aligned per-condition/view GT "
                    "exists to exclude a new false positive"
                )
        elif old_status == "failure" and new_status == "failure":
            classification = "equal"
            reason = "scene remains unsuccessful"
        else:
            classification = "unjudgeable"
            reason = "historical scene-level result is unavailable"
        scene_rows.append(
            {
                "condition": condition,
                "scene_id": scene_id,
                "old_status": old_status,
                "new_status": new_status,
                "classification": classification,
                "classification_reason": reason,
                "historical_roi_baseline": (
                    "new_roi_already_applied"
                    if old_baseline_is_new_roi
                    else "pre_change_roi"
                ),
                "old_selected_view": old_selected,
                "new_selected_view": new_selected,
                "selection_reason": selection_reason,
                "old_view3_required": old_view3_required,
                "new_view3_required": new_view3_required,
                "view3_available": _shot(scene, "view3") is not None,
                "new_view3_required_but_missing": new_view3_missing,
                "changed_views": ";".join(sorted(set(changed_views))),
                "potential_new_false_positive_without_gt": potential_false_positive,
                "aligned_gt_available": False,
            }
        )

    _write_csv(output_dir / "view_comparison.csv", view_rows)
    _write_csv(output_dir / "scene_comparison.csv", scene_rows)
    view3_rows = [
        row
        for row in scene_rows
        if row["old_view3_required"] or row["new_view3_required"]
    ]
    _write_csv(output_dir / "view3_requirements.csv", view3_rows)
    counts = {
        condition: {
            name: sum(
                row["condition"] == condition
                and row["classification"] == name
                for row in scene_rows
            )
            for name in ("improved", "equal", "worse", "unjudgeable")
        }
        for condition in CONDITIONS
    }
    missing_view3 = [
        _fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["new_view3_required_but_missing"]
    ]
    newly_needed = [
        _fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if not row["old_view3_required"] and row["new_view3_required"]
    ]
    no_prechange_baseline = [
        _fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["historical_roi_baseline"] == "new_roi_already_applied"
    ]
    no_longer_needed = [
        _fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["old_view3_required"] and not row["new_view3_required"]
    ]
    still_needed = [
        _fmt_scene(str(row["condition"]), int(row["scene_id"]))
        for row in scene_rows
        if row["old_view3_required"] and row["new_view3_required"]
    ]
    no_regression = not any(
        row["classification"] in {"worse", "unjudgeable"}
        for row in scene_rows
    )
    scene46_improved = any(
        row["condition"] == "without_HeldBook"
        and row["scene_id"] == 46
        and row["classification"] == "improved"
        for row in scene_rows
    )
    adoption = bool(
        no_regression
        and scene46_improved
        and not missing_view3
        and all(row["new_status"] == "success" for row in scene_rows)
    )
    official_after = _official_hashes()
    changed_official = sorted(
        key
        for key in set(official_before) | set(official_after)
        if official_before.get(key) != official_after.get(key)
    )
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "roi_method": "rowwise inner boundary short edge after Tukey-IQR",
        "condition_scene_count": len(scene_rows),
        "view_count": len(view_rows),
        "condition_counts": counts,
        "newly_needed_view3": newly_needed,
        "no_longer_needed_view3": no_longer_needed,
        "still_needed_view3": still_needed,
        "new_view3_required_but_missing": missing_view3,
        "no_prechange_baseline": no_prechange_baseline,
        "scene_0046_improved": scene46_improved,
        "all_official_files_unchanged": not changed_official,
        "changed_official_files": changed_official,
        "sam3_model_inference_executed": False,
        "hardware_executed": False,
        "aligned_gt_available": False,
        "gt_limitation": (
            "storage_1-50.zip predates and is not proven aligned to the "
            "November With/Without condition-view captures"
        ),
        "adoption_criteria_met": adoption,
        "replacement_allowed": adoption,
    }
    _write_json(output_dir / "summary.json", summary)
    lines = [
        "# ROI short-inner-edge full saved-scene evaluation",
        "",
        f"- Condition-scenes: {len(scene_rows)}",
        f"- Saved views: {len(view_rows)}",
        "- Live SAM3/hardware: not executed",
        f"- Official files unchanged: {not changed_official}",
        f"- Adoption criteria met: {adoption}",
        "",
        "## Condition summary",
        "",
        "| condition | improved | equal | worse | unjudgeable |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        item = counts[condition]
        lines.append(
            f"| {condition} | {item['improved']} | {item['equal']} | "
            f"{item['worse']} | {item['unjudgeable']} |"
        )
    lines.extend(
        [
            "",
            "## View3",
            "",
            f"- Newly required: {', '.join(newly_needed) or 'none'}",
            f"- No longer required: {', '.join(no_longer_needed) or 'none'}",
            f"- Still required: {', '.join(still_needed) or 'none'}",
            f"- Required but missing: {', '.join(missing_view3) or 'none'}",
            "",
            "## Scene classifications",
            "",
        ]
    )
    for name in ("improved", "equal", "worse", "unjudgeable"):
        matching = [
            _fmt_scene(str(row["condition"]), int(row["scene_id"]))
            for row in scene_rows
            if row["classification"] == name
        ]
        lines.append(f"- {name}: {', '.join(matching) or 'none'}")
    lines.extend(
        [
            "",
            "## Changed or non-comparable scenes",
            "",
            "| condition | scene | class | old view | new view | changed views | reason |",
            "|---|---:|---|---|---|---|---|",
        ]
    )
    for row in scene_rows:
        if row["classification"] == "equal":
            continue
        lines.append(
            f"| {row['condition']} | {int(row['scene_id']):04d} | "
            f"{row['classification']} | {row['old_selected_view'] or '-'} | "
            f"{row['new_selected_view'] or '-'} | "
            f"{row['changed_views'] or '-'} | {row['classification_reason']} |"
        )
    lines.extend(
        [
            "",
            "## Baseline limitation",
            "",
            "- Official scenes already using the new ROI and therefore lacking "
            f"a pre-change baseline: {', '.join(no_prechange_baseline) or 'none'}",
            "",
            "## False-positive and view-selection review",
            "",
            "- An aligned per-condition/view GT is unavailable, so an actual "
            "new false-positive count cannot be established.",
            "- Rows marked potential_new_false_positive_without_gt in "
            "scene_comparison.csv require GT or manual annotation review.",
            "- Every final-view change is listed in the changed-scene table "
            "above; none is treated as harmless without aligned GT.",
            "",
            "## Decision",
            "",
            (
                "Validated logs may replace current logs."
                if adoption
                else "Current logs must not be replaced because adoption criteria are not all met."
            ),
            "",
            "GT note: the available storage_1-50.zip has no proven mapping to "
            "these November condition/view captures; no GT score was imputed.",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if changed_official:
        raise RuntimeError(f"official files changed during evaluation: {changed_official}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--legacy-scene46-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run(
        args.output_dir.resolve(),
        None
        if args.legacy_scene46_manifest is None
        else args.legacy_scene46_manifest.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
