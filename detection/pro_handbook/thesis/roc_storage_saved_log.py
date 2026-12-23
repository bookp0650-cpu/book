#!/usr/bin/env python3
"""Evaluate production storage ROC masks from one saved recognition log.

This confirmation-only command never captures a frame and never starts SAM3,
OCR, RealSense, ROS, xArm, or Dynamixel.  It supplies the saved SAM instance
NPZ files to the existing storage geometry implementation and overrides only
the already-selected storage-space mask.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detection.pro_handbook.thesis import roc_experiment as roc


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
DEFAULT_SOURCE_LOG = STORAGE_ROOT / "1" / "view1" / "20261008_163522"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "captures"
    / "thesis"
    / "ROC"
    / "stor"
    / "test"
    / "saved_log_20261008_163522"
)
DEFAULT_SEVERITY_CONFIG = (
    PROJECT_ROOT / "captures" / "thesis" / "ROC" / "severity_config.json"
)
SELECTED_INFO = STORAGE_ROOT / "selected_img_info.csv"
SELECTED_IMAGES = STORAGE_ROOT / "selected_img"
CVAT_GT_ROOT = STORAGE_ROOT / "cvat" / "SegmentationClass"
CVAT_LABELMAP = STORAGE_ROOT / "cvat" / "labelmap.txt"
REQUIRED_SOURCE_FILES = (
    "input.png",
    "depth_u16_raw.npy",
    "camera_intrinsics.json",
    "book_spine_masks.npz",
    "book_end_masks.npz",
    "geometry_metadata.json",
    "storage_recognition_metadata.json",
)
PROTECTED_EXPERIMENT_FILES = (
    PROJECT_ROOT / "captures" / "thesis" / "ROC" / "stor" / "results" / "experiment_plan.csv",
    PROJECT_ROOT / "captures" / "thesis" / "ROC" / "stor" / "results" / "trials.csv",
    DEFAULT_SEVERITY_CONFIG,
)


@dataclass(frozen=True)
class GtSource:
    mask: np.ndarray
    provenance: dict[str, Any]
    polygon_points: list[list[int]] | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_hashes(paths: tuple[Path, ...] | list[Path]) -> dict[str, str | None]:
    return {
        str(path): (_sha256(path) if path.is_file() else None)
        for path in paths
    }


def _read_labelmap(path: Path) -> dict[str, tuple[int, int, int]]:
    labels: dict[str, tuple[int, int, int]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(":", 3)
        if len(fields) < 2:
            continue
        color = tuple(int(value.strip()) for value in fields[1].split(","))
        if len(color) == 3:
            labels[fields[0].strip()] = color
    return labels


def _load_explicit_gt(path: Path, *, target_label: str) -> GtSource:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"could not read GT mask: {path}")
    provenance: dict[str, Any] = {
        "method": "explicit_gt_mask",
        "gt_path": str(path.resolve()),
        "gt_sha256": _sha256(path),
    }
    if image.ndim == 3 and CVAT_LABELMAP.is_file():
        labels = _read_labelmap(CVAT_LABELMAP)
        if target_label in labels:
            rgb = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
            mask = np.all(
                rgb == np.asarray(labels[target_label], dtype=np.uint8), axis=2
            )
            provenance.update({
                "target_label": target_label,
                "target_color_rgb": list(labels[target_label]),
                "labelmap_path": str(CVAT_LABELMAP.resolve()),
            })
            if np.any(mask):
                return GtSource(mask=mask, provenance=provenance)
    mask = image > 0 if image.ndim == 2 else np.any(image[:, :, :3] > 0, axis=2)
    if not np.any(mask):
        raise ValueError(f"GT mask is empty: {path}")
    provenance["target_label"] = None
    return GtSource(mask=mask, provenance=provenance)


def _resolve_cvat_gt(source_log: Path, *, target_label: str) -> GtSource | None:
    if not SELECTED_INFO.is_file() or not CVAT_LABELMAP.is_file():
        return None
    try:
        source_rel = str((source_log / "input.png").resolve().relative_to(STORAGE_ROOT.resolve()))
    except ValueError:
        return None
    with SELECTED_INFO.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        (
            item
            for item in rows
            if Path(str(item.get("source_image_path", ""))).as_posix()
            == Path(source_rel).as_posix()
        ),
        None,
    )
    if row is None:
        return None
    scene_id = int(row["scene_id"])
    gt_path = CVAT_GT_ROOT / f"{scene_id:04d}.png"
    selected_path = STORAGE_ROOT / str(row["selected_image_path"])
    if not gt_path.is_file() or not selected_path.is_file():
        return None
    source_sha = _sha256(source_log / "input.png")
    selected_sha = _sha256(selected_path)
    if source_sha != selected_sha:
        raise RuntimeError(
            "selected-image mapping exists but RGB bytes differ: "
            f"{source_log / 'input.png'} / {selected_path}"
        )
    labels = _read_labelmap(CVAT_LABELMAP)
    if target_label not in labels:
        raise KeyError(f"target label {target_label!r} not found in {CVAT_LABELMAP}")
    color = labels[target_label]
    encoded = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
    if encoded is None:
        raise FileNotFoundError(gt_path)
    encoded_rgb = cv2.cvtColor(encoded, cv2.COLOR_BGR2RGB)
    mask = np.all(encoded_rgb == np.asarray(color, np.uint8), axis=2)
    if not np.any(mask):
        raise ValueError(f"target label {target_label!r} is empty in {gt_path}")
    return GtSource(
        mask=mask,
        provenance={
            "method": "cvat_selected_image_mapping",
            "scene_id": scene_id,
            "selected_info_path": str(SELECTED_INFO.resolve()),
            "source_image_path_from_csv": row["source_image_path"],
            "selected_image_path": str(selected_path.resolve()),
            "source_rgb_sha256": source_sha,
            "selected_rgb_sha256": selected_sha,
            "gt_path": str(gt_path.resolve()),
            "gt_sha256": _sha256(gt_path),
            "labelmap_path": str(CVAT_LABELMAP.resolve()),
            "labelmap_sha256": _sha256(CVAT_LABELMAP),
            "target_label": target_label,
            "target_color_rgb": list(color),
        },
    )


def _resolve_gt(
    source_log: Path,
    rgb_bgr: np.ndarray,
    *,
    gt_mask_path: Path | None,
    target_label: str,
) -> GtSource:
    if gt_mask_path is not None:
        source = _load_explicit_gt(gt_mask_path, target_label=target_label)
    else:
        source = _resolve_cvat_gt(source_log, target_label=target_label)
        if source is None:
            points = roc.annotate_polygon_8(
                rgb_bgr,
                title="Storage ROC saved-log GT (one-time 8-point annotation)",
            )
            source = GtSource(
                mask=roc.polygon_mask(rgb_bgr.shape[:2], points),
                polygon_points=points,
                provenance={
                    "method": "interactive_8_point_polygon",
                    "source_rgb_path": str((source_log / "input.png").resolve()),
                    "source_rgb_sha256": _sha256(source_log / "input.png"),
                },
            )
    if source.mask.shape != rgb_bgr.shape[:2]:
        raise ValueError(
            f"GT/RGB shape mismatch: {source.mask.shape} / {rgb_bgr.shape[:2]}"
        )
    return source


def _bin_record(bin_id: int) -> dict[str, Any]:
    _, low, high, inclusive = next(item for item in roc.IOU_BINS if item[0] == bin_id)
    return {
        "id": bin_id,
        "minimum": low,
        "maximum": high,
        "maximum_inclusive": inclusive,
    }


def _in_bin(iou: float, bin_id: int) -> bool:
    info = _bin_record(bin_id)
    return info["minimum"] <= iou and (
        iou <= info["maximum"]
        if info["maximum_inclusive"]
        else iou < info["maximum"]
    )


def _morphology_reachability(
    gt: np.ndarray,
    error_type: str,
    bin_id: int,
    severity: dict[str, Any],
) -> dict[str, Any] | None:
    """Prove when a configured morphology band has no possible integer radius.

    Expansion and shrink candidates are deterministic once the rounded radius
    is known.  Evaluating every radius reachable from the configured severity
    interval is therefore equivalent to evaluating every distinct mask that
    the 5000-attempt random loop can produce.  Reachable cases still go through
    generate_for_bin(); this only avoids repeating an impossible erosion 5000
    times.
    """
    if error_type not in {"expansion", "shrink"}:
        return None
    selected = severity.get(error_type, {})
    if not selected:
        selected = severity.get("default", severity)
    raw = selected[str(bin_id)]
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    low_severity, high_severity = (float(value) for value in raw)
    width = roc.mask_width(gt)
    first = max(1, int(np.floor(width * low_severity + 0.5)))
    last = max(1, int(np.floor(width * high_severity + 0.5)))
    candidates: list[dict[str, Any]] = []
    for radius in range(first, last + 1):
        mask = (
            roc._dilate_mask(gt, radius)
            if error_type == "expansion"
            else roc._erode_mask(gt, radius)
        )
        candidates.append({
            "morphology_amount_px": radius,
            "actual_iou": roc.mask_iou(gt, mask),
        })
    if any(_in_bin(float(item["actual_iou"]), bin_id) for item in candidates):
        return None
    target = _bin_record(bin_id)
    def distance(item: dict[str, Any]) -> float:
        value = float(item["actual_iou"])
        if value < target["minimum"]:
            return float(target["minimum"] - value)
        return float(value - target["maximum"])
    closest = min(candidates, key=distance)
    values = [float(item["actual_iou"]) for item in candidates]
    return {
        "proof": "all_distinct_integer_morphology_radii_evaluated",
        "severity_range": [low_severity, high_severity],
        "mask_width_px": width,
        "morphology_amount_px_range": [first, last],
        "distinct_candidate_count": len(candidates),
        "actual_iou_min": min(values),
        "actual_iou_max": max(values),
        "closest_candidate": closest,
        "target_bin": target,
        "formal_candidate_adopted": False,
    }


def _save_success_images(
    directory: Path,
    rgb_bgr: np.ndarray,
    gt: np.ndarray,
    artificial: np.ndarray,
) -> None:
    cv2.imwrite(str(directory / "artificial_mask.png"), artificial.astype(np.uint8) * 255)
    cv2.imwrite(
        str(directory / "artificial_overlay.png"),
        roc.overlay(rgb_bgr, artificial, (255, 128, 0)),
    )
    cv2.imwrite(
        str(directory / "gt_artificial_comparison_overlay.png"),
        roc.comparison_overlay(rgb_bgr, gt, artificial),
    )


def _panel(
    image: np.ndarray | None,
    *,
    error_type: str,
    bin_id: int,
    actual_iou: float | None,
    width: int = 320,
    height: int = 180,
) -> np.ndarray:
    if image is None:
        body = np.full((height, width, 3), 35, np.uint8)
        cv2.putText(
            body,
            "NO IN-BIN CANDIDATE",
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 80, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        body = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    label = np.zeros((48, width, 3), np.uint8)
    iou_text = "IoU: unavailable" if actual_iou is None else f"IoU: {actual_iou:.6f}"
    cv2.putText(label, f"{error_type}  Bin {bin_id}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(label, iou_text, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((label, body))


def _save_contact_sheets(output_dir: Path, records: list[dict[str, Any]]) -> dict[str, str]:
    paths: dict[str, str] = {}
    rows: list[np.ndarray] = []
    for error_type in roc.ERROR_TYPES:
        panels: list[np.ndarray] = []
        for bin_id in range(1, 6):
            record = next(
                item for item in records
                if item["error_type"] == error_type and item["target_iou_bin"] == bin_id
            )
            image = None
            overlay_path = record.get("storage_target_point_overlay") or record.get(
                "contact_sheet_image"
            )
            if overlay_path:
                image = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
            panels.append(
                _panel(
                    image,
                    error_type=error_type,
                    bin_id=bin_id,
                    actual_iou=record.get("actual_iou"),
                )
            )
        row = np.hstack(panels)
        rows.append(row)
        path = output_dir / f"{error_type}_bins_contact_sheet.png"
        cv2.imwrite(str(path), row)
        paths[error_type] = str(path)
    overview = np.vstack(rows)
    overview_path = output_dir / "all_error_types_bins_overview.png"
    cv2.imwrite(str(overview_path), overview)
    paths["overview"] = str(overview_path)
    return paths


def _run_downstream(
    source_log: Path,
    directory: Path,
    artificial: np.ndarray,
    *,
    spine_instances: Any,
    end_instances: Any,
    camera_params: dict[str, Any],
    source_geometry: dict[str, Any],
) -> tuple[list[float], float, dict[str, Any], Path]:
    # Importing is deliberately delayed until after all saved-data preflight.
    # Supplying both InstanceSets guarantees recognize_storage_space() uses its
    # precomputed_instances branch and cannot create a SAM3 runtime.
    from detection.pro_handbook.sam_py_demo import Storage_SAM3

    downstream_dir = directory / "downstream"
    angle, target, detail = Storage_SAM3.run_saved_rgbd(
        source_log / "input.png",
        source_log / "depth_u16_raw.npy",
        source_log / "camera_intrinsics.json",
        shot_dir=downstream_dir,
        spine_instances=spine_instances,
        end_instances=end_instances,
        apply_legacy_depth_ignore=bool(
            camera_params.get("legacy_depth_ignore_applied", False)
        ),
        target_3d_mode=str(source_geometry.get("target_3d_mode", "depth_ref")),
        selected_space_mask_override=artificial,
        roi_boundary_mode="vertical",  # Historical legacy override experiment.
    )
    mode = detail.get("sam3_inference_metadata", {}).get("mode")
    if mode != "precomputed_instances":
        raise RuntimeError(f"unexpected recognition mode; refusing result: {mode!r}")
    target_overlay = Path(str(detail["final_space_target_point_path"]))
    saved_overlay = directory / "storage_target_point_overlay.png"
    shutil.copy2(target_overlay, saved_overlay)
    return (
        [float(value) for value in np.asarray(target).reshape(-1)],
        float(angle),
        detail,
        saved_overlay,
    )


def run(args: argparse.Namespace) -> int:
    source_log = args.source_log.resolve()
    output_dir = args.output_dir.resolve()
    severity_path = args.severity_config.resolve()
    if output_dir.exists() and not args.resume_output:
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    if args.resume_output and not output_dir.is_dir():
        raise FileNotFoundError(f"resume output directory does not exist: {output_dir}")
    missing = [name for name in REQUIRED_SOURCE_FILES if not (source_log / name).is_file()]
    if missing:
        raise FileNotFoundError(f"saved log is missing required files: {missing}")
    if not severity_path.is_file():
        raise FileNotFoundError(severity_path)

    protected_paths = list(PROTECTED_EXPERIMENT_FILES)
    if severity_path not in protected_paths:
        protected_paths.append(severity_path)
    protected_before = _existing_hashes(protected_paths)
    source_paths = [source_log / name for name in REQUIRED_SOURCE_FILES]
    source_before = _existing_hashes(source_paths)

    rgb_bgr = cv2.imread(str(source_log / "input.png"), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(source_log / "input.png")
    depth = np.load(source_log / "depth_u16_raw.npy", allow_pickle=False)
    if depth.shape != rgb_bgr.shape[:2] or depth.dtype != np.uint16:
        raise ValueError(
            f"unexpected saved depth: shape={depth.shape}, dtype={depth.dtype}"
        )
    camera_params = json.loads(
        (source_log / "camera_intrinsics.json").read_text(encoding="utf-8")
    )
    source_geometry = json.loads(
        (source_log / "geometry_metadata.json").read_text(encoding="utf-8")
    )
    gt_source = _resolve_gt(
        source_log,
        rgb_bgr,
        gt_mask_path=args.gt_mask.resolve() if args.gt_mask else None,
        target_label=args.target_label,
    )
    severity = json.loads(severity_path.read_text(encoding="utf-8"))

    if not args.resume_output:
        output_dir.mkdir(parents=True, exist_ok=False)
        cv2.imwrite(str(output_dir / "input_rgb.png"), rgb_bgr)
        cv2.imwrite(str(output_dir / "gt_mask.png"), gt_source.mask.astype(np.uint8) * 255)
        cv2.imwrite(
            str(output_dir / "gt_overlay.png"),
            roc.overlay(rgb_bgr, gt_source.mask, (0, 255, 0)),
        )
        roc.write_json_atomic(output_dir / "gt_provenance.json", gt_source.provenance)
        if gt_source.polygon_points is not None:
            roc.write_json_atomic(
                output_dir / "gt_polygon_points.json",
                {"points_xy_source_pixels": gt_source.polygon_points, "point_count": 8},
            )

    import offline_100test_storage_space_sam3 as storage_recognition

    spine_instances = storage_recognition.load_npz(source_log / "book_spine_masks.npz")
    end_instances = storage_recognition.load_npz(source_log / "book_end_masks.npz")
    records: list[dict[str, Any]] = []
    for error_index, error_type in enumerate(roc.ERROR_TYPES):
        for bin_id in range(1, 6):
            seed = int(args.base_seed + error_index * 100 + bin_id)
            directory = output_dir / error_type / f"bin{bin_id}"
            parameters_path = directory / "parameters.json"
            if args.resume_output and parameters_path.is_file():
                existing = json.loads(parameters_path.read_text(encoding="utf-8"))
                retry_misclassified_downstream_failure = (
                    existing.get("status") == "generation_failed"
                    and (directory / "artificial_mask.png").is_file()
                )
                repair_missing_morphology_diagnostics = (
                    existing.get("status") == "generation_failed"
                    and error_type in {"expansion", "shrink"}
                    and "generation_diagnostics" not in existing
                )
                if not (
                    retry_misclassified_downstream_failure
                    or repair_missing_morphology_diagnostics
                ):
                    records.append(existing)
                    print(f"[RESUME SKIP] {error_type} bin={bin_id}", flush=True)
                    continue
                print(
                    f"[RESUME REPAIR] {error_type} bin={bin_id} metadata",
                    flush=True,
                )
            directory.mkdir(parents=True, exist_ok=args.resume_output)
            base_record: dict[str, Any] = {
                "error_type": error_type,
                "target_iou_bin": bin_id,
                "target_bin": _bin_record(bin_id),
                "actual_iou": None,
                "error_parameters": None,
                "calculated_storage_position": None,
                "random_seed": seed,
                "candidate_attempt": None,
                "formal_candidate_adopted": False,
                "status": "generation_failed",
            }
            print(f"[GENERATE] {error_type} bin={bin_id} seed={seed}", flush=True)
            try:
                reachability = _morphology_reachability(
                    gt_source.mask, error_type, bin_id, severity
                )
                if reachability is not None:
                    base_record.update({
                        "candidate_attempt": 0,
                        "failure_type": "UnreachableMorphologyBin",
                        "failure_message": (
                            "configured severity range cannot produce an in-bin "
                            "mask for any reachable integer morphology radius"
                        ),
                        "generation_diagnostics": reachability,
                    })
                    print(
                        f"[NO FORMAL CANDIDATE] {error_type} bin={bin_id}: "
                        f"IoU range {reachability['actual_iou_min']:.6f}.."
                        f"{reachability['actual_iou_max']:.6f}",
                        flush=True,
                    )
                    roc.write_json_atomic(parameters_path, base_record)
                    records.append(base_record)
                    continue
                result = roc.generate_for_bin(
                    gt_source.mask,
                    error_type,
                    bin_id,
                    seed,
                    severity_ranges=severity,
                    max_attempts=args.max_attempts,
                )
                if not _in_bin(result.iou, bin_id):
                    raise AssertionError(
                        f"generate_for_bin returned out-of-bin IoU {result.iou}"
                    )
                _save_success_images(
                    directory, rgb_bgr, gt_source.mask, result.mask
                )
                base_record.update({
                    "actual_iou": float(result.iou),
                    "error_parameters": result.parameters,
                    "candidate_attempt": int(result.attempts),
                    "formal_candidate_adopted": True,
                    "status": "mask_generated",
                })
                try:
                    target, angle, detail, target_overlay = _run_downstream(
                        source_log,
                        directory,
                        result.mask,
                        spine_instances=spine_instances,
                        end_instances=end_instances,
                        camera_params=camera_params,
                        source_geometry=source_geometry,
                    )
                    base_record.update({
                        "calculated_storage_position": target,
                        "calculated_storage_angle_rad": angle,
                        "status": "success",
                        "storage_target_point_overlay": str(target_overlay),
                        "downstream_recognition_mode": detail.get(
                            "sam3_inference_metadata", {}
                        ).get("mode"),
                        "downstream_target_3d_mode": detail.get("target_3d_mode"),
                    })
                except Exception as downstream_exc:
                    base_record.update({
                        "status": "downstream_failed",
                        "downstream_failure_type": type(downstream_exc).__name__,
                        "downstream_failure_message": str(downstream_exc),
                        "contact_sheet_image": str(
                            directory / "gt_artificial_comparison_overlay.png"
                        ),
                    })
                    print(
                        f"[DOWNSTREAM FAILED] {error_type} bin={bin_id}: "
                        f"{downstream_exc}",
                        flush=True,
                    )
            except Exception as exc:
                base_record.update({
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                })
                if isinstance(exc, roc.CandidateGenerationError):
                    base_record["generation_diagnostics"] = exc.diagnostics
                    debug_mask = np.asarray(exc.closest_mask, bool)
                    cv2.imwrite(
                        str(directory / "closest_candidate_debug_mask.png"),
                        debug_mask.astype(np.uint8) * 255,
                    )
                    cv2.imwrite(
                        str(directory / "closest_candidate_debug_overlay.png"),
                        roc.overlay(rgb_bgr, debug_mask, (255, 128, 0)),
                    )
                print(
                    f"[NO FORMAL CANDIDATE] {error_type} bin={bin_id}: {exc}",
                    flush=True,
                )
            roc.write_json_atomic(parameters_path, base_record)
            records.append(base_record)

    contact_sheets = _save_contact_sheets(output_dir, records)
    protected_after = _existing_hashes(protected_paths)
    source_after = _existing_hashes(source_paths)
    if protected_before != protected_after:
        raise RuntimeError("a protected experiment/config file changed during saved-log evaluation")
    if source_before != source_after:
        raise RuntimeError("the source saved log changed during evaluation")
    successful = sum(item["status"] == "success" for item in records)
    formal_candidates = sum(bool(item["formal_candidate_adopted"]) for item in records)
    summary = {
        "mode": "saved_log_storage_roc_confirmation_only",
        "source_log": str(source_log),
        "source_files": source_before,
        "gt": gt_source.provenance,
        "severity_config_path": str(severity_path),
        "severity_config_sha256": _sha256(severity_path),
        "base_seed": int(args.base_seed),
        "max_attempts": int(args.max_attempts),
        "condition_count": len(records),
        "formal_candidate_count": formal_candidates,
        "successful_condition_count": successful,
        "generation_failed_condition_count": len(records) - formal_candidates,
        "downstream_failed_condition_count": formal_candidates - successful,
        "all_20_conditions_generated": formal_candidates == 20,
        "all_20_positions_calculated": successful == 20,
        "conditions": records,
        "contact_sheets": contact_sheets,
        "protected_files_unchanged": True,
        "source_log_unchanged": True,
        "hardware_or_inference_started": False,
        "safety_boundary": [
            "saved RGB-D only",
            "precomputed SAM instance NPZ only",
            "no RealSense",
            "no SAM3",
            "no OCR",
            "no xArm",
            "no Dynamixel",
        ],
    }
    roc.write_json_atomic(output_dir / "summary.json", summary)
    print(
        f"[DONE] formal in-bin masks: {formal_candidates}/20; "
        f"storage positions: {successful}/20; output={output_dir}",
        flush=True,
    )
    return 0 if formal_candidates == 20 and successful == 20 else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate production storage ROC masks from one saved log"
    )
    parser.add_argument("--source-log", type=Path, default=DEFAULT_SOURCE_LOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--severity-config", type=Path, default=DEFAULT_SEVERITY_CONFIG)
    parser.add_argument("--gt-mask", type=Path)
    parser.add_argument("--target-label", default="book spine")
    parser.add_argument("--base-seed", type=int, default=20261022)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument(
        "--resume-output",
        action="store_true",
        help="continue an interrupted output directory without replacing completed bins",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
