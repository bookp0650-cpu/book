#!/usr/bin/env python3
"""Evaluate saved, corrected storage masks against pixel-matched CVAT GT ZIPs.

This script reads existing artifacts only. It never imports recognition code or
connects to cameras/robot hardware. Output is confined to a new run directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CONDITIONS = {"with_HeldBook": "w.zip", "without_HeldBook": "wo.zip"}
EXPECTED_LABELS = {"background": (0, 0, 0), "book spine": (189, 233, 64), "storage space": (224, 89, 91)}
IMAGE_SIZE = (1280, 720)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_zip_image(z: ZipFile, name: str) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(z.read(name))).convert("RGB"))


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_binary(path: Path, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("L"))
    if image.shape != shape or not np.isin(image, (0, 255)).all():
        raise ValueError(f"Nonbinary or wrong-size final mask: {path}, {image.shape}")
    return image != 0


def iou(gt: np.ndarray, prediction: np.ndarray) -> tuple[float, int, int]:
    intersection = int(np.count_nonzero(gt & prediction))
    union = int(np.count_nonzero(gt | prediction))
    return (intersection / union if union else 1.0), intersection, union


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def compose(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, heading: str) -> Image.Image:
    h, w = gt.shape
    gt_rgb = np.zeros_like(rgb)
    gt_rgb[gt] = (255, 255, 255)
    pred_rgb = np.zeros_like(rgb)
    pred_rgb[pred] = (255, 255, 255)
    overlay = rgb.copy()
    overlay[gt & pred] = (0.5 * rgb[gt & pred] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    overlay[gt & ~pred] = (0.5 * rgb[gt & ~pred] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    overlay[~gt & pred] = (0.5 * rgb[~gt & pred] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    diff = np.zeros_like(rgb)
    diff[gt & pred] = (0, 255, 0)
    diff[gt & ~pred] = (255, 0, 0)
    diff[~gt & pred] = (0, 0, 255)
    panels = [rgb, gt_rgb, pred_rgb, overlay, diff]
    labels = ["RGB", "New GT", "v2 final", "Overlay", "Difference: green=both red=GT blue=v2"]
    out = Image.new("RGB", (w * 5, h + 96), "#202020")
    draw = ImageDraw.Draw(out)
    draw.text((16, 7), heading, fill="white", font=font(24))
    for index, (panel, label) in enumerate(zip(panels, labels)):
        out.paste(Image.fromarray(panel), (index * w, 96))
        draw.text((index * w + 12, 54), label, fill="white", font=font(19))
    return out


def contact_sheet(rows: list[dict], output: Path, title: str, *, limit: int | None = None) -> None:
    if limit is not None:
        rows = rows[:limit]
    columns = 5
    tile_w, tile_h = 400, 285
    nrows = (len(rows) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_w, nrows * tile_h + 52), "#181818")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill="white", font=font(26))
    for index, row in enumerate(rows):
        # The full five-panel image remains available for each scene. This sheet
        # uses its RGB and difference panels at a readable thumbnail scale.
        source = Image.open(row["comparison_path"])
        source_w = IMAGE_SIZE[0]
        rgb = source.crop((0, 96, source_w, 96 + IMAGE_SIZE[1]))
        diff = source.crop((4 * source_w, 96, 5 * source_w, 96 + IMAGE_SIZE[1]))
        tile = Image.new("RGB", (tile_w, tile_h - 34), "black")
        tile.paste(rgb.resize((tile_w // 2, tile_h - 34), Image.Resampling.BILINEAR), (0, 0))
        tile.paste(diff.resize((tile_w // 2, tile_h - 34), Image.Resampling.NEAREST), (tile_w // 2, 0))
        x, y = (index % columns) * tile_w, 52 + (index // columns) * tile_h
        canvas.paste(tile, (x, y + 32))
        draw.text((x + 7, y + 2), f"scene_{row['scene_id']} {row['view_id']} IoU={float(row['v2_iou']):.4f}", fill="white", font=font(18))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot create empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(rows: list[dict], condition: str) -> dict:
    evaluated = [r for r in rows if r["status"] in ("evaluated", "recognition_failure")]
    values = [float(r["v2_iou"]) for r in evaluated]
    vertical = [float(r["vertical_iou"]) for r in evaluated if r["vertical_iou"] != ""]
    min_row = min(evaluated, key=lambda r: float(r["v2_iou"])) if evaluated else None
    return {
        "condition": condition,
        "target_count": len(rows),
        "evaluated_count": len(evaluated),
        "recognition_failure_count": sum(r["status"] == "recognition_failure" for r in rows),
        "unevaluable_count": sum(r["status"] == "unevaluable" for r in rows),
        "mean_iou": statistics.mean(values) if values else "",
        "minimum_iou": min(values) if values else "",
        "minimum_scene_id": min_row["scene_id"] if min_row else "",
        "minimum_view_id": min_row["view_id"] if min_row else "",
        "maximum_iou": max(values) if values else "",
        "median_iou": statistics.median(values) if values else "",
        "population_std_iou": statistics.pstdev(values) if values else "",
        "vertical_common_count": len(vertical),
        "vertical_mean_iou_common": statistics.mean(vertical) if vertical else "",
        "v2_mean_iou_common": statistics.mean([float(r["v2_iou"]) for r in evaluated if r["vertical_iou"] != ""]) if vertical else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stor-root", type=Path, default=Path(__file__).resolve().parents[3] / "captures/thesis/stor")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--effective-label", required=True, choices=["book spine", "storage space"])
    parser.add_argument("--approval-note", required=True)
    args = parser.parse_args()
    root = args.stor_root.resolve()
    source = root / "front_edge_parallel_v2_evaluation"
    if not (source / "verification.json").exists():
        raise ValueError(f"Missing source verification: {source}")
    verification = json.loads((source / "verification.json").read_text())
    source_manifest = json.loads((source / "run_manifest.json").read_text())
    if verification.get("completed_scenes") != 100 or verification.get("errors") or source_manifest.get("recognition_profile") != "E_noD" or source_manifest.get("roi_boundary_mode") != "front_edge_parallel_v2" or source_manifest.get("original_ON") is not True:
        raise ValueError("Saved recognition provenance is incomplete or is not E_noD/v2/original_ON")
    output = (args.output or (root / "iou_evaluation" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_v2_new_gt")).resolve()
    if output.exists():
        raise FileExistsError(f"Output exists; a fresh run directory is required: {output}")
    if source in output.parents or output == source:
        raise ValueError("Output must be separate from saved recognition")

    zip_hashes = {name: sha256(root / name) for name in CONDITIONS.values()}
    code_hash = sha256(Path(__file__))
    records: list[dict] = []
    matching: list[dict] = []
    prepared: list[dict] = []
    source_hashes: dict[str, dict] = {}
    # Complete all correspondence, semantic, and provenance checks before any
    # score is calculated or an output directory is created.
    for condition, archive_name in CONDITIONS.items():
        with ZipFile(root / archive_name) as z:
            names = set(z.namelist())
            expected = {f"{category}/{i:04d}.png" for category in ("JPEGImages", "SegmentationClass", "SegmentationObject") for i in range(1, 51)}
            if not expected <= names or len([n for n in names if n.startswith("JPEGImages/")]) != 50:
                raise ValueError(f"Unexpected GT archive contents: {archive_name}")
            labelmap = z.read("labelmap.txt").decode("utf-8")
            for label, color in EXPECTED_LABELS.items():
                if f"{label}:{','.join(map(str, color))}::" not in labelmap:
                    raise ValueError(f"Unexpected label/color mapping in {archive_name}: {label}")
            listed = z.read("ImageSets/Segmentation/default.txt").decode().splitlines()
            if listed != [f"{i:04d}" for i in range(1, 51)]:
                raise ValueError(f"Unexpected GT image set: {archive_name}")
            for i in range(1, 51):
                sid = f"{i:04d}"
                key = f"{condition}_scene_{sid}"
                scene = source / condition / f"scene_{sid}"
                complete = json.loads((scene / "complete.json").read_text())
                view = complete["new_selected_view"]
                if complete["condition"] != condition or complete["scene_id"] != sid or complete["final_mask_stage"] != "after_selected_triangular_space_mask_correction":
                    raise ValueError(f"Scene provenance mismatch: {key}")
                if not view.startswith("view"):
                    raise ValueError(f"Invalid selected view: {key}")
                metadata_path = scene / view / "recognition/storage_recognition_metadata.json"
                metadata = json.loads(metadata_path.read_text())["inference_metadata"]["enod_profile"]
                if metadata["method"] != "E_noD" or metadata["roi_boundary_mode"] != "front_edge_parallel_v2" or metadata["candidate_bottom_extrapolation"] != "original_ON":
                    raise ValueError(f"Per-view recognition mode mismatch: {key}/{view}")
                archive_rgb_name = f"JPEGImages/{sid}.png"
                gt_class_name = f"SegmentationClass/{sid}.png"
                gt_object_name = f"SegmentationObject/{sid}.png"
                archive_rgb = read_zip_image(z, archive_rgb_name)
                selected_rgb_path = source / "selected_img" / f"{key}.png"
                selected_rgb = read_rgb(selected_rgb_path)
                recognition_rgb_path = scene / view / "recognition/input_rgb.npy"
                recognition_rgb = np.load(recognition_rgb_path, mmap_mode="r")
                pixel_exact = archive_rgb.shape == selected_rgb.shape == recognition_rgb.shape and np.array_equal(archive_rgb, selected_rgb) and np.array_equal(archive_rgb, recognition_rgb)
                if not pixel_exact or archive_rgb.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
                    raise ValueError(f"GT/selected/recognition RGB mismatch: {key}/{view}")
                gt_class = read_zip_image(z, gt_class_name)
                gt_object = read_zip_image(z, gt_object_name)
                if gt_class.shape != archive_rgb.shape or gt_object.shape != archive_rgb.shape:
                    raise ValueError(f"GT mask coordinate mismatch: {key}")
                allowed = np.zeros(gt_class.shape[:2], dtype=bool)
                label_counts = {}
                for label, color in EXPECTED_LABELS.items():
                    pixels = np.all(gt_class == color, axis=2)
                    allowed |= pixels
                    label_counts[label] = int(pixels.sum())
                if not allowed.all():
                    raise ValueError(f"Unexpected GT class color: {key}")
                gt = np.all(gt_class == EXPECTED_LABELS[args.effective_label], axis=2)
                object_support = np.any(gt_object != 0, axis=2)
                if not np.array_equal(gt, object_support):
                    raise ValueError(f"GT object/class support mismatch or multiple annotated labels: {key}")
                if not gt.any():
                    raise ValueError(f"Approved GT class is empty: {key}")
                pred_path = source / "selected_mask" / f"{key}.png"
                vertical_scene = source / "same_code_vertical_control" / condition / f"scene_{sid}"
                vertical_path = vertical_scene / "final_space_mask.png"
                vertical_complete = json.loads((vertical_scene / "complete.json").read_text())
                if vertical_complete["condition"] != condition or vertical_complete["scene_id"] != sid or vertical_complete["view_id"] != view or vertical_complete["status"] != "ok":
                    raise ValueError(f"Vertical same-image provenance mismatch: {key}")
                vertical_recognition = vertical_scene / "recognition_vertical"
                vertical_metadata = json.loads((vertical_recognition / "storage_recognition_metadata.json").read_text())["inference_metadata"]["enod_profile"]
                if vertical_metadata["method"] != "E_noD" or vertical_metadata["roi_boundary_mode"] != "vertical" or vertical_metadata["candidate_bottom_extrapolation"] != "original_ON":
                    raise ValueError(f"Vertical recognition mode mismatch: {key}")
                if not np.array_equal(archive_rgb, np.load(vertical_recognition / "input_rgb.npy", mmap_mode="r")):
                    raise ValueError(f"Vertical recognition RGB mismatch: {key}")
                if not vertical_path.exists():
                    raise ValueError(f"Vertical mask missing: {key}")
                if pred_path.exists():
                    pred = read_binary(pred_path, gt.shape)
                    selected_view_pred = read_binary(scene / view / "final_space_mask.png", gt.shape)
                    if not np.array_equal(pred, selected_view_pred):
                        raise ValueError(f"Selected/selected-view final v2 mask mismatch: {key}")
                read_binary(vertical_path, gt.shape)
                source_hashes[key] = {
                    "selected_rgb_sha256": sha256(selected_rgb_path),
                    "recognition_rgb_sha256": sha256(recognition_rgb_path),
                    "v2_mask_sha256": sha256(pred_path) if pred_path.exists() else None,
                    "vertical_mask_sha256": sha256(vertical_path),
                    "complete_json_sha256": sha256(scene / "complete.json"),
                }
                prepared.append({"condition": condition, "scene_id": sid, "view_id": view, "archive": archive_name, "archive_rgb": archive_rgb_name, "gt_class": gt_class_name, "gt_object": gt_object_name, "selected_rgb": str(selected_rgb_path), "pred_path": str(pred_path), "vertical_path": str(vertical_path), "label_counts": label_counts})
                matching.append({"condition": condition, "scene_id": sid, "view_id": view, "archive": archive_name, "archive_rgb": archive_rgb_name, "selected_rgb": str(selected_rgb_path), "recognition_rgb": str(recognition_rgb_path), "rgb_pixel_exact": True, "rgb_size": "1280x720", "gt_class_mask": gt_class_name, "gt_object_mask": gt_object_name, "mask_coordinate_exact": True, "gt_effective_label": args.effective_label, "gt_area_px": int(gt.sum()), "gt_storage_space_label_area_px": label_counts["storage space"], "gt_book_spine_label_area_px": label_counts["book spine"], "object_class_support_exact": True, "v2_final_mask_stage": complete["final_mask_stage"], "vertical_same_view_verified": True, "status": "matched"})

    if len(prepared) != 100:
        raise ValueError(f"Expected 100 prepared scenes, got {len(prepared)}")
    output.mkdir(parents=True)
    for row in prepared:
        condition, sid, view, archive_name = row["condition"], row["scene_id"], row["view_id"], row["archive"]
        key = f"{condition}_scene_{sid}"
        with ZipFile(root / archive_name) as z:
            rgb = read_zip_image(z, row["archive_rgb"])
            gt = np.all(read_zip_image(z, row["gt_class"]) == EXPECTED_LABELS[args.effective_label], axis=2)
        pred_path = Path(row["pred_path"])
        status = "evaluated" if pred_path.exists() else "recognition_failure"
        pred = read_binary(pred_path, gt.shape) if pred_path.exists() else np.zeros_like(gt)
        vertical = read_binary(Path(row["vertical_path"]), gt.shape)
        v2_score, intersection, union = iou(gt, pred)
        vertical_score, vertical_intersection, vertical_union = iou(gt, vertical)
        rel_comparison = Path("comparison") / condition / f"scene_{sid}.png"
        comparison_path = output / rel_comparison
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        compose(rgb, gt, pred, f"{condition} scene_{sid} {view} | IoU={v2_score:.6f}").save(comparison_path)
        (output / "gt_masks" / condition).mkdir(parents=True, exist_ok=True)
        (output / "predicted_masks" / condition).mkdir(parents=True, exist_ok=True)
        Image.fromarray((gt * 255).astype(np.uint8)).save(output / "gt_masks" / condition / f"scene_{sid}.png")
        Image.fromarray((pred * 255).astype(np.uint8)).save(output / "predicted_masks" / condition / f"scene_{sid}.png")
        record = {
            "condition": condition, "scene_id": sid, "view_id": view, "status": status,
            "v2_iou": v2_score, "vertical_iou": vertical_score, "v2_minus_vertical_iou": v2_score - vertical_score,
            "gt_area_px": int(gt.sum()), "v2_area_px": int(pred.sum()), "vertical_area_px": int(vertical.sum()),
            "v2_intersection_px": intersection, "v2_union_px": union,
            "vertical_intersection_px": vertical_intersection, "vertical_union_px": vertical_union,
            "comparison_path": str(comparison_path), "gt_mask_path": str(output / "gt_masks" / condition / f"scene_{sid}.png"),
            "predicted_mask_path": str(output / "predicted_masks" / condition / f"scene_{sid}.png"),
            "source_v2_mask": str(pred_path), "source_vertical_mask": str(row["vertical_path"]),
        }
        records.append(record)
        if len(records) % 10 == 0:
            write_csv(output / "per_scene_iou.csv", records)
            print(f"Evaluated {len(records)}/100 scenes", flush=True)

    write_csv(output / "per_scene_iou.csv", records)
    write_csv(output / "gt_matching.csv", matching)
    write_csv(output / "accuracy_comparison.csv", [{k: r[k] for k in ("condition", "scene_id", "view_id", "status", "vertical_iou", "v2_iou", "v2_minus_vertical_iou", "gt_area_px", "vertical_area_px", "v2_area_px")} for r in records])
    summary = [stats([r for r in records if r["condition"] == condition], condition) for condition in CONDITIONS]
    summary.append(stats(records, "all_100"))
    write_csv(output / "summary.csv", summary)
    for condition in CONDITIONS:
        subset = sorted((r for r in records if r["condition"] == condition and r["status"] in ("evaluated", "recognition_failure")), key=lambda r: (r["v2_iou"], r["scene_id"]))
        write_csv(output / condition / "iou_ranking.csv", [{"rank": rank, **row} for rank, row in enumerate(subset, 1)])
        contact_sheet([r for r in records if r["condition"] == condition], output / "contact_sheets" / f"{condition}_all_50.png", f"{condition}: all 50 scenes")
        contact_sheet(subset, output / "contact_sheets" / f"{condition}_bottom_10.png", f"{condition}: lowest 10 IoU", limit=10)
    all_ranked = sorted((r for r in records if r["status"] in ("evaluated", "recognition_failure")), key=lambda r: (r["v2_iou"], r["condition"], r["scene_id"]))
    write_csv(output / "iou_ranking.csv", [{"rank": rank, **row} for rank, row in enumerate(all_ranked, 1)])
    for archive_name, baseline in zip_hashes.items():
        if sha256(root / archive_name) != baseline:
            raise ValueError(f"Input GT archive changed during evaluation: {archive_name}")
    for key, hashes in source_hashes.items():
        condition, sid = key.rsplit("_scene_", 1)
        scene = source / condition / f"scene_{sid}"
        paths = {
            "selected_rgb_sha256": source / "selected_img" / f"{key}.png",
            "recognition_rgb_sha256": scene / json.loads((scene / "complete.json").read_text())["new_selected_view"] / "recognition/input_rgb.npy",
            "v2_mask_sha256": source / "selected_mask" / f"{key}.png",
            "vertical_mask_sha256": source / "same_code_vertical_control" / condition / f"scene_{sid}" / "final_space_mask.png",
            "complete_json_sha256": scene / "complete.json",
        }
        for field, path in paths.items():
            if (sha256(path) if path.exists() else None) != hashes[field]:
                raise ValueError(f"Source artifact changed during evaluation: {key}/{field}")
    manifest = {
        "evaluation_type": "formal_storage_iou_v2_new_gt", "created_at": datetime.now().isoformat(),
        "source_recognition_root": str(source), "recognition_profile": "E_noD",
        "roi_boundary_mode": "front_edge_parallel_v2", "candidate_bottom_extrapolation": "original_ON",
        "final_mask_stage": "after_selected_triangular_space_mask_correction",
        "comparison_mode": "vertical same-code same-view control",
        "gt_archives": {name: {"path": str(root / name), "sha256": value} for name, value in zip_hashes.items()},
        "gt_format": "CVAT Pascal VOC segmentation PNG",
        "gt_labels": {name: list(color) for name, color in EXPECTED_LABELS.items()},
        "gt_effective_label": args.effective_label, "gt_approval_note": args.approval_note,
        "gt_policy": "all pixels of the approved class in SegmentationClass; no component selection or geometric modifications",
        "rgb_pixel_exact_count": 100, "scene_count": 100,
        "evaluation_code": str(Path(__file__).resolve()), "evaluation_code_sha256": code_hash,
        "source_run_manifest_sha256": sha256(source / "run_manifest.json"),
        "source_verification_sha256": sha256(source / "verification.json"),
        "source_artifact_sha256": source_hashes,
        "hardware_used": False, "recognition_rerun": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# New GT evaluation of E_noD front_edge_parallel_v2 storage recognition", "",
        f"Output: `{output}`", "",
        "## GT interpretation", "",
        f"CVAT Pascal VOC segmentation ZIPs, 50 images per condition, RGB and both masks 1280x720. Effective class: `{args.effective_label}` ({EXPECTED_LABELS[args.effective_label]}).",
        f"Approval: {args.approval_note}",
        "All pixels of the effective class were retained. No smoothing, morphology, ROI clipping, or component selection was performed.",
        "All 100 archive RGB images match the selected and recognition RGB images pixel-for-pixel. The object and class mask support agree for every scene.", "",
        "## Summary", "",
        "| Condition | Evaluated | Failures | Unevaluable | Mean | Min (scene/view) | Max | Median | Population SD | Vertical mean on same GT |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(f"| {s['condition']} | {s['evaluated_count']} | {s['recognition_failure_count']} | {s['unevaluable_count']} | {s['mean_iou']:.6f} | {s['minimum_iou']:.6f} (scene_{s['minimum_scene_id']}/{s['minimum_view_id']}) | {s['maximum_iou']:.6f} | {s['median_iou']:.6f} | {s['population_std_iou']:.6f} | {s['vertical_mean_iou_common']:.6f} |")
    lines += ["", "The vertical comparison uses the same new GT and the same selected images. A difference between old-GT and new-GT scores is not an algorithm improvement measure.", "",
              "## Lowest IoU scenes", "", "| Rank | Condition | Scene | View | v2 IoU | vertical IoU |", "|---:|---|---|---|---:|---:|"]
    for index, row in enumerate(all_ranked[:10], 1):
        lines.append(f"| {index} | {row['condition']} | scene_{row['scene_id']} | {row['view_id']} | {row['v2_iou']:.6f} | {row['vertical_iou']:.6f} |")
    lines += ["", "## Outputs", "", "`per_scene_iou.csv`, `summary.csv`, `accuracy_comparison.csv`, `gt_matching.csv`, `iou_ranking.csv`, `comparison/`, `contact_sheets/`, `gt_masks/`, and `predicted_masks/`.", "",
              "Input ZIPs and saved recognition results were read only; their hashes were verified again after evaluation. No camera or robot connection was made.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summary}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
