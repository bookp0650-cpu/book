#!/usr/bin/env python3
"""Refresh saved v2 final overlays from exact RGB, final masks and target metadata.

This script reads completed offline artifacts only. It never runs recognition or
connects to a camera or robot. Every original overlay is backed up before any
overlay is replaced; every replacement is checked against a fresh render.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from offline_100test_storage_space_sam3 import render_final_space_overlay


ROOT = Path(__file__).resolve().parents[3] / "captures/thesis/stor"
DETAIL = ROOT / "front_edge_parallel_v2_detailed_evaluation"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
PROTECTED_NAMES = (
    "input_rgb.npy", "final_space_mask.png", "selected_space_mask.npz",
    "geometry_metadata.json", "selected_postcorrection.json",
    "final_space_target_point.png", "storage_masks.npz", "new_gt_mask.png",
    "new_gt_stage_diagnostics.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def target_and_style(shot: Path, selected: bool) -> tuple[object, float, int, bool]:
    if selected:
        correction = load_json(shot / "selected_postcorrection.json")
        if correction.get("final_mask_stage") != "after_selected_triangular_space_mask_correction":
            raise RuntimeError(f"Selected mask provenance is missing: {shot}")
        return correction.get("final_target_point_xy"), .55, 12, True
    geometry = shot / "geometry_metadata.json"
    if geometry.is_file():
        return load_json(geometry).get("first_target_px"), .45, 8, False
    return None, .45, 8, False


def inventory() -> list[dict]:
    views = []
    for condition in CONDITIONS:
        scenes = sorted((DETAIL / condition).glob("scene_*"))
        if len(scenes) != 50:
            raise RuntimeError(f"Expected 50 {condition} scenes; found {len(scenes)}")
        for scene in scenes:
            record = load_json(scene / "complete.json")
            selected_view = record["selected_view"]
            for view in sorted(record["views"]):
                shots = sorted((scene / view).glob("*/final_space_overlay.png"))
                if len(shots) != 1:
                    raise RuntimeError(f"Expected one final overlay in {scene / view}: {shots}")
                shot = shots[0].parent
                selected = view == selected_view
                target, alpha, radius, ring = target_and_style(shot, selected)
                rgb = np.load(shot / "input_rgb.npy", mmap_mode="r", allow_pickle=False)
                with Image.open(shot / "final_space_mask.png") as image:
                    mask_shape = image.size[::-1]
                with Image.open(shots[0]) as image:
                    overlay_shape = image.size[::-1]
                if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected RGB format: {shot}")
                if mask_shape != rgb.shape[:2] or overlay_shape != rgb.shape[:2]:
                    raise RuntimeError(f"Image/mask size mismatch: {shot}")
                if target is not None:
                    if len(target) != 2 or not all(np.isfinite(float(v)) for v in target):
                        raise RuntimeError(f"Invalid target point: {shot}: {target}")
                views.append({
                    "shot": shot, "condition": condition,
                    "scene_id": scene.name, "view_id": view,
                    "selected": selected, "target": target,
                    "alpha": alpha, "target_radius": radius, "target_ring": ring,
                })
    counts = Counter(v["condition"] for v in views)
    if counts != {"with_HeldBook": 106, "without_HeldBook": 101}:
        raise RuntimeError(f"Unexpected view counts: {counts}")
    if sum(v["selected"] for v in views) != 100:
        raise RuntimeError("Expected exactly 100 selected views")
    return views


def render(entry: dict) -> np.ndarray:
    shot = entry["shot"]
    rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
    with Image.open(shot / "final_space_mask.png") as image:
        mask = np.asarray(image.convert("L")) > 0
    return render_final_space_overlay(
        rgb, mask, entry["target"], alpha=entry["alpha"],
        target_radius=entry["target_radius"], target_ring=entry["target_ring"],
    )


def main() -> None:
    views = inventory()
    backup = ROOT / (
        "front_edge_parallel_v2_detailed_overlay_backup_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    backup.mkdir(exist_ok=False)
    protected = {}
    records = []
    # Complete the backup and hash baseline before replacing the first image.
    for entry in views:
        shot = entry["shot"]
        relative = shot.relative_to(DETAIL)
        original = shot / "final_space_overlay.png"
        saved = backup / relative / "final_space_overlay.png"
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, saved)
        original_hash = sha256(original)
        if sha256(saved) != original_hash:
            raise RuntimeError(f"Backup mismatch: {original}")
        protected[str(relative)] = {
            name: sha256(shot / name) for name in PROTECTED_NAMES
            if (shot / name).is_file()
        }
        records.append({
            "path": str(relative / "final_space_overlay.png"),
            "condition": entry["condition"],
            "scene_id": entry["scene_id"], "view_id": entry["view_id"],
            "selected_view": entry["selected"],
            "target_point_xy": entry["target"],
            "alpha": entry["alpha"],
            "target_radius": entry["target_radius"],
            "target_ring": entry["target_ring"],
            "original_sha256": original_hash,
        })
    for entry, record in zip(views, records):
        shot = entry["shot"]
        expected = render(entry)
        output = shot / "final_space_overlay.png"
        temporary = shot / "final_space_overlay.tmp.png"
        try:
            Image.fromarray(expected, mode="RGB").save(temporary)
            with Image.open(temporary) as image:
                if not np.array_equal(np.asarray(image.convert("RGB")), expected):
                    raise RuntimeError(f"PNG encode/decode changed pixels: {shot}")
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        record["updated_sha256"] = sha256(output)
        with Image.open(output) as image:
            if not np.array_equal(np.asarray(image.convert("RGB")), expected):
                raise RuntimeError(f"Final overlay pixel verification failed: {shot}")
        relative = shot.relative_to(DETAIL)
        after = {name: sha256(shot / name) for name in protected[str(relative)]}
        if after != protected[str(relative)]:
            raise RuntimeError(f"A protected input/mask/target changed: {shot}")
    manifest = {
        "source": str(DETAIL), "backup": str(backup),
        "updated_count": len(records),
        "updated_by_condition": dict(Counter(v["condition"] for v in views)),
        "selected_view_count": sum(v["selected"] for v in views),
        "views_with_target": sum(v["target"] is not None for v in views),
        "views_without_target": sum(v["target"] is None for v in views),
        "protected_files_verified_unchanged": sum(map(len, protected.values())),
        "rendering_rule": "saved input_rgb.npy + final_space_mask.png + saved final target point only",
        "records": records,
    }
    (backup / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
