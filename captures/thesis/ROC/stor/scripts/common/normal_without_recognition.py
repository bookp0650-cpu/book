#!/usr/bin/env python3
"""Offline batch entry for normal one-view SAM3 Without recognition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from detection.pro_handbook.sam_py_demo.Storage_SAM3 import (
    run_saved_rgbd_without_held_book,
)
from storage.planner import evaluate_storage_capture_candidate

from storage_roc_common import now_iso, write_json_atomic
from storage_roc_pipeline import _validate_condition_isolation


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def run_manifest(manifest_path: Path, output_root: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes = payload.get("scenes") if isinstance(payload, dict) else payload
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("manifest must be a nonempty list or {'scenes': [...]}")
    output_root.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    for index, scene in enumerate(scenes, start=1):
        scene_id = str(scene.get("scene_id", f"scene_{index:03d}"))
        scene_dir = output_root / scene_id
        if scene_dir.exists():
            raise FileExistsError(scene_dir)
        base = manifest_path.parent
        record: dict[str, Any] = {
            "scene_id": scene_id,
            "started_at": now_iso(),
            "robot_motion_executed": False,
            "camera_capture_executed": False,
            "ros_executed": False,
            "segmentation_source": "SAM3",
        }
        try:
            result = run_saved_rgbd_without_held_book(
                _resolve(base, scene["rgb_path"]),
                _resolve(base, scene["depth_path"]),
                _resolve(base, scene["camera_params_path"]),
                shot_dir=scene_dir,
            )
            isolation = _validate_condition_isolation(
                result[2], "without_held_book"
            )
            capture_pose = scene.get("capture_tcp_pose_mm_rad")
            candidate = None
            if capture_pose is not None:
                pose = tuple(float(value) for value in capture_pose)
                if len(pose) != 6 or not np.all(np.isfinite(pose)):
                    raise ValueError(
                        "capture_tcp_pose_mm_rad must contain six finite values"
                    )
                candidate = evaluate_storage_capture_candidate(
                    label=scene_id,
                    capture_index=1,
                    result=result,
                    capture_tcp_pose=pose,
                )
            record.update(
                {
                    "status": "computed",
                    "selected_space_id": result[2].get("selected_space_id"),
                    "space_candidate_count": result[2].get(
                        "space_candidate_count"
                    ),
                    "target_camera_m": np.asarray(result[1]).tolist(),
                    "book_bottom_side_width_px": result[2].get(
                        "book_bottom_side_width_px"
                    ),
                    "guide_edge_length_mm": result[2].get(
                        "guide_edge_length_mm"
                    ),
                    "physical_bottleneck_mm": (
                        candidate.physical_bottleneck_mm
                        if candidate is not None
                        else None
                    ),
                    "classification": (
                        candidate.decision.classification
                        if candidate is not None and candidate.decision is not None
                        else None
                    ),
                    "geometry_settings": result[2].get("geometry_settings"),
                    "condition_isolation": isolation,
                    "shot_dir": result[2].get("shot_dir"),
                }
            )
        except Exception as exc:
            scene_dir.mkdir(parents=True, exist_ok=True)
            record.update(
                {
                    "status": "failure",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
        record["finished_at"] = now_iso()
        write_json_atomic(scene_dir / "normal_without_summary.json", record)
        records.append(record)
    summary = {
        "manifest_path": str(manifest_path),
        "scene_count": len(records),
        "computed_count": sum(item["status"] == "computed" for item in records),
        "failure_count": sum(item["status"] == "failure" for item in records),
        "normal_route": "one_view_sam3_without_held_book_saved_rgbd",
        "records": records,
        "finished_at": now_iso(),
    }
    write_json_atomic(output_root / "normal_without_batch_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run normal one-view SAM3 Without-Held-Book recognition on saved RGB-D"
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    summary = run_manifest(args.manifest, args.output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failure_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
