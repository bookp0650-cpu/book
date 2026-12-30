"""ROC-only book-spine inference and non-held-spine RANSAC plane fitting."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from detection.pro_handbook.sam3_runtime.service.client import Sam3BatchInfer
from detection.pro_handbook.sam_py_demo import Storage_rev as legacy_geometry


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = PROJECT_ROOT / "detection/pro_handbook/sam3_runtime"
SERVICE_PYTHON = RUNTIME_DIR / ".venv/bin/python"
SERVICE_MODULE = "detection.pro_handbook.thesis.roc_sam3_spine_service"
DEFAULT_ENDPOINT = "http://127.0.0.1:8766"
READY_TIMEOUT_SECONDS = 120.0
HELD_EXPECTED_CENTER_X_RATIO = 0.58
HELD_CENTER_X_RATIO_MIN = 0.52
HELD_CENTER_X_RATIO_MAX = 0.63
HELD_MIN_HEIGHT_RATIO = 0.75


@dataclass(frozen=True)
class SpineInstances:
    masks: np.ndarray
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    instance_ids: np.ndarray

    @property
    def count(self) -> int:
        return int(self.masks.shape[0])


def _health(endpoint: str, timeout: float = 1.0) -> tuple[bool, dict[str, Any] | None]:
    try:
        with urllib.request.urlopen(endpoint.rstrip("/") + "/health", timeout=timeout) as response:
            payload = json.load(response)
        return bool(
            payload.get("ready")
            and "roc_book_spine_only" in payload.get("capabilities", [])
        ), payload
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            try:
                return False, json.load(exc)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return False, None
        return False, None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return False, None


class RocSpineServiceSession:
    """Own one ROC-only service process and never reuse a dual-model service."""

    def __init__(self, endpoint: str | None = None, ready_timeout: float = READY_TIMEOUT_SECONDS):
        self.endpoint = endpoint or os.getenv("ROC_SAM3_SPINE_ENDPOINT", DEFAULT_ENDPOINT)
        self.ready_timeout = float(ready_timeout)
        self.process: subprocess.Popen | None = None
        self.started_by_this_process = False
        self.started_during_session = False
        self.used_preexisting_ready_service = False
        self.health_payload: dict[str, Any] | None = None

    def ensure_ready(self) -> dict[str, Any]:
        ready, payload = _health(self.endpoint)
        if ready:
            self.used_preexisting_ready_service = True
            self.health_payload = payload
            return payload or {}
        if payload and payload.get("ready"):
            raise RuntimeError(
                "service endpoint is occupied by a non-ROC SAM3 service: "
                f"{self.endpoint} capabilities={payload.get('capabilities', [])}"
            )
        if not SERVICE_PYTHON.is_file():
            raise RuntimeError(f"SAM3 service Python is missing: {SERVICE_PYTHON}")
        port = int(self.endpoint.rsplit(":", 1)[1])
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(PROJECT_ROOT), environment.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["ROC_SAM3_SPINE_PORT"] = str(port)
        cuda_122 = "/usr/local/cuda-12.2/lib64"
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            part
            for part in environment.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if part and part != cuda_122
        )
        self.process = subprocess.Popen(
            [str(SERVICE_PYTHON), "-m", SERVICE_MODULE],
            cwd=str(PROJECT_ROOT),
            env=environment,
        )
        self.started_by_this_process = True
        self.started_during_session = True
        deadline = time.monotonic() + self.ready_timeout
        last_payload = payload
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    "ROC spine-only SAM3 service exited during startup: "
                    f"code={self.process.returncode}"
                )
            ready, last_payload = _health(self.endpoint)
            if ready:
                self.health_payload = last_payload
                return last_payload or {}
            time.sleep(0.5)
        self.stop_if_owned()
        raise TimeoutError(
            f"ROC spine-only SAM3 service was not ready within {self.ready_timeout:.0f}s: "
            f"{None if last_payload is None else last_payload.get('error')}"
        )

    def stop_if_owned(self) -> bool:
        if not self.started_by_this_process or self.process is None:
            return False
        self.process.terminate()
        try:
            self.process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5.0)
        self.started_by_this_process = False
        self.process = None
        return True

    def __enter__(self) -> "RocSpineServiceSession":
        self.ensure_ready()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.stop_if_owned()
        return False


def _infer_once(rgb_bgr: np.ndarray, endpoint: str) -> tuple[SpineInstances, dict[str, Any]]:
    client = Sam3BatchInfer(endpoint=endpoint, prompt="book spine")
    masks, records = client.infer_masks(
        Image.fromarray(np.asarray(rgb_bgr, dtype=np.uint8)[..., ::-1], mode="RGB")
    )
    mask_array = np.asarray(masks, dtype=bool)
    if mask_array.size == 0:
        mask_array = np.zeros((0, *rgb_bgr.shape[:2]), dtype=bool)
    boxes = np.asarray(
        [
            [item["box"]["x1"], item["box"]["y1"], item["box"]["x2"], item["box"]["y2"]]
            for item in records
        ],
        dtype=np.float32,
    ).reshape(-1, 4)
    scores = np.asarray([item["score"] for item in records], dtype=np.float32)
    return (
        SpineInstances(
            masks=mask_array,
            boxes_xyxy=boxes,
            scores=scores,
            instance_ids=np.arange(1, len(mask_array) + 1, dtype=np.int32),
        ),
        dict(client.last_metadata or {}),
    )


def detect_held_book_spines(instances: SpineInstances) -> list[dict[str, Any]]:
    """Reproduce the current 1006 position/height ranking for ROC plane exclusion."""
    masks = np.asarray(instances.masks, dtype=bool)
    image_height, image_width = masks.shape[1:]
    records: list[dict[str, Any]] = []
    for index, mask in enumerate(masks):
        ys, xs = np.where(mask)
        if xs.size == 0:
            records.append(
                {"instance_index": index, "is_held_book": False, "reason": "empty_mask"}
            )
            continue
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        center_x_ratio = (x_min + x_max + 1) / (2.0 * max(image_width, 1))
        height_ratio = (y_max - y_min + 1) / max(image_height, 1)
        x_min_ratio = x_min / max(image_width, 1)
        x_max_ratio = (x_max + 1) / max(image_width, 1)
        band_overlap = max(
            0.0,
            min(x_max_ratio, HELD_CENTER_X_RATIO_MAX)
            - max(x_min_ratio, HELD_CENTER_X_RATIO_MIN),
        )
        candidate = bool(
            HELD_CENTER_X_RATIO_MIN <= center_x_ratio <= HELD_CENTER_X_RATIO_MAX
            and height_ratio >= HELD_MIN_HEIGHT_RATIO
        )
        records.append(
            {
                "instance_index": index,
                "instance_id": int(instances.instance_ids[index]),
                "score": float(instances.scores[index]),
                "is_held_book": False,
                "is_held_book_candidate": candidate,
                "reason": "held_book_candidate_not_ranked",
                "bbox_xyxy": [x_min, y_min, x_max + 1, y_max + 1],
                "center_x_ratio": float(center_x_ratio),
                "center_x_distance_ratio": abs(center_x_ratio - HELD_EXPECTED_CENTER_X_RATIO),
                "x_band_overlap_ratio": float(band_overlap),
                "height_ratio": float(height_ratio),
            }
        )
    candidates = [item for item in records if item.get("is_held_book_candidate")]
    selected = (
        max(
            candidates,
            key=lambda item: (
                float(item["x_band_overlap_ratio"]),
                -float(item["center_x_distance_ratio"]),
                float(item["height_ratio"]),
                float(item["score"]),
                -int(item["instance_index"]),
            ),
        )
        if candidates
        else None
    )
    for item in records:
        if item is selected:
            item["is_held_book"] = True
            item["reason"] = "x_position_candidate_selected"
        elif item.get("is_held_book_candidate"):
            item["reason"] = "x_position_candidate_not_selected"
        else:
            item["reason"] = "x_position_or_minimum_height_rule_not_matched"
    return records


def _deproject(intr: Any, u: int, v: int, depth_m: float) -> np.ndarray:
    try:
        import pyrealsense2 as rs

        return np.asarray(
            rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], float(depth_m)),
            dtype=np.float32,
        )
    except (ModuleNotFoundError, TypeError):
        coeffs = np.asarray(getattr(intr, "coeffs", []), dtype=np.float64)
        if coeffs.size and np.max(np.abs(coeffs)) > 1.0e-9:
            raise RuntimeError("pinhole fallback cannot deproject distorted intrinsics")
        return np.asarray(
            [
                (float(u) - float(intr.ppx)) / float(intr.fx) * depth_m,
                (float(v) - float(intr.ppy)) / float(intr.fy) * depth_m,
                depth_m,
            ],
            dtype=np.float32,
        )


def collect_non_held_spine_points(
    depth_u16: np.ndarray,
    intr: Any,
    depth_scale: float,
    instances: SpineInstances,
    held_indices: set[int],
    *,
    crop_y_min: int = 120,
    crop_y_max: int = 400,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    depth = np.asarray(depth_u16)
    masks = np.asarray(instances.masks, dtype=bool)
    if masks.ndim != 3 or masks.shape[1:] != depth.shape:
        raise ValueError(f"book spine mask/depth shape mismatch: {masks.shape} vs {depth.shape}")
    held = sorted(index for index in held_indices if 0 <= index < instances.count)
    shelf = [index for index in range(instances.count) if index not in set(held)]
    source = np.any(masks[shelf], axis=0) if shelf else np.zeros(depth.shape, dtype=bool)
    held_union = np.any(masks[held], axis=0) if held else np.zeros(depth.shape, dtype=bool)
    source &= ~held_union
    y0 = int(np.clip(crop_y_min, 0, depth.shape[0]))
    y1 = int(np.clip(crop_y_max, y0, depth.shape[0]))
    sample = np.zeros(depth.shape, dtype=bool)
    step = max(1, int(stride))
    sample[y0:y1:step, ::step] = True
    z = depth.astype(np.float32) * float(depth_scale)
    valid = (depth > 0) & (depth < 65535) & (z >= 0.1) & (z <= 1.5)
    pixels_y, pixels_x = np.where(source & sample & valid)
    pixels = np.column_stack((pixels_x, pixels_y)).astype(np.int32)
    points = np.asarray(
        [_deproject(intr, int(u), int(v), float(z[v, u])) for u, v in pixels],
        dtype=np.float32,
    ).reshape(-1, 3)
    return points, pixels, {
        "source": "non_held_book_spine_masks",
        "held_book_spine_indices": held,
        "shelf_book_spine_indices": shelf,
        "crop_y_range_half_open": [y0, y1],
        "stride": step,
        "source_mask_pixel_count": int(np.count_nonzero(source)),
        "valid_point_count": int(len(points)),
    }


def infer_non_held_spine_plane(
    rgb_bgr: np.ndarray,
    depth_u16: np.ndarray,
    intr: Any,
    depth_scale: float,
    *,
    held_book_present: bool,
    shot_dir: Path,
    timing_sink: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run exactly one spine inference and fit a required plane with no fallback."""
    started = time.perf_counter()
    session = RocSpineServiceSession()
    with session:
        instances, inference_metadata = _infer_once(rgb_bgr, session.endpoint)
    detections = detect_held_book_spines(instances) if held_book_present else []
    held_indices = {
        int(item["instance_index"])
        for item in detections
        if item.get("is_held_book")
    }
    if held_book_present and not held_indices:
        raise RuntimeError(
            "held-book ROC condition requires one held book-spine exclusion; "
            "the current 1006 position/height rule found none"
        )
    points, pixels, point_stats = collect_non_held_spine_points(
        depth_u16,
        intr,
        depth_scale,
        instances,
        held_indices,
    )
    plane, inliers = legacy_geometry.fit_plane_ransac(
        points,
        distance_threshold_m=0.01,
        max_iter=300,
        min_inliers=30,
        random_seed=0,
    )
    if plane is None:
        raise RuntimeError(
            "ROC storage requires a RANSAC plane from non-held book-spine masks: "
            f"valid_points={len(points)}"
        )
    shot_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        shot_dir / "roc_book_spine_ransac_points.npz",
        points=points,
        pixels=pixels,
        inlier_mask=inliers,
        plane=np.asarray(plane),
    )
    np.savez_compressed(
        shot_dir / "roc_book_spine_masks.npz",
        masks=instances.masks,
        boxes=instances.boxes_xyxy,
        scores=instances.scores,
    )
    overlay = np.asarray(rgb_bgr, dtype=np.uint8).copy()
    shelf_indices = point_stats["shelf_book_spine_indices"]
    if shelf_indices:
        union = np.any(instances.masks[shelf_indices], axis=0)
        overlay[union] = (
            0.55 * overlay[union].astype(np.float32)
            + 0.45 * np.asarray([0, 255, 255], dtype=np.float32)
        ).astype(np.uint8)
    cv2.imwrite(str(shot_dir / "roc_non_held_book_spine_overlay.png"), overlay)
    result = {
        "plane": np.asarray(plane, dtype=np.float64),
        "ransac_source": "non_held_book_spine_masks",
        "ransac_point_count": int(len(points)),
        "ransac_inlier_count": int(np.count_nonzero(inliers)),
        "book_spine_mask_count": instances.count,
        "book_end_mask_count": 0,
        "held_book_detection": detections,
        "held_book_spine_indices": sorted(held_indices),
        "held_book_exclusion_enabled": bool(held_book_present),
        "point_collection": point_stats,
        "sam3_inference_metadata": inference_metadata,
        "sam3_service_started_by_trial": session.started_during_session,
        "sam3_service_reused": session.used_preexisting_ready_service,
    }
    if timing_sink is not None:
        timing_sink["sam3_start_count"] = int(session.started_during_session)
        timing_sink["sam3_book_spine_inference_count"] = 1
        timing_sink["sam3_book_end_inference_count"] = 0
        timing_sink["sam3_inference_count"] = 1
        timing_sink["ocr_count"] = 0
        timing_sink["roc_spine_plane_time_s"] = time.perf_counter() - started
    return result


def intersect_pixel_ray_with_plane(
    pixel_xy: tuple[int, int], intr: Any, plane: np.ndarray
) -> np.ndarray:
    ray = _deproject(intr, int(pixel_xy[0]), int(pixel_xy[1]), 1.0).astype(np.float64)
    coefficients = np.asarray(plane, dtype=np.float64).reshape(4)
    denominator = float(np.dot(coefficients[:3], ray))
    if abs(denominator) <= 1.0e-12:
        raise RuntimeError("artificial target pixel ray is parallel to RANSAC plane")
    scale = -float(coefficients[3]) / denominator
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("artificial target pixel ray intersects behind the camera")
    return ray * scale
