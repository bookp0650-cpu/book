#!/usr/bin/env python3
"""SAM3 refined recognition with only the terminal width changed to SAM2 style."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from contextlib import contextmanager, ExitStack
from threading import Event
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import get_book_points_no_mask_merge_no_side_filter as stable
from .get_book_points_sam3_refined_median_depth_storage import (
    CAPTURES_DIR,
    run_capture_and_pca_offline_sam3_refined_median_depth,
)
from .modules.sam2_compatible_geometry import (
    DEFAULT_MASK_PCA_WIDTH_MODE,
    estimate_sam2_compatible_geometry,
)


VARIANT = "sam3_refined_sam2_width"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_ply_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        for line in stream:
            if line.strip() == b"end_header":
                break
        else:
            raise ValueError(f"Missing PLY header: {path}")
        points = np.loadtxt(stream, dtype=np.float64, usecols=(0, 1, 2))
    return np.atleast_2d(points)[:, :3]


def run_capture_and_pca_offline_sam3_refined_sam2_width(
    query,
    shot_dir,
    sam_device="gpu",
    *,
    intr=None,
    depth_scale=None,
    depth_merge_tolerance_raw=30,
    mask_width_mode=DEFAULT_MASK_PCA_WIDTH_MODE,
    selected_mask_override=None,
    target_height_m=0.075,
    depth_processing_mode="legacy",
    depth_quality_session=None,
    ocr_threshold=40,
    selection_mode="rightmost",
):
    """Run current refine-only recognition, replacing only its returned width."""
    shot_dir = Path(shot_dir).expanduser().resolve()
    from .modules.measured_depth import validate_mode, clean_depth, DepthQualityError
    validate_mode(depth_processing_mode)
    quality_kwargs = {}
    if depth_processing_mode == "measured_only":
        if depth_quality_session is None:
            raise DepthQualityError("measured_only requires a verified camera quality session")
        quality_kwargs = dict(depth_processing_mode=depth_processing_mode,
                              depth_quality_session=depth_quality_session)
    t0 = perf_counter()
    base = run_capture_and_pca_offline_sam3_refined_median_depth(
        query,
        shot_dir,
        sam_device=sam_device,
        mode="refine_only",  #"refine_and_median_flatten",
        intr=intr,
        depth_scale=depth_scale,
        depth_merge_tolerance_raw=depth_merge_tolerance_raw,
        selected_mask_override=selected_mask_override,
        target_height_m=target_height_m,
        ocr_threshold=ocr_threshold,
        selection_mode=selection_mode,
        **quality_kwargs,
    )

    mask_path = shot_dir / "selected_mask_refined.png"
    pca_path = shot_dir / "pointcloud_sent_to_pca.ply"
    t1 = perf_counter()
    # Only read completed files from this capture. Keep SDK calls on the caller.
    with ThreadPoolExecutor(max_workers=3) as pool:
        rgb_job = pool.submit(cv2.imread, str(shot_dir / "after_init_rgb.png"), cv2.IMREAD_COLOR)
        mask_job = pool.submit(cv2.imread, str(mask_path), cv2.IMREAD_GRAYSCALE)
        hash_job = pool.submit(_sha256, pca_path)
        mask_sha = _sha256(mask_path)
        depth = np.load(shot_dir / "refine_only_median_depth_filter_depth_masked.npy",
                        allow_pickle=False)
        points = _read_ply_xyz(pca_path)
        mask, rgb, pca_sha = mask_job.result(), rgb_job.result(), hash_job.result()
    if mask is None or rgb is None:
        raise FileNotFoundError("refined mask or RGB output is missing")
    t2 = perf_counter()
    if depth_processing_mode == "measured_only":
        checked, _, _ = clean_depth(depth, depth_scale, depth_quality_session.config)
        if not np.array_equal(checked, depth):
            raise DepthQualityError("invalid depth reached width calculation")
    camera = _load_json(shot_dir / "camera_params.json")
    refinement = _load_json(shot_dir / "mask_refinement_result.json")
    # OCR geometry remains available for mask refinement and diagnostics, but
    # final image-width measurement must use all pixels of the refined mask.
    ocr_axis = refinement.get("axis_uv")
    current = {
        "roll_rad": float(base["roll_rad"]),
        "width_mm": float(base["pred_book_width_mm"]),
        "target_point_m": list(base["point_3d"]),
        "target_pixel": list(base["target_uv"]),
    }
    t3 = perf_counter()
    width_geometry = estimate_sam2_compatible_geometry(
        mask > 0,
        rgb,
        depth,
        points,
        camera,
        selected_axis=None,
        use_mask_pca_axis=True,
        diagnostic_ocr_axis=ocr_axis,
        mask_width_mode=mask_width_mode,
        current_geometry=current,
        geometry_mode="sam2_width_only",
        debug_dir=shot_dir / "sam2_width_debug",
    )
    t4 = perf_counter()
    width_mm = float(width_geometry["width"]["width_mm"])

    # Width-only contract: these values are copied directly from the current
    # refine-only path and are never replaced by compatibility candidates.
    result = dict(base)
    result.update(
        {
            "variant": VARIANT,
            "pred_book_width_mm": width_mm,
            "width_info": width_geometry["width"],
            "width_method": "sam2_compatible_width_only",
            "mask_width_mode": mask_width_mode,
            "current_sam3_width_mm": float(base["pred_book_width_mm"]),
            "roll_rad": float(base["roll_rad"]),
            "point_3d": list(base["point_3d"]),
            "target_uv": list(base["target_uv"]),
            "width_input_mask": "selected_mask_refined.png",
            "selected_width_axis_source": width_geometry[
                "selected_width_axis_source"
            ],
            "mask_pca_axis_uv": width_geometry["mask_pca_axis_uv"],
            "mask_pca_axis_angle_deg": width_geometry[
                "mask_pca_axis_angle_deg"
            ],
            "mask_pca_eigenvalues": width_geometry["mask_pca_eigenvalues"],
            "mask_pca_eigenvalue_ratio": width_geometry[
                "mask_pca_eigenvalue_ratio"
            ],
            "mask_pca_pixel_count": width_geometry["mask_pca_pixel_count"],
            "ocr_axis_uv": width_geometry["ocr_axis_uv"],
            "ocr_axis_angle_deg": width_geometry["ocr_axis_angle_deg"],
            "ocr_mask_axis_angle_diff_deg": width_geometry[
                "ocr_mask_axis_angle_diff_deg"
            ],
            "pixel_width": width_geometry["pixel_width"],
            "width_mm": width_geometry["width_mm"],
            "invariance": {
                "refined_mask_sha256_before_width": mask_sha,
                "refined_mask_sha256_after_width": _sha256(mask_path),
                "pca_pointcloud_sha256_before_width": pca_sha,
                "pca_pointcloud_sha256_after_width": _sha256(pca_path),
                "roll_difference_rad": 0.0,
                "target_point_difference_mm": 0.0,
            },
        }
    )
    if (
        result["invariance"]["refined_mask_sha256_before_width"]
        != result["invariance"]["refined_mask_sha256_after_width"]
        or result["invariance"]["pca_pointcloud_sha256_before_width"]
        != result["invariance"]["pca_pointcloud_sha256_after_width"]
    ):
        raise RuntimeError("width calculation modified a protected recognition artifact")
    if depth_processing_mode == "measured_only":
        depth_quality_session.complete(result)
        result.update(success=True, depth_processing_mode=depth_processing_mode)
    _save_json(shot_dir / "sam3_refined_sam2_width_result.json", result)
    _save_json(shot_dir / "offline_recognition_result.json", result)
    print(f"[CONTAINER TIMING] SAM3+refine+PCA={t1-t0:.3f}s "
          f"read={t2-t1:.3f}s depth_check+metadata={t3-t2:.3f}s "
          f"width+debug={t4-t3:.3f}s verify+save={perf_counter()-t4:.3f}s", flush=True)
    return result


@contextmanager
def container_camera_warmup():
    """Own one pipeline until the first recognition attempt returns or fails."""
    from .modules.measured_depth import MeasuredDepthSession
    stop = Event()
    stack = ExitStack()

    def start():
        t0 = perf_counter()
        folder = CAPTURES_DIR / datetime.now().astimezone().strftime(
            "%Y%m%d_%H%M%S_live_sam3_refined_sam2_width")
        folder.mkdir(parents=True, exist_ok=False)
        session = stack.enter_context(MeasuredDepthSession(folder))
        print(f"[P7 CAMERA] opened in {perf_counter()-t0:.3f}s", flush=True)
        # Drain the SDK queue during motion. No images enter the quality window.
        while not stop.wait(.04):
            session.pipe.poll_for_frames()
        return session

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="p7_rgbd") as pool:
        task = pool.submit(start)

        @contextmanager
        def acquire():
            stop.set()
            try:
                with stack:
                    session = task.result()
                    # Discard a queued pair and a possible in-flight exposure.
                    for _ in range(2):
                        session.pipe.wait_for_frames(3000)
                    print("[P7 CAMERA] fresh reference window starts", flush=True)
                    yield session
            finally:
                stack.close()

        try:
            yield acquire
        finally:
            stop.set()
            try:
                task.result()
            except Exception as exc:
                print(f"[P7 CAMERA] startup failed: {exc}", flush=True)
            finally:
                stack.close()


def run_capture_and_pca_sam3_refined_sam2_width(
    query,
    sam_device="gpu",
    *,
    shot_dir=None,
    warm_camera=None,
    mask_width_mode=DEFAULT_MASK_PCA_WIDTH_MODE,
    target_height_m=0.075,
    depth_processing_mode="legacy",
    depth_quality_config=None,
    ocr_threshold=40,
    selection_mode="rightmost",
):
    """Live-compatible API; capture once, then run the offline width-only path."""
    from .modules.measured_depth import validate_mode, MeasuredDepthSession
    validate_mode(depth_processing_mode)
    if warm_camera is not None:
        if depth_processing_mode != "measured_only" or shot_dir is not None or depth_quality_config is not None:
            raise ValueError("Warm camera requires default measured_only session")
    else:
        if shot_dir is None:
            stem = datetime.now().astimezone().strftime(
                "%Y%m%d_%H%M%S_live_sam3_refined_sam2_width"
            )
            shot_dir = CAPTURES_DIR / stem
        shot_dir = Path(shot_dir).expanduser().resolve()
        shot_dir.mkdir(parents=True, exist_ok=False)
    if depth_processing_mode == "measured_only":
        start = perf_counter()
        camera = (warm_camera() if warm_camera is not None else
                  MeasuredDepthSession(shot_dir, config=depth_quality_config))
        with camera as session:
            shot_dir = session.path.resolve()
            opened = perf_counter()
            _, _, intr, depth_scale = session.prepare_reference()
            ready = perf_counter()
            result = run_capture_and_pca_offline_sam3_refined_sam2_width(
                query, shot_dir, sam_device=sam_device, intr=intr,
                depth_scale=depth_scale, mask_width_mode=mask_width_mode,
                target_height_m=target_height_m,
                depth_processing_mode=depth_processing_mode,
                depth_quality_session=session,
                ocr_threshold=ocr_threshold,
                selection_mode=selection_mode,
            )
            processed = perf_counter()
        end = perf_counter()
        print(f"[CONTAINER TIMING] session={opened-start:.3f}s reference={ready-opened:.3f}s "
              f"processing={processed-ready:.3f}s close={end-processed:.3f}s total={end-start:.3f}s", flush=True)
        return (float(result["roll_rad"]), np.asarray(result["point_3d"], dtype=float),
                float(result["pred_book_width_mm"]), shot_dir)
    _, _, intr, depth_scale, _ = (
        stable.capture_rgbd_once_no_mask_merge_no_side_filter(shot_dir)
    )
    selected_mask_override = None
    result = run_capture_and_pca_offline_sam3_refined_sam2_width(
        query,
        shot_dir,
        sam_device=sam_device,
        intr=intr,
        depth_scale=depth_scale,
        mask_width_mode=mask_width_mode,
        selected_mask_override=selected_mask_override,
        target_height_m=target_height_m,
        ocr_threshold=ocr_threshold,
        selection_mode=selection_mode,
    )
    return (
        float(result["roll_rad"]),
        np.asarray(result["point_3d"], dtype=float),
        float(result["pred_book_width_mm"]),
        shot_dir,
    )
