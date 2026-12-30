"""Experiment-only capture provenance; copied capture operations and recognition API.
Recognition/filters/geometry are unchanged copies with private OCR ownership.
Capture source SHA256: ace18cf6e2756effd8d3d1e0c74c2ebe071110b5d8d20e99cc6bf93ee940a799
Wrapper source SHA256: 023cf27ca87c123733a6f2c54882656a1451690c2d9df0b7dda5f391b86c9907
"""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import experiment_width as base
import experiment_ocr_client as ocr_worker_client

stable = base.stable
rs = stable.rs
current = stable.current
_write_json = stable._write_json
_device_info = stable._device_info
CAPTURES_DIR = base.CAPTURES_DIR
DEFAULT_MASK_PCA_WIDTH_MODE = base.DEFAULT_MASK_PCA_WIDTH_MODE
run_capture_and_pca_offline_sam3_refined_sam2_width = base.run_capture_and_pca_offline_sam3_refined_sam2_width

def capture_rgbd_once_no_mask_merge_no_side_filter(
    shot_dir: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 6,
    capture_request_id=None,
) -> tuple[np.ndarray, np.ndarray, object, float, dict]:
    """Capture one aligned RGB-D sample using the production stream settings.

    The sequence mirrors current ``run_capture_and_pca()`` and
    ``capture_one_shot()``: color BGR8 + depth Z16, align depth to color, discard
    ten warm-up frames, apply the existing depth filter, then save one sample.
    ``pipeline.stop()`` is guaranteed by ``finally``.
    """
    shot_dir = Path(shot_dir).expanduser().resolve()
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    align = rs.align(rs.stream.color)
    profile = None
    started = False
    capture_timestamp = datetime.now().astimezone()
    try:
        profile = pipe.start(cfg)
        started = True
        for _ in range(10):
            pipe.wait_for_frames()
        frames = pipe.wait_for_frames()
        aligned = align.process(frames)
        depth_frame = current.depth_filter_like_viewer(aligned.get_depth_frame())
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("aligned RealSense color/depth frame is unavailable")

        rgbd_acquired_at = datetime.now().astimezone().isoformat()
        color_np = np.asanyarray(color_frame.get_data())
        depth_np = np.asanyarray(depth_frame.get_data())
        if color_np.shape != (height, width, 3) or color_np.dtype != np.uint8:
            raise RuntimeError(
                f"unexpected RGB frame: shape={color_np.shape} dtype={color_np.dtype}"
            )
        if depth_np.shape != (height, width) or depth_np.dtype != np.uint16:
            raise RuntimeError(
                f"unexpected Depth frame: shape={depth_np.shape} dtype={depth_np.dtype}"
            )

        depth_profile = rs.video_stream_profile(depth_frame.get_profile())
        intr = depth_profile.get_intrinsics()
        depth_scale = float(
            profile.get_device().first_depth_sensor().get_depth_scale()
        )
        cv2.imwrite(str(shot_dir / "after_init_rgb.png"), color_np)
        np.save(shot_dir / "after_init_depth.npy", depth_np)

        intrinsics_payload = {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "ppx": float(intr.ppx),
            "ppy": float(intr.ppy),
            "model": str(intr.model),
            "coeffs": [float(value) for value in intr.coeffs],
            "depth_scale": depth_scale,
        }
        _write_json(shot_dir / "camera_intrinsics.json", intrinsics_payload)
        device = profile.get_device()
        metadata = {
            "capture_timestamp": capture_timestamp.isoformat(),
            "capture_count": 1,
            "warmup_frame_count": 10,
            "rgb_shape": list(color_np.shape),
            "rgb_dtype": str(color_np.dtype),
            "depth_shape": list(depth_np.shape),
            "depth_dtype": str(depth_np.dtype),
            "rgb_format": "bgr8",
            "depth_format": "z16",
            "depth_unit": "meter per Z16 count",
            "depth_scale": depth_scale,
            "camera_intrinsics": intrinsics_payload,
            "aligned_depth_to_color": True,
            "realsense_device_name": _device_info(device, rs.camera_info.name),
            "serial_number": _device_info(device, rs.camera_info.serial_number),
            "firmware_version": _device_info(
                device, rs.camera_info.firmware_version
            ),
            "requested_stream": {
                "width": width,
                "height": height,
                "fps": fps,
                "color": "bgr8",
                "depth": "z16",
            },
        }
        metadata.update(capture_request_id=capture_request_id, rgbd_acquired_at=rgbd_acquired_at,
                        acquisition_time_definition='Host wall clock after fresh aligned frames became available',
                        rgb_frame_number=int(color_frame.get_frame_number()),
                        rgb_frame_timestamp_ms=float(color_frame.get_timestamp()),
                        depth_frame_number=int(depth_frame.get_frame_number()),
                        depth_frame_timestamp_ms=float(depth_frame.get_timestamp()))
        _write_json(shot_dir / "realsense_capture_metadata.json", metadata)
        return color_np, depth_np, intr, depth_scale, metadata
    finally:
        if started:
            pipe.stop()
            print("[REALSENSE] pipeline stopped")


def run_capture_and_pca_sam3_refined_sam2_width(
    query,
    sam_device="gpu",
    *,
    shot_dir=None,
    capture_request_id=None,
    mask_width_mode=DEFAULT_MASK_PCA_WIDTH_MODE,
    target_height_m=0.075, 
):
    """Live-compatible API; capture once, then run the offline width-only path."""
    if shot_dir is None:
        stem = datetime.now().astimezone().strftime(
            "%Y%m%d_%H%M%S_live_sam3_refined_sam2_width"
        )
        shot_dir = CAPTURES_DIR / stem
    shot_dir = Path(shot_dir).expanduser().resolve()
    shot_dir.mkdir(parents=True, exist_ok=False)
    _, _, intr, depth_scale, _ = (
        capture_rgbd_once_no_mask_merge_no_side_filter(shot_dir, capture_request_id=capture_request_id)
    )
    selected_mask_override = None
    from detection.pro_handbook.thesis import roc_live
    if roc_live.active("retrieval"):
        selected_mask_override = roc_live.prepare_retrieval_override(shot_dir)
    try:
        result = run_capture_and_pca_offline_sam3_refined_sam2_width(
            query,
            shot_dir,
            sam_device=sam_device,
            intr=intr,
            depth_scale=depth_scale,
            mask_width_mode=mask_width_mode,
            selected_mask_override=selected_mask_override,
            target_height_m=target_height_m,
        )
    finally:
        # Match the Dec 11 evaluator's per-scene cleanup, also when SAM3
        # fails after OCR was started but before wait_book_ocr is reached.
        # On success wait_book_ocr already stopped it; this is a no-op.
        ocr_worker_client.shutdown_ocr_worker()
    if roc_live.active("retrieval"):
        roc_live.set_retrieval_result_context(shot_dir)
    return (
        float(result["roll_rad"]),
        np.asarray(result["point_3d"], dtype=float),
        float(result["pred_book_width_mm"]),
        shot_dir,
    )
