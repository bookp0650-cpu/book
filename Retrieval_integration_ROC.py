"""One-trial ROC retrieval using an isolated, Z-offset capture pose.

This entry point deliberately has no lift, init/home, container, or
``/retrieval_stage`` dependency.  It reads only the final p3 joint pose from
the normal init-to-capture YAML and moves there directly.  Capture,
artificial-mask injection, and the post-recognition retrieval primitives are
orchestrated only in this ROC file.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from storage.config import STORAGE_CAPTURE_Z_OFFSET_MM


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "Retrieval_integration.yaml"
EXPERIMENT_J1_THRESHOLD = 2.8
ROC_CAPTURE_Z_OFFSET_MM = STORAGE_CAPTURE_Z_OFFSET_MM
ROC_CAPTURE_POSE_TOLERANCE_MM = 5.0
ROC_CAPTURE_ORIENTATION_TOLERANCE_RAD = 1e-4
INIT_TO_CAPTURE_RIGHT_WAYPOINT_PATH = (
    PROJECT_ROOT
    / "ros2_ws/src/xarm7_teaching/config/"
    "init_to_capture_v2_integration_right.yaml"
)


@dataclass(frozen=True)
class RetrievalMotionOutcome:
    hand: Any
    collision_metadata: dict[str, Any] | None = None

    @property
    def collision_detected(self) -> bool:
        return self.collision_metadata is not None


def _emit(event_sink: Callable[[str], None] | None, event: str) -> None:
    if event_sink is not None:
        event_sink(event)


def _adjust_roll(raw_roll_rad: float) -> float:
    raw = float(raw_roll_rad)
    if not math.isfinite(raw):
        raise ValueError(f"roll must be finite: {raw_roll_rad!r}")
    degrees = float(np.degrees(raw))
    if degrees > 90.0:
        return float(-(raw - np.radians(90.0)))
    if degrees < -90.0:
        return float(-(raw + np.radians(90.0)))
    return 0.0


def _vector(name: str, value: Any, size: int) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size != size or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite values: {value!r}")
    return vector


def _load_init_to_capture_p3(
    yaml_path: str | Path = INIT_TO_CAPTURE_RIGHT_WAYPOINT_PATH,
) -> dict[str, Any]:
    """Load only the final p3 joint pose used by right init_to_capture."""
    import yaml

    path = Path(yaml_path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw_waypoints = data.get("waypoints", []) if isinstance(data, dict) else []
    if not raw_waypoints:
        raise ValueError(f"init_to_capture has no waypoints: {path}")

    named_p3 = [
        (index, raw)
        for index, raw in enumerate(raw_waypoints)
        if isinstance(raw, dict) and str(raw.get("name", "")) == "p3"
    ]
    if len(named_p3) != 1:
        raise ValueError(
            "init_to_capture must contain exactly one p3 waypoint: "
            f"found={len(named_p3)}, path={path}"
        )
    index, raw_p3 = named_p3[0]
    if index != len(raw_waypoints) - 1:
        raise ValueError(
            "init_to_capture p3 is not the final waypoint: "
            f"index={index}, count={len(raw_waypoints)}, path={path}"
        )
    joints_deg = _vector("init_to_capture p3 joints", raw_p3.get("q"), 7)
    return {
        "name": "p3",
        "joints_rad": np.radians(joints_deg).tolist(),
        "source_path": str(path),
    }


def _resolve_book(row: dict[str, str], master: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        index = int(row["book_id"]) - 1
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid ROC book_id: {row.get('book_id')!r}") from exc
    if index < 0 or index >= len(master):
        raise IndexError(
            f"ROC book_id {row['book_id']!r} is outside master size {len(master)}"
        )
    return master[index]


def _resolve_shelf_side(shelf_id: Any) -> str:
    """Resolve only the left/right branch without creating ROS subscribers."""
    parts = str(shelf_id).strip().split("-")
    if len(parts) != 4:
        raise ValueError(f"invalid bookshelf_ID format: {shelf_id!r}")
    try:
        shelf_column = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"invalid bookshelf_ID column: {shelf_id!r}") from exc
    return "left" if shelf_column % 2 == 0 else "right"


def connect_roc_xarm(
    *,
    node: Any,
    host: str,
    wrapper_class: type,
    move_tcp_client_class: type,
    xarm_api_class: type,
    is_radian: bool = True,
) -> Any:
    """Connect the shared XArm7 wrapper without running its normal init policy.

    These assignments mirror the connection-only part of ``XArm7.__init__``.
    Controller preparation is kept in the ROC-only function below so an
    error/warning can be rejected without calling clean_error/clean_warn.
    """
    class RocConnectedArm(wrapper_class):
        def __init__(self) -> None:
            self.node = node
            self.move_tcp = move_tcp_client_class(node)
            self.host = host
            self.arm = xarm_api_class(host, is_radian=is_radian)
            self.is_radian = is_radian

    return RocConnectedArm()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _mask_geometry_observation(
    result: dict[str, Any],
    shot_dir: str | Path,
) -> dict[str, Any]:
    """Read diagnostic values without changing the geometry result."""
    shot_dir = Path(shot_dir).expanduser().resolve()
    target_uv = _vector("diagnostic target_uv", result["target_uv"], 2)
    u, v = (int(round(float(value))) for value in target_uv)
    depth_raw = np.load(shot_dir / "after_init_depth.npy", allow_pickle=False)
    depth_used = np.load(
        shot_dir / "refine_only_median_depth_filter_depth_masked.npy",
        allow_pickle=False,
    )
    if not (0 <= v < depth_raw.shape[0] and 0 <= u < depth_raw.shape[1]):
        raise ValueError(
            f"diagnostic target_uv is outside depth image: {(u, v)}/"
            f"{depth_raw.shape}"
        )
    camera = json.loads(
        (shot_dir / "camera_params.json").read_text(encoding="utf-8")
    )
    mask = cv2.imread(
        str(shot_dir / "selected_mask_refined.png"),
        cv2.IMREAD_GRAYSCALE,
    )
    if mask is None:
        raise FileNotFoundError(shot_dir / "selected_mask_refined.png")
    reference_values = depth_raw[(mask > 0) & (depth_raw > 0)]
    reference_median_raw = (
        None
        if reference_values.size == 0
        else int(np.median(reference_values))
    )
    tolerance_raw = int(result.get("depth_merge_tolerance_raw", 30))
    depth_scale = float(camera["depth_scale"])
    used_raw = float(depth_used[v, u])
    used_m = used_raw * depth_scale
    deprojected = np.asarray(
        [
            (u - float(camera["ppx"])) / float(camera["fx"]) * used_m,
            (v - float(camera["ppy"])) / float(camera["fy"]) * used_m,
            used_m,
        ],
        dtype=np.float64,
    )
    camera_point_m = _vector("diagnostic camera point", result["point_3d"], 3)
    raw_roll_rad = float(result["roll_rad"])
    return {
        "2d_grasp_u": u,
        "2d_grasp_v": v,
        "book_width_px": (
            None
            if result.get("pixel_width") is None
            else float(result["pixel_width"])
        ),
        "book_width_mm": float(result["pred_book_width_mm"]),
        "estimated_orientation": {
            "pca_roll_rad": raw_roll_rad,
            "pca_roll_deg": float(np.degrees(raw_roll_rad)),
            "mask_pca_axis_angle_deg": result.get("mask_pca_axis_angle_deg"),
        },
        "depth_raw": float(depth_raw[v, u]),
        "depth_used": used_raw,
        "depth_scale_m_per_raw_unit": depth_scale,
        "depth_used_m": used_m,
        "depth_filter_reference": {
            "source": "all valid depth pixels inside selected mask",
            "aggregation": "median",
            "valid_pixel_count": int(reference_values.size),
            "median_raw": reference_median_raw,
            "tolerance_raw": tolerance_raw,
            "keep_min_raw": (
                None
                if reference_median_raw is None
                else reference_median_raw - tolerance_raw
            ),
            "keep_max_raw": (
                None
                if reference_median_raw is None
                else reference_median_raw + tolerance_raw
            ),
        },
        "camera_point_xyz_mm": (camera_point_m * 1000.0).tolist(),
        "deprojected_target_pixel_xyz_mm": (deprojected * 1000.0).tolist(),
        "camera_minus_pixel_deprojection_mm": (
            (camera_point_m - deprojected) * 1000.0
        ).tolist(),
        "depth_processing": result.get("depth_flattening"),
        "target_longitudinal": result.get("target_longitudinal"),
        "point_counts": result.get("point_counts"),
        "shot_dir": str(shot_dir),
    }


def run_gt_mask_position_diagnostics_roc(
    *,
    shot_dir: str | Path,
    gt_mask: np.ndarray,
    intr: Any,
    depth_scale: float,
    downstream_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run the unchanged geometry on GT in an isolated diagnostic directory."""
    if downstream_fn is None:
        downstream_fn = run_selected_mask_depth_and_pca_roc
    shot_dir = Path(shot_dir).expanduser().resolve()
    diagnostic_dir = shot_dir / "position_diagnostics" / "gt_geometry"
    diagnostic_dir.mkdir(parents=True, exist_ok=False)
    for name in ("after_init_rgb.png", "after_init_depth.npy"):
        shutil.copy2(shot_dir / name, diagnostic_dir / name)
    result = downstream_fn(
        diagnostic_dir,
        np.asarray(gt_mask, dtype=bool),
        intr=intr,
        depth_scale=float(depth_scale),
    )
    return result, diagnostic_dir


def _replace_terminal_width_roc(
    base: dict[str, Any],
    shot_dir: str | Path,
    mask_width_mode: str,
) -> dict[str, Any]:
    """Apply the existing SAM2-compatible terminal-width algorithm only."""
    from detection.pro_handbook.sam_py_demo import (
        get_book_points_sam3_refined_sam2_width as width_path,
    )
    from detection.pro_handbook.sam_py_demo.modules.sam2_compatible_geometry import (
        estimate_sam2_compatible_geometry,
    )

    shot_dir = Path(shot_dir).expanduser().resolve()
    mask_path = shot_dir / "selected_mask_refined.png"
    pca_path = shot_dir / "pointcloud_sent_to_pca.ply"
    mask_sha = width_path._sha256(mask_path)
    pca_sha = width_path._sha256(pca_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    rgb = cv2.imread(str(shot_dir / "after_init_rgb.png"), cv2.IMREAD_COLOR)
    if mask is None or rgb is None:
        raise FileNotFoundError("refined mask or RGB output is missing")
    depth = np.load(
        shot_dir / "refine_only_median_depth_filter_depth_masked.npy",
        allow_pickle=False,
    )
    points = width_path._read_ply_xyz(pca_path)
    camera = width_path._load_json(shot_dir / "camera_params.json")
    refinement = width_path._load_json(shot_dir / "mask_refinement_result.json")
    width_geometry = estimate_sam2_compatible_geometry(
        mask > 0,
        rgb,
        depth,
        points,
        camera,
        selected_axis=None,
        use_mask_pca_axis=True,
        diagnostic_ocr_axis=refinement.get("axis_uv"),
        mask_width_mode=mask_width_mode,
        current_geometry={
            "roll_rad": float(base["roll_rad"]),
            "width_mm": float(base["pred_book_width_mm"]),
            "target_point_m": list(base["point_3d"]),
            "target_pixel": list(base["target_uv"]),
        },
        geometry_mode="sam2_width_only",
        debug_dir=shot_dir / "sam2_width_debug",
    )

    result = dict(base)
    result.update(
        {
            "variant": "sam3_refined_sam2_width",
            "pred_book_width_mm": float(width_geometry["width"]["width_mm"]),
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
            "mask_pca_axis_angle_deg": width_geometry["mask_pca_axis_angle_deg"],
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
                "refined_mask_sha256_after_width": width_path._sha256(mask_path),
                "pca_pointcloud_sha256_before_width": pca_sha,
                "pca_pointcloud_sha256_after_width": width_path._sha256(pca_path),
                "roll_difference_rad": 0.0,
                "target_point_difference_mm": 0.0,
            },
        }
    )
    invariance = result["invariance"]
    if (
        invariance["refined_mask_sha256_before_width"]
        != invariance["refined_mask_sha256_after_width"]
        or invariance["pca_pointcloud_sha256_before_width"]
        != invariance["pca_pointcloud_sha256_after_width"]
    ):
        raise RuntimeError("width calculation modified a protected recognition artifact")
    _write_json(shot_dir / "sam3_refined_sam2_width_result.json", result)
    _write_json(shot_dir / "offline_recognition_result.json", result)
    return result


def run_selected_mask_depth_and_pca_roc(
    shot_dir: str | Path,
    selected_mask: np.ndarray,
    *,
    intr: Any = None,
    depth_scale: float | None = None,
    depth_merge_tolerance_raw: int = 30,
    mask_width_mode: str | None = None,
) -> dict[str, Any]:
    """Run existing post-selection geometry with no SAM/OCR/query selection."""
    from detection.pro_handbook.sam_py_demo import (
        get_book_points_sam3_refined_median_depth as median_path,
    )
    from detection.pro_handbook.sam_py_demo.modules.sam2_compatible_geometry import (
        DEFAULT_MASK_PCA_WIDTH_MODE,
    )

    started = time.perf_counter()
    shot_dir = Path(shot_dir).expanduser().resolve()
    color = cv2.imread(str(shot_dir / "after_init_rgb.png"), cv2.IMREAD_COLOR)
    depth_raw = np.load(shot_dir / "after_init_depth.npy", allow_pickle=False)
    if color is None:
        raise FileNotFoundError(shot_dir / "after_init_rgb.png")
    if depth_raw.shape != color.shape[:2]:
        raise ValueError(f"RGB/depth shape mismatch: {color.shape}/{depth_raw.shape}")

    used_mask = np.asarray(selected_mask, dtype=bool)
    if used_mask.shape != color.shape[:2]:
        raise ValueError(
            f"selected mask shape mismatch: {used_mask.shape}/{color.shape[:2]}"
        )
    if not np.any(used_mask):
        raise ValueError("selected mask is empty")
    if intr is None or depth_scale is None:
        intr, depth_scale = median_path.stable._intrinsics()
    median_path.current._save_camera_params_json(shot_dir, intr, depth_scale)
    np.save(shot_dir / "after_init_depth_raw.npy", depth_raw)
    median_path._save_depth_visualization(
        shot_dir / "depth_raw_visualization.png", depth_raw
    )

    mask_u8 = used_mask.astype(np.uint8) * 255
    cv2.imwrite(str(shot_dir / "artificial_mask_used_for_depth.png"), mask_u8)
    cv2.imwrite(str(shot_dir / "selected_mask_refined.png"), mask_u8)
    green = color.copy()
    green[used_mask] = (0, 255, 0)
    overlay = cv2.addWeighted(color, 0.65, green, 0.35, 0)
    cv2.imwrite(str(shot_dir / "selected_mask_refined_overlay.png"), overlay)

    labels_count, labels = cv2.connectedComponents(mask_u8, connectivity=8)
    component_areas = [
        int(np.count_nonzero(labels == index))
        for index in range(1, labels_count)
    ]
    anchor_id = int(np.argmax(component_areas) + 1) if component_areas else 0
    anchor_mask = labels == anchor_id
    refinement = {
        "mode": "roc_selected_mask_direct",
        "axis_uv": None,
        "roc_artificial_mask_override": True,
        "refinement_applied_to_artificial_mask": False,
        "raw_component_count": int(labels_count - 1),
        "anchor_component_id": anchor_id,
        "final_mask_area_px": int(used_mask.sum()),
    }
    _write_json(shot_dir / "mask_refinement_result.json", refinement)

    compute = median_path._depth_and_pca(
        mode="refine_only",
        shot_dir=shot_dir,
        color_np=color,
        depth_raw=depth_raw,
        raw_mask=used_mask,
        used_mask=used_mask,
        anchor_mask=anchor_mask,
        ocr_polygon=None,
        intr=intr,
        depth_scale=float(depth_scale),
        depth_merge_tolerance_raw=depth_merge_tolerance_raw,
    )
    base = {
        "success": True,
        "variant": median_path.VARIANT,
        "mode": "refine_only",
        "selection_source": "provided_mask",
        "query": None,
        "selected_mask_index": None,
        "selected_mask_score": None,
        "selected_ocr_text": None,
        "selected_ocr_confidence": None,
        "raw_mask_area_px": int(used_mask.sum()),
        "final_mask_area_px": int(used_mask.sum()),
        "raw_component_count": int(labels_count - 1),
        "anchor_component_id": anchor_id,
        "roc_artificial_mask_override": True,
        "sam3_executed": False,
        "ocr_executed": False,
        "query_matching_executed": False,
        "mask_refinement": refinement,
        **{key: value for key, value in compute.items() if key != "final_depth"},
        "depth_merge_tolerance_raw": int(depth_merge_tolerance_raw),
        "processing_seconds": float(time.perf_counter() - started),
        "returned_shot_dir": str(shot_dir),
    }
    return _replace_terminal_width_roc(
        base,
        shot_dir,
        mask_width_mode or DEFAULT_MASK_PCA_WIDTH_MODE,
    )


def run_capture_and_pca_roc(
    *,
    roc_live_module: Any,
    shot_dir: str | Path | None = None,
    capture_fn: Callable[..., Any] | None = None,
    selected_mask_fn: Callable[[Path], np.ndarray] | None = None,
    downstream_fn: Callable[..., dict[str, Any]] | None = None,
    result_context_fn: Callable[[Path], None] | None = None,
    diagnostics_sink: Callable[..., None] | None = None,
    captures_dir: str | Path | None = None,
) -> tuple[float, np.ndarray, float, Path]:
    """Capture once, create the ROC mask, then run only selected-mask geometry."""
    if capture_fn is None or captures_dir is None:
        from detection.pro_handbook.sam_py_demo import (
            get_book_points_no_mask_merge_no_side_filter as capture_path,
        )
        from detection.pro_handbook.sam_py_demo import (
            get_book_points_sam3_refined_median_depth as median_path,
        )
        if capture_fn is None:
            capture_fn = capture_path.capture_rgbd_once_no_mask_merge_no_side_filter
        if captures_dir is None:
            captures_dir = median_path.CAPTURES_DIR
    if selected_mask_fn is None:
        selected_mask_fn = roc_live_module.prepare_retrieval_override
    if downstream_fn is None:
        downstream_fn = run_selected_mask_depth_and_pca_roc
    if result_context_fn is None:
        result_context_fn = roc_live_module.set_retrieval_result_context

    if shot_dir is None:
        stem = datetime.now().astimezone().strftime(
            "%Y%m%d_%H%M%S_live_roc_retrieval"
        )
        shot_dir = Path(captures_dir) / stem
    shot_dir = Path(shot_dir).expanduser().resolve()
    shot_dir.mkdir(parents=True, exist_ok=False)
    _, _, intr, depth_scale, _ = capture_fn(shot_dir)
    selected_mask = selected_mask_fn(shot_dir)
    result = downstream_fn(
        shot_dir,
        selected_mask,
        intr=intr,
        depth_scale=depth_scale,
    )
    result_context_fn(shot_dir)
    if diagnostics_sink is not None:
        try:
            diagnostics_sink(
                shot_dir=shot_dir,
                selected_mask=np.asarray(selected_mask, dtype=bool),
                result=dict(result),
                intr=intr,
                depth_scale=float(depth_scale),
            )
        except Exception as exc:
            print(
                "[ROC POSITION DIAGNOSTICS] recognition logging failed; "
                f"the artificial-mask command path is unchanged: {exc}"
            )
    return (
        float(result["roll_rad"]),
        np.asarray(result["point_3d"], dtype=float),
        float(result["pred_book_width_mm"]),
        shot_dir,
    )


def calculate_roc_grasp_target(
    *,
    arm: Any,
    recognize_fn: Callable[[], tuple[Any, Any, Any, Any]],
    transform_fn: Callable[[Any, np.ndarray], Any],
    confirm_fn: Callable[..., None],
    validity_context: dict[str, Any] | None = None,
    event_sink: Callable[[str], None] | None = None,
    position_diagnostics_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Capture once and calculate the robot-frame target using the ROC mask."""
    _emit(event_sink, "capture_gt_artificial_mask")
    raw_roll, camera_point_m, book_width, shot_dir = recognize_fn()
    camera_point_m = _vector("camera grasp position", camera_point_m, 3)
    book_width = float(book_width)
    if not math.isfinite(book_width) or book_width <= 0.0:
        raise ValueError(f"book width must be finite and positive: {book_width!r}")
    adjusted_roll = _adjust_roll(float(raw_roll))
    camera_point_mm = camera_point_m * 1000.0
    robot_point_mm = _vector(
        "robot grasp position",
        transform_fn(arm, camera_point_mm),
        3,
    )
    shot_dir = Path(shot_dir).expanduser().resolve()
    _emit(event_sink, "calculated_grasp_position")
    validity = {
        "shot_dir": str(shot_dir),
        "finite_target": True,
    }
    if validity_context:
        validity.update(validity_context)
    target = {
        "raw_roll_rad": float(raw_roll),
        "adjusted_roll_rad": adjusted_roll,
        "camera_point_mm": camera_point_mm,
        "robot_point_mm": robot_point_mm,
        "book_width_mm": book_width,
        "shot_dir": shot_dir,
    }
    if position_diagnostics_fn is not None:
        try:
            position_diagnostics_fn(dict(target))
        except Exception as exc:
            print(f"[ROC POSITION DIAGNOSTICS] pre-motion logging failed: {exc}")
    confirm_fn(
        "retrieval",
        calculated_grasp_position={
            "camera_mm": camera_point_mm.tolist(),
            "robot_mm": robot_point_mm.tolist(),
            "roll_deg": float(np.degrees(adjusted_roll)),
            "book_width_mm": book_width,
        },
        validity=validity,
    )
    _emit(event_sink, "safety_confirmation")
    return target


def run_retrieval_motion(
    *,
    arm: Any,
    hand: Any,
    hand_api: Any,
    monitor: Any,
    side: str,
    target: dict[str, Any],
    capture_pose: Any,
    base_capture_pose: Any,
    base_capture_joints_rad: Any,
    safe_motion_fn: Callable[[Callable[[], Any], Any, str], Any],
    assert_xarm_normal_fn: Callable[..., None],
    sleep_fn: Callable[[float], None] = time.sleep,
    event_sink: Callable[[str], None] | None = None,
    collision_progress_fn: Callable[[dict[str, Any]], None] | None = None,
    approach_diagnostics_fn: Callable[[dict[str, Any]], None] | None = None,
) -> RetrievalMotionOutcome:
    """Reuse the capture-loop approach/grasp/pull/release primitives once."""
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right': {side!r}")
    robot_point_mm = _vector("robot grasp position", target["robot_point_mm"], 3)
    adjusted_roll = float(target["adjusted_roll_rad"])
    book_width = float(target["book_width_mm"])
    shot_dir = Path(target["shot_dir"])
    if not math.isfinite(adjusted_roll):
        raise ValueError("adjusted roll must be finite")
    if not math.isfinite(book_width) or book_width <= 0.0:
        raise ValueError("book width must be finite and positive")

    assert_xarm_normal_fn(arm, "before ROC retrieval motion")
    capture_pose = _vector("saved ROC capture pose", capture_pose, 6).tolist()
    base_capture_pose = _vector(
        "base retrieval capture pose before Z offset",
        base_capture_pose,
        6,
    ).tolist()
    base_capture_joints_rad = _vector(
        "init_to_capture p3 joint pose",
        base_capture_joints_rad,
        7,
    ).tolist()

    _emit(event_sink, "approach")
    safe_motion_fn(
        lambda: arm.move_to_target_xyz_and_roll(
            p_robot_mm=robot_point_mm,
            d_roll_rad=adjusted_roll,
            side=side,
            diagnostic_callback=approach_diagnostics_fn,
        ),
        monitor,
        "roc_retrieval_approach",
    )
    assert_xarm_normal_fn(arm, "after ROC retrieval approach")

    opened_hand = hand_api.open_until_width(hand, book_width, gravity=False)
    if opened_hand is not None:
        hand = opened_hand
    _emit(event_sink, "open_for_book_width")
    sleep_fn(1.0)

    _emit(event_sink, "insert")
    if side == "right":
        collision_threshold_a = float(EXPERIMENT_J1_THRESHOLD)
        insert_result = arm.moveL_to_insert_right_with_current_monitor(
            side=side,
            retry_capture_pose=capture_pose,
            retry_capture_y_mm=float(robot_point_mm[1]),
            log_dir=shot_dir,
            roll_deg=float(np.degrees(adjusted_roll)),
            j1_threshold=collision_threshold_a,
        )
        if not isinstance(insert_result, dict):
            raise RuntimeError(f"right insertion failed: {insert_result!r}")
        if not insert_result.get("ok"):
            if insert_result.get("reason") != "current_threshold":
                raise RuntimeError(f"right insertion failed: {insert_result!r}")

            collision_current_a = float(insert_result["j1_current_abs"])
            if not math.isfinite(collision_current_a):
                raise RuntimeError(
                    "right insertion collision current is not finite: "
                    f"{insert_result!r}"
                )
            collision_metadata = {
                "collision_detected": True,
                "collision_type": "j1_current_threshold",
                "collision_stage": "insert",
                "collision_current_a": collision_current_a,
                "collision_threshold_a": collision_threshold_a,
                # The shared monitor returns current_threshold only after its
                # stop/restart/retry-pose sequence has completed successfully.
                "safe_retreat_completed": True,
                "gripper_restored_after_collision": False,
            }
            _emit(event_sink, "collision_detected")
            _emit(event_sink, "safe_retreat_completed")
            if collision_progress_fn is not None:
                collision_progress_fn(dict(collision_metadata))

            # Never close at the collision pose.  The monitor has already
            # returned from its safe retreat, and the controller state must
            # also be normal before restoring the hand.
            assert_xarm_normal_fn(arm, "after ROC retrieval collision retreat")
            _emit(event_sink, "restore_gripper_after_collision")
            try:
                hand_api.grasp(hand)
            except Exception as exc:
                raise RuntimeError(
                    "failed to restore gripper after ROC retrieval collision"
                ) from exc
            assert_xarm_normal_fn(
                arm,
                "after ROC retrieval collision gripper restore",
            )
            collision_metadata["gripper_restored_after_collision"] = True
            if collision_progress_fn is not None:
                collision_progress_fn(dict(collision_metadata))
            return RetrievalMotionOutcome(
                hand=hand,
                collision_metadata=collision_metadata,
            )
    else:
        safe_motion_fn(
            lambda: arm.moveL_to_insert_left(),
            monitor,
            "roc_retrieval_insert_left",
        )
    assert_xarm_normal_fn(arm, "after ROC retrieval insertion")

    joint_logger = arm.start_joint_current_log(
        log_dir=shot_dir,
        roll_deg=float(np.degrees(adjusted_roll)),
    )
    joint_log_result = "exception"
    try:
        joint_logger.set_phase("grasp")
        _emit(event_sink, "grasp")
        hand_api.grasp(hand)
        assert_xarm_normal_fn(arm, "after ROC retrieval grasp")

        joint_logger.set_phase("retreave")
        _emit(event_sink, "pull_out")
        pull_fn = (
            arm.moveL_post_grasp_right
            if side == "right"
            else arm.moveL_post_grasp_left
        )
        safe_motion_fn(pull_fn, monitor, f"roc_retrieval_pull_{side}")
        assert_xarm_normal_fn(arm, "after ROC retrieval pull-out")
        joint_log_result = "completed"
    finally:
        joint_logger.stop(joint_log_result)

    sleep_fn(1.0)
    _emit(event_sink, "direct_return_to_init_to_capture_p3")
    safe_motion_fn(
        lambda: arm._moveJ(
            base_capture_joints_rad,
            velocity=1.0,
            acceleration=1.0,
            asynchronous=False,
        ),
        monitor,
        "roc_retrieval_direct_return_p3",
    )
    assert_xarm_normal_fn(arm, "after ROC retrieval direct p3 return")
    returned_pose = _vector(
        "returned base retrieval capture pose",
        arm.get_tcp_pose(True),
        6,
    )
    position_error_mm = float(
        np.linalg.norm(returned_pose[:3] - np.asarray(base_capture_pose[:3]))
    )
    orientation_error_rad = np.arctan2(
        np.sin(returned_pose[3:] - np.asarray(base_capture_pose[3:])),
        np.cos(returned_pose[3:] - np.asarray(base_capture_pose[3:])),
    )
    print(
        "[ROC P3 RETURN] "
        f"position_error={position_error_mm:.2f} mm, "
        f"orientation_error_rad={orientation_error_rad.tolist()}"
    )
    if position_error_mm > ROC_CAPTURE_POSE_TOLERANCE_MM:
        raise RuntimeError(
            "base retrieval capture-pose return error is too large: "
            f"{position_error_mm:.2f} mm"
        )
    if float(np.max(np.abs(orientation_error_rad))) > (
        ROC_CAPTURE_ORIENTATION_TOLERANCE_RAD
    ):
        raise RuntimeError(
            "base retrieval capture-pose return orientation error is too large: "
            f"{orientation_error_rad.tolist()} rad"
        )

    _emit(event_sink, "release")
    released_hand = hand_api.open_until_full(hand)
    if released_hand is not None:
        hand = released_hand
    assert_xarm_normal_fn(arm, "after ROC retrieval release")

    # The previous post-release delay was 1.0 s.  ROC release now keeps the
    # gripper open for two additional seconds before closing for the next trial.
    sleep_fn(3.0)
    _emit(event_sink, "close_for_next_trial")
    hand_api.grasp(hand)
    assert_xarm_normal_fn(arm, "after ROC retrieval post-release close")
    return RetrievalMotionOutcome(hand=hand)


def move_to_roc_capture_pose(
    *,
    arm: Any,
    monitor: Any,
    safe_motion_fn: Callable[[Callable[[], Any], Any, str], Any],
    assert_xarm_normal_fn: Callable[..., None],
    z_offset_mm: float = ROC_CAPTURE_Z_OFFSET_MM,
    input_fn: Callable[[str], str] = input,
    event_sink: Callable[[str], None] | None = None,
    init_to_capture_yaml: str | Path = INIT_TO_CAPTURE_RIGHT_WAYPOINT_PATH,
) -> dict[str, Any]:
    """Move directly to init_to_capture p3, then lower only robot Z."""
    z_offset_mm = float(z_offset_mm)
    if not math.isfinite(z_offset_mm) or z_offset_mm >= 0.0:
        raise ValueError(
            "ROC capture Z offset must be a finite negative value: "
            f"{z_offset_mm!r}"
        )

    p3 = _load_init_to_capture_p3(init_to_capture_yaml)
    waypoint_source = p3["source_path"]
    print("\n[ROC RETRIEVAL CAPTURE SETUP]\n")
    print("base pose source = init_to_capture p3 direct MoveJ")
    print(f"init_to_capture p3 source = {waypoint_source}")
    input_fn("Press Enter to move to the ROC retrieval capture pose...")

    _emit(event_sink, "direct_moveJ_to_init_to_capture_p3")
    p3_result = safe_motion_fn(
        lambda: arm._moveJ(
            p3["joints_rad"],
            velocity=1.0,
            acceleration=1.0,
            asynchronous=False,
        ),
        monitor,
        "roc_retrieval_direct_moveJ_to_p3",
    )
    _check_xarm_api_result("init_to_capture p3 direct MoveJ", p3_result)
    assert_xarm_normal_fn(arm, "after ROC retrieval direct MoveJ to p3")

    base_pose = _vector(
        "init_to_capture base retrieval pose before Z offset",
        arm.get_tcp_pose(True),
        6,
    )
    print(f"base pose = {base_pose.tolist()}")
    print(f"capture Z offset = {z_offset_mm:+.2f} mm")

    target_capture_pose = base_pose.copy()
    target_capture_pose[2] += z_offset_mm

    _emit(event_sink, "apply_storage_capture_z_offset")
    z_offset_result = safe_motion_fn(
        lambda: arm._moveL(
            target_capture_pose.tolist(),
            velocity=40.0,
            acceleration=40.0,
            asynchronous=False,
        ),
        monitor,
        "roc_retrieval_capture_z_offset",
    )
    _check_xarm_api_result(
        "ROC capture Z-only MoveL",
        z_offset_result,
    )
    assert_xarm_normal_fn(arm, "after ROC retrieval capture Z offset")
    capture_pose = _vector(
        "ROC capture pose after Z offset",
        arm.get_tcp_pose(True),
        6,
    )

    xyz_error_mm = capture_pose[:3] - target_capture_pose[:3]
    if float(np.linalg.norm(xyz_error_mm)) > ROC_CAPTURE_POSE_TOLERANCE_MM:
        raise RuntimeError(
            "ROC capture Z-offset target was not reached: "
            f"xyz_error_mm={xyz_error_mm.tolist()}"
        )
    orientation_delta = np.arctan2(
        np.sin(capture_pose[3:] - base_pose[3:]),
        np.cos(capture_pose[3:] - base_pose[3:]),
    )
    if float(np.max(np.abs(orientation_delta))) > (
        ROC_CAPTURE_ORIENTATION_TOLERANCE_RAD
    ):
        raise RuntimeError(
            "ROC capture orientation changed during Z-only offset: "
            f"delta_rad={orientation_delta.tolist()}"
        )
    print(f"ROC capture pose = {capture_pose.tolist()}")
    print("orientation delta:")
    print(f"dRoll  = {orientation_delta[0]:.12f}")
    print(f"dPitch = {orientation_delta[1]:.12f}")
    print(f"dYaw   = {orientation_delta[2]:.12f}")
    return {
        "base_capture_pose": base_pose.tolist(),
        "base_capture_joints_rad": list(p3["joints_rad"]),
        "capture_pose": capture_pose.tolist(),
        "commanded_capture_pose": target_capture_pose.tolist(),
        "base_pose_source": "init_to_capture p3 direct MoveJ measured TCP",
        "init_to_capture_waypoint_source": waypoint_source,
        "z_offset_mm": z_offset_mm,
        "z_offset_source": "storage.config.STORAGE_CAPTURE_Z_OFFSET_MM",
    }


def _wait_for_monitor(monitor: Any, timeout_sec: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while monitor.get_status()[0] is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("xArm monitor did not become ready")
        time.sleep(0.05)


def _check_xarm_api_result(label: str, result: Any) -> None:
    """Apply the same return-code convention used by existing xArm motions."""
    if result is None:
        return
    if isinstance(result, int):
        code = int(result)
    elif isinstance(result, (tuple, list)):
        code = 0 if not result else int(result[0])
    else:
        code = 0
    if code != 0:
        raise RuntimeError(f"{label} failed: code={code}, result={result!r}")


def prepare_roc_xarm_controller(
    arm: Any,
    *,
    assert_xarm_normal_fn: Callable[..., None],
    sleep_fn: Callable[[float], None] = time.sleep,
    event_sink: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Make an error-free stopped controller motion-ready without moving TCP."""
    state_before = int(arm.get_state())
    err_before, warn_before = (int(value) for value in arm.get_err_warn())
    print(
        "[ROC XARM STARTUP] "
        f"before: state={state_before}, err={err_before}, warn={warn_before}"
    )
    if err_before != 0 or warn_before != 0:
        raise RuntimeError(
            "xArm controller has an error/warning; refusing automatic clear or "
            f"prepare: state={state_before}, err={err_before}, warn={warn_before}"
        )

    pose_before = _vector("TCP pose before controller prepare", arm.get_tcp_pose(True), 6)
    controller = arm.arm
    _emit(event_sink, "motion_enable")
    _check_xarm_api_result(
        "motion_enable(True)", controller.motion_enable(enable=True)
    )
    _emit(event_sink, "set_mode")
    _check_xarm_api_result("set_mode(0)", controller.set_mode(0))
    _emit(event_sink, "set_state")
    _check_xarm_api_result("set_state(0)", controller.set_state(0))
    sleep_fn(0.2)

    state_after = int(arm.get_state())
    err_after, warn_after = (int(value) for value in arm.get_err_warn())
    print(
        "[ROC XARM STARTUP] "
        f"after: state={state_after}, err={err_after}, warn={warn_after}"
    )
    if err_after != 0 or warn_after != 0:
        raise RuntimeError(
            "xArm controller reported an error/warning after prepare: "
            f"state={state_after}, err={err_after}, warn={warn_after}"
        )
    assert_xarm_normal_fn(arm, "ROC retrieval startup after controller prepare")

    pose_after = _vector("TCP pose after controller prepare", arm.get_tcp_pose(True), 6)
    pose_delta = pose_after - pose_before
    print(
        "[ROC XARM STARTUP] controller prepare issued no pose command; "
        f"observed TCP delta={pose_delta.tolist()}"
    )
    return {
        "state_before": state_before,
        "state_after": state_after,
        "err_before": err_before,
        "warn_before": warn_before,
        "err_after": err_after,
        "warn_after": warn_after,
        "tcp_pose_before": pose_before.tolist(),
        "tcp_pose_after": pose_after.tolist(),
        "tcp_pose_delta": pose_delta.tolist(),
    }


def main() -> int:
    from detection.pro_handbook.thesis import roc_experiment as roc
    from detection.pro_handbook.thesis import roc_live

    if not roc_live.active("retrieval"):
        raise RuntimeError("this entry point requires an active retrieval ROC trial")
    trial_id = int(os.environ[roc_live.ENV_TRIAL_ID])
    row = roc.resolve_trial("retrieval", trial_id, resume=False)

    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    master_path = Path(config["books"]["master_file"]).expanduser().resolve()
    master = json.loads(master_path.read_text(encoding="utf-8"))
    book = _resolve_book(row, master)

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    import Dynamixel_win_pro_hand_book.HandBook_Retrieval as hand_api
    from xarm7.control.robot_base_coordinate import cam_mm_to_robot_mm
    from xarm.wrapper import XArmAPI
    from xarm7.control.xarm7 import MoveTCPClient, XArm7
    from xarm7.control.xarm_monitor import XArmMonitor, assert_xarm_normal, safe_motion

    node = None
    arm = None
    monitor = None
    hand = None
    motion_started = False
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = rclpy.create_node("roc_retrieval_one_trial")
        side = _resolve_shelf_side(book["bookshelf_ID"])
        print(
            "[ROC RETRIEVAL] direct init_to_capture p3 plus storage Z offset "
            "will be used; "
            "lift/init/home/navigation/retrieval_stage are disabled"
        )
        arm = connect_roc_xarm(
            node=node,
            host=config["robot"]["xarm"]["host"],
            wrapper_class=XArm7,
            move_tcp_client_class=MoveTCPClient,
            xarm_api_class=XArmAPI,
        )
        prepare_roc_xarm_controller(
            arm,
            assert_xarm_normal_fn=assert_xarm_normal,
        )
        monitor = XArmMonitor(arm, check_period=0.5, auto_stop=True)
        _wait_for_monitor(monitor)
        assert_xarm_normal(arm, "ROC retrieval startup monitor check")

        capture_setup = move_to_roc_capture_pose(
            arm=arm,
            monitor=monitor,
            safe_motion_fn=safe_motion,
            assert_xarm_normal_fn=assert_xarm_normal,
        )

        recognition_diagnostics: dict[str, Any] = {}
        transform_diagnostics: dict[str, Any] = {}

        def collect_recognition_diagnostics(
            *, shot_dir, selected_mask, result, intr, depth_scale
        ) -> None:
            active_directory = Path(os.environ[roc_live.ENV_ACTIVE_DIR])
            metadata = json.loads(
                (active_directory / "trial_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            recognition_diagnostics.update(
                {
                    "trial_metadata": metadata,
                    "artificial_result": result,
                    "artificial_observation": _mask_geometry_observation(
                        result, shot_dir
                    ),
                    "artificial_mask_area_px": int(
                        np.count_nonzero(selected_mask)
                    ),
                    "shot_dir": Path(shot_dir),
                    "intr": intr,
                    "depth_scale": float(depth_scale),
                }
            )

        handeye_defaults = cam_mm_to_robot_mm.__kwdefaults__ or {}
        handeye_path = Path(handeye_defaults["handeye_json_path"])
        handeye_dy_adj_mm = float(handeye_defaults.get("dy_adj_mm", 0.0))

        def transform_with_diagnostics(
            candidate_arm: Any,
            camera_point_mm: np.ndarray,
        ) -> np.ndarray:
            capture_tcp_pose = _vector(
                "hand-eye capture TCP pose",
                candidate_arm.get_tcp_pose(True),
                6,
            )
            robot_point_mm = cam_mm_to_robot_mm(
                candidate_arm,
                camera_point_mm,
                handeye_json_path=handeye_path,
                dy_adj_mm=handeye_dy_adj_mm,
                tcp_pose=capture_tcp_pose,
            )
            try:
                handeye_json = json.loads(
                    handeye_path.read_text(encoding="utf-8")
                )
                transform_diagnostics.update(
                    {
                        "capture_tcp_pose": capture_tcp_pose.tolist(),
                        "handeye_json_path": str(handeye_path),
                        "handeye_json_key_used": "T_cam_tcp",
                        "transform_composition": (
                            "T_robot_tcp * JSON[T_cam_tcp]"
                        ),
                        "handeye_matrix_used": handeye_json["T_cam_tcp"],
                        "dy_adj_mm": handeye_dy_adj_mm,
                    }
                )
            except Exception as exc:
                print(
                    "[ROC POSITION DIAGNOSTICS] hand-eye detail logging failed: "
                    f"{exc}"
                )
            return np.asarray(robot_point_mm, dtype=np.float64)

        def record_pre_motion_position_diagnostics(
            target_values: dict[str, Any],
        ) -> None:
            metadata = recognition_diagnostics.get("trial_metadata", {})
            artificial = recognition_diagnostics["artificial_observation"]
            gt_path = Path(metadata["gt_mask_path"])
            gt_mask_u8 = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if gt_mask_u8 is None:
                recognition_diagnostics["gt_diagnostic_error"] = (
                    f"GT mask could not be read: {gt_path}"
                )
            else:
                try:
                    gt_result, gt_shot_dir = (
                        run_gt_mask_position_diagnostics_roc(
                            shot_dir=recognition_diagnostics["shot_dir"],
                            gt_mask=gt_mask_u8 > 0,
                            intr=recognition_diagnostics["intr"],
                            depth_scale=recognition_diagnostics["depth_scale"],
                        )
                    )
                    gt_observation = _mask_geometry_observation(
                        gt_result, gt_shot_dir
                    )
                    gt_camera_mm = _vector(
                        "GT diagnostic camera point",
                        gt_result["point_3d"],
                        3,
                    ) * 1000.0
                    gt_robot_mm = cam_mm_to_robot_mm(
                        arm,
                        gt_camera_mm,
                        handeye_json_path=handeye_path,
                        dy_adj_mm=handeye_dy_adj_mm,
                        tcp_pose=transform_diagnostics["capture_tcp_pose"],
                    )
                    recognition_diagnostics.update(
                        {
                            "gt_result": gt_result,
                            "gt_observation": gt_observation,
                            "gt_mask_area_px": int(
                                np.count_nonzero(gt_mask_u8)
                            ),
                        }
                    )
                    transform_diagnostics["gt_robot_point_mm"] = (
                        gt_robot_mm.tolist()
                    )
                except Exception as exc:
                    recognition_diagnostics["gt_diagnostic_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    print(
                        "[ROC POSITION DIAGNOSTICS] GT-only geometry failed; "
                        "the already-calculated artificial-mask target is "
                        f"unchanged: {exc}"
                    )
            payload: dict[str, Any] = {
                "trial_id": metadata.get("trial_id", trial_id),
                "actual_iou": metadata.get("actual_iou"),
                "error_type": metadata.get("error_type"),
                "target_iou_bin": metadata.get("target_iou_bin"),
                **artificial,
                "camera_point_xyz": {
                    "value": target_values["camera_point_mm"].tolist(),
                    "unit": "mm",
                },
                "hand_eye": dict(transform_diagnostics),
                "transformed_base_point_xyz": {
                    "value": target_values["robot_point_mm"].tolist(),
                    "unit": "mm",
                },
                "adjusted_grasp_roll_rad": float(
                    target_values["adjusted_roll_rad"]
                ),
                "adjusted_grasp_roll_deg": float(
                    np.degrees(target_values["adjusted_roll_rad"])
                ),
                "final_grasp_target_pose": None,
                "commanded_tcp_pose": None,
                "actual_tcp_pose_after_motion": None,
                "command_minus_actual": None,
                "determinism": {
                    "artificial_mask": "deterministic from trial random_seed",
                    "depth_median_and_range_filter": "deterministic",
                    "open3d_plane_ransac": (
                        "potentially non-deterministic; no explicit seed"
                    ),
                    "pca_and_target_selection": (
                        "deterministic for a fixed RANSAC inlier set"
                    ),
                },
                "depth_target_semantics": (
                    "one selected RANSAC-inlier pixel after selected-mask "
                    "median +/-30 raw-unit filtering; not an averaged target depth"
                ),
                "artificial_mask_area_px": recognition_diagnostics.get(
                    "artificial_mask_area_px"
                ),
                "gt_diagnostic_error": recognition_diagnostics.get(
                    "gt_diagnostic_error"
                ),
            }
            gt = recognition_diagnostics.get("gt_observation")
            gt_robot = transform_diagnostics.get("gt_robot_point_mm")
            if isinstance(gt, dict) and gt_robot is not None:
                gt = dict(gt)
                gt["transformed_base_point_xyz_mm"] = list(gt_robot)
                artificial_uv = np.asarray(
                    [artificial["2d_grasp_u"], artificial["2d_grasp_v"]],
                    dtype=np.float64,
                )
                gt_uv = np.asarray(
                    [gt["2d_grasp_u"], gt["2d_grasp_v"]],
                    dtype=np.float64,
                )
                delta_uv = artificial_uv - gt_uv
                delta_camera = (
                    np.asarray(artificial["camera_point_xyz_mm"], dtype=float)
                    - np.asarray(gt["camera_point_xyz_mm"], dtype=float)
                )
                delta_base = (
                    np.asarray(target_values["robot_point_mm"], dtype=float)
                    - np.asarray(gt_robot, dtype=float)
                )
                raw_orientation_delta = math.atan2(
                    math.sin(
                        float(target_values["raw_roll_rad"])
                        - float(
                            gt["estimated_orientation"]["pca_roll_rad"]
                        )
                    ),
                    math.cos(
                        float(target_values["raw_roll_rad"])
                        - float(
                            gt["estimated_orientation"]["pca_roll_rad"]
                        )
                    ),
                )
                payload["gt_reference"] = gt
                payload["gt_vs_artificial"] = {
                    "delta_definition": "artificial_minus_gt",
                    "delta_2d_grasp_px": {
                        "du": float(delta_uv[0]),
                        "dv": float(delta_uv[1]),
                        "norm": float(np.linalg.norm(delta_uv)),
                    },
                    "delta_camera_xyz_mm": delta_camera.tolist(),
                    "delta_camera_norm_mm": float(
                        np.linalg.norm(delta_camera)
                    ),
                    "delta_base_xyz_mm": delta_base.tolist(),
                    "delta_base_norm_mm": float(np.linalg.norm(delta_base)),
                    "delta_orientation_rad": raw_orientation_delta,
                    "delta_orientation_deg": float(
                        np.degrees(raw_orientation_delta)
                    ),
                }
            roc_live.record_retrieval_position_diagnostics(payload)

        target = calculate_roc_grasp_target(
            arm=arm,
            recognize_fn=lambda: run_capture_and_pca_roc(
                roc_live_module=roc_live,
                diagnostics_sink=collect_recognition_diagnostics,
            ),
            transform_fn=transform_with_diagnostics,
            confirm_fn=roc_live.confirm_pre_motion,
            position_diagnostics_fn=record_pre_motion_position_diagnostics,
            validity_context={
                "roc_capture_pose": capture_setup["capture_pose"],
                "base_retrieval_capture_pose": capture_setup[
                    "base_capture_pose"
                ],
                "capture_z_offset_mm": capture_setup["z_offset_mm"],
                "capture_z_offset_source": capture_setup[
                    "z_offset_source"
                ],
            },
        )
        hand = hand_api.init_dynamixels()
        roc_live.mark_robot_motion_started("retrieval")
        motion_started = True
        motion_outcome = run_retrieval_motion(
            arm=arm,
            hand=hand,
            hand_api=hand_api,
            monitor=monitor,
            side=side,
            target=target,
            capture_pose=capture_setup["capture_pose"],
            base_capture_pose=capture_setup["base_capture_pose"],
            base_capture_joints_rad=capture_setup["base_capture_joints_rad"],
            safe_motion_fn=safe_motion,
            assert_xarm_normal_fn=assert_xarm_normal,
            collision_progress_fn=(
                roc_live.record_retrieval_collision_progress
            ),
            approach_diagnostics_fn=(
                roc_live.record_retrieval_position_diagnostics
            ),
        )
        hand = motion_outcome.hand
        if motion_outcome.collision_detected:
            roc_live.record_retrieval_collision_result(
                motion_outcome.collision_metadata,
            )
        else:
            roc_live.record_manual_success("retrieval")
        return 0
    except KeyboardInterrupt:
        if motion_started and arm is not None:
            arm.emergency_stop()
        return 130
    except Exception:
        if motion_started and arm is not None:
            arm.emergency_stop()
        raise
    finally:
        if monitor is not None:
            monitor.stop()
        if hand is not None:
            try:
                hand.disable_torque(hand_api.GRIPPER_ID)
            except Exception:
                pass
            try:
                hand.close_port()
            except Exception:
                pass
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:
                pass
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
