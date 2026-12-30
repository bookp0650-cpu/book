"""Image-merge-only geometry: separate local reference depth from shelf-plane depth.

Derived from Storage_SAM3.py supplied 2026-12-13. The original module is not
modified; its existing utilities and constants are reused. No SAM3 inference
is added for the precomputed recognition path.
"""
from __future__ import annotations

from detection.pro_handbook.sam_py_demo import Storage_SAM3 as _original
DEFAULT_HELD_BOOK_CONFIG = _original.DEFAULT_HELD_BOOK_CONFIG
DEPTH_REF_METHOD = _original.DEPTH_REF_METHOD
Path = _original.Path
STORAGE_GEOMETRY_APPLY_LEGACY_DEPTH_IGNORE = _original.STORAGE_GEOMETRY_APPLY_LEGACY_DEPTH_IGNORE
STORAGE_GEOMETRY_COORDINATE_TRANSFORM_METHOD = _original.STORAGE_GEOMETRY_COORDINATE_TRANSFORM_METHOD
STORAGE_GEOMETRY_CROP_Y_MAX = _original.STORAGE_GEOMETRY_CROP_Y_MAX
STORAGE_GEOMETRY_CROP_Y_MIN = _original.STORAGE_GEOMETRY_CROP_Y_MIN
STORAGE_GEOMETRY_DEPTH_FILTER_METHOD = _original.STORAGE_GEOMETRY_DEPTH_FILTER_METHOD
STORAGE_GEOMETRY_PLANE_MIN_INLIERS = _original.STORAGE_GEOMETRY_PLANE_MIN_INLIERS
STORAGE_GEOMETRY_PLANE_RANSAC_MAX_ITER = _original.STORAGE_GEOMETRY_PLANE_RANSAC_MAX_ITER
STORAGE_GEOMETRY_PLANE_RANSAC_THRESHOLD_M = _original.STORAGE_GEOMETRY_PLANE_RANSAC_THRESHOLD_M
STORAGE_GEOMETRY_SURFACE_CLEARANCE_M = _original.STORAGE_GEOMETRY_SURFACE_CLEARANCE_M
STORAGE_GEOMETRY_SURFACE_DEPTH_TOL_M = _original.STORAGE_GEOMETRY_SURFACE_DEPTH_TOL_M
STORAGE_GEOMETRY_SURFACE_GAP_PX = _original.STORAGE_GEOMETRY_SURFACE_GAP_PX
STORAGE_GEOMETRY_SURFACE_SIDE_MARGIN_PX = _original.STORAGE_GEOMETRY_SURFACE_SIDE_MARGIN_PX
STORAGE_GEOMETRY_SURFACE_STRIDE = _original.STORAGE_GEOMETRY_SURFACE_STRIDE
STORAGE_GEOMETRY_USE_PLANE_CORRECTION = _original.STORAGE_GEOMETRY_USE_PLANE_CORRECTION
STORAGE_TARGET_3D_MODE = _original.STORAGE_TARGET_3D_MODE
STORAGE_TARGET_Y_FROM_SPACE_TOP_PX = _original.STORAGE_TARGET_Y_FROM_SPACE_TOP_PX
_add_timing_ms = _original._add_timing_ms
_apply_legacy_depth_ignore = _original._apply_legacy_depth_ignore
_fix_gt_target_space_before_error_injection = _original._fix_gt_target_space_before_error_injection
_normalize_target_3d_mode = _original._normalize_target_3d_mode
_point_on_target_ray_at_z = _original._point_on_target_ray_at_z
_replace_selected_space_mask_and_metadata = _original._replace_selected_space_mask_and_metadata
_save_geometry_debug = _original._save_geometry_debug
_selected_mask_bbox = _original._selected_mask_bbox
asdict = _original.asdict
calculate_depth_ref_from_roi = _original.calculate_depth_ref_from_roi
collect_non_held_book_spine_surface_points = _original.collect_non_held_book_spine_surface_points
detect_held_book_spines = _original.detect_held_book_spines
extract_real_world_left_neighbor_inner_bottom = _original.extract_real_world_left_neighbor_inner_bottom
json = _original.json
legacy_geometry = _original.legacy_geometry
math = _original.math
np = _original.np
recognize_storage_space = _original.recognize_storage_space
selected_space_override_correspondence = _original.selected_space_override_correspondence
storage_geometry_run_kwargs = _original.storage_geometry_run_kwargs
storage_recognition = _original.storage_recognition
time = _original.time


# 左右の背表紙で裏付けられた隙間だけを幾何計算に使用する。
# 1280px幅を基準とした暫定値。横方向にマスクを拡張しない。
def _supported_gap(raw, spines, ends=None):
    mask = np.asarray(raw, dtype=bool)
    books = np.asarray(spines, dtype=bool)
    if mask.ndim != 2 or books.ndim != 3 or books.shape[1:] != mask.shape or len(books) < 2:
        raise RuntimeError("Gap guard: need two distinct spine masks")
    h,w = mask.shape
    occupied = books.any(axis=0)
    if ends is not None and np.size(ends):
        e = np.asarray(ends, dtype=bool)
        if e.ndim != 3 or e.shape[1:] != mask.shape:
            raise RuntimeError("Gap guard: invalid bookend masks")
        occupied |= e.any(axis=0)
    slack = max(1, round(4*w/1280))
    min_width = max(2, round(3*w/1280))
    required = max(12, round(.30 * np.count_nonzero(mask.any(axis=1))))
    runs = []
    for y in np.flatnonzero(mask.any(axis=1)):
        row = mask[y] & ~occupied[y]
        bounds = np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
        valid = []
        for a,b in bounds:
            if b-a < min_width:
                continue
            left = np.flatnonzero(books[:,y,max(0,a-slack-1):a].any(axis=1))
            right = np.flatnonzero(books[:,y,b:b+slack+1].any(axis=1))
            if left.size == right.size == 1 and left[0] != right[0]:
                valid.append((int(y),int(a),int(b),int(left[0]),int(right[0])))
        if len(valid) != 1:
            continue
        item = valid[0]
        if runs:
            prev = runs[-1][-1]
            if (item[0] == prev[0]+1 and item[3:] == prev[3:]
                    and item[1] < prev[2] and item[2] > prev[1]):
                runs[-1].append(item)
                continue
        runs.append([item])
    runs.sort(key=len,reverse=True)
    if not runs or len(runs[0]) < required:
        raise RuntimeError("Gap guard: insufficient contiguous bilateral support")
    if len(runs)>1 and len(runs[1]) >= .6*len(runs[0]):
        raise RuntimeError("Gap guard: ambiguous supported segments")
    clean = np.zeros_like(mask)
    for y,a,b,_,_ in runs[0]:
        clean[y,a:b] = True
    return clean, dict(pair=list(runs[0][0][3:]),raw_top=int(np.where(mask)[0].min()),
                       top=runs[0][0][0],bottom=runs[0][-1][0],rows=len(runs[0]),
                       removed_px=int(mask.sum()-clean.sum()))


def _check_gap_pixel(mask, pixel):
    x,y = [int(round(float(v))) for v in pixel]
    h,w = mask.shape
    if not (0 <= x < w and 0 <= y < h and mask[y,x]):
        raise RuntimeError(f"Gap guard: target ({x},{y}) outside supported gap; insertion blocked")


# 1280 px幅での暫定値。実幅は挿入姿勢での横方向の投影幅を指定。
# None のときは画像上の余白のみ。中心がTCPと一致する場合の近似。
SPACER_TIP_WIDTH_MM = None
GAP_TARGET_INSET_MM = 10.0  # 目標の画像行を固定し、斜辺からの垂直距離を指定
GAP_MARGIN_PX = 3.0
GAP_RANSAC_TOL_PX = 3.0
GAP_LOCAL_TOL_PX = 4.0


def _fit_edge(y, x, tol):
    """Deterministic two-point RANSAC on x(y), followed by inlier least squares."""
    best = None
    rng = np.random.default_rng(71)
    for i, j in rng.integers(0, len(y), size=(160, 2)):
        if abs(y[i] - y[j]) < .25 * np.ptp(y):
            continue
        slope = (x[j] - x[i]) / (y[j] - y[i])
        err = np.abs(x - (x[i] + slope * (y - y[i])))
        keep = err <= tol
        score = (int(keep.sum()), -float(np.median(err)))
        if best is None or score > best[0]:
            best = score, keep
    if best is None or best[0][0] < .65 * len(y):
        raise RuntimeError("Gap guard: unreliable edge fit")
    a, b = np.polyfit(y[best[1]], x[best[1]], 1)
    keep = np.abs(x - (a*y + b)) <= tol
    if keep.mean() < .65:
        raise RuntimeError("Gap guard: unstable edge fit")
    return float(a), float(b), keep


def _guard_line(mask, side, y0, legacy_start, legacy_end):
    y = np.flatnonzero(mask.any(axis=1))
    rows = mask[y]
    left = rows.argmax(axis=1)
    right = mask.shape[1] - 1 - rows[:, ::-1].argmax(axis=1)
    scale = mask.shape[1] / 1280.
    side = str(side).strip().lower()
    if side not in ("left", "right"):
        # Some legacy versions use different side labels.
        x1, y1 = legacy_start
        x2, y2 = legacy_end
        if y1 == y2:
            raise RuntimeError("Gap guard: horizontal guide")
        ref = x1 + (x2-x1)*(y-y1)/(y2-y1)
        dl, dr = [np.median(np.abs(ref-e)) for e in (left, right)]
        if abs(dl-dr) < 2*scale:
            raise RuntimeError("Gap guard: ambiguous guide side")
        side = "left" if dl < dr else "right"
    edge = left if side == "left" else right
    a, b, keep = _fit_edge(y, edge, max(1., GAP_RANSAC_TOL_PX*scale))
    band = np.abs(y-y0) <= 5
    if band.sum() != 11 or keep[band].sum() < 7:
        raise RuntimeError("Gap guard: unreliable local boundary")
    predicted = a*y0+b
    local = float(np.median(edge[band]-a*(y[band]-y0)))
    actual = int(edge[y == y0][0])
    if max(abs(predicted-local), abs(predicted-actual)) > GAP_LOCAL_TOL_PX*scale:
        raise RuntimeError("Gap guard: guide disagrees with insertion row")
    yy = [int(y[keep][0]), int(y[keep][-1])]
    if legacy_start[1] > legacy_end[1]:
        yy.reverse()
    points = [(int(round(a*t+b)), t) for t in yy]
    if not all(0 <= x < mask.shape[1] for x, _ in points):
        raise RuntimeError("Gap guard: invalid guide endpoints")
    return points, dict(side=side, slope=a, fitted_x=predicted, row_edge_x=actual,
                        local_x=local, inliers=int(keep.sum()), target_y=int(y0))


def _guard_target(mask, info, fx, fy, depth_m):
    mask = np.asarray(mask, dtype=bool)
    fx, fy, depth_m = float(fx), float(fy), float(depth_m)
    if (mask.ndim != 2 or not all(np.isfinite(t) and t > 0
            for t in (fx, fy, depth_m, GAP_TARGET_INSET_MM))):
        raise RuntimeError("Gap guard: invalid mask or projection parameters")
    y = int(info["target_y"])
    side = info["side"]
    edge = float(info["fitted_x"])
    if (side not in ("left", "right") or not 2 <= y < mask.shape[0]-2
            or not 0 <= edge < mask.shape[1]):
        raise RuntimeError("Gap guard: invalid edge or target height")
    scale = mask.shape[1]/1280.
    radius = max(1, int(np.ceil(GAP_MARGIN_PX*scale)))
    if SPACER_TIP_WIDTH_MM is not None:
        width = float(SPACER_TIP_WIDTH_MM)
        if not all(np.isfinite(v) and v > 0 for v in (width, fx, depth_m)):
            raise RuntimeError("Gap guard: invalid tip projection")
        radius += int(np.ceil(width * fx / (2000.*depth_m)))
    # Require the entire horizontal footprint in each of five nearby rows.
    common = np.flatnonzero(mask[y-2:y+3].all(axis=0))
    if not len(common) or common[-1]-common[0]+1 != len(common):
        raise RuntimeError("Gap guard: no continuous local opening")
    lo, hi = int(common[0])+radius, int(common[-1])-radius
    if lo > hi:
        raise RuntimeError("Gap guard: insufficient local opening for margin")
    # 元の局所境界チェックは、補正前の許容端に対して行う。
    nearest = lo if side == "left" else hi
    if abs(nearest-info["row_edge_x"]) > radius + 2*abs(info["slope"]) + GAP_LOCAL_TOL_PX*scale:
        raise RuntimeError("Gap guard: irregular local edge")
    # 画像右辺は実世界の左の本。画像左辺は実世界の右の本。
    sign = -1 if side == "right" else 1
    px_per_mm = fx / (1000.0 * depth_m)
    # 基準深度の平面に投影した斜辺 X = m Y + b。
    # 行を固定した点の垂直距離は |X - m Y - b| / hypot(1,m)。
    metric_slope = float(info["slope"]) * fy / fx
    factor = float(np.hypot(1.0, metric_slope))
    if not np.isfinite(factor):
        raise RuntimeError("Gap guard: invalid metric slope")
    requested = edge + sign * GAP_TARGET_INSET_MM * factor * px_per_mm
    x = int(np.clip(round(requested), lo, hi))
    if not mask[y-2:y+3, x-radius:x+radius+1].all():
        raise RuntimeError("Gap guard: invalid final footprint")
    info.update(method="edge_normal_v2", radius_px=radius,
                tip_width_mm=SPACER_TIP_WIDTH_MM, allowed_x=[lo, hi],
                requested_inset_mm=GAP_TARGET_INSET_MM, requested_x=float(requested),
                clamped=bool(round(requested) != x), selected_x=x,
                horizontal_inset_mm=float(sign*(x-edge)/px_per_mm),
                actual_inset_mm=float(sign*(x-edge)/(px_per_mm*factor)))
    return (x, y)


def calculate_geometry_from_selected_space(
    rgb: np.ndarray,
    depth_u16: np.ndarray,
    intr: rs.intrinsics,
    depth_scale: float,
    recognition: storage_recognition.StorageRecognitionResult,
    *,
    output_dir: str | Path,
    crop_y_min: int = STORAGE_GEOMETRY_CROP_Y_MIN,
    crop_y_max: int = STORAGE_GEOMETRY_CROP_Y_MAX,
    target_y_from_space_top_px: int = STORAGE_TARGET_Y_FROM_SPACE_TOP_PX,
    delta_depth_m: float = 0.03,
    surface_depth_tol_m: float = STORAGE_GEOMETRY_SURFACE_DEPTH_TOL_M,
    surface_side_margin_px: int = STORAGE_GEOMETRY_SURFACE_SIDE_MARGIN_PX,
    surface_gap_px: int = STORAGE_GEOMETRY_SURFACE_GAP_PX,
    surface_stride: int = STORAGE_GEOMETRY_SURFACE_STRIDE,
    use_plane_correction: bool = STORAGE_GEOMETRY_USE_PLANE_CORRECTION,
    target_3d_mode: str = STORAGE_TARGET_3D_MODE,
    plane_ransac_threshold_m: float = (
        STORAGE_GEOMETRY_PLANE_RANSAC_THRESHOLD_M
    ),
    plane_ransac_max_iter: int = STORAGE_GEOMETRY_PLANE_RANSAC_MAX_ITER,
    plane_min_inliers: int = STORAGE_GEOMETRY_PLANE_MIN_INLIERS,
    surface_clearance_m: float = STORAGE_GEOMETRY_SURFACE_CLEARANCE_M,
    apply_legacy_depth_ignore: bool = (
        STORAGE_GEOMETRY_APPLY_LEGACY_DEPTH_IGNORE
    ),
    depth_filter_method: str = STORAGE_GEOMETRY_DEPTH_FILTER_METHOD,
    coordinate_transform_method: str = (
        STORAGE_GEOMETRY_COORDINATE_TRANSFORM_METHOD
    ),
    inference_metadata: dict[str, Any] | None = None,
    spine_instances: InstanceSet | None = None,
    end_instances: InstanceSet | None = None,
    held_book_config: HeldBookDetectionConfig = DEFAULT_HELD_BOOK_CONFIG,
    timing_sink: dict[str, float] | None = None,
    depth_ref_u16_override: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Apply Storage_rev geometry to the immutable selected SAM3 space mask."""
    geometry_total_started = time.perf_counter()
    geometry_tracked_keys = (
        "depth_ref_calculation_ms",
        "ransac_plane_calculation_ms",
        "target_point_calculation_ms",
        "debug_image_generation_ms",
        "png_jpg_save_ms",
        "binary_file_save_ms",
        "json_metadata_save_ms",
    )
    geometry_before = {
        key: timing_sink.get(key, 0.0) if timing_sink is not None else 0.0
        for key in geometry_tracked_keys
    }
    target_3d_mode = _normalize_target_3d_mode(target_3d_mode)
    image = np.asarray(rgb)
    depth = np.asarray(depth_u16)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"expected uint16 depth HxW, got {depth.shape} {depth.dtype}")
    if image.shape[:2] != depth.shape:
        raise ValueError(
            f"RGB/depth shape mismatch: rgb={image.shape[:2]} depth={depth.shape}"
        )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    selected_mask = recognition.selected_space_mask.astype(np.uint8, copy=False)
    selected_mask_before_geometry = selected_mask.copy()
    bbox = _selected_mask_bbox(selected_mask)
    ys, xs = np.where(selected_mask > 0)

    try:
        p0, p1, guide_boundary_points, guide_side, guide_info = (
            legacy_geometry.extract_tilted_boundary_line(
                selected_mask,
                default_side="left",
            )
        )
    except Exception as exc:
        raise RuntimeError(f"geometry calculation failed: guide boundary: {exc}") from exc
    space_image_top_y = int(ys.min())
    space_image_bottom_y = int(ys.max())
    space_height_px = space_image_bottom_y - space_image_top_y + 1
    if space_height_px <= int(target_y_from_space_top_px):
        raise RuntimeError(
            "geometry calculation failed: target位置まで高さ不足: "
            f"height={space_height_px}px, "
            f"required>{target_y_from_space_top_px}px"
        )
    target_y_px = space_image_top_y + int(target_y_from_space_top_px)
    guarded_live = (getattr(recognition, "final_space_selection", None) or {}).get(
        "override_source") == "bilateral_spine_support"
    if guarded_live:
        (p0, p1), guard_info = _guard_line(
            selected_mask, guide_side, target_y_px, p0, p1)
        guide_info = dict(guide_info, gap_guard=guard_info)
    line_p0 = (int(round(float(p0[0]))), int(round(float(p0[1]))))
    line_p1 = (int(round(float(p1[0]))), int(round(float(p1[1]))))
    dx = float(line_p1[0] - line_p0[0])
    dy = float(line_p1[1] - line_p0[1])
    angle_rad = float(np.arctan2(dy, dx))
    angle_deg = float(np.degrees(angle_rad))

    target_started = time.perf_counter()
    target_px_selected = legacy_geometry.select_target_pixel_on_line_by_y(
        line_p0,
        line_p1,
        target_y_px=target_y_px,
        width=image.shape[1],
        height=image.shape[0],
    )
    _add_timing_ms(
        timing_sink,
        "target_point_calculation_ms",
        time.perf_counter() - target_started,
    )
    held_detection = (inference_metadata or {}).get(
        "held_book_detection",
        {},
    )
    if held_detection:
        held_book_detection_summary = held_detection
        held_book_spine_indices = {
            int(index)
            for index in held_detection.get("held_book_spine_indices", [])
        }
        held_book_detection_records = held_detection.get("instances", [])
    elif spine_instances is not None:
        held_book_detection_records, fallback_held_summary = detect_held_book_spines(
            spine_instances,
            held_book_config,
            depth_u16=depth,
            intr=intr,
            depth_scale=depth_scale,
            return_summary=True,
        )
        if fallback_held_summary.get("status") == "undetermined":
            raise RuntimeError(
                "geometry calculation failed: held-book detection "
                f"undetermined: {fallback_held_summary.get('reason')}"
            )
        held_book_detection_summary = fallback_held_summary
        held_book_spine_indices = {
            int(item["instance_index"])
            for item in held_book_detection_records
            if item.get("is_held_book")
        }
    else:
        held_book_detection_summary = {
            "status": "unavailable",
            "reason": "spine_instances_unavailable",
        }
        held_book_detection_records = []
        held_book_spine_indices = set()

    held_application_policy = (inference_metadata or {}).get(
        "held_book_application_policy",
        {},
    )
    if not bool(
        held_application_policy.get("ransac_point_exclusion_enabled", True)
    ):
        held_book_spine_indices = set()

    surface_points = np.zeros((0, 3), dtype=np.float32)
    surface_pixels = np.zeros((0, 2), dtype=np.int32)
    ransac_point_stats: dict[str, Any] = {
        "source": "unavailable_without_spine_instances",
        "valid_point_count": 0,
    }
    if spine_instances is not None:
        surface_points, surface_pixels, ransac_point_stats = (
            collect_non_held_book_spine_surface_points(
                depth,
                intr,
                depth_scale,
                spine_instances,
                held_book_spine_indices,
                crop_y_min=crop_y_min,
                crop_y_max=crop_y_max,
                stride=surface_stride,
                z_min_m=0.1,
                z_max_m=1.5,
            )
        )
    # Reference median and plane fitting use different measured pixel sets.
    ref_depth = depth if depth_ref_u16_override is None else np.asarray(depth_ref_u16_override)
    if ref_depth.shape != depth.shape or ref_depth.dtype != np.uint16:
        raise ValueError("Separate depth-ref image must match the geometry depth shape and dtype")
    depth_ref_started = time.perf_counter()
    (
        depth_ref_m,
        depth_ref_valid_pixel_count,
        depth_ref_roi,
    ) = calculate_depth_ref_from_roi(
        ref_depth,
        depth_scale,
        recognition.roi,
    )
    if guarded_live:
        guard_info["guide_pixel"] = [int(v) for v in target_px_selected]
        target_px_selected = _guard_target(selected_mask, guard_info, intr.fx, intr.fy, depth_ref_m)
        _check_gap_pixel(selected_mask, target_px_selected)
        storage_recognition.write_json(output_path / "gap_target.json", guard_info)
        print(f"[GAP TARGET] {guard_info}")
    _add_timing_ms(
        timing_sink,
        "depth_ref_calculation_ms",
        time.perf_counter() - depth_ref_started,
    )
    print(
        "[STORAGE DEPTH REF] "
        "method=roi_median, range=(0.25,0.5)m, "
        f"depth={depth_ref_m:.6f}m, "
        f"valid_pixels={depth_ref_valid_pixel_count}"
    )
    plane = None
    inlier_mask = np.zeros((surface_points.shape[0],), dtype=bool)
    plane_correction_used = False
    first_target_cam_raw: np.ndarray | None = None
    first_target_cam: np.ndarray | None = None
    target_3d_source: str | None = None
    fallback_used = False
    fallback_reason: str | None = None
    if use_plane_correction and surface_points.shape[0] >= 3:
        ransac_started = time.perf_counter()
        plane, inlier_mask = legacy_geometry.fit_plane_ransac(
            surface_points,
            distance_threshold_m=plane_ransac_threshold_m,
            max_iter=plane_ransac_max_iter,
            min_inliers=plane_min_inliers,
            random_seed=0,
        )
        _add_timing_ms(
            timing_sink,
            "ransac_plane_calculation_ms",
            time.perf_counter() - ransac_started,
        )
    target_started = time.perf_counter()
    if target_3d_mode == "depth_ref":
        if (
            depth_ref_m is None
            or not math.isfinite(depth_ref_m)
            or depth_ref_m <= 0.0
        ):
            raise RuntimeError(
                "geometry calculation failed: target_3d_mode=depth_ref "
                f"requires finite positive depth_ref_m, got {depth_ref_m!r}"
            )
        first_target_cam_raw = _point_on_target_ray_at_z(
            target_px_selected,
            intr,
            depth_ref_m,
        )
        first_target_cam = first_target_cam_raw.copy()
        target_3d_source = "depth_ref"
    else:
        if plane is not None:
            try:
                first_target_cam_raw = (
                    legacy_geometry.intersect_pixel_ray_with_plane(
                        target_px_selected,
                        intr,
                        plane,
                        surface_clearance_m=0.0,
                    )
                )
                first_target_cam = legacy_geometry.intersect_pixel_ray_with_plane(
                    target_px_selected,
                    intr,
                    plane,
                    surface_clearance_m=surface_clearance_m,
                )
                plane_correction_used = True
                target_3d_source = "non_held_book_spine_ransac_plane"
            except Exception as exc:
                fallback_reason = f"book_spine_plane_intersection_failed:{exc}"
        elif use_plane_correction and surface_points.shape[0] >= 3:
            fallback_reason = "book_spine_plane_ransac_failed"
        elif not use_plane_correction:
            fallback_reason = "book_spine_plane_disabled"
        else:
            fallback_reason = "insufficient_book_spine_depth_points_for_ransac"

        if first_target_cam is None:
            fallback_used = True
            try:
                target_depth_point = legacy_geometry.deproject_single_pixel_to_3d(
                    target_px_selected,
                    depth,
                    intr,
                    depth_scale,
                    search_radius_px=5,
                    z_min_m=0.1,
                    z_max_m=1.5,
                )
                first_target_cam_raw = target_depth_point.copy()
                if len(surface_points):
                    first_target_cam = (
                        legacy_geometry.fallback_correct_point_z_by_median_surface(
                            target_depth_point,
                            surface_points,
                            surface_clearance_m=surface_clearance_m,
                        )
                    )
                    target_3d_source = (
                        "target_depth_neighborhood_with_book_spine_median_z"
                    )
                else:
                    first_target_cam = target_depth_point
                    target_3d_source = "target_depth_neighborhood"
            except Exception as target_depth_exc:
                if len(surface_points):
                    median_z = float(np.median(surface_points[:, 2]))
                    first_target_cam_raw = _point_on_target_ray_at_z(
                        target_px_selected,
                        intr,
                        median_z,
                    )
                    first_target_cam = first_target_cam_raw.copy()
                    first_target_cam[2] -= float(surface_clearance_m)
                    target_3d_source = "non_held_book_spine_median_depth"
                    fallback_reason = (
                        f"{fallback_reason};target_depth_invalid:{target_depth_exc}"
                    )
                else:
                    raise RuntimeError(
                        "geometry calculation failed: no valid non-held book-spine "
                        "Depth plane/representative Depth and target Depth is invalid: "
                        f"{target_depth_exc}"
                    ) from target_depth_exc

    _add_timing_ms(
        timing_sink,
        "target_point_calculation_ms",
        time.perf_counter() - target_started,
    )

    assert first_target_cam is not None
    assert first_target_cam_raw is not None

    real_world_left_neighbor_info: dict[str, Any] = {
        "real_world_left_neighbor_book_mask_index": None,
        "real_world_left_neighbor_book_inner_bottom_px": None,
        "real_world_left_neighbor_book_inner_bottom_cam_m": None,
        "real_world_left_neighbor_book_reference_method": (
            "unavailable_until_selected-pair book mask and RANSAC plane exist"
        ),
        "real_world_left_neighbor_book_geometry_error": None,
    }
    real_world_left_neighbor_mask: np.ndarray | None = None
    if spine_instances is not None:
        try:
            (
                real_world_left_neighbor_info,
                real_world_left_neighbor_mask,
            ) = extract_real_world_left_neighbor_inner_bottom(
                recognition,
                spine_instances,
            )
            real_world_left_neighbor_info[
                "real_world_left_neighbor_book_inner_bottom_cam_m"
            ] = None
            real_world_left_neighbor_info[
                "real_world_left_neighbor_book_geometry_error"
            ] = None
            if plane is None:
                raise RuntimeError(
                    "RANSAC shelf-front plane is unavailable for B 3D projection"
                )
            bottom_px_value = real_world_left_neighbor_info[
                "real_world_left_neighbor_book_inner_bottom_px"
            ]
            bottom_px = (int(bottom_px_value[0]), int(bottom_px_value[1]))
            bottom_cam = legacy_geometry.intersect_pixel_ray_with_plane(
                bottom_px,
                intr,
                plane,
                surface_clearance_m=0.0,
            )
            real_world_left_neighbor_info[
                "real_world_left_neighbor_book_inner_bottom_cam_m"
            ] = bottom_cam.astype(np.float64).tolist()
            real_world_left_neighbor_info[
                "real_world_left_neighbor_book_3d_method"
            ] = "B pixel ray intersection with non-held-book RANSAC shelf-front plane"
        except Exception as exc:
            real_world_left_neighbor_info[
                "real_world_left_neighbor_book_geometry_error"
            ] = f"{type(exc).__name__}: {exc}"

    try:
        target_px_projected = legacy_geometry.project_cam_point_to_pixel(
            first_target_cam,
            intr,
        )
    except Exception:
        if guarded_live:
            raise RuntimeError("Gap guard: target reprojection failed")
        target_px_projected = target_px_selected
    if guarded_live:
        _check_gap_pixel(selected_mask, target_px_projected)
        if tuple(round(float(v)) for v in target_px_projected) != target_px_selected:
            raise RuntimeError("Gap guard: reprojection changed the checked target")

    guide_length_plane = (
        plane
        if target_3d_mode == "depth_ref"
        else plane if plane_correction_used else None
    )
    guide_length_plane_source = (
        "book_spine_ransac_plane" if guide_length_plane is not None else None
    )
    if guide_length_plane is None and len(surface_points):
        representative_z = float(np.median(surface_points[:, 2]))
        guide_length_plane = np.asarray(
            [0.0, 0.0, 1.0, -representative_z],
            dtype=np.float32,
        )
        guide_length_plane_source = "book_spine_median_depth_plane"
    try:
        (
            guide_edge_length_m,
            guide_edge_p0_cam,
            guide_edge_p1_cam,
            guide_edge_length_source,
        ) = legacy_geometry.compute_guide_edge_length_3d(
            line_p0,
            line_p1,
            intr,
            depth,
            depth_scale,
            plane=guide_length_plane,
            search_radius_px=5,
        )
    except Exception as exc:
        raise RuntimeError(
            f"geometry calculation failed: guide edge length: {exc}"
        ) from exc
    guide_edge_length_mm = float(guide_edge_length_m * 1000.0)

    debug_save_before = (
        timing_sink.get("png_jpg_save_ms", 0.0)
        if timing_sink is not None
        else 0.0
    )
    debug_started = time.perf_counter()
    debug_paths = _save_geometry_debug(
        output_path,
        image,
        recognition,
        line_p0,
        line_p1,
        target_px_projected,
    )
    debug_elapsed_ms = (time.perf_counter() - debug_started) * 1000.0
    debug_save_after = (
        timing_sink.get("png_jpg_save_ms", 0.0)
        if timing_sink is not None
        else debug_save_before
    )
    if timing_sink is not None:
        timing_sink["debug_image_generation_ms"] = (
            timing_sink.get("debug_image_generation_ms", 0.0)
            + max(0.0, debug_elapsed_ms - (debug_save_after - debug_save_before))
        )
    ransac_npz_path = output_path / "book_spine_ransac_points.npz"
    binary_save_started = time.perf_counter()
    np.savez_compressed(
        ransac_npz_path,
        pixels_xy=surface_pixels.astype(np.int32, copy=False),
        points_camera_m=surface_points.astype(np.float32, copy=False),
        inlier_mask=inlier_mask.astype(bool, copy=False),
        plane=(
            plane.astype(np.float32, copy=False)
            if plane is not None
            else np.zeros((0,), dtype=np.float32)
        ),
    )
    _add_timing_ms(
        timing_sink,
        "binary_file_save_ms",
        time.perf_counter() - binary_save_started,
    )
    if not np.array_equal(selected_mask, selected_mask_before_geometry):
        raise AssertionError("geometry processing modified selected_space_mask")

    selected_space = recognition.selected_space or {}
    matched_held_books = [
        item for item in held_book_detection_records if item.get("is_held_book")
    ]
    primary_held_book = matched_held_books[0] if matched_held_books else None
    res: dict[str, Any] = {
        "line_p0": line_p0,
        "line_p1": line_p1,
        "sub_line_p0": line_p0,
        "sub_line_p1": line_p1,
        "right_is_tilted": False,
        "is_right_half": False,
        "pair_indices": None,
        "centers": None,
        "guide_side": guide_side,
        "guide_info": guide_info,
        "gap_inset": dict(guard_info) if guarded_live else None,
        "guide_boundary_points": guide_boundary_points,
        "left_tilt_from_vertical_deg": guide_info.get(
            "left_tilt_from_vertical_deg"
        ),
        "right_tilt_from_vertical_deg": guide_info.get(
            "right_tilt_from_vertical_deg"
        ),
        "angle_rad": angle_rad,
        "angle_deg": angle_deg,
        "space_bbox": bbox,
        "space_center_px": (float(np.mean(xs)), float(np.mean(ys))),
        "space_area": int(np.count_nonzero(selected_mask)),
        "space_aspect_w_h": float(bbox[2] / max(bbox[3], 1)),
        "first_target_px": target_px_projected,
        "first_target_px_selected": target_px_selected,
        "first_target_px_projected": target_px_projected,
        "first_target_cam_raw": first_target_cam_raw,
        "first_target_cam": first_target_cam,
        "final_target_cam": first_target_cam.copy(),
        "depth_ref_method": (DEPTH_REF_METHOD if depth_ref_u16_override is None else "adjacent_2_per_side_pooled_median"),
        "depth_ref_m": depth_ref_m,
        "depth_ref_valid_pixel_count": depth_ref_valid_pixel_count,
        "depth_ref_roi": depth_ref_roi,
        "target_depth_m": float(first_target_cam[2]),
        "target_3d_mode": target_3d_mode,
        "geometry_settings": {
            "target_y_from_space_top_px": int(target_y_from_space_top_px),
            "target_3d_mode": target_3d_mode,
            "crop_y_min": int(crop_y_min),
            "crop_y_max": int(crop_y_max),
            "surface_depth_tol_m": float(surface_depth_tol_m),
            "surface_side_margin_px": int(surface_side_margin_px),
            "surface_gap_px": int(surface_gap_px),
            "surface_stride": int(surface_stride),
            "use_plane_correction": bool(use_plane_correction),
            "plane_ransac_threshold_m": float(
                plane_ransac_threshold_m
            ),
            "plane_ransac_max_iter": int(plane_ransac_max_iter),
            "plane_min_inliers": int(plane_min_inliers),
            "surface_clearance_m": float(surface_clearance_m),
            "apply_legacy_depth_ignore": bool(
                apply_legacy_depth_ignore
            ),
            "depth_filter_method": str(depth_filter_method),
            "coordinate_transform_method": str(
                coordinate_transform_method
            ),
        },
        "delta_depth_m": delta_depth_m,
        "crop_y_min": crop_y_min,
        "crop_y_max": crop_y_max,
        "target_y_from_space_top_px": target_y_from_space_top_px,
        "target_y_reference": (
            "image_top_of_selected_space_equals_physical_book_bottom_side"
        ),
        "use_plane_correction": use_plane_correction,
        "plane_correction_used": plane_correction_used,
        "plane": plane.tolist() if plane is not None else None,
        "ransac_source": "non_held_book_spine_masks",
        "ransac_point_count": int(surface_points.shape[0]),
        "ransac_inlier_count": int(np.sum(inlier_mask)),
        "ransac_point_stats": ransac_point_stats,
        "target_3d_source": target_3d_source,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "held_book_spine_indices": sorted(held_book_spine_indices),
        "held_book_spine_index": (
            min(held_book_spine_indices)
            if held_book_spine_indices
            else None
        ),
        "held_book_detection_reason": held_book_detection_summary.get("reason"),
        "held_book_detection_summary": held_book_detection_summary,
        "held_book_detection": held_book_detection_records,
        "held_book_detection_config": asdict(held_book_config),
        "held_book_application_policy": (inference_metadata or {}).get(
            "held_book_application_policy", {}
        ),
        "held_book_use_limited_to_ransac_exclusion": bool(
            not (inference_metadata or {}).get(
                "held_book_application_policy", {}
            ).get("space_candidate_occlusion_enabled", True)
            and (inference_metadata or {}).get(
                "held_book_application_policy", {}
            ).get("ransac_point_exclusion_enabled", True)
        ),
        "held_book_detection_only": bool(
            not (inference_metadata or {}).get(
                "held_book_application_policy", {}
            ).get("space_candidate_occlusion_enabled", True)
            and not (inference_metadata or {}).get(
                "held_book_application_policy", {}
            ).get("ransac_point_exclusion_enabled", True)
        ),
        "held_book_bbox": (
            primary_held_book.get("bbox_xyxy") if primary_held_book else None
        ),
        "held_book_height_ratio": (
            primary_held_book.get("height_ratio") if primary_held_book else None
        ),
        "surface_points_count": int(surface_points.shape[0]),
        "surface_inliers_count": int(np.sum(inlier_mask)),
        "surface_clearance_m": surface_clearance_m,
        "guide_edge_length_m": float(guide_edge_length_m),
        "guide_edge_length_mm": guide_edge_length_mm,
        "guide_edge_length_source": guide_edge_length_source,
        "guide_edge_length_plane_source": guide_length_plane_source,
        "guide_edge_p0_cam": guide_edge_p0_cam.tolist(),
        "guide_edge_p1_cam": guide_edge_p1_cam.tolist(),
        "selected_space_id": recognition.selected_space_id,
        "selected_space_mask": recognition.selected_space_mask,
        "book_spine_mask_count": (
            spine_instances.count if spine_instances is not None else None
        ),
        "book_end_mask_count": (
            end_instances.count if end_instances is not None else None
        ),
        "roi": recognition.roi,
        "residual": recognition.residual,
        "space_candidate_count": len(recognition.spaces),
        "space_candidate_metadata": recognition.spaces,
        "image_top_width_px": selected_space.get("image_top_width_px"),
        "image_bottom_width_px": selected_space.get("image_bottom_width_px"),
        "book_bottom_side_width_px": selected_space.get(
            "book_bottom_side_width_px"
        ),
        "book_top_side_width_px": selected_space.get("book_top_side_width_px"),
        **real_world_left_neighbor_info,
        "real_world_left_neighbor_book_mask": real_world_left_neighbor_mask,
        "sam3_inference_metadata": inference_metadata,
        "shot_dir": str(output_path),
        "book_spine_ransac_points_npz_path": str(ransac_npz_path),
        **debug_paths,
    }
    storage_recognition.write_json(
        output_path / "geometry_metadata.json",
        {
            key: value
            for key, value in res.items()
            if key
            not in {
                "selected_space_mask",
                "residual",
                "space_candidate_metadata",
                "guide_boundary_points",
                "real_world_left_neighbor_book_mask",
            }
        },
    )
    geometry_total_ms = (time.perf_counter() - geometry_total_started) * 1000.0
    geometry_tracked_delta_ms = sum(
        (
            timing_sink.get(key, 0.0) - geometry_before[key]
            if timing_sink is not None
            else 0.0
        )
        for key in geometry_tracked_keys
    )
    if timing_sink is not None:
        timing_sink["geometry_calculation_ms"] = (
            timing_sink.get("geometry_calculation_ms", 0.0)
            + max(0.0, geometry_total_ms - geometry_tracked_delta_ms)
        )
        res["recognition_timing_ms"] = dict(timing_sink)
    return angle_rad, first_target_cam, res


def run_from_rgbd(
    rgb: np.ndarray,
    depth_u16: np.ndarray,
    intr: rs.intrinsics,
    depth_scale: float,
    *,
    shot_dir: str | Path,
    runtime: StorageSam3Runtime | None = None,
    spine_instances: InstanceSet | None = None,
    end_instances: InstanceSet | None = None,
    precomputed_recognition: (
        storage_recognition.StorageRecognitionResult | None
    ) = None,
    precomputed_inference_metadata: dict[str, Any] | None = None,
    apply_legacy_depth_ignore: bool = STORAGE_GEOMETRY_APPLY_LEGACY_DEPTH_IGNORE,
    held_book_config: HeldBookDetectionConfig = DEFAULT_HELD_BOOK_CONFIG,
    held_book_effects_for_space_candidates: bool = True,
    held_book_effects_for_ransac: bool = True,
    held_book_occlusion_policy: str = (
        storage_recognition.DEFAULT_HELD_BOOK_OCCLUSION_POLICY
    ),
    crop_y_min: int = STORAGE_GEOMETRY_CROP_Y_MIN,
    crop_y_max: int = STORAGE_GEOMETRY_CROP_Y_MAX,
    target_y_from_space_top_px: int = STORAGE_TARGET_Y_FROM_SPACE_TOP_PX,
    delta_depth_m: float = 0.03,
    surface_depth_tol_m: float = STORAGE_GEOMETRY_SURFACE_DEPTH_TOL_M,
    surface_side_margin_px: int = STORAGE_GEOMETRY_SURFACE_SIDE_MARGIN_PX,
    surface_gap_px: int = STORAGE_GEOMETRY_SURFACE_GAP_PX,
    surface_stride: int = STORAGE_GEOMETRY_SURFACE_STRIDE,
    use_plane_correction: bool = STORAGE_GEOMETRY_USE_PLANE_CORRECTION,
    target_3d_mode: str = STORAGE_TARGET_3D_MODE,
    plane_ransac_threshold_m: float = (
        STORAGE_GEOMETRY_PLANE_RANSAC_THRESHOLD_M
    ),
    plane_ransac_max_iter: int = STORAGE_GEOMETRY_PLANE_RANSAC_MAX_ITER,
    plane_min_inliers: int = STORAGE_GEOMETRY_PLANE_MIN_INLIERS,
    surface_clearance_m: float = STORAGE_GEOMETRY_SURFACE_CLEARANCE_M,
    depth_filter_method: str = STORAGE_GEOMETRY_DEPTH_FILTER_METHOD,
    coordinate_transform_method: str = (
        STORAGE_GEOMETRY_COORDINATE_TRANSFORM_METHOD
    ),
    timing_sink: dict[str, float] | None = None,
    selected_space_mask_override: np.ndarray | None = None,
    selected_space_mask_override_source: str = "external_override",
    selected_space_mask_override_require_correspondence: bool = False,
    selected_space_mask_override_expected_space_id: int | None = None,
    recognition_profile: str | None = None,
    roi_boundary_mode: str = "front_edge_parallel_v2",
    depth_ref_u16_override: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Offline-safe entry point for one already captured and aligned RGB-D set."""
    if recognition_profile is None:
        # An already recognized result / artificial-mask contract must not be
        # silently reranked. Ordinary fresh recognition defaults to E_noD.
        recognition_profile = (
            "legacy" if precomputed_recognition is not None
            or selected_space_mask_override is not None else "E_noD"
        )
    if recognition_profile not in {"legacy", "E_noD"}:
        raise ValueError(f"Unsupported storage recognition profile: {recognition_profile}")
    if roi_boundary_mode not in {"vertical", "front_edge_parallel", "front_edge_parallel_v2"}:
        raise ValueError(f"Unsupported ROI boundary mode: {roi_boundary_mode}")
    if (roi_boundary_mode != "vertical" and recognition_profile != "E_noD"
            and precomputed_recognition is None):
        raise ValueError("front_edge_parallel ROI requires E_noD recognition for fresh recognition")
    geometry_values = dict(locals())
    enod_geometry_kwargs = {key: geometry_values[key] for key in storage_geometry_run_kwargs()}
    enod_geometry_kwargs["delta_depth_m"] = delta_depth_m
    if recognition_profile == "E_noD" and selected_space_mask_override is not None:
        raise ValueError("Artificial mask overrides belong to the unchanged legacy/ROC profile")
    if recognition_profile == "E_noD" and precomputed_recognition is not None:
        if spine_instances is None or end_instances is None or precomputed_inference_metadata is None:
            raise ValueError("Saved E_noD replay requires exact instances and inference provenance")
        from storage.enod import recognize as recognize_enod
        inference = dict(precomputed_inference_metadata)
        held = inference.get("held_book_application_policy", {}).get("space_candidate_blocked_spine_indices", [])
        precomputed_recognition = recognize_enod(rgb, depth_u16, intr, depth_scale,
            spine_instances, end_instances, held, inference, enod_geometry_kwargs,
            roi_boundary_mode=roi_boundary_mode)
        inference["enod_profile"] = precomputed_recognition._enod_profile
        inference["held_book_occlusion"] = precomputed_recognition.held_book_occlusion_metadata
        precomputed_inference_metadata = inference
    timings = timing_sink if timing_sink is not None else {}
    recognition_total_started = time.perf_counter()
    result: tuple[float, np.ndarray, dict[str, Any]] | None = None
    try:
        with storage_recognition.collect_recognition_file_timings(timings):
            target_3d_mode = _normalize_target_3d_mode(target_3d_mode)
            output_dir = Path(shot_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            image = np.asarray(rgb, dtype=np.uint8)
            depth_raw = np.asarray(depth_u16, dtype=np.uint16)
            depth = depth_raw.copy()
            if apply_legacy_depth_ignore:
                depth = _apply_legacy_depth_ignore(depth)
            binary_save_started = time.perf_counter()
            np.save(
                output_dir / "input_rgb.npy",
                image,
                allow_pickle=False,
            )
            np.save(
                output_dir / "depth_u16_raw.npy",
                depth_raw,
                allow_pickle=False,
            )
            np.save(
                output_dir / "depth_u16.npy",
                depth,
                allow_pickle=False,
            )
            if depth_ref_u16_override is not None:
                np.save(output_dir / "depth_ref_u16.npy", np.asarray(depth_ref_u16_override), allow_pickle=False)
            _add_timing_ms(
                timings,
                "binary_file_save_ms",
                time.perf_counter() - binary_save_started,
            )
            storage_recognition.write_json(
                output_dir / "camera_intrinsics.json",
                {
                    "width": int(intr.width),
                    "height": int(intr.height),
                    "fx": float(intr.fx),
                    "fy": float(intr.fy),
                    "ppx": float(intr.ppx),
                    "ppy": float(intr.ppy),
                    "model": str(intr.model),
                    "coeffs": [float(value) for value in intr.coeffs],
                    "depth_scale": float(depth_scale),
                    "legacy_depth_ignore_applied": bool(
                        apply_legacy_depth_ignore
                    ),
                },
            )
            if precomputed_recognition is None:
                recognition, spine, ends, inference_metadata = recognize_storage_space(
                    image,
                    # Method E was validated with the aligned raw Depth.  The
                    # legacy geometry-only ignore mask below must not erase the
                    # empirical-region candidate before held-book identification.
                    depth_u16=depth_raw,
                    intr=intr,
                    depth_scale=depth_scale,
                    runtime=runtime,
                    spine_instances=spine_instances,
                    end_instances=end_instances,
                    output_dir=output_dir,
                    held_book_config=held_book_config,
                    held_book_effects_for_space_candidates=(
                        held_book_effects_for_space_candidates
                    ),
                    held_book_effects_for_ransac=(
                        held_book_effects_for_ransac
                    ),
                    held_book_occlusion_policy=held_book_occlusion_policy,
                    allow_missing_selected_space=(
                        selected_space_mask_override is not None
                        and selected_space_mask_override_source
                        == "roc_gt_storage_space"
                    ),
                    timing_sink=timings,
                    recognition_profile=recognition_profile,
                    roi_boundary_mode=roi_boundary_mode,
                    enod_geometry_kwargs=enod_geometry_kwargs,
                )
            else:
                if spine_instances is None or end_instances is None:
                    raise ValueError(
                        "precomputed_recognition requires spine/end instances"
                    )
                if precomputed_inference_metadata is None:
                    raise ValueError(
                        "precomputed_recognition requires inference metadata"
                    )
                recognition = precomputed_recognition
                spine = spine_instances
                ends = end_instances
                inference_metadata = dict(precomputed_inference_metadata)
                inference_metadata[
                    "recognition_reused_without_candidate_reselection"
                ] = True
            gt_target_correspondence = None
            if (
                selected_space_mask_override is not None
                and selected_space_mask_override_source == "roc_gt_storage_space"
            ):
                recognition, gt_target_correspondence = (
                    _fix_gt_target_space_before_error_injection(
                        recognition,
                        np.asarray(selected_space_mask_override, dtype=bool),
                    )
                )
            original_prediction_mask = np.asarray(
                recognition.selected_space_mask, dtype=bool
            )
            storage_recognition.save_png(
                output_dir / "original_prediction_mask.png",
                original_prediction_mask.astype(np.uint8) * 255,
            )
            if selected_space_mask_override is not None:
                override = np.asarray(selected_space_mask_override, dtype=bool)
                if override.shape != original_prediction_mask.shape:
                    raise ValueError(
                        "selected_space_mask_override shape mismatch: "
                        f"{override.shape} / {original_prediction_mask.shape}"
                    )
                if not np.any(override):
                    raise ValueError("selected_space_mask_override is empty")
                correspondence = (
                    gt_target_correspondence
                    if gt_target_correspondence is not None
                    else selected_space_override_correspondence(
                        recognition,
                        override,
                    )
                )
                if (
                    selected_space_mask_override_expected_space_id is not None
                    and recognition.selected_space_id
                    != int(selected_space_mask_override_expected_space_id)
                ):
                    raise ValueError(
                        "selected_space_mask_override expected space ID mismatch: "
                        f"expected={selected_space_mask_override_expected_space_id}, "
                        f"actual={recognition.selected_space_id}"
                    )
                if (
                    selected_space_mask_override_require_correspondence
                    and not correspondence["correspondence_verified"]
                ):
                    raise ValueError(
                        "selected_space_mask_override does not correspond to the "
                        "internally selected storage-space candidate: "
                        f"{correspondence}"
                    )
                recognition = _replace_selected_space_mask_and_metadata(
                    recognition,
                    override,
                    correspondence=correspondence,
                    override_source=selected_space_mask_override_source,
                )
                storage_recognition.save_png(
                    output_dir / "artificial_mask_used_for_geometry.png",
                    override.astype(np.uint8) * 255,
                )
                inference_metadata = dict(inference_metadata)
                override_metadata = {
                    "enabled": True,
                    "source": selected_space_mask_override_source,
                    "original_area_px": int(original_prediction_mask.sum()),
                    "artificial_area_px": int(override.sum()),
                    "selected_space_id": recognition.selected_space_id,
                    "correspondence": correspondence,
                    "candidate_and_view_selection_recomputed": False,
                    "mask_derived_candidate_metadata_recomputed": True,
                }
                inference_metadata["selected_space_mask_override"] = (
                    override_metadata
                )
                if selected_space_mask_override_source == "roc_artificial_mask":
                    inference_metadata["roc_artificial_mask_override"] = (
                        override_metadata
                    )
                storage_recognition.write_json(
                    output_dir / "selected_space_mask_override_metadata.json",
                    override_metadata,
                )
            if (precomputed_recognition is not None and depth_ref_u16_override is not None
                    and selected_space_mask_override is None):
                guarded, diagnostic = _supported_gap(
                    recognition.selected_space_mask, spine.masks, getattr(ends, "masks", None))
                storage_recognition.save_png(output_dir / "supported_gap.png",
                                             guarded.astype(np.uint8)*255)
                storage_recognition.write_json(output_dir / "gap_guard.json", diagnostic)
                print(f"[GAP GUARD] {diagnostic}")
                recognition = _replace_selected_space_mask_and_metadata(
                    recognition, guarded, correspondence=diagnostic,
                    override_source="bilateral_spine_support")
                if not recognition.selected_space.get("selection_eligible", False):
                    raise RuntimeError("Gap guard: trimmed candidate ineligible; insertion blocked")
            result = calculate_geometry_from_selected_space(
                image,
                depth,
                intr,
                depth_scale,
                recognition,
                output_dir=output_dir,
                crop_y_min=crop_y_min,
                crop_y_max=crop_y_max,
                target_y_from_space_top_px=target_y_from_space_top_px,
                delta_depth_m=delta_depth_m,
                surface_depth_tol_m=surface_depth_tol_m,
                surface_side_margin_px=surface_side_margin_px,
                surface_gap_px=surface_gap_px,
                surface_stride=surface_stride,
                use_plane_correction=use_plane_correction,
                target_3d_mode=target_3d_mode,
                plane_ransac_threshold_m=plane_ransac_threshold_m,
                plane_ransac_max_iter=plane_ransac_max_iter,
                plane_min_inliers=plane_min_inliers,
                surface_clearance_m=surface_clearance_m,
                apply_legacy_depth_ignore=apply_legacy_depth_ignore,
                depth_filter_method=depth_filter_method,
                coordinate_transform_method=coordinate_transform_method,
                inference_metadata=inference_metadata,
                spine_instances=spine,
                end_instances=ends,
                held_book_config=held_book_config,
                timing_sink=timings,
                depth_ref_u16_override=depth_ref_u16_override,
            )
    finally:
        timings["recognition_total_time_ms"] = (
            time.perf_counter() - recognition_total_started
        ) * 1000.0
        timings["file_save_ms"] = (
            timings.get("png_jpg_save_ms", 0.0)
            + timings.get("binary_file_save_ms", 0.0)
        )
        timings["roi_residual_ms"] = (
            timings.get("roi_generation_ms", 0.0)
            + timings.get("residual_generation_ms", 0.0)
        )
        timings["space_candidate_ms"] = (
            timings.get("obstacle_sequence_ms", 0.0)
            + timings.get("space_candidate_generation_ms", 0.0)
            + timings.get("candidate_selection_ms", 0.0)
        )
        timings["depth_geometry_ms"] = (
            timings.get("depth_ref_calculation_ms", 0.0)
            + timings.get("ransac_plane_calculation_ms", 0.0)
            + timings.get("geometry_calculation_ms", 0.0)
        )
        timings["target_ms"] = timings.get(
            "target_point_calculation_ms", 0.0
        )
        timings["debug_image_ms"] = timings.get(
            "debug_image_generation_ms", 0.0
        )
        accounted_keys = (
            "sam3_service_model_prepare_ms",
            "sam3_book_spine_ms",
            "sam3_book_end_ms",
            "sam3_communication_wait_ms",
            "sam3_other_ms",
            "mask_postprocess_ms",
            "held_book_detection_ms",
            "book_end_selection_ms",
            "roi_generation_ms",
            "residual_generation_ms",
            "held_book_occlusion_mask_ms",
            "obstacle_sequence_ms",
            "space_candidate_generation_ms",
            "candidate_selection_ms",
            "depth_ref_calculation_ms",
            "ransac_plane_calculation_ms",
            "geometry_calculation_ms",
            "target_point_calculation_ms",
            "debug_image_generation_ms",
            "png_jpg_save_ms",
            "binary_file_save_ms",
            "json_metadata_save_ms",
        )
        accounted_ms = sum(timings.get(key, 0.0) for key in accounted_keys)
        timings["unaccounted_ms"] = (
            timings["recognition_total_time_ms"] - accounted_ms
        )
        timings["other_ms"] = 0.0
    if result is None:
        raise AssertionError("recognition completed without a result")
    result[2]["_storage_recognition_result"] = recognition
    result[2]["_spine_instances"] = spine
    result[2]["_end_instances"] = ends
    if hasattr(recognition, "_enod_profile"):
        result[2]["storage_recognition_method"] = "E_noD"
        result[2]["enod_profile"] = recognition._enod_profile
        metadata_path = Path(shot_dir) / "geometry_metadata.json"
        if metadata_path.exists():
            persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
            persisted.update(storage_recognition_method="E_noD", enod_profile=recognition._enod_profile)
            storage_recognition.write_json(metadata_path, persisted)
    result[2]["recognition_timing_ms"] = dict(timings)
    return result
