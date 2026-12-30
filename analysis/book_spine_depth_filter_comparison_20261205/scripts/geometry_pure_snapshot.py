from __future__ import annotations

import numpy as np

from typing import Any, Dict, Tuple, List, Optional

def pca_axes_fix_dir(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    PCA: 第一・第二主成分ベクトルを返す（右手系をなるべく保つ）
    向きは「第一主成分ベクトルの x 成分が負」になるように反転する。
    戻り値: (mean(3,), pc1(3,), pc2(3,))
    """
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts shape must be (N,3), got {pts.shape}")
    if pts.shape[0] < 3:
        raise ValueError("Need at least 3 points for PCA")

    mean = pts.mean(axis=0)
    X = pts - mean

    # SVDで主成分（安定で簡単）
    # X = U S Vt, 主成分軸は Vt の行（= V の列）
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    pc1 = vt[0].astype(np.float32)
    pc2 = vt[1].astype(np.float32)

    # pc1 の矢印向きを「x座標負」に固定
    if pc1[0] > 0:
        pc1 = -pc1

    # pc2 も向きが不定なので、pc1×pc2 の z が正寄りになるよう調整（任意だが安定化）
    if np.cross(pc1, pc2)[2] < 0:
        pc2 = -pc2

    # 念のため正規化
    pc1 /= (np.linalg.norm(pc1) + 1e-12)
    pc2 /= (np.linalg.norm(pc2) + 1e-12)

    return mean.astype(np.float32), pc1.astype(np.float32), pc2.astype(np.float32)

def find_target_point_longitudinal(
    pts: np.ndarray,
    pc1: np.ndarray,
    target_height_m: float = 0.075,
    candidate_tolerance_m: float = 0.003,
    bottom_percentile: float = 0.5,
    fallback_tolerances_m: Tuple[float, ...] = (0.005, 0.008),
    nearest_max_distance_m: float = 0.012,
) -> Dict[str, Any]:
    """書籍底面から長手方向へ一定距離の実点を目標点として選ぶ。

    ``pc1`` を書籍長手方向として正規化し、倒立設置されたカメラで
    実空間の書籍上方向に対応する camera ``+Y`` へ符号をそろえる。
    RANSAC後点群の長手方向射影の下位パーセンタイルを堅牢な底面とし、
    底面から ``target_height_m`` の候補帯にある実点のうち camera ``X``
    が最小の点を返す。座標系は camera、単位は meter。
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts shape must be (N,3), got {pts.shape}")
    if pts.shape[0] == 0:
        return {"ok": False, "reason": "no_points", "target_m": None}
    if not np.all(np.isfinite(pts)):
        return {"ok": False, "reason": "non_finite_points", "target_m": None}

    pc1_raw = np.asarray(pc1, dtype=np.float64).reshape(3)
    pc1_norm = float(np.linalg.norm(pc1_raw))
    if not np.isfinite(pc1_norm) or pc1_norm < 1e-12:
        return {"ok": False, "reason": "invalid_pc1", "target_m": None}
    book_up = pc1_raw / pc1_norm
    if book_up[1] < 0.0:
        book_up = -book_up

    height = float(target_height_m)
    tolerance = float(candidate_tolerance_m)
    percentile = float(bottom_percentile)
    nearest_limit = float(nearest_max_distance_m)
    if height < 0.0:
        raise ValueError(f"target_height_m must be non-negative, got {height}")
    if tolerance <= 0.0:
        raise ValueError(
            f"candidate_tolerance_m must be positive, got {tolerance}"
        )
    if not 0.0 <= percentile < 50.0:
        raise ValueError(
            f"bottom_percentile must be in [0, 50), got {percentile}"
        )
    if nearest_limit <= 0.0:
        raise ValueError(
            f"nearest_max_distance_m must be positive, got {nearest_limit}"
        )

    origin = pts.mean(axis=0)
    longitudinal = (pts - origin) @ book_up
    bottom = float(np.percentile(longitudinal, percentile))
    top = float(np.percentile(longitudinal, 100.0 - percentile))
    target_longitudinal = bottom + height
    if target_longitudinal > top:
        return {
            "ok": False,
            "reason": "target_height_exceeds_book_extent",
            "target_m": None,
            "pc1_raw": pc1_raw,
            "book_up_vector": book_up,
            "origin_m": origin,
            "bottom_longitudinal_m": bottom,
            "top_longitudinal_m": top,
            "target_longitudinal_m": target_longitudinal,
            "target_height_m": height,
        }

    requested_tolerances = [tolerance]
    requested_tolerances.extend(float(value) for value in fallback_tolerances_m)
    tolerances = []
    for value in requested_tolerances:
        if value > 0.0 and value not in tolerances:
            tolerances.append(value)
    tolerances.sort()

    distance = np.abs(longitudinal - target_longitudinal)
    candidate_idx = np.empty(0, dtype=np.int64)
    used_tolerance = None
    fallback_method = "none"
    for band in tolerances:
        candidate_idx = np.flatnonzero(distance <= band)
        if candidate_idx.size:
            used_tolerance = float(band)
            fallback_method = (
                "primary_band"
                if np.isclose(band, tolerance)
                else "expanded_band"
            )
            break

    nearest_distance = float(np.min(distance))
    if candidate_idx.size == 0 and nearest_distance <= nearest_limit:
        # Include points effectively on the same nearest longitudinal slice,
        # then preserve the existing camera-X minimum edge selection.
        nearest_band = min(nearest_distance + 0.0005, nearest_limit)
        candidate_idx = np.flatnonzero(distance <= nearest_band)
        fallback_method = "nearest_longitudinal_point"

    if candidate_idx.size == 0:
        return {
            "ok": False,
            "reason": "no_longitudinal_target_candidates",
            "target_m": None,
            "pc1_raw": pc1_raw,
            "book_up_vector": book_up,
            "origin_m": origin,
            "bottom_longitudinal_m": bottom,
            "top_longitudinal_m": top,
            "target_longitudinal_m": target_longitudinal,
            "target_height_m": height,
            "candidate_tolerance_m": tolerance,
            "fallback_tolerances_m": tolerances[1:],
            "nearest_distance_m": nearest_distance,
            "nearest_max_distance_m": nearest_limit,
        }

    local_x = pts[candidate_idx, 0]
    target_index = int(candidate_idx[int(np.argmin(local_x))])
    selected_longitudinal = float(longitudinal[target_index])
    target = pts[target_index].copy()
    return {
        "ok": True,
        "reason": "ok",
        "target_m": target,
        "target_index": target_index,
        "pc1_raw": pc1_raw,
        "book_up_vector": book_up,
        "origin_m": origin,
        "bottom_method": "longitudinal_percentile",
        "bottom_percentile": percentile,
        "bottom_longitudinal_m": bottom,
        "top_longitudinal_m": top,
        "target_longitudinal_m": target_longitudinal,
        "selected_longitudinal_m": selected_longitudinal,
        "selected_height_from_bottom_m": selected_longitudinal - bottom,
        "target_height_m": height,
        "candidate_tolerance_m": tolerance,
        "used_tolerance_m": used_tolerance,
        "candidate_count": int(candidate_idx.size),
        "fallback_method": fallback_method,
        "nearest_distance_m": nearest_distance,
        "nearest_max_distance_m": nearest_limit,
    }

def estimate_book_width(
    pts: np.ndarray,                 # (N,3) in camera frame [m]
    mean: Any,
    pc1: Any,
    pc2: Any,
    slice_half_thickness_m: float = 0.0015,  # 少し厚めにして安定化
    a_step_m: float = 0.002,                 # 2mm step
    a_start_m: float = 0.0,                  # start at 0 (after shifting)
    a_end_margin_m: float = 0.002,           # 最大端の少し手前まで
    min_points_in_slice: int = 20,           # 少なすぎるスライスを除外
    lower_percentile: float = 2.0,           # 下位1%
    upper_percentile: float = 98.0,          # 上位99%
) -> Dict[str, Any]:
    """
    書籍点群をPCA空間に射影し、pc1方向に薄いスライスを切りながら、
    各スライス内の pc2 方向の広がりから書籍幅を推定する。

    改善点:
      1. 幅は3次元距離ではなく pc2 成分差で計算
      2. min/max ではなく percentile で外れ値に頑健化
      3. 最終値は平均ではなく中央値を使用
    """
    pts = np.asarray(pts, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32).reshape(3,)
    pc1 = np.asarray(pc1, dtype=np.float32).reshape(3,)
    pc2 = np.asarray(pc2, dtype=np.float32).reshape(3,)

    if pts.ndim != 2 or pts.shape[1] != 3:
        return {
            "ok": False,
            "reason": f"invalid_pts_shape: {pts.shape}",
            "book_widths_m": [],
            "av_book_width_m": None,
        }

    if pts.shape[0] < 10:
        return {
            "ok": False,
            "reason": "too_few_points",
            "book_widths_m": [],
            "av_book_width_m": None,
        }

    X = pts - mean

    # PCA座標（pc1, pc2）に射影
    t1 = X @ pc1  # 長手方向
    t2 = X @ pc2  # 幅方向

    # pc1座標を 0 始まりにシフト
    t1_min = float(np.min(t1))
    s1 = t1 - t1_min

    s1_max = float(np.max(s1))
    a_end = max(0.0, s1_max - float(a_end_margin_m))
    if a_end <= float(a_start_m):
        return {
            "ok": False,
            "reason": "invalid_a_range",
            "pca": {"mean": mean.tolist(), "pc1": pc1.tolist(), "pc2": pc2.tolist()},
            "book_widths_m": [],
            "av_book_width_m": None,
        }

    book_widths: List[float] = []
    slice_debug: List[Dict[str, Any]] = []

    a = float(a_start_m)
    half = float(slice_half_thickness_m)
    step = float(a_step_m)

    while a <= a_end + 1e-12:
        idx = np.where(np.abs(s1 - a) <= half)[0]

        if idx.size >= int(min_points_in_slice):
            local_t2 = t2[idx]

            # 外れ点に強い幅推定
            t2_lo = float(np.percentile(local_t2, lower_percentile))
            t2_hi = float(np.percentile(local_t2, upper_percentile))
            w = float(t2_hi - t2_lo)  # pc2方向の幅そのもの

            # 念のため非負に丸める
            w = max(0.0, w)

            book_widths.append(w)
            slice_debug.append({
                "a_m": float(a),
                "num_points": int(idx.size),
                "t2_min": float(np.min(local_t2)),
                "t2_max": float(np.max(local_t2)),
                "t2_lo": t2_lo,
                "t2_hi": t2_hi,
                "width_m": w,
            })

        a += step

    if len(book_widths) == 0:
        return {
            "ok": False,
            "reason": "no_valid_slices",
            "book_widths_m": [],
            "av_book_width_m": None,
            "slice_debug": [],
        }

    widths_np = np.asarray(book_widths, dtype=np.float32)

    return {
        "ok": True,
        "av_book_width_m": float(np.median(widths_np)),   # 最終値は中央値
        "book_widths_m": book_widths,
        "mean_book_width_m": float(np.mean(widths_np)),   # 比較用に残す
        "slice_debug": slice_debug,
        "params": {
            "slice_half_thickness_m": float(slice_half_thickness_m),
            "a_step_m": float(a_step_m),
            "a_start_m": float(a_start_m),
            "a_end_margin_m": float(a_end_margin_m),
            "min_points_in_slice": int(min_points_in_slice),
            "lower_percentile": float(lower_percentile),
            "upper_percentile": float(upper_percentile),
        },
    }

MASK_PCA_MIN_PIXELS = 20

MASK_PCA_EPSILON = 1e-12

MASK_PCA_WIDTH_MODE_GLOBAL = "global_p2p98"

MASK_PCA_WIDTH_MODE_SLICE_P2P98 = "slice_p2p98_median"

MASK_PCA_WIDTH_MODE_SLICE_MINMAX = "slice_minmax_median"

MASK_PCA_WIDTH_MODES = (
    MASK_PCA_WIDTH_MODE_GLOBAL,
    MASK_PCA_WIDTH_MODE_SLICE_P2P98,
    MASK_PCA_WIDTH_MODE_SLICE_MINMAX,
)

DEFAULT_MASK_PCA_WIDTH_MODE = MASK_PCA_WIDTH_MODE_SLICE_MINMAX

MASK_SLICE_BIN_SIZE_PX = 8.0

MASK_SLICE_MIN_PIXELS = 12

MASK_SLICE_MIN_VALID_COUNT = 5

def _axis_angle_deg(axis):
    if axis is None:
        return None
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0)
    return 0.0 if abs(angle - 180.0) < 1e-12 else angle

def _mask_pca_axis(mask):
    mask = np.asarray(mask) > 0
    if mask.ndim != 2:
        raise ValueError("mask_pca_axis_unavailable: mask must be 2D")
    ys, xs = np.where(mask)
    if len(xs) < MASK_PCA_MIN_PIXELS:
        raise ValueError(
            "mask_pca_too_few_points: "
            f"need at least {MASK_PCA_MIN_PIXELS}, got {len(xs)}"
        )
    uv = np.column_stack([xs, ys]).astype(np.float64)
    center = uv.mean(axis=0)
    covariance = np.cov((uv - center).T)
    if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):
        raise ValueError("mask_pca_axis_unavailable: non-finite covariance")
    values, vectors = np.linalg.eigh(covariance)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(vectors)):
        raise ValueError("mask_pca_axis_unavailable: non-finite eigensystem")
    principal_index = int(np.argmax(values))
    principal_value = float(values[principal_index])
    if principal_value <= MASK_PCA_EPSILON:
        raise ValueError("mask_pca_degenerate: both eigenvalues are near zero")
    axis = vectors[:, principal_index]
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= MASK_PCA_EPSILON:
        raise ValueError("mask_pca_axis_unavailable: zero-norm principal axis")
    axis = axis / norm
    # The line is unoriented, so this only stabilizes diagnostic angles/images.
    if axis[1] < 0.0 or (abs(axis[1]) <= MASK_PCA_EPSILON and axis[0] < 0.0):
        axis = -axis
    ordered_values = np.sort(values.astype(np.float64))
    eigenvalue_ratio = float(
        ordered_values[-1] / max(float(ordered_values[0]), MASK_PCA_EPSILON)
    )
    return axis, center, {
        "mask_pca_axis_uv": axis.tolist(),
        "mask_pca_axis_angle_deg": _axis_angle_deg(axis),
        "mask_pca_eigenvalues": ordered_values.tolist(),
        "mask_pca_eigenvalue_ratio": eigenvalue_ratio,
        "mask_pca_pixel_count": int(len(xs)),
    }

def _slice_statistics(widths):
    values = np.asarray(widths, np.float64)
    if values.size == 0:
        return {
            "valid_slice_count": 0,
            "slice_width_mean_px": None,
            "slice_width_std_px": None,
            "slice_width_cv": None,
            "slice_width_min_px": None,
            "slice_width_max_px": None,
        }
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {
        "valid_slice_count": int(values.size),
        "slice_width_mean_px": mean,
        "slice_width_std_px": std,
        "slice_width_cv": None if mean <= MASK_PCA_EPSILON else float(std / mean),
        "slice_width_min_px": float(np.min(values)),
        "slice_width_max_px": float(np.max(values)),
    }

def _mask_width_pixel_modes(mask, axis, center):
    """Measure all three pixel widths from one mask and one PCA frame."""
    mask = np.asarray(mask) > 0
    ys, xs = np.where(mask)
    points_xy = np.column_stack([xs, ys]).astype(np.float64)
    centered_xy = points_xy - np.asarray(center, np.float64).reshape(2)
    long_axis = np.asarray(axis, np.float64).reshape(2)
    width_axis = np.array([-long_axis[1], long_axis[0]], np.float64)
    long_coordinate = centered_xy @ long_axis
    width_coordinate = centered_xy @ width_axis

    global_low, global_high = np.percentile(width_coordinate, [2.0, 98.0])
    global_width = float(max(0.0, global_high - global_low))
    modes = {
        MASK_PCA_WIDTH_MODE_GLOBAL: {
            "ok": bool(np.isfinite(global_width)),
            "reason": None if np.isfinite(global_width) else "width_non_finite",
            "pixel_width": global_width,
            "projection_low_px": float(global_low),
            "projection_high_px": float(global_high),
            "percentiles": [2.0, 98.0],
            "aggregation": "global_projection_span",
            **_slice_statistics([]),
            "slices": [],
        }
    }

    long_min = float(np.min(long_coordinate))
    long_max = float(np.max(long_coordinate))
    span = max(0.0, long_max - long_min)
    bin_size = float(MASK_SLICE_BIN_SIZE_PX)
    bin_count = max(1, int(np.ceil(span / bin_size)))
    edges = long_min + np.arange(bin_count + 1, dtype=np.float64) * bin_size
    if edges[-1] < long_max:
        edges = np.append(edges, long_max)
        bin_count += 1
    else:
        edges[-1] = max(edges[-1], long_max)

    p2p98_widths = []
    minmax_widths = []
    p2p98_slices = []
    minmax_slices = []
    for index in range(bin_count):
        start = float(edges[index])
        end = float(edges[index + 1])
        if index == bin_count - 1:
            in_slice = (long_coordinate >= start) & (long_coordinate <= end)
        else:
            in_slice = (long_coordinate >= start) & (long_coordinate < end)
        local_width = width_coordinate[in_slice]
        pixel_count = int(local_width.size)
        common = {
            "slice_index": int(index),
            "long_start_px": start,
            "long_end_px": end,
            "long_center_px": float(0.5 * (start + end)),
            "pixel_count": pixel_count,
        }
        if pixel_count < MASK_SLICE_MIN_PIXELS:
            excluded = {
                **common,
                "valid": False,
                "reason": "too_few_points_in_slice",
                "width_px": None,
                "width_low_px": None,
                "width_high_px": None,
            }
            p2p98_slices.append(dict(excluded))
            minmax_slices.append(dict(excluded))
            continue

        p2, p98 = np.percentile(local_width, [2.0, 98.0])
        local_min = float(np.min(local_width))
        local_max = float(np.max(local_width))
        p_width = float(max(0.0, p98 - p2))
        m_width = float(max(0.0, local_max - local_min))
        finite = bool(np.isfinite(p_width) and np.isfinite(m_width))
        reason = None if finite else "slice_width_non_finite"
        p2p98_slices.append({
            **common,
            "valid": finite,
            "reason": reason,
            "width_px": p_width if finite else None,
            "width_low_px": float(p2) if finite else None,
            "width_high_px": float(p98) if finite else None,
        })
        minmax_slices.append({
            **common,
            "valid": finite,
            "reason": reason,
            "width_px": m_width if finite else None,
            "width_low_px": local_min if finite else None,
            "width_high_px": local_max if finite else None,
        })
        if finite:
            p2p98_widths.append(p_width)
            minmax_widths.append(m_width)

    def slice_mode(widths, slices, aggregation):
        stats = _slice_statistics(widths)
        enough = stats["valid_slice_count"] >= MASK_SLICE_MIN_VALID_COUNT
        return {
            "ok": bool(enough),
            "reason": None if enough else "no_valid_mask_slices",
            "pixel_width": None if not enough else float(np.median(widths)),
            "aggregation": aggregation,
            "slice_bin_size_px": bin_size,
            "min_pixels_in_slice": int(MASK_SLICE_MIN_PIXELS),
            "min_valid_slice_count": int(MASK_SLICE_MIN_VALID_COUNT),
            "end_exclusion_px": 0.0,
            "long_coordinate_min_px": long_min,
            "long_coordinate_max_px": long_max,
            "total_slice_count": int(bin_count),
            **stats,
            "slices": slices,
        }

    modes[MASK_PCA_WIDTH_MODE_SLICE_P2P98] = slice_mode(
        p2p98_widths,
        p2p98_slices,
        "median_of_per_slice_p2p98",
    )
    modes[MASK_PCA_WIDTH_MODE_SLICE_MINMAX] = slice_mode(
        minmax_widths,
        minmax_slices,
        "median_of_per_slice_minmax",
    )
    return {
        "long_axis": long_axis.tolist(),
        "width_axis": width_axis.tolist(),
        "center_xy": np.asarray(center, np.float64).reshape(2).tolist(),
        "mask_pixel_count": int(points_xy.shape[0]),
        "modes": modes,
    }

def _camera_value(camera_intrinsics, name, *, positive=False):
    if name not in camera_intrinsics:
        raise ValueError(f"camera_intrinsics_missing_or_invalid: {name}")
    try:
        value = float(camera_intrinsics[name])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"camera_intrinsics_missing_or_invalid: {name}"
        ) from exc
    if not np.isfinite(value) or (positive and value <= 0.0):
        raise ValueError(f"camera_intrinsics_missing_or_invalid: {name}")
    return value

def estimate_mask_pca_width_modes(mask, depth_image, camera_intrinsics):
    """Return all width modes from one mask PCA and one metric scale."""
    mask = np.asarray(mask) > 0
    depth = np.asarray(depth_image)
    if mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError("mask/depth shape mismatch")
    axis, center, mask_pca = _mask_pca_axis(mask)
    pixel_result = _mask_width_pixel_modes(mask, axis, center)
    normal = np.asarray(pixel_result["width_axis"], np.float64)

    valid = mask & np.isfinite(depth) & (depth > 0)
    if int(valid.sum()) < 20:
        raise ValueError("too few valid Depth pixels for SAM2 width")
    depth_scale = _camera_value(camera_intrinsics, "depth_scale", positive=True)
    representative_depth_m = float(np.median(depth[valid]) * depth_scale)
    if not np.isfinite(representative_depth_m) or representative_depth_m <= 0.0:
        raise ValueError("invalid_representative_depth")
    fx = _camera_value(camera_intrinsics, "fx", positive=True)
    fy = _camera_value(camera_intrinsics, "fy", positive=True)
    scale_m_per_px = representative_depth_m * float(np.sqrt(
        (normal[0] / fx) ** 2 + (normal[1] / fy) ** 2
    ))

    modes = {}
    for mode, value in pixel_result["modes"].items():
        item = dict(value)
        pixel_width = item.get("pixel_width")
        item["width_mm"] = (
            None
            if pixel_width is None
            else float(pixel_width) * scale_m_per_px * 1000.0
        )
        modes[mode] = item
    return {
        "selected_width_axis_source": "mask_pca",
        **mask_pca,
        "mask_center_xy": pixel_result["center_xy"],
        "width_axis_uv": pixel_result["width_axis"],
        "representative_depth_m": representative_depth_m,
        "median_depth_raw": float(np.median(depth[valid])),
        "valid_depth_pixel_count": int(valid.sum()),
        "scale_m_per_px": scale_m_per_px,
        "modes": modes,
    }
