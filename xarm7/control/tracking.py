#!/usr/bin/env python3
"""SAM3 selected-book tracking during reaching (visual diagnostics only).

- Uses the exact selected SAM3 candidate from sam3_service_masks.npz.
- Identifies the target from final.png's red marker or explicit manifest index.
- Tracks full-frame features while preserving target/background membership.
- Saves images flipped if requested.
- Shows robust plane-averaged depth of the tracked mask at top-left.
- Removes the large black status banner from all saved images.

NEVER issues robot commands or modifies robot targets.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

# Experimental image-plane px-to-mm scale; NOT a measured RealSense depth.
DISTANCE_CONVERSION_DEPTH_MM =  177.905 + 12.0
# Existing hand-eye JSON key T_cam_tcp is intentionally treated as ^TCP T_CAMERA,
# as in robot_base_coordinate.py. Invert it for camera <- TCP projection.
HANDEYE_JSON_PATH = Path('/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json')
HANDEYE_KEY_FOR_TCP_FROM_CAMERA = 'T_cam_tcp'
# Physical hand tip differs from TCP origin if TCP is defined elsewhere.
TCP_TIP_OFFSET_TCP_MM = (0.0, 0.0, 0.0)
EXTEND_BELOW_IMAGE_FRACTION = 1.0 / 3.0
from pathlib import Path

import cv2
import numpy as np


@dataclass
class TrackerConfig:
    width: int = 1280
    height: int = 720
    fps: int = 15
    target_max_points: int = 250
    background_max_points: int = 850
    min_target_inliers: int = 5
    min_background_inliers: int = 12
    min_initial_matches: int = 12
    save_intermediates: int = 5
    interval_s: float = 0.7
    max_prediction_frames: int = 4
    show_preview: bool = False
    save_flip_code: int | None = -1  # -1: 180deg, 1: horizontal, 0: vertical, None: unchanged
    edge_refine_enabled: bool = True
    edge_refine_radius_px: int = 18
    edge_refine_min_contrast: float = 7.0
    final_fresh_frames: int = 3  # New aligned RGB+Depth frames AFTER reach-complete stop request


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _corners(gray, mask, maximum, min_distance=5):
    if maximum <= 0:
        return np.empty((0, 2), np.float32)
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=maximum, qualityLevel=0.006,
        minDistance=min_distance, mask=mask, blockSize=3,
    )
    return (np.empty((0, 2), np.float32) if pts is None else pts.reshape(-1, 2).astype(np.float32))


def _affine(old, new, minimum, max_step_px=110, scale_limits=(0.78, 1.30)):
    if len(old) < minimum:
        return None, np.zeros(len(old), dtype=bool)
    M, inliers = cv2.estimateAffinePartial2D(
        old, new, method=cv2.RANSAC, ransacReprojThreshold=3.5,
        maxIters=2000, confidence=0.995)
    if M is None or inliers is None:
        return None, np.zeros(len(old), dtype=bool)
    keep = inliers.reshape(-1).astype(bool)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    shift = float(np.linalg.norm(M[:, 2]))
    if keep.sum() < minimum or not scale_limits[0] <= scale <= scale_limits[1] or shift > max_step_px:
        return None, keep
    return M, keep


def _warp_mask(mask, matrix):
    h, w = mask.shape
    return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _initial_registration(reference, live, mask, cfg):
    if reference.shape[:2] != live.shape[:2] or mask.shape != reference.shape[:2]:
        raise ValueError('Reference RGB, mask and live RGB resolutions must match')
    detector = cv2.ORB_create(nfeatures=4000)
    k0, d0 = detector.detectAndCompute(_gray(reference), None)
    k1, d1 = detector.detectAndCompute(_gray(live), None)
    if d0 is None or d1 is None:
        raise RuntimeError('ORB initial registration has no descriptors')
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0, d1, k=2)
    chosen = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
    if len(chosen) < cfg.min_initial_matches:
        raise RuntimeError(f'Insufficient registration matches: {len(chosen)}')
    old = np.float32([k0[m.queryIdx].pt for m in chosen])
    new = np.float32([k1[m.trainIdx].pt for m in chosen])
    M, keep = _affine(old, new, cfg.min_initial_matches, max_step_px=200, scale_limits=(0.85, 1.15))
    if M is None:
        raise RuntimeError('Reference-to-live registration RANSAC failed')
    warped = _warp_mask(mask, M)
    old_size = np.count_nonzero(mask)
    if old_size < 70 or np.count_nonzero(warped) < old_size * 0.65:
        raise RuntimeError('Target mask clipped during registration')
    return warped, int(keep.sum())


def _red_marker_candidates(final, reference):
    hsv = cv2.cvtColor(final, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 145, 145), (12, 255, 255)) | cv2.inRange(hsv, (170, 145, 145), (179, 255, 255))
    diff = np.max(cv2.absdiff(final, reference), axis=2)
    red[diff < 45] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(red, 8)
    found = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if 7 <= area <= 500 and 3 <= w <= 32 and 3 <= h <= 32:
            aspect = w / max(h, 1)
            if .45 <= aspect <= 2.2:
                found.append((float(centers[i][0]), float(centers[i][1]), int(area)))
    return found


def _select_target_mask(folder):
    reference_path = folder / 'after_init_rgb.png'
    npz_path = folder / 'sam3_service_masks.npz'
    reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    if reference is None:
        raise FileNotFoundError(f'Missing RGB reference: {reference_path}')
    if not npz_path.exists():
        raise FileNotFoundError(f'Missing SAM3 masks: {npz_path}')
    with np.load(npz_path, allow_pickle=False) as archive:
        masks = archive['masks'].astype(bool)
    if masks.ndim != 3 or masks.shape[1:] != reference.shape[:2]:
        raise ValueError(f'SAM3 masks {masks.shape} do not match reference {reference.shape}')
    manifest = folder / 'tracking_inputs.json'
    index = None
    method = None
    marker = None
    if manifest.exists():
        values = json.loads(manifest.read_text(encoding='utf-8'))
        if 'target_mask_index' in values:
            index = int(values['target_mask_index'])
            method = 'explicit_target_mask_index'
    if index is None:
        final_path = folder / 'final.png'
        final = cv2.imread(str(final_path), cv2.IMREAD_COLOR)
        if final is None or final.shape != reference.shape:
            raise RuntimeError('final.png absent or not aligned to after_init_rgb.png; export target_mask_index')
        markers = _red_marker_candidates(final, reference)
        candidates = []
        for x, y, area in markers:
            ix, iy = int(round(x)), int(round(y))
            touching = [j for j in range(len(masks)) if masks[j, iy, ix]]
            if len(touching) == 1:
                candidates.append((touching[0], x, y, area))
        unique_indices = set(c[0] for c in candidates)
        if len(unique_indices) != 1:
            raise RuntimeError(
                f'Ambiguous target from red marker: marker_regions={len(markers)}, '
                f'unique_mask_indices={sorted(unique_indices)}. '
                'Write tracking_inputs.json with {"target_mask_index": N} '
                'using the selected SAM3 candidate index.')
        index = unique_indices.pop()
        marker = next((x, y) for j, x, y, _ in candidates if j == index)
        method = 'final_png_red_marker'
    if index < 0 or index >= len(masks):
        raise IndexError(f'Target index {index} out of range 0..{len(masks)-1}')
    result = masks[index].astype(np.uint8) * 255
    if np.count_nonzero(result) < 70:
        raise RuntimeError('Selected SAM3 mask too small')
    return reference, result, {'mask_index': int(index), 'selection_method': method,
                               'red_marker_xy': marker, 'candidate_count': len(masks)}


class _DualFlow:
    def __init__(self, frame, mask, cfg):
        self.gray = _gray(frame)
        self.mask = mask.copy()
        self._initial_mask = mask.copy()
        self._cumulative = np.eye(3, dtype=np.float64)
        self.cfg = cfg
        self.target = np.empty((0, 2), np.float32)
        self.background = np.empty((0, 2), np.float32)
        self.status = 'TRACKING'
        self.target_inliers = 0
        self.background_inliers = 0
        self.predicted_frames = 0
        self._replenish()
        if len(self.target) < cfg.min_target_inliers:
            raise RuntimeError(f'Too few points inside selected SAM3 mask: {len(self.target)}')

    def _replenish(self):
        target_region = cv2.erode(self.mask, np.ones((3, 3), np.uint8))
        outside_region = cv2.bitwise_not(cv2.dilate(self.mask, np.ones((9, 9), np.uint8)))
        for name, region, maximum in (
            ('target', target_region, self.cfg.target_max_points),
            ('background', outside_region, self.cfg.background_max_points),
        ):
            existing = getattr(self, name)
            exclusion = region.copy()
            for x, y in existing:
                cv2.circle(exclusion, (int(round(x)), int(round(y))), 8, 0, -1)
            new = _corners(self.gray, exclusion, maximum - len(existing))
            if len(new):
                setattr(self, name, np.concatenate([existing, new]))

    def _flow(self, oldgray, newgray, pts):
        if len(pts) == 0:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        old_input = pts.reshape(-1, 1, 2)
        forward, valid, _ = cv2.calcOpticalFlowPyrLK(
            oldgray, newgray, old_input, None, winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        if forward is None or valid is None:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        backward, valid_back, _ = cv2.calcOpticalFlowPyrLK(
            newgray, oldgray, forward, None, winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        if backward is None or valid_back is None:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        old = pts
        new = forward.reshape(-1, 2)
        back = backward.reshape(-1, 2)
        h, w = newgray.shape
        keep = (valid.reshape(-1).astype(bool) & valid_back.reshape(-1).astype(bool)
                & (np.linalg.norm(back - old, axis=1) < 1.7)
                & (new[:, 0] >= 0) & (new[:, 0] < w)
                & (new[:, 1] >= 0) & (new[:, 1] < h))
        return old[keep], new[keep]

    def step(self, frame):
        if self.status == 'LOST':
            return
        newgray = _gray(frame)
        t_old, t_new = self._flow(self.gray, newgray, self.target)
        b_old, b_new = self._flow(self.gray, newgray, self.background)
        tm, tk = _affine(t_old, t_new, self.cfg.min_target_inliers)
        bm, bk = _affine(b_old, b_new, self.cfg.min_background_inliers)
        self.target_inliers = int(tk.sum())
        self.background_inliers = int(bk.sum())
        if tm is not None:
            transform = tm
            self.status = 'TRACKING'
            self.predicted_frames = 0
        elif bm is not None and self.predicted_frames < self.cfg.max_prediction_frames:
            transform = bm
            self.status = 'PREDICTED'
            self.predicted_frames += 1
        else:
            self.status = 'LOST'
            self.gray = newgray
            self.target = np.empty((0, 2), np.float32)
            self.background = b_new[bk] if bm is not None else np.empty((0, 2), np.float32)
            return
        prev_area = np.count_nonzero(self.mask)
        # Compose in camera coordinates; never resample a resampled mask.
        candidate = np.vstack((transform, [0., 0., 1.])) @ self._cumulative
        if not np.isfinite(candidate).all():
            self.status = 'LOST'
            return
        new_mask = _warp_mask(self._initial_mask, candidate[:2])
        if np.count_nonzero(new_mask) < max(50, prev_area * .5):
            self.status = 'LOST'
            self.gray = newgray
            return
        self._cumulative = candidate
        self.mask = new_mask
        self.gray = newgray
        self.background = b_new[bk] if bm is not None else np.empty((0, 2), np.float32)
        if tm is not None:
            self.target = t_new[tk]
        else:
            self.target = np.empty((0, 2), np.float32)
        if self.status == 'TRACKING':
            self._replenish()
        else:
            self.target = _corners(newgray, cv2.erode(self.mask, np.ones((3, 3), np.uint8)), self.cfg.target_max_points)
            self._replenish()


def _fit_depth_plane(depth_mm, mask):
    valid = (mask > 0) & np.isfinite(depth_mm) & (depth_mm > 50.0) & (depth_mm < 3000.0)
    ys, xs = np.nonzero(valid)
    if len(xs) < 40:
        return None
    z = depth_mm[ys, xs].astype(np.float64)
    if len(z) > 5000:
        idx = np.linspace(0, len(z) - 1, 5000).astype(np.int32)
        xs, ys, z = xs[idx], ys[idx], z[idx]
    A = np.column_stack((xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs), np.float64)))
    keep = np.ones(len(xs), dtype=bool)
    coef = None
    for _ in range(3):
        coef, _, _, _ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        pred = A @ coef
        resid = z - pred
        mad = np.median(np.abs(resid[keep] - np.median(resid[keep])))
        sigma = max(1.0, 1.4826 * mad)
        keep = np.abs(resid) <= 2.5 * sigma
        if keep.sum() < 30:
            break
    if coef is None:
        return None
    ys_all, xs_all = np.nonzero(mask > 0)
    pred_all = coef[0] * xs_all + coef[1] * ys_all + coef[2]
    mean_mm = float(np.mean(pred_all))
    med_mm = float(np.median(pred_all))
    cx = float(np.mean(xs_all))
    cy = float(np.mean(ys_all))
    center_mm = float(coef[0] * cx + coef[1] * cy + coef[2])
    return {
        'plane_coeff_z_axbyc_mm': [float(coef[0]), float(coef[1]), float(coef[2])],
        'mean_mm': mean_mm,
        'median_mm': med_mm,
        'center_mm': center_mm,
        'valid_points': int(np.count_nonzero(valid)),
        'fit_points': int(keep.sum()),
    }


def _draw_info_box(out, flow, text, depth_info=None):
    color = {'TRACKING': (0, 220, 0), 'PREDICTED': (0, 165, 255), 'LOST': (0, 0, 255)}.get(flow.status, (0, 0, 255))
    lines = [
        text,
        f'{flow.status} | target={flow.target_inliers} bg={flow.background_inliers} pred={flow.predicted_frames}',
    ]
    if depth_info is None:
        lines.append(f'px-to-mm depth: FIXED {DISTANCE_CONVERSION_DEPTH_MM:.0f} mm')
    else:
        lines.append(f'px-to-mm depth: FIXED {DISTANCE_CONVERSION_DEPTH_MM:.0f} mm')
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    thickness = 1
    padding = 10
    line_gap = 7
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    width = min(out.shape[1] - 12, max(w for w, h in sizes) + padding * 2)
    line_h = max(h for w, h in sizes)
    height = padding * 2 + len(lines) * line_h + (len(lines) - 1) * line_gap
    overlay = out.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.42, out, 0.58, 0.0, out)
    y = 8 + padding + line_h
    for i, line in enumerate(lines):
        c = (255, 255, 255) if i == 0 else (color if i == 1 else (255, 255, 0))
        cv2.putText(out, line, (8 + padding, y), font, scale, c, thickness + 1, cv2.LINE_AA)
        y += line_h + line_gap
    return out


def _visualize(frame, flow, text, depth_info=None):
    out = frame.copy()
    colors = {'TRACKING': (0, 220, 0), 'PREDICTED': (0, 165, 255), 'LOST': (0, 0, 255)}
    color = colors.get(flow.status, (0, 0, 255))
    if flow.status != 'LOST':
        area = flow.mask != 0
        out[area] = (out[area].astype(np.float32) * .62 + np.array(color, np.float32) * .38).astype(np.uint8)
    contours, _ = cv2.findContours(flow.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    for x, y in flow.background[::max(1, len(flow.background)//180)]:
        cv2.circle(out, (int(x), int(y)), 2, (255, 120, 0), -1)
    for x, y in flow.target:
        cv2.circle(out, (int(x), int(y)), 2, (0, 255, 255), -1)
    # Text is added only AFTER flipping in _write(), so it stays upright.
    return out


def _robust_line_slope(y, x):
    y = np.asarray(y, np.float64)
    x = np.asarray(x, np.float64)
    A = np.column_stack((y - np.median(y), np.ones_like(y)))
    weights = np.ones(len(y), np.float64)
    coef = np.zeros(2, np.float64)
    for _ in range(6):
        coef = np.linalg.lstsq(A * np.sqrt(weights)[:, None], x * np.sqrt(weights), rcond=None)[0]
        residual = x - A @ coef
        mad = np.median(np.abs(residual - np.median(residual)))
        sigma = max(1.0, 1.4826 * mad)
        weights = np.minimum(1.0, 1.5 * sigma / np.maximum(np.abs(residual), 1e-6))
    return float(coef[0]), float(coef[1] - coef[0] * np.median(y))


def _fit_target_rectangle(mask, status):
    region = np.uint8(mask > 0)
    count = int(np.count_nonzero(region))
    if count < 60:
        return None
    ys, xs = np.nonzero(region)
    ylo, yhi = np.percentile(ys, [3, 97])
    rows = []
    for y in range(max(0, int(np.ceil(ylo))), min(region.shape[0], int(np.floor(yhi)) + 1)):
        xx = np.flatnonzero(region[y])
        if len(xx) >= 4:
            rows.append((float(y), float(xx[0]), float(xx[-1])))
    if len(rows) < 12:
        return None
    rows = np.asarray(rows, np.float64)
    widths = rows[:, 2] - rows[:, 1]
    median_width = np.median(widths)
    if median_width < 2:
        return None
    width_mad = np.median(np.abs(widths - median_width))
    tolerance = max(3.0, 3.0 * 1.4826 * width_mad, median_width * 0.22)
    good = np.abs(widths - median_width) <= tolerance
    rows = rows[good]
    if len(rows) < 12:
        return None
    yy, left, right = rows[:, 0], rows[:, 1], rows[:, 2]
    a_left, b_left = _robust_line_slope(yy, left)
    a_right, b_right = _robust_line_slope(yy, right)
    slope = 0.5 * (a_left + a_right)
    left_intercept = float(np.median(left - slope * yy))
    right_intercept = float(np.median(right - slope * yy))
    mid_intercept = 0.5 * (left_intercept + right_intercept)
    unit_long = np.array([slope, 1.0], np.float64)
    unit_long /= np.linalg.norm(unit_long)
    unit_width = np.array([unit_long[1], -unit_long[0]], np.float64)
    width_px = float((right_intercept - left_intercept) * unit_long[1])
    if width_px < 2.0:
        return None
    top, bottom = float(ylo), float(yhi)
    top_center = np.array([slope * top + mid_intercept, top], np.float64)
    bot_center = np.array([slope * bottom + mid_intercept, bottom], np.float64)
    shift = 0.5 * width_px * unit_width
    corners = np.array([top_center - shift, top_center + shift, bot_center + shift, bot_center - shift], np.float64)
    center = (top_center + bot_center) * 0.5
    height_px = float(np.linalg.norm(bot_center - top_center))
    angle = float(np.degrees(np.arctan2(unit_long[1], unit_long[0])))
    return {
        'status': status,
        'valid': status == 'TRACKING',
        'estimated_only': status == 'PREDICTED',
        'method': 'robust_row_boundary_average',
        'center_xy_px_original': center.tolist(),
        'size_wh_px': [width_px, height_px],
        'angle_deg_long_axis': angle,
        'angle_deg_opencv': angle,
        'corners_xy_px_original': corners.tolist(),
        'mask_area_px': count,
        'fitted_rows': int(len(rows)),
        'edge_slope_dx_per_dy': slope,
        'top_bottom_percentiles': [3, 97],
        'width_method': 'median row-boundary separation',
    }


def _rectangle_visualization(frame, mask, status, fit, depth_info=None):
    out = frame.copy()
    if fit is None:
        return out
    poly = np.rint(np.array(fit['corners_xy_px_original'])).astype(np.int32)
    color = (0, 230, 0) if status == 'TRACKING' else ((0, 165, 255) if status == 'PREDICTED' else (0, 0, 255))
    overlay = out.copy()
    overlay[mask > 0] = (overlay[mask > 0].astype(np.float32) * 0.65 + np.array(color, np.float32) * 0.35).astype(np.uint8)
    out = overlay
    # Draw only the two long vertical edges of the fitted rectangle.
    left_top, right_top, right_bottom, left_bottom = poly
    edge_thickness = 2
    cv2.line(out, tuple(left_top), tuple(left_bottom), color, edge_thickness, cv2.LINE_AA)
    cv2.line(out, tuple(right_top), tuple(right_bottom), color, edge_thickness, cv2.LINE_AA)
    cx, cy = fit['center_xy_px_original']
    cv2.drawMarker(out, (round(cx), round(cy)), (255, 255, 255), cv2.MARKER_CROSS, 15, 1)
    return out


# Right-edge experiments are saved in a shared reference coordinate frame.
# The first successful manual correction defines the reference camera image.
# Subsequent samples are aligned using background ORB matches; failures are
# rejected rather than averaged in inconsistent pixel coordinate systems.
def _display_image(image, cfg):
    return cv2.flip(image, cfg.save_flip_code) if cfg.save_flip_code is not None else image.copy()


def _right_edge_display(fit, cfg, width, height):
    if fit is None:
        return None
    pts = np.asarray(fit['corners_xy_px_original'], np.float64).reshape(4, 2)
    if cfg.save_flip_code in (-1, 1):
        pts[:, 0] = width - 1 - pts[:, 0]
    if cfg.save_flip_code in (-1, 0):
        pts[:, 1] = height - 1 - pts[:, 1]
    # Input order: left_top, right_top, right_bottom, left_bottom in ORIGINAL
    # orientation. Display flipping can reverse the visual left/right edge.
    edge_a = pts[[0, 3]]
    edge_b = pts[[1, 2]]
    return edge_a if float(np.mean(edge_a[:, 0])) > float(np.mean(edge_b[:, 0])) else edge_b


def _affine_to_reference(current, baseline, cur_mask=None):
    """Estimate current->baseline using background keypoints, not target spine."""
    orb = cv2.ORB_create(nfeatures=4500)
    gray0, gray1 = _gray(current), _gray(baseline)
    feature_mask = np.full(gray0.shape, 255, np.uint8)
    if cur_mask is not None:
        feature_mask[cv2.dilate(cur_mask, np.ones((21, 21), np.uint8)) > 0] = 0
    kp0, des0 = orb.detectAndCompute(gray0, feature_mask)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    if des0 is None or des1 is None:
        raise RuntimeError('reference alignment: insufficient ORB descriptors')
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des0, des1, k=2)
    matches = [m for p in pairs if len(p)==2 for m,n in [p] if m.distance < 0.7*n.distance]
    if len(matches) < 30:
        raise RuntimeError(f'reference alignment: only {len(matches)} matches')
    a = np.float32([kp0[m.queryIdx].pt for m in matches])
    b = np.float32([kp1[m.trainIdx].pt for m in matches])
    M, inlier = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                            maxIters=4000, confidence=0.995)
    if M is None or inlier is None or int(inlier.sum()) < 25:
        raise RuntimeError('reference alignment: RANSAC failed')
    keep = inlier.ravel().astype(bool)
    err = np.linalg.norm(cv2.transform(a[keep, None, :], M)[:,0,:] - b[keep], axis=1)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.92 <= scale <= 1.08 or float(np.median(err)) > 2.0:
        raise RuntimeError(f'reference alignment: scale={scale:.3f}, median_err={np.median(err):.2f}px')
    return M, {'matches':len(matches), 'inliers':int(keep.sum()),
               'median_reprojection_error_px':round(float(np.median(err)),3),'scale':scale}


def _line_x_at_y(edge, y):
    (x0,y0),(x1,y1) = np.asarray(edge, np.float64)
    if abs(y1-y0) < 10:
        raise RuntimeError('Right-edge line too horizontal')
    return float(x0 + (x1-x0)*(y-y0)/(y1-y0))


def _line_params(edge, reference_height):
    # x(y) = a*(y-y_mid)+b, avoids unstable large intercepts.
    mid = (reference_height-1)/2
    x0 = _line_x_at_y(edge, mid)
    x1 = _line_x_at_y(edge, mid + 100)
    return [(x1-x0)/100, x0]


def _plot_line(img, edge, color, thickness=2):
    h,w = img.shape[:2]
    try:
        pa,pb = _line_params(edge,h)
    except Exception:
        return
    ym=(h-1)/2
    y0,y1=0,h-1
    x0=int(round(pa*(y0-ym)+pb))
    x1=int(round(pa*(y1-ym)+pb))
    cv2.line(img,(x0,y0),(x1,y1),color,thickness,cv2.LINE_AA)


def _calibration_root(shot_dir):
    # capture/retrieval/YYYY... -> capture/retrieval/_right_edge_calibration
    return Path(shot_dir).parent / '_right_edge_calibration'


def _project_tcp_tip_for_display(rs, intrinsics, cfg):
    """Project TCP origin/offset using the EXISTING convention ^TCP T_CAMERA.

    In the existing robot_base_coordinate.py, the JSON field `T_cam_tcp` is
    multiplied as T_robot_tcp @ T_tcp_camera, so the field is used as
    camera->TCP. We INVERT only here, without modifying robot motion code.
    """
    result = {
        'valid': False,
        'handeye_json_path': str(HANDEYE_JSON_PATH),
        'loaded_json_key': HANDEYE_KEY_FOR_TCP_FROM_CAMERA,
        'loaded_transform_interpretation': 'camera_to_tcp_as_used_in_robot_base_coordinate.py',
        'tcp_tip_offset_tcp_mm': list(TCP_TIP_OFFSET_TCP_MM),
    }
    try:
        record = json.loads(HANDEYE_JSON_PATH.read_text(encoding='utf-8'))
        T_tcp_from_cam = np.asarray(record[HANDEYE_KEY_FOR_TCP_FROM_CAMERA], dtype=np.float64)
        if T_tcp_from_cam.shape != (4, 4) or not np.all(np.isfinite(T_tcp_from_cam)):
            raise ValueError('Hand-eye matrix must be a finite 4x4')
        if not np.allclose(T_tcp_from_cam[3], [0., 0., 0., 1.], atol=1e-5):
            raise ValueError('Hand-eye matrix bottom row invalid')
        T_cam_from_tcp = np.linalg.inv(T_tcp_from_cam)
        p_tcp_m = np.array([*TCP_TIP_OFFSET_TCP_MM, 1.], dtype=np.float64)
        p_tcp_m[:3] *= 0.001
        p_cam_m = (T_cam_from_tcp @ p_tcp_m)[:3]
        if not np.all(np.isfinite(p_cam_m)) or p_cam_m[2] <= 0:
            raise ValueError(f'TCP projection lies behind the RGB camera, Z={p_cam_m[2]*1000:.1f} mm')
        # librealsense handles camera intrinsics (including supported distortion).
        uv = rs.rs2_project_point_to_pixel(intrinsics, p_cam_m.tolist())
        u_raw, v_raw = [float(v) for v in uv]
        w, h = int(intrinsics.width), int(intrinsics.height)
        u_disp = w - 1. - u_raw if cfg.save_flip_code in (-1, 1) else u_raw
        v_disp = h - 1. - v_raw if cfg.save_flip_code in (-1, 0) else v_raw
        result.update(valid=True, point_in_camera_mm=(p_cam_m * 1000).tolist(),
                      uv_raw_px=[u_raw, v_raw], uv_display_px=[u_disp, v_disp],
                      camera_intrinsics={'fx': float(intrinsics.fx), 'fy': float(intrinsics.fy),
                                         'ppx': float(intrinsics.ppx), 'ppy': float(intrinsics.ppy)})
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result



EDGE_MIN_SUPPORT = 0.35  # 暗部・色境界共通。全探索行のうち直線に乗る割合。


def _refine_display_book_edge(image, edge, y_start, y_end, cfg, width_px, tip_y=None):
    """Fit the displayed right edge from dark gaps and persistent colour transitions."""
    h, w = image.shape[:2]
    mid = (h-1)*.5
    a, b = map(float, _line_params(edge, h))
    info = dict(accepted=False, raw_line_x_of_y=[a,b], offset_px=0.,
                method="right_seam_or_chroma_ransac")
    def reject(reason):
        info["reason"] = reason
        return a,b,info
    if not cfg.edge_refine_enabled:
        return reject("disabled")
    span = float(width_px)*float(np.hypot(1.,a))
    r = min(18, int(cfg.edge_refine_radius_px), int(.24*span))
    if r < 4:
        return reject("narrow_spine")
    ys = np.arange(max(1,int(np.ceil(y_start))), min(h-1,int(y_end)+1),2)
    base = a*(ys-mid)+b
    visible = (base-r>=11)&(base+r+16<w)
    if visible.sum()<35 or visible.mean()<.85:
        return reject("insufficient_visible_rows")
    ys,base = ys[visible],base[visible]
    # Sample only unannotated pixels. Positive drop means light to dark.
    offsets = np.arange(-r,r+1)
    grid = (base[:,None]+offsets).astype(np.float32)
    yy = np.broadcast_to(ys[:,None],grid.shape).astype(np.float32).copy()
    gray = _gray(image).astype(np.float32)
    def sample(dx):
        return cv2.remap(gray,grid+dx,yy,cv2.INTER_LINEAR)
    drop = sample(-1)-sample(1)
    dark = np.minimum(sample(1),sample(2))
    inside = (sample(-3)+sample(-4))*.5
    recovery = np.maximum.reduce([sample(i) for i in (3,5,7,9,12,14)])-dark
    threshold = float(cfg.edge_refine_min_contrast)
    # Require a valley and an entry edge. Never select the rising far side.
    score = np.where((inside-dark>=threshold)&(recovery>=threshold)&
                     (drop>=threshold),drop,0.)
    # Prefer the actual valley over a highlight or printing on the spine.
    floor = np.minimum.reduce([sample(k) for k in (1,2,3)])
    best = np.min(np.where(score>0,floor,np.inf),axis=1,keepdims=True)
    score = np.where(floor<=best+12,score,0.)
    # For rows without a dark seam, find a persistent change in chromaticity.
    # Sample a narrow strip. Subtracting channel mean cancels neutral brightness steps.
    has_seam = score.max(axis=1)>0
    chroma_rows = np.zeros(len(ys),bool)
    if not has_seam.all():
        pad = 10
        strip_x = (base[:,None]+np.arange(-r-pad,r+pad+1)).astype(np.float32)
        strip_y = np.broadcast_to(ys[:,None],strip_x.shape).astype(np.float32).copy()
        strip = cv2.remap(image,strip_x,strip_y,cv2.INTER_LINEAR).astype(np.float32)
        chroma = strip-strip.mean(axis=2,keepdims=True)
        def at(dx):
            return chroma[:,pad+dx:pad+dx+len(offsets)]
        def norm(v):
            return np.sqrt(np.sum(v*v,axis=2))
        left = (at(-2)+at(-3)+at(-4))/3
        right = (at(2)+at(3)+at(4))/3
        diff = right-left
        strength = norm(diff)
        grad = at(1)-at(-1)
        local = norm(grad)
        # The two sides must persist away from the edge. Reject thin printed
        # stripes and the exit from a black gap (the adjacent book's edge).
        stable = np.maximum(norm(left-at(-9)),norm(right-at(9)))
        near = np.maximum(norm(left-at(-2)),norm(right-at(2)))
        valid_color = ((strength>=max(16.,2*threshold)) &
                       (local>=np.maximum(9.,.32*strength)) &
                       (np.sum(grad*diff,axis=2)>.78*local*strength) &
                       (stable<.36*strength+5) & (near<.24*strength+4) &
                       (inside>20))
        color_score = np.where(valid_color,local,0.)
        chroma_rows = (~has_seam)&(color_score.max(axis=1)>0)
        score[chroma_rows] = color_score[chroma_rows]
        drop[chroma_rows] = local[chroma_rows]
    ii = np.arange(len(ys))
    k = score.argmax(1)
    peak = score[ii,k]
    rival = np.where(np.abs(offsets[None,:]-offsets[k,None])>3,score,0.).max(1)
    ok = (peak>0)&(rival<.75*peak)&(k>0)&(k<len(offsets)-1)
    info["candidate_rows"] = int(ok.sum())
    if ok.sum()<2:
        return reject("weak_or_ambiguous_right_edge")
    i,j = ii[ok],k[ok]
    l,c,u = drop[i,j-1],drop[i,j],drop[i,j+1]
    sub = np.clip(.5*(l-u)/np.minimum(l-2*c+u,-1e-5),-.5,.5)
    y = ys[ok].astype(float)
    d = offsets[j]+sub
    # Seeded two-point RANSAC on offsets from the tracked line.
    p,q = np.random.default_rng(42).integers(0,len(y),(2,256))
    far = np.abs(y[p]-y[q])>.35*np.ptp(ys)
    p,q = p[far],q[far]
    if not len(p):
        return reject("short_baseline")
    slopes = (d[q]-d[p])/(y[q]-y[p])
    err = np.abs(d[None,:]-d[p,None]-slopes[:,None]*(y[None,:]-y[p,None]))
    keep = err[(err<=2.0).sum(1).argmax()]<=2.0
    if keep.sum()<2:
        return reject("low_consensus")
    da,db = _robust_line_slope(y[keep],d[keep])
    residual = np.abs(d-(da*y+db))
    support = np.zeros(len(ys),bool)
    support[i] = residual<=2.0
    ratio = float(support.mean())
    nd = int((has_seam & support).sum())
    nc = int((chroma_rows & support).sum())
    source = "mixed" if nd and nc else ("color" if nc else "dark")
    info.update(support_ratio=ratio, min_support=EDGE_MIN_SUPPORT, inliers=int(support.sum()),
                dark_inliers=nd, color_inliers=nc, source=source)
    if ratio < EDGE_MIN_SUPPORT:
        return reject("low_support")
    tip = float(tip_y) if tip_y is not None else h-1.
    shift = float(da*tip+db)
    limit = min(12.,r,.16*span)
    extra = abs(da*(tip-ys[-1]))
    visible_shift = max(abs(da*ys[0]+db),abs(da*ys[-1]+db))
    info.update(candidate_tip_px=shift, slope_delta=float(da),
                extension_px=float(extra), visible_shift_px=float(visible_shift),
                standard_limit_px=float(limit), search_radius_px=r)
    if abs(da)>.035:
        return reject("slope_limit")
    if extra>4:
        return reject("extension_limit")
    if max(abs(shift),visible_shift)>limit:
        # Only allow a larger displacement when the extended baseline
        # predicts the same TCP position from independent vertical regions.
        if max(abs(shift),visible_shift)>min(r,.24*span):
            return reject("width_limit")
        if np.ptp(ys)<300:
            return reject("large_shift_low_support")
        votes = []
        for group in np.array_split(np.arange(len(ys)), 3):
            sel = np.isin(i,group) & (residual<=2.0)
            if sel.sum()<15:
                return reject("short_validation_block")
            sa,sb = _robust_line_slope(y[sel],d[sel])
            votes.append(float(sa*tip+sb))
        info["block_tip_offsets_px"] = votes
        if max(abs(v-shift) for v in votes)>2.5:
            return reject("unstable_tip_prediction")
        info["extended_validation"] = True
    new_a,new_b = float(a+da),float(b+da*mid+db)
    info.update(accepted=True,offset_px=new_b-b,tip_offset_px=shift,
                refined_line_x_of_y=[new_a,new_b])
    return new_a,new_b,info


def _reference_comparison(frame, mask, fit, cfg, shot_dir, output_path,
                          depth_info=None, color_fx_px=None, final_depth_mm=None,
                          tcp_projection=None):
    """Visualize only the tracked book-right line and the reprojected TCP point.

    The primary metric is the perpendicular distance between:
    - the current tracked book-right line (GREEN)
    - a line parallel to it that passes through the reprojected TCP point (RED dashed)

    No learned reference (magenta) line is drawn. A calibration JSON may still
    exist for compatibility, but the measurement below is reprojection-only.
    """
    if fit is None or not fit.get('valid', False):
        raise RuntimeError('Cannot measure: tracking fit is not valid (LOST/PREDICTED)')

    current = _display_image(frame, cfg)
    h, w = current.shape[:2]
    edge = _right_edge_display(fit, cfg, w, h)
    if edge is None:
        raise RuntimeError('Cannot extract displayed right edge')
    slope_cur, intercept_cur = _line_params(edge, h)
    mid = (h - 1.0) / 2.0
    corners = np.asarray(fit['corners_xy_px_original'], dtype=np.float64).reshape(4, 2)
    if cfg.save_flip_code in (-1, 0):
        corners[:, 1] = h - 1 - corners[:, 1]
    fitted_top = float(np.min(corners[:, 1]))
    fitted_bottom = float(np.max(corners[:, 1]))
    visible_start = int(np.ceil(h * 2.0 / 3.0))
    if min(h - 1, int(np.floor(fitted_bottom))) - max(visible_start, int(np.ceil(fitted_top))) < 40:
        raise RuntimeError('Insufficient book edge coverage in visible bottom third')

    tcp = tcp_projection or {'valid': False, 'error': 'TCP projection not supplied'}
    if not tcp.get('valid'):
        raise RuntimeError('TCP projection unavailable; cannot compute reprojection-only gap')

    u_tip, tip_y = [float(v) for v in tcp['uv_display_px']]
    # Use only the actual visible image, not the extrapolated canvas.
    slope_cur, intercept_cur, edge_refinement = _refine_display_book_edge(
        current, edge, max(h*.36, fitted_top+8),
        min(h-1, fitted_bottom), cfg, fit["size_wh_px"][0], tip_y)
    print(f'[TRACK EDGE REFINE] {edge_refinement}')


    fx = float(color_fx_px) if color_fx_px is not None else float('nan')
    if not np.isfinite(fx) or fx <= 0:
        raise RuntimeError('Color-camera fx unavailable')

    def line_x(slope, intercept, y):
        return float(slope * (y - mid) + intercept)

    def perp_gap_to_line(slope, intercept, u, y):
        signed_px = float((u - line_x(slope, intercept, y)) / np.sqrt(1.0 + slope * slope))
        signed_mm = float(signed_px * DISTANCE_CONVERSION_DEPTH_MM / fx)
        return signed_px, signed_mm

    gap_tcp_px, gap_tcp_mm = perp_gap_to_line(slope_cur, intercept_cur, u_tip, tip_y)
    raw_gap_px, raw_gap_mm = perp_gap_to_line(*edge_refinement['raw_line_x_of_y'], u_tip, tip_y)
    tip_parallel_intercept = float(u_tip - slope_cur * (tip_y - mid))

    extend_px = int(round(h * EXTEND_BELOW_IMAGE_FRACTION))
    canvas_h = h + extend_px
    view = np.full((canvas_h, w, 3), (29, 30, 34), dtype=np.uint8)
    view[:h] = current

    display_mask = _display_image(np.uint8(mask > 0) * 255, cfg) > 0
    region = view[:h]
    region[display_mask] = (region[display_mask].astype(np.float32) * 0.72 +
                            np.array((0, 200, 0), np.float32) * 0.28).astype(np.uint8)

    def pt(x, y):
        return (int(round(float(x))), int(round(float(y))))

    def draw_dashed_line(img, slope, intercept, color, thickness=1, y_start=0, y_end=None, seg=12, gap=9):
        if y_end is None:
            y_end = img.shape[0] - 1
        y = int(y_start)
        while y <= int(y_end):
            yb = min(y + seg, int(y_end))
            cv2.line(img, pt(line_x(slope, intercept, y), y),
                     pt(line_x(slope, intercept, yb), yb), color, thickness, cv2.LINE_AA)
            y += seg + gap

    draw_start = max(visible_start, int(np.ceil(fitted_top)))

    # GREEN tracked book edge: thin visible line + thin dashed extrapolation below the image.
    green_thickness = 1
    cv2.line(view, pt(line_x(slope_cur, intercept_cur, draw_start), draw_start),
             pt(line_x(slope_cur, intercept_cur, h - 1), h - 1),
             (0, 240, 0), green_thickness, cv2.LINE_AA)
    draw_dashed_line(view, slope_cur, intercept_cur, (0, 240, 0), thickness=green_thickness,
                     y_start=h, y_end=canvas_h - 1, seg=12, gap=9)

    # RED parallel line that passes through the reprojected TCP point.
    draw_dashed_line(view, slope_cur, tip_parallel_intercept, (0, 0, 255), thickness=1,
                     y_start=draw_start, y_end=canvas_h - 1, seg=10, gap=8)

    cv2.line(view, (0, h), (w - 1, h), (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(view, 'EXTRAPOLATED AREA - NO IMAGE DATA', (18, h + 26),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (210, 210, 210), 2, cv2.LINE_AA)

    # Small TCP dot (about 1/3 of previous marker size).
    if 0 <= u_tip < w and 0 <= tip_y < canvas_h:
        center = pt(u_tip, tip_y)
        cv2.circle(view, center, 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(view, center, 5, (255, 255, 255), 1, cv2.LINE_AA)
        label = 'TCP ORIGIN' if not any(TCP_TIP_OFFSET_TCP_MM) else 'TCP TIP'
        cv2.putText(view, label,
                    (max(10, min(w - 180, center[0] + 10)),
                     max(170, min(canvas_h - 12, center[1] - 8))),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(view, f'TCP OUTSIDE CANVAS: ({u_tip:.1f}, {tip_y:.1f}) px',
                    (18, h + 56), cv2.FONT_HERSHEY_SIMPLEX, .56, (80, 120, 255), 2, cv2.LINE_AA)

    lines = [
        f'TCP reprojection gap: {abs(gap_tcp_mm):.2f} mm ({gap_tcp_mm:+.2f} signed)',
        "GREEN book-right / RED TCP | " + (f"RGB refined {edge_refinement['source']} {edge_refinement['tip_offset_px']:+.2f}px at TCP" if edge_refinement['accepted'] else "tracking fallback: " + edge_refinement['reason']),
        f'TCP y={tip_y:.1f} px | fixed conversion depth: {DISTANCE_CONVERSION_DEPTH_MM:.0f} mm | fx={fx:.1f} px',
        'TCP dot = TCP origin unless TCP_TIP_OFFSET_TCP_MM is set',
    ]
    overlay = view.copy()
    cv2.rectangle(overlay, (8, 8), (min(w - 8, 1120), 134), (20, 20, 20), -1)
    cv2.addWeighted(overlay, .72, view, .28, 0, view)
    for i, line in enumerate(lines):
        cv2.putText(view, line, (18, 32 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (255, 255, 255) if i < 2 else (210, 210, 210), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), view):
        raise OSError(f'Could not save {output_path}')

    return {
        'comparison_image': str(output_path),
        'image_size_wh': [w, h],
        'extended_visualization_size_wh': [w, canvas_h],
        'current_line_x_of_y': [slope_cur, intercept_cur],
        'edge_refinement': edge_refinement,
        'raw_signed_gap_px': raw_gap_px,
        'raw_signed_gap_mm': raw_gap_mm,
        'tcp_parallel_line_x_of_y': [slope_cur, tip_parallel_intercept],
        'tcp_projection': tcp,
        'camera_fx_px': fx,
        'depth_source': 'fixed_assumption_not_realsense_measurement',
        'fixed_depth_mm': DISTANCE_CONVERSION_DEPTH_MM,
        'mean_absolute_perpendicular_distance_mm': abs(gap_tcp_mm),
        'signed_mean_perpendicular_distance_mm': gap_tcp_mm,
        'mean_absolute_perpendicular_distance_px': abs(gap_tcp_px),
        'signed_mean_perpendicular_distance_px': gap_tcp_px,
        'evaluation_y_px': tip_y,
        'num_evaluated_rows': 1,
        'tcp_tip_to_book_right_horizontal_px': float(u_tip - line_x(slope_cur, intercept_cur, tip_y)),
        'tcp_tip_to_book_right_mm_fixed_depth': float((u_tip - line_x(slope_cur, intercept_cur, tip_y)) * DISTANCE_CONVERSION_DEPTH_MM / fx),
        'coordinate_frame': 'arm_mounted_camera_display_pixels',
        'measurement_type': 'tcp_reprojection_to_tracked_book_parallel_gap',
        'note': 'Primary metric is the perpendicular distance from the reprojected TCP point to the tracked book-right line. The red dashed line is parallel to the green line and passes through the TCP point.'
    }


def _save_corrected_sample(frame, mask, status, fit, cfg, shot_dir, directory, depth_info=None):
    if status != 'TRACKING' or fit is None or not fit.get('valid',False):
        raise RuntimeError(f'Reference sample REJECTED: tracking status={status}')
    frame_display=_display_image(frame,cfg)
    right=_right_edge_display(fit,cfg,frame.shape[1],frame.shape[0])
    root=_calibration_root(shot_dir)
    root.mkdir(parents=True,exist_ok=True)
    baseline_file=root/'reference_rgb.png'
    record_file=root/'reference.json'
    if record_file.exists() and baseline_file.exists():
        record=json.loads(record_file.read_text(encoding='utf-8'))
        if record['image_size_wh'] != [frame.shape[1],frame.shape[0]]:
            raise RuntimeError('Calibration reference resolution changed')
        if record.get('coordinate_frame')!='arm_mounted_camera_display_pixels':
            raise RuntimeError('Old reference coordinate frame incompatible; archive it first')
        # This is an experiment: reject samples whose depth is very different.
        base_depth=record.get('reference_depth_mm')
        new_depth=None if depth_info is None else depth_info.get('center_mm')
        if base_depth is not None and new_depth is not None and abs(base_depth-new_depth)>40:
            raise RuntimeError(f'Sample depth differs from reference by {abs(base_depth-new_depth):.1f} mm (>40 mm)')
    elif not record_file.exists() and not baseline_file.exists():
        if not cv2.imwrite(str(baseline_file),frame_display):
            raise OSError('Cannot save calibration baseline RGB')
        record={'schema_version':2,'image_size_wh':[frame.shape[1],frame.shape[0]],
                'accepted_samples':0,'samples':[],'mean_line_x_of_y':None,
                'reference_depth_mm':None if depth_info is None else depth_info.get('center_mm'),
                'coordinate_frame':'arm_mounted_camera_display_pixels'}
    else:
        raise RuntimeError('Calibration state incomplete: reference PNG/JSON mismatch')
    params=_line_params(right,frame.shape[0])
    sample={'shot_dir':str(shot_dir),'line_x_of_y':params,
            'right_edge_points_display_camera':np.asarray(right).tolist(),
            'depth_plane':depth_info,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S')}
    record['samples'].append(sample)
    arr=np.asarray([entry['line_x_of_y'] for entry in record['samples']],np.float64)
    # Mean after rejecting strong outliers once 3+ samples have been observed.
    if len(arr)>=3:
        med=np.median(arr,axis=0)
        residual=np.abs(arr[:,1]-med[1])
        good=residual <= max(8.0,3.0*1.4826*np.median(residual))
        mean=arr[good].mean(axis=0)
        record['inlier_samples']=int(good.sum())
    else:
        mean=arr.mean(axis=0)
        record['inlier_samples']=len(arr)
    record['mean_line_x_of_y']=[float(z) for z in mean]
    record['accepted_samples']=len(record['samples'])
    record_file.write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    vis=frame_display.copy()
    h=vis.shape[0]
    ym=(h-1)/2
    reference_edge=np.array([[mean[0]*(y-ym)+mean[1],y] for y in (0,h-1)],np.float64)
    _plot_line(vis,reference_edge,(255,0,255),2)
    cv2.putText(vis,f'CAMERA-PIXEL REFERENCE: N={len(record["samples"])}',
                (12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2,cv2.LINE_AA)
    cv2.imwrite(str(root/'mean_right_edge.png'),vis)
    cv2.imwrite(str(directory/'102_calibration_mean.png'),vis)
    return {'accepted_samples':len(record['samples']),'inlier_samples':record['inlier_samples'],
            'reference_json':str(record_file), 'mean_reference_image':str(root/'mean_right_edge.png'),
            'note':'Reference is camera-relative, not observed tool tip. Keep camera mounting/approach constant.'}


class _StaticMaskPreview:
    def __init__(self, mask):
        self.mask = mask
        self.status = 'TRACKING'
        self.target = np.empty((0, 2), np.float32)
        self.background = np.empty((0, 2), np.float32)
        self.target_inliers = 0
        self.background_inliers = 0
        self.predicted_frames = 0


class ReachingBookTracker:
    def __init__(self, shot_dir, reference_rgb=None, sam_mask=None, config=None):
        self.shot_dir = Path(shot_dir)
        self.directory = self.shot_dir / 'tracking'
        self.cfg = config or TrackerConfig()
        self._stop = threading.Event()
        self._stop_requested_monotonic_ns = None
        self._ready = threading.Event()
        self._thread = None
        self._error = None
        self._state = 'NOT_STARTED'
        self._images = []
        self._stats = {}
        self._source = {}
        self._snapshot_lock = threading.Lock()
        self._latest = None
        self._capture_before_manual = threading.Event()
        self._capture_ack = threading.Event()
        self._measure_request = threading.Event()
        self._measure_ack = threading.Event()
        self._measure_lock = threading.Lock()
        self._measure_result = None
        self._measure_requested_ns = None
        self._measure_index = 0
        self._calibrate_on_stop = False
        self._rgb_override = reference_rgb
        self._mask_override = sam_mask
        if (reference_rgb is None) != (sam_mask is None):
            raise ValueError('reference_rgb and sam_mask must be specified together')

    def start(self, timeout=15):
        self.directory.mkdir(parents=True, exist_ok=True)
        if self._thread is not None:
            raise RuntimeError('Tracker already started')
        self._thread = threading.Thread(target=self._run, daemon=True, name='BookTracking')
        self._thread.start()
        if not self._ready.wait(timeout):
            self.stop()
            raise RuntimeError('RealSense tracking startup timed out')
        if self._error is not None:
            raise RuntimeError(self._error)
        return self

    def stop(self, timeout=8):
        self._stop_requested_monotonic_ns = time.monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                print('[TRACK WARNING] Tracking worker did not close within timeout')
        return dict(self._stats)

    def measure(self, timeout=10):
        """Acquire fresh aligned pairs in the existing tracking thread; keep flow alive."""
        with self._measure_lock:
            if self._thread is None or not self._thread.is_alive() or self._stop.is_set():
                raise RuntimeError('Tracker is not running')
            if self._error is not None:
                raise RuntimeError(self._error)
            self._measure_result = None
            self._measure_ack.clear()
            self._measure_requested_ns = time.monotonic_ns()
            self._measure_request.set()
            if not self._measure_ack.wait(timeout):
                raise RuntimeError('Live tracking measurement timed out')
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._measure_result is None:
                raise RuntimeError('Live tracking measurement unavailable')
            return dict(self._measure_result)

    def mark_reaching_complete(self, timeout=5):
        """Snapshot while stream continues during manual correction."""
        self._capture_ack.clear()
        self._capture_before_manual.set()
        if not self._capture_ack.wait(timeout):
            raise RuntimeError('Timed out recording reaching-complete frame')
        return self.directory / '98_before_manual.png'

    def stop_and_save_calibration(self, timeout=8):
        """Stop stream after user confirms manual alignment; record corrected right edge."""
        self._calibrate_on_stop = True
        return self.stop(timeout=timeout)

    def _write(self, name, img, *, info=None, title=None, depth_info=None):
        target = self.directory / name
        if self.cfg.save_flip_code is not None:
            img = cv2.flip(img, self.cfg.save_flip_code)
        # Render status after the saved-image flip, not before.
        if info is not None:
            img = _draw_info_box(img, info, title or name, depth_info)
        if not cv2.imwrite(str(target), img):
            raise RuntimeError(f'Failed saving tracking image: {target}')
        self._images.append(str(target))

    def _run(self):
        pipe = None
        try:
            import pyrealsense2 as rs
            if self._rgb_override is not None and self._mask_override is not None:
                reference = cv2.imread(str(self._rgb_override), cv2.IMREAD_COLOR)
                mask = cv2.imread(str(self._mask_override), cv2.IMREAD_GRAYSCALE)
                if reference is None or mask is None:
                    raise RuntimeError('Missing explicit reference RGB or binary mask')
                mask = (mask > 0).astype(np.uint8) * 255
                self._source = {'selection_method': 'explicit_mask_path'}
            else:
                reference, mask, self._source = _select_target_mask(self.shot_dir)

            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.cfg.width, self.cfg.height, rs.format.bgr8, self.cfg.fps)
            cfg.enable_stream(rs.stream.depth, self.cfg.width, self.cfg.height, rs.format.z16, self.cfg.fps)
            pipe = rs.pipeline()
            profile = pipe.start(cfg)
            align = rs.align(rs.stream.color)
            depth_scale = profile.get_device().first_depth_sensor().get_depth_scale() * 1000.0  # mm
            color_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            color_fx_px = float(color_intrinsics.fx)
            tcp_projection = _project_tcp_tip_for_display(rs, color_intrinsics, self.cfg)
            print(f'[TRACK TCP] {tcp_projection}')

            # 嶋崎改良 開始：起動時のフレーム取得リトライ
            frames = None
            valid_count = 0
            error_count = 0
            deadline = time.monotonic() + 9.0

            while valid_count < 4:
                if self._stop.is_set():
                    raise RuntimeError('Tracking startup cancelled')

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('RealSense startup frame timeout')

                try:
                    raw = pipe.wait_for_frames(
                        timeout_ms=max(1, min(3000, int(remaining * 1000)))
                    )
                    candidate = align.process(raw)

                    if not candidate.get_color_frame() or not candidate.get_depth_frame():
                        raise RuntimeError('Incomplete RGB/depth pair')

                except RuntimeError as e:
                    error_count += 1
                    print(
                        f'[TRACK STARTUP RETRY] '
                        f'error={error_count}/3: {e}',
                        flush=True,
                    )
                    if error_count >= 3:
                        raise
                    continue

                frames = candidate
                valid_count += 1

            print(
                f'[TRACK STARTUP OK] '
                f'valid_frames={valid_count}, errors={error_count}',
                flush=True,
            )
            # 嶋崎改良 終了
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                raise RuntimeError('No RealSense color/depth frame')
            current = np.asanyarray(color.get_data()).copy()
            depth_mm = np.asanyarray(depth.get_data()).astype(np.float32) * depth_scale
            initial_mask, match_count = _initial_registration(reference, current, mask, self.cfg)
            flow = _DualFlow(current, initial_mask, self.cfg)
            plane_info = _fit_depth_plane(depth_mm, flow.mask)
            self._write('00_selected_sam3_mask.png', _visualize(reference, _StaticMaskPreview(mask), 'SAM3 selected mask / reference', None), info=_StaticMaskPreview(mask), title='SAM3 selected mask / reference')
            self._write('00_tracking_start.png', _visualize(current, flow, 'SAM3 selected mask START', plane_info), info=flow, title='TRACKING START', depth_info=plane_info)
            self._state = 'TRACKING'
            self._ready.set()
            started = time.monotonic()
            next_save = started + self.cfg.interval_s
            saved = 0
            last_plane_info = plane_info
            last_depth_mm = depth_mm.copy()
            last_view = _visualize(current, flow, 'REACHING START', plane_info)
            with self._snapshot_lock:
                self._latest = (current.copy(),flow.mask.copy(),flow.status,plane_info)
            while not self._stop.is_set():
                if self._measure_request.is_set():
                    self._measure_request.clear()
                    self._measure_index += 1
                    idx = self._measure_index
                    metadata = {
                        'trigger': 'tracker.measure_live',
                        'requested_monotonic_ns': self._measure_requested_ns,
                        'required_pairs': max(1, int(self.cfg.final_fresh_frames)),
                        'post_request_rgb_depth_pairs': 0,
                        'capture_error': None,
                    }
                    try:
                        for _ in range(metadata['required_pairs']):
                            fresh = align.process(pipe.wait_for_frames(timeout_ms=2000))
                            cf, df = fresh.get_color_frame(), fresh.get_depth_frame()
                            if not cf or not df:
                                raise RuntimeError('Live measurement RGB/depth pair unavailable')
                            rgb = np.asanyarray(cf.get_data()).copy()
                            depth = np.asanyarray(df.get_data()).astype(np.float32) * depth_scale
                            if rgb.shape[:2] != depth.shape:
                                raise RuntimeError('Live measurement RGB/depth resolutions do not match')
                            flow.step(rgb)
                            current = rgb
                            last_depth_mm = depth.copy()
                            last_plane_info = _fit_depth_plane(last_depth_mm, flow.mask)
                            self._state = flow.status
                            metadata['post_request_rgb_depth_pairs'] += 1
                            metadata['frame_numbers_rgb_depth'] = [int(cf.get_frame_number()), int(df.get_frame_number())]
                            metadata['final_pair_read_monotonic_ns'] = time.monotonic_ns()
                        with self._snapshot_lock:
                            self._latest = (current.copy(), flow.mask.copy(), flow.status, last_plane_info)
                        fit = _fit_target_rectangle(flow.mask, flow.status)
                        self._write(f'live_measure_{idx:02d}_rectangle.png',
                                    _rectangle_visualization(current, flow.mask, flow.status, fit, last_plane_info),
                                    info=flow, title='LIVE TRACKING MEASUREMENT', depth_info=last_plane_info)
                        measurement = _reference_comparison(
                            current, flow.mask, fit, self.cfg, self.shot_dir,
                            self.directory / f'live_measure_{idx:02d}_reference.png',
                            depth_info=last_plane_info, color_fx_px=color_fx_px,
                            final_depth_mm=last_depth_mm, tcp_projection=tcp_projection,
                        )
                        measurement['post_reaching_capture'] = metadata
                        self._images.append(measurement['comparison_image'])
                        print(f'[TRACK LIVE] mean absolute gap = {measurement["mean_absolute_perpendicular_distance_mm"]:.2f} mm')
                    except Exception as exc:
                        metadata['capture_error'] = f'{type(exc).__name__}: {exc}'
                        measurement = {'valid': False, 'error': str(exc),
                                       'post_reaching_capture': metadata}
                        print(f'[TRACK LIVE ERROR] {exc}')
                    finally:
                        self._measure_result = {'reference_measurement': measurement}
                        (self.directory / f'live_measure_{idx:02d}_reference_error_mm.json').write_text(
                            json.dumps(measurement, indent=2, ensure_ascii=False), encoding='utf-8')
                        self._measure_ack.set()
                    continue
                try:
                    frames = align.process(pipe.wait_for_frames(timeout_ms=1000))
                except RuntimeError:
                    continue
                cf = frames.get_color_frame()
                df = frames.get_depth_frame()
                if not cf:
                    continue
                current = np.asanyarray(cf.get_data()).copy()
                if not df:
                    continue  # Require synchronized RGB and depth; never reuse stale depth.
                depth_mm = np.asanyarray(df.get_data()).astype(np.float32) * depth_scale
                flow.step(current)
                last_depth_mm = depth_mm.copy()
                last_plane_info = _fit_depth_plane(depth_mm, flow.mask)
                self._state = flow.status
                last_view = _visualize(current, flow, f'REACHING {time.monotonic()-started:.2f}s', last_plane_info)
                with self._snapshot_lock:
                    self._latest = (current.copy(),flow.mask.copy(),flow.status,last_plane_info)
                if self._capture_before_manual.is_set():
                    self._capture_before_manual.clear()
                    before_fit=_fit_target_rectangle(flow.mask,flow.status)
                    self._write('98_before_manual.png',
                                _rectangle_visualization(current,flow.mask,flow.status,before_fit,last_plane_info),
                                info=flow,title='BEFORE MANUAL CORRECTION',depth_info=last_plane_info)
                    try:
                        compare=_reference_comparison(current,flow.mask,before_fit,self.cfg,self.shot_dir,
                                                      self.directory/'101_before_manual_reference.png')
                        if compare:
                            (self.directory/'101_before_manual_reference.json').write_text(
                                json.dumps(compare,indent=2,ensure_ascii=False),encoding='utf-8')
                    except Exception as err:
                        print(f'[TRACK CAL] prior reference comparison unavailable: {err}')
                    self._capture_ack.set()
                now = time.monotonic()
                if saved < self.cfg.save_intermediates and now >= next_save:
                    saved += 1
                    self._write(f'{saved:02d}_reaching.png', last_view, info=flow, title=f'REACHING {now-started:.2f}s', depth_info=last_plane_info)
                    next_save += self.cfg.interval_s
            # The integration calls stop() only AFTER reaching and gripper opening.
            # Capture NEW RGB+Depth pairs AFTER that stop signal, not the last
            # cached frame from the reaching loop. Keep the last fresh pair.
            post_stop_frames = 0
            last_pair_frame_numbers = None
            last_pair_rs_timestamps_ms = None
            last_pair_capture_monotonic_ns = None
            final_capture_error = None
            try:
                for _ in range(max(1, int(self.cfg.final_fresh_frames))):
                    fresh_frames = align.process(pipe.wait_for_frames(timeout_ms=2000))
                    fresh_color = fresh_frames.get_color_frame()
                    fresh_depth = fresh_frames.get_depth_frame()
                    if not fresh_color or not fresh_depth:
                        raise RuntimeError('Post-reaching fresh RGB/depth pair unavailable')
                    fresh_rgb = np.asanyarray(fresh_color.get_data()).copy()
                    fresh_depth_mm = np.asanyarray(fresh_depth.get_data()).astype(np.float32) * depth_scale
                    if fresh_rgb.shape[:2] != fresh_depth_mm.shape:
                        raise RuntimeError('Post-reaching RGB/depth resolutions do not match')
                    # Crucial: mask tracking and depth are from the SAME fresh pair.
                    flow.step(fresh_rgb)
                    current = fresh_rgb
                    last_depth_mm = fresh_depth_mm.copy()
                    last_plane_info = _fit_depth_plane(last_depth_mm, flow.mask)
                    self._state = flow.status
                    post_stop_frames += 1
                    last_pair_capture_monotonic_ns = time.monotonic_ns()
                    last_pair_frame_numbers = [int(fresh_color.get_frame_number()),
                                               int(fresh_depth.get_frame_number())]
                    last_pair_rs_timestamps_ms = [float(fresh_color.get_timestamp()),
                                                   float(fresh_depth.get_timestamp())]
                last_view = _visualize(current, flow, 'POST REACHING FINAL', last_plane_info)
                print(f'[TRACK FINAL] acquired {post_stop_frames} NEW RGB/depth pairs after reaching completion; '
                      f'frames={last_pair_frame_numbers}')
            except Exception as exc:
                final_capture_error = f'{type(exc).__name__}: {exc}'
                print(f'[TRACK FINAL ERROR] Fresh post-reaching capture failed: {final_capture_error}')
                # Do not silently use stale pre-stop RGB/depth for measurement.
                last_depth_mm = None
                last_view = _visualize(current, flow, 'POST REACHING CAPTURE FAILED', last_plane_info)
            final_capture_metadata = {
                'trigger': 'tracker.stop_after_reaching_and_gripper_open',
                'post_stop_rgb_depth_pairs': post_stop_frames,
                'required_pairs': int(self.cfg.final_fresh_frames),
                'stop_requested_monotonic_ns': self._stop_requested_monotonic_ns,
                'final_pair_read_monotonic_ns': last_pair_capture_monotonic_ns,
                'frame_numbers_rgb_depth': last_pair_frame_numbers,
                'realsense_timestamps_rgb_depth_ms': last_pair_rs_timestamps_ms,
                'capture_error': final_capture_error,
                'depth_source': 'aligned_raw_depth_from_post_reaching_pair',
            }
            (self.directory / 'post_reaching_capture.json').write_text(
                json.dumps(final_capture_metadata, indent=2, ensure_ascii=False), encoding='utf-8')
            self._write('99_before_input.png', last_view, info=flow, title='POST REACHING / BEFORE INPUT', depth_info=last_plane_info)
            fit = _fit_target_rectangle(flow.mask, flow.status)
            self._write('100_final_rectangle_fit.png', _rectangle_visualization(current, flow.mask, flow.status, fit, last_plane_info), info=flow, title='FINAL RECTANGLE FIT', depth_info=last_plane_info)
            fit_summary = {
                'status': flow.status,
                'coordinate_frame': 'unflipped_camera_rgb',
                'saved_image_flip_code': self.cfg.save_flip_code,
                'rectangle': fit,
                'depth_plane': last_plane_info,
                'note': ('Invalid for position correction if tracking LOST or PREDICTED. '
                         'Robust average-edge fit to the predicted/warped SAM3 mask.'),
            }
            (self.directory / 'final_rectangle_fit.json').write_text(json.dumps(fit_summary, indent=2, ensure_ascii=False), encoding='utf-8')
            # Non-calibration measurement: never modify the existing reference.json.
            try:
                if final_capture_error is not None or post_stop_frames < max(1, int(self.cfg.final_fresh_frames)):
                    raise RuntimeError('Fresh post-reaching RGB/depth capture incomplete; measurement cancelled')
                measurement = _reference_comparison(
                    current, flow.mask, fit, self.cfg, self.shot_dir,
                    self.directory / '101_final_reference_error_mm.png',
                    depth_info=last_plane_info, color_fx_px=color_fx_px,
                    final_depth_mm=last_depth_mm, tcp_projection=tcp_projection,
                )
                measurement['post_reaching_capture'] = final_capture_metadata
                self._measurement = measurement
                (self.directory / 'reference_error_mm.json').write_text(
                    json.dumps(measurement, indent=2, ensure_ascii=False), encoding='utf-8')
                self._images.append(measurement['comparison_image'])
                print(f'[TRACK MEASURE] mean absolute gap = {measurement["mean_absolute_perpendicular_distance_mm"]:.2f} mm')
            except Exception as err:
                self._measurement = {'valid':False, 'error':str(err),
                                     'post_reaching_capture':final_capture_metadata}
                (self.directory / 'reference_error_mm.json').write_text(
                    json.dumps(self._measurement, indent=2, ensure_ascii=False), encoding='utf-8')
                print(f'[TRACK MEASURE] unavailable: {err}')

            if self._calibrate_on_stop:
                try:
                    calibration = _save_corrected_sample(current,flow.mask,flow.status,fit,self.cfg,
                                                         self.shot_dir,self.directory,last_plane_info)
                    self._stats_calibration = calibration
                    self._write('103_after_manual_correction.png',
                                _rectangle_visualization(current,flow.mask,flow.status,fit,last_plane_info),
                                info=flow,title='AFTER MANUAL CORRECTION',depth_info=last_plane_info)
                    try:
                        compare=_reference_comparison(current,flow.mask,fit,self.cfg,self.shot_dir,
                                                      self.directory/'104_after_manual_reference.png')
                        calibration['current_vs_reference'] = compare
                    except Exception as err:
                        print(f'[TRACK CAL] after-correction comparison unavailable: {err}')
                except Exception as err:
                    self._stats_calibration={'accepted':False,'error':str(err)}
                    print(f'[TRACK CAL] sample NOT accepted: {err}')
            else:
                self._stats_calibration={'accepted':False,'reason':'no manual-correction confirmation'}
            self._stats = {
                'status': self._state,
                'initial_matches': match_count,
                'target_inliers': flow.target_inliers,
                'background_inliers': flow.background_inliers,
                'duration_s': round(time.monotonic()-started, 3),
                'saved_images': self._images,
                'depth_plane': last_plane_info,
                'post_reaching_capture': final_capture_metadata,
                'reference_measurement': self._measurement,
                'tcp_projection': tcp_projection,
                'manual_calibration': self._stats_calibration,
            }
        except Exception as exc:
            self._error = f'{type(exc).__name__}: {exc}'
            self._state = 'ERROR'
            print('[TRACK ERROR]', self._error)
            traceback.print_exc()
        finally:
            self._ready.set()
            if pipe is not None:
                try:
                    pipe.stop()
                except Exception:
                    pass
            self.directory.mkdir(parents=True, exist_ok=True)
            self._stats.update(status=self._state, error=self._error, selection=self._source)
            self._measure_ack.set()
            (self.directory / 'tracking_summary.json').write_text(json.dumps(self._stats, ensure_ascii=False, indent=2), encoding='utf-8')


def find_sam_tracking_inputs(shot_dir):
    folder = Path(shot_dir)
    _select_target_mask(folder)
    return folder / 'after_init_rgb.png', folder / 'sam3_service_masks.npz'
