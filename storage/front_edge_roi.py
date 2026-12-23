"""Optional, saved RGB-D Bookend-front-edge ROI geometry.

The ordinary list ROI remains the exact legacy representation.  A SlantedROI
is also a list containing its enclosing half-open bbox, so existing row loops
can use it while consumers that create pixels use its exact mask.
"""
from __future__ import annotations

import cv2
import numpy as np


class SlantedROI(list):
    def __init__(self, bbox, row_left, row_right, image_shape):
        super().__init__(int(v) for v in bbox)
        self.row_left = np.asarray(row_left, dtype=np.int32)
        self.row_right = np.asarray(row_right, dtype=np.int32)
        self.image_shape = tuple(image_shape)

    def mask(self):
        mask = np.zeros(self.image_shape, dtype=bool)
        for y in range(self[1], self[3]):
            mask[y, self.row_left[y]:self.row_right[y]] = True
        return mask


def roi_mask(roi, shape):
    mask = np.zeros(shape, dtype=bool)
    if roi is None:
        return mask
    if isinstance(roi, SlantedROI):
        return roi.mask()
    x1, y1, x2, y2 = roi
    mask[y1:y2, x1:x2] = True
    return mask


def row_interval(roi, y):
    if isinstance(roi, SlantedROI):
        return int(roi.row_left[y]), int(roi.row_right[y])
    return int(roi[0]), int(roi[2])


def _side_points(component, side, forbidden):
    height, width = component.shape
    rows = np.flatnonzero(component.any(axis=1))
    points = []
    for y in rows:
        xs = np.flatnonzero(component[y])
        x = int(xs[0] if side == 'left' else xs[-1])
        if x in (0, width - 1) or forbidden[y, x]:
            continue
        points.append((x, int(y)))
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def estimate_front_edge(mask, depth_u16, depth_scale, spine_masks):
    """Choose the nearer supported *contour side*, never a mask principal axis."""
    binary = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    info = {'status': 'fallback', 'reason': None, 'candidates': []}
    if count < 2:
        return None, {**info, 'reason': 'empty_bookend_mask'}
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == label
    ys = np.flatnonzero(component.any(axis=1))
    if len(ys) < 30:
        return None, {**info, 'reason': 'insufficient_visible_height'}
    forbidden = np.any(spine_masks, axis=0) if len(spine_masks) else np.zeros_like(component)
    forbidden = cv2.dilate(forbidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    depth = np.asarray(depth_u16)
    if depth.shape != component.shape:
        return None, {**info, 'reason': 'depth_shape_mismatch'}
    candidates = []
    for side in ('left', 'right'):
        points = _side_points(component, side, forbidden)
        record = {'contour_side': side, 'contour_points_xy': points.astype(int).tolist(),
                  'point_count': int(len(points))}
        if len(points) < max(20, int(.35 * len(ys))) or np.ptp(points[:, 1]) < .4 * np.ptp(ys):
            record.update(status='rejected', reason='insufficient_contour_support')
            info['candidates'].append(record)
            continue
        # Fit the central visible run; endpoints and image clipping are less stable.
        lo, hi = np.percentile(points[:, 1], [12, 88])
        fit_points = points[(points[:, 1] >= lo) & (points[:, 1] <= hi)]
        vx, vy, x0, y0 = cv2.fitLine(fit_points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        if abs(float(vy)) < 1e-6:
            record.update(status='rejected', reason='near_horizontal_edge')
            info['candidates'].append(record)
            continue
        slope = float(vx / vy)
        intercept = float(x0 - slope * y0)
        residuals = np.abs(fit_points[:, 0] - slope * fit_points[:, 1] - intercept)
        width = float(np.median([np.count_nonzero(component[y]) for y in ys]))
        record.update(slope_dx_dy=slope, intercept_x=intercept,
                      angle_from_vertical_deg=float(np.degrees(np.arctan(slope))),
                      fit_points_xy=fit_points.astype(int).tolist(),
                      median_abs_residual_px=float(np.median(residuals)),
                      p95_abs_residual_px=float(np.percentile(residuals, 95)))
        if (abs(record['angle_from_vertical_deg']) > 60 or
                record['median_abs_residual_px'] > max(3., .06 * width) or
                record['p95_abs_residual_px'] > max(8., .18 * width)):
            record.update(status='rejected', reason='unstable_edge_fit')
            info['candidates'].append(record)
            continue
        # Sample *inside* the Bookend, away from mixed-depth silhouette pixels.
        samples = []
        valid_rows = 0
        for x, y in fit_points.astype(int):
            interior = range(x + 2, x + 9) if side == 'left' else range(x - 8, x - 1)
            values = [int(depth[y, xx]) for xx in interior
                      if 0 <= xx < component.shape[1] and component[y, xx]
                      and not forbidden[y, xx] and depth[y, xx] > 0]
            if values:
                valid_rows += 1
                samples.append(float(np.median(values)) * depth_scale)
        record.update(depth_valid_row_count=valid_rows,
                      depth_valid_fraction=valid_rows / max(1, len(fit_points)),
                      depth_median_m=float(np.median(samples)) if samples else None,
                      depth_mad_m=float(np.median(np.abs(np.asarray(samples)-np.median(samples)))) if samples else None)
        if valid_rows < 20 or record['depth_valid_fraction'] < .5:
            record.update(status='rejected', reason='insufficient_valid_depth')
        else:
            record.update(status='candidate', reason=None)
            candidates.append(record)
        info['candidates'].append(record)
    if len(candidates) != 2:
        return None, {**info, 'reason': 'front_back_not_distinguishable_insufficient_edges_or_depth'}
    ordered = sorted(candidates, key=lambda item: item['depth_median_m'])
    separation = ordered[1]['depth_median_m'] - ordered[0]['depth_median_m']
    info['depth_separation_m'] = float(separation)
    if separation < max(.008, 3 * max(item['depth_mad_m'] for item in ordered)):
        return None, {**info, 'reason': 'front_back_depth_ambiguous'}
    selected = ordered[0]
    selected['status'] = 'selected_front_edge'
    return selected, {**info, 'status': 'selected', 'reason': None,
                      'selected_contour_side': selected['contour_side']}


def estimate_front_edge_v2(mask, depth_u16, depth_scale, spine_masks, bookend_side):
    """Fit both visible silhouettes; use metric depth or panel geometry to name the front edge.

    A spine mask can overlap a correctly segmented bookend.  It is therefore
    recorded as occlusion evidence, rather than deleting its contour points.
    The side-specific outer silhouette is a shape-only fallback when depth is
    absent, never an angle copied from the opposite bookend.
    """
    binary = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    info = {'status': 'fallback', 'reason': None, 'method': 'contour_depth_geometry_v2',
            'bookend_side': bookend_side, 'candidates': []}
    if count < 2:
        return None, {**info, 'reason': 'empty_bookend_mask'}
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == label
    ys = np.flatnonzero(component.any(axis=1))
    if len(ys) < 40:
        return None, {**info, 'reason': 'insufficient_visible_height'}
    if np.asarray(depth_u16).shape != component.shape:
        return None, {**info, 'reason': 'depth_shape_mismatch'}
    forbidden = np.any(spine_masks, axis=0) if len(spine_masks) else np.zeros_like(component)
    forbidden = cv2.dilate(forbidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    depth = np.asarray(depth_u16)
    candidates = {}
    for side in ('left', 'right'):
        points = _side_points(component, side, np.zeros_like(component))
        record = {'contour_side': side, 'contour_points_xy': points.astype(int).tolist(),
                  'point_count': int(len(points))}
        info['candidates'].append(record)
        if len(points) < max(40, .65 * len(ys)) or np.ptp(points[:, 1]) < .65 * np.ptp(ys):
            record.update(status='rejected', reason='insufficient_contour_support')
            continue
        lo, hi = np.percentile(points[:, 1], [12, 88])
        fit_points = points[(points[:, 1] >= lo) & (points[:, 1] <= hi)]
        vx, vy, x0, y0 = cv2.fitLine(fit_points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        if abs(float(vy)) < 1e-6:
            record.update(status='rejected', reason='near_horizontal_edge')
            continue
        slope = float(vx / vy)
        intercept = float(x0 - slope * y0)
        residuals = np.abs(fit_points[:, 0] - slope * fit_points[:, 1] - intercept)
        width = float(np.median([np.count_nonzero(component[y]) for y in ys]))
        record.update(slope_dx_dy=slope, intercept_x=intercept,
                      angle_from_vertical_deg=float(np.degrees(np.arctan(slope))),
                      fit_points_xy=fit_points.astype(int).tolist(),
                      median_abs_residual_px=float(np.median(residuals)),
                      p95_abs_residual_px=float(np.percentile(residuals, 95)),
                      row_coverage=float(len(points) / len(ys)),
                      spine_overlap_fraction=float(forbidden[points[:, 1].astype(int), points[:, 0].astype(int)].mean()))
        if (abs(record['angle_from_vertical_deg']) > 60 or
                record['median_abs_residual_px'] > max(3., .06 * width) or
                record['p95_abs_residual_px'] > max(8., .18 * width)):
            record.update(status='rejected', reason='unstable_edge_fit')
            continue
        samples = []
        valid_rows = 0
        for x, y in fit_points.astype(int):
            interior = range(x + 2, x + 9) if side == 'left' else range(x - 8, x - 1)
            values = [float(depth[y, xx]) * depth_scale for xx in interior
                      if 0 <= xx < component.shape[1] and component[y, xx]
                      and .15 < float(depth[y, xx]) * depth_scale < 2.]
            if values:
                valid_rows += 1
                samples.append(float(np.median(values)))
        record.update(depth_valid_row_count=valid_rows,
                      depth_valid_fraction=valid_rows / max(1, len(fit_points)),
                      depth_median_m=float(np.median(samples)) if samples else None,
                      depth_mad_m=float(np.median(np.abs(np.asarray(samples)-np.median(samples)))) if samples else None)
        record.update(status='candidate', reason=None)
        candidates[side] = record
    outer = bookend_side
    inner = 'right' if outer == 'left' else 'left'
    if outer not in candidates and inner not in candidates:
        return None, {**info, 'reason': 'no_stable_vertical_contour'}
    selected = None
    decision = None
    if all(side in candidates and candidates[side]['depth_valid_row_count'] >= 20 and
           candidates[side]['depth_valid_fraction'] >= .5 for side in ('left', 'right')):
        a, b = candidates['left'], candidates['right']
        separation = abs(a['depth_median_m'] - b['depth_median_m'])
        threshold = max(.008, 3 * max(a['depth_mad_m'], b['depth_mad_m']))
        info.update(depth_separation_m=float(separation), depth_decision_threshold_m=float(threshold))
        if separation >= threshold:
            selected = min((a, b), key=lambda item: item['depth_median_m'])
            decision = 'nearer_valid_depth'
    if selected is None and outer in candidates:
        candidate = candidates[outer]
        opposite = candidates.get(inner)
        # The two end panels recede inward from their outside silhouette in
        # this camera layout.  Require a long, exceptionally straight outer
        # contour and a substantial visible panel width before using shape.
        outer_x = np.median(np.asarray(candidate['fit_points_xy'])[:, 0])
        inner_x = np.median(np.asarray(opposite['fit_points_xy'])[:, 0]) if opposite else None
        panel_width = abs(inner_x - outer_x) if inner_x is not None else width
        image_half_ok = (outer_x < component.shape[1] / 2 if outer == 'left'
                         else outer_x > component.shape[1] / 2)
        shape_ok = (candidate['row_coverage'] >= .8 and
                    candidate['median_abs_residual_px'] <= 1.5 and
                    candidate['p95_abs_residual_px'] <= 3.0 and
                    panel_width >= 25 and image_half_ok)
        # A reliable depth ordering that contradicts the outside silhouette
        # must not be overridden by the shape-only route.
        info.update(outer_panel_width_px=float(panel_width), outer_shape_qualified=bool(shape_ok))
        if shape_ok:
            selected = candidate
            decision = 'outer_contour_geometry_depth_unavailable_or_ambiguous'
    if selected is None:
        return None, {**info, 'reason': 'front_edge_not_distinguishable'}
    selected['status'] = 'selected_front_edge'
    info.update(status='selected', reason=None, selected_contour_side=selected['contour_side'],
                selection_method=decision)
    return selected, info


def build_slanted_roi(old_roi, details, ends, spine_masks, depth_u16, depth_scale,
                      mode='front_edge_parallel'):
    """Keep original anchors and Y bounds; change only each supported X direction."""
    if old_roi is None:
        return old_roi, details
    shape = tuple(depth_u16.shape)
    y1, y2 = int(old_roi[1]), int(old_roi[3])
    side_info = {}
    slopes = {}
    anchors = {}
    for side, end in (('left', ends[0]), ('right', ends[1])):
        boundary = details.get(f'{side}_book_end_boundary', {})
        anchor = boundary.get('selected_point')
        if end is None:
            side_info[side] = {'status': 'fallback', 'reason': 'bookend_missing_image_edge'}
        elif boundary.get('fallback_used') or anchor is None:
            side_info[side] = {'status': 'fallback', 'reason': 'reference_point_image_edge_fallback'}
        else:
            estimator = estimate_front_edge_v2 if mode == 'front_edge_parallel_v2' else estimate_front_edge
            params = (side,) if mode == 'front_edge_parallel_v2' else ()
            chosen, evidence = estimator(ends[2][int(end['index'])], depth_u16,
                                         depth_scale, spine_masks, *params)
            side_info[side] = evidence
            if chosen is not None:
                slopes[side] = float(chosen['slope_dx_dy'])
                anchors[side] = [int(v) for v in anchor]
    rows = np.arange(shape[0], dtype=np.float64)
    left = np.full(shape[0], old_roi[0], dtype=np.int32)
    right = np.full(shape[0], old_roi[2], dtype=np.int32)
    for side, array in (('left', left), ('right', right)):
        if side in slopes:
            xp, yp = anchors[side]
            array[y1:y2] = np.ceil(xp + slopes[side] * (rows[y1:y2] - yp)).astype(np.int32)
            array[y1:y2] = np.clip(array[y1:y2], 0, shape[1])
    if np.any(right[y1:y2] <= left[y1:y2]):
        # Retain an independently valid opposite side whenever one fallback
        # restores a nonempty ROI.  If neither does, preserve the old rectangle.
        choices = []
        for side in slopes:
            trial_left, trial_right = left.copy(), right.copy()
            (trial_left if side == 'left' else trial_right)[y1:y2] = old_roi[0 if side == 'left' else 2]
            if np.all(trial_right[y1:y2] > trial_left[y1:y2]):
                displacement = int(np.abs((left if side == 'left' else right)[y1:y2] -
                                          old_roi[0 if side == 'left' else 2]).sum())
                choices.append((displacement, side, trial_left, trial_right))
        if choices:
            _, rejected_side, left, right = max(choices, key=lambda item: item[0])
            rejected = [rejected_side]
        else:
            left[y1:y2] = old_roi[0]
            right[y1:y2] = old_roi[2]
            rejected = list(slopes)
        for side in rejected:
            side_info[side]['status'] = 'fallback'
            side_info[side]['reason'] = 'roi_boundaries_cross_or_empty'
            for candidate in side_info[side].get('candidates', []):
                if candidate.get('status') == 'selected_front_edge':
                    candidate['status'] = 'rejected_after_roi_validation'
    bbox = [int(left[y1:y2].min()), y1, int(right[y1:y2].max()), y2]
    result = SlantedROI(bbox, left, right, shape)
    details = dict(details)
    details.update(roi_boundary_mode=mode,
                   legacy_vertical_roi_xyxy=list(old_roi),final_roi_xyxy=bbox,
                   roi_row_left_x=left[y1:y2].tolist(), roi_row_right_x_exclusive=right[y1:y2].tolist(),
                   roi_row_y_start=y1, roi_enclosing_bbox_xyxy=bbox,
                   front_edge_estimation=side_info,
                   roi_mask_area_px=int(result.mask().sum()))
    return result, details
