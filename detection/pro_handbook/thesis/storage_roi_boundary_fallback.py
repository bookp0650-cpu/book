"""Validation-only, per-side recovery of an undetermined Bookend vertex.

The existing vertex/adjacency/10% tests are called exactly once by the old
ROI function. Only its vertex-failure return is recovered. Normal recognition
does not import or enable this module; explicit validation scope is required.
"""
from contextlib import contextmanager
from copy import deepcopy

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as original


def create_roi(spine_masks, book_end_masks, left_book_end, right_book_end,
               image_shape, *, excluded=()):
    roi, error, details = original.create_roi(
        spine_masks, book_end_masks, left_book_end, right_book_end,
        image_shape, excluded=excluded)
    # Preserve normal success, single missing Bookend policy, both missing
    # Bookends policy, reversed ROI, and vertical failures byte-for-byte.
    if error != 'UNDETERMINED:bookend_vertex':
        return roi, error, details
    details = deepcopy(details)
    failed, image_sides, bounds = [], [], []
    width = int(image_shape[1])
    for side, end in (('left',left_book_end), ('right',right_book_end)):
        edge = 0 if side == 'left' else width
        if end is None:
            x = details[side+'_image_boundary']['selected_x']
            image_sides.append(side)
        else:
            d = details[side+'_book_end_boundary']
            x = d.get('selected_x') if d.get('status') == 'DETERMINED' else None
            if x is None:
                x = edge
                failed.append(side)
                image_sides.append(side)
                d.update(fallback_used=True, fallback_selected_x=x,
                         fallback_reason=d.get('reason'),
                         effective_boundary_source='image_edge_after_vertex_failure')
        bounds.append(int(x))
    status = 'BOTH_SIDES_FALLBACK' if len(image_sides) == 2 else failed[0].upper()+'_SIDE_FALLBACK'
    details.update(fallback_used=True, fallback_status=status,
                   fallback_failed_vertex_sides=failed, image_edge_sides=image_sides,
                   requires_manual_review=True, pre_fallback_roi=roi,
                   pre_fallback_error=error, x_left=bounds[0], x_right=bounds[1],
                   horizontal_roi_x=bounds,
                   left_book_end_x_boundary=bounds[0] if left_book_end else None,
                   right_book_end_x_boundary=bounds[1] if right_book_end else None)
    if bounds[1] <= bounds[0]:
        return None, 'UNDETERMINED:reversed_roi', details
    # Exact same Y algorithm, Tukey thresholds and half-open convention.
    return original._vertical_roi(spine_masks, *bounds, image_shape, details)


@contextmanager
def validation_roi_mode(excluded=()):
    before = recognition.create_roi
    def wrapper(*args, **kwargs):
        return create_roi(*args, **kwargs, excluded=excluded)
    recognition.create_roi = wrapper
    try:
        yield
    finally:
        recognition.create_roi = before
