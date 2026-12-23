"""Isolated saved-mask ROI experiment; no hardware or normal-default changes."""
from __future__ import annotations

from contextlib import contextmanager
import cv2
import numpy as np

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis.storage_roi_spine_contact import _vertical_roi

POLYGON_EPSILON_RATIO = 0.01
ENDPOINT_Y_TOLERANCE_RATIO = 0.10


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8), connectivity=8)
    if count < 2:
        raise ValueError("empty_mask")
    chosen = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == chosen, {"component_count": count - 1, "largest_area_px": int(stats[chosen, cv2.CC_STAT_AREA]),
                              "discarded_area_px": int(stats[1:, cv2.CC_STAT_AREA].sum() - stats[chosen, cv2.CC_STAT_AREA])}


def extract_vertices(mask):
    stable, info = largest_component(mask)
    contours, _ = cv2.findContours(stable.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    epsilon = POLYGON_EPSILON_RATIO * perimeter
    points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    return points, stable, {**info, "method": "external_contour_approxPolyDP", "perimeter_px": perimeter,
                            "epsilon_ratio": POLYGON_EPSILON_RATIO, "epsilon_px": epsilon,
                            "vertex_count": len(points), "points_xy": points.tolist(),
                            "uses_convex_hull": False, "uses_band_median_corners": False}


def adjacent_spine(spines, end_mask, side, excluded):
    """Same bbox/geometric adjacency gates as contact experiment, no contact gate."""
    records = []
    for index, mask in enumerate(spines):
        if index in excluded:
            continue
        stable, component = largest_component(mask)
        bbox = recognition.bbox_xyxy_from_mask(stable)
        x1, y1, x2, y2 = bbox
        records.append({"index": index, "bbox_xyxy": bbox, "height_px": y2-y1,
                        "width_px": x2-x1, "area_px": int(stable.sum()), "component": component})
    if not records:
        return None, {"reason": "no_nonheld_spines", "all_spines": []}
    eb = recognition.bbox_xyxy_from_mask(end_mask)
    mh = float(np.median([r["height_px"] for r in records]))
    ma = float(np.median([r["area_px"] for r in records]))
    mw = float(np.median([r["width_px"] for r in records]))
    valid = []
    for r in records:
        x1,y1,x2,y2 = r["bbox_xyxy"]
        overlap = max(0, min(y2,eb[3])-max(y1,eb[1])) / max(1,min(y2-y1,eb[3]-eb[1]))
        inner = (x1+x2-1)/2 >= eb[0] if side == "left" else (x1+x2-1)/2 < eb[2]
        reasons = []
        if not inner: reasons.append("not_on_book_side")
        if overlap < .5: reasons.append("vertical_overlap_below_0.5")
        if r["height_px"] < .5*mh: reasons.append("height_below_half_median")
        if r["area_px"] < .25*ma: reasons.append("area_below_quarter_median")
        r.update(vertical_overlap_ratio=overlap, rejection_reasons=reasons)
        if not reasons: valid.append(r)
    info = {"all_spines": records, "excluded_held_indices": sorted(excluded),
            "mask_bbox_source": "largest_component", "contact_distance_gate_used": False}
    if not valid:
        return None, {**info,"reason":"no_geometrically_valid_adjacent_spine"}
    edge = lambda r: r["bbox_xyxy"][0 if side == "left" else 2]
    extreme = (min if side == "left" else max)(edge(r) for r in valid)
    tolerance = max(2.,.05*mw)
    front = [r for r in valid if abs(edge(r)-extreme) <= tolerance]
    info.update(front_candidate_indices=[r["index"] for r in front], edge_tolerance_px=tolerance,
                adjacency_extreme_x=extreme, median_height_px=mh, median_area_px=ma)
    if len(front) != 1:
        return None, {**info,"reason":"multiple_adjacent_spines_UNDETERMINED"}
    chosen=front[0]
    return chosen, {**info,"reason":"unique_geometric_front_spine","selected_spine":chosen}


def select_bookend_vertex(end_mask, spine_masks, *, side, excluded=()):
    points, stable, extraction = extract_vertices(end_mask)
    details = {"side":side,"extraction":extraction,"status":"UNDETERMINED",
               "reference_point_source":"bookend_polygon_vertex", "contact_distance_gate_used":False}
    spine, adjacency = adjacent_spine(spine_masks, stable, side, set(excluded))
    details["adjacency"] = adjacency
    if spine is None:
        return None, {**details,"reason":adjacency["reason"]}
    _, top, _, bottom_exclusive = spine["bbox_xyxy"]
    bottom = bottom_exclusive-1
    height=bottom-top+1
    tolerance=max(2.,ENDPOINT_Y_TOLERANCE_RATIO*height)
    details.update(spine_index=spine["index"],spine_y_top=top,spine_y_bottom=bottom,
                   endpoint_y_tolerance_px=tolerance,endpoint_y_tolerance_ratio=ENDPOINT_Y_TOLERANCE_RATIO,
                   tolerance_rationale="10 percent of spine height; endpoint correspondence, no x-distance gate",
                   spine_bbox_xyxy=spine["bbox_xyxy"])
    vertices=[]
    for i,(xv,yv) in enumerate(points):
        x,y=int(xv),int(yv)
        # Classify the actual contour corner by local inner/outer envelope.
        # The small window only stabilizes this test; it never generates a point.
        radius=max(2,int(round(.01*height)))
        local_x=np.flatnonzero(stable[max(0,y-radius):min(stable.shape[0],y+radius+1)].any(axis=0))
        inner_x=int(local_x.max() if side=="left" else local_x.min())
        outer_x=int(local_x.min() if side=="left" else local_x.max())
        inner=abs(x-inner_x)<abs(x-outer_x)
        dt,db=abs(y-top),abs(y-bottom)
        endpoint="top" if dt<=db else "bottom"
        reasons=[]
        if not inner:reasons.append("outer_side_vertex")
        if min(dt,db)>tolerance:reasons.append("outside_spine_endpoint_y_band")
        vertices.append({"id":i,"point":[x,y],"inner_side":inner,"nearest_endpoint":endpoint,
                         "top_y_delta_px":dt,"bottom_y_delta_px":db,"nearest_y_delta_px":min(dt,db),
                         "local_inner_x":inner_x,"local_outer_x":outer_x,"eligible":not reasons,
                         "rejection_reasons":reasons})
    details["vertices"]=vertices
    if len(points)<4:
        return None,{**details,"reason":"fewer_than_four_polygon_vertices"}
    ranks=sorted(vertices,key=lambda r:(r["point"][0],r["point"][1],r["id"]))
    for rank,r in enumerate(ranks,1):r["x_rank_ascending"]=rank
    if len(points)==4:
        selected=ranks[-2 if side=="left" else 1]
        details["quadrilateral_rule_vertex_id"]=selected["id"]
        if not selected["eligible"]:
            return None,{**details,"reason":"quadrilateral_rank_point_fails_spine_endpoint_constraint"}
        chosen=[selected]
        reason="quadrilateral_original_second_x_rule"
    else:
        chosen=[]
        for endpoint in ("top","bottom"):
            candidates=[r for r in vertices if r["eligible"] and r["nearest_endpoint"]==endpoint]
            if not candidates:continue
            # Y closeness prevents a clipped rim or intermediate fifth corner
            # from replacing the actual endpoint-facing Bookend corner.
            candidates.sort(key=lambda r:(r["nearest_y_delta_px"],-r["point"][0] if side=="left" else r["point"][0],r["id"]))
            chosen.append(candidates[0])
            for r in candidates[1:]:
                r["eligible"]=False;r["rejection_reasons"].append("farther_y_than_endpoint_representative")
        if not chosen:
            return None,{**details,"reason":"no_inner_vertex_near_spine_endpoints"}
        selected=(min if side=="left" else max)(chosen,key=lambda r:r["point"][0])
        reason="conservative_x_of_endpoint_supported_inner_bookend_vertices"
    details.update(status="DETERMINED",reason=reason,endpoint_representative_ids=[r["id"] for r in chosen],
                   selected_vertex_id=selected["id"],selected_point=selected["point"],selected_x=selected["point"][0],
                   selected_endpoint=selected["nearest_endpoint"],
                   quadrilateral_rule_matches=True if len(points)==4 else None)
    return selected["point"][0],details


def create_roi(spine_masks,book_end_masks,left_book_end,right_book_end,image_shape,*,excluded=()):
    details={"horizontal_boundary_method":"bookend_polygon_with_adjacent_spine_endpoint_constraint",
             "coordinate_convention":"xyxy_half_open","roi_point_source":"bookend_vertex",
             "contact_distance_gate_used":False,"fallback_used":False}
    if left_book_end is None and right_book_end is None:
        return None,"UNDETERMINED:no_bookend",details
    bounds=[]
    for side,end in (("left",left_book_end),("right",right_book_end)):
        if end is None:
            x=0 if side=="left" else image_shape[1]
            details[f"{side}_image_boundary"]={"selected_x":x,"reason":"single_bookend_opposite_image_edge_existing_policy"}
        else:
            try:x,info=select_bookend_vertex(book_end_masks[end["index"]],spine_masks,side=side,excluded=excluded)
            except ValueError as exc:x,info=None,{"status":"UNDETERMINED","reason":str(exc)}
            details[f"{side}_book_end_boundary"]={**info,"book_end_index":end["index"]}
        bounds.append(x)
    if any(x is None for x in bounds):return None,"UNDETERMINED:bookend_vertex",details
    x1,x2=bounds
    details.update(x_left=x1,x_right=x2,horizontal_roi_x=bounds,
                   left_book_end_x_boundary=x1 if left_book_end else None,
                   right_book_end_x_boundary=x2 if right_book_end else None)
    if x2<=x1:return None,"UNDETERMINED:reversed_roi",details
    return _vertical_roi(spine_masks,x1,x2,image_shape,details)


@contextmanager
def validation_roi_mode(excluded=()):
    original=recognition.create_roi
    def wrapper(*args,**kwargs):return create_roi(*args,**kwargs,excluded=excluded)
    recognition.create_roi=wrapper
    try:yield
    finally:recognition.create_roi=original
