"""Phase-A validation scopes: conservative pair-space top completion only.

No source SAM masks, ROI, tilted obstacle extension, filters or ranker change.
An extrapolated *candidate boundary* is not an added obstacle or free-space
claim: all added pixels must be connected, ROI-clipped and collision-free.
"""
from contextlib import contextmanager
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from storage.front_edge_roi import roi_mask as exact_roi_mask
from detection.pro_handbook.sam_py_demo import Storage_SAM3 as geometry


def complete_component(seed, roi, left_mask, right_mask, fits, protected):
    seed=np.asarray(seed,bool)
    output=seed.copy()
    log={'status':'UNCHANGED','added_px':0,'removed_px':0}
    if roi is None or not seed.any():return output,{**log,'reason':'empty_seed_or_roi'}
    x1,y1,x2,y2=roi
    top=int(np.flatnonzero(seed.any(axis=1))[0])
    if top<=y1:return output,{**log,'reason':'already_reaches_roi_top'}
    boundaries=[];firsts=[]
    for mask,side in ((left_mask,'left'),(right_mask,'right')):
        rows=np.flatnonzero(mask[:,x1:x2].any(axis=1))
        valid=rows[(rows>=y1)&(rows<y2)]
        if not len(valid):return output,{**log,'reason':'boundary_unavailable'}
        xs=np.full(mask.shape[0],np.nan)
        for y in valid:
            occupied=np.flatnonzero(mask[y,x1:x2])+x1
            xs[y]=occupied[-1] if side=='left' else occupied[0]
        boundaries.append(xs);firsts.append(int(valid[0]))
    missing=[i for i,start in enumerate(firsts) if start>y1]
    log.update(seed_top_y=top,roi_top_y=y1,boundary_first_rows=firsts)
    if len(missing)!=1:
        return output,{**log,'reason':'no_single_missing_top_boundary_no_forced_bridge'}
    side=missing[0]
    fit=fits[side]
    if fit is None:return output,{**log,'reason':'no_stable_nonheld_boundary_fit'}
    observed=np.flatnonzero(np.isfinite(boundaries[side]))
    span=int(observed[-1]-observed[0]+1)
    distance=firsts[side]-y1
    log.update(estimated_side='left' if side==0 else 'right',fit=fit,
               missing_distance_px=distance,observed_height_px=span,
               long_completion_warning=distance>.25*span)
    if distance>min(.50*(y2-y1),span):
        return output,{**log,'reason':'candidate_completion_distance_limit'}
    if abs(fit['slope_dx_dy'])>np.tan(np.deg2rad(60)):
        return output,{**log,'reason':'unstable_slope'}
    # Extend only the missing prefix, never change a measured boundary.
    for y in range(y1,firsts[side]):
        boundaries[side][y]=fit['slope_dx_dy']*y+fit['intercept_x']
    observed_widths=[]
    for y in range(top,min(y2,top+80)):
        xs=np.flatnonzero(seed[y])
        if len(xs):observed_widths.append(xs[-1]-xs[0]+1)
    width_limit=2*max(observed_widths or [0])
    proposal=np.zeros_like(seed)
    for y in range(y1,top+1):
        a,b=boundaries[0][y],boundaries[1][y]
        if not np.isfinite(a) or not np.isfinite(b):continue
        lo=max(x1,int(round(a))+1);hi=min(x2,int(round(b)))
        if hi<=lo or hi-lo>width_limit:continue
        proposal[y,lo:hi]=True
    proposal &= exact_roi_mask(roi, seed.shape)
    proposal &= ~np.asarray(protected,bool)
    # Stay connected to this same seed; a fully blocked row cannot be jumped.
    count,labels=cv2.connectedComponents((seed|proposal).astype(np.uint8),connectivity=8)
    connected=np.isin(labels,np.unique(labels[seed]))
    additions=proposal&connected&~seed
    additions[top:]=False
    output|=additions
    assert not np.any(additions&protected)
    assert not np.any(seed&~output)
    log.update(status='COMPLETED' if additions.any() else 'UNCHANGED',
               reason='connected_free_pair_envelope' if additions.any() else 'blocked_or_disconnected',
               added_px=int(additions.sum()),final_top_y=int(np.flatnonzero(output.any(1))[0]),
               added_obstacle_overlap_px=int((additions&protected).sum()))
    return output,log


@contextmanager
def validation_completion(extension_cache, original_spines, bookends, held_indices, *, enable_completion=True):
    original=recognition.extract_space_candidates_by_obstacle_pairs
    cache={'calls':[],'postcorrection':[]}
    protected=np.any(original_spines,axis=0)|np.any(bookends,axis=0)
    def wrapper(residual,roi,obstacles,**kwargs):
        physical=protected|np.any(extension_cache['effective_masks'],axis=0)
        original_cc=cv2.connectedComponentsWithStats
        raw=[]
        def capture(image,*a,**kw):
            value=original_cc(image,*a,**kw)
            raw.append({'input':np.asarray(image,bool).copy(),'labels':value[1].copy(),'stats':value[2].copy()})
            return value
        cv2.connectedComponentsWithStats=capture
        try:baseline=original(residual,roi,obstacles,**kwargs)
        finally:cv2.connectedComponentsWithStats=original_cc
        active=[pair for pair in baseline[3] if pair['status']!='no_positive_rowwise_gap']
        assert len(active)==len(raw)
        if not enable_completion:
            cache.update(physical_obstacles=physical,baseline=baseline,raw_calls=raw,
                         completed_pair_masks=[c['input'] for c in raw],corrections=[],latest=baseline,
                         completion_skipped='baseline_post_already_reaches_roi_top')
            return baseline
        obstacle_by_id={o['obstacle_id']:o for o in obstacles}
        logs={r['spine_index']:r for r in extension_cache['logs']}
        corrected=[];corrections=[]
        for pair,call in zip(active,raw):
            left=obstacle_by_id[pair['left_obstacle_id']];right=obstacle_by_id[pair['right_obstacle_id']]
            fits=[]
            for o,face in ((left,'right_side'),(right,'left_side')):
                entry=logs.get(o.get('instance_index'),{})
                fit=entry.get(face) if o.get('instance_index') not in held_indices else None
                if entry.get('reason') in ('unstable_long_axis','unstable_side_fits'):fit=None
                fits.append(fit)
            blocked=physical.copy()
            if pair['held_book_occlusion_applied']:
                blocked|=kwargs['held_book_occlusion_mask']
            after=call['input'].copy();pair_logs=[]
            for label in range(1,len(call['stats'])):
                if int(call['stats'][label,cv2.CC_STAT_AREA])<recognition.SPACE_MIN_AREA_PX:continue
                seed=call['labels']==label
                completed,info=complete_component(seed,roi,left['mask'],right['mask'],fits,blocked)
                after|=completed
                pair_logs.append({'source_component_label':label,**info})
            corrected.append(after)
            corrections.append({'pair_id':pair['pair_id'],'components':pair_logs,
                'added_px':int((after&~call['input']).sum())})
        cursor=0
        def inject(image,*a,**kw):
            nonlocal cursor
            assert np.array_equal(np.asarray(image,bool),raw[cursor]['input'])
            value=original_cc(corrected[cursor].astype(np.uint8),*a,**kw)
            cursor+=1
            return value
        cv2.connectedComponentsWithStats=inject
        try:result=original(residual,roi,obstacles,**kwargs)
        finally:cv2.connectedComponentsWithStats=original_cc
        assert cursor==len(raw)
        for pair in result[3]:
            pair['top_completion']=next((c for c in corrections if c['pair_id']==pair['pair_id']),None)
        cache.update(physical_obstacles=physical,baseline=baseline,raw_calls=raw,
                     completed_pair_masks=corrected,corrections=corrections,latest=result)
        return result
    original_builder=geometry.build_corrected_triangular_space_mask
    def safe_post(selected_mask,*args,**kwargs):
        mask,info=original_builder(selected_mask,*args,**kwargs)
        old=np.asarray(selected_mask,bool)
        roi=extension_cache.get('roi')
        if roi is not None:
            mask &= exact_roi_mask(roi, old.shape)|old
        blocked=cache.get('physical_obstacles',protected)
        removed=mask&~old&blocked
        mask=mask&~removed
        # Do not create a new disconnected component during final correction.
        count,labels=cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
        keep=np.isin(labels,np.unique(labels[old&mask]))
        disconnected=mask&~old&~keep
        mask&=~disconnected
        actual_added=mask&~old
        info['pre_guard_added_area_px']=info.get('added_area_px',0)
        info.update(top_completion_post_guard=True,
                    post_added_obstacle_pixels_removed=int(removed.sum()),
                    post_disconnected_added_pixels_removed=int(disconnected.sum()),
                    corrected_mask_area_px=int(mask.sum()),added_area_px=int(actual_added.sum()),
                    extension_row_count=int(actual_added.any(axis=1).sum()),
                    visible_tilt_preserved=bool(np.all(mask[old])))
        if info.get('mask_correction_applied') and not actual_added.any():
            info.update(mask_correction_applied=False,reason='no collision-free connected post-correction addition')
        cache['postcorrection'].append(info.copy())
        return mask,info
    recognition.extract_space_candidates_by_obstacle_pairs=wrapper
    geometry.build_corrected_triangular_space_mask=safe_post
    try:yield cache
    finally:
        recognition.extract_space_candidates_by_obstacle_pairs=original
        geometry.build_corrected_triangular_space_mask=original_builder


@contextmanager
def validation_occlusion_width(image_left_width):
    if image_left_width not in (0,5,10,20,45):raise ValueError('unsupported comparison width')
    before=recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX
    recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX=image_left_width
    try:yield
    finally:recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX=before
