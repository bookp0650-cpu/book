"""Production E_noD for explicitly selected normal storage calls.

Pure per-call engine namespaces isolate the verified ROI/extension/completion
strategies. No process-global monkeypatch, hardware, title/ISBN/master lookup,
or historical experiment lookup is used. ROC/legacy callers remain opt-in.
"""
from contextlib import ExitStack,contextmanager
from types import ModuleType,FunctionType,SimpleNamespace
from pathlib import Path
from copy import deepcopy
import tempfile
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as vertex
from detection.pro_handbook.thesis import storage_roi_boundary_fallback as fallback
from detection.pro_handbook.thesis import storage_spine_axis_extension as extension
from detection.pro_handbook.thesis import storage_space_top_completion as completion
from detection.pro_handbook.thesis import storage_spine_boundary_components as boundary
from detection.pro_handbook.sam_py_demo.book_mask_postprocess import postprocess_selected_mask
from storage.front_edge_roi import SlantedROI, build_slanted_roi

ORIGINAL_SELECTOR=vertex.select_bookend_vertex

def _clone(module,**overrides):
    """Rebind local Python function globals to one private engine namespace."""
    copy=ModuleType(module.__name__);copy.__dict__.update(vars(module))
    namespace=copy.__dict__
    for name,value in vars(module).items():
        if isinstance(value,FunctionType) and value.__module__==module.__name__:
            wrapped=getattr(value,'__wrapped__',None)
            original=wrapped if wrapped is not None else value
            function=FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
            function.__kwdefaults__=original.__kwdefaults__
            namespace[name]=contextmanager(function) if wrapped is not None else function
    namespace.update(overrides)
    return copy

def _cleanup_proxies(obstacles,roi,held_indices=()):
    proxies=[dict(o) for o in obstacles];details=[];changes=[]
    for i,o in enumerate(obstacles):
        if o['type']!='book_spine':continue
        source=np.asarray(o['mask'],bool)
        cleaned=postprocess_selected_mask(source,[],{'enabled':True,'method':'remove_islands'})
        n,labels,stats,centers=boundary._CC(source.astype(np.uint8),connectivity=8)
        skip=o['instance_index'] in held_indices
        if not skip:proxies[i]['mask']=cleaned.mask.copy()
        for j in range(1,n):
            x,y,w,h,area=map(int,stats[j]);main=j==cleaned.info.get('main_component_label')
            removed=int(((labels==j)&~proxies[i]['mask']).sum())
            details.append({'obstacle_id':o['obstacle_id'],'spine_index':o['instance_index'],
                'component_label':j,'area_px':area,'bbox':[x,y,x+w,y+h],
                'centroid_xy':centers[j].tolist(),'body_component':main,'held_book':skip,
                'boundary_ignored_px':removed,'selection_source':cleaned.info.get('main_component_source'),
                'status':'HELD_UNCHANGED' if skip else 'MAIN' if main else 'BOUNDARY_ONLY_IGNORED'})
        if not skip and roi:
            x1,y1,x2,y2=roi
            for y in range(y1,y2):
                old=np.flatnonzero(source[y,x1:x2])+x1;new=np.flatnonzero(cleaned.mask[y,x1:x2])+x1
                if len(old) and (not len(new) or old[0]!=new[0] or old[-1]!=new[-1]):
                    changes.append({'spine_index':o['instance_index'],'y':y,
                        'old_min':int(old[0]),'old_max':int(old[-1]),
                        'new_min':int(new[0]) if len(new) else None,'new_max':int(new[-1]) if len(new) else None})
    return proxies,details,changes


def border(y,height):return y==0 or y==height-1

def choose_vertex(end_mask,spine_masks,*,side,excluded=(),method):
    x,raw=ORIGINAL_SELECTOR(end_mask,spine_masks,side=side,excluded=excluded)
    d=deepcopy(raw);vs=d.get('vertices',[]);h=end_mask.shape[0]
    for q in vs:
        q['image_border']=border(q['point'][1],h)
        q['height_valid_inner']=bool(q['inner_side'] and q['nearest_y_delta_px']<=d['endpoint_y_tolerance_px'])
    valid=[q for q in vs if q['height_valid_inner']]
    interior=[q for q in valid if not q['image_border']]
    d.update(validation_method=method,image_border_tolerance_px=0,
        original_selected_x=x,original_selected_vertex_id=d.get('selected_vertex_id'),
        height_valid_ids=[q['id'] for q in valid],interior_valid_ids=[q['id'] for q in interior])
    # The original four-point rank selection is intentionally not re-ranked.
    if d.get('extraction',{}).get('vertex_count')==4:
        d['priority_action']='QUADRILATERAL_ORIGINAL_RANK_PRESERVED'
        selected=next((q for q in vs if q['id']==d.get('selected_vertex_id')),None)
        if method=='B' and selected is not None and selected['image_border']:
            d.update(status='UNDETERMINED',reason='diagnostic_uniform_border_exclusion_of_rank_vertex',priority_action='UNIFORM_EXCLUSION')
            d.pop('selected_x',None);d.pop('selected_point',None);d.pop('selected_vertex_id',None)
            return None,d
        return x,d
    if not valid or len(vs)<4:
        d['priority_action']='ORIGINAL_FAILURE_PRESERVED';return x,d
    if not interior:
        if method=='C':d['priority_action']='BORDER_ONLY_LEGACY_RESULT_KEPT';return x,d
        d.update(status='UNDETERMINED',reason='diagnostic_all_valid_vertices_at_image_border',priority_action='UNIFORM_EXCLUSION')
        d.pop('selected_x',None);d.pop('selected_point',None);d.pop('selected_vertex_id',None)
        return None,d
    # Only final selection changes; extraction, adjacency, inner and 10% tests
    # above are the original implementation. Keep its endpoint representative
    # sorting and conservative X rule after the priority filter.
    chosen=[]
    for endpoint in ('top','bottom'):
        candidates=[q for q in interior if q['nearest_endpoint']==endpoint]
        if candidates:
            candidates.sort(key=lambda q:(q['nearest_y_delta_px'],-q['point'][0] if side=='left' else q['point'][0],q['id']))
            chosen.append(candidates[0])
    selected=(min if side=='left' else max)(chosen,key=lambda q:q['point'][0])
    d.update(status='DETERMINED',reason='interior_priority_then_existing_endpoint_and_conservative_x_rule',
        priority_action='INTERIOR_CANDIDATES_PREFERRED',endpoint_representative_ids=[q['id'] for q in chosen],
        selected_vertex_id=selected['id'],selected_point=selected['point'],selected_x=selected['point'][0],
        selected_endpoint=selected['nearest_endpoint'])
    return selected['point'][0],d


def upper_reach(check,metadata):
    from storage.analysis import STORAGE_SPACE_UPPER_REACH_RATIO
    nominal=STORAGE_SPACE_UPPER_REACH_RATIO
    initial=check(metadata,ratio=nominal)
    height=initial['storage_space_upper_reach_reference_height_px']
    result=check(metadata,ratio=nominal-12/height) if height is not None and height>0 else initial
    result.update(sweep_nominal_ratio=nominal,sweep_delta_px=12,
                  sweep_baseline_required_y_px=initial['storage_space_upper_reach_required_y_px'])
    return result

def _engine(rgb,spine,ends,held,*,improvements,enable_completion,
            roi_boundary_mode='front_edge_parallel_v2',depth=None,depth_scale=None):
    # cv2's candidate-label capture is private too; other jobs never see it.
    local_cv=SimpleNamespace(**vars(cv2))
    engine=_clone(recognition,cv2=local_cv)
    local_vertex=_clone(vertex)
    if improvements:
        local_vertex.select_bookend_vertex=lambda mask,spines,**kw:choose_vertex(mask,spines,method='C',**kw)
    local_roi=_clone(fallback,original=local_vertex)
    def create_roi(*args,**kwargs):
        roi,error,details=local_roi.create_roi(*args,**kwargs,excluded=held)
        if roi_boundary_mode in ('front_edge_parallel','front_edge_parallel_v2') and roi is not None:
            roi,details=build_slanted_roi(roi,details,
                (args[2],args[3],args[1]),args[0],depth,depth_scale,mode=roi_boundary_mode)
        return roi,error,details
    engine.create_roi=create_roi
    local_extension=_clone(extension,recognition=engine)
    local_completion=_clone(completion,recognition=engine,cv2=local_cv,
        geometry=SimpleNamespace(build_corrected_triangular_space_mask=completion.geometry.build_corrected_triangular_space_mask))
    local_boundary=_clone(boundary,recognition=engine,boundary_proxies=_cleanup_proxies)
    with ExitStack() as stack:
        ext=stack.enter_context(local_extension.validation_obstacle_extension(held))
        top=stack.enter_context(local_completion.validation_completion(ext,spine.masks,ends.masks,held,
                 enable_completion=enable_completion)) if improvements else None
        bc=stack.enter_context(local_boundary.validation_boundaries(held)) if improvements else None
        result=engine.recognize_storage_space(rgb,spine,ends,blocked_book_spine_indices=set(held),
                   held_book_occlusion_policy=recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS)
        physical=np.any(ext.get('effective_masks',spine.masks),axis=0)|np.any(spine.masks,axis=0)|np.any(ends.masks,axis=0)
        result._enod_physical_obstacles=physical
        # Retain the exact obstacle-extension output for offline diagnostics.
        # This attribute is observational and is never read by recognition.
        result._enod_effective_spine_masks=ext.get('effective_masks',spine.masks)
        result._enod_extension_logs=ext.get('logs',[])
        result._enod_boundary_components=[] if bc is None else bc.get('component_details',[])
        result._enod_corrections=[] if top is None else top.get('corrections',[])
    return result

def _completion_gate(rgb,depth,intr,depth_scale,spine,ends,held,inference,geometry_kwargs):
    """Recompute the former no-completion baseline instead of reading history."""
    from detection.pro_handbook.sam_py_demo import Storage_SAM3 as geometry
    from storage.planner import evaluate_storage_capture_candidate
    from storage.config import TEST_BOOK_WIDTH_MM
    baseline=_engine(rgb,spine,ends,held,improvements=False,enable_completion=False,
                     roi_boundary_mode='vertical')
    info={'source':'computed_from_current_RGBD_and_SAM_no_history','post_run':False}
    if baseline.selected_space_id is None:return True,{**info,'reason':'baseline_no_candidate'}
    try:
        with tempfile.TemporaryDirectory(prefix='storage-enod-gate-') as temp:
            folder=Path(temp)
            result=geometry.run_from_rgbd(rgb,depth,intr,depth_scale,shot_dir=folder,
                spine_instances=spine,end_instances=ends,precomputed_recognition=baseline,
                precomputed_inference_metadata=inference,recognition_profile='legacy',
                roi_boundary_mode='vertical',**geometry_kwargs)
            recognition.save_npz(folder/'book_spine_masks.npz',spine)
            result[2]['storage_recognition_method']='E_noD_gate_baseline'
            candidate=evaluate_storage_capture_candidate(label='gate',capture_index=0,result=result,
                capture_tcp_pose=[0.0]*6,book_width_mm=TEST_BOOK_WIDTH_MM)
            if candidate.result is None or candidate.decision is None:
                return True,{**info,'reason':'baseline_post_not_available'}
            _,corrected=geometry.apply_selected_triangular_space_mask_correction(result[2],result[1],
                space_type=candidate.decision.classification)
            mask=np.asarray(corrected['selected_space_mask'],bool)
            rows=np.flatnonzero(mask.any(1))
            gap=int(rows[0])-baseline.roi[1] if len(rows) and baseline.roi else None
            enabled=gap is None or gap>0
            return enabled,{**info,'post_run':True,'top_gap_px':gap,'reason':'baseline_post_gap'}
    except RuntimeError as error:
        return True,{**info,'reason':'baseline_geometry_unavailable','error':str(error)}

def recognize(rgb,depth,intr,depth_scale,spine,ends,held,inference,geometry_kwargs,
              roi_boundary_mode='front_edge_parallel_v2'):
    if roi_boundary_mode not in ('vertical','front_edge_parallel','front_edge_parallel_v2'):
        raise ValueError(f'Unsupported ROI boundary mode: {roi_boundary_mode}')
    if depth is None or intr is None or depth_scale is None:
        raise ValueError('E_noD requires RGB-D and intrinsics for the baseline-completion gate')
    enabled,gate=_completion_gate(rgb,depth,intr,depth_scale,spine,ends,set(held),inference,geometry_kwargs)
    result=_engine(rgb,spine,ends,set(held),improvements=True,enable_completion=enabled,
                   roi_boundary_mode=roi_boundary_mode,depth=depth,depth_scale=depth_scale)
    result._enod_profile={'method':'E_noD','upper_reach_delta_px':12,'candidate_bottom_extrapolation':'original_ON',
        'boundary_cleanup':'retrieval_remove_islands_nonheld_copy','bookend_priority':'interior_preserve_quadrilateral',
        'completion_enabled':enabled,'completion_gate':gate,'roi_boundary_mode':roi_boundary_mode,
        'global_monkeypatch':False,
        'master_json_used':False}
    return result

def guard_post(selected,corrected,info,metadata):
    result=metadata.get('_storage_recognition_result')
    if result is None or not hasattr(result,'_enod_physical_obstacles'):
        raise RuntimeError('E_noD post-correction requires its physical-obstacle provenance')
    old=np.asarray(selected,bool);mask=np.asarray(corrected,bool).copy()
    if isinstance(result.roi,SlantedROI):
        mask &= result.roi.mask()|old
    removed=mask&~old&result._enod_physical_obstacles;mask&=~removed
    _,labels=cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
    keep=np.isin(labels,np.unique(labels[old&mask]))
    disconnected=mask&~old&~keep;mask&=~disconnected
    actual=mask&~old
    info['pre_guard_added_area_px']=info.get('added_area_px',0)
    info.update(top_completion_post_guard=True,post_added_obstacle_pixels_removed=int(removed.sum()),
      post_disconnected_added_pixels_removed=int(disconnected.sum()),corrected_mask_area_px=int(mask.sum()),
      added_area_px=int(actual.sum()),extension_row_count=int(actual.any(1).sum()),visible_tilt_preserved=bool(np.all(mask[old])))
    if info.get('mask_correction_applied') and not actual.any():
        info.update(mask_correction_applied=False,reason='no collision-free connected post-correction addition')
    return mask,info

