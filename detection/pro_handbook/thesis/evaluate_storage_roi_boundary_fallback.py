"""Saved-input ROI fallback comparison at T and T-12, no publication path."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import pickle
import shutil
import traceback
import cv2
import numpy as np
from PIL import Image

from detection.pro_handbook.thesis import evaluate_upper_reach_threshold_sweep as upper
from detection.pro_handbook.thesis import storage_roi_boundary_fallback as fallback

p=upper.phase2
base=p.base
ROOT,STOR=p.ROOT,p.STOR
REFERENCE=upper.REFERENCE
UPPER=STOR/'investigations/upper_reach_threshold_sweep_20261112_204939'
FOCUS=(7,26,27,28,32,33,34)
DELTAS=(0,12)
read,write,csv=p.read,p.write,p.csv
NAMES=('roi_fallback_before_after.png','bookend_vertices_overlay.png',
       'book_spine_extended_overlay.png','all_space_candidates_overlay.png',
       'final_space_overlay.png','final_space_before_after.png')


def side_info(result):
    d=result.roi_determination
    row={}
    for side,end in (('left',result.left_book_end),('right',result.right_book_end)):
        info=d.get(side+'_book_end_boundary',{})
        row.update({side+'_bookend_detected':end is not None,
                    side+'_bookend_index':None if end is None else end['index'],
                    side+'_vertex_success':None if end is None else info.get('status')=='DETERMINED',
                    side+'_vertex_reason':info.get('reason','not_detected_existing_policy'),
                    side+'_selected_vertex':info.get('selected_point'),
                    side+'_fallback':info.get('fallback_used',False),
                    side+'_effective_x':d.get('x_left' if side=='left' else 'x_right'),
                    side+'_image_edge_existing':side+'_image_boundary' in d})
    row.update(fallback_used=d.get('fallback_used',False),
               fallback_status=d.get('fallback_status','NO_NEW_FALLBACK'),
               fallback_sides=d.get('fallback_failed_vertex_sides',[]))
    return row


def outside_regions(result,ends):
    """Conservative geometric warning, not a semantic GT label."""
    h,w=result.residual.shape
    outer=np.zeros((h,w),bool)
    for side,end in (('left',result.left_book_end),('right',result.right_book_end)):
        if end is None:
            continue
        mask=ends.masks[end['index']]
        for y in np.flatnonzero(mask.any(axis=1)):
            xs=np.flatnonzero(mask[y])
            if side=='left':outer[y,:int(xs.min())]=True
            else:outer[y,int(xs.max())+1:]=True
    return outer


def render(folder,rgb,sp,en,result,cache,oldroi,oldmask,rows,oldrows,outer):
    p.roi_eval.images(folder,rgb,sp,en,result,oldroi,None,None)
    def roi_image(roi,label,new):
        image=rgb.copy()
        p.roi_eval.line_roi(image,roi,(255,255,0))
        if new and roi:
            for side in result.roi_determination.get('fallback_failed_vertex_sides',[]):
                x=0 if side=='left' else rgb.shape[1]-1
                cv2.line(image,(x,roi[1]),(x,roi[3]-1),(255,0,255),6)
        return p.ext_eval.caption(image,[label,f'ROI={roi}',
            'Yellow=normal ROI; MAGENTA=image edge replacing failed vertex',
            f"fallback={result.roi_determination.get('fallback_status','none')}"])
    p.save(folder/'roi_fallback_before_after.png',upper.contact([
        roi_image(oldroi,'BEFORE fallback (Phase2 C)',False),roi_image(result.roi,'AFTER fallback',True)]))
    effective=cache['effective_masks']
    added=np.any(effective&~sp.masks,axis=0)
    image=p.recognition.overlay_masks(rgb,sp.masks)
    image[added]=(.25*rgb[added]+.75*np.array([255,140,20])).astype(np.uint8)
    p.save(folder/'book_spine_extended_overlay.png',p.ext_eval.caption(image,[
        'Same tilted extension; orange=added obstacle only',f'ROI={result.roi}; held book not extended']))
    final_panels=[];before_after=[]
    for delta in DELTAS:
        row=rows[delta];old=oldrows[delta]
        for mask,tag,r in ((oldmask,'BEFORE',old),(result.selected_space_mask,'AFTER',row)):
            image=rgb.copy()
            image[mask]=(.4*image[mask]+.6*np.array([30,220,70])).astype(np.uint8)
            p.roi_eval.contour(image,np.any(en.masks,axis=0),(255,80,80))
            image[mask&outer]=(255,50,255)
            image=p.ext_eval.caption(image,[
                f'{tag} T-{delta}px; view candidate, not necessarily scene selected',
                f"usable={r['usable']} reason={r.get('reason_code')} ROI={oldroi if tag=='BEFORE' else result.roi}",
                f"AFTER Bookend overlap={row['bookend_overlap_px']} outside-proxy={row['outside_bookend_outer_envelope_px']} px",
                'Red contour=Bookend; MAGENTA=outside outer envelope proxy; not GT'])
            before_after.append(image)
            if tag=='AFTER':final_panels.append(image)
    p.save(folder/'final_space_overlay.png',upper.contact(final_panels))
    p.save(folder/'final_space_before_after.png',upper.contact(before_after))
    for name in NAMES:
        assert (folder/name).is_file(),folder/name


def evaluate_view(output,condition,sid,view,shot,metadata):
    folder=output/'cases'/condition/f'scene_{sid:04d}'/view
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'checkpoint.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as f:return pickle.load(f)
    old=read(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view/'comparison.json')
    oldscene=read(UPPER/'cases'/condition/f'scene_{sid:04d}'/'scene_results.json')
    oldrows={d:next(r for r in oldscene['views'] if r['view']==view and r['delta_px']==d) for d in DELTAS}
    rgb=np.load(shot/'input_rgb.npy',allow_pickle=False)
    sp=p.recognition.load_npz(shot/'book_spine_masks.npz')
    en=p.recognition.load_npz(shot/'book_end_masks.npz')
    held=base._held_indices(read(shot/'storage_recognition_metadata.json'),condition)
    with (folder/'execution.log').open('w') as log,redirect_stdout(log):
        with ExitStack() as stack:
            stack.enter_context(fallback.validation_roi_mode(held))
            cache=stack.enter_context(p.extension.validation_obstacle_extension(held))
            captured=stack.enter_context(p.diagnostic._capture_recognition_result())
            cand,summary,result=base._evaluate_view(condition=condition,view=view,shot=shot,
                policy_name='fallback_C',policy_value=base.POLICIES['B'],
                temp_root=folder/'geometry',scene_metadata=metadata)
        result=captured[0] if captured else result
        if result is None:raise RuntimeError(f'2D result missing {condition}/{sid}/{view}')
        trace=p.diagnostic._replay_candidate_trace(result,held)
        metrics,_=p.ext_eval.metrics(result,trace,np.any(en.masks,axis=0))
        assert trace['replay_exact_match']
        assert all(np.array_equal(cache['effective_masks'][i],sp.masks[i]) for i in held)
        rows={};candidates={}
        outside=outside_regions(result,en)
        newside=side_info(result)
        failed=newside['fallback_sides']
        oldroi=old['C']['metrics_2d']['roi']
        with np.load(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view/'comparison_masks.npz') as z:
            oldmask=np.asarray(z['C_selected'],bool)
            if not failed:
                assert result.roi==oldroi
                for key,mask in (('C_selected',result.selected_space_mask),('C_labels',result.final_labels),('C_residual',result.residual)):
                    assert np.array_equal(z[key],mask),(condition,sid,view,key)
        for side in ('left','right'):
            before=old['roi_vertex_details'].get(side+'_book_end_boundary')
            after=result.roi_determination.get(side+'_book_end_boundary')
            if before:
                # Extraction/ranking/10% tests, even their rejected vertices,
                # must stay exactly identical. Only failure handling is added.
                assert all(after[k]==v for k,v in before.items()),(condition,sid,view,side)
            if side in failed:
                expected=0 if side=='left' else rgb.shape[1]
                assert newside[side+'_effective_x']==expected
        width=upper.width_diagnostic(cand)
        for delta in DELTAS:
            candidate=upper.fresh_candidate(cand,delta)
            ev=base._candidate_summary(candidate,summary['pose_source'])
            stage,code,detail=p.reason(result,ev,trace)
            row={**ev,**newside,'condition':condition,'scene_id':sid,'view':view,'delta_px':delta,
                'roi_before':oldroi,'roi_after':result.roi,'roi_error':result.roi_error,
                'roi_invalid_resolved':oldroi is None and result.roi is not None and bool(failed),
                'reason_code':code,'reason_detail':detail,'candidate_count':len(result.spaces),
                'candidate_union_area_px':int((result.final_labels>0).sum()),
                'bookend_overlap_px':metrics['selected_bookend_overlap_px'],
                'before_bookend_overlap_px':old['C']['metrics_2d']['selected_bookend_overlap_px'],
                'candidate_union_bookend_overlap_px':metrics['accepted_union_bookend_overlap_px'],
                'outside_bookend_outer_envelope_px':int((result.selected_space_mask&outside).sum()),
                'candidate_union_outside_envelope_px':int(((result.final_labels>0)&outside).sum()),
                'new_bookend_overlap':metrics['selected_bookend_overlap_px']>old['C']['metrics_2d']['selected_bookend_overlap_px'],
                'before_usable':oldrows[delta]['usable'],
                'recovered_usable':candidate.usable and not oldrows[delta]['usable'],
                'lost_usable':not candidate.usable and oldrows[delta]['usable'],
                'final_mask_changed':not np.array_equal(oldmask,result.selected_space_mask),
                'diagnostic_physical_width':width,
                'unchanged_roi_regression_match':None if failed else True,
                'semantic_status':'NEEDS_USER_REVIEW_NOT_GT_VERIFIED'}
            if not failed:
                for key in ('usable','upper_reach_valid','classification','plan_decision'):
                    assert row[key]==oldrows[delta][key],(condition,sid,view,delta,key)
            rows[delta]=row;candidates[delta]=candidate
    render(folder,rgb,sp,en,result,cache,oldroi,oldmask,rows,oldrows,outside)
    write(folder/'roi_and_vertices.json',result.roi_determination)
    write(folder/'extension_logs.json',cache['logs'])
    write(folder/'comparison.json',{'views':list(rows.values()),'metrics_2d':metrics,
        'source_shot':str(shot.relative_to(ROOT)),'spine_mask_sha256':base._sha256(shot/'book_spine_masks.npz'),
        'bookend_mask_sha256':base._sha256(shot/'book_end_masks.npz')})
    np.savez_compressed(folder/'comparison_masks.npz',before_selected=oldmask,
        after_selected=result.selected_space_mask,accepted_labels=result.final_labels,
        residual=result.residual,extended_obstacles=cache['effective_masks'],
        extension_union=np.any(cache['effective_masks']&~sp.masks,axis=0),outside_proxy=outside)
    payload={'candidates':candidates,'rows':rows}
    with checkpoint.open('wb') as f:pickle.dump(payload,f,protocol=pickle.HIGHEST_PROTOCOL)
    return payload


def persist(output,condition,sid,delta,selected):
    if selected is None:return {'selected_mask_sha256':None,'corrected_bookend_overlap_px':None,
                                'postcorrection_extension_overlap_px':None,'corrected_outside_envelope_px':None}
    candidate=deepcopy(selected)
    source=Path(candidate.result[2]['shot_dir'])
    work=output/'selected_work'/condition/f'scene_{sid:04d}'/f'T_minus_{delta}'
    if work.exists():raise FileExistsError(work)
    shutil.copytree(source,work)
    candidate.result[2]['shot_dir']=str(work)
    summary={}
    base._persist_selected_artifacts(output_dir=output,condition=condition,scene_id=sid,
        policy_name=f'T_minus_{delta}',candidate=candidate,summary=summary)
    art=output/'selected_artifacts'/condition/f'scene_{sid:04d}'/f'T_minus_{delta}'
    with np.load(art/'selected_space_mask.npz') as z:mask=np.asarray(z['selected_space_mask'],bool)
    vf=output/'cases'/condition/f'scene_{sid:04d}'/selected.label
    shot=ROOT/read(vf/'comparison.json')['source_shot']
    ends=p.recognition.load_npz(shot/'book_end_masks.npz')
    with np.load(vf/'comparison_masks.npz') as z:
        ext=z['extension_union'];outer=z['outside_proxy']
    summary.update(selected_mask_sha256=upper.digest(mask),
        corrected_bookend_overlap_px=int((mask&np.any(ends.masks,axis=0)).sum()),
        postcorrection_extension_overlap_px=int((mask&ext).sum()),
        corrected_outside_envelope_px=int((mask&outer).sum()))
    write(art/'selected_summary.json',summary)
    return summary


def evaluate_scene(output,entry):
    condition,sid,scene,views=entry
    folder=output/'cases'/condition/f'scene_{sid:04d}'
    done=folder/'scene_results.json'
    if done.exists():return read(done)
    metadata=read(scene/'scene_metadata.json') if (scene/'scene_metadata.json').exists() else None
    inputs={view:evaluate_view(output,condition,sid,view,shot,metadata) for view,shot in views.items() if shot}
    old=read(UPPER/'cases'/condition/f'scene_{sid:04d}'/'scene_results.json')
    scene_rows=[];view_rows=[];panels=[]
    for delta in DELTAS:
        candidates={v:item['candidates'][delta] for v,item in inputs.items()}
        selected,required,reason=p.choose_views(candidates)
        name=selected.label if selected else None
        assert name!='view3' or required
        oldrow=next(r for r in old['scenes'] if r['delta_px']==delta)
        with (folder/f'selection_T_minus_{delta}.log').open('w') as log,redirect_stdout(log):
            art=persist(output,condition,sid,delta,selected)
        row={'condition':condition,'scene_id':sid,'delta_px':delta,'selected_view':name,
             'before_selected_view':oldrow['selected_view'],'success':selected is not None,
             'before_success':oldrow['success'],'selected_view_changed':name!=oldrow['selected_view'],
             'old_failure_new_success':selected is not None and not oldrow['success'],
             'old_success_new_failure':selected is None and oldrow['success'],
             'view3_required':required,'before_view3_required':oldrow['view3_required'],
             'new_view3_required':required and not oldrow['view3_required'],
             'view3_available':views['view3'] is not None,'missing_required_view3':required and views['view3'] is None,
             'selection_reason':reason,'before_corrected_bookend_overlap_px':oldrow['corrected_bookend_overlap_px'],**art}
        row['new_selected_bookend_overlap']=(art['corrected_bookend_overlap_px'] or 0)>(oldrow['corrected_bookend_overlap_px'] or 0)
        row['final_space_changed']=name!=oldrow['selected_view'] or art['selected_mask_sha256']!=oldrow['selected_mask_sha256']
        scene_rows.append(row)
        for view,item in inputs.items():
            view_rows.append({**item['rows'][delta],'selected_view':name,'selected_this_view':name==view,
                              'view3_required':required,'missing_required_view3':row['missing_required_view3']})
        for mode,source_view in (('BEFORE',oldrow['selected_view']),('AFTER',name)):
            if source_view:
                root=UPPER if mode=='BEFORE' else output
                path=root/'selected_artifacts'/condition/f'scene_{sid:04d}'/f'T_minus_{delta}'/'final_space_overlay.png'
                with Image.open(path) as im:image=np.asarray(im.convert('RGB'))
            else:image=np.full((720,1280,3),30,np.uint8)
            panels.append(p.ext_eval.caption(image,[f'{condition} {sid:04d} T-{delta}px {mode} selected={source_view}',
                'AFTER: '+f'view3 required={required}; missing={row["missing_required_view3"]}',
                'usable is not correctness; review Bookend / outer-side inclusion']))
    p.save(folder/'selected_view_comparison.png',upper.contact(panels))
    result={'scenes':scene_rows,'views':view_rows}
    write(done,result)
    return result


def reports(output,entries):
    views=[];scenes=[]
    for condition,sid,_,_ in entries:
        result=read(output/'cases'/condition/f'scene_{sid:04d}'/'scene_results.json')
        views+=result['views'];scenes+=result['scenes']
    aggregates=[]
    for c in p.CONDITIONS:
        for delta in DELTAS:
            vs=[r for r in views if r['condition']==c and r['delta_px']==delta]
            ss=[r for r in scenes if r['condition']==c and r['delta_px']==delta]
            aggregates.append({'condition':c,'delta_px':delta,'scenes':len(ss),'views':len(vs),
                'roi_invalid_resolved_views':sum(r['roi_invalid_resolved'] for r in vs),
                'vertex_fallback_views':sum(r['fallback_used'] for r in vs),
                'both_sides_fallback_views':sum(r['fallback_status']=='BOTH_SIDES_FALLBACK' for r in vs),
                'selected_scenes':sum(r['success'] for r in ss),'usable_views':sum(r['usable'] for r in vs),
                'recovered_scenes':sum(r['old_failure_new_success'] for r in ss),
                'lost_scenes':sum(r['old_success_new_failure'] for r in ss),
                'selected_view_changes':sum(r['selected_view_changed'] for r in ss),
                'final_space_changes':sum(r['final_space_changed'] for r in ss),
                'view3_required':sum(r['view3_required'] for r in ss),
                'missing_required_view3':sum(r['missing_required_view3'] for r in ss),
                'new_view3_required':sum(r['new_view3_required'] for r in ss),
                'bookend_overlap_views':sum(r['bookend_overlap_px']>0 for r in vs),
                'new_bookend_overlap_views':sum(r['new_bookend_overlap'] for r in vs),
                'bookend_overlap_sum_px':sum(r['bookend_overlap_px'] for r in vs),
                'new_selected_bookend_overlap_scenes':sum(r['new_selected_bookend_overlap'] for r in ss),
                'outside_proxy_views':sum(r['outside_bookend_outer_envelope_px']>0 for r in vs),
                'selected_outside_proxy_scenes':sum((r['corrected_outside_envelope_px'] or 0)>0 for r in ss),
                'no_selected_scene_ids':[r['scene_id'] for r in ss if not r['success']]})
    csv(output/'threshold_comparison.csv',aggregates)
    csv(output/'view_comparison.csv',views);csv(output/'scene_comparison.csv',scenes)
    fallback_views=[r for r in views if r['fallback_used']]
    csv(output/'fallback_cases.csv',fallback_views)
    suspicious=[r for r in views if r['new_bookend_overlap'] or (r['fallback_used'] and r['outside_bookend_outer_envelope_px']>0) or r['fallback_status']=='BOTH_SIDES_FALLBACK']
    csv(output/'suspicious_cases.csv',suspicious)
    no_selected=[{**r,'view_failure_reasons':[
        {'view':v['view'],'reason':v['reason_code'],'detail':v['reason_detail']}
        for v in views if v['condition']==r['condition'] and v['scene_id']==r['scene_id'] and v['delta_px']==r['delta_px']]}
        for r in scenes if not r['success']]
    write(output/'no_selected_scenes.json',no_selected)
    summary={'status':'COMPLETE_AWAITING_USER_VISUAL_REVIEW','scene_count':100,'view_count':207,
        'thresholds':aggregates,'default_upper_reach_ratio_unchanged':0.90,
        'formal_publication':False,'normal_recognition_enabled':False,'semantic_correctness':'PENDING_VISUAL_REVIEW',
        'unchanged_roi_regression_views':sum(r['unchanged_roi_regression_match'] is True for r in views if r['delta_px']==0)}
    write(output/'summary.json',summary)
    manual=['# ROIフォールバック目視確認（正式未反映）','','## 優先確認','',
        '画像端フォールバックはBookendマスクを除去しないため、Bookend/外側領域が候補になる可能性があります。usable=正解とは判定していません。',
        '新規Bookend重複・外側プロキシ・両側フォールバックを最優先に確認してください。','']
    unique={}
    for r in views:
        if r['delta_px']==0:unique[r['condition'],r['scene_id'],r['view']]=r
    ordered=sorted(unique.values(),key=lambda r:(not r['new_bookend_overlap'],not r['fallback_used'],r['scene_id'] not in FOCUS,r['condition'],r['scene_id'],r['view']))
    for r in ordered:
        folder=Path('cases')/r['condition']/f"scene_{r['scene_id']:04d}"/r['view']
        manual += [f"## {r['condition']} {r['scene_id']:04d} {r['view']}",'',
            f"ROI {r['roi_before']} → {r['roi_after']}; fallback={r['fallback_sides']}; Bookend overlap={r['bookend_overlap_px']} px; outer proxy={r['outside_bookend_outer_envelope_px']} px",'',
            f"left: {r['left_vertex_reason']}; right: {r['right_vertex_reason']}",'']
        manual += [f'- [{name}]({folder/name})' for name in NAMES]
        manual += [f'- [selected view: T / T−12px]({folder.parent/"selected_view_comparison.png"})','']
    (output/'manual_review.md').write_text('\n'.join(manual)+'\n',encoding='utf-8')
    report=['# Bookend頂点取得失敗：片側画像端フォールバック','','## 実装範囲','',
        '既存ソースを編集せず、storage_roi_boundary_fallback.pyを追加。旧create_roiを呼び、そのUNDETERMINED:bookend_vertexだけを回復する。',
        '左失敗→0、右失敗→実RGB幅W（xyxy half-open）。成功側の頂点Xと全選択条件はそのまま。両境界が画像端の場合BOTH_SIDES_FALLBACK、要目視確認。',
        '片側Bookend未検出は旧画像端処理を維持。両側Bookend未検出は既存UNDETERMINED:no_bookendを維持し、検出済みBookendの両側頂点失敗とは区別。',
        'ROI上下は既存_vertical_roiをそのまま呼ぶ。失敗前はROI=NoneでY未計算のため数値の新旧比較は不能。X範囲で対象Spineを選ぶ既存仕様も維持し、Y閾値やTukey処理は変更しない。',
        'Spine延長、方式Bの45px、Bookend非差引、15mm厚さ条件、planning、view選択は変更なし。通常認識にフォールバックを自動適用していない。',
        '', '## 実験・回帰','',
        '指定7sceneのWith/Withoutを先に実行し、失敗理由・成功側保持・失敗側端点・候補再現・held非延長を検証してから全条件へ進んだ。重点ケースの警告は目視採用可否ではなく診断として記録。',
        'TとT−12pxは同一の新2D/RGB-D幾何をdeep-copyして候補評価・planning・view選択まで独立実行。両方unusableの場合だけ保存済みview3を候補にする。',
        '新ROIなしの旧結果は前回upper-reach sweepの対応閾値を比較元とし、ソース/設定のSHA一致を事前検証。旧結果・元データへの書込みなし。','',
        '| condition | delta px | ROI回復view | 採用scene | usable view | scene回復 | scene悪化 | view変更 | view3要求/不足 | 新Bookend重複view |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in aggregates:
        report.append(f"| {a['condition']} | {a['delta_px']} | {a['roi_invalid_resolved_views']} | {a['selected_scenes']}/50 | {a['usable_views']}/{a['views']} | {a['recovered_scenes']} | {a['lost_scenes']} | {a['selected_view_changes']} | {a['view3_required']}/{a['missing_required_view3']} | {a['new_bookend_overlap_views']} |")
    report += ['', '## 解釈と限界','',
        'Bookend重複は実二値マスクとの重複。外側プロキシはBookendが存在する各行で左Bookend最外端より左、右Bookend最外端より右の領域。GTではなく疑義検出で、欠けたマスクやBookendのない行/側の正解性は不明。',
        'ROI拡張/usable回復を認識改善と断定しない。新規候補の混入・外側選択はsuspicious_cases.csvとmanual_review.mdで確認する。',
        'view選択後の既存三角形補正が延長領域へ再侵入する別問題もpostcorrection_extension_overlap_pxに保持し、変更しない。',
        '残るno selectedと全viewの理由はno_selected_scenes.json、採用変更/view3不足はscene_comparison.csv。',
        '', '## 安全性','',
        '正式結果・RGB-D・SAM3マスク・GT・CVAT・ROC・過去investigations・既存コードはSHA-256/ファイル集合を前後照合。protection_check.json参照。実機・ライブSAM3は起動していない。',
        '正式反映・通常閾値の変更なし。全結果はこの新規ディレクトリ内のみ。ユーザー目視確認待ちで停止。']
    (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return summary


def run(output):
    output=output.resolve()
    assert output.parent==(STOR/'investigations').resolve() and output.name.startswith('roi_boundary_fallback_')
    output.mkdir(parents=True,exist_ok=True)
    beforefile=output/'protected_before.json'
    print('[PROTECTION] snapshot before evaluation',flush=True)
    if not beforefile.exists():write(beforefile,upper.protection(output))
    before=read(beforefile)
    try:
        previous_hashes=read(UPPER/'protected_after.json')
        source_keys=[k for k in previous_hashes if k.endswith('.py') and k in before]
        mismatch=[k for k in source_keys if previous_hashes[k]!=before[k]]
        if mismatch:raise RuntimeError(f'Baseline source drift: {mismatch}')
        write(output/'baseline_provenance.json',{'compared_source_files':len(source_keys),'source_changes':mismatch,'reference':str(UPPER.relative_to(ROOT))})
        entries=upper.inventory()
        first=[e for e in entries if e[1] in FOCUS]
        rest=[e for e in entries if e[1] not in FOCUS]
        for number,entry in enumerate(first+rest,1):
            c,sid,_,_=entry
            print(f'[{"FOCUS" if sid in FOCUS else "ALL"} {number}/100] {c}/{sid:04d}',flush=True)
            evaluate_scene(output,entry)
            write(output/'progress.json',{'stage':'focus' if number<=len(first) else 'all','completed_scenes':number})
            if number==len(first):
                write(output/'focus_gate.json',{'passed':True,'scenes':len(first),
                    'functional_invariants_passed':True,'semantic_adoption':'NOT_APPROVED_PENDING_VISUAL_REVIEW'})
                print('[FOCUS FUNCTIONAL GATE PASSED] continuing full offline impact comparison',flush=True)
        summary=reports(output,entries)
        write(output/'progress.json',{'stage':'complete','scenes':100,'views':207,'thresholds':2})
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    except Exception:
        write(output/'error.json',{'traceback':traceback.format_exc(),'status':'FAILED_NO_PUBLICATION'})
        raise
    finally:
        print('[PROTECTION] snapshot after evaluation',flush=True)
        after=upper.protection(output)
        write(output/'protected_after.json',after)
        changed=[k for k in sorted(before.keys()|after.keys()) if before.get(k)!=after.get(k)]
        write(output/'protection_check.json',{'unchanged':not changed,'before_count':len(before),
            'after_count':len(after),'changed':changed})
        if changed:raise RuntimeError(f'Protected files changed: {changed}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STOR/'investigations'/f'roi_boundary_fallback_{datetime.now():%Y%m%d_%H%M%S}')
    run(parser.parse_args().output)
