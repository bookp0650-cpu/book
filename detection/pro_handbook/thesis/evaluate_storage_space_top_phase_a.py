"""Phase A ONLY: five saved views, stage tracing and bounded upper completion.

The 207-view scan reads existing masks only; it never recomputes recognition
for the full dataset. Formal publication and Phase B are not implemented.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import pickle
import shutil
import textwrap
import traceback
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from detection.pro_handbook.thesis import evaluate_storage_roi_boundary_fallback as e
from detection.pro_handbook.thesis import storage_space_top_completion as correction

p,base=e.p,e.base
ROOT,STOR=e.ROOT,e.STOR
REFERENCE=STOR/'investigations/roi_boundary_fallback_20261112_211809'
CASES=((8,'view2'),(4,'view2'),(18,'view2'),(29,'view1'),(40,'view2'))
WIDTHS=(0,5,10,20,45)
NAMES=('original_final_space_overlay.png','space_before_held_occlusion.png',
       'space_after_held_occlusion.png','space_before_candidate_filter.png',
       'space_after_candidate_filter.png','space_before_postcorrection.png',
       'space_after_postcorrection.png','corrected_final_space_overlay.png',
       'final_space_before_after.png','added_removed_region_overlay.png','diagnostic_contact_sheet.png')
read,write,csv=e.read,e.write,e.csv
RAW_EXTRACT=p.recognition.extract_space_candidates_by_obstacle_pairs


def caption(rgb,lines):
    lines=[part for line in lines for part in textwrap.wrap(str(line),108) or ['']]
    image=Image.new('RGB',(rgb.shape[1],rgb.shape[0]+28*len(lines)+12),(18,18,18))
    image.paste(Image.fromarray(np.asarray(rgb,np.uint8)),(0,0))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',18)
    draw=ImageDraw.Draw(image)
    for n,line in enumerate(lines):draw.text((10,rgb.shape[0]+8+n*28),line,font=font,fill=(245,245,245))
    return np.asarray(image)


def overlay(rgb,mask,roi,lines):
    image=rgb.copy();mask=np.asarray(mask,bool)
    image[mask]=(.42*image[mask]+.58*np.array([30,230,90])).astype(np.uint8)
    if roi:
        x1,y1,x2,y2=roi
        cv2.rectangle(image,(x1,y1),(x2-1,y2-1),(255,225,30),2)
    return caption(image,lines)


def measure(mask,roi,physical):
    mask=np.asarray(mask,bool)
    ys=np.flatnonzero(mask.any(1))
    count=cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)[0]-1
    return {'roi_top_y':None if roi is None else roi[1],
        'mask_top_y':int(ys[0]) if len(ys) else None,
        'top_gap_px':int(ys[0])-roi[1] if len(ys) and roi else None,
        'mask_y_max':int(ys[-1]) if len(ys) else None,
        'area_px':int(mask.sum()),'components':int(count),
        'obstacle_overlap_px':int((mask&physical).sum())}


def extract_trace(result,occlusion=None):
    original_cc=cv2.connectedComponentsWithStats
    calls=[]
    def capture(image,*args,**kw):
        value=original_cc(image,*args,**kw)
        calls.append({'input':np.asarray(image,bool).copy(),'labels':value[1].copy(),'stats':value[2].copy()})
        return value
    cv2.connectedComponentsWithStats=capture
    try:
        values=RAW_EXTRACT(result.residual,result.roi,result.obstacles,
            blocked_book_spine_indices=set(result.held_book_occlusion_metadata['held_book_spine_indices']),
            held_book_occlusion_mask=result.held_book_occlusion_mask if occlusion is None else occlusion,
            held_book_occlusion_policy=base.POLICIES['B'])
    finally:cv2.connectedComponentsWithStats=original_cc
    active=[q for q in values[3] if q['status']!='no_positive_rowwise_gap']
    assert len(active)==len(calls)
    return values,{q['pair_id']:call for q,call in zip(active,calls)}


def scan_saved_views(output):
    rows=[]
    for condition,sid,_,views in e.upper.inventory():
        scene=read(REFERENCE/'cases'/condition/f'scene_{sid:04d}'/'scene_results.json')
        selected=next(r['selected_view'] for r in scene['scenes'] if r['delta_px']==12)
        for view,shot in views.items():
            if not shot:continue
            folder=REFERENCE/'cases'/condition/f'scene_{sid:04d}'/view
            row=next(r for r in scene['views'] if r['delta_px']==12 and r['view']==view)
            with np.load(folder/'comparison_masks.npz') as z:
                mask=np.asarray(z['after_selected'],bool)
            ys=np.flatnonzero(mask.any(1));roi=row['roi_after']
            gap=None if not len(ys) or not roi else int(ys[0])-roi[1]
            postgap=None
            if view==selected:
                with np.load(REFERENCE/'selected_artifacts'/condition/f'scene_{sid:04d}'/'T_minus_12/selected_space_mask.npz') as z:
                    post=np.asarray(z['selected_space_mask'],bool)
                postys=np.flatnonzero(post.any(1))
                postgap=int(postys[0])-roi[1] if len(postys) else None
            rows.append({'condition':condition,'scene_id':sid,'view':view,'roi':roi,
                'pre_postcorrection_top_gap_px':gap,'actual_scene_selected':view==selected,
                'actual_selected_post_top_gap_px':postgap,
                'large_gap_screen_20px':gap is not None and gap>=20,
                'is_error':None,'semantic_status':'UNKNOWN_GAP_ALONE_IS_NOT_ERROR',
                'source_rgb':str((shot/'input_rgb.npy').relative_to(ROOT))})
    assert len(rows)==207
    csv(output/'saved_view_top_gap_scan.csv',rows)
    csv(output/'large_gap_screening.csv',sorted([r for r in rows if r['large_gap_screen_20px']],key=lambda r:-r['pre_postcorrection_top_gap_px']))
    write(output/'scan_summary.json',{'views':207,'new_recognition_runs':0,
        'large_gap_pre_count':sum(r['large_gap_screen_20px'] for r in rows),
        'selected_post_large_gap_count':sum(r['actual_selected_post_top_gap_px'] is not None and r['actual_selected_post_top_gap_px']>=20 for r in rows),
        'threshold_20px_is_screening_only':True})
    return rows


def run_variant(output,sid,view,shot,metadata,mode,enable_completion=True):
    folder=output/'cases/with_HeldBook'/f'scene_{sid:04d}'/view/mode
    folder.mkdir(parents=True)
    rgb=np.load(shot/'input_rgb.npy',allow_pickle=False)
    sp=p.recognition.load_npz(shot/'book_spine_masks.npz')
    en=p.recognition.load_npz(shot/'book_end_masks.npz')
    held=base._held_indices(read(shot/'storage_recognition_metadata.json'),'with_HeldBook')
    with (folder/'execution.log').open('w') as log,redirect_stdout(log),ExitStack() as stack:
        stack.enter_context(e.fallback.validation_roi_mode(held))
        ext=stack.enter_context(p.extension.validation_obstacle_extension(held))
        top=stack.enter_context(correction.validation_completion(ext,sp.masks,en.masks,held,enable_completion=enable_completion)) if mode=='corrected' else None
        stack.enter_context(e.upper.threshold_only(12))
        captured=stack.enter_context(p.diagnostic._capture_recognition_result())
        candidate,ev,_=base._evaluate_view(condition='with_HeldBook',view=view,shot=shot,
            policy_name=f'phaseA_{mode}',policy_value=base.POLICIES['B'],temp_root=folder/'geometry',scene_metadata=metadata)
        result=captured[0] if captured else None
        if result is None:raise RuntimeError('No 2D result')
        physical=np.any(ext['effective_masks'],axis=0)|np.any(sp.masks,axis=0)|np.any(en.masks,axis=0)
        pre=result.selected_space_mask.copy();post=pre.copy();post_status='NOT_REACHED_NO_GEOMETRY_OR_CLASSIFICATION'
        artifact={}
        if candidate.result is not None and candidate.decision is not None:
            base._persist_selected_artifacts(output_dir=output,condition='with_HeldBook',scene_id=sid,
                policy_name=f'{view}_{mode}_T12',candidate=candidate,summary=artifact)
            art=output/'selected_artifacts/with_HeldBook'/f'scene_{sid:04d}'/f'{view}_{mode}_T12'
            with np.load(art/'selected_space_mask.npz') as z:post=np.asarray(z['selected_space_mask'],bool)
            post_status='CANDIDATE_POSTCORRECTION_COMPUTED_NOT_YET_SCENE_SELECTED'
        if mode=='baseline':
            trace,calls=extract_trace(result)
            before_occ,before_calls=extract_trace(result,np.zeros_like(result.residual))
            assert np.array_equal(trace[2],result.final_labels)
        else:
            trace=top['baseline'];active=[q for q in trace[3] if q['status']!='no_positive_rowwise_gap']
            calls={q['pair_id']:c for q,c in zip(active,top['raw_calls'])}
            before_occ,before_calls=extract_trace(result,np.zeros_like(result.residual))
    chosen_pair=result.selected_space['obstacle_pair_id'] if result.selected_space else None
    pair=next((q for q in result.obstacle_pairs if q['pair_id']==chosen_pair),None)
    raw=calls[chosen_pair]['input'] if chosen_pair in calls else np.zeros_like(pre)
    raw_before=before_calls[chosen_pair]['input'] if chosen_pair in before_calls else np.zeros_like(pre)
    raw_union=np.zeros_like(pre)
    for call in calls.values():raw_union|=call['input']
    if mode=='corrected':
        completed_union=np.zeros_like(pre)
        for mask in top['completed_pair_masks']:completed_union|=mask
    else:completed_union=raw_union.copy()
    metrics={'condition':'with_HeldBook','scene_id':sid,'view':view,'mode':mode,
        'roi':result.roi,'selected_pair_id':chosen_pair,'selected_space_id':result.selected_space_id,
        'held_indices':sorted(held),'selected_pair_occlusion_applied':False if pair is None else pair['held_book_occlusion_applied'],
        'selected_pair_held_sides':[] if pair is None else pair.get('held_book_blocked_sides',[]),
        'pair_occlusion_removed_px':0 if pair is None else pair['held_book_occlusion_removed_area_px'],
        'pre':measure(pre,result.roi,physical),'post':measure(post,result.roi,physical),
        'candidate':ev,'post_status':post_status,'post_artifact':artifact,
        'source_shot':str(shot.relative_to(ROOT)),'original_rgb_sha256':base._sha256(shot/'input_rgb.npy'),
        'original_spine_sha256':base._sha256(shot/'book_spine_masks.npz'),
        'completion_logs':[] if top is None else top['corrections'],
        'completion_enabled':mode=='corrected' and enable_completion,
        'post_guard_logs':[] if top is None else top['postcorrection']}
    # Locate the first loss in the chosen pair, not a union from another space.
    components=[]
    if chosen_pair in calls:
        call=calls[chosen_pair]
        for label in range(1,len(call['stats'])):
            x,y,w,h,area=[int(v) for v in call['stats'][label]]
            components.append({'component':label,'bbox':[x,y,x+w,y+h],'area':area})
    metrics['raw_selected_pair_components']=components
    write(folder/'metrics.json',metrics)
    write(folder/'extension_logs.json',ext['logs'])
    write(folder/'obstacle_pairs.json',result.obstacle_pairs)
    write(folder/'candidate_filter.json',{'spaces':result.spaces,'rejected':result.rejected_spaces,'selection':result.final_space_selection})
    np.savez_compressed(folder/'stage_masks.npz',pre=pre,post=post,physical=physical,
        before_held=raw_before,after_held=raw,before_filter=completed_union,after_filter=result.final_labels>0,
        free_region=result.residual,held_front=result.held_book_front_mask,held_band=result.held_book_left_occlusion_band,
        extended_obstacles=np.any(ext['effective_masks'],axis=0))
    return {'result':result,'candidate':candidate,'metrics':metrics,'rgb':rgb,'pre':pre,'post':post,
        'physical':physical,'raw_before':raw_before,'raw':raw,'raw_union':completed_union,
        'effective':ext['effective_masks'],'sp':sp,'en':en}


def width_sweep(output,sid,view,shot,baseline):
    rows=[];pair_rows=[]
    rgb=baseline['rgb'];sp=baseline['sp'];en=baseline['en'];held=set(baseline['metrics']['held_indices'])
    for width in WIDTHS:
        with ExitStack() as stack:
            stack.enter_context(e.fallback.validation_roi_mode(held))
            stack.enter_context(p.extension.validation_obstacle_extension(held))
            stack.enter_context(correction.validation_occlusion_width(width))
            result=p.recognition.recognize_storage_space(rgb,sp,en,blocked_book_spine_indices=held,
                held_book_occlusion_policy=base.POLICIES['B'])
        m=measure(result.selected_space_mask,result.roi,baseline['physical'])
        row={'scene_id':sid,'view':view,'image_left_width_px':width,'image_right_extra_width_px':0,
            'selected_space_id':result.selected_space_id,'pair_id':None if result.selected_space is None else result.selected_space['obstacle_pair_id'],
            'selected_mask_equal_45':np.array_equal(result.selected_space_mask,baseline['pre']),**m,
            'usable':'NOT_REEVALUATED_WIDTH_ONLY_2D_DIAGNOSTIC'}
        rows.append(row)
        for pair in result.obstacle_pairs:
            if pair['held_book_occlusion_applied']:
                pair_rows.append({'scene_id':sid,'view':view,'image_left_width_px':width,
                    'pair_id':pair['pair_id'],'held_pair_sides':pair.get('held_book_blocked_sides',[]),
                    'removed_px':pair['held_book_occlusion_removed_area_px'],
                    'selected':row['pair_id']==pair['pair_id']})
    return rows,pair_rows


def render_case(folder,before,after):
    rgb=before['rgb'];roi=before['result'].roi
    def stage(name,mask,title,mode='baseline'):
        data=before if mode=='baseline' else after
        m=measure(mask,roi,data['physical'])
        image=overlay(rgb,mask,roi,[title,f"gap={m['top_gap_px']}px area={m['area_px']}px components={m['components']} obstacle_overlap={m['obstacle_overlap_px']}px",
            f"T-12px validation; usable={data['candidate'].usable}; upper-reach Ymax={data['metrics']['candidate'].get('selected_space_y_max')}"])
        p.save(folder/name,image)
        return image
    old=stage('original_final_space_overlay.png',before['post'],'BASELINE post-correction (NOT_REACHED if geometry failed)')
    stage('space_before_held_occlusion.png',before['raw_before'],'BASELINE chosen pair BEFORE held occlusion')
    stage('space_after_held_occlusion.png',before['raw'],'BASELINE chosen pair AFTER held occlusion')
    stage('space_before_candidate_filter.png',before['raw_union'],'BASELINE ALL raw pair components BEFORE filters')
    stage('space_after_candidate_filter.png',before['result'].final_labels>0,'BASELINE retained candidate union AFTER filters')
    stage('space_before_postcorrection.png',before['pre'],'BASELINE selected candidate BEFORE post-correction')
    stage('space_after_postcorrection.png',before['post'],'BASELINE candidate AFTER post-correction; check post_status')
    new=stage('corrected_final_space_overlay.png',after['post'],'CORRECTED candidate AFTER completion and guarded post-correction','corrected')
    p.save(folder/'final_space_before_after.png',p.ext_eval.pair_images(old,new))
    added=after['post']&~before['post'];removed=before['post']&~after['post']
    delta=rgb.copy();delta[added]=(30,235,80);delta[removed]=(255,40,180)
    p.save(folder/'added_removed_region_overlay.png',caption(delta,[
        f'GREEN=added {int(added.sum())}px; MAGENTA=removed {int(removed.sum())}px',
        f'Added obstacle overlap={int((added&after["physical"]).sum())}px; same original RGB']))
    stage('corrected_before_postcorrection.png',after['pre'],'CORRECTED selected candidate BEFORE guarded post-correction','corrected')
    stage('corrected_before_candidate_filter.png',after['raw_union'],'CORRECTED raw candidates BEFORE unchanged filters','corrected')
    stage('free_region.png',before['result'].residual,'BASELINE ROI residual; held band is PAIR-specific, not global')
    original_masks=p.recognition.overlay_masks(rgb,before['sp'].masks)
    p.save(folder/'original_sam_masks.png',caption(original_masks,['Original saved SAM3 masks; never changed']))
    p.save(folder/'extended_obstacles.png',caption(p.recognition.overlay_masks(rgb,before['effective']),['Tilted extended obstacles; unchanged basic extension']))
    thumbs=[]
    for name in ('original_sam_masks.png','extended_obstacles.png','free_region.png',*NAMES[:-1]):
        if name=='final_space_before_after.png':continue
        with Image.open(folder/name) as im:
            im.thumbnail((640,520));tile=Image.new('RGB',(640,520),(20,20,20));tile.paste(im,(0,0));thumbs.append(np.asarray(tile))
    while len(thumbs)%3:thumbs.append(np.zeros_like(thumbs[0]))
    sheet=np.concatenate([np.concatenate(thumbs[i:i+3],axis=1) for i in range(0,len(thumbs),3)],axis=0)
    p.save(folder/'diagnostic_contact_sheet.png',sheet)
    for name in NAMES:assert (folder/name).is_file(),folder/name


def run(output):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    assert output.parent==(STOR/'investigations').resolve() and output.name.startswith('space_top_phaseA_')
    output.mkdir(parents=True)
    print('[PROTECTION] hashing before Phase A',flush=True)
    before_hash=e.upper.protection(output);write(output/'protected_before.json',before_hash)
    try:
        prior=read(REFERENCE/'protected_after.json')
        common=before_hash.keys()&prior.keys();changes=[k for k in common if before_hash[k]!=prior[k]]
        assert not changes,changes
        write(output/'baseline_provenance.json',{'matched_files':len(common),'changes':changes})
        scan=scan_saved_views(output)
        rows=[];widths=[];pairs=[];scene_rows=[]
        for number,(sid,view) in enumerate(CASES,1):
            print(f'[PHASE A {number}/5] With {sid:04d}/{view}',flush=True)
            scene=STOR/'with_HeldBook'/f'scene_{sid:04d}'
            shot=p.previous._shot(scene,view)
            metadata=read(scene/'scene_metadata.json') if (scene/'scene_metadata.json').exists() else None
            baseline=run_variant(output,sid,view,shot,metadata,'baseline')
            old=REFERENCE/'cases/with_HeldBook'/f'scene_{sid:04d}'/view
            with np.load(old/'comparison_masks.npz') as z:
                assert np.array_equal(baseline['pre'],z['after_selected'])
                assert np.array_equal(baseline['result'].final_labels,z['accepted_labels'])
            oldev=next(r for r in read(old/'comparison.json')['views'] if r['delta_px']==12)
            for key in ('usable','upper_reach_valid','classification','plan_decision'):
                assert baseline['metrics']['candidate'][key]==oldev[key],(sid,key)
            need_completion=baseline['metrics']['post']['top_gap_px']>0 or baseline['metrics']['post_status'].startswith('NOT_REACHED')
            corrected=run_variant(output,sid,view,shot,metadata,'corrected',enable_completion=need_completion)
            assert baseline['result'].roi==corrected['result'].roi
            assert np.array_equal(baseline['effective'],corrected['effective'])
            assert np.array_equal(baseline['result'].held_book_occlusion_mask,corrected['result'].held_book_occlusion_mask)
            new=corrected['post'];oldpost=baseline['post']
            added=new&~oldpost;removed=oldpost&~new
            row={'scene_id':sid,'view':view,'roi':baseline['result'].roi,
                 'before_pre_gap_px':baseline['metrics']['pre']['top_gap_px'],
                 'before_post_gap_px':baseline['metrics']['post']['top_gap_px'],
                 'after_pre_gap_px':corrected['metrics']['pre']['top_gap_px'],
                 'after_post_gap_px':corrected['metrics']['post']['top_gap_px'],
                 'added_px':int(added.sum()),'removed_px':int(removed.sum()),
                 'added_obstacle_overlap_px':int((added&corrected['physical']).sum()),
                 'before_post_obstacle_overlap_px':baseline['metrics']['post']['obstacle_overlap_px'],
                 'after_post_obstacle_overlap_px':corrected['metrics']['post']['obstacle_overlap_px'],
                 'before_usable':baseline['candidate'].usable,'after_usable':corrected['candidate'].usable,
                 'before_upper_reach_ymax':baseline['metrics']['candidate']['selected_space_y_max'],
                 'after_upper_reach_ymax':corrected['metrics']['candidate']['selected_space_y_max'],
                 'occlusion_applied':baseline['metrics']['selected_pair_occlusion_applied'],
                 'held_indices':baseline['metrics']['held_indices'],
                 'status':'PHASE_A_VISUAL_REVIEW_REQUIRED_NOT_GT_VERIFIED'}
            assert not row['added_obstacle_overlap_px'],row
            folder=output/'cases/with_HeldBook'/f'scene_{sid:04d}'/view
            render_case(folder,baseline,corrected)
            write(folder/'comparison.json',row)
            a,b=width_sweep(output,sid,view,shot,baseline);widths+=a;pairs+=b
            # Provisional selection only: untouched sibling views retain their
            # saved T-12 candidates. This is NOT a complete scene re-evaluation.
            candidates={}
            for sibling in p.VIEWS:
                saved=REFERENCE/'cases/with_HeldBook'/f'scene_{sid:04d}'/sibling/'checkpoint.pkl'
                if saved.exists():
                    with saved.open('rb') as f:candidates[sibling]=pickle.load(f)['candidates'][12]
            oldsel,oldreq,_=p.choose_views(candidates)
            candidates[view]=corrected['candidate']
            selected,required,why=p.choose_views(candidates)
            scene_rows.append({'scene_id':sid,'before_selected_view':None if oldsel is None else oldsel.label,
                'provisional_selected_view':None if selected is None else selected.label,
                'before_view3_required':oldreq,'provisional_view3_required':required,
                'selection_reason':why,'scope':'ONLY_TARGET_VIEW_RECOMPUTED_SIBLINGS_CACHED_NOT_PHASE_B'})
            rows.append(row)
            write(output/'progress.json',{'phase':'A','completed_focus_views':number,'total_focus_views':5})
        csv(output/'comparison.csv',rows);csv(output/'occlusion_width_comparison.csv',widths)
        csv(output/'held_pair_width_details.csv',pairs);csv(output/'provisional_scene_selection.csv',scene_rows)
        write(output/'summary.json',{'status':'PHASE_A_COMPLETE_AWAITING_USER_REVIEW','focus_view_count':5,
            'saved_view_scan_count':207,'full_dataset_recognition_rerun':False,'phase_B_executed':False,
            'upper_reach_validation_delta_px':12,'default_ratio_unchanged':0.90,
            'main_image_left_occlusion_width_px':45,'image_right_extra_width_px':0,
            'user_right_side_definition':'saved_RGB_image_right','focus_occlusion_caused_count':sum(r['occlusion_applied'] for r in rows),
            'post_gap_reduced_views':sum(r['after_post_gap_px']<r['before_post_gap_px'] for r in rows),
            'new_obstacle_overlap_px':sum(r['added_obstacle_overlap_px'] for r in rows),
            'rows':rows,'formal_publication':False})
        manual=['# Phase A: 目視確認待ち（Phase B禁止）','','全207viewの新方式再評価・正式反映は実施していません。','',
            'まずfinal_space_before_after.pngとadded_removed_region_overlay.pngを確認してください。',
            '緑は追加、マゼンタは削除。ROI上端への距離だけで正解とは判断していません。',
            '0008は境界の存在する行で分断されており、障害物を越えて強制接続していません。',
            '0004のbaselineは幾何処理未到達のためpost画像はpre候補の参考表示です。',
            '0018/0029は旧case画像が補正前で、旧scene採用後は既に上端へ到達していました。','']
        for sid,view in CASES:
            folder=Path('cases/with_HeldBook')/f'scene_{sid:04d}'/view
            manual += [f'## With {sid:04d}/{view}','']+[f'- [{name}]({folder/name})' for name in NAMES]+['']
        (output/'manual_review.md').write_text('\n'.join(manual)+'\n',encoding='utf-8')
        report=['# ROI画像上端欠損：Phase A','','## 原因の切り分け','',
            '指定5viewの選択pairは全て非把持隣接。45pxの適用/削除画素は全て0。0040は把持検出自体が空。',
            '0004/0018/0029/0040は一方の実Spine境界が画像上端側で欠け、既存Spine延長は長距離上限（高さ25%）で上方向を拒否。候補生成は片側境界不在行をスキップする。既存の候補境界外挿も画像下端専用で、画像上端は補完しない。',
            '0008は両側境界がROI上端に存在するがpair自由領域が分断。下側の最大有効連結成分が選択される。上部の別成分や障害物を越えた強制接続はしない。baseline/metrics.jsonのraw_selected_pair_componentsを参照。',
            '候補フィルタは成分単位の採否で、採用成分の上端画素を切り取ってはいない。',
            '既存の三角形補正は加算処理で削除0。0018/0029の旧scene採用後マスクは既にROI上端に到達し、指定case画像（補正前）との表示段階差がある。0018はその補正に障害物重複65pxもあった。',
            '', '## 座標と遮蔽','',
            '今回の上端は画像minY。upper-reachは候補maxY>=中央値参照−許容gapであり別指標。T−12pxは検証スコープ内のみ。',
            'コード注記では実空間右側=画像左側。実機確認はしていない。ユーザー回答に従い「右」は保存RGB右側と明記。画像右側追加幅は現状も0、画像左側0/5/10/20/45pxを候補生成のみで比較した。main比較は45pxのまま。',
            '幅比較は参考2D比較でありplanningまでの再評価を伴わない。採用maskが45pxと同じか、隣接pairでどの向きに何px削れたかをCSV保存。正式な幅推奨は出さない。',
            '', '## 最小変更','',
            '新規storage_space_top_completion.pyの検証contextのみ。原SAM・ROIフォールバック・頂点/上下端制約・Spine延長・候補フィルタ/順位関数・物理幅/planning/view選択は未変更。',
            '旧post補正で既にROI上端へ到達するviewには候補上端補完を適用しない。0018/0029は候補生成を変えず、postの衝突guardだけを検証する。',
            '片側だけ上端境界が欠けたpairに限り、既存の安定したSpine側辺fitを候補境界として外挿。両側不明・不安定fit・長すぎる距離は拒否。最大ROI高さ50%かつ観測高さ以下、幅は観測seed最大幅2倍以内という検証用上限。25%観測高さを超えた外挿は警告する。これはSpine障害物の延長上限を変更する処理ではない。',
            '傾斜したpair包絡内、ROI内、全Spine/Bookend/把持/延長障害物と衝突しない画素だけを、元成分に連結する場合に追加。画像上端まで無条件に満たさない。既存フィルタ/最終候補選択・RGB-D幾何・T−12・分類・planningはその後再実行。',
            '選択後三角形補正にも追加画素限定の衝突/分断guardを付け、元maskを削除せず、障害物に重なる補正追加だけを取り除く。基準側はguardなしの旧処理で比較する。',
            '', '| scene/view | old pre gap | old post gap | new post gap | added | removed | new obstacle overlap | usable before→after |',
            '|---|---:|---:|---:|---:|---:|---:|---|']
        for r in rows:report.append(f"| {r['scene_id']:04d}/{r['view']} | {r['before_pre_gap_px']} | {r['before_post_gap_px']} | {r['after_post_gap_px']} | {r['added_px']} | {r['removed_px']} | {r['added_obstacle_overlap_px']} | {r['before_usable']}→{r['after_usable']} |")
        report += ['', '## 範囲と限界','',
            '全207viewは保存済み候補maskの上端gapと実際の採用後gapを読むスクリーニングだけ。20px閾値は見直し順の指標で誤検出ラベルではない。GT/実物の空き領域の正解を意味しない。',
            '上端の実物空き領域はRGBとSAM輪郭も併せて目視確認が必要。特に長い外挿はマスク未検出物体を保証できず、正解GTなしに改善と断定しない。',
            'scene選択は対象viewのみ新結果、兄弟viewは既存T−12候補のキャッシュという暫定比較。全sceneの新方式結果ではなく、Phase Bは未実施。',
            '元RGB-D・マスク・GT/CVAT・正式ログ・過去調査・ROC・既存ソースのSHAは前後照合しprotection_check.json保存。新規撮影/実機/ライブSAM3なし。',
            '正式反映・通常閾値変更なし。ユーザー目視承認待ちで停止。']
        (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        write(output/'progress.json',{'phase':'A','status':'COMPLETE_AWAITING_USER_REVIEW','focus_views':5,'phase_B':False})
    except Exception:
        write(output/'error.json',{'traceback':traceback.format_exc(),'formal_publication':False});raise
    finally:
        print('[PROTECTION] hashing after Phase A',flush=True)
        after=e.upper.protection(output);write(output/'protected_after.json',after)
        changed=[k for k in sorted(before_hash.keys()|after.keys()) if before_hash.get(k)!=after.get(k)]
        write(output/'protection_check.json',{'unchanged':not changed,'before_count':len(before_hash),'after_count':len(after),'changed':changed})
        if changed:raise RuntimeError(f'Protected files changed: {changed}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STOR/'investigations'/f'space_top_phaseA_{datetime.now():%Y%m%d_%H%M%S}')
    run(parser.parse_args().output)
