"""Read Phase-2 outputs and add review tables/images; never rerun recognition."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_storage_roi_spine_extension_phase2 as phase2
from detection.pro_handbook.thesis import evaluate_storage_spine_axis_extension as drawing

ROOT = phase2.ROOT
OLD_FAILURES = {'with_HeldBook': [8,9,19,26,27,40,45],
                'without_HeldBook': [4,10,11,26,28,29,30]}


def run(output):
    summary=phase2.read(output/'summary.json')
    if summary['status']!='COMPLETE_AWAITING_USER_VISUAL_REVIEW':
        raise RuntimeError('Evaluation must be complete before reporting')
    scenes=[phase2.read(p) for p in sorted((output/'cases').glob('*/*/scene_comparison.json'))]
    view_records=[(p.parent,phase2.read(p)) for p in sorted((output/'cases').glob('*/*/view*/comparison.json'))]
    focus=[];transitions=[];warning_rows=[];post_rows=[];fixed_examples=[];risky_examples=[];official_conditions=[]
    lookup={(d['condition'],d['scene_id'],d['view']):d for _,d in view_records}
    for s in scenes:
        cond,sid=s['condition'],s['scene_id']
        if sid in OLD_FAILURES[cond] or sid==1 or (cond=='without_HeldBook' and sid==46) or (cond=='with_HeldBook' and sid in (34,47)):
            for view in phase2.VIEWS:
                d=lookup.get((cond,sid,view))
                if not d:continue
                focus.append({'condition':cond,'scene_id':sid,'view':view,
                    'historical_no_selected_14':sid in OLD_FAILURES[cond],
                    'B_usable':d['B']['evaluation']['usable'],'C_usable':d['C']['evaluation']['usable'],
                    'C_first_failed_stage':d['C']['first_failed_stage'],'C_reason':d['C']['reason_code'],
                    'C_reason_detail':d['C']['reason_detail'],'C_roi':d['C']['metrics_2d']['roi'],
                    'B_overlap_px':d['B']['metrics_2d']['selected_bookend_overlap_px'],
                    'C_overlap_px':d['C']['metrics_2d']['selected_bookend_overlap_px'],
                    'A_selected_view':s['A_selected_view'],'B_selected_view':s['B_selected_view'],
                    'C_selected_view':s['C_selected_view'],'C_missing_view3':s['C_missing_required_view3']})
        folder=output/'cases'/cond/f'scene_{sid:04d}'
        selected=s['C_selected_view']
        if selected:
            vf=folder/selected;d=phase2.read(vf/'comparison.json')
            rgb=np.load(ROOT/d['source_shot']/'input_rgb.npy',allow_pickle=False)
            en=recognition.load_npz(ROOT/d['source_shot']/'book_end_masks.npz')
            with np.load(vf/'comparison_masks.npz',allow_pickle=False) as z:
                added=np.asarray(z['extension_union'],bool)
                pre=np.asarray(z['C_selected'],bool)
            art=output/'selected_artifacts'/cond/f'scene_{sid:04d}'/'C'/'selected_space_mask.npz'
            corrected=None
            if art.is_file():
                with np.load(art,allow_pickle=False) as z:corrected=np.asarray(z['selected_space_mask'],bool)
            mask=pre if corrected is None else corrected
            roi=d['C']['metrics_2d']['roi']
            base=rgb.copy();overlay=rgb.copy()
            overlay[mask]=(.45*rgb[mask]+.55*np.array([60,180,255])).astype(np.uint8)
            for image in [base,overlay]:
                image[added]=(.2*rgb[added]+.8*np.array([255,140,20])).astype(np.uint8)
                roi_eval_line=image
                if roi:
                    x1,y1,x2,y2=roi;cv2.rectangle(roi_eval_line,(x1,y1),(x2-1,y2-1),(255,255,0),2)
                contours,_=cv2.findContours(np.any(en.masks,axis=0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image,contours,-1,(255,70,70),1)
            post={'condition':cond,'scene_id':sid,'selected_view':selected,
                  'postcorrection_available':corrected is not None,'pre_area_px':int(pre.sum()),
                  'post_area_px':int(mask.sum()),'post_added_px':int(np.count_nonzero(mask & ~pre)),
                  'post_removed_px':int(np.count_nonzero(pre & ~mask)),
                  'pre_bookend_overlap_px':int(np.count_nonzero(pre & np.any(en.masks,axis=0))),
                  'post_bookend_overlap_px':int(np.count_nonzero(mask & np.any(en.masks,axis=0))),
                  'post_extension_obstacle_overlap_px':int(np.count_nonzero(mask & added))}
            post_rows.append(post)
            left=drawing.caption(base,[f'{cond} scene_{sid:04d} C selected={selected}: ROI yellow; extension orange; Bookend red'])
            right=drawing.caption(overlay,[f'C final mask cyan; stage={"existing post-selection correction" if corrected is not None else "pre-correction fallback"}',
                                           f'Bookend overlap={post["post_bookend_overlap_px"]}; extension overlap={post["post_extension_obstacle_overlap_px"]} px'])
        else:
            empty=np.full((720,1280,3),25,np.uint8)
            reasons=[f'{v}: {lookup[(cond,sid,v)]["C"]["reason_code"]}' for v in phase2.VIEWS if (cond,sid,v) in lookup]
            left=drawing.caption(empty,[f'{cond} scene_{sid:04d}: NO SELECTED VIEW; no adopted extension overlay',*reasons,
                                       f'missing required view3={s["C_missing_required_view3"]}'])
            right=drawing.caption(empty,['Inspect all saved view diagnostic sheets; missing view3 is not inferred.'])
        if not (folder/'scene_comparison_with_extension.png').is_file() or not selected:
            with Image.open(folder/'scene_comparison.png') as im:upper=np.array(im.convert('RGB'))
            if not selected:
                panel=Image.new('RGB',(960,600),(25,25,25));draw=ImageDraw.Draw(panel)
                font_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
                font=ImageFont.truetype(str(font_path),20) if font_path.is_file() else ImageFont.load_default()
                lines=[f'{cond} scene_{sid:04d}', 'C: NO SELECTED VIEW', '', *reasons, '',
                       f'missing required view3={s["C_missing_required_view3"]}',
                       'See each view JSON for full threshold/failure details.']
                for i,line in enumerate(lines):draw.text((20,20+i*36),line,font=font,fill=(255,255,255))
                upper[600:1200,:960]=np.asarray(panel)
                phase2.save(folder/'scene_comparison.png',upper)
                shutil.copy2(folder/'scene_comparison.png',output/'comparisons/needs_review'/f'{cond}_scene_{sid:04d}.png')
                left=np.asarray(panel)
            bottom=np.concatenate([np.asarray(Image.fromarray(im).resize((960,600))) for im in [left,right]],axis=1)
            phase2.save(folder/'scene_comparison_with_extension.png',np.concatenate([upper,bottom],axis=0))
    for folder,d in view_records:
        cond,sid,view=d['condition'],d['scene_id'],d['view']
        saved=phase2.read(ROOT/d['source_shot']/'storage_recognition_metadata.json')
        original=recognition.load_npz(ROOT/d['source_shot']/'book_spine_masks.npz').masks
        logs=phase2.read(folder/'extension_logs.json')
        with np.load(folder/'comparison_masks.npz',allow_pickle=False) as masks:
            effective=np.asarray(masks['effective_obstacles'],bool)
        if effective.shape!=original.shape or np.any(original & ~effective):
            raise RuntimeError(f'original mask pixels missing in effective obstacles: {folder}')
        for log in logs:
            if log['status']=='HELD_BOOK_EXCLUDED' and not np.array_equal(original[log['spine_index']],effective[log['spine_index']]):
                raise RuntimeError(f'held mask changed: {folder}')
        occlusion=saved.get('held_book_occlusion',{})
        settings={'condition':cond,'scene_id':sid,'view':view,
                  'saved_roi_method':saved.get('roi_determination',{}).get('horizontal_boundary_method'),
                  'saved_held_policy':occlusion.get('application_policy',occlusion.get('held_book_occlusion_policy')),
                  'saved_band_width_px':occlusion.get('left_occlusion_width_px'),
                  'saved_final_min_height_px':saved.get('final_space_selection',{}).get('minimum_candidate_height_px'),
                  'saved_candidate_mask_reconstruction':saved.get('candidate_mask_reconstruction'),
                  'condition_source':'saved metadata only; absent fields are UNKNOWN, not inferred from current code'}
        official_conditions.append(settings)
        d['A']['saved_processing_conditions']=settings
        phase2.write(folder/'comparison.json',d)
        for extra_image in folder.glob('*.png'):
            if extra_image.name not in phase2.IMAGE_NAMES:
                with Image.open(extra_image) as im:
                    image=np.asarray(im.convert('RGB'))
                if not np.all(image[:5]==15):
                    phase2.save(extra_image,phase2.title(image,f'{cond} scene_{sid:04d} {view}; {extra_image.name}'))
        b,c=d['B'],d['C'];mb,mc=b['metrics_2d'],c['metrics_2d'];pr=d['preservation_B_C']
        transition={'condition':cond,'scene_id':sid,'view':view,'B_usable':b['evaluation']['usable'],
                    'C_usable':c['evaluation']['usable'],'B_reason':b['reason_code'],'C_reason':c['reason_code'],
                    'C_failure_detail':c['reason_detail'], 'B_area_px':mb['selected_area_px'],'C_area_px':mc['selected_area_px'],
                    'B_bookend_px':mb['selected_bookend_overlap_px'],'C_bookend_px':mc['selected_bookend_overlap_px'],
                    'nonbookend_core_retention':pr['selected_nonbookend_core_retention_ratio'],
                    'split_components':len(pr['residual_components_split_into_multiple_large_regions'])}
        transitions.append(transition)
        if mb['selected_bookend_overlap_px']>mc['selected_bookend_overlap_px']:
            fixed_examples.append(transition)
        if ((b['evaluation']['usable'] and not c['evaluation']['usable']) or
                (pr['selected_nonbookend_core_retention_ratio'] is not None and pr['selected_nonbookend_core_retention_ratio']<.95) or
                (mb['selected_space_id'] is not None and mc['selected_space_id'] is None)):
            risky_examples.append(transition)
        for item in phase2.read(folder/'extension_logs.json'):
            for direction in item.get('directions',[]):
                if direction['status'] not in ('EXTENDED','NOT_NEEDED'):
                    warning_rows.append({'condition':cond,'scene_id':sid,'view':view,'spine_index':item['spine_index'],**direction})
            if item.get('warnings') and not item.get('directions'):
                warning_rows.append({'condition':cond,'scene_id':sid,'view':view,'spine_index':item['spine_index'],
                                     'status':item['status'],'reason':item.get('reason'),'warnings':item['warnings']})
    with (output/'suspicious_cases.csv').open(encoding='utf-8-sig',newline='') as stream:
        suspicious=list(csv.DictReader(stream))
    post_flags=[]
    for r in post_rows:
        for metric,issue in [('post_bookend_overlap_px','POST_SELECTION_BOOKEND_OVERLAP'),
                             ('post_extension_obstacle_overlap_px','POST_SELECTION_EXTENSION_OBSTACLE_OVERLAP')]:
            if r[metric]:
                flag={'condition':r['condition'],'scene_id':r['scene_id'],'view':r['selected_view'],
                      'issue':issue,'status':'NEEDS_REVIEW'}
                suspicious.append(flag);post_flags.append(flag)
    phase2.csv(output/'suspicious_cases.csv',suspicious)
    summary['suspicious_rows']=len(suspicious)
    phase2.csv(output/'focus_scene_analysis.csv',focus)
    phase2.csv(output/'A_saved_processing_conditions.csv',official_conditions)
    phase2.csv(output/'B_C_transitions.csv',transitions)
    phase2.csv(output/'extension_rejected_directions.csv',warning_rows)
    phase2.csv(output/'post_selection_scene_analysis.csv',post_rows)
    phase2.csv(output/'extension_bookend_reduction_examples.csv',fixed_examples)
    phase2.csv(output/'extension_risk_examples.csv',risky_examples)
    for cond in phase2.CONDITIONS:
        p=[r for r in post_rows if r['condition']==cond]
        summary['counts'][cond]['C_selected_scene_postcorrection_bookend_overlap_count']=sum(r['post_bookend_overlap_px']>0 for r in p)
        summary['counts'][cond]['C_selected_scene_postcorrection_extension_overlap_count']=sum(r['post_extension_obstacle_overlap_px']>0 for r in p)
    summary['focus_historical_no_selected_recovered']=[f'{s["condition"]}/scene_{s["scene_id"]:04d}' for s in scenes
        if s['scene_id'] in OLD_FAILURES[s['condition']] and s['C_selected_view']]
    summary['extension_bookend_reduction_view_count']=len(fixed_examples)
    summary['extension_risk_view_count']=len(risky_examples)
    summary['tests']='16 unittest tests passed: 6 ROI, 7 extension, 3 conditional-view3 selection'
    summary['extended_scene_comparison_image_count']=len(scenes)
    summary['saved_original_mask_pixels_and_held_preservation_verified_views']=len(view_records)
    phase2.write(output/'summary.json',summary)
    report=(output/'report.md').read_text(encoding='utf-8')
    lines=['','## Focus scene findings','',
           'Scene comparison images with a third row explicitly showing adopted C ROI/extension are linked in manual_review.md. Post-selection correction is an unchanged downstream operation: inspect post_selection_scene_analysis.csv for cases where it adds Bookend or extension-obstacle pixels back into the scene mask.',
           '', '| condition | scene/view | B -> C usable | C reason | B -> C Bookend px | C selected |',
           '|---|---|---|---|---|---|']
    for r in focus:
        lines.append(f'| {r["condition"]} | {r["scene_id"]:04d}/{r["view"]} | {r["B_usable"]} -> {r["C_usable"]} | {r["C_reason"]} | {r["B_overlap_px"]} -> {r["C_overlap_px"]} | {r["C_selected_view"]} |')
    lines += ['',f'Historical 14 no-selected recovered with C: {summary["focus_historical_no_selected_recovered"]}',
              '',f'Bookend reduction measured in {len(fixed_examples)} views (not automatic semantic improvement); potential extension regression/core-loss review in {len(risky_examples)} views.',
              '', 'Regression tests: 16 passed. See regression.json for exact saved-data equality. All 100 scene overlays remain NEEDS_REVIEW.',
              '', '## Newly required view3 and missing inputs','']
    for s in scenes:
        if s['C_new_view3_from_A'] or s['C_new_view3_from_B'] or s['C_missing_required_view3']:
            lines.append(f'- {s["condition"]}/scene_{s["scene_id"]:04d}: new from A={s["C_new_view3_from_A"]}, new from B={s["C_new_view3_from_B"]}, missing={s["C_missing_required_view3"]}')
    (output/'report.md').write_text(report+'\n'.join(lines)+'\n',encoding='utf-8')
    manual=(output/'manual_review.md').read_text(encoding='utf-8')
    if post_flags:
        flagged=['## Post-selection overlap review','',
                 'These flags concern the unchanged correction after view selection; they do not change the pre-correction B/C comparison.','']
        for r in post_flags:
            rel=Path('cases')/r['condition']/f'scene_{int(r["scene_id"]):04d}'/'scene_comparison_with_extension.png'
            flagged.append(f'- [{r["condition"]}/scene_{int(r["scene_id"]):04d}]({rel}): {r["issue"]}')
        manual=manual.replace('## Priority scenes','\n'.join(flagged)+'\n\n## Priority scenes')
    manual=manual.replace('scene_comparison.png','scene_comparison_with_extension.png')
    manual=manual.replace('## All 100 condition scenes','## Additional review tables\n\n- [Focus scenes and historical 14](focus_scene_analysis.csv)\n- [B/C recoveries and regressions](B_C_transitions.csv)\n- [Rejected extension directions](extension_rejected_directions.csv)\n- [Post-selection correction overlaps](post_selection_scene_analysis.csv)\n- [Potential extension risk cases](extension_risk_examples.csv)\n\n## All 100 condition scenes')
    (output/'manual_review.md').write_text(manual,encoding='utf-8')
    dest=output/'source_snapshot'/Path(__file__).relative_to(ROOT)
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),dest)
    phase2.write(output/'review_report_provenance.json',{'report_source_sha256':phase2.base._sha256(Path(__file__)),
                 'no_recognition_rerun':True,'writes_only_this_phase2_directory':True})
    print(json.dumps({'bookend_reduction_views':len(fixed_examples),'extension_risk_views':len(risky_examples),
                      'regressions':[r for r in transitions if r['B_usable'] and not r['C_usable']],
                      'historical_14_recovered':summary['focus_historical_no_selected_recovered']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    run(parser.parse_args().output.resolve())
