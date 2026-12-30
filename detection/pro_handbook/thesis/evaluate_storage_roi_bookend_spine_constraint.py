"""Phase 1 only: seven representative saved views, then manual review."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

import offline_100test_storage_space_sam3 as recognition
from detection.pro_handbook.thesis import evaluate_storage_roi_inner_boundary as previous
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as base
from detection.pro_handbook.thesis import storage_roi_bookend_spine_constraint as method

ROOT=Path(__file__).resolve().parents[3]
STOR=ROOT/'captures/thesis/stor'
REFERENCES=[STOR/'investigations'/name for name in (
    'roi_four_point_phase1_20261112_042517','roi_spine_contact_phase1_20261112_164759',
    'roi_spine_contact_diagnostics_20261112_175826')]
CASES=[
 ('without_HeldBook',46,'view1','mandatory; left pentagon and normal right quadrilateral; top-left / bottom-right'),
 ('with_HeldBook',34,'view1','mandatory; occlusion-shaped five/nine-vertex contours; bottom-left / top-right'),
 ('with_HeldBook',47,'view1','mandatory saved view; intermediate fifth vertex; normal right quadrilateral'),
 ('with_HeldBook',47,'view2','mandatory all saved views of With 0047; six vertices and single Bookend'),
 ('without_HeldBook',46,'view3','additional clipped/irregular contour: 13 vertices on right; visibility limitation'),
 ('with_HeldBook',1,'view1','normal comparison with held book; bottom-selected Bookend corners'),
 ('without_HeldBook',1,'view1','paired Without comparison; bottom-selected Bookend corners'),
]


def write_json(path,value):base._write_json(path,value)
def read_json(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,array):Image.fromarray(np.asarray(array,np.uint8)).save(path)
def hashes(paths):
    return {str(p.relative_to(ROOT)):base._sha256(p) for root in paths for p in sorted(root.rglob('*')) if p.is_file()}
def panel(rgb,lines):
    canvas=Image.new('RGB',(rgb.shape[1]+670,max(rgb.shape[0],25+18*len(lines))),(20,20,20))
    canvas.paste(Image.fromarray(rgb),(0,0));draw=ImageDraw.Draw(canvas)
    for i,line in enumerate(lines):draw.text((rgb.shape[1]+10,10+i*18),str(line),fill=(245,245,245))
    return np.asarray(canvas)
def line_roi(img,roi,color):
    if roi:
        x1,y1,x2,y2=roi;cv2.rectangle(img,(x1,y1),(x2-1,y2-1),color,2)
def contour(img,mask,color):
    cs,_=cv2.findContours(np.asarray(mask,np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img,cs,-1,color,2)


def images(folder,rgb,spines,ends,result,old_roi,four_roi,contact_roi):
    vertices_img=rgb.copy();constraints=rgb.copy();selected_img=rgb.copy()
    lines_v=['BOOKEND POLYGON VERTICES: all coordinates are source RGB pixels',
             'blue=all polygon vertices; L/R labels are Bookend side']
    lines_c=['SPINE ENDPOINT CONSTRAINT', 'green=eligible; red=excluded; cyan=adjacent spine',
             'cyan horizontal lines=spine top/bottom; dashed blue=tolerance bands']
    lines_s=['SELECTED BOOKEND POINT / ROI','yellow=selected Bookend vertex and ROI',
             'ROI status is independent of candidate generation success']
    for side in ('left','right'):
        detail=result.roi_determination.get(side+'_book_end_boundary')
        if detail is None:
            lines_s.append(f'{side}: image edge, no Bookend in saved view');continue
        end_mask=ends.masks[detail['book_end_index']]
        for img in (vertices_img,constraints,selected_img):contour(img,end_mask,(255,100,100))
        label=side[0].upper();verts=detail.get('vertices',[])
        lines_v += [f'{side}: {detail.get("extraction",{}).get("vertex_count")} vertices']
        lines_c += [f'{side}: spine={detail.get("spine_index")} y={detail.get("spine_y_top")}..{detail.get("spine_y_bottom")}',
                    f'  Y tolerance={detail.get("endpoint_y_tolerance_px")} px']
        if 'spine_index' in detail:
            sm=spines.masks[detail['spine_index']];contour(constraints,sm,(0,255,255))
            bx=detail['spine_bbox_xyxy'];t=detail['endpoint_y_tolerance_px']
            for y in (detail['spine_y_top'],detail['spine_y_bottom']):
                cv2.line(constraints,(max(0,bx[0]-35),y),(min(rgb.shape[1]-1,bx[2]+35),y),(0,255,255),2)
                for yy in (int(y-t),int(y+t)):
                    if 0<=yy<rgb.shape[0]:
                        for x in range(max(0,bx[0]-35),min(rgb.shape[1]-1,bx[2]+35),15):
                            cv2.line(constraints,(x,yy),(min(x+7,rgb.shape[1]-1),yy),(70,140,255),1)
        for v in verts:
            x,y=v['point'];name=f'{label}{v["id"]}'
            cv2.circle(vertices_img,(x,y),6,(60,130,255),-1)
            cv2.putText(vertices_img,name,(max(0,min(x+7,rgb.shape[1]-55)),max(15,min(y+18,rgb.shape[0]-5))),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
            color=(60,255,70) if v['eligible'] else (255,60,60)
            cv2.circle(constraints,(x,y),6,color,-1)
            cv2.putText(constraints,name,(max(0,min(x+6,rgb.shape[1]-55)),max(15,min(y+18,rgb.shape[0]-5))),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
            lines_v.append(f'{name}: ({x},{y}) X rank asc={v.get("x_rank_ascending")}')
            reasons=','.join(v['rejection_reasons']) or 'endpoint supported'
            lines_c.append(f'{name}: ({x},{y}) {reasons}')
        lines_s += [f'{side}: {detail["status"]} point={detail.get("selected_point")}',
                    f'  {detail.get("reason")}']
        if detail.get('selected_point'):
            x,y=detail['selected_point'];cv2.circle(selected_img,(x,y),12,(255,255,0),3)
            cv2.line(selected_img,(x,0),(x,rgb.shape[0]-1),(255,255,0),2)
            cv2.putText(selected_img,f'{label}{detail["selected_vertex_id"]} ({x},{y})',(max(0,min(x-55,rgb.shape[1]-180)),max(25,min(y+35,rgb.shape[0]-10))),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,0),2)
    line_roi(selected_img,result.roi,(255,255,0))
    lines_s += [f'new ROI={result.roi}',f'ROI error={result.roi_error}',
                f'candidate count={len(result.spaces)}; final ID={result.selected_space_id}',
                'Human correctness: PENDING VISUAL REVIEW']
    comparison=rgb.copy()
    for roi,color in ((old_roi,(255,70,70)),(four_roi,(255,60,255)),(contact_roi,(70,150,255)),(result.roi,(255,255,0))):line_roi(comparison,roi,color)
    lines_o=['ROI COMPARISON source RGB coordinates',f'official (red): {old_roi}',f'four-point runtime (magenta): {four_roi}',
             f'prior spine-contact (blue): {contact_roi}',f'new Bookend+Spine constraint (yellow): {result.roi}']
    if result.roi:
        for name,roi in [('official',old_roi),('four-point',four_roi),('spine-contact',contact_roi)]:
            lines_o.append(f'delta new-{name} left/right: '+str(None if roi is None else [result.roi[0]-roi[0],result.roi[2]-roi[2]]))
    outputs={'bookend_vertices_overlay.png':panel(vertices_img,lines_v),
             'spine_constraints_overlay.png':panel(constraints,lines_c),
             'selected_roi_point.png':panel(selected_img,lines_s),'old_vs_new_roi.png':panel(comparison,lines_o)}
    for name,img in outputs.items():save(folder/name,img)
    # Source debug functions use the real accepted labels and selected mask.
    recognition.save_storage_recognition_debug(folder,rgb,spines,ends,result)
    if result.selected_space_id is None:
        img=recognition.draw_selected_space(rgb,result.selected_space,result.final_labels,result.roi)
        save(folder/'final_space_overlay.png',panel(img,['NO FINAL SPACE',f'ROI={result.roi}; error={result.roi_error}',
             f'candidate count={len(result.spaces)}',str(result.final_space_selection)]))
    thumbs=[]
    for name in ('bookend_vertices_overlay.png','spine_constraints_overlay.png','selected_roi_point.png','old_vs_new_roi.png'):
        with Image.open(folder/name) as im:thumbs.append(np.asarray(im.resize((975,450))))
    sheet=np.concatenate([np.concatenate(thumbs[:2],axis=1),np.concatenate(thumbs[2:],axis=1)],axis=0)
    save(folder/'review_contact_sheet.png',sheet)
    return list(outputs)+['book_end_overlay.png','book_spine_overlay.png','all_space_candidates_overlay.png','final_space_overlay.png','review_contact_sheet.png']


def run(output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    official_before=previous._official_hashes()
    reference_before=hashes(REFERENCES)
    existing=[ROOT/'offline_100test_storage_space_sam3.py',ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3.py',
              ROOT/'detection/pro_handbook/thesis/storage_roi_spine_contact.py',ROOT/'detection/pro_handbook/thesis/evaluate_storage_roi_spine_contact.py',
              ROOT/'storage/planner.py']
    source_before={str(p.relative_to(ROOT)):base._sha256(p) for p in existing}
    write_json(output/'protection_before.json',{'official':official_before,'references':reference_before,'existing_source':source_before})
    original=recognition.create_roi;rows=[];case_data=[]
    for condition,scene_id,view,reason in CASES:
        print(f'[REPRESENTATIVE] {condition}/scene_{scene_id:04d}/{view}',flush=True)
        scene=STOR/condition/f'scene_{scene_id:04d}';shot=previous._shot(scene,view)
        if shot is None:raise RuntimeError(f'required saved view missing: {scene}/{view}')
        rgb=np.load(shot/'input_rgb.npy',allow_pickle=False)
        spines=recognition.load_npz(shot/'book_spine_masks.npz');ends=recognition.load_npz(shot/'book_end_masks.npz')
        saved=read_json(shot/'storage_recognition_metadata.json');held=base._held_indices(saved,condition)
        left,right,_=recognition.select_book_end_pair(spines.masks,ends)
        four_roi,_,_=original(spines.masks,ends.masks,left,right,rgb.shape[:2])
        with method.validation_roi_mode(held):
            result=recognition.recognize_storage_space(rgb,spines,ends,blocked_book_spine_indices=held,
                                                      held_book_occlusion_policy=base.POLICIES['B'])
        assert recognition.create_roi is original
        folder=output/'cases'/condition/f'scene_{scene_id:04d}'/view;folder.mkdir(parents=True)
        contact_path=REFERENCES[1]/'view_results'/condition/f'scene_{scene_id:04d}'/f'{view}.json'
        contact_roi=read_json(contact_path).get('new_roi')
        old_roi=saved.get('roi_xyxy')
        image_names=images(folder,rgb,spines,ends,result,old_roi,four_roi,contact_roi)
        mask=np.asarray(result.selected_space_mask,bool)
        end_union=np.any(ends.masks,axis=0)
        details=result.roi_determination
        row={'condition':condition,'scene_id':scene_id,'view':view,'selection_reason':reason,
             'official_roi':old_roi,'four_point_roi':four_roi,'prior_spine_contact_roi':contact_roi,'new_roi':result.roi,
             'roi_status':'DETERMINED' if result.roi else 'UNDETERMINED','roi_error':result.roi_error,
             'new_candidate_count':len(result.spaces),'new_final_space_id':result.selected_space_id,
             'new_2d_candidate_success':result.selected_space_id is not None,
             'selected_bookend_overlap_px':int(np.count_nonzero(mask&end_union)),
             'visual_correctness':'PENDING_USER_REVIEW','usable_selected_view_view3':'NOT_EVALUATED_PHASE1_ROI_ONLY'}
        for side in ('left','right'):
            d=details.get(side+'_book_end_boundary',{})
            row.update({side+'_vertex_count':d.get('extraction',{}).get('vertex_count'),side+'_selected_point':d.get('selected_point'),
                        side+'_selected_endpoint':d.get('selected_endpoint'),side+'_reason':d.get('reason'),
                        side+'_quadrilateral_rule_matches':d.get('quadrilateral_rule_matches')})
        payload={**row,'source_shot':str(shot.relative_to(ROOT)),'held_indices':sorted(held),'roi_determination':details,
                 'spaces':result.spaces,'rejected_spaces':result.rejected_spaces,'final_space_selection':result.final_space_selection,
                 'image_files':image_names,'candidate_method_unchanged':True,'held_policy':base.POLICIES['B']}
        write_json(folder/'vertices_and_roi.json',payload)
        np.savez_compressed(folder/'new_masks.npz',residual=result.residual,accepted_labels=result.final_labels,selected_space=mask)
        rows.append(row);case_data.append((row,folder,payload))
        write_json(output/'progress.json',{'status':'running','completed':len(rows),'total':len(CASES)})
    official_after=previous._official_hashes();reference_after=hashes(REFERENCES)
    source_after={str(p.relative_to(ROOT)):base._sha256(p) for p in existing}
    changes=lambda a,b:[k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)]
    summary={'phase':1,'case_count':len(rows),'condition_view_counts':{c:sum(r['condition']==c for r in rows) for c in ['with_HeldBook','without_HeldBook']},
             'roi_determined_count':sum(bool(r['new_roi']) for r in rows), 'roi_undetermined_count':sum(not r['new_roi'] for r in rows),
             'two_d_candidate_success_count':sum(r['new_2d_candidate_success'] for r in rows),
             'official_file_count':len(official_before),'official_changed_files':changes(official_before,official_after),
             'reference_file_count':len(reference_before),'reference_changed_files':changes(reference_before,reference_after),
             'existing_source_changed_files':changes(source_before,source_after),'normal_roi_restored':recognition.create_roi is original,
             'quadrilateral_checks':[(r['condition'],r['scene_id'],r['view'],s,r[s+'_quadrilateral_rule_matches']) for r in rows for s in ['left','right'] if r[s+'_vertex_count']==4],
             'hardware_live_sam3_executed':False,'full_100_evaluation_executed':False,'formal_replacement_executed':False,
             'status':'PHASE1_COMPLETE_AWAITING_USER_VISUAL_REVIEW',
             'new_code_sha256':{str(p.relative_to(ROOT)):base._sha256(p) for p in [Path(__file__),Path(method.__file__)]}}
    write_json(output/'summary.json',summary)
    write_json(output/'protection_after.json',{'official':official_after,'references':reference_after,'existing_source':source_after})
    base._write_csv(output/'cases.csv',rows,tuple(rows[0]))
    manual=['# Phase 1 visual review','','Coordinates and numbered vertices refer to the original 1280x720 RGB. Yellow circles are selected Bookend points. Human correctness is pending.','',
            'Start with selected_roi_point.png. The side panel identifies the exact L/R vertex ID and source coordinate. Then check the constraints image for excluded corners.','']
    for row,folder,payload in case_data:
        rel=folder.relative_to(output)
        manual += [f'## {row["condition"]}/scene_{row["scene_id"]:04d}/{row["view"]}','',row['selection_reason'],'',
                   f'ROI: {row["new_roi"]}; candidates: {row["new_candidate_count"]}; final ID: {row["new_final_space_id"]}.','']
        for name in payload['image_files']:manual.append(f'- [{name}]({rel/name})')
        manual += [f'- [vertices and reasons JSON]({rel/"vertices_and_roi.json"})','']
    (output/'manual_review.md').write_text('\n'.join(manual)+'\n',encoding='utf-8')
    report=['# Bookend polygon + adjacent Spine endpoint constraint: Phase 1','','Only seven representative saved views were evaluated. Full 100-condition evaluation and formal adoption require later approval.','',
            '## Method','',
            'Largest-component external contour -> approxPolyDP(epsilon=1% perimeter). No convex hull or top/bottom median synthetic corners. Adjacent non-held Spine uses largest-component bbox, inner-side/overlap/height/area gates and a unique front candidate; ambiguous adjacency is UNDETERMINED. No contact-distance rule is invoked.',
            '', 'A Bookend polygon vertex must lie on the local inner half and within 10% of adjacent Spine height from its top or bottom. This 10% is an experimental endpoint-correspondence tolerance, not a validated universal threshold. Local row window (1% Spine height, minimum 2px) only tests inner/outer side and never generates a new vertex.',
            '', 'For exactly four polygon vertices, select the original second-X rank and require that point to satisfy the constraint; never silently replace it. For >4 vertices, choose the inner vertex with nearest Y for each supported endpoint, then conservative X (left=min, right=max). One supported endpoint is allowed and logged. No valid endpoint or ambiguous adjacency is UNDETERMINED. No fixed top/bottom choice.',
            '', 'The 10% tolerance corresponds to about 41-46px in these masks: intended endpoint examples differ by 4-33px; intermediate With 0047/view2 vertex y=246 differs by 189px, and With 0034 left y=124 differs by 76px. These observations motivate a representative test, not proof of universal correctness.',
            '', 'Original vertical ROI Tukey processing, obstacle handling, pair candidates, final selection and policy B remain unchanged. Bookend pixels are still not subtracted from ROI. This can leave Bookend inclusion even when the reference point is reasonable.',
            '', '## Representative results','', '| condition | scene/view | official ROI | old four-point ROI | new ROI | final ID |','|---|---|---|---|---|---|']
    for row in rows:report.append(f'| {row["condition"]} | {row["scene_id"]:04d}/{row["view"]} | {row["official_roi"]} | {row["four_point_roi"]} | {row["new_roi"]} | {row["new_final_space_id"]} |')
    report += ['', '## Limits and review gates','',
               '- All point coordinates are Bookend polygon vertices; Spine X is never used as ROI X.',
               '- A normal quadrilateral comparison concerns geometric four-corner X ranking. It need not equal the old 10%-band median four points, which were not geometric corners.',
               '- Cropping and occlusion can create a visible polygon corner that is not the physical object corner. In particular Without 0046/view3 has a clipped left mask and a jagged right contour; review this example before generalizing.',
               '- All seven ROI calculations are determinate; no actual UNDETERMINED example occurred. Unit tests exercise absent support and ambiguous adjacency.',
               '- Full downstream usable, selected-view and view3 decisions are intentionally not evaluated in this representative ROI-only phase.',
               '- Human correctness, improvement counts, and semantic mask correctness remain pending visual review.',
               '',f'Protection: official {len(official_before)} files, changed {len(summary["official_changed_files"])}; reference {len(reference_before)} files, changed {len(summary["reference_changed_files"])}; existing sources changed {len(summary["existing_source_changed_files"])}.',
               '', '[Open visual review](manual_review.md)']
    (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write_json(output/'progress.json',{'status':summary['status'],'completed':len(rows),'total':len(CASES)})
    if summary['official_changed_files'] or summary['reference_changed_files'] or summary['existing_source_changed_files']:raise RuntimeError('protected files changed')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir or STOR/'investigations'/('roi_bookend_spine_constraint_phase1_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    print(json.dumps(run(output.resolve()),indent=2))
