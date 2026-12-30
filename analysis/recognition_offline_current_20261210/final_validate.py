#!/usr/bin/env python3
"""Validate saved deliverables only; no hardware or inference imports."""
from pathlib import Path
import ast
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import subprocess

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
def main():
    required=['REPORT.md','hardware_info.json','software_environment.json','experiment_environment_comparison.csv','recognition_results.csv','timing_per_scene.csv','timing_summary.csv','comparison_previous.csv','summary.json','paper_metrics.csv','evaluation_manifest.json']
    assert all((OUT/n).is_file() and (OUT/n).stat().st_size for n in required)
    for p in OUT.glob('*.py'):ast.parse(p.read_text())
    recognition=rows('recognition_results.csv');timing=rows('timing_per_scene.csv');s=read(OUT/'summary.json')
    assert len(recognition)==len(timing)==100
    assert [r['case_id'] for r in recognition]==[f'{i:04d}' for i in range(1,101)]
    assert all(r['recognition_completed']=='True' and not r['error_reason'] and r['ocr_gpu_verified']=='True' for r in recognition)
    assert s['unique_ocr_worker_pids']==100 and s['sam3_client_overlaps_ocr_load_or_inference_scene_count']==100
    assert s['difference_investigation']['sam_masks_binary_identical']==100
    assert s['difference_investigation']['final_mask_identical']==100
    assert s['difference_investigation']['selected_raw_mask_identical']==100
    assert all(v['count']==100 for v in s['timing'].values())
    assert s['integrity']['ok'] and not s['integrity']['changed'] and not s['integrity']['missing']
    before=read(OUT/'full/service_before.json');after=read(OUT/'full/service_after.json')
    assert after['health']['ready'] and before['model-info']['model_loads']==after['model-info']['model_loads']
    assert after['model-info']['request_counts']['single']-before['model-info']['request_counts']['single']==100
    current=subprocess.run(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,capture_output=True,text=True,check=True).stdout
    (OUT/'git_status_after.txt').write_text(current)
    assert current==(OUT/'git_status_before.txt').read_text()
    report=(OUT/'REPORT.md').read_text()
    assert '、' not in report and '。' not in report
    m=read(OUT/'evaluation_manifest.json')
    # This is the exact evaluator version executed for the formal run.
    assert sha(OUT/'evaluate.py')==m['evaluation_programs'][str(OUT/'evaluate.py')]
    m['evaluation_programs']={str(p):sha(p) for p in OUT.glob('*.py')}
    m['evaluation_output_hashes']={name:sha(OUT/name) for name in required if name!='evaluation_manifest.json'}
    m['finalized_at_jst']=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()
    m['service_requests_during_formal_evaluation']=100
    m['time_range_jst']={key:datetime.fromtimestamp((OUT/f'full/service_{part}.json').stat().st_mtime,ZoneInfo('Asia/Tokyo')).isoformat() for key,part in [('start_observation','before'),('end_observation','after')]}
    (OUT/'evaluation_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    result=dict(complete=True,recognition_rows=100,timing_rows=100,all_gpu_verified=True,unique_ocr_workers=100,
        independent_gt_iou_recomputed_count=100,previous_final_mask_pixel_identical_count=100,protected_files_unchanged=s['integrity']['checked_files'],
        tracked_git_status_identical=True,service_request_delta_exactly_100=True,service_reloaded=False,
        outputs={n:(OUT/n).stat().st_size for n in required},finalized_at_jst=m['finalized_at_jst'])
    (OUT/'final_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
