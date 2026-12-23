#!/usr/bin/env python3
"""Validate audit deliverables and recheck read-only input fingerprints."""
from pathlib import Path
import argparse,ast,csv,hashlib,json,re,statistics,subprocess

ROOT=Path(__file__).resolve().parents[3]
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);out=ap.parse_args().output.resolve()
    expected={'recognition_angles_100.csv':100,'retrieval_angles_113.csv':113,'angle_conversion_check.csv':113,
        'similarity_examples.csv':17118,'similarity_selection_check.csv':213,'depth_scale_check.csv':213,
        'ocr_confidence_check.csv':639,'figure_index.csv':6}
    actual={f:len(rows(out/f)) for f in expected};assert actual==expected
    for f in ['REPORT.md','similarity_audit.md','angle_audit.md','depth_scale_audit.md','paper_revision_ja.tex','paper_revision_en.tex']:
        t=(out/f).read_text();assert t.strip()
        assert not any(ord(c)<32 and c not in '\n\r\t' for c in t)
    broken=[];links=0
    for p in out.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if target.startswith('https://'):continue
            pathpart=target.split('#')[0];num=None
            match=re.search(r':(\d+)$',pathpart)
            if match:num=int(match.group(1));pathpart=pathpart[:match.start()]
            dest=Path(pathpart) if pathpart.startswith('/') else p.parent/pathpart
            links+=1
            if not dest.exists():broken.append([str(p),target])
            elif num is not None and num>len(dest.read_text().splitlines()):broken.append([str(p),target])
    assert not broken,broken
    for p in (out/'scripts').glob('*.py'):ast.parse(p.read_text())
    inputrows=rows(out/'evidence_files_sha256.csv')
    changed=[r['path'] for r in inputrows if hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']]
    assert not changed,changed
    now=subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=ROOT)
    status_same=now==(out/'git_status_before.txt').read_bytes() if (out/'git_status_before.txt').exists() else None
    assert status_same is not False
    r=rows(ROOT/'analysis/recognition_offline_75mm_20261211/full/recognition_results.csv')
    metrics=dict(count=len(r),mean_iou=statistics.mean(float(x['iou']) for x in r),min_iou=min(float(x['iou']) for x in r),
        width_mae_mm=statistics.mean(float(x['width_abs_error_mm']) for x in r),width_max_abs_mm=max(float(x['width_abs_error_mm']) for x in r),
        mean_recognition_s=statistics.mean(float(x['recognition_total_s']) for x in r),
        stored_title_selection_gt_overlap_pass_count=sum(x['correct_selection_by_raw_gt_iou_ge_0_5']=='True' for x in r))
    assert round(metrics['mean_iou'],4)==0.9395 and round(metrics['min_iou'],4)==0.8065
    assert round(metrics['width_mae_mm'],2)==0.83 and round(metrics['width_max_abs_mm'],2)==2.69
    assert round(metrics['mean_recognition_s'],3)==5.653
    validation=dict(passed=True,output_row_counts=actual,local_links_checked=links,broken_links=broken,inputs_rehashed=len(inputrows),
        changed_inputs=changed,tracked_git_status_unchanged=status_same,recognition_dataset_metrics=metrics,
        saved_image_annotations_count=len(list((out/'figures').glob('*.png'))),validation_scope='saved data and static files; no hardware, model, or application imports')
    (out/'final_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    artifacts=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name!='output_manifest.csv':
            b=p.read_bytes();artifacts.append(dict(path=str(p.relative_to(out)),size_bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    with (out/'output_manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size_bytes','sha256']);w.writeheader();w.writerows(artifacts)
    print(json.dumps(validation,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
