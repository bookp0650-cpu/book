#!/usr/bin/env python3
"""Saved-data-only audit. No project imports, inference, regeneration, or devices.

Run: python3 -B analysis/retrieval_roc_label_history_20261218/analyze.py
Writes exclusively beside this script. Existing output names are never replaced.
"""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import csv, hashlib, io, json, math, subprocess
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RET = ROOT / 'captures/thesis/ROC/ret'
MANIFEST = {}

def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

def read(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    b = p.read_bytes()
    MANIFEST[str(p)] = dict(path=rel(p), size=len(b), sha256=hashlib.sha256(b).hexdigest())
    return b

def sha(p): return hashlib.sha256(read(p)).hexdigest()
def js(p): return json.loads(read(p))
def rows(p): return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))

def savejson(name, x):
    with (OUT/name).open('x', encoding='utf-8') as f: json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)

def savecsv(name, rr):
    fields = list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/name).open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fields); w.writeheader(); w.writerows(rr)

def label(x):
    if x is True or str(x).lower() in ('true','1'): return 1
    if x is False or str(x).lower() in ('false','0'): return 0
    return None

def score(r):
    try:
        s=float(r.get('actual_iou',r.get('iou','')))
        return s if math.isfinite(s) and 0<=s<=1 else None
    except (ValueError,TypeError): return None

def metrics(rr, name):
    pairs=[(score(r),label(r.get('success',r.get('task_success')))) for r in rr]
    valid=[(s,y) for s,y in pairs if s is not None and y is not None]
    pos=[s for s,y in valid if y==1]; neg=[s for s,y in valid if y==0]
    result=dict(version=name, rows=len(rr), valid_iou_label=len(valid), missing_or_invalid=len(rr)-len(valid),
                label_success=sum(y==1 for _,y in pairs), label_failure=sum(y==0 for _,y in pairs),
                label_unknown=sum(y is None for _,y in pairs), success=len(pos), failure=len(neg))
    if not pos or not neg: return result,[],[]
    points=[]
    # Include all possible classifications, exact rational J; highest threshold wins a tie.
    for t in [math.inf,*sorted({s for s,y in valid},reverse=True),-math.inf]:
        tp=sum(s>=t for s in pos); fp=sum(s>=t for s in neg); tn=len(neg)-fp; fn=len(pos)-tp
        j=Fraction(tp,len(pos))-Fraction(fp,len(neg))
        points.append(dict(version=name, threshold=t if math.isfinite(t) else str(t),tp=tp,fp=fp,tn=tn,fn=fn,
            sensitivity=tp/len(pos),specificity=tn/len(neg),accuracy=(tp+tn)/len(valid),youden=float(j),youden_exact=str(j)))
    best_j=max(Fraction(p['youden_exact']) for p in points)
    ties=[p for p in points if Fraction(p['youden_exact'])==best_j]
    auc=Fraction(sum(2*(p>n)+(p==n) for p in pos for n in neg),2*len(pos)*len(neg))
    # Independent trapezoid check, thresholds already move from (0,0) to (1,1).
    trap=sum(Fraction(a['tp']+b['tp'],2*len(pos))*Fraction(b['fp']-a['fp'],len(neg)) for a,b in zip(points,points[1:]))
    assert trap==auc
    result.update(auc=float(auc),auc_exact=str(auc),optimal_threshold=ties[0]['threshold'],youden_max=float(best_j),
                  optimal_tie_count=len(ties),optimal_tied_thresholds=';'.join(str(p['threshold']) for p in ties),
                  tie_rule='descending thresholds; first maximum = highest threshold',
                  **{k:ties[0][k] for k in ('tp','fp','tn','fn','sensitivity','specificity','accuracy')})
    tp=sum(s>=.647 for s in pos); fp=sum(s>=.647 for s in neg);tn=len(neg)-fp
    result.update(display_threshold=.647,display_tp=tp,display_fp=fp,display_tn=tn,display_fn=len(pos)-tp,
                  display_sensitivity=tp/len(pos),display_specificity=tn/len(neg),display_accuracy=(tp+tn)/len(valid))
    bins=[]
    for lo,hi in [(.3,.45),(.45,.6),(.6,.75),(.75,.9),(.9,1.)]:
        group=[y for s,y in valid if lo<=s and (s<hi or hi==1 and s<=1)]
        bins.append(dict(version=name,lower=lo,upper=hi,n=len(group),success=sum(group),failure=len(group)-sum(group),rate=sum(group)/len(group) if group else None))
    return result,points,bins

current_path=RET/'results/trials.csv'
current=rows(current_path); byid={r['trial_id']:r for r in current}
assert len(current)==len(byid)==100 and set(byid)=={f'{i:04d}' for i in range(1,101)}
plan={r['trial_id']:r for r in rows(RET/'results/experiment_plan.csv')}
backup_path=RET/'results/trials.csv.bak_20261103_230245_before_trial0007'
backup=rows(backup_path); oldid={r['trial_id']:r for r in backup}
d10_path=ROOT/'analysis/recognition_offline_current_20261210/target_height_investigation/roc_final_100_heights.csv'
d11_path=ROOT/'analysis/thesis_reviewer_response_audit_20261211/roc_trial_audit.csv'
d10={r['trial_id']:r for r in rows(d10_path)};d11={r['trial_id']:r for r in rows(d11_path)}

# Verify historical source manifests against the files they actually identify.
historical=[]
for mf in [ROOT/'analysis/recognition_offline_current_20261210/target_height_investigation/input_manifest_before.json',
           ROOT/'analysis/thesis_reviewer_response_audit_20261211/input_manifest.json',
           ROOT/'analysis/thesis_reviewer_response_audit_20261211/supplemental_input_manifest.json',
           ROOT/'analysis/retrieval_shelf_density_20261218/evidence/roc_source_manifest.json']:
    obj=js(mf)
    entries=[dict(path=k,**v) for k,v in obj.items()] if isinstance(obj,dict) else obj
    for item in entries:
        name=item['path'];p=Path(name);p=p if p.is_absolute() else ROOT/p
        if 'captures/thesis/ROC/ret/' not in str(p): continue
        if not p.is_file():
            historical.append(dict(manifest=rel(mf),path=rel(p),historical_sha256=item.get('sha256'),exists=False));continue
        h=sha(p)
        historical.append(dict(manifest=rel(mf),path=rel(p),historical_sha256=item.get('sha256'),current_sha256=h,exists=True,match=h==item.get('sha256')))
savecsv('historical_manifest_verification.csv',historical)

comparison=[];differences=[];maskchecks=[];attempts=[];physical=[]
for r in current:
    tid=r['trial_id']; canonical=RET/'captures'/tid
    mp=Path(r['trial_metadata_path']) if r['trial_metadata_path'] else canonical/'trial_metadata.json'
    dp=Path(r['downstream_result_path']) if r['downstream_result_path'] else canonical/'downstream_result.json'
    m=js(mp);d=js(dp)
    assert all(str(m[k])==r[k] for k in ('trial_id','book_id','target_iou_bin','random_seed','error_type'))
    assert all(plan[tid][k]==r[k] for k in ('book_id','target_iou_bin','random_seed','error_type','success'))
    hashes={}
    for field,fn in [('rgb_path','input_rgb.png'),('depth_path','input_depth.npy'),('gt_mask_path','gt_mask.png'),('artificial_mask_path','artificial_mask.png')]:
        p=Path(r[field]) if r[field] else canonical/fn
        hashes[field+'_sha256']=sha(p)
    gp=Path(r['gt_mask_path']) if r['gt_mask_path'] else canonical/'gt_mask.png'
    ap=Path(r['artificial_mask_path']) if r['artificial_mask_path'] else canonical/'artificial_mask.png'
    g=np.asarray(Image.open(io.BytesIO(read(gp))).convert('L'))>0
    a=np.asarray(Image.open(io.BytesIO(read(ap))).convert('L'))>0
    assert g.shape==a.shape
    inter=int(np.count_nonzero(g&a));union=int(np.count_nonzero(g|a));iou=inter/union
    assert abs(iou-float(r['actual_iou']))<1e-15
    maskchecks.append(dict(trial_id=tid,stored_iou=r['actual_iou'],recomputed_iou=iou,intersection=inter,union=union,
        gt_foreground=int(g.sum()),artificial_foreground=int(a.sum()),gt_path=rel(gp),artificial_path=rel(ap),**hashes))
    changed=[k for k in r if oldid[tid].get(k)!=r[k]]
    for k in changed:
        differences.append(dict(scope='Nov03 backup -> current',trial_id=tid,kind='non_label_field_change',field=k,
            before=oldid[tid].get(k),after=r[k],evidence=f'{rel(backup_path)}:{int(tid)+1}; {rel(current_path)}:{int(tid)+1}'))
    if label(m.get('task_success'))!=label(r['success']) or m.get('task_result_recorded') is not True:
        differences.append(dict(scope='current CSV vs metadata',trial_id=tid,kind='unresolved_metadata_outcome',field='task_success/task_result_recorded',
            before=json.dumps([m.get('task_success'),m.get('task_result_recorded')]),after=r['success'],evidence=rel(mp)))
    shot=Path(m['recognition_shot_dir']);logs=sorted(shot.glob('j1_current_log*.csv'))
    for f in logs: read(f)
    logresults=[rows(f)[0] for f in logs]
    physical.append(dict(trial_id=tid,metadata=rel(mp),downstream=rel(dp),recognition_shot_dir=rel(shot),timestamp=m.get('timestamp'),
        motion_started_at=m.get('robot_motion_started_at'),completed_at=m.get('completed_at'),robot_motion_executed=m.get('robot_motion_executed'),
        task_result_recorded=m.get('task_result_recorded'),target_height_m=d['target_longitudinal']['target_height_m'],
        selected_height_from_bottom_m=d['target_longitudinal']['selected_height_from_bottom_m'],
        bottom_method=d['target_longitudinal'].get('bottom_method'),bottom_percentile=d['target_longitudinal'].get('bottom_percentile'),
        insertion_log_count=len(logs),insertion_results=';'.join(x['result'] for x in logresults),insertion_logs=';'.join(rel(f) for f in logs),
        roc_artificial_mask_override=d.get('roc_artificial_mask_override'),sam3_executed=d.get('sam3_executed'),ocr_executed=d.get('ocr_executed')))
    comparison.append(dict(trial_id=tid,plan_id=tid,book_id=r['book_id'],target_iou_bin=r['target_iou_bin'],random_seed=r['random_seed'],error_type=r['error_type'],
        csv_timestamp=r['timestamp'],metadata_timestamp=m.get('timestamp'),motion_started_at=m.get('robot_motion_started_at'),
        current_success=r['success'],backup_success=oldid[tid]['success'],backup_label_match=label(r['success'])==label(oldid[tid]['success']),
        backup_same_fields_except_iou_parameters=all(oldid[tid][k]==v for k,v in r.items() if k not in ('actual_iou','error_parameters')),
        dec05_manuscript_input='unidentified',dec05_label='unconfirmed',dec10_manuscript_input='unidentified',
        dec10_named_audit_success=d10[tid]['task_success'],dec10_named_audit_match=label(d10[tid]['task_success'])==label(r['success']),
        dec11_audit_success=d11[tid]['success'],dec11_audit_match=label(d11[tid]['success'])==label(r['success']),
        plan_success=plan[tid]['success'],metadata_success=m.get('success'),metadata_task_success=m.get('task_success'),
        metadata_result_recorded=m.get('task_result_recorded'),physical_identity_strength='linked by plan keys + IoU recovery transcript; original CSV lacks paths/time' if tid=='0007' else 'same CSV physical references/time + current and historical manifest hashes',
        actual_iou=r['actual_iou'],backup_actual_iou=oldid[tid]['actual_iou'],mask_iou=iou,metadata_path=rel(mp),downstream_path=rel(dp),
        metadata_sha256=sha(mp),downstream_sha256=sha(dp),**hashes))
    for p in sorted(canonical.rglob('trial_metadata.json')):
        z=js(p); hh={fn+'_sha256':sha(p.parent/fn) for fn in ['input_rgb.png','gt_mask.png','artificial_mask.png'] if (p.parent/fn).exists()}
        attempts.append(dict(trial_id=tid,metadata_path=rel(p),adopted=p==mp,
            **{k:z.get(k) for k in ['book_id','target_iou_bin','random_seed','timestamp','actual_iou','success','task_success','completed','task_result_recorded','robot_motion_executed','robot_motion_started_at','completed_at','candidate_attempts','recognition_shot_dir']},**hh))

savecsv('trial_comparison_100.csv',comparison);savecsv('differences.csv',differences)
savecsv('mask_iou_verification_100.csv',maskchecks);savecsv('physical_records_100.csv',physical)
savecsv('all_saved_attempts.csv',attempts)

# Inventory historical CSVs by content, retain copies but do not pool populations.
versions=[];version_meta=[]
for folder in sorted((ROOT/'captures/thesis/ROC').glob('ret*')):
    if not folder.is_dir(): continue
    for p in sorted((folder/'results').glob('*csv*')):
        rr=rows(p);h=sha(p)
        same_times=sum(bool(x.get('timestamp')) and x['timestamp']==byid.get(x.get('trial_id'),{}).get('timestamp') for x in rr)
        same_rows=sum(x==byid.get(x.get('trial_id')) for x in rr)
        version_meta.append(dict(path=rel(p),sha256=h,rows=len(rr),valid_labels=sum(label(x.get('success')) is not None for x in rr),
            same_nonempty_timestamp_as_current=same_times,same_full_rows_as_current=same_rows,
            first_timestamp=min((x['timestamp'] for x in rr if x.get('timestamp')),default=''),
            last_timestamp=max((x['timestamp'] for x in rr if x.get('timestamp')),default='')))
        if 'trials' in p.name: versions.append((rel(p),rr))
box=Path('/home/book/box/Arai-lab-Box/99-Experiment-PC-Sync/pro_BOOK（出版物流）_2025/三輪_認識論文/trials.csv')
boxrows=rows(box);version_meta.append(dict(path=str(box),sha256=sha(box),rows=len(boxrows),same_full_rows_as_current=sum(x==byid.get(x['trial_id']) for x in boxrows)))
versions += [('Dec10_named_saved_audit',rows(d10_path)),('Dec11_saved_audit',rows(d11_path)),('Box_current_copy',boxrows)]
savecsv('version_inventory.csv',version_meta)
roc=[];points=[];bins=[]
for name,rr in versions:
    summary,pp,bb=metrics(rr,name);roc.append(summary);points+=pp;bins+=bb
# Reconstruction is an explicitly separate derived scenario, never changes original backup.
recon=[dict(r) for r in backup]
for r in recon:
    if r['trial_id']=='0007': r['actual_iou']=str(next(x['recomputed_iou'] for x in maskchecks if x['trial_id']=='0007'))
s,pp,bb=metrics(recon,'Nov03_backup_plus_saved_mask_IoU_0007_DERIVED');roc.append(s);points+=pp;bins+=bb
savecsv('roc_by_version.csv',roc);savecsv('roc_thresholds_by_version.csv',points);savecsv('roc_bins_by_version.csv',bins)

# Compare pre-restart physical trials: resolve files inside each archive, NOT stale absolute paths.
oldphysical=[]
for folder in ['ret_backup_20261024_232225','ret_backup_before_full_restart_20261102_144511']:
    base=ROOT/'captures/thesis/ROC'/folder
    for r in rows(base/'results/trials.csv'):
        tid=r['trial_id'];z=byid[tid];hh={}
        for field,fn in [('rgb_path','input_rgb.png'),('gt_mask_path','gt_mask.png'),('artificial_mask_path','artificial_mask.png')]:
            p=base/'captures'/tid/fn
            hh[fn+'_old_sha256']=sha(p) if p.exists() else None
            now=next(x for x in comparison if x['trial_id']==tid)[field+'_sha256']
            hh[fn+'_matches_current']=hh[fn+'_old_sha256']==now
        oldphysical.append(dict(snapshot=folder,trial_id=tid,old_book_id=r['book_id'],current_book_id=z['book_id'],
            old_bin=r['target_iou_bin'],current_bin=z['target_iou_bin'],old_timestamp=r['timestamp'],current_timestamp=z['timestamp'],
            old_success=r['success'],current_success=z['success'],same_label=label(r['success'])==label(z['success']),
            classification='different dated execution; not a label correction of current trial',**hh))
savecsv('pre_restart_physical_trial_comparison.csv',oldphysical)

# Contemporaneous public tool results only; never export private assistant reasoning.
session=Path('/home/book/.codex/sessions/2026/11/03/rollout-2026-11-03T23-12-37-01a1a1c1-3ac7-7ab3-bc2a-78defb3d5d8a.jsonl')
excerpts=[]
for n,line in enumerate(read(session).decode().splitlines(),1):
    obj=json.loads(line);q=obj.get('payload',{})
    if n in (58,77) and obj.get('type')=='response_item' and q.get('type')=='custom_tool_call_output':
        excerpts.append(dict(source=str(session),source_line=n,timestamp_utc=obj.get('timestamp'),public_tool_output=q.get('output')))
savejson('evidence/nov03_iou_repair_public_tool_results.json',excerpts)

# Preserve inspected source excerpts, Git evidence, and input identities.
source_ranges={
 'detection/pro_handbook/thesis/roc_experiment.py':[(1507,1567)],
 'detection/pro_handbook/thesis/roc_live.py':[(75,126),(380,453)],
 'Retrieval_integration_ROC.py':[(455,495),(625,835),(1315,1372)],
 'analysis/thesis_reviewer_response_audit_20261211/audit.py':[(266,310)],
 'analysis/recognition_offline_current_20261210/target_height_investigation/analyze_saved_heights.py':[(261,294)],
 'analysis/retrieval_shelf_density_20261218/audit_roc.py':[(1,33)],
 'analysis/thesis_reviewer_response_audit_20261211/evidence/paper_20261210.txt':[(320,345),(429,447)],
}
with (OUT/'evidence/source_excerpts.txt').open('x',encoding='utf-8') as f:
    for name,ranges in source_ranges.items():
        lines=read(name).decode().splitlines();f.write('\nFILE '+name+'\n')
        for lo,hi in ranges:
            for n in range(lo,min(hi,len(lines))+1): f.write(f'{n}: {lines[n-1]}\n')
git={}
for key,args in {
 'history':['git','log','--all','--format=%H %aI %s','--','captures/thesis/ROC/ret','Retrieval_integration_ROC.py','detection/pro_handbook/thesis/roc_experiment.py','detection/pro_handbook/thesis/roc_live.py'],
 'data_tracked':['git','ls-files','captures/thesis/ROC/ret'],
 'source_20161116':['git','show','bcd78868:Retrieval_integration_ROC.py'],
}.items():
    proc=subprocess.run(args,cwd=ROOT,capture_output=True,check=True)
    git[key]=dict(command=args,sha256=hashlib.sha256(proc.stdout).hexdigest(),output=proc.stdout.decode() if not key.startswith('source_') else 'source hash only')
git['source_matches_current']=git['source_20161116']['sha256']==sha(ROOT/'Retrieval_integration_ROC.py')
savejson('evidence/git_history.json',git)

for p in [RET/'results/run_state.json',RET/'results/experiment_plan_before_mark_0007.csv',
          ROOT/'analysis/retrieval_shelf_density_20261218/roc_comparison.md',
          ROOT/'analysis/thesis_reviewer_response_audit_20261211/REPORT.md',
          ROOT/'analysis/thesis_reviewer_response_audit_20261211/document_input_manifest.json']:
    read(p)
savejson('input_manifest.json',list(MANIFEST.values()))
changes=[]
for p,old in MANIFEST.items():
    new=hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if new!=old['sha256']:changes.append(dict(path=p,before=old['sha256'],after=new))
assert not changes,changes
summary=dict(n=100,current_sha256=sha(current_path),backup_labels_matching=sum(x['backup_label_match'] for x in comparison),
    dec10_named_audit_labels_matching=sum(x['dec10_named_audit_match'] for x in comparison),
    dec11_audit_labels_matching=sum(x['dec11_audit_match'] for x in comparison),
    manuscript_dec05_comparable=0,manuscript_dec05_unknown=100,
    metadata_outcomes_matching=sum(label(x['metadata_task_success'])==label(x['current_success']) and x['metadata_result_recorded'] is True for x in comparison),
    masks_matching=100,configured_height_counts=dict(Counter(str(x['target_height_m']) for x in physical)),
    saved_metadata_count=len(attempts),saved_motion_true=sum(x['robot_motion_executed'] is True for x in attempts),
    saved_motion_false=sum(x['robot_motion_executed'] is False for x in attempts),
    total_insertion_logs=sum(x['insertion_log_count'] for x in physical),
    historical_manifest_checks=len(historical),historical_manifest_mismatches=sum(x.get('match') is False for x in historical),
    source_files_hashed=len(MANIFEST),source_changes=changes,
    current_roc=next(x for x in roc if x['version']==rel(current_path)))
savejson('validation.json',summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
