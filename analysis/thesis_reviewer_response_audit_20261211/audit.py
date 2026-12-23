#!/usr/bin/env python3
"""Read-only saved-record audit. No project/hardware/model imports.

Run with --output NEW_DIRECTORY; existing output files are never overwritten.
All input bytes read through read_bytes() are hashed and checked again at exit.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics as st
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/home/book/pro_book_SAM3/pro_hand_book_python')
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = {}
ISSUES = []

def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

def read_bytes(p):
    p = ROOT / p if not Path(p).is_absolute() else Path(p)
    b = p.read_bytes()
    info = {'path': str(p.resolve()), 'size': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    if str(p) in MANIFEST:
        assert MANIFEST[str(p)] == info, f'Input changed during read: {p}'
    MANIFEST[str(p)] = info
    return b

def js(p):
    return json.loads(read_bytes(p))

def rows(p):
    return list(csv.DictReader(io.StringIO(read_bytes(p).decode('utf-8-sig'))))

def write_json(name, data):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def write_csv(name, data):
    data = list(data)
    keys = list(dict.fromkeys(k for row in data for k in row))
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(data)

def num(x):
    if x is None or x == '':
        return None
    v = float(x)
    return v if math.isfinite(v) else None

def stats(v):
    v = [float(x) for x in v if x is not None]
    return dict(n=len(v), mean=st.mean(v) if v else None,
                median=st.median(v) if v else None, min=min(v) if v else None,
                max=max(v) if v else None, population_sd=st.pstdev(v) if v else None)

def same(a, b):
    if a in ('', None) and b in ('', None):
        return True
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return num(a) is not None and math.isclose(float(a), b, rel_tol=1e-10, abs_tol=1e-9)
    return str(a) == str(b)

def compare_row(a, b, source, ignore=()):
    for k, v in a.items():
        if k in b and k not in ignore and not same(v, b[k]):
            ISSUES.append(dict(type='csv_json_mismatch', source=rel(source), key=k, csv=v, json=b[k]))

M = ROOT / 'captures/thesis/manip_100test'
R = ROOT / 'captures/thesis/ROC/ret'
results = rows(M / 'results.csv')
attempts = rows(M / 'attempts.csv')
plan = rows(M / 'experiment_plan.csv')
summary = js(M / 'summary.json')
experiment = js(M / 'experiment.json')
assert len(results) == len({r['trial_id'] for r in results}) == 100
assert len(plan) == 100 and len({r['book_id'] for r in plan}) == 20
assert len(attempts) == len({(r['trial_id'], r['attempt_id']) for r in attempts})
result_by_id = {r['trial_id']: r for r in results}
groups = {}
for r in results:
    p = Path(r['capture_path']) / 'result.json'
    g = js(p)
    groups[r['trial_id']] = g
    compare_row(r, g['result'], p)
    assert g['phase'] == 'recorded'
    assert len(g['attempts']) == int(r['attempt_count'])
    for a in g['attempts']:
        cr = next(x for x in attempts if x['trial_id'] == r['trial_id'] and int(x['attempt_id']) == int(a['row']['attempt_id']))
        compare_row(cr, a['row'], p)
for p in (M / 'trials').glob('*/result.json'):
    g = js(p)
    if g['phase'] != 'recorded':
        ISSUES.append(dict(type='pending_journal', source=rel(p), phase=g['phase']))

book_rows = []
master20 = {b['ISBN_number']: b for b in js('master_json/master_20260216.json')}
master30 = {b['ISBN_number']: b for b in js('master_json/master_20260216_30.json')}
for i, b in enumerate(experiment['books'], 1):
    isbn = b['ISBN_number']
    assert sum(r['book_id'] == isbn for r in plan) == 5
    assert float(b['book_width']) == float(master20[isbn]['book_width'])
    book_rows.append(dict(book_index=i, title=b['book_name'], isbn=isbn,
                          registered_measured_width_mm=float(b['book_width']),
                          measured_height_mm=None, measured_depth_mm=None,
                          master30_width_mm=master30.get(isbn, {}).get('book_width'),
                          source='captures/thesis/manip_100test/experiment.json:books; master_json/master_20260216.json:book_width',
                          measurement_provenance='登録された実測幅。測定器・測定日・不確かさは未記録'))
write_csv('book_dimensions.csv', book_rows)

inclinations = []
for a in attempts:
    p = Path(a['capture_path'])
    ar = js(p / 'attempt_result.json')
    compare_row(a, ar['row'], p / 'attempt_result.json')
    # The redundant per-attempt result can be a different journaling phase;
    # compare measured fields rather than its phase.
    if (p / 'result.json').exists():
        aj = js(p / 'result.json')
        compare_row(a, aj.get('row', {}), p / 'result.json')
    geometry_file = p / 'sam3_refined_sam2_width_result.json'
    geo = js(geometry_file) if geometry_file.exists() else {}
    target = geo.get('target_longitudinal', {})
    roll_file = p / 'adjusted_roll.json'
    adjusted = js(roll_file).get('adjusted_roll_deg') if roll_file.exists() else None
    correction_file = p / 'tracking/reprojection_y_correction.json'
    if correction_file.exists():
        c = js(correction_file)
        compare_row({k:a[k] for k in ['commanded_delta_y_mm','actual_delta_y_mm','tcp_y_before_mm','tcp_y_after_mm']}, c, correction_file)
    result = result_by_id[a['trial_id']]
    is_final = int(a['attempt_id']) == int(result['attempt_count'])
    success = int(result['manual_success']) if is_final else 0
    assert is_final or a['program_status'] in ('current_threshold', 'recognition_failed', 'empty_grasp', 'correction_limit_exceeded')
    inclinations.append(dict(trial_id=a['trial_id'], attempt_id=int(a['attempt_id']), timestamp=a['timestamp'],
        book_id=a['book_id'], book_title=a['book_title'], is_retained_first=int(a['attempt_id']) == 1,
        camera_xy_inclination_deg=target.get('book_tilt_camera_xy_deg'), adjusted_command_roll_deg=adjusted,
        raw_pca_roll_deg=num(a['estimated_book_roll_deg']), target_height_m=target.get('target_height_m'),
        selected_height_from_estimated_bottom_mm=(1000*target['selected_height_from_bottom_m']) if target else None,
        attempt_success=success, final_experiment_success=int(result['manual_success']),
        inclination_is_measured_ground_truth=False, geometry_source=rel(geometry_file), roll_source=rel(roll_file)))
write_csv('book_inclination.csv', inclinations)
assert Counter(x['target_height_m'] for x in inclinations) == Counter({0.09:110, None:1})

def success_summary(label, rs, ats, note):
    n = len(rs)
    first = sum(int(r['manual_success']) == 1 and int(r['attempt_count']) == 1 for r in rs)
    final = sum(int(r['manual_success']) for r in rs)
    return dict(dataset=label, height_mm=90, completed_experiments=n, initial_success=first,
        initial_success_rate=first/n if n else None, final_success=final,
        final_success_rate=final/n if n else None, total_attempts=len(ats),
        retries=len(ats)-n, retry_successes=final-first, note=note)

pre_base = M/'backups/correction_098_099_20261209_222129/project/captures/thesis/manip_100test'
pre_results = rows(pre_base/'results.csv')
pre_attempts = rows(pre_base/'attempts.csv')
corrected = [dict(x) for x in pre_results]
next(x for x in corrected if x['trial_id']=='098')['manual_success'] = '0'
success_summaries = [success_summary('pre_correction_as_recorded', pre_results, pre_attempts, '098誤Yを含むため無効'),
    success_summary('original_ids_label_only_corrected', corrected, pre_attempts, '元099を独立実験として維持。部分再実施の問題は残る'),
    success_summary('current_posthoc_mapping', results, attempts, '事後手動対応付け1回と新099を含む。厳密な事前規則準拠結果とは未認定')]
success_summaries[-1].update(automatic_retries=10, posthoc_manual_retries=1)
success_summaries.append(dict(dataset='strict_predefined_protocol', height_mm=90, completed_experiments=None,
    initial_success=None, final_success=None, final_success_rate=None,
    note='021-025/061-066の除外規則・Pending判定と098対応付けの事前許容規則が未確認。数値確定不可'))
success_summaries.append(dict(dataset='new_75mm', height_mm=75, completed_experiments=0,
    initial_success=None, final_success=None, final_success_rate=None,
    planned_experiments=100, remaining_experiments=100,
    note='2026-12-11ユーザー回答で未実施と確認。成功率は未定義で0%とはしない'))
write_csv('retrieval_success_summary.csv', success_summaries)
current = success_summaries[2]
assert current['initial_success'] == summary['first_attempt_success_count']
assert current['final_success'] == summary['success_count']
assert len(attempts) == summary['total_attempt_count']
for b in rows(M/'book_summary.csv'):
    br = [r for r in results if r['book_id'] == b['book_id']]
    ba = [a for a in attempts if a['book_id'] == b['book_id']]
    ss = success_summary('', br, ba, '')
    for key, sk in [('completed_trials','completed_experiments'),('success_count','final_success'),('first_attempt_success_count','initial_success'),('total_attempt_count','total_attempts')]:
        assert int(b[key]) == ss[sk]

record_audit = []
historical_first = {k:g for k,g in groups.items()}
for folder, reason in [('partial_reset_021_025_20261209_173223','理由を明記した事前規則は未確認'),
                      ('partial_reset_061_066_20261209_211111','旧066補正上限中断後、061以降を新規則で再実施')]:
    for p in sorted((M/'backups'/folder/'original_trials').glob('*/result.json')):
        g = js(p); tid = g['trial_id']; historical_first[tid] = g
        old = g.get('result') or {}
        record_audit.append(dict(dataset='manip90', event=folder, trial_id=tid,
            original_time=g['timestamp'], original_phase=g['phase'], old_manual_success=old.get('manual_success'),
            old_attempt_count=len(g['attempts']), old_first_status=g['attempts'][0]['row']['program_status'],
            new_manual_success=result_by_id[tid]['manual_success'], new_timestamp=result_by_id[tid]['timestamp'],
            reason=reason, source=rel(p), predefined_exclusion_rule='未確認'))
for tid in ['098','099']:
    old = next(r for r in pre_results if r['trial_id'] == tid)
    record_audit.append(dict(dataset='manip90', event='posthoc_098_099_mapping', trial_id=tid,
        original_time=old['timestamp'], old_manual_success=old['manual_success'],
        old_first_status=old['program_status'], new_manual_success=result_by_id[tid]['manual_success'],
        new_timestamp=result_by_id[tid]['timestamp'], reason='旧098誤Yを失敗へ訂正、旧099を098/2へ対応付け、新099再実施',
        source=rel(pre_base/'results.csv'), predefined_exclusion_rule='認識失敗の事後手動再試行を許容する事前規則は未確認'))

# A second view preserves the earliest post-15:21 execution for replaced IDs.
# It deliberately leaves the two historical Pending outcomes undefined.
historical_rows = []
for tid, g in sorted(historical_first.items()):
    row = g['attempts'][0]['row']; final = (g.get('result') or {}).get('manual_success')
    historical_rows.append(dict(trial_id=tid, timestamp=g['timestamp'], phase=g['phase'],
        first_program_status=row['program_status'], final_manual_success=final,
        attempt_count=len(g['attempts']), source=rel(Path(g['trial_directory'])/'result.json'),
        note='元の実験ディレクトリパスはバックアップ内では履歴情報。除外記録の実パスはexperiment_record_audit.csv参照'))
# For 098/099, undo the retrospective reassignment, and correct only the false Y.
for tid in ['098','099']:
    row = next(r for r in historical_rows if r['trial_id']==tid)
    old = next(r for r in pre_results if r['trial_id']==tid)
    row.update(timestamp=old['timestamp'], first_program_status=old['program_status'],
               final_manual_success=0 if tid=='098' else int(old['manual_success']), attempt_count=int(old['attempt_count']))
write_csv('historical_first_execution.csv', historical_rows)

correction_summary = []
incl_summary = []
incl_bins = []
for scope in ['all_retained_attempts','retained_first_attempts']:
    aa = attempts if scope.startswith('all') else [a for a in attempts if a['attempt_id']=='1']
    cmd = [num(a['commanded_delta_y_mm']) for a in aa]
    act = [num(a['actual_delta_y_mm']) for a in aa]
    common = dict(dataset='manip90_current_posthoc_mapping', scope=scope, total=len(aa),
        calculated=sum(x is not None for x in cmd), motion_executed=sum(a['correction_status']=='completed' for a in aa),
        command_below_0_10=sum(x is not None and abs(x)<.1 for x in cmd),
        command_over_10=sum(x is not None and abs(x)>10 for x in cmd),
        command_ge_10=sum(x is not None and abs(x)>=10 for x in cmd),
        missing_command=sum(x is None for x in cmd), missing_measured=sum(x is None for x in act))
    for metric, values in [('abs_command_mm',cmd),('abs_measured_tcp_base_y_mm',act)]:
        correction_summary.append(dict(**common,kind='statistics',metric=metric,**stats([abs(v) for v in values if v is not None]),
            source='attempts.csv:commanded_delta_y_mm/actual_delta_y_mm; per-attempt tracking/reprojection_y_correction.json'))
    for lo, hi in [(0,.1),(.1,.5),(.5,1),(1,2),(2,3),(3,float('inf'))]:
        valid=[abs(v) for v in act if v is not None]; n=sum(lo<=v<hi for v in valid)
        correction_summary.append(dict(**common,kind='measured_bin',metric=f'[{lo},{hi}) mm', n=n,
            denominator=len(valid),fraction=n/len(valid), note='未計測を0に置換しない。分母は実測取得数'))
    ir = inclinations if scope.startswith('all') else [x for x in inclinations if x['is_retained_first']]
    for key in ['camera_xy_inclination_deg','adjusted_command_roll_deg']:
        v=[x[key] for x in ir if x[key] is not None]
        incl_summary.append(dict(scope=scope,metric=key,value_type='signed',**stats(v)))
        incl_summary.append(dict(scope=scope,metric=key,value_type='absolute',**stats([abs(x) for x in v])))
    for lo,hi in [(0,5),(5,10),(10,15),(15,20),(20,float('inf'))]:
        ib=[x for x in ir if x['camera_xy_inclination_deg'] is not None and lo<=abs(x['camera_xy_inclination_deg'])<hi]
        n=len(ib); suc=sum(x['attempt_success'] for x in ib)
        incl_bins.append(dict(scope=scope,bin_deg=f'[{lo},{hi})',n=n,attempt_or_initial_success=suc,
            attempt_or_initial_success_rate=suc/n if n else None,
            final_experiment_success=sum(x['final_experiment_success'] for x in ib) if scope.startswith('retained') else None,
            final_experiment_success_rate=sum(x['final_experiment_success'] for x in ib)/n if n and scope.startswith('retained') else None))
write_csv('correction_distance_summary.csv',correction_summary)
write_csv('book_inclination_summary.csv',incl_summary)
write_csv('book_inclination_bins.csv',incl_bins)

roc=rows(R/'results/trials.csv'); rp=rows(R/'results/experiment_plan.csv')
roc_rows=[]
for r in roc:
    tid=r['trial_id']; fallback=not r['trial_metadata_path']
    mp=Path(r['trial_metadata_path']) if not fallback else R/'captures'/tid/'trial_metadata.json'
    dp=Path(r['downstream_result_path']) if r['downstream_result_path'] else R/'captures'/tid/'downstream_result.json'
    meta=js(mp); down=js(dp)
    p=next(x for x in rp if x['trial_id']==tid)
    assert p['success']==r['success'] and p['completed']=='true'
    if str(meta.get('task_success')).lower()!=r['success'] or not meta.get('task_result_recorded'):
        record_audit.append(dict(dataset='ROC75',event='csv_metadata_discrepancy',trial_id=tid,
            old_manual_success=r['success'],metadata_success=meta.get('task_success'),
            metadata_recorded=meta.get('task_result_recorded'),reason='正式CSVラベルを保持。metadata未完了、衝突記録あり',
            source=rel(mp),predefined_exclusion_rule='訂正しない'))
    target=down['target_longitudinal']
    roc_rows.append(dict(trial_id=tid,book_id=r['book_id'],timestamp=r['timestamp'],iou=float(r['actual_iou']),
        success=r['success']=='true',error_type=r['error_type'],height_mm=1000*target['target_height_m'],
        selected_height_mm=1000*target['selected_height_from_bottom_m'],metadata_source=rel(mp),downstream_source=rel(dp),
        fallback_reference=fallback,retry_directory='retry_attempts' in str(mp),
        collision_detected=meta.get('collision_detected'),gt_mask_path=r['gt_mask_path'],artificial_mask_path=r['artificial_mask_path']))
assert len(roc_rows)==100 and len({r['trial_id'] for r in roc_rows})==100
assert all(r['height_mm']==75 for r in roc_rows)
positive=[r['iou'] for r in roc_rows if r['success']]; negative=[r['iou'] for r in roc_rows if not r['success']]
auc=sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))
points=[]
for t in sorted(set(positive+negative), reverse=True):
    tp=sum(p>=t for p in positive); tn=sum(n<t for n in negative)
    points.append(dict(threshold=t,tp=tp,fn=len(positive)-tp,tn=tn,fp=len(negative)-tn,
        sensitivity=tp/len(positive),specificity=tn/len(negative),accuracy=(tp+tn)/100,
        youden=tp/len(positive)+tn/len(negative)-1))
best=max(points,key=lambda p:p['youden'])
roc_summary=[]
for lo,hi in [(.3,.45),(.45,.6),(.6,.75),(.75,.9),(.9,1)]:
    rr=[r for r in roc_rows if lo<=r['iou'] and (r['iou']<hi or hi==1 and r['iou']<=1)]
    s=sum(r['success'] for r in rr)
    roc_summary.append(dict(kind='iou_bin',bin=f'[{lo},{hi}{"]" if hi==1 else ")"}',n=len(rr),success=s,failure=len(rr)-s,success_rate=s/len(rr)))
roc_summary.append(dict(kind='overall',n=100,success=len(positive),failure=len(negative),success_rate=len(positive)/100,auc=auc,**best))
rounded_tp=sum(p>=.647 for p in positive);rounded_tn=sum(n<.647 for n in negative)
roc_summary.append(dict(kind='rounded_threshold_literal',threshold=.647,n=100,tp=rounded_tp,tn=rounded_tn,
    sensitivity=rounded_tp/len(positive),specificity=rounded_tn/len(negative),accuracy=(rounded_tp+rounded_tn)/100,
    note='論文の0.647は丸め表示。実際に0.647以上で分類すると最適閾値の1陽性が除外される'))
write_csv('roc_retrieval_summary.csv',roc_summary)
write_csv('roc_trial_audit.csv',roc_rows)
write_csv('roc_threshold_points.csv',points)

# All named historical CSV snapshots are compared, without changing labels.
for p in sorted((R/'results').iterdir()):
    if p.is_file() and (p.name.startswith('trials') or p.name.startswith('experiment_plan')) and p.name not in ['trials.csv','experiment_plan.csv','experiment_plan_metadata.json']:
        for old in rows(p):
            tid=old.get('trial_id'); now=next((x for x in roc if x['trial_id']==tid),None)
            if now and old.get('success') not in ('',None) and old.get('success')!=now['success']:
                record_audit.append(dict(dataset='ROC75',event='historical_label_difference',trial_id=tid,
                    old_manual_success=old['success'],new_manual_success=now['success'],source=rel(p),
                    reason='歴史的スナップショット間の差。古い別実行を含み得るためラベル訂正の証明ではない',
                    old_timestamp=old.get('timestamp'),new_timestamp=now['timestamp'],
                    same_timestamp=old.get('timestamp')==now['timestamp'] if old.get('timestamp') else None))
write_csv('experiment_record_audit.csv',record_audit)

recognition_summary=[]
for name,path,timekey,scale,height in [
    ('20261210_offline90','analysis/recognition_offline_current_20261210/recognition_results.csv','recognition_total_s',1,'longitudinal90'),
    ('20261130_old_cameraY','captures/thesis/ret/reevaluation_sam3_latest_20261130_180905/results.csv','recognition_total_time_ms',.001,'cameraY100')]:
    rr=rows(path)
    for metric,values in [('iou',[float(x['iou']) for x in rr]),('width_absolute_error_mm',[float(x['width_abs_error_mm']) for x in rr if x['width_valid'].lower()=='true']),('recognition_seconds',[float(x[timekey])*scale for x in rr])]:
        recognition_summary.append(dict(dataset=name,height_definition=height,metric=metric,**stats(values),source=path))
write_csv('recognition_metrics_recomputed.csv',recognition_summary)

backup_overview=[]
for p in sorted((M/'backups').glob('*/summary.json')):
    j=js(p)
    backup_overview.append(dict(source=rel(p),**{k:j.get(k) for k in ['completed_trials','success_count','failure_count','total_attempt_count']}))
write_csv('preliminary_backup_overview.csv',backup_overview)

write_json('computed_summary.json',dict(
    scope='2026-12-11指定リポジトリの保存記録。hardware/inferenceなし',
    current_success=current,success_scenarios=success_summaries,roc=roc_summary,
    book_width=stats([b['registered_measured_width_mm'] for b in book_rows]),
    correction=correction_summary,inclination=incl_summary,inclination_bins=incl_bins,
    maximum_absolute_inclination=max((r for r in inclinations if r['is_retained_first'] and r['camera_xy_inclination_deg'] is not None),key=lambda r:abs(r['camera_xy_inclination_deg'])),
    failure_program_counts=dict(Counter(a['program_status'] for a in attempts)),
    historical_first_execution_status=dict(Counter(r['phase'] for r in historical_rows)),
    historical_confirmed_success=sum(r['final_manual_success']==1 for r in historical_rows),
    historical_confirmed_failure=sum(r['final_manual_success']==0 for r in historical_rows),
    historical_first_success_confirmed=sum(r['phase']=='recorded' and r['first_program_status']=='success' and r['final_manual_success']==1 for r in historical_rows),
    historical_recorded_attempts=sum(r['attempt_count'] for r in historical_rows),
    historical_pending_ids=[r['trial_id'] for r in historical_rows if r['phase']!='recorded'],
    recognition=recognition_summary,record_audit_rows=len(record_audit),csv_json_issues=ISSUES,
    result_times=[min(r['timestamp'] for r in results),max(r['timestamp'] for r in results)],
    roc_times=[min(r['timestamp'] for r in roc if r['timestamp']),max(r['timestamp'] for r in roc)],
    roc_missing_timestamp_ids=[r['trial_id'] for r in roc if not r['timestamp']] ))
changed=[]
for item in MANIFEST.values():
    p=Path(item['path']); b=p.read_bytes()
    if len(b)!=item['size'] or hashlib.sha256(b).hexdigest()!=item['sha256']:
        changed.append(str(p))
write_json('input_manifest.json',list(MANIFEST.values()))
write_json('verification.json',dict(input_files=len(MANIFEST),changed=changed,csv_json_issues=ISSUES,
    totals_assertions_passed=True,hardware_imports=False,inference=False,source_mutations=False))
assert not changed
print(json.dumps(dict(inputs=len(MANIFEST),mismatches=len(ISSUES),success=current,roc=roc_summary[-2],historical_pending=['025','066']),ensure_ascii=False,indent=2))
