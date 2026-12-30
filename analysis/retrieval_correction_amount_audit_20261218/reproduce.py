#!/usr/bin/env python3
"""Read saved files only. Standard library only; never import experiment modules.

python -B analysis/retrieval_correction_amount_audit_20261218/reproduce.py
Each execution creates a NEW timestamped output directory unless --output names
an empty directory (the directory containing this script may contain the script).
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from datetime import datetime, timezone, timedelta
from decimal import Decimal

ROOT = Path('/home/book/pro_book_SAM3/pro_hand_book_python')
SERIES = 'manip_100test_75mm_formal_A_restart_20261217_201515'
DATA = ROOT / 'captures/thesis' / SERIES
RUNTIME = DATA.with_name(SERIES + '_runtime')
CODE = ROOT / 'captures/thesis/manip_100test/script/formal75'
INPUTS = {}
CHECKS = collections.Counter()


def rel(p):
    return str(Path(p).relative_to(ROOT))


def read(p):
    p = Path(p)
    b = p.read_bytes()
    INPUTS[str(p)] = hashlib.sha256(b).hexdigest()
    return b.decode('utf-8-sig')


def js(p):
    return json.loads(read(p))


def rows(p):
    return list(csv.DictReader(read(p).splitlines()))


def check(ok, label):
    if not ok:
        raise ValueError('Evidence mismatch: ' + label)
    CHECKS[label.split(':')[0]] += 1


def same(a, b):
    if a in ('', None) and b in ('', None):
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9)
    except (ValueError, TypeError):
        return str(a) == str(b)


def compare(a, b, keys, label):
    for k in keys:
        check(same(a.get(k), b.get(k)), f'{label}:{k}')


def write_csv(path, data):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def inventory():
    result = {}
    for base in (DATA, RUNTIME, CODE):
        for p in base.rglob('*'):
            if p.is_file():
                s = p.stat()
                result[rel(p)] = [s.st_size, s.st_mtime_ns]
    return result


def gamma(pose, transform):
    # scipy Rotation.from_euler('xyz') = Rz @ Ry @ Rx; only row Y needed.
    r, p, y = pose[3:]
    sr, cr, sp, cp, sy, cy = math.sin(r), math.cos(r), math.sin(p), math.cos(p), math.sin(y), math.cos(y)
    row_y = [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr]
    return sum(row_y[k] * transform[k][0] for k in range(3))


def classify(c):
    status = c.get('status')
    cmd = c.get('delta_robot_y_mm')
    before, after = c.get('pose_before_mm_rad'), c.get('pose_after_mm_rad')
    valid_pose = lambda x: isinstance(x, list) and len(x) == 6 and all(math.isfinite(v) for v in x)
    if status == 'completed' and c.get('correction_motion_time_s', 0) and valid_pose(before) and valid_pose(after):
        if abs(cmd) >= .1 and abs(cmd) < 10 and abs(after[1] - (c['planning_pose_mm_rad'][1] + cmd)) <= 1.5:
            return 'completed', '採用: completed・同期移動時間・SDK実測前後座標・目標到達の整合を確認'
    if status == 'skipped_below_threshold' and cmd is not None and abs(cmd) < .1 and after is None:
        return 'skipped_below_threshold', '除外: |指令| < 0.10 mmで移動省略; 実移動量は欠測（0補完しない）'
    if status == 'correction_limit_exceeded':
        return 'aborted_at_or_above_limit', '除外: 上限以上で中止'
    if status in ('failed', 'motion_failed'):
        return 'execution_failed', '除外: 実行失敗。実測がある場合も完了群とは分離'
    if status in ('planned', 'not_executed', 'not_executed_or_interrupted'):
        return 'command_only', '除外: 指令のみ、完了未確認'
    return 'unknown', '除外: 完了を確認する記録不足または矛盾'


def stats(records, field, name):
    valid = [r for r in records if r[field] is not None]
    v = [abs(r[field]) for r in valid]
    maximum = max(v)
    peak = [r for r in valid if abs(r[field]) == maximum]
    above = sum(Decimal(str(x)) > Decimal('0.6') for x in v)
    return dict(metric=name, executed_attempt_count=len(records), valid_count=len(v),
                missing_count=len(records)-len(v), mean_abs_mm=statistics.mean(v), max_abs_mm=maximum,
                min_abs_mm=min(v), median_abs_mm=statistics.median(v), population_sd_abs_mm=statistics.pstdev(v),
                strict_gt_0_6_count=above, strict_gt_0_6_percent=above / len(v) * 100,
                equal_0_6_count=sum(Decimal(str(x)) == Decimal('0.6') for x in v),
                mean_over_single_claw_thickness=statistics.mean(v)/.6, max_over_single_claw_thickness=maximum/.6,
                max_trial_attempt=';'.join(f"{r['trial_id']}/A{r['attempt_id']}" for r in peak),
                max_book_title=';'.join(r['book_title'] for r in peak),
                max_initial_or_retry=';'.join(r['initial_or_retry'] for r in peak),
                max_task_success=';'.join(str(r['task_success']) for r in peak))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S_%f')
    out = args.output or ROOT / 'analysis' / ('retrieval_correction_amount_audit_20261218_' + stamp)
    out = out.resolve()
    check(out.is_relative_to(ROOT/'analysis') and out != ROOT/'analysis', 'output confined to analysis')
    if out.exists():
        check(all(p.resolve() == Path(__file__).resolve() for p in out.iterdir()), 'output empty or script only')
    else:
        out.mkdir(parents=True, exist_ok=False)
    before_inventory = inventory()
    conditions = js(DATA/'experiment_conditions.json')
    manifest_sha = INPUTS[str(DATA/'experiment_conditions.json')]
    launcher = read(RUNTIME/'launch.py')
    check("MANIFEST_SHA = '" + manifest_sha + "'" in launcher, 'launcher manifest hash')
    provenance = js(RUNTIME/'snapshot_provenance.json')
    mounts = {x['mount_target']: Path(x['snapshot']) for x in provenance}
    source_rows = []
    for name, expected in conditions['conditions']['source_sha256'].items():
        original = ROOT/name
        effective = mounts.get(str(original), original)
        read(effective)
        actual = INPUTS[str(effective)]
        source_rows.append(dict(logical_path=name, effective_path=rel(effective), expected_sha256=expected,
                                actual_sha256=actual, matches=actual == expected))
        check(actual == expected, 'fixed source hash:' + name)
    check(conditions['conditions']['target_height_m'] == .075, 'fixed height')
    read(DATA/'experiment_plan.csv')
    check(INPUTS[str(DATA/'experiment_plan.csv')] == conditions['plan_sha256'], 'plan hash')
    for f in sorted((DATA/'launches').glob('*.json')) + [DATA/'experiment_start.json']:
        launch = js(f)
        if 'conditions_sha256' in launch:
            check(launch['conditions_sha256'] == manifest_sha and launch['target_height_m'] == .075, 'saved launch condition')
    exp = js(DATA/'experiment.json')
    check(exp['worker_sha256'] == INPUTS[str(CODE/'retrieval_100test_worker.py')], 'experiment worker hash')
    results = rows(DATA/'results.csv')
    attempts = rows(DATA/'attempts.csv')
    saved_summary = js(DATA/'summary.json')
    result_by_id = {r['trial_id']: r for r in results}
    check(len(result_by_id) == len(results) and set(result_by_id) == {f'{i:03}' for i in range(1,101)}, 'committed 001 to 100')
    keys = [(r['trial_id'], int(r['attempt_id'])) for r in attempts]
    check(len(keys) == len(set(keys)), 'attempt primary keys unique')
    journals = {}
    for f in sorted((DATA/'trials').glob('*/result.json')):
        j = js(f)
        check(j['phase'] == 'recorded' and j['trial_id'] in result_by_id, 'committed journal')
        check(j['trial_id'] not in journals, 'journal unique')
        journals[j['trial_id']] = (f,j)
        compare(result_by_id[j['trial_id']], j['result'], result_by_id[j['trial_id']], 'results vs journal')
    journal_keys = {(tid, int(a['row']['attempt_id'])) for tid,(_,j) in journals.items() for a in j['attempts']}
    check(journal_keys == set(keys), 'all journal attempts covered')
    transform = js(ROOT/'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json')['T_cam_tcp']
    output = []
    seen_raw, request_ids = set(), set()
    duplicates = []
    for csv_line, a in enumerate(attempts, 2):
        tid, aid = a['trial_id'], int(a['attempt_id'])
        jf,j = journals[tid]
        ja = next(x for x in j['attempts'] if int(x['row']['attempt_id']) == aid)
        compare(a, ja['row'], a, 'attempt csv vs journal')
        raw, copy = Path(a['original_capture_path']), Path(a['capture_path'])
        check(raw.parent == DATA/'raw_captures' and raw not in seen_raw, 'raw unique and in series')
        seen_raw.add(raw)
        check(raw.name.startswith(f'{tid}_A{aid}_'), 'capture filename key')
        check(copy == jf.parent/str(aid), 'copy path key')
        cp = raw/'tracking/reprojection_y_correction.json'
        c = js(cp)
        check(c == ja['correction'], 'raw correction vs journal')
        manifest = js(jf.parent/f'copy_manifest_{aid}.json')
        for filename in ('tracking/reprojection_y_correction.json', 'tracking/reference_error_mm.json',
                         'tracking/tracking_summary.json', 'attempt_result.json', 'recognition_capture.json'):
            read(raw/filename); read(copy/filename)
            h1,h2 = INPUTS[str(raw/filename)], INPUTS[str(copy/filename)]
            check(h1 == h2 == manifest[filename], 'copy and manifest hash')
            duplicates.append(dict(trial_id=tid, attempt_id=aid, raw_path=rel(raw/filename),
                                   duplicate_copy_path=rel(copy/filename), sha256=h1, counted_once=True))
        ar = js(raw/'attempt_result.json')
        compare(a, ar['row'], a, 'raw attempt vs csv')
        check(ar['correction'] == c, 'raw attempt correction')
        cap = js(raw/'recognition_capture.json')
        check(cap == ja['details']['capture_provenance'], 'capture provenance match')
        check(cap['capture_directory'] == str(raw) and cap['attempt_id'] == aid, 'capture identity')
        check(cap['capture_request_id'] not in request_ids, 'capture request unique')
        request_ids.add(cap['capture_request_id'])
        check(datetime.fromisoformat(a['timestamp']) <= datetime.fromisoformat(cap['requested_at']) < datetime.fromisoformat(cap['rgbd_acquired_at']), 'capture time order')
        check(ja['details']['requested_target_height_m'] == .075, 'attempt height 75mm')
        m = js(raw/'tracking/reference_error_mm.json')
        t = js(raw/'tracking/tracking_summary.json')
        check(t['reference_measurement'] == m, 'tracking summary vs measurement')
        check(t['status'] == 'TRACKING' and not t['error'], 'tracking valid')
        px = m['signed_mean_perpendicular_distance_px']
        mm = px*m['fixed_depth_mm']/m['camera_fx_px']
        check(m['fixed_depth_mm'] == 185 and m['depth_source'] == 'fixed_assumption_not_realsense_measurement', 'fixed conversion depth')
        slope, intercept = m['current_line_x_of_y']
        u,v = m['tcp_projection']['uv_display_px']
        epx = (u - (slope*(v-(m['image_size_wh'][1]-1)/2)+intercept))/math.sqrt(1+slope*slope)
        check(same(epx,px) and same(px,c['error_px']), 'pixel error recalculation')
        check(same(mm,m['signed_mean_perpendicular_distance_mm']) and same(mm,c['signed_tcp_to_book_perpendicular_mm']), 'fixed mm recalculation')
        cosine = math.cos(math.radians(c['reaching_adjusted_roll_deg']))
        g = gamma(c['planning_pose_mm_rad'], transform)
        check(same(g,c['camera_plus_x_in_robot_y']) and abs(g)>=.35, 'rotation projection recalculation')
        cmd = math.copysign(1,g)*mm/abs(cosine)
        check(same(cosine,c['cos_reaching_adjusted_roll']) and same(cmd,c['delta_robot_y_mm']) and same(cmd,c['commanded_delta_y_mm']), 'equation6 command recalculation')
        status, reason = classify(c)
        pre,post = c.get('pose_before_mm_rad'),c.get('pose_after_mm_rad')
        measured = post[1]-pre[1] if pre is not None and post is not None else None
        compare(c, dict(actual_delta_y_mm=measured, actual_delta_robot_y_mm=measured,
                        tcp_y_before_mm=None if pre is None else pre[1], tcp_y_after_mm=None if post is None else post[1]),
                ['actual_delta_y_mm','actual_delta_robot_y_mm','tcp_y_before_mm','tcp_y_after_mm'], 'actual from coordinates')
        r = dict(trial_id=tid, attempt_id=aid, book_title=a['book_title'], book_id=a['book_id'],
                 initial_or_retry='初回' if aid==1 else '再試行', task_success=int(result_by_id[tid]['manual_success']),
                 attempt_program_status=a['program_status'], timestamp=a['timestamp'],
                 classification=status, included=status=='completed', inclusion_reason=reason,
                 recorded_correction_status=c['status'], sdk_return_raw=None,
                 sdk_evidence='戻り値そのものは未保存; fixed workerの戻り値検査・同期移動後のcompleted分岐に基づく',
                 error_px=px, fixed_distance_gap_mm=mm, fixed_distance_mm=m['fixed_depth_mm'],
                 reaching_adjusted_roll_deg=c['reaching_adjusted_roll_deg'], gamma=g,
                 command_signed_mm=c['delta_robot_y_mm'], command_abs_mm=abs(c['delta_robot_y_mm']),
                 command_recalculated_mm=cmd, measured_signed_mm=measured,
                 measured_abs_mm=None if measured is None else abs(measured),
                 signed_difference_abs_mm=None if measured is None else abs(c['delta_robot_y_mm']-measured),
                 before_pose_mm_rad=json.dumps(pre), after_pose_mm_rad=json.dumps(post),
                 tcp_y_before_mm=None if pre is None else pre[1], tcp_y_after_mm=None if post is None else post[1],
                 measured_dx_mm=None if measured is None else post[0]-pre[0],
                 measured_dz_mm=None if measured is None else post[2]-pre[2],
                 planning_vs_pre_y_mm=None if pre is None else c['planning_pose_mm_rad'][1]-pre[1],
                 correction_motion_time_s=c['correction_motion_time_s'],
                 command_gt_0_6=abs(Decimal(str(c['delta_robot_y_mm'])))>Decimal('.6'),
                 measured_gt_0_6=None if measured is None else abs(Decimal(str(post[1]))-Decimal(str(pre[1])))>Decimal('.6'),
                 capture_request_id=cap['capture_request_id'], capture_acquired_at=cap['rgbd_acquired_at'],
                 post_reaching_capture_at=m['post_reaching_capture']['capture_timestamp'],
                 attempts_csv_source=rel(DATA/'attempts.csv')+f':{csv_line}', journal_source=rel(jf)+f'#attempts[{aid-1}]',
                 raw_correction_source=rel(cp), duplicate_correction_source=rel(copy/'tracking/reprojection_y_correction.json'),
                 measurement_source=rel(raw/'tracking/reference_error_mm.json'), raw_attempt_source=rel(raw/'attempt_result.json'))
        output.append(r)
    # Independent inventory path: do not limit search to paths obtained from CSV.
    raw_all = sorted((DATA/'raw_captures').glob('*/tracking/reprojection_y_correction.json'))
    raw_keys, independent_values = [], []
    for f in raw_all:
        match = re.match(r'^(\d{3})_A(\d+)_', f.parent.parent.name)
        check(match is not None, 'raw inventory parse')
        raw_keys.append((match[1],int(match[2])))
        c=js(f)
        if classify(c)[0]=='completed':
            independent_values.append(c['pose_after_mm_rad'][1]-c['pose_before_mm_rad'][1])
    check(len(raw_keys)==len(set(raw_keys)) and set(raw_keys)==set(keys), 'raw inventory coverage')
    for tid,(_,j) in journals.items():
        ids=sorted(int(x['row']['attempt_id']) for x in j['attempts'])
        check(ids == list(range(1,len(ids)+1)) and len(ids)==int(result_by_id[tid]['attempt_count']), 'sequential attempts')
        final=next(x for x in output if x['trial_id']==tid and x['attempt_id']==ids[-1])
        compare(result_by_id[tid], {'commanded_delta_y_mm':final['command_signed_mm'],'actual_delta_y_mm':final['measured_signed_mm']},
                ['commanded_delta_y_mm','actual_delta_y_mm'], 'final result metric match')
    executed=[r for r in output if r['included']]
    summary=[stats(executed,'command_signed_mm','command_equation6'),stats(executed,'measured_signed_mm','measured_tcp_base_y')]
    check(sorted(independent_values)==sorted(r['measured_signed_mm'] for r in executed), 'independent inventory actual match')
    diffs=[r['signed_difference_abs_mm'] for r in executed if r['signed_difference_abs_mm'] is not None]
    pair=dict(valid_count=len(diffs), mean_abs_signed_difference_mm=statistics.mean(diffs), max_abs_signed_difference_mm=max(diffs),
              maximum_ids=[f"{r['trial_id']}/A{r['attempt_id']}" for r in executed if r['signed_difference_abs_mm']==max(diffs)],
              direction_mismatch_ids=[f"{r['trial_id']}/A{r['attempt_id']}" for r in executed if r['command_signed_mm']*r['measured_signed_mm']<0],
              exact_command_actual_equality_count=sum(r['command_signed_mm']==r['measured_signed_mm'] for r in executed))
    counts=collections.Counter(r['classification'] for r in output)
    for k in ('completed','skipped_below_threshold','aborted_at_or_above_limit','command_only','execution_failed','unknown'): counts.setdefault(k,0)
    check(saved_summary['completed_trials']==len(results) and saved_summary['success_count']==sum(int(r['manual_success']) for r in results), 'saved task counts')
    check(saved_summary['total_attempt_count']==len(output) and saved_summary['total_retry_count']==sum(r['attempt_id']>1 for r in output), 'saved attempt counts')
    finals=[r for r in output if r['attempt_id']==int(result_by_id[r['trial_id']]['attempt_count']) and r['measured_signed_mm'] is not None]
    for name,group in [('all_attempts',executed),('final_attempts',finals)]:
        values=[abs(r['measured_signed_mm']) for r in group]
        s=saved_summary[name]
        check(s['actual_correction_sample_count']==len(values), 'existing summary denominator')
        check(same(s['mean_abs_actual_delta_y_mm'],statistics.mean(values)) and same(s['max_abs_actual_delta_y_mm'],max(values)) and same(s['std_abs_actual_delta_y_mm'],statistics.pstdev(values)), 'existing summary statistics')
    evidence=dict(series=rel(DATA), conditions_sha256=manifest_sha, source_files_verified=len(source_rows),
                  classification_counts=dict(counts), pair_comparison=pair,
                  reference_counts=dict(tasks=100,attempts=113,executed=111,skipped=2),
                  observed_counts=dict(tasks=len(results),attempts=len(output),executed=len(executed),skipped=counts['skipped_below_threshold']),
                  all_reference_counts_match=len(results)==100 and len(output)==113 and len(executed)==111 and counts['skipped_below_threshold']==2,
                  gamma_range=[min(r['gamma'] for r in output),max(r['gamma'] for r in output)],
                  max_abs_non_y_translation_mm={k:max(abs(r[k]) for r in executed) for k in ('measured_dx_mm','measured_dz_mm')},
                  max_abs_planning_vs_pre_y_mm=max(abs(r['planning_vs_pre_y_mm']) for r in executed),
                  max_abs_orientation_change_rad=max(abs(json.loads(r['after_pose_mm_rad'])[k]-json.loads(r['before_pose_mm_rad'])[k]) for r in executed for k in (3,4,5)),
                  completion_evidence='completed + positive synchronous-motion duration + SDK get_position poses + target tolerance; raw SDK return not persisted',
                  checks=dict(CHECKS), duplicate_pairs_verified=len(duplicates), raw_inventory_count=len(raw_all))
    write_csv(out/'attempts_113.csv',output)
    write_csv(out/'summary.csv',summary)
    write_csv(out/'source_hashes.csv',source_rows)
    write_csv(out/'duplicate_sources.csv',duplicates)
    write_json(out/'validation.json',evidence)
    write_json(out/'pair_comparison.json',pair)
    write_json(out/'input_sha256.json',INPUTS)
    write_json(out/'input_inventory_before.json',before_inventory)
    changed=[p for p,h in INPUTS.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    after_inventory=inventory()
    protection=dict(sha256_files_checked=len(INPUTS),sha256_changed=changed,
                    inventory_files_checked=len(before_inventory),inventory_unchanged=before_inventory==after_inventory,
                    scope='all files size+mtime in formal data/runtime/formal75; SHA256 for every consumed input and 183 effective fixed sources')
    write_json(out/'preservation_check.json',protection)
    check(not changed and before_inventory==after_inventory,'source preservation')
    print(json.dumps(dict(output=str(out),summary=summary,pair=pair,validation=evidence,preservation=protection),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
