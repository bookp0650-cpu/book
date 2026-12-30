#!/usr/bin/env python3
"""Independent readback validation and preservation audit for this investigation."""
import ast
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def rows(name):
    with (OUT / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(name, records):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(records)


def main():
    roc = rows('roc_final_100_heights.csv')
    attempts = rows('manip_all_111_attempt_heights.csv')
    finals = rows('manip_final_100_heights.csv')
    original = rows('recognition_original_20261017_heights.csv')
    formal = rows('recognition_formal_remove_islands_100_heights.csv')
    nov = rows('recognition_reevaluation_20261130_heights.csv')
    comparison = rows('offline_same_cloud_75_vs_90.csv')
    assert len(roc) == 100 and len({r['trial_id'] for r in roc}) == 100
    assert all(float(r['configured_height_mm']) == 75 for r in roc)
    assert all(r['selected_height_mm'] and r['target_camera_m'] for r in roc)
    assert sum(r['height_fallback_used'] == 'True' for r in roc) == 2
    assert len(attempts) == 111 and len(finals) == 100
    assert len({r['trial_id'] for r in finals}) == 100
    assert all(float(r['configured_height_mm']) == 90 for r in attempts)
    missing = [r for r in attempts if not r['selected_height_mm']]
    assert len(missing) == 1 and (missing[0]['trial_id'], missing[0]['attempt_id']) == ('098', '1')
    assert all(r['selected_height_mm'] for r in finals)
    assert all(r['height_fallback_used'] == 'False' for r in finals)
    assert len(original) == len(formal) == len(nov) == 100
    assert all(float(r['configured_height_mm']) == 100 for r in original + formal + nov)
    assert sum(not r['selected_height_mm'] for r in formal) == 13
    assert all(r['height_definition'] == 'camera_Y_minus_min_Y' for r in original + formal + nov)
    assert all(r['saved_point_reproduced'] == 'True' for r in original + nov)
    assert len(comparison) == 410
    assert all(r['ok_75'] == r['ok_90'] == 'True' for r in comparison)
    assert sum(r['saved_target_reproduced'] == 'True' for r in comparison) == 210
    assert sum(bool(r.get('delta_base_mm')) for r in comparison) == 210

    preserved = {}
    for name in ['protected_sources_before.json', 'additional_source_hashes_before.json']:
        preserved.update(json.loads((OUT / name).read_text()))
    inputs = json.loads((OUT / 'input_manifest_before.json').read_text())
    preserved.update({p: v['sha256'] for p, v in inputs.items()})
    preserved.update(json.loads((OUT / 'development_record_hashes.json').read_text()))
    for r in json.loads((OUT / 'figure_input_integrity.json').read_text()):
        preserved[r['rgb_path']] = r['sha256_before']
    changed = {}
    for name, old in preserved.items():
        p = Path(name) if name.startswith('/') else ROOT / name
        h = digest(p)
        if old != h:
            changed[name] = {'before': old, 'after': h}
    assert not changed, changed

    # Extract the two requested tables as editable CSV copies of the report.
    lines = (OUT / 'REPORT.md').read_text().splitlines()
    for header, name in [('| 評価実験 |', 'paper_experiment_summary_table.csv'),
                         ('| 条件 | ROC正式100試行', 'roc_vs_manip_conditions.csv')]:
        start = next(i for i, line in enumerate(lines) if line.startswith(header))
        table = []
        for i in range(start, len(lines)):
            line = lines[i]
            if not line.startswith('|'):
                break
            if i == start + 1:
                continue
            table.append([x.strip() for x in line.strip('|').split('|')])
        assert len({len(r) for r in table}) == 1
        write_csv(name, table)

    for p in OUT.glob('*.py'):
        ast.parse(p.read_text())
    before = (OUT / 'git_status_before.txt').read_text().splitlines()
    after = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True).splitlines()
    (OUT / 'git_status_after.txt').write_text('\n'.join(after) + '\n')
    added, removed = sorted(set(after) - set(before)), sorted(set(before) - set(after))
    # Existing analysis/ can already be represented by one untracked-directory entry.
    assert not removed, removed
    assert all('analysis/recognition_offline_current_20261210' in line or line == '?? analysis/' for line in added), added
    report = {
        'verified_at_jst': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'preserved_path_entries_checked': len(preserved), 'changed_inputs_or_sources': changed,
        'roc_trials': len(roc), 'manip_attempts': len(attempts), 'manip_final_trials': len(finals),
        'original_recognition_scenes': len(original), 'formal_recognition_scenes': len(formal),
        'formal_height_missing_due_to_unsaved_replay_cloud': 13,
        'nov30_recognition_scenes': len(nov), 'offline_pointcloud_pairs': len(comparison),
        'reproduced_saved_longitudinal_targets': 210, 'reproduced_saved_legacy_targets': 200,
        'reproduced_saved_base_points': 210,
        'csv_readback_and_source_syntax_checks': 'passed',
        'git_status_added_lines': added, 'git_status_removed_lines': removed,
        'no_hardware_camera_inference_ransac_executed': True,
        'scope_of_offline_comparison': 'target selection and pre-tracking reaching differences only',
        'output_directory': str(OUT),
    }
    (OUT / 'final_integrity_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    outputs = {str(p.relative_to(OUT)): {'sha256': digest(p), 'bytes': p.stat().st_size}
               for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'output_manifest.json'}
    (OUT / 'output_manifest.json').write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
