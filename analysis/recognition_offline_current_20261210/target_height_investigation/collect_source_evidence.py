#!/usr/bin/env python3
"""Static source/history excerpts only. Never import the application."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FILES = [
    'Retrieval_integration_SAM3.py', 'Retrieval_integration_from_capture_roop.py',
    'Retrieval_integration_ROC.py', 'Retrieval_integration_input_SAM3.py',
    'Retrieval_integration_SAM3_ridai_festival.py',
    'detection/pro_handbook/sam_py_demo/modules/grip_point.py',
    'detection/pro_handbook/sam_py_demo/modules/pca_vector.py',
    'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
    'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
    'detection/pro_handbook/sam_py_demo/get_book_points_no_mask_merge_no_side_filter.py',
    'detection/pro_handbook/sam_py_demo/modules/sam2_compatible_geometry.py',
    'detection/pro_handbook/thesis/thesis_ret.py',
    'detection/pro_handbook/thesis/export_remove_islands_refined.py',
    'captures/thesis/manip_100test/script/experiment_recognition.py',
    'captures/thesis/manip_100test/script/retrieval_100test_worker.py',
    'captures/thesis/manip_100test/script/experiment_arm.py',
    'captures/thesis/manip_100test/script/experiment_tracking.py',
    'xarm7/control/xarm7.py', 'xarm7/control/robot_base_coordinate.py',
    'storage/config.py', 'Retrieval_integration.yaml',
    'Dynamixel_win_pro_hand_book/HandBook_Retrieval_rot.py',
    'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml',
]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def main():
    source_hashes = {}
    inventory = []
    excerpts = []
    pattern = re.compile(r'target_height_m|target_height_from_bottom_m|selected_height_from_bottom_m|find_target_point|run_capture_and_pca|STORAGE_CAPTURE_Z_OFFSET_MM')
    for name in FILES:
        p = ROOT / name
        text = p.read_text()
        source_hashes[name] = digest(p)
        lines = text.splitlines()
        selected = set()
        for i, line in enumerate(lines):
            if pattern.search(line):
                selected.update(range(max(0, i - 2), min(len(lines), i + 5)))
        excerpts.append('\nFILE: ' + name + '\nSHA256: ' + source_hashes[name])
        last = -2
        for i in sorted(selected):
            if i != last + 1:
                excerpts.append('...')
            excerpts.append(f'{i+1:5d}: {lines[i]}')
            last = i
        if not name.endswith('.py'):
            continue
        tree = ast.parse(text)
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                args = [a.arg for a in n.args.args + n.args.kwonlyargs]
                if any('height' in a for a in args) or n.name in ['find_target_point', 'find_target_point_longitudinal']:
                    inventory.append({'path': name, 'line': n.lineno, 'kind': 'function_definition',
                                      'name': n.name, 'signature_arguments': ast.unparse(n.args)})
            if isinstance(n, ast.Call):
                fn = ast.unparse(n.func)
                if fn.endswith(('find_target_point', 'find_target_point_longitudinal',
                                'run_capture_and_pca_sam3_refined_sam2_width',
                                'run_capture_and_pca_offline_sam3_refined_sam2_width',
                                'run_capture_and_pca_offline_sam3_refined_median_depth', '_depth_and_pca')):
                    inventory.append({'path': name, 'line': n.lineno, 'kind': 'call', 'name': fn,
                                      'height_keywords': {k.arg: ast.unparse(k.value) for k in n.keywords if k.arg and 'height' in k.arg},
                                      'positional_arguments': [ast.unparse(a) for a in n.args]})
    (OUT / 'source_excerpts.txt').write_text('\n'.join(excerpts) + '\n')
    (OUT / 'source_call_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'additional_source_hashes_before.json').write_text(json.dumps(source_hashes, indent=2) + '\n')

    snapshots = OUT / 'historical_sources'
    snapshots.mkdir(exist_ok=True)
    for commit, paths in [
        ('ccc9343', ['Retrieval_integration.py',
                     'detection/pro_handbook/sam_py_demo/get_book_points_revised.py',
                     'detection/pro_handbook/sam_py_demo/modules/grip_point.py']),
        ('df0066f', ['detection/pro_handbook/sam_py_demo/modules/grip_point.py']),
        ('8e2038f', ['Retrieval_integration_from_capture_roop.py']),
        ('bcd7886', ['Retrieval_integration_from_capture_roop.py',
                    'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py']),
    ]:
        for name in paths:
            (snapshots / (commit + '__' + name.replace('/', '__'))).write_text(git('show', f'{commit}:{name}'))
    (OUT / 'git_75mm_introduction.patch').write_text(git('show', 'df0066f', '--',
            'detection/pro_handbook/sam_py_demo/modules/grip_point.py',
            'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py'))
    (OUT / 'git_90mm_override_introduction.patch').write_text(git('show', 'bcd7886', '--',
            'Retrieval_integration_from_capture_roop.py',
            'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
            'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py'))
    log = git('log', '--all', '--format=%H %ad %s', '--date=iso', '-G',
              'target_height_m|find_target_point_longitudinal|y_offset_m', '--', *FILES)
    (OUT / 'git_height_history.txt').write_text(log + '\nREFLOG\n' + git('reflog', '-15', '--format=%H %gd %gs'))

    session = Path('/home/book/.codex/sessions/2026/08/04/rollout-2026-08-04T20-39-17-019fcc92-25dc-70c0-b1ba-18911481f4fd.jsonl')
    attachment = Path('/home/book/.codex/attachments/9b771fa4-f01d-4c0b-9196-70a7116c90fb/pasted-text.txt')
    records = []
    for number, line in enumerate(session.open(), 1):
        d = json.loads(line)
        p = d.get('payload', {})
        if number in [9, 126, 162, 175, 180]:
            rec = {'path': str(session), 'line': number, 'timestamp_utc': d.get('timestamp'),
                   'payload_type': p.get('type'), 'role': p.get('role')}
            if p.get('type') == 'message':
                rec['text'] = '\n'.join(v.get('text', '') for v in p.get('content', []))
            else:
                inp = p.get('input', '')
                matches = list(re.finditer(r'find_target_point_longitudinal|target_height_m|bottom \+75mm', str(inp)))
                rec['patch_excerpts'] = [str(inp)[max(0, m.start()-100):m.end()+180] for m in matches[:4]]
            records.append(rec)
    (OUT / 'development_record_75mm.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'development_request_20260804_75mm.txt').write_text(attachment.read_text())
    development_sources = {str(session): digest(session), str(attachment): digest(attachment)}
    (OUT / 'development_record_hashes.json').write_text(json.dumps(development_sources, indent=2) + '\n')

    # Record candidate log observations without confusing them with edit dates.
    observed = []
    for month in ['08', '11']:
        for path in sorted((Path('/home/book/.codex/sessions/2026') / month).rglob('*.jsonl')):
            for number, line in enumerate(path.open(), 1):
                if re.search(r'target_height_m.{0,12}0\.09', line):
                    d = json.loads(line)
                    observed.append({'path': str(path), 'line': number, 'timestamp_utc': d.get('timestamp'),
                                     'evidence_type': 'first literal observation in this session; not proof of modification time'})
                    break
    (OUT / '90mm_session_observations.json').write_text(json.dumps(observed, ensure_ascii=False, indent=2) + '\n')

    # Save line-numbered motion excerpts separately, preserving source context.
    motion = []
    for name, lo, hi in [
        ('xarm7/control/robot_base_coordinate.py', 55, 127),
        ('xarm7/control/xarm7.py', 663, 735),
        ('xarm7/control/xarm7.py', 180, 200),
        ('captures/thesis/manip_100test/script/retrieval_100test_worker.py', 855, 879),
        ('captures/thesis/manip_100test/script/retrieval_100test_worker.py', 917, 955),
        ('captures/thesis/manip_100test/script/retrieval_100test_worker.py', 1128, 1149),
    ]:
        motion.append('\nFILE: ' + name)
        lines = (ROOT / name).read_text().splitlines()
        motion.extend(f'{i+1:5d}: {lines[i]}' for i in range(lo - 1, min(hi, len(lines))))
    (OUT / 'motion_source_excerpts.txt').write_text('\n'.join(motion) + '\n')
    print('Saved static source, Git snapshots, and development evidence.')


if __name__ == '__main__':
    main()
