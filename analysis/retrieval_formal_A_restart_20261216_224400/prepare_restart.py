"""One-shot archive and independent preparation; no robotics imports or execution."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'captures/thesis/manip_100test/script/formal75'
OLD = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_20261216'
sys.path.insert(0, str(SCRIPTS))
import experiment_conditions as conditions
import experiment_runtime as runtime

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')

def inventory(root):
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise RuntimeError(f'Unexpected symlink: {path}; manual backup review required')
        if path.is_file():
            files[str(path.relative_to(root))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    return files

def process_check():
    found = []
    tokens = ('retrieval_100test', 'paddle_ocr_worker', '_persistent_ocr_worker',
              'ocr_worker.py', 'Retrieval_integration_from_capture_roop.py')
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = [a.decode(errors='replace') for a in p.read_bytes().split(b'\0') if a]
        except (FileNotFoundError, ProcessLookupError):
            continue
        if any('\n' not in a and any(t in Path(a).name for t in tokens) for a in args):
            found.append({'pid': int(p.parent.name), 'args': args})
    if found:
        raise RuntimeError(f'Active experiment/OCR process; no signals or backup: {found}')
    return found

def state(root):
    s = runtime.Session(root)
    s.load()
    return {'summary': runtime.summary_for(s.rows, s.attempt_rows),
            'pending': [{'trial_id': m['trial_id'], 'phase': m['phase'],
                         'restoration_confirmed': m['restoration_confirmed']} for m in s.pending],
            'restoration_waiting': s.needs_restoration,
            'next_plan': s.next_plan,
            'launch_record_exists': (root / 'experiment_start.json').exists()}

def command(args, log):
    result = subprocess.run([sys.executable, '-B', str(SCRIPTS / 'retrieval_100test.py'), *args],
                            cwd=ROOT, capture_output=True, text=True)
    (OUT / log).write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f'{args}: {result.returncode}; see {log}')

def main():
    stamp = datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
    backup = ROOT / f'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_{stamp}'
    new = ROOT / f'captures/thesis/manip_100test_75mm_formal_A_restart_{stamp}'
    assert not backup.exists() and not new.exists()
    process_check()
    # Lock the existing inode read-only: never enter old Session (which can repair records).
    with (OLD / '.experiment.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process_check()
        old_conditions = conditions.validate_prepared(OLD)
        old_state = state(OLD)
        command(['--status', '--results-root', str(OLD)], 'old_status.log')
        before = inventory(OLD)
        total_bytes = sum(f['bytes'] for f in before.values())
        assert shutil.disk_usage(OLD).free > total_bytes * 2 + 1024 ** 3
        backup.mkdir(parents=True)
        print(f'BACKUP {backup}: {len(before)} files, {total_bytes} bytes', flush=True)
        shutil.copytree(OLD, backup / 'experiment', copy_function=shutil.copy2)
        copied = inventory(backup / 'experiment')
        assert copied == before, 'Backup file hashes/count/size differ'
        assert inventory(OLD) == before, 'Original changed during backup'
        save(backup / 'file_manifest.json', before)
        # Preserve current frozen sources/configs plus the full dedicated program, including tests.
        source_hashes = dict(old_conditions['conditions']['source_sha256'])
        for p in SCRIPTS.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                rel = str(p.relative_to(ROOT))
                if rel in source_hashes:
                    assert source_hashes[rel] == sha(p)
                source_hashes[rel] = sha(p)
        source_hashes['Retrieval_integration_from_capture_roop.py'] = sha(ROOT / 'Retrieval_integration_from_capture_roop.py')
        for rel, expected in source_hashes.items():
            src = ROOT / rel
            assert sha(src) == expected
            dst = backup / 'source_snapshot' / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            assert sha(dst) == expected
        source_manifest = inventory(backup / 'source_snapshot')
        save(backup / 'source_manifest.json', source_manifest)
        verification = {'verified_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
                        'source': str(OLD), 'backup': str(backup / 'experiment'),
                        'source_file_count': len(before), 'backup_file_count': len(copied),
                        'source_bytes': total_bytes, 'backup_bytes': sum(x['bytes'] for x in copied.values()),
                        'all_sha256_equal': True, 'original_unchanged': True,
                        'extra_source_files': len(source_manifest),
                        'extra_source_bytes': sum(x['bytes'] for x in source_manifest.values()),
                        'extra_source_all_sha256_equal': True}
        save(backup / 'verification.json', verification)
        print('BACKUP_VERIFIED', flush=True)
        process_check()
        command(['--prepare', '--results-root', str(new)], 'prepare.log')
        new_conditions = conditions.validate_prepared(new)
        assert new_conditions['conditions'] == old_conditions['conditions']
        assert new_conditions['plan_sha256'] == old_conditions['plan_sha256']
        assert (new / 'experiment_plan.csv').read_bytes() == (OLD / 'experiment_plan.csv').read_bytes()
        assert (new / 'experiment.json').read_bytes() == (OLD / 'experiment.json').read_bytes()
        # Existing management preflight is disk-only; creates empty result tables and zero summary.
        with runtime.Session(new) as session:
            session.preflight()
        ns = state(new)
        summary = ns['summary']
        for key in ('completed_trials', 'success_count', 'failure_count', 'total_attempt_count', 'total_retry_count'):
            assert summary[key] == 0
        assert not ns['pending'] and ns['restoration_waiting'] is None and not ns['launch_record_exists']
        assert ns['next_plan']['trial_id'] == '001'
        assert ns['next_plan']['book_title'] == '簡単実践ロボットシミュレーション'
        plan = list(csv.DictReader((new / 'experiment_plan.csv').open()))
        assert len(plan) == 100 and len({p['book_title'] for p in plan}) == 20
        command(['--status', '--results-root', str(new)], 'new_status.log')
        assert inventory(OLD) == before, 'Old data changed'
        assert inventory(backup / 'experiment') == before, 'Backup changed'
        for rel, expected in source_hashes.items():
            assert sha(ROOT / rel) == expected
        process_check()
        with (new / '.experiment.lock').open('rb') as newlock:
            fcntl.flock(newlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(newlock, fcntl.LOCK_UN)
        record = {'recorded_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
                  'reason_verbatim': 'カメラを回していなかったこと',
                  'reason_source': 'operator request; camera identity/recording status not independently verified',
                  'old_root': str(OLD), 'backup_root': str(backup), 'new_root': str(new),
                  'old_state': old_state, 'new_state': ns, 'backup_verification': verification,
                  'old_records_unchanged': True, 'old_pending_not_adjudicated': True,
                  'physical_restoration_not_confirmed_by_this_work': True,
                  'old_results_excluded_from_new_aggregate': True,
                  'fixed_conditions_exactly_equal': True, 'plan_bytes_exactly_equal': True,
                  'experiment_metadata_bytes_exactly_equal': True,
                  'old_conditions_file_sha256': sha(OLD / 'experiment_conditions.json'),
                  'new_conditions_file_sha256': sha(new / 'experiment_conditions.json'),
                  'condition_file_difference': 'new preparation timestamp only',
                  'fixed_source_count': len(old_conditions['conditions']['source_sha256']),
                  'fixed_recognition_model_count': len(old_conditions['conditions']['recognition_model_sha256']),
                  'prestart_condition_validation_passed': True, 'disk_preflight_passed': True,
                  'experiment_and_ocr_workers': [], 'new_lock_released': True,
                  'hardware_or_service_operations': False, 'free_bytes_after': shutil.disk_usage(new).free}
        assert {k:v for k,v in old_conditions.items() if k != 'prepared_at'} == {k:v for k,v in new_conditions.items() if k != 'prepared_at'}
        save(backup / 'restart_record.json', record)
        evidence = new / 'restart_provenance'
        evidence.mkdir()
        save(evidence / 'restart_record.json', record)
        save(OUT / 'verification.json', record)
        print(json.dumps({'backup':str(backup), 'new':str(new), 'files':len(before), 'bytes':total_bytes,
                          'old_pending':old_state['pending'], 'new_state':ns}, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
