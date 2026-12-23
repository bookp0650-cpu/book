"""Outcome gates and journal-first administrative decisions; no hardware imports."""
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

KNOWN_FAILURES = frozenset({
    'recognition_failed', 'width_estimation_failed', 'tracking_failed',
    'calculation_failed', 'current_threshold', 'empty_grasp',
    'correction_limit_exceeded',
})


def outcome_gate(group):
    """Never infer physical success from timing, absence of errors, or operator Y."""
    entry = group['attempts'][-1]
    status = entry['row']['program_status']
    details = entry.get('details', {})
    if ('recognition_geometry_definition' in details
            and (entry['row'].get('estimated_book_width_mm') is None
                 or entry['row']['estimated_book_width_mm'] <= 0)):
        return 'failure_only'
    failures = {e['status'] for e in entry.get('details', {}).get('failure_events', [])}
    if status in KNOWN_FAILURES or failures & KNOWN_FAILURES:
        return 'failure_only'
    if status == 'success':
        return 'operator_decision'
    return 'pending'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def recover_transaction(session):
    """Replay only byte-exact before/after images, under the experiment lock."""
    from experiment_runtime import atomic_bytes, atomic_json
    pointer = session.root / 'adjudications' / 'pending.json'
    if not pointer.exists():
        return
    if session._lock is None:
        raise RuntimeError('Administrative transaction needs locked recovery')
    info = json.loads(pointer.read_text())
    directory = session.root / 'adjudications' / info['event_id']
    event_path = directory / 'event.json'
    if digest(event_path.read_bytes()) != info['event_sha256']:
        raise RuntimeError('Administrative event checksum mismatch')
    event = json.loads(event_path.read_text())
    writes = []
    for item in event['files']:
        target = session.root / item['path']
        if not target.resolve().is_relative_to(session.root) or target.is_symlink():
            raise RuntimeError('Administrative target escapes experiment')
        before = (directory / item['before_file']).read_bytes() if item['before_file'] else None
        after = (directory / item['after_file']).read_bytes()
        if (digest(after) != item['after_sha256'] or
                (before is not None and digest(before) != item['before_sha256'])):
            raise RuntimeError('Administrative snapshot checksum mismatch')
        current = target.read_bytes() if target.exists() else None
        if current not in (before, after):
            raise RuntimeError(f'Concurrent or unrelated modification: {target}')
        writes.append((target, after))
    for target, data in writes:
        atomic_bytes(target, data)
    atomic_json(directory / 'committed.json', {'event_id': event['event_id'], 'committed': True})
    pointer.unlink()
    fd = os.open(str(pointer.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def administrative_decision(session, trial_id, attempt_id, success, reason, evidence,
                            *, resolve_pending=False, category='operator_observation'):
    """Only the same final attempt's decision may change. Original bytes survive."""
    from experiment_conditions import check_destination, now_jst
    from experiment_runtime import (RESULT_FIELDS, BOOK_SUMMARY_FIELDS, atomic_bytes,
                                    atomic_json, csv_bytes, summary_for, book_summary_for)
    check_destination(session.root)
    if session._lock is None:
        raise RuntimeError('An exclusive experiment lock is required')
    session.load()
    if success not in (0, 1) or not reason.strip():
        raise ValueError('Decision and a nonempty reason are required')
    if category not in ('operator_observation', 'external_interruption'):
        raise ValueError('Unknown adjudication category')
    paths = [Path(p).resolve() for p in evidence]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError('At least one existing evidence file is required')
    matches = [g for g in session.manifests if g['trial_id'] == trial_id]
    if len(matches) != 1:
        raise ValueError('Exact existing experiment ID is required')
    original = matches[0]
    if attempt_id != len(original['attempts']):
        raise ValueError('Only this experiment\'s final attempt can be adjudicated; reassignment forbidden')
    if any(e['phase'] != 'recorded' for e in original['attempts']):
        raise RuntimeError('Finish stopped review and archive all attempts before adjudication')
    gate = outcome_gate(original)
    if success and gate == 'failure_only':
        raise ValueError('Known program failure cannot be registered as success')
    if category == 'external_interruption' and (gate != 'pending' or success or any(
            outcome_gate({**original, 'attempts': original['attempts'][:i]}) == 'failure_only'
            for i in range(1, len(original['attempts']) + 1))):
        raise ValueError('Task failure/success cannot be reclassified as external interruption')
    stage = original['attempts'][-1].get('details', {}).get('execution_stage')
    if success and gate == 'pending' and stage != 'extraction_returned':
        raise ValueError('No recorded extraction completion; keep Pending, success cannot be inferred')
    old = original['result']
    if resolve_pending:
        if old is not None:
            raise ValueError('Already decided; use correction')
    elif old is None:
        raise ValueError('Undecided experiment; use evidence-based Pending resolution')
    elif old['manual_success'] == success:
        raise ValueError('No change to the decision')
    elif session.pending:
        raise RuntimeError('Resolve the unfinished experiment before correcting completed results')

    event_id = uuid.uuid4().hex
    directory = session.root / 'adjudications' / event_id
    directory.mkdir(parents=True, exist_ok=False)
    proofs = []
    for index, path in enumerate(paths):
        data = path.read_bytes()
        name = f'evidence_{index:03d}.bin'
        atomic_bytes(directory / name, data)
        proofs.append({'original_path': str(path), 'saved_file': name, 'sha256': digest(data)})
    event = {'schema_version': 1, 'event_id': event_id,
             'kind': 'pending_resolution' if resolve_pending else 'decision_correction',
             'trial_id': trial_id, 'attempt_id': attempt_id,
             'before_success': None if old is None else old['manual_success'],
             'after_success': success, 'recorded_at': now_jst(), 'reason': reason.strip(),
             'evidence': proofs, 'category': category, 'program_gate': gate, 'files': []}
    group = copy.deepcopy(original)
    row = copy.deepcopy(old) if old is not None else session.build_result(group)
    row['manual_success'] = success
    if old is None and not success:
        row['failure_reason'] = f'{category}: {reason}; {row["failure_reason"] or ""}'
    group.setdefault('original_decision', copy.deepcopy(old))
    group.setdefault('decision_history', []).append({k: v for k, v in event.items() if k != 'files'})
    group['result'], group['phase'] = row, 'recorded'
    groups = [group if g['trial_id'] == trial_id else g for g in session.manifests]
    results = [g['result'] for g in groups if g['result'] is not None]
    attempts = [e['row'] for g in groups for e in g['attempts'] if e['phase'] == 'recorded']
    outputs = {
        str(Path(group['trial_directory']).relative_to(session.root) / 'result.json'): json_bytes(group),
        'results.csv': csv_bytes(RESULT_FIELDS) + b''.join(csv_bytes(RESULT_FIELDS, r) for r in results),
        'summary.json': json_bytes(summary_for(results, attempts)),
        'book_summary.csv': csv_bytes(BOOK_SUMMARY_FIELDS) + b''.join(
            csv_bytes(BOOK_SUMMARY_FIELDS, r) for r in book_summary_for(session.books, results, attempts)),
    }
    for index, (relative, after) in enumerate(outputs.items()):
        target = session.root / relative
        before = target.read_bytes() if target.exists() else None
        before_name = f'{index:02d}.before' if before is not None else None
        after_name = f'{index:02d}.after'
        if before is not None:
            atomic_bytes(directory / before_name, before)
        atomic_bytes(directory / after_name, after)
        event['files'].append({'path': relative, 'before_file': before_name, 'after_file': after_name,
                               'before_sha256': None if before is None else digest(before),
                               'after_sha256': digest(after)})
    atomic_json(directory / 'event.json', event)
    atomic_json(session.root / 'adjudications' / 'pending.json',
                {'event_id': event_id, 'event_sha256': digest((directory / 'event.json').read_bytes())})
    recover_transaction(session)
    session.load()
    if len(session.rows) != len(results) or session.rows != list(csv.DictReader(
            io.StringIO(outputs['results.csv'].decode()))):
        raise RuntimeError('Administrative result verification failed')
    return event
