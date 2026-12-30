"""Durable 20-book x 5 experiment journal; no hardware APIs imported here."""
from collections import Counter
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import threading
import time
import uuid

BOOK_COUNT = 20
REPETITIONS = 5
TARGET_TRIALS = BOOK_COUNT * REPETITIONS
TIMES = ['recognition_time_s', 'tracking_time_s', 'correction_calculation_time_s',
         'tracking_to_correction_time_s', 'correction_motion_time_s', 'retrieval_total_time_s']
METRICS = ['error_px', 'commanded_delta_y_mm', 'tcp_y_before_mm', 'tcp_y_after_mm',
           'actual_delta_y_mm', 'abs_actual_delta_y_mm', 'correction_deviation_mm',
           *TIMES, 'correction_status']
PLAN_FIELDS = ['trial_id', 'book_index', 'book_id', 'book_title', 'repetition']
BOOK_STAT_FIELDS = ['row_count', 'actual_correction_sample_count',
                    'mean_abs_actual_delta_y_mm', 'max_abs_actual_delta_y_mm',
                    'std_abs_actual_delta_y_mm']
BOOK_SUMMARY_FIELDS = ['book_index', 'book_id', 'book_title', 'planned_trials',
                       'completed_trials', 'remaining_trials', 'success_count', 'failure_count',
                       'success_rate', 'total_attempt_count', 'total_retry_count',
                       'first_attempt_success_count', 'after_retry_success_count',
                       'current_threshold_detection_count', 'empty_grasp_detection_count',
                       'mean_experiment_total_time_s'] + [
    f'{scope}_{key}' for scope in ('all_attempts', 'final_attempts')
    for key in [*BOOK_STAT_FIELDS, *[f'mean_{key}' for key in TIMES],
                *[f'{key}_sample_count' for key in TIMES]]]
LEGACY_ATTEMPT_FIELDS = [*PLAN_FIELDS, 'attempt_id', 'timestamp', 'attempt', *METRICS,
                  'program_status', 'current_threshold_detected', 'empty_grasp_detected',
                  'failure_reason', 'original_capture_path', 'capture_path']
GEOMETRY_FIELDS = ['estimated_book_width_mm', 'estimated_book_roll_deg',
                   'commanded_gripper_opening_mm']
ATTEMPT_FIELDS = [*LEGACY_ATTEMPT_FIELDS, *GEOMETRY_FIELDS]
RESULT_FIELDS = [*PLAN_FIELDS, 'timestamp', 'attempt_count', 'retry_count', 'attempt',
                 *METRICS, 'program_status', 'manual_success', 'failure_reason',
                 'original_capture_path', 'capture_path']
FIELDS = RESULT_FIELDS
_SESSION = None


class ExperimentHalt(BaseException):
    """Does not enter the existing Exception-based motion/retry handlers."""


class ExperimentPaused(BaseException):
    """Results committed; restoration deliberately remains unconfirmed."""


class ExperimentComplete(BaseException):
    pass


class ExperimentPending(ExperimentHalt):
    """Outcome is unknown; preserve the reservation and block further motion."""


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with temporary.open('xb') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def number(value):
    if value is None or value == '':
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def plan_for(trial_id, books=None):
    index = int(trial_id) - 1
    if not 0 <= index < TARGET_TRIALS:
        raise ValueError('Experiment number must be 001..100')
    book_index = index // REPETITIONS
    result = {'trial_id': f'{index + 1:03d}', 'book_index': book_index + 1,
              'repetition': index % REPETITIONS + 1}
    if books is not None:
        if len(books) != BOOK_COUNT:
            raise ValueError('Exactly 20 registered books are required')
        book = books[book_index]
        result.update(book_id=str(book.get('book_id', book.get('ISBN_number', book_index + 1))),
                      book_title=book['book_name'])
    return result


def metric_summary(rows):
    def values(key):
        return [v for row in rows if (v := number(row.get(key))) is not None]
    absolute, signed = values('abs_actual_delta_y_mm'), values('actual_delta_y_mm')
    return {'row_count': len(rows), 'actual_correction_sample_count': len(absolute),
            'mean_abs_actual_delta_y_mm': statistics.mean(absolute) if absolute else None,
            'max_abs_actual_delta_y_mm': max(absolute) if absolute else None,
            'std_abs_actual_delta_y_mm': statistics.pstdev(absolute) if absolute else None,
            'std_actual_delta_y_mm': statistics.pstdev(signed) if signed else None,
            'std_ddof': 0,
            'mean_times_s': {key: statistics.mean(data) if (data := values(key)) else None for key in TIMES},
            'time_sample_counts': {key: len(values(key)) for key in TIMES}}


def summary_for(results, attempts=None):
    attempts = attempts or []
    success = sum(int(row['manual_success']) for row in results)
    failed = [row for row in results if int(row['manual_success']) == 0]
    final_ids = {(row['trial_id'], str(row['attempt_count'])) for row in results}
    final = [row for row in attempts if (row['trial_id'], str(row['attempt_id'])) in final_ids]
    return {
        'target_book_count': BOOK_COUNT, 'repetitions_per_book': REPETITIONS,
        'target_trials': TARGET_TRIALS, 'completed_trials': len(results),
        'success_count': success, 'failure_count': len(failed),
        'success_rate': success / len(results) if results else None,
        'total_attempt_count': len(attempts),
        'total_retry_count': sum(int(row['attempt_id']) > 1 for row in attempts),
        'first_attempt_success_count': sum(int(row['manual_success']) == 1 and int(row['attempt_count']) == 1 for row in results),
        'after_retry_success_count': sum(int(row['manual_success']) == 1 and int(row['attempt_count']) > 1 for row in results),
        'current_threshold_detection_count': sum(number(row.get('current_threshold_detected')) == 1 for row in attempts),
        'empty_grasp_detection_count': sum(number(row.get('empty_grasp_detected')) == 1 for row in attempts),
        'correction_limit_exceeded_count': sum(row.get('correction_status') == 'correction_limit_exceeded' for row in attempts),
        'all_attempts': metric_summary(attempts), 'final_attempts': metric_summary(final),
        'mean_experiment_total_time_s': statistics.mean(data) if (data := [v for row in results if (v := number(row['retrieval_total_time_s'])) is not None]) else None,
        'failure_reason_counts': dict(Counter((row['failure_reason'] or 'operator_reported_failure').split(':', 1)[0] for row in failed)),
    }


def print_summary(summary):
    count, success = summary['completed_trials'], summary['success_count']
    rate = 'N/A' if summary['success_rate'] is None else f"{summary['success_rate'] * 100:.2f}%"
    print(f'{count}冊中{success}冊成功')
    print(f'出庫成功率：{rate}')
    print(f"計{summary['total_attempt_count']}試行")
    print(f"総リトライ回数：{summary['total_retry_count']}回")
    for key, label in (('all_attempts', '全試行'), ('final_attempts', '確定済み各実験の最終試行')):
        stats = summary[key]
        print(f"[{label}] |Y| mean/max/std [mm] = "
              f"{stats['mean_abs_actual_delta_y_mm']} / {stats['max_abs_actual_delta_y_mm']} / {stats['std_abs_actual_delta_y_mm']}")
        print(f"[{label}] mean times [s] = {stats['mean_times_s']}")


def require_stopped(api, hand=None, gripper_id=None, velocity_threshold=None):
    """SDK reads only: no enabling, clearing errors, resuming, or motion calls."""
    moving, state = api.get_is_moving(), api.get_state()
    # The repository's SDK returns bool; other installed SDK versions return
    # (code, moving). Always verify the separate get_state() return code too.
    if isinstance(moving, bool):
        stopped = not moving
    else:
        stopped = (isinstance(moving, (tuple, list)) and len(moving) == 2
                   and moving[0] == 0 and moving[1] in (False, 0))
    if not stopped:
        raise RuntimeError(f'Robot stop could not be verified: moving={moving!r}')
    if (not isinstance(state, (tuple, list)) or len(state) != 2 or state[0] != 0
            or state[1] not in (0, 2, 4, 5)):
        raise RuntimeError(f'Robot stop could not be verified: state={state!r}')
    if hand is not None:
        velocity = float(hand.read_velocity(gripper_id))
        if not math.isfinite(velocity) or abs(velocity) >= velocity_threshold:
            raise RuntimeError(f'Gripper is not stopped: {velocity}')


def csv_bytes(fields, row=None):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader() if row is None else writer.writerow(row)
    return stream.getvalue().encode('utf-8')


def write_experiment_plan(root, books):
    """Fixed, immutable 100-row plan in the registered JSON order."""
    content = csv_bytes(PLAN_FIELDS) + b''.join(
        csv_bytes(PLAN_FIELDS, plan_for(trial, books)) for trial in range(1, TARGET_TRIALS + 1))
    path = Path(root) / 'experiment_plan.csv'
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError('experiment_plan.csv differs from the registered book order; refusing overwrite')
    else:
        atomic_bytes(path, content)


def book_summary_for(books, results, attempts):
    """Include all 20 books, even before their first completed experiment."""
    rows = []
    for index in range(1, BOOK_COUNT + 1):
        plan = plan_for((index - 1) * REPETITIONS + 1, books)
        stats = summary_for([r for r in results if int(r['book_index']) == index],
                            [r for r in attempts if int(r['book_index']) == index])
        row = {key: plan[key] for key in ('book_index', 'book_id', 'book_title')}
        row.update(planned_trials=REPETITIONS, remaining_trials=REPETITIONS - stats['completed_trials'])
        for key in BOOK_SUMMARY_FIELDS:
            if key in stats:
                row[key] = stats[key]
        for scope in ('all_attempts', 'final_attempts'):
            scoped = stats[scope]
            row.update({f'{scope}_{key}': scoped[key] for key in BOOK_STAT_FIELDS})
            row.update({f'{scope}_mean_{key}': scoped['mean_times_s'][key] for key in TIMES})
            row.update({f'{scope}_{key}_sample_count': scoped['time_sample_counts'][key] for key in TIMES})
        rows.append(row)
    return rows


def write_book_summary(root, books, results, attempts):
    rows = book_summary_for(books, results, attempts)
    atomic_bytes(Path(root) / 'book_summary.csv', csv_bytes(BOOK_SUMMARY_FIELDS) + b''.join(
        csv_bytes(BOOK_SUMMARY_FIELDS, row) for row in rows))


class Session:
    def __init__(self, root, *, input_fn=input, stopped_check=None, stop_fn=None,
                 abort_worker_fn=None):
        self.root = Path(root).resolve()
        self.input_fn, self.stopped_check, self.stop_fn = input_fn, stopped_check, stop_fn
        self.abort_worker_fn = abort_worker_fn
        self.halted = False
        self.rows, self.attempt_rows, self.manifests = [], [], []
        self.current_book_index = 0
        self.cursor = {'book_index': 0, 'attempt': 1}
        self.books, self.max_attempts = None, None
        self.experiment_started = None
        self.active = None
        self._lock = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = (self.root / '.experiment.lock').open('a+')
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from experiment_adjudication import recover_transaction
            recover_transaction(self)
            self.load(repair=True)
        except BaseException:
            self._lock.close()
            self._lock = None
            raise
        return self

    def __exit__(self, *args):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    @property
    def complete(self):
        return self.next_plan is None

    @property
    def next_plan(self):
        """Select the first undecided ID in the immutable 20 x 5 plan."""
        done = {row['trial_id'] for row in self.rows}
        return next((plan_for(i, self.books) for i in range(1, TARGET_TRIALS + 1)
                     if f'{i:03d}' not in done), None)

    @property
    def pending(self):
        done = {row['trial_id'] for row in self.rows}
        return [group for group in self.manifests if group['trial_id'] not in done]

    @property
    def needs_restoration(self):
        if not self.rows or self.complete:
            return None
        done = {row['trial_id'] for row in self.rows}
        # Trial-ID order need not be execution order after a record correction.
        waiting = [m for m in self.manifests
                   if m['trial_id'] in done and not m['restoration_confirmed']]
        return max(waiting, key=lambda m: m['timestamp']) if waiting else None

    def _read_csv(self, name, fields, canonical, repair=False):
        path = self.root / name
        if not path.exists():
            return []
        raw = path.read_bytes()
        legacy = name == 'attempts.csv' and raw.startswith(csv_bytes(LEGACY_ATTEMPT_FIELDS))
        read_fields = LEGACY_ATTEMPT_FIELDS if legacy else fields
        # A new journal row may be inserted before a later, already committed ID.
        # Accept only byte-exact, ordered journal rows; never arbitrary CSV data.
        chunks = [csv_bytes(read_fields)] + [csv_bytes(read_fields, {
            key: row.get(key) for key in read_fields}) for row in canonical]
        boundary = 0
        matched = []
        for index, chunk in enumerate(chunks):
            tail = raw[boundary:]
            if not tail:
                break
            if tail.startswith(chunk):
                boundary += len(chunk)
                if index:
                    matched.append(canonical[index - 1])
            elif chunk.startswith(tail):
                break  # Verified torn last row/header; repair remains lock-only.
            elif index == 0:
                raise RuntimeError(f'{name} does not match its durable journal; refusing motion or overwrite')
        else:
            if boundary != len(raw):
                raise RuntimeError(f'{name} does not match its durable journal; refusing motion or overwrite')
        if boundary != len(raw):
            if not repair:
                raise RuntimeError(f'{name} has an incomplete final append; restart under the experiment lock to repair it')
            # Preserve every complete row. Only a verified prefix of the exact
            # next journaled row/header may be truncated, with a byte-exact backup.
            atomic_bytes(path.with_name(f'{name}.torn.{uuid.uuid4().hex}.bak'), raw)
            with path.open('r+b') as stream:
                stream.truncate(boundary)
                stream.flush()
                os.fsync(stream.fileno())
            raw = raw[:boundary]
        if not raw:
            return []
        if legacy and repair:
            # Upgrade only under the session lock, after exact journal validation.
            # Old values remain empty; historical recovery is a separate report.
            atomic_bytes(path.with_name(f'{name}.pre_geometry.{uuid.uuid4().hex}.bak'), raw)
            raw = csv_bytes(fields) + b''.join(csv_bytes(fields, {
                key: row.get(key) for key in fields}) for row in matched)
            atomic_bytes(path, raw)
        return list(csv.DictReader(io.StringIO(raw.decode('utf-8'), newline='')))

    def load(self, repair=False):
        if (self.root / 'adjudications' / 'pending.json').exists():
            raise RuntimeError('Interrupted administrative update; reopen under the experiment lock')
        metadata = self.root / 'experiment.json'
        if metadata.exists():
            saved = json.loads(metadata.read_text(encoding='utf-8'))
            if saved['schema_version'] != 2:
                raise RuntimeError('Different experiment schema; refusing to mix records')
            self.books, self.max_attempts = saved['books'], saved['max_attempts']
            if (self.root / 'experiment_plan.csv').exists():
                # Existing plans are compared byte-for-byte, never overwritten.
                write_experiment_plan(self.root, self.books)
        self.manifests = []
        directory = self.root / 'trials'
        if directory.exists():
            for path in sorted(directory.iterdir()):
                if not path.is_dir():
                    continue
                result = path / 'result.json'
                if not result.exists():
                    raise RuntimeError(f'Incomplete experiment reservation: {path}')
                group = json.loads(result.read_text(encoding='utf-8'))
                if group['trial_directory'] != str(path.resolve()):
                    raise RuntimeError('Experiment directory mismatch')
                plan = plan_for(group['trial_id'], self.books)
                if any(group[key] != value for key, value in plan.items()):
                    raise RuntimeError('Experiment/book/repetition plan mismatch')
                for attempt, entry in enumerate(group['attempts'], 1):
                    row = entry['row']
                    if (row['attempt_id'] != attempt or row['attempt'] != attempt
                            or row['capture_path'] != str(path / str(attempt))
                            or any(row[key] != group[key] for key in PLAN_FIELDS)
                            or attempt > group['max_attempts']):
                        raise RuntimeError('Attempt journal is inconsistent')
                self.manifests.append(group)
        self.manifests.sort(key=lambda g: g['trial_id'])
        ids = [g['trial_id'] for g in self.manifests]
        if len(ids) != len(set(ids)):
            raise RuntimeError('Duplicate experiment reservations')
        result_rows = [g['result'] for g in self.manifests if g['result'] is not None]
        if any(r['manual_success'] not in (0, 1) for r in result_rows):
            raise RuntimeError('Invalid operator decision in journal')
        attempt_rows = [e['row'] for g in self.manifests for e in g['attempts'] if e['phase'] in ('finished', 'recorded')]
        self.rows = self._read_csv('results.csv', RESULT_FIELDS, result_rows, repair)
        self.attempt_rows = self._read_csv('attempts.csv', ATTEMPT_FIELDS, attempt_rows, repair)
        if len(self.pending) > 1:
            raise RuntimeError('Multiple unfinished experiments; refusing motion')
        plan = self.next_plan or {'book_index': BOOK_COUNT + 1}
        self.cursor = {'book_index': plan['book_index'] - 1, 'attempt': 1}

    def save_manifest(self, group):
        atomic_json(Path(group['trial_directory']) / 'result.json', group)

    def _ensure_csv(self, name, fields):
        path = self.root / name
        if not path.exists() or path.stat().st_size == 0:
            with path.open('ab') as stream:
                stream.write(csv_bytes(fields))
                stream.flush()
                os.fsync(stream.fileno())

    def preflight(self):
        self.load()
        if self.pending or self.needs_restoration:
            raise RuntimeError('An unfinished experiment or restoration confirmation blocks new motion')
        probe = self.root / f'.write-check-{uuid.uuid4().hex}'
        atomic_json(probe, {'write_check': True})
        probe.unlink()
        self._ensure_csv('results.csv', RESULT_FIELDS)
        self._ensure_csv('attempts.csv', ATTEMPT_FIELDS)
        self.update_summary()

    def register_master(self, books, max_attempts):
        if len(books) != BOOK_COUNT:
            raise RuntimeError(f'Exactly 20 registered books are required; found {len(books)}')
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise RuntimeError('Invalid maximum attempt count from the copied integration')
        signature = hashlib.sha256(json.dumps(books, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.root / 'experiment.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['master_sha256'] != signature or saved['max_attempts'] != max_attempts:
                raise RuntimeError('Book order or maximum attempts changed; refusing to mix experiments')
        write_experiment_plan(self.root, books)
        if not path.exists():
            worker = Path(__file__).with_name('retrieval_100test_worker.py')
            atomic_json(path, {'schema_version': 2, 'target_trials': 100,
                              'books': books, 'master_sha256': signature,
                              'max_attempts': max_attempts,
                              'worker_sha256': hashlib.sha256(worker.read_bytes()).hexdigest(),
                              'script_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(worker.parent.glob('*.py'))}})
        self.books, self.max_attempts = books, max_attempts
        write_book_summary(self.root, books, self.rows, self.attempt_rows)

    def resume_value(self, key):
        return None  # Interrupted experiments are reviewed, never physically replayed.

    def bind_hardware(self, arm, hand=None, gripper_id=None, velocity_threshold=None):
        self.stop_fn = arm.emergency_stop
        self.stopped_check = lambda: require_stopped(arm.arm, hand, gripper_id, velocity_threshold)

    def halt(self, reason):
        self.halted = True
        print(f'[EXPERIMENT HALT] {reason}')
        if self.stop_fn is not None:
            try:
                self.stop_fn()
            except Exception as exc:
                print(f'[EXPERIMENT HALT] stop request failed: {exc}')
        if threading.current_thread() is not threading.main_thread() and self.abort_worker_fn is not None:
            self.abort_worker_fn()
        if self.active is not None and not self.active.manifest['restoration_confirmed']:
            # Keep storage/input diagnostics outside already appended attempt
            # rows; never change the canonical contents of an existing CSV row.
            group = self.active.manifest
            group['halt_reason'] = str(reason)
            if self.active.entry['phase'] == 'running':
                self.active.fail('experiment_halt', str(reason))
                self.active._synchronize()
            try:
                self.save_manifest(group)
            except Exception as exc:
                print(f'[EXPERIMENT HALT] halt journal could not be written: {exc}')
        raise ExperimentHalt(str(reason))

    def checked_stopped(self):
        if self.stopped_check is None:
            self.halt('No stopped-state verifier is installed')
        try:
            self.stopped_check()
        except Exception as exc:
            self.halt(f'Stop verification failed: {exc}')

    def reserve(self, book_title, attempt, captures_dir, started):
        self.load()
        if self.complete:
            raise ExperimentComplete()
        if self.books is None or self.max_attempts is None:
            self.halt('The exact 20-book master and source retry limit must be registered first')
        plan = self.next_plan
        if book_title != plan['book_title'] or self.current_book_index != plan['book_index'] - 1:
            self.halt('Target book does not match the fixed 20 x 5 plan')
        if self.needs_restoration:
            self.halt('Previous experiment has no restoration confirmation')
        now = datetime.now().astimezone()
        if self.pending:
            group, = self.pending
            if group['phase'] != 'running' or not group['attempts'] or group['attempts'][-1]['phase'] != 'recorded':
                self.halt('An unfinished physical attempt cannot be automatically replayed')
        else:
            unique = f"{plan['trial_id']}_{now:%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:12]}"
            directory = self.root / 'trials' / unique
            group = {**plan, 'timestamp': now.isoformat(timespec='microseconds'),
                     'trial_directory': str(directory), 'max_attempts': self.max_attempts,
                     'phase': 'running', 'restoration_confirmed': False,
                     'attempts': [], 'result': None, 'details': {}, 'experiment_total_time_s': None}
            directory.mkdir(parents=True, exist_ok=False)
            self.experiment_started = started
        if attempt != len(group['attempts']) + 1 or not 1 <= attempt <= self.max_attempts:
            self.halt('Attempt number violates the existing retry limit')
        unique = f"{plan['trial_id']}_A{attempt}_{now:%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:12]}"
        source = Path(captures_dir).resolve() / f'{unique}_live_sam3_refined_sam2_width'
        row = dict.fromkeys(ATTEMPT_FIELDS)
        row.update(**plan, attempt_id=attempt, attempt=attempt,
                   timestamp=now.isoformat(timespec='microseconds'), correction_status='not_reached',
                   program_status='in_progress', original_capture_path=str(source),
                   capture_path=str(Path(group['trial_directory']) / str(attempt)))
        entry = {'phase': 'running', 'row': row, 'correction': {}, 'details': {}}
        group['attempts'].append(entry)
        self.save_manifest(group)
        self.manifests = [g for g in self.manifests if g['trial_id'] != group['trial_id']] + [group]
        return group, entry

    def _append(self, name, fields, row, rows, keys):
        identity = tuple(str(row[key]) for key in keys)
        if any(tuple(str(r[key]) for key in keys) == identity for r in rows):
            return
        canonical = ([g['result'] for g in self.manifests if g['result'] is not None]
                     if name == 'results.csv' else
                     [e['row'] for g in self.manifests for e in g['attempts']
                      if e['phase'] in ('finished', 'recorded')])
        key_of = lambda item: tuple(str(item[key]) for key in keys)
        if not any(key_of(item) == identity and item == row for item in canonical):
            raise RuntimeError(f'{name} row does not match its durable journal')
        committed = {key_of(item) for item in rows} | {identity}
        selected = [item for item in canonical if key_of(item) in committed]
        if len(selected) != len(committed):
            raise RuntimeError(f'{name} has duplicate or unknown committed rows')
        # Atomic replacement preserves all committed rows and sorted ID order,
        # even when filling an earlier gap. Journal-first recovery is unchanged.
        atomic_bytes(self.root / name, csv_bytes(fields) + b''.join(
            csv_bytes(fields, {key: item.get(key) for key in fields}) for item in selected))

    def _copy_attempt(self, group, entry):
        row = entry['row']
        source, destination = Path(row['original_capture_path']), Path(row['capture_path'])
        if destination.exists():
            if json.loads((destination / 'attempt_result.json').read_text())['row'] != row:
                raise RuntimeError('An existing attempt directory has a different result; refusing overwrite')
            return
        staging = destination.with_name(f'.{destination.name}_{uuid.uuid4().hex}.partial')
        shutil.copytree(source, staging)
        checksums = {}
        def digest(path):
            sha = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    sha.update(block)
            return sha.hexdigest()
        for file in source.rglob('*'):
            if file.is_file():
                relative = file.relative_to(source)
                original, copied = digest(file), digest(staging / relative)
                if original != copied:
                    raise RuntimeError(f'Copy checksum mismatch: {relative}')
                checksums[str(relative)] = original
        atomic_json(Path(group['trial_directory']) / f"copy_manifest_{row['attempt_id']}.json", checksums)
        staging.rename(destination)

    def record_attempt(self, group, entry):
        row = entry['row']
        if entry['phase'] == 'recorded' and any(
            r['trial_id'] == row['trial_id'] and int(r['attempt_id']) == row['attempt_id']
            for r in self.attempt_rows
        ):
            if not Path(row['capture_path']).is_dir():
                raise RuntimeError('A recorded attempt copy is missing; refusing to overwrite or continue')
            return
        source = Path(row['original_capture_path'])
        correction = {**entry['correction'], **{key: row[key] for key in METRICS},
                      'status': row['correction_status']}
        atomic_json(source / 'tracking' / 'reprojection_y_correction.json', correction)
        for key, filename in (('retry_capture_return', 'retry_capture_return.json'),
                              ('capture_provenance', 'recognition_capture.json')):
            if key in entry['details']:
                atomic_json(source / filename, entry['details'][key])
        diagnostics = entry['details'].get('insert_diagnostics')
        if diagnostics is not None:
            samples = diagnostics.get('joint_samples', [])
            diagnostics['max_abs_currents_A'] = [
                max(values) if (values := [abs(row['currents_A'][joint]) for row in samples
                    if row['currents_A'][joint] is not None]) else None for joint in range(7)]
            atomic_json(source / 'experiment_insert_diagnostics.json', diagnostics)
        atomic_json(source / 'attempt_result.json', {**entry, 'phase': 'finished'})
        # Per-attempt result alias, while retaining the existing journal format.
        atomic_json(source / 'result.json', {**entry, 'phase': 'finished'})
        entry['phase'] = 'finished'
        self.save_manifest(group)
        self._copy_attempt(group, entry)
        self.load()
        self._append('attempts.csv', ATTEMPT_FIELDS, row, self.attempt_rows, ('trial_id', 'attempt_id'))
        entry['phase'] = 'recorded'
        self.save_manifest(group)
        self.load()
        self.update_summary()

    def build_result(self, group):
        latest = group['attempts'][-1]['row']
        row = {key: latest.get(key) for key in RESULT_FIELDS}
        row.update(timestamp=group['timestamp'], attempt_count=len(group['attempts']),
                   retry_count=len(group['attempts']) - 1, capture_path=group['trial_directory'],
                   retrieval_total_time_s=group['experiment_total_time_s'], manual_success=None)
        if group.get('halt_reason'):
            row['failure_reason'] = '; '.join(filter(None, [row['failure_reason'], group['halt_reason']]))
        return row

    def finalize_decision(self, group):
        from experiment_adjudication import outcome_gate
        row = group['result']
        if row is None or row['manual_success'] not in (0, 1):
            raise RuntimeError('No valid operator decision')
        if row['manual_success'] and outcome_gate(group) == 'failure_only':
            raise RuntimeError('Known program failure cannot be registered as success')
        for entry in group['attempts']:
            self.record_attempt(group, entry)
        group['phase'] = 'decided'
        self.save_manifest(group)
        self.load()
        self._append('results.csv', RESULT_FIELDS, row, self.rows, ('trial_id',))
        group['phase'] = 'recorded'
        self.save_manifest(group)
        self.load()
        self.update_summary()

    def collect_manual(self, group):
        from experiment_adjudication import outcome_gate
        self.checked_stopped()
        gate = outcome_gate(group)
        group['decision_gate'] = gate
        if gate == 'pending':
            group['phase'] = 'awaiting_evidence'
            self.save_manifest(group)
            raise ExperimentPending('Physical outcome unknown; Pending retained. Evidence-based review required; no replay.')
        count = len(group['attempts'])
        print('\n========================================')
        print(f"Trial: {group['trial_id']} / 100\nBook: {group['book_index']:02d} / 20")
        print(f"Repetition: {group['repetition']} / 5\nAttempts: {count}\nRetries: {count - 1}")
        final = group['attempts'][-1]['row']
        for key, label, unit in (
            ('commanded_delta_y_mm', 'Commanded correction', 'mm'),
            ('actual_delta_y_mm', 'Actual correction', 'mm'),
            ('tracking_to_correction_time_s', 'Tracking to correction', 's'),
        ):
            value = number(final[key])
            print(f"{label}: {'N/A' if value is None else f'{value:.2f} {unit}'}")
        print('成功: 指定書籍を完全に書架外へ取り出し、所定位置まで保持できた場合')
        print('========================================')
        while True:
            answer = self.input_fn('書籍の出庫に成功しましたか？ [Y/N]: ').strip().lower()
            if answer == 'y' and gate == 'failure_only':
                print('認識・追跡失敗等により出庫未完了です。成功登録できません。Nで失敗を記録してください。')
                group.setdefault('rejected_success_inputs', []).append({
                    'at': datetime.now().astimezone().isoformat(),
                    'attempt_id': group['attempts'][-1]['row']['attempt_id'],
                    'program_status': group['attempts'][-1]['row']['program_status']})
                self.save_manifest(group)
                continue
            if answer in ('y', 'n'):
                break
            print('Y または N を入力してください。Enterのみでは登録しません。')
        self.checked_stopped()
        row = self.build_result(group)
        row['manual_success'] = int(answer == 'y')
        if answer == 'n':
            category = row['program_status'] if row['program_status'] != 'success' else 'operator_reported_failure'
            row['failure_reason'] = f"{category}: {row['failure_reason'] or 'operator judgement'}"
        group['result'], group['phase'] = row, 'manual_decided'
        self.save_manifest(group)  # a valid Y/N survives interruption of optional reason input
        if answer == 'n':
            reason = self.input_fn('失敗理由（drop/落下、wrong_book/誤出庫など。空欄なら現在の理由）: ').strip()
            if reason:
                row['failure_reason'] = f"{reason}: {row['failure_reason'] or 'operator judgement'}"
            self.checked_stopped()
            self.save_manifest(group)
        self.finalize_decision(group)

    def confirm_restored(self, group):
        if self.complete or group['restoration_confirmed']:
            return
        self.checked_stopped()
        while True:
            answer = self.input_fn('書籍を再配架してください．\nEnter：次の実験へ / q：保存して正常終了\n').strip().lower()
            if answer == 'q':
                self.checked_stopped()
                # collect_manual already committed the decision and all attempts.
                # q does not attest that the book/shelf has been restored.
                self.save_manifest(group)
                atomic_json(self.root / 'pauses' / f'{uuid.uuid4().hex}.json', {
                    'trial_id': group['trial_id'], 'timestamp': datetime.now().astimezone().isoformat(),
                    'restoration_confirmed': False, 'next_trial_reserved': False})
                raise ExperimentPaused()
            if answer == '':
                break
            print('Enter または q を入力してください．')
        self.checked_stopped()
        group['restoration_confirmed'] = True
        self.save_manifest(group)
        self.load()

    def prepare_stopped_review(self, group):
        # The worker has exited and the operator has confirmed stop/retreat.
        for entry in group['attempts']:
            if entry['phase'] == 'running':
                row = entry['row']
                if row['retrieval_total_time_s'] is None:
                    group['experiment_total_time_s'] = None
                if row['program_status'] == 'in_progress':
                    row['program_status'] = 'interrupted'
                row['failure_reason'] = '; '.join(filter(None, [row['failure_reason'], 'Worker interrupted; no motion replay']))
                if row['correction_status'] == 'planned':
                    row['correction_status'] = 'not_executed_or_interrupted'
                entry['phase'] = 'finished'
                self.save_manifest(group)
            self.record_attempt(group, entry)
        group['phase'] = 'awaiting_manual'
        self.save_manifest(group)

    def recover_decisions(self):
        self.load(repair=True)
        for group in list(self.manifests):
            for entry in group['attempts']:
                if entry['phase'] in ('finished', 'recorded'):
                    self.record_attempt(group, entry)
            if group['result'] is not None and not any(row['trial_id'] == group['trial_id'] for row in self.rows):
                self.finalize_decision(group)
        self.load()
        if self.rows or self.attempt_rows:
            self.update_summary()

    def update_summary(self):
        result = summary_for(self.rows, self.attempt_rows)
        if self.books is not None:
            write_experiment_plan(self.root, self.books)
            write_book_summary(self.root, self.books, self.rows, self.attempt_rows)
        atomic_json(self.root / 'summary.json', result)
        print_summary(result)
        return result


def configure(session):
    global _SESSION
    _SESSION = session


class TrialLog:
    """One physical attempt within a fixed numbered experiment."""
    def __init__(self, book_title, attempt, captures_dir):
        self.session = _SESSION
        if self.session is None:
            raise RuntimeError('Experiment session was not configured')
        self.started = time.perf_counter()
        try:
            self.manifest, self.entry = self.session.reserve(book_title, attempt, captures_dir, self.started)
        except Exception as exc:
            self.session.halt(f'Trial reservation could not be validated: {exc}')
        self.row = self.entry['row']
        self.row['retrieval_status'] = self.row['program_status']  # base-code compatibility
        self.correction = self.entry['correction']
        self.shot_dir = Path(self.row['original_capture_path'])
        self.tracker = None
        self.finished = False
        self.motion_called = False
        self.motion_completed = False
        self._finish_lock = threading.Lock()
        self.session.active = self

    def _synchronize(self):
        diagnostics = self.entry['details'].get('insert_diagnostics') or {}
        if diagnostics.get('current_threshold_detected') is True:
            self.row['current_threshold_detected'] = 1
        self.row['program_status'] = self.row['retrieval_status']
        self.entry['row'] = {key: self.row[key] for key in ATTEMPT_FIELDS}
        self.entry['correction'] = self.correction.copy()

    def checkpoint(self, phase=None):
        if phase is not None:
            self.manifest['phase'] = phase
        self._synchronize()
        try:
            self.session.save_manifest(self.manifest)
        except Exception as exc:
            self.session.halt(f'Trial checkpoint failed: {exc}')

    def fail(self, status, reason):
        self.entry['details'].setdefault('failure_events', []).append({
            'status': status, 'reason': str(reason),
            'stage': self.entry['details'].get('execution_stage', 'before_retrieval_motion'),
            'at': datetime.now().astimezone().isoformat()})
        if status == 'recognition_failed' and 'capture_provenance' in self.entry['details']:
            self.entry['details']['capture_provenance'].update(recognition_result='failed', recognition_error=str(reason))
        if status == 'current_threshold': self.row['current_threshold_detected'] = 1
        if status == 'empty_grasp': self.row['empty_grasp_detected'] = 1
        if self.row['retrieval_status'] in ('in_progress', 'success'):
            self.row['retrieval_status'] = status
        previous = self.row['failure_reason']
        if previous != str(reason):
            self.row['failure_reason'] = f'{previous}; {reason}' if previous else str(reason)

    def end_motion(self):
        now = time.perf_counter()
        self.row['retrieval_total_time_s'] = now - self.started
        if self.session.experiment_started is not None:
            self.manifest['experiment_total_time_s'] = now - self.session.experiment_started

    def record_execution_stage(self, stage):
        """Observe existing command boundaries; never issue or change a command."""
        self.entry['details']['execution_stage'] = stage
        self.entry['details'].setdefault('execution_stages', []).append({
            'stage': stage, 'at': datetime.now().astimezone().isoformat()})
        self.checkpoint()

    def record_target(self, target, roll_deg, side):
        if 'capture_provenance' in self.entry['details']:
            self.entry['details']['capture_provenance']['recognition_result'] = 'completed'
        self.entry['details']['tcp_reaching_target'] = {
            'xyz_mm': [float(v) for v in target], 'adjusted_roll_deg': roll_deg, 'side': side}
        try:
            atomic_json(self.shot_dir / 'experiment_tcp_target.json',
                        self.entry['details']['tcp_reaching_target'])
            self.checkpoint()
        except Exception as exc:
            self.session.halt(f'TCP target log failed: {exc}')

    def record_recognition_geometry(self, width_mm, raw_roll_deg):
        self.row['estimated_book_width_mm'] = number(width_mm)
        self.row['estimated_book_roll_deg'] = number(raw_roll_deg)
        self.entry['details']['recognition_geometry_definition'] = {
            'estimated_book_width_mm': 'recognition return book_width, millimetres',
            'estimated_book_roll_deg': 'recognition return roll_rad converted to degrees, before reaching adjustment'}
        self.checkpoint()

    def record_gripper_opening(self, width_mm, *, completed, evidence=None):
        # The dedicated caller supplies measured completion, not just API return.
        if completed and (not evidence or not evidence.get('success') or evidence.get('status') != 'completed'):
            raise RuntimeError('Measured opening completion evidence required')
        self.entry['details']['gripper_opening'] = {
            'requested_width_mm': number(width_mm), 'gravity': False,
            'status': 'completed' if completed else 'call_started',
            'evidence_path': str(self.shot_dir / 'gripper_opening.json'),
            'evidence': evidence,
            'definition': 'commanded opening and encoder-based arrival; not measured jaw separation'}
        if completed:
            self.row['commanded_gripper_opening_mm'] = number(width_mm)
        self.checkpoint()

    def record_reaching_diagnostics(self, data):
        self.entry['details']['tcp_reaching_diagnostics'] = data
        try:
            atomic_json(self.shot_dir / 'experiment_tcp_reaching.json', data)
            self.checkpoint()
        except Exception as exc:
            self.session.halt(f'Reaching diagnostics log failed: {exc}')

    def record_recovery(self, reason, target, actual, error):
        self.entry['details'].setdefault('recovery_events', []).append({
            'reason': reason, 'target_pose_mm_rad': target,
            'actual_pose_mm_rad': actual, 'position_error_mm': error,
            'status': 'completed' if error <= 5.0 else 'target_mismatch'})
        # Persist with finish/checkpoint after the existing end-of-motion timestamp.

    def record_retry_return(self, data):
        # Do not create shot_dir here: the fresh capture requires exist_ok=False.
        data['attempt_id'] = self.row['attempt_id']
        self.entry['details']['retry_capture_return'] = data
        self.checkpoint()

    def record_correction_limit(self, limit):
        """Requested motion is known; an unexecuted displacement stays missing.

        Keep the established CSV schema so historical rows need no migration.
        The additional fields live in the existing correction JSON and journal.
        """
        requested = self.row['commanded_delta_y_mm']
        self.row['correction_status'] = 'correction_limit_exceeded'
        self.correction.update(requested_delta_y_mm=requested,
                               abs_requested_delta_y_mm=abs(requested),
                               correction_limit_mm=limit,
                               retry_reason='correction_limit_exceeded',
                               attempt_id=self.row['attempt_id'],
                               max_attempts=self.session.max_attempts,
                               retry_exhausted=self.row['attempt_id'] >= self.session.max_attempts,
                               correction_motion_executed=False)
        self.fail('correction_limit_exceeded',
                  f'correction_limit_exceeded: requested Y={requested:+.6f} mm, limit={limit:.1f} mm')
        self.save_correction()

    def record_correction_retreat(self, data):
        self.entry['details']['correction_limit_retreat'] = data
        self.checkpoint()

    def begin_capture(self):
        if self.shot_dir.exists():
            self.session.halt('Capture destination already exists; refusing image reuse')
        self.capture_request_id = uuid.uuid4().hex
        self.entry['details']['capture_provenance'] = {
            'capture_request_id': self.capture_request_id,
            'requested_at': datetime.now().astimezone().isoformat(),
            'capture_directory': str(self.shot_dir), 'destination_preexisted': False,
            'attempt_id': self.row['attempt_id'],
            'retry_reason': self.entry['details'].get('retry_capture_return', {}).get('retry_reason'),
            'status': 'requested', 'recognition_time_s': None,
        }
        self.checkpoint()

    def complete_capture(self, returned_path, recognition_time_s):
        data = self.entry['details']['capture_provenance']
        if Path(returned_path).resolve() != self.shot_dir.resolve():
            raise RuntimeError('Recognition returned a different capture directory')
        metadata = json.loads((self.shot_dir / 'realsense_capture_metadata.json').read_text())
        if metadata.get('capture_request_id') != self.capture_request_id:
            raise RuntimeError('Capture provenance does not match this new acquisition request')
        received = datetime.now().astimezone()
        acquired = datetime.fromisoformat(metadata['rgbd_acquired_at'])
        if not datetime.fromisoformat(data['requested_at']) <= acquired <= received:
            raise RuntimeError('RGB-D acquisition time is outside this recognition request')
        artifacts = {}
        for name in ('after_init_rgb.png', 'after_init_depth.npy', 'realsense_capture_metadata.json'):
            path = self.shot_dir / name
            artifacts[name] = {'size_bytes': path.stat().st_size,
                               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        data.update(status='capture_and_recognition_returned',
                    returned_at=received.isoformat(), rgbd_acquired_at=metadata['rgbd_acquired_at'],
                    capture_started_at=metadata.get('capture_timestamp'),
                    rgb_frame_number=metadata.get('rgb_frame_number'),
                    rgb_frame_timestamp_ms=metadata.get('rgb_frame_timestamp_ms'),
                    depth_frame_number=metadata.get('depth_frame_number'),
                    depth_frame_timestamp_ms=metadata.get('depth_frame_timestamp_ms'),
                    recognition_time_s=recognition_time_s, artifacts=artifacts)
        self.checkpoint()

    def record_grasp(self, result, empty):
        self.row['empty_grasp_detected'] = None if empty is None else int(empty)
        self.entry['details']['grasp_result'] = {
            **result, 'empty_grasp': None if empty is None else bool(empty)}
        try:
            atomic_json(self.shot_dir / 'experiment_grasp_result.json',
                        self.entry['details']['grasp_result'])
            self.checkpoint()
        except Exception as exc:
            self.session.halt(f'Grasp log failed: {exc}')

    def before_pose(self, pose):
        if self.session.halted:
            raise ExperimentHalt('Experiment already halted; correction command is blocked')
        self.correction['pose_before_mm_rad'] = pose
        self.row['tcp_y_before_mm'] = None if pose is None else float(pose[1])
        # Make the measured pre-command pose durable before issuing a command.
        # Failure here halts before motion, and this I/O is outside motion timing.
        self.save_correction()

    def after_pose(self, pose):
        values = [float(v) for v in pose]
        if len(values) != 6 or not all(math.isfinite(v) for v in values):
            self.session.halt('Invalid TCP after-pose; correction cannot be logged')
        self.correction['pose_after_mm_rad'] = values
        self.row['tcp_y_after_mm'] = values[1]
        before = self.row['tcp_y_before_mm']
        if before is not None:
            actual = values[1] - before
            self.row['actual_delta_y_mm'] = actual
            self.row['abs_actual_delta_y_mm'] = abs(actual)
            commanded = self.row['commanded_delta_y_mm']
            self.row['correction_deviation_mm'] = None if commanded is None else commanded - actual

    def save_correction(self):
        if self.session.halted:
            return
        self._synchronize()
        self.correction.update({key: self.row[key] for key in (
            'error_px', 'commanded_delta_y_mm', 'tcp_y_before_mm', 'tcp_y_after_mm',
            'actual_delta_y_mm', 'abs_actual_delta_y_mm', 'correction_deviation_mm',
            'recognition_time_s', 'tracking_time_s', 'correction_calculation_time_s',
            'tracking_to_correction_time_s', 'correction_motion_time_s',
            'retrieval_total_time_s', 'correction_status')})
        self.correction.update(status=self.row['correction_status'],
                               actual_delta_robot_y_mm=self.row['actual_delta_y_mm'],
                               abs_actual_delta_robot_y_mm=self.row['abs_actual_delta_y_mm'])
        try:
            self.checkpoint()
            atomic_json(self.shot_dir / 'tracking' / 'reprojection_y_correction.json', self.correction)
        except Exception as exc:
            self.session.halt(f'Correction log failed: {exc}')

    def record_insert_result(self, result):
        self.entry['details']['insert_result'] = result
        reason = result.get('reason')
        self.row['current_threshold_detected'] = (
            1 if reason == 'current_threshold' else 0 if reason in ('completed', 'timeout') else None)
        self.checkpoint()

    def finish(self, background=False, wait_for_exit=False, retry=False):
        if self.finished or self.session.halted:
            return
        with self._finish_lock:
            if self.finished:
                return
            self.finished = True
        if self.row['retrieval_status'] == 'in_progress':
            self.fail('interrupted', 'Attempt ended without a program result')
        if self.row['correction_status'] == 'planned':
            self.row['correction_status'] = 'not_executed_or_interrupted'
        self._synchronize()
        if background:
            self.checkpoint('awaiting_stopped_review')
            return
        try:
            self.session.checked_stopped()
            worker = getattr(self.tracker, '_thread', None)
            if worker is not None and worker.is_alive():
                worker.join(timeout=30.)
                if worker.is_alive():
                    self.session.halt('Tracking writer did not finish; no new motion is allowed')
            self.save_correction()
            self.entry['phase'] = 'finished'
            self.checkpoint()
            self.session.record_attempt(self.manifest, self.entry)
            if retry:
                # Archive and append this failure before the unchanged retry loop
                # continues. No operator judgement and no experiment-ID advance.
                return
            self.checkpoint('awaiting_manual')
            self.session.collect_manual(self.manifest)
            self.session.confirm_restored(self.manifest)
        except (EOFError, KeyboardInterrupt) as exc:
            self.session.halt(f'Operator input unfinished: {type(exc).__name__}')
        except Exception as exc:
            self.session.halt(f'Attempt/experiment result was not saved: {exc}')
        if self.session.complete:
            raise ExperimentComplete()
