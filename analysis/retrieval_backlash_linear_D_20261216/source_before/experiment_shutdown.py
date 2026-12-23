"""Formal75 cleanup: attempt every existing step, persist failures, never report false success."""
from datetime import datetime
import os
from pathlib import Path
import sys
import uuid
from experiment_runtime import atomic_json, ExperimentPaused, ExperimentComplete

class ShutdownError(RuntimeError):
    pass


def cleanup_steps(root, phase, steps):
    record = {'phase': phase, 'pid': os.getpid(), 'started_at': datetime.now().astimezone().isoformat(),
              'steps': [], 'success': False,
              'proof_scope': 'API calls returned without exceptions; not independent physical-state verification'}
    failures = []
    for name, action in steps:
        item = {'operation': name, 'success': False}
        try:
            result = action()
            if result is False or (isinstance(result, int) and not isinstance(result, bool) and result != 0):
                raise RuntimeError(f'Unexpected cleanup return: {result!r}')
            item['success'] = True
        except BaseException as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
            failures.append(f'{name}: {item["error"]}')
            print(f'[SHUTDOWN ERROR] {failures[-1]}', file=sys.stderr, flush=True)
        record['steps'].append(item)
    record['success'] = not failures
    record['finished_at'] = datetime.now().astimezone().isoformat()
    path = Path(root) / 'logs/shutdown' / f'{phase}_{uuid.uuid4().hex}.json'
    try:
        atomic_json(path, record)
    except BaseException as exc:
        failures.append(f'shutdown_record: {type(exc).__name__}: {exc}')
        print(f'[SHUTDOWN ERROR] {failures[-1]}', file=sys.stderr, flush=True)
    if failures:
        raise ShutdownError('; '.join(failures))
    return record


def cleanup_main(root, hand, gripper_id, tp, node, ros):
    return cleanup_steps(root, 'main', [
        ('hand_torque_off', lambda: hand.disable_torque(gripper_id)),
        ('hand_close_port', hand.close_port),
        ('destroy_target_publisher', tp.destroy_node),
        ('destroy_main_node', node.destroy_node),
        ('ros_shutdown', ros.shutdown),
    ])


def worker_lifecycle(run, shutdown_ocr, root):
    notice = None
    try:
        try:
            run()
        except ExperimentPaused:
            notice = '[EXPERIMENT] saved and paused; restoration remains unconfirmed.'
        except ExperimentComplete:
            notice = '[EXPERIMENT] 100 valid operator decisions saved. Finished.'
    finally:
        cleanup_steps(root, 'ocr', [('ocr_worker_shutdown', shutdown_ocr)])
    # Includes service context exit, main cleanup and OCR cleanup. Any exception
    # bypasses this success notice and propagates to the worker's nonzero exit.
    if notice:
        print(notice, flush=True)
