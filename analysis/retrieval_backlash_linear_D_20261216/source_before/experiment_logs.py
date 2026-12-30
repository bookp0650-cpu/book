"""Logs owned by this formal experiment; no fallback to shared captures paths."""
import csv
import json
import os
import time
from pathlib import Path
from datetime import datetime
_ROOT = None


def configure(root):
    global _ROOT
    _ROOT = Path(root).resolve()


def log_path(name):
    if _ROOT is None:
        raise RuntimeError('Formal experiment log root has not been configured')
    path = (_ROOT / 'logs' / name).resolve()
    if not path.is_relative_to(_ROOT):
        raise ValueError('Log path must stay inside experiment results root')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def append_csv(name, fields, row):
    path = log_path(name)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not exists: writer.writerow(fields)
        writer.writerow(row)
        f.flush(); os.fsync(f.fileno())
    return path


def record_phase(phase, *, monotonic_seconds=None, **metadata):
    if _ROOT is None:
        return  # Module import/offline unit tests have no experiment side effects.
    payload = dict(phase=phase, monotonic_seconds=time.monotonic() if monotonic_seconds is None else monotonic_seconds,
                   timestamp=datetime.now().astimezone().isoformat(), emitter_pid=os.getpid(), **metadata)
    with log_path('ocr_lifecycle.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(payload, ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
