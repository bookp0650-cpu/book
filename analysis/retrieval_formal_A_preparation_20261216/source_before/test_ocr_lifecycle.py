"""Hardware-free OCR lifecycle regression tests; real code with fake IPC/processes."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
CLIENT = Path(__file__).parent/'experiment_ocr_client.py'
HISTORICAL = ROOT/'detection/pro_handbook/sam_py_demo/ocr_worker_client.py.bak.20261212_180051'


def load_client(path):
    # Do not register atexit handlers or load the production monitor.
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module and 'gpu_memory_monitor' in n.module
        or isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'register')]
    name = '_ocr_lifecycle_' + ('old' if path == HISTORICAL else 'current')
    mod = ModuleType(name); mod.__file__ = str(path)
    mod.record_phase = lambda *a, **k: None
    sys.modules[name] = mod
    exec(compile(tree, str(path), 'exec'), mod.__dict__)
    return mod


class FakeProcess:
    def __init__(self, pid, events):
        self.pid, self.events, self.code = pid, events, None
        self.timeout_terminate = False
    def poll(self): return self.code
    def terminate(self):
        self.events.append(('terminate', self.pid))
        if not self.timeout_terminate: self.code = -15
    def kill(self): self.events.append(('kill', self.pid)); self.code = -9
    def wait(self, timeout):
        self.events.append(('wait', self.pid))
        if self.code is None: raise subprocess.TimeoutExpired('fake', timeout)
        return self.code


class ClientLifecycle(unittest.TestCase):
    def setup_client(self, path=CLIENT):
        mod = load_client(path); events = []; procs = []; sockets = []
        response = {'ok': True, 'stdout': 'OCR result', 'timing': {}}
        class Sock:
            def connect(self, path): events.append(('connect',))
            def sendall(self, data): events.append(('request', json.loads(data)))
            def recv(self, size):
                if isinstance(response.get('exception'), BaseException): raise response['exception']
                return json.dumps(response).encode()+b'\n'
            def settimeout(self, value): pass
            def close(self): self.closed = True
        def popen(argv, **kwargs):
            self.assertFalse(any(p.poll() is None for p in procs), 'duplicate live worker')
            p = FakeProcess(100+len(procs), events); procs.append(p)
            events.append(('spawn', argv, kwargs['env']['BOOK_OCR_DEVICE']))
            return p
        def socket(*args):
            s = Sock(); s.closed = False; sockets.append(s); return s
        mod.subprocess = SimpleNamespace(Popen=popen, TimeoutExpired=subprocess.TimeoutExpired)
        mod.socket = SimpleNamespace(socket=socket, AF_UNIX=1, SOCK_STREAM=1)
        mod.SOCKET_PATH = SimpleNamespace(exists=lambda: True, unlink=lambda **k: None)
        return mod, events, procs, response, sockets

    def setUp(self):
        self.env = patch.dict(os.environ, BOOK_OCR_RELOAD_EACH_SEQUENCE='1', BOOK_OCR_DEVICE='gpu', BOOK_OCR_GPU_SAFE='1')
        self.env.start(); self.addCleanup(self.env.stop)
        self.quiet = contextlib.redirect_stdout(io.StringIO()); self.quiet.__enter__(); self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_initial_and_three_retries_start_distinct_workers_with_identical_arguments(self):
        m, events, procs, response, sockets = self.setup_client()
        for i in range(4):
            self.assertEqual(m.wait_book_ocr(m.start_book_ocr(Path('/tmp')/str(i)), timeout=120), 'OCR result')
            self.assertIsNone(m._worker_proc)
        self.assertEqual(len(procs), 4)
        self.assertTrue(all(p.poll() is not None for p in procs))
        self.assertTrue(all(s.closed for s in sockets))
        spawns = [e for e in events if e[0]=='spawn']
        self.assertTrue(all(e == spawns[0] for e in spawns))
        self.assertFalse(getattr(m, '_prewarmed_worker_pid', None))

    def test_historical_and_current_book_lifecycle_effectively_equal(self):
        traces = []
        for path in (HISTORICAL, CLIENT):
            m, events, procs, response, sockets = self.setup_client(path)
            for i in range(2): m.wait_book_ocr(m.start_book_ocr(Path('/tmp')/str(i)), timeout=120)
            # Fake path repr contains an address; use the actual request, process order and GPU.
            traces.append([(e[0], e[-1] if e[0]=='spawn' else e[1:]) for e in events])
        self.assertEqual(*traces)

    def test_response_error_and_timeout_stop_owned_worker_and_propagate(self):
        for error in ('response', 'timeout', 'interrupt'):
            with self.subTest(error=error):
                m, events, procs, response, sockets = self.setup_client()
                job = m.start_book_ocr(Path('/tmp/case'))
                if error == 'response': response.update(ok=False, error='failed')
                else: response['exception'] = TimeoutError('mock') if error=='timeout' else KeyboardInterrupt()
                with self.assertRaises(BaseException): m.wait_book_ocr(job, timeout=120)
                self.assertIsNone(m._worker_proc); self.assertIsNotNone(procs[0].poll())
                self.assertTrue(sockets[0].closed)

    def test_request_connection_failure_stops_started_worker(self):
        m, events, procs, response, sockets = self.setup_client()
        m.socket.socket = lambda *a: (_ for _ in ()).throw(OSError('mock connection failure'))
        with self.assertRaises(OSError): m.start_book_ocr(Path('/tmp/case'))
        self.assertIsNone(m._worker_proc); self.assertIsNotNone(procs[0].poll())

    def test_shutdown_kills_and_reaps_after_terminate_timeout(self):
        m, events, procs, response, sockets = self.setup_client()
        job = m.start_book_ocr(Path('/tmp/case')); procs[0].timeout_terminate = True
        m.wait_book_ocr(job, timeout=120)
        self.assertIn(('kill', 100), events); self.assertIsNone(m._worker_proc)
        self.assertEqual(procs[0].code, -9)
        m.shutdown_ocr_worker()  # Idempotent evaluator-style final cleanup.

    def test_initialize_resident_is_rejected_under_formal_reload_condition(self):
        m, events, procs, response, sockets = self.setup_client()
        with self.assertRaisesRegex(RuntimeError, 'RELOAD_EACH_SEQUENCE=0'): m.initialize_ocr_worker()
        self.assertEqual(procs, [])


class WrapperCleanup(unittest.TestCase):
    def test_cleanup_on_success_sam_error_ocr_error_and_keyboard_interrupt(self):
        source = (Path(__file__).parent/'experiment_recognition.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name=='run_capture_and_pca_sam3_refined_sam2_width')
        node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
        with tempfile.TemporaryDirectory() as tmp:
            for index, error in enumerate((None, RuntimeError('SAM failed'), RuntimeError('OCR failed'), KeyboardInterrupt())):
                with self.subTest(error=repr(error)):
                    events = []
                    def recognize(*a, **kw):
                        events.append(('recognize', kw))
                        if error: raise error
                        return {'roll_rad': 0, 'point_3d': [0,.075,.4], 'pred_book_width_mm': 15}
                    env = dict(Path=Path, np=np, DEFAULT_MASK_PCA_WIDTH_MODE='slice_minmax_median',
                        capture_rgbd_once_no_mask_merge_no_side_filter=lambda *a, **k: (None,None,'intr',.001,{}),
                        roc_live=SimpleNamespace(active=lambda *a: False),
                        ocr_worker_client=SimpleNamespace(shutdown_ocr_worker=lambda: events.append(('shutdown',))),
                        run_capture_and_pca_offline_sam3_refined_sam2_width=recognize)
                    exec(compile(ast.Module(body=[node], type_ignores=[]), '<wrapper>', 'exec'),env)
                    if error:
                        with self.assertRaises(type(error)): env[node.name]('book',shot_dir=Path(tmp)/str(index))
                    else:
                        result=env[node.name]('book',shot_dir=Path(tmp)/str(index)); self.assertEqual(result[2],15)
                    self.assertEqual([e[0] for e in events],['recognize','shutdown'])
                    self.assertEqual(events[0][1],dict(sam_device='gpu',intr='intr',depth_scale=.001,
                        mask_width_mode='slice_minmax_median',selected_mask_override=None,target_height_m=.075))

if __name__=='__main__': unittest.main(verbosity=2)
