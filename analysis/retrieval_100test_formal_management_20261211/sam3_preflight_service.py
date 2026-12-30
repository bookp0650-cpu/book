"""Ordinary SAM3 service plus same-process load provenance. No camera/robot imports."""
from pathlib import Path
import hashlib
import json
import os
import socket
import sys
from datetime import datetime

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(SAM3_HOST='127.0.0.1', SAM3_PORT='8765', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
# Fail before model load if the formal endpoint is already occupied.
with socket.socket() as probe:
    probe.bind(('127.0.0.1', 8765))
from detection.pro_handbook.sam3_runtime.service import settings, model_loader
settings.LOG_DIR = OUT / 'service_logs'
from detection.pro_handbook.sam3_runtime.service import service

verified = {}
verify_original = model_loader._verify_checkpoint_sha256
load_original = service.load_storage_models
loaded_identity = None
proof = None

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8388608), b''):
            h.update(data)
    return h.hexdigest()

def observe_verify(path, expected, role):
    actual = verify_original(path, expected, role)
    verified[role] = {'path': str(path.resolve()), 'sha256': actual, 'expected_sha256': expected}
    return actual

def observe_load():
    global loaded_identity, proof
    loaded = load_original()
    for role in ('book_spine', 'book_end'):
        item = getattr(loaded, role)
        record = verified[role]
        if (str(Path(item.checkpoint).resolve()) != record['path'] or not item.strict_load
                or sha(record['path']) != record['sha256']):
            raise RuntimeError('Loaded checkpoint provenance mismatch')
        record['loaded_object_checkpoint'] = item.checkpoint
        record['strict_load'] = item.strict_load
    loaded_identity = loaded
    proof = {'pid': os.getpid(), 'process_start_ticks': Path('/proc/self/stat').read_text().split()[21],
             'recorded_at': datetime.now().astimezone().isoformat(), 'models': verified,
             'launcher_sha256': sha(__file__),
             'loader_sha256': sha(model_loader.__file__),
             'service_sha256': sha(service.__file__),
             'method': 'Observed original pre-load SHA verifier, successful original loader return and loaded objects in this process; disk rechecked after load. No inference algorithm changed.'}
    (OUT/'evidence'/'sam3_load_proof.json').write_text(json.dumps(proof, indent=2)+'\n')
    return loaded

class ProvenanceHandler(service.Handler):
    def do_GET(self):
        if self.path == '/load-proof':
            ready = service.STATE['loaded'] is loaded_identity and loaded_identity is not None
            return self._send(200 if ready else 503, {'ready': ready, 'proof': proof})
        return super().do_GET()

model_loader._verify_checkpoint_sha256 = observe_verify
service.load_storage_models = observe_load
service.Handler = ProvenanceHandler
if __name__ == '__main__':
    service.main()
