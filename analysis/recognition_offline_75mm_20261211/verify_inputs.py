from pathlib import Path
import json
from prepare import sha, OUT
def verify():
 m=json.loads((OUT/'evaluation_manifest.json').read_text())
 inputs=json.loads((OUT/'input_manifest.json').read_text())['sha256']
 sources=json.loads((OUT/'source_comparison.json').read_text())['sources']
 expected=inputs|m['models_sha256']|{p:v['actual'] for p,v in sources.items() if not p.endswith('retrieval_100test_worker.py')}
 changed=[p for p,h in expected.items() if not Path(p).is_file() or sha(p)!=h]
 if changed: raise RuntimeError('Frozen recognition inputs changed: '+repr(changed))
if __name__=='__main__':verify()
