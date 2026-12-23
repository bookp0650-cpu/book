"""Called only inside fixed-source mount view; existing --prepare API, no hardware."""
from pathlib import Path
import json,sys
OUT=Path(__file__).resolve().parent
P=json.loads((OUT/'paths.json').read_text());ROOT=Path(P['project']);NEW=Path(P['new']);OLD=Path(P['old'])
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'captures/thesis/manip_100test/script/formal75'))
import experiment_conditions as c
import retrieval_100test as cli
prior=json.loads((OLD/'experiment_conditions.json').read_text())
actual=c.collect_conditions()
differences=[k for k in actual.keys()|prior['conditions'].keys() if actual.get(k)!=prior['conditions'].get(k)]
assert not differences,differences
assert not NEW.exists(),'New destination must not exist'
assert cli.main(['--prepare','--results-root',str(NEW)])==0
saved=c.validate_prepared(NEW)
assert saved['conditions']==prior['conditions']
assert (NEW/'experiment_plan.csv').read_bytes()==(OLD/'experiment_plan.csv').read_bytes()
print('Old/new complete conditions equality: PASS; plan byte equality: PASS')
