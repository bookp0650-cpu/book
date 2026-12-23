"""Disk-only frozen-condition rejection check; never prepares or launches."""
from pathlib import Path
import ast,hashlib,json,sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
sys.dont_write_bytecode=True;sys.path.insert(0,str(SCRIPT))
import experiment_conditions as c
import experiment_runtime as rt
actual=c.collect_conditions()
(OUT/'current_conditions_readonly.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
results=[]
for name in ['manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216']:
 root=ROOT/'captures/thesis'/name
 saved=json.loads((root/c.CONDITIONS_FILE).read_text())['conditions']
 with patch.object(c,'collect_conditions',return_value=actual),patch.object(rt,'write_experiment_plan',side_effect=AssertionError('existing plan must never be written')) as write:
  try:c.validate_prepared(root)
  except RuntimeError as e:
   assert 'Frozen experiment conditions/source/model changed' in str(e)
   message=str(e)
  else:raise AssertionError('Existing frozen run must reject changed D sources')
  write.assert_not_called()
 results.append(dict(root=name,correctly_rejected=True,message=message,
   changed_top_level_fields=[k for k in set(actual)|set(saved) if actual.get(k)!=saved.get(k)],
   changed_source_paths=[k for k in set(actual['source_sha256'])|set(saved['source_sha256']) if actual['source_sha256'].get(k)!=saved['source_sha256'].get(k)]))
syntax=[]
for p in SCRIPT.glob('*.py'):
 compile(p.read_text(),str(p),'exec');syntax.append(p.name)
(OUT/'conditions_and_syntax.json').write_text(json.dumps({'frozen_checks':results,'syntax_checked':syntax},ensure_ascii=False,indent=2))
print(json.dumps(results,ensure_ascii=False,indent=2));print('Syntax:',len(syntax),'files')
