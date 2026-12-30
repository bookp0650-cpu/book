"""Read-only proposal and verified preparation copies. Never prepares/refreezes results."""
import sys,json,hashlib,shutil,ast,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'captures/thesis/manip_100test/script/formal75'))
import experiment_conditions as c
root=c.DEFAULT_RESULTS_ROOT
saved=json.loads((root/c.CONDITIONS_FILE).read_text());old=saved['conditions'];actual=c.collect_conditions()
archive=O/'preserved_preparation';archive.mkdir(exist_ok=True)
inventory={}
for p in sorted(root.rglob('*')):
 if p.is_file():
  rel=p.relative_to(root);q=archive/rel;q.parent.mkdir(parents=True,exist_ok=True)
  if q.exists():assert q.read_bytes()==p.read_bytes()
  else:shutil.copy2(p,q)
  assert c.sha256(q)==c.sha256(p)
  inventory[str(rel)]={'sha256':c.sha256(p),'bytes':p.stat().st_size}
assert not any((root/n).exists() for n in ('trials','raw_captures','launches','experiment_start.json','results.csv','attempts.csv'))
# Compare existing shared source paths to the old freeze, separately from new private files.
changed={p:{'frozen':h,'current':c.sha256(R/p)} for p,h in old['source_sha256'].items() if (R/p).exists() and c.sha256(R/p)!=h}
oldcode=R/'captures/thesis/manip_100test/script'
# Prior audit's source selection is read, not imported (avoids module-name collision).
prior=json.loads((R/'analysis/retrieval_100test_readonly_preflight_20261215/evidence/condition_check.json').read_text())
added=prior['new_source_paths']
master_differences=[]
for idx,(a,b) in enumerate(zip(old['plan']['books'],actual['plan']['books'])):
 for key in a.keys()|b.keys():
  if a.get(key)!=b.get(key):master_differences.append({'book_index':idx,'key':key,'old':a.get(key),'current':b.get(key)})
try:c.validate_prepared(root)
except RuntimeError as exc:rejected=str(exc)
else:raise AssertionError('Old preparation unexpectedly accepted')
proposal={'status':'PROPOSAL ONLY; NOT APPLIED','old_conditions_sha256':c.sha256(root/c.CONDITIONS_FILE),
 'preserved_files':inventory,'source_differences_since_freeze':changed,
 'previous_five_additions':{p:c.sha256(R/p) for p in added},
 'new_private_sources':{p:h for p,h in actual['source_sha256'].items() if '/script/formal75/' in p},
 'master_differences':master_differences,
 'environment_differences':{k:{'frozen_present':k in old['environment'],'frozen':old['environment'].get(k),'candidate_present':k in actual['environment'],'candidate':actual['environment'].get(k)} for k in old['environment'].keys()|actual['environment'].keys() if old['environment'].get(k)!=actual['environment'].get(k) or (k in old['environment'])!=(k in actual['environment'])},
 'current_rejection':rejected,'trials':0,'attempts':0,
 'plan_sha256':c.sha256(root/'experiment_plan.csv'),'candidate_conditions':actual}
(O/'evidence/refreeze_proposal.json').write_text(json.dumps(proposal,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in proposal.items() if k not in ('candidate_conditions','new_private_sources','preserved_files')},ensure_ascii=False,indent=2))
# Source syntax only, no import/compileall cache.
syntax=[]
for p in sorted(c.SCRIPT_DIR.rglob('*.py')):
 compile(p.read_text(),str(p),'exec');syntax.append(str(p.relative_to(R)))
(O/'evidence/syntax.json').write_text(json.dumps({'compiled_without_execution':syntax,'count':len(syntax),'success':True},ensure_ascii=False,indent=2))
