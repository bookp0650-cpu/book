"""Read-only condition/status checks; additional evidence written only to new roots."""
from pathlib import Path
import csv, hashlib, json, os, shutil, sys, tempfile
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
NEW=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216'
sys.dont_write_bytecode=True;sys.path.insert(0,str(SCRIPT))
import experiment_conditions as c
import experiment_runtime as rt
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
saved=c.validate_prepared(NEW);cond=saved['conditions']
session=rt.Session(NEW);session.load()
plan=list(csv.DictReader((NEW/'experiment_plan.csv').open()))
assert len(plan)==100 and len({x['book_title'] for x in plan})==20
assert session.next_plan['trial_id']=='001' and session.next_plan['book_title']=='簡単実践ロボットシミュレーション'
assert not session.pending and not session.needs_restoration and not session.manifests
assert not (NEW/'experiment_start.json').exists()
assert cond['target_height_m']==.075 and cond['reference_distance_mm']==185
assert cond['formal75_private']['gripper_opening']['backlash_compensation']['policy']=='constant'
assert cond['abnormal_current']['absolute_A']==2.8
assert cond['retry_rules']['maximum_attempts_including_initial']==4
assert cond['position_correction']['REPROJECTION_MAX_Y_CORRECTION_MM']==10
prior=ROOT/'captures/thesis/manip_100test_75mm_pilot_linear_D_20261216'
assert (NEW/'experiment_plan.csv').read_bytes()==(prior/'experiment_plan.csv').read_bytes()
oldcond=json.loads((prior/'experiment_conditions.json').read_text())['conditions']
master=Path(cond['plan']['master_path'])
assert json.loads(master.read_text())==session.books==cond['plan']['books']
assert cond['model']==oldcond['model']
assert cond['recognition_model_sha256']==oldcond['recognition_model_sha256']
fd,filename=tempfile.mkstemp(prefix='.write_probe_',dir=NEW)
try:
    os.write(fd,b'preflight write permission only\n');os.fsync(fd)
finally:os.close(fd);Path(filename).unlink()
oldstates=[]
for name in ['manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216','manip_100test_75mm_pilot_linear_D_20261216']:
    root=ROOT/'captures/thesis'/name
    manifests=[json.loads(p.read_text()) for p in (root/'trials').glob('*/result.json')]
    oldstates.append(dict(root=name,summary=json.loads((root/'summary.json').read_text()),
        pending=[r['trial_id'] for r in manifests if r.get('phase')!='recorded'],
        restoration=[r['trial_id'] for r in manifests if r.get('phase')=='recorded' and not r.get('restoration_confirmed')]))
before=OUT/'source_before'
changed=[]
for p in SCRIPT.rglob('*'):
    if not p.is_file() or '__pycache__' in p.parts:continue
    rel=p.relative_to(SCRIPT);old=before/rel
    if not old.exists() or sha(old)!=sha(p):changed.append(str(rel))
verification=dict(fixed_conditions_pass=True,completed=0,success=0,failure=0,attempts=0,retries=0,
    pending=[],restoration=None,next_plan=session.next_plan,experiment_started=False,
    plan_tasks=len(plan),plan_identical_to_prior=True,master_sha256=sha(master),
    model_disk_sha256=cond['model']['disk_sha256'],recognition_models=len(cond['recognition_model_sha256']),
    model_hashes_identical_to_prior=True,write_permission=True,free_bytes=shutil.disk_usage(NEW).free,
    changed_dedicated_files=changed,old_states=oldstates,
    condition_sections_different_from_D=[k for k in cond if cond[k]!=oldcond.get(k)])
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
# Supplementary evidence; never overwrite or edit experiment_conditions.json.
evidence=NEW/'preflight_20261216';evidence.mkdir(exist_ok=True)
files={**cond['source_sha256'],'Retrieval_integration_from_capture_roop.py':sha(ROOT/'Retrieval_integration_from_capture_roop.py')}
for rel,h in files.items():
    src=ROOT/rel;assert sha(src)==h
    dst=evidence/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():assert sha(dst)==h
    else:shutil.copy2(src,dst)
summary=dict(backlash_policy='constant',gravity=False,nominal_backlash_counts=800,
    effective_backlash_counts_all_valid_angles=800,
    mechanism_state=cond['formal75_private']['gripper_opening']['backlash_compensation']['mechanism_state'],
    mechanism_evidence='operator report; no physical measurement in this preparation',
    tape_material=None,tape_thickness_mm=None,tape_layer_count=None,
    experiment_conditions_sha256=sha(NEW/'experiment_conditions.json'),
    plan_sha256=sha(NEW/'experiment_plan.csv'),master_sha256=sha(master),
    evaluation_rules_sha256=sha(SCRIPT/'FORMAL_EVALUATION_RULES.md'),source_sha256=files,
    model_sha256=cond['model'],recognition_model_sha256=cond['recognition_model_sha256'])
(evidence/'preparation_evidence.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
shutil.copy2(OUT/'verification.json',evidence/'verification.json')
print(json.dumps({k:v for k,v in verification.items() if k!='old_states'},ensure_ascii=False,indent=2))
