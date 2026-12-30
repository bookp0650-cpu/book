"""Existing preparation validation and saved-state inspection only."""
from pathlib import Path
import ast,csv,hashlib,json,os,shutil,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
NEW=ROOT/'captures/thesis/manip_100test_75mm_pilot_linear_D_20261216'
sys.dont_write_bytecode=True;sys.path.insert(0,str(SCRIPT))
import experiment_conditions as cond
from experiment_runtime import Session,summary_for
import yaml
saved=cond.validate_prepared(NEW);c=saved['conditions']
s=Session(NEW);s.load()
assert not s.rows and not s.attempt_rows and not s.pending and not s.needs_restoration
assert s.next_plan['trial_id']=='001' and s.next_plan['book_title']=='簡単実践ロボットシミュレーション'
assert c['target_height_m']==.075 and c['abnormal_current']['absolute_A']==2.8
assert c['retry_rules']['maximum_attempts_including_initial']==4
opening=c['formal75_private']['gripper_opening'];b=opening['backlash_compensation']
assert (b['policy'],b['start_angle_deg'],b['end_angle_deg'])==('linear_D',-10.,-15.)
assert c['formal75_private']['post_correction_rgb']['enabled'] is False
assert opening['position_threshold_counts']==150 and opening['velocity_threshold_raw']==20 and opening['stable_samples']==3
hand=yaml.safe_load((ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml').read_text())
assert hand['pos']['gripper']['backlash']==800
with (NEW/'experiment_plan.csv').open(encoding='utf-8-sig',newline='') as f:plan=list(csv.DictReader(f))
assert len(plan)==100 and len({r['book_id'] for r in plan})==20
assert [r['book_title'] for r in plan[:5]]==[s.next_plan['book_title']]*5
master=json.loads(Path(c['plan']['master_path']).read_text());assert master==c['plan']['books']==s.books
assert not any((NEW/n).exists() for n in ('trials','raw_captures','launches','experiment_start.json'))
comparisons=[]
for name in ['manip_100test_75mm_pilot_v2_restart_20261216','manip_100test_75mm_formal_20261216','manip_100test_75mm_20261211']:
 p=ROOT/'captures/thesis'/name
 assert (p/'experiment_plan.csv').read_bytes()==(NEW/'experiment_plan.csv').read_bytes()
 old=json.loads((p/'experiment_conditions.json').read_text())['conditions']
 diffs=[k for k in old.keys()|c.keys() if old.get(k)!=c.get(k)]
 if name!='manip_100test_75mm_20261211':assert set(diffs)=={'source_sha256','formal75_private'}
 comparisons.append({'root':name,'plan_byte_identical':True,'changed_condition_sections':diffs})
# The previously approved implementation must be exactly the code now frozen.
approved=json.loads((ROOT/'analysis/retrieval_backlash_linear_D_20261216/current_conditions_readonly.json').read_text())
assert approved==c
for p in SCRIPT.glob('*.py'):compile(p.read_text(),str(p),'exec')
fd,tmp=tempfile.mkstemp(prefix='.offline-write-probe-',dir=NEW)
try:
 os.write(fd,b'write permission checked without experiment start\n');os.fsync(fd)
finally:os.close(fd);Path(tmp).unlink()
old_states=[]
for p in sorted((ROOT/'captures/thesis').glob('manip_100test*')):
 if p==NEW or not (p/'experiment.json').is_file():continue
 ss=Session(p);ss.load()
 old_states.append({'root':str(p.relative_to(ROOT)),'completed':len(ss.rows),
     'success':sum(int(r['manual_success']) for r in ss.rows),'attempts':len(ss.attempt_rows),
     'pending':[(g['trial_id'],g['phase']) for g in ss.pending],
     'restoration':ss.needs_restoration['trial_id'] if ss.needs_restoration else None})
usage=shutil.disk_usage(NEW)
result={'fixed_conditions_pass':True,'identical_to_approved_D_implementation':True,
 'next_plan':s.next_plan,'completed':len(s.rows),'success':0,'failure':0,'total_attempts':0,'total_retries':0,
 'pending':[],'restoration':None,'experiment_started':False,'condition_comparisons':comparisons,
 'policy':b,'nominal_backlash_counts':hand['pos']['gripper']['backlash'],
 'sam3_disk_sha256':c['model']['disk_sha256'],'recognition_model_files':len(c['recognition_model_sha256']),
 'free_bytes':usage.free,'write_permission_verified':True,'old_states':old_states,
 'new_files_sha256':{str(p.relative_to(NEW)):hashlib.sha256(p.read_bytes()).hexdigest() for p in NEW.rglob('*') if p.is_file()}}
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
