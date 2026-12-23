"""Recompute all 26 recorded absolute goals; no SDK, camera or services.

Synthetic motor returns only validate that the real opening code sends/waits on
its computed target. They make no prediction of physical motion or success.
"""
import contextlib,csv,hashlib,io,json,math,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
sys.dont_write_bytecode=True
sys.path.insert(0,str(SCRIPT))
import experiment_backlash as b
import experiment_opening as opening
PRIOR=ROOT/'analysis/retrieval_gravity_threshold_20261216'

def read_csv(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Clock:
 def __init__(self):self.t=0.
 def monotonic(self):return self.t
 def sleep(self,t):self.t+=t
class Motor:
 def __init__(self,initial):self.initial=initial;self.target=None;self.writes=[];self.i=0
 def enable_torque(self,i):pass
 def disable_torque(self,i):pass
 def write_position(self,i,target):self.target=target;self.writes.append(target)
 def read_position(self,i):
  if self.target is None:return self.initial
  return round(self.initial+(self.target-self.initial)*.25) if self.i==0 else self.target
 def read_velocity(self,i):self.i+=1;return 300 if self.i==1 else 0

def main():
 prior={(r['cohort'],r['trial_id'],r['attempt'],r['policy']):r for r in read_csv(PRIOR/'policy_all_attempts.csv')}
 rows=[r for r in read_csv(PRIOR/'all_attempts.csv') if r['opening_pre_counts']]
 assert len(rows)==26
 results=[];evidence={}
 for r in rows:
  journal=ROOT/r['source_journal'];capture=ROOT/r['capture_dir'];op=capture/'gripper_opening.json'
  g=json.loads(op.read_text());j=json.loads(journal.read_text())
  a=next(a for a in j['attempts'] if int(a['row']['attempt'])==int(r['attempt']))
  d=a['details']['tcp_reaching_diagnostics']
  ctx=dict(raw_pca_roll_deg=float(r['raw_pca_roll_deg']),recognized_book_roll_deg=float(r['reaching_roll_deg']),
      tcp_pose_before_opening_mm_rad=d['actual_tcp_pose_after_motion'],reaching_diagnostics=d,side=d['approach_side'])
  item=dict(cohort=r['cohort'],trial_id=r['trial_id'],attempt=r['attempt'],theta_deg=-float(r['reaching_roll_deg']),
      initial_position=g['position_before_command'],requested_width_mm=g['requested_width_mm'],recorded_goal=g['target_position'])
  for name,policy in [('A','constant'),('D','linear_D')]:
   with patch.object(b,'BACKLASH_POLICY',policy):meta=b.evaluate(g['configuration']['backlash'],**ctx)
   motor=Motor(g['position_before_command'])
   with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
    result=opening.open_verified(motor,g['requested_width_mm'],config=g['configuration'],
        monitor=SimpleNamespace(is_abnormal=lambda:False,get_status=lambda:(0,0,0)),
        log_path=Path(tmp)/'opening.json',clock=Clock(),
        effective_backlash_counts=meta['effective_backlash_counts'],backlash_metadata=meta)
   old=prior[(r['cohort'],r['trial_id'],r['attempt'],name)]
   expected=int(old['new_target_counts']);goal=result['target_position']
   assert goal==expected,(r['cohort'],r['trial_id'],r['attempt'],name,goal,expected)
   assert motor.writes==[goal] and result['final_position']==goal and result['samples'][-1]['stable_samples']==3
   if name=='A':assert goal==g['target_position']
   if name=='D' and r['cohort']=='manip_100test_75mm_formal_20261216' and r['trial_id']=='015' and r['attempt']=='1':
    (OUT/'MOCK_opening_formal015_A1_D.json').write_text(json.dumps(
        dict(evidence_kind='OFFLINE SYNTHETIC MOTOR: not a physical trial',opening=result),ensure_ascii=False,indent=2))
   item.update({name+'_effective_counts':meta['effective_backlash_counts'],name+'_goal':goal,
       name+'_analysis_goal':expected,name+'_match':True})
  results.append(item)
  for f in (journal,op):evidence[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
 focus=[r for r in results if r['cohort']=='manip_100test_75mm_formal_20261216' and int(r['trial_id'])>=11]
 assert [(r['A_goal'],r['D_goal']) for r in focus]==[(8737,8737),(8925,8925),(8907,8907),(9005,9005),(8791,7995),(8952,8232),(8981,8274),(8990,8292)]
 write_csv(OUT/'offline_26_attempts.csv',results);write_csv(OUT/'formal_011_015_validation.csv',focus)
 sensitivity=[]
 for theta in [20,10,0,-5,-10,-11,-12,-13,-14,-15,-20,-14.97261727841403]:
  base=b.schedule(theta,800)['effective_backlash_counts']
  row={'theta_deg':theta,'effective_counts':base}
  for delta in [-2,-1,1,2]:row[f'angle_error_{delta:+d}_count_delta']=b.schedule(theta+delta,800)['effective_backlash_counts']-base
  sensitivity.append(row)
 write_csv(OUT/'angle_sensitivity.csv',sensitivity)
 summary=dict(recorded_attempts=26,A_matches=26,D_matches=26,focus_matches=8,
     synthetic_single_write_and_wait_checks=52,
     pose_evidence='stored actual_tcp_pose_after_motion; historical independent immediate-preopening pose was not logged',
     motion_claim='offline target arithmetic and mock completion only; no physical validation',source_sha256=evidence)
 (OUT/'offline_validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},ensure_ascii=False))
if __name__=='__main__':main()
