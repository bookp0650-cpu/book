"""Print saved per-attempt evidence as CSV. Read-only; no control/SDK imports.

Task final_success is repeated for its attempts, never a per-attempt success.
Missing measurements stay blank. Archived and raw copies are not double-counted.
"""
import argparse,csv,json,math,sys
from pathlib import Path

def read(path):return json.loads(path.read_text())
def number(x):
 try:
  y=float(x)
  return y if math.isfinite(y) else None
 except (TypeError,ValueError):return None

def records(root):
 for p in sorted((root/'trials').glob('*/result.json')):
  g=read(p);attempts=g.get('attempts',[])
  for i,a in enumerate(attempts):
   r=a.get('row',{});d=a.get('details',{});opening={};opening_file=None
   folders=[Path(r[k]) for k in ('capture_path','original_capture_path') if r.get(k)]
   for folder in folders:
    f=folder/'gripper_opening.json'
    if f.is_file():opening=read(f);opening_file=str(f);break
   if not opening:opening=d.get('gripper_opening',{}).get('evidence',{}) or {}
   b=opening.get('backlash',{})
   peaks=[]
   diagnostics=[d.get('insert_diagnostics',{})]
   for folder in folders:
    f=folder/'experiment_insert_diagnostics.json'
    if f.is_file():diagnostics.append(read(f))
    for f in folder.glob('j1_current_log_*.csv'):
     with f.open(encoding='utf-8-sig',newline='') as stream:
      for row in csv.DictReader(stream):
       x=number(row.get('max_j1_current_abs'))
       if x is not None:peaks.append(abs(x))
   for diag in diagnostics:
    v=diag.get('max_abs_currents_A',[])
    if v and number(v[0]) is not None:peaks.append(abs(float(v[0])))
    for sample in diag.get('joint_samples',[]):
     v=sample.get('currents_A',[])
     if v and number(v[0]) is not None:peaks.append(abs(float(v[0])))
   next_reason=None
   if i+1<len(attempts):
    next_reason=attempts[i+1].get('details',{}).get('retry_capture_return',{}).get('retry_reason')
   yield dict(trial_id=g['trial_id'],attempt=r.get('attempt_id'),book_title=g.get('book_title'),
      theta_deg_left_negative=b.get('theta_deg'),requested_width_mm=opening.get('requested_width_mm'),
      effective_backlash_counts=b.get('effective_backlash_counts'),
      baseline_A_goal_counts=opening.get('baseline_target_position'),
      D_sent_goal_counts=opening.get('target_position'),arrived_counts=opening.get('final_position'),
      opening_status=opening.get('status'),policy=b.get('policy'),
      max_abs_J1_A=max(peaks) if peaks else None,
      entered_retry_reason=d.get('retry_capture_return',{}).get('retry_reason'),
      next_retry_reason=next_reason,attempt_program_status=r.get('program_status'),
      failure_reason=r.get('failure_reason'),
      task_final_success=(g.get('result') or {}).get('manual_success'),
      task_phase=g.get('phase'),opening_file=opening_file)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',required=True,type=Path)
 root=p.parse_args().results_root.resolve()
 if not (root/'experiment_conditions.json').is_file():raise SystemExit('Prepared results root required')
 rows=list(records(root))
 if not rows:print('試行記録なし（未開始）。');return
 w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
