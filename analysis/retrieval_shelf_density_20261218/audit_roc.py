"""Read-only ROC provenance and physical-insertion log audit; output here only."""
from pathlib import Path
import json,csv,hashlib,subprocess
import pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];ROC=ROOT/'captures/thesis/ROC/ret'
def js(p):return json.loads(Path(p).read_text())
rows=list(csv.DictReader((ROC/'results/trials.csv').open(encoding='utf-8-sig')));high=[r for r in rows if float(r['actual_iou'])>=.9];out=[];manifest=[]
summary=list(csv.DictReader((ROOT/'captures/j1_current_summary.csv').open()))
for r in high:
 mpath=Path(r['trial_metadata_path']);dpath=Path(r['downstream_result_path']);m=js(mpath);d=js(dpath);shot=Path(m['recognition_shot_dir']);logs=sorted(shot.glob('j1_current_log*.csv'));joint=sorted(shot.glob('joint_current_log*.csv'));hist=list((ROC/'captures'/r['trial_id']).rglob('trial_metadata.json'))
 details=[]
 for f in logs:
  a=list(csv.reader(f.open()));details.append(dict(path=str(f),roll_deg=float(a[1][0]),result=a[1][1],max_current_a=float(a[1][2])))
 refs=[x for x in summary if str(shot)+'/' in x.get('detail_csv_path','')]
 row=dict(trial_id=r['trial_id'],book_id=r['book_id'],actual_iou=float(r['actual_iou']),success=r['success'].lower()=='true',candidate_attempts=m.get('candidate_attempts'),metadata_records=len(hist),retry_directory_count=len(list((ROC/'captures'/r['trial_id']/'retry_attempts').glob('*'))),robot_motion_executed=m.get('robot_motion_executed'),robot_motion_started_at=m.get('robot_motion_started_at'),completed_at=m.get('completed_at'),saved_insertion_log_count=len(logs),global_insertion_summary_rows=len(refs),saved_grasp_pull_log_count=len(joint),insertion_results=';'.join(x['result'] for x in details),insertion_logs=';'.join(str(x) for x in logs),collision_detected=m.get('collision_detected',False),artificial_mask_override=d.get('roc_artificial_mask_override'),sam3_executed=d.get('sam3_executed'),ocr_executed=d.get('ocr_executed'),query_matching_executed=d.get('query_matching_executed'),query=d.get('query'),target_height_m=d.get('target_longitudinal',{}).get('target_height_m'),metadata_path=str(mpath),downstream_path=str(dpath),recognition_shot_dir=str(shot),physical_retry_evidence='none_found_one_saved_insertion',limitation='No immutable contemporaneous program binary or complete command trace; saved records support one physical attempt.')
 out.append(row)
 for f in [mpath,dpath,*logs,*joint]:manifest.append(dict(path=str(f.relative_to(ROOT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns))
df=pd.DataFrame(out);df.to_csv(P/'roc_high_iou_retry_audit.csv',index=False,encoding='utf-8-sig')
# Current source and available Git history are supplemental evidence, not historical runtime proof.
paths=['Retrieval_integration_ROC.py','detection/pro_handbook/thesis/roc_live.py','detection/pro_handbook/thesis/roc_cli.py','xarm7/control/xarm7.py','captures/thesis/ROC/ret/scripts/roc_ret.py','captures/thesis/ROC/ret/results/run_state.json','captures/thesis/ROC/ret/results/trials.csv']
for name in paths:
 f=ROOT/name;manifest.append(dict(path=name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns))
(P/'evidence/roc_source_manifest.json').write_text(json.dumps(manifest,indent=2))
history=subprocess.run(['git','log','-8','--format=%h %ad %s','--date=iso','--',*paths[:4]],cwd=ROOT,text=True,capture_output=True)
(P/'evidence/roc_git_history.txt').write_text(history.stdout)
print(df[['trial_id','success','candidate_attempts','saved_insertion_log_count','global_insertion_summary_rows','saved_grasp_pull_log_count','insertion_results','query','target_height_m']].to_string(index=False))
print('TOTAL',len(df),int(df.success.sum()),df.saved_insertion_log_count.sum(),df.retry_directory_count.sum())
