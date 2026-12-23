"""Additional saved-data tables and read-only source provenance."""
from pathlib import Path
import csv,json,hashlib,ast,math,collections
import numpy as np
O=Path(__file__).resolve().parent;R=O.parents[1];P=R/'analysis/retrieval_y_correction_diagnosis_20261217';RUN=R/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515';S=RUN/'preparation_evidence/source_snapshot'
def load(n):return list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
def write(n,rs):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rs for k in x)));w.writeheader();w.writerows(rs)
rs=load('all_51_attempts.csv');es=load('edge_fit_variants_all51.csv');out=[]
for r in rs:
 e=[x for x in es if x['trial']==r['trial_id'] and x['attempt']==r['attempt_id']];values=[float(x['y_fit_only_mm']) for x in e];out.append(dict(trial=r['trial_id'],attempt=r['attempt_id'],book_index=r['book_index'],book=r['book_title'],program_status=r['program_status'],edge_model_range_mm=max(values)-min(values),max_abs_BCD_minus_A_fit_mm=max(abs(float(x['delta_vs_A_fit_mm'])) for x in e)))
write('edge_model_spread_per_attempt.csv',out)
summary=[]
for label,rr in [('044',[x for x in out if x['trial']=='044']),('English_success',[x for x in out if x['book_index']=='9' and x['program_status']=='success']),('other_success',[x for x in out if x['book_index']!='9' and x['program_status']=='success'])]:
 for k in ['edge_model_range_mm','max_abs_BCD_minus_A_fit_mm']:
  v=[x[k] for x in rr];summary.append(dict(group=label,metric=k,n=len(v),mean=np.mean(v),median=np.median(v),max=max(v)))
write('edge_model_spread_statistics.csv',summary)
# Same saved-data classification distinguishes attempts vs independent tasks; status mapping is preserved.
old=list(csv.DictReader((P/'target_all_attempts.csv').open(encoding='utf-8-sig')));write('old90_target_attempts.csv',[r for r in old if '90mm' in r['attempt_key']])
# Check the two deterministic reaching Y components against the fixed source formula.
checks=[]
for r in rs:
 y=float(r['shelf_y_initial_target_mm']);theta=math.radians(float(r['reaching_roll_deg']));tr=.0056*y+.4879
 if -300<=y<=-200:tr+=-1.5*(1-((y+250)/50)**2)
 ro=(4.1523*theta+.3206)/math.cos(theta)
 checks.append(dict(trial=r['trial_id'],attempt=r['attempt_id'],translation_error_mm=tr-float(r['reaching_translation_calibration_y_mm']),roll_error_mm=ro-float(r['reaching_roll_calibration_y_mm'])))
assert max(abs(x[k]) for x in checks for k in ['translation_error_mm','roll_error_mm'])<1e-12
write('reaching_formula_validation.csv',checks)
# Structural evidence, no production-module imports.
paths=[R/'Retrieval_integration_from_capture_roop.py',R/'xarm7/control/tracking.py',S/'captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py',S/'captures/thesis/manip_100test/script/formal75/experiment_tracking.py',S/'xarm7/control/xarm7.py',RUN/'experiment_conditions.json',RUN/'experiment_plan.csv',RUN/'experiment.json',R/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml',Path(str(RUN)+'_runtime/frozen/Dynamixel_config.yaml')]
archive=R/'captures/thesis/manip_100test/backups/audit_098_099_20261209_221333/project'
paths += [archive/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml',archive/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py',archive/'xarm7/control/xarm7.py']
pro=[]
for p in paths:
 pro.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
write('source_provenance.csv',pro)
# Compare saved historical vs present reaching function AST, without assuming historical process memory.
def fn(p,name):return ast.dump(next(n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
info=dict(old90_archive_date='2026-12-09T22:13:33+09:00 (after target attempts 18:40-18:43; not per-attempt source proof)',historical_reaching_function_AST_equal=fn(archive/'xarm7/control/xarm7.py','move_to_target_xyz_and_roll')==fn(S/'xarm7/control/xarm7.py','move_to_target_xyz_and_roll'),old90_yaml_A=.9284,old90_yaml_B=-8.7664,old90_yaml_BL=800,old90_archive_grasp_sync_off=True,old90_per_attempt_hash_manifest_available=False,calibration_formula_all51_matches=True)
(O/'supplement_summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n');print(json.dumps(info,ensure_ascii=False));print(summary)
