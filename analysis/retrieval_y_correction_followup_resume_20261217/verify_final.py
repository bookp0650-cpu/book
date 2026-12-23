"""Final read-only preservation / state / static-output audit. No resume or hardware imports."""
from pathlib import Path
from datetime import datetime
import sys,json,csv,ast,hashlib
O=Path(__file__).resolve().parent;ROOT=O.parents[1];P=ROOT/'analysis/retrieval_y_correction_diagnosis_20261217';sys.path.insert(0,str(P))
from backup import inv,idle,OLD,RUNTIME,sha
B=Path(str(OLD)+'_backups/discontinued_20261217_220146')
r=dict(at=datetime.now().astimezone().isoformat(),process_before=idle())
expected=json.loads((B/'FILE_MANIFEST.json').read_text());original=dict(experiment=inv(OLD),runtime=inv(RUNTIME));copied={k:inv(B/k) for k in original};assert original==copied==expected
r['original_backup_count_bytes_sha_match']=True;r['files']=sum(len(v) for v in original.values());r['bytes']=sum(x['bytes'] for v in original.values() for x in v.values())
prior=json.loads((P/'ARTIFACT_SHA256.json').read_text());bad=[n for n,v in prior.items() if (P/n).stat().st_size!=v['bytes'] or sha(P/n)!=v['sha256']];assert not bad;r['previous_analysis_preserved_files']=len(prior)
prov=list(csv.DictReader((O/'source_provenance.csv').open(encoding='utf-8-sig')));assert all(sha(Path(x['path']))==x['sha256'] for x in prov);r['referenced_production_sources_unchanged']=True
assert sha(B/'DISCONTINUATION.json')==json.loads((O/'CONTINUATION_DECISION.json').read_text())['original_discontinuation_sha256'];r['original_discontinuation_preserved']=True
cond=json.loads((OLD/'experiment_conditions.json').read_text())['conditions'];bad=[]
for rel,h in cond['source_sha256'].items():
 p=ROOT/rel
 if rel in ['Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml','detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py']:p=RUNTIME/'frozen'/p.name
 if sha(p)!=h:bad.append(rel)
assert not bad;r['fixed_sources_match']=len(cond['source_sha256'])
s=json.loads((OLD/'summary.json').read_text());r['summary']={k:s[k] for k in ['completed_trials','success_count','failure_count','total_attempt_count','total_retry_count']};journals=[json.loads(p.read_text()) for p in (OLD/'trials').glob('*/result.json')];r['pending']=[j['trial_id'] for j in journals if not j.get('result')];r['restoration']=[j['trial_id'] for j in journals if j.get('result') and not j.get('restoration_confirmed')];assert r['pending']==[] and r['restoration']==['044']
# Aggregate totals independently from result/attempt CSV, rather than trusting only summary.json.
results=list(csv.DictReader((OLD/'results.csv').open(encoding='utf-8-sig')));ats=list(csv.DictReader((OLD/'attempts.csv').open(encoding='utf-8-sig')))
computed=dict(completed_trials=len(results),success_count=sum(int(x['manual_success']) for x in results),failure_count=sum(not int(x['manual_success']) for x in results),total_attempt_count=len(ats),total_retry_count=sum(int(x['retry_count']) for x in results));assert computed==r['summary'];r['independent_csv_aggregate_matches']=True
r['next_plan']=list(csv.DictReader((OLD/'experiment_plan.csv').open()))[44];assert r['next_plan']['trial_id']=='045'
for p in O.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
a=list(csv.DictReader((O/'all_51_attempts.csv').open(encoding='utf-8-sig')));e=list(csv.DictReader((O/'edge_fit_variants_all51.csv').open(encoding='utf-8-sig')));assert len(a)==51 and len(e)==204;r['analysis_rows']=[len(a),len(e)]
r['process_after']=idle();r['no_hardware_or_resume_executed']=True
(O/'final_verification.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(json.dumps(r,ensure_ascii=False,indent=2))
