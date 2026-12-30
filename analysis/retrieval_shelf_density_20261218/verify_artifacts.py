"""Verify original preservation, capture provenance, population and output completeness."""
from pathlib import Path
import json,hashlib
import pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];DATA=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
inv=pd.read_csv(P/'image_inventory.csv',dtype={'experiment_id':str});rows=[]
for _,r in inv.iterrows():
 d=Path(r.rgb_path).parent;a=js(d/'attempt_result.json');m=js(d/'realsense_capture_metadata.json');c=a['details']['capture_provenance'];stages=a['details']['execution_stages'];reach=next(x['at'] for x in stages if x['stage']=='reaching');acquired=m['rgbd_acquired_at'];cm=js(d.parent/'copy_manifest_1.json');hashok=[]
 for name in ['after_init_rgb.png','after_init_depth.npy','after_init_depth_raw.npy','ocr_result.json','sam3_service_masks.npz']:
  hashok.append(sha(d/name)==cm[name])
 rows.append(dict(experiment_id=r.experiment_id,attempt_id=a['row']['attempt_id'],rgbd_acquired_at=acquired,reaching_started_at=reach,acquired_before_reaching=pd.Timestamp(acquired)<pd.Timestamp(reach),capture_request_matches=c['capture_request_id']==m['capture_request_id'],capture_rgb_sha_matches=sha(d/'after_init_rgb.png')==c['artifacts']['after_init_rgb.png']['sha256'],copy_manifest_selected_artifacts_all_match=all(hashok),target_height_m=a['details']['requested_target_height_m']))
pd.DataFrame(rows).to_csv(P/'capture_provenance_audit.csv',index=False,encoding='utf-8-sig')
before=js(P/'evidence/source_manifest_before.json');changed=[];hashed=0
for r in before:
 p=ROOT/r['path']
 if not p.exists():changed.append(dict(path=r['path'],reason='missing'));continue
 st=p.stat()
 if st.st_size!=r['size'] or st.st_mtime_ns!=r['mtime_ns']:changed.append(dict(path=r['path'],reason='size_or_mtime_changed'))
 if 'sha256' in r:
  hashed+=1
  if sha(p)!=r['sha256']:changed.append(dict(path=r['path'],reason='hash_changed'))
current=set(str(p.relative_to(ROOT)) for base in [DATA,ROOT/'captures/thesis/manip_100test/script/formal75'] for p in base.rglob('*') if p.is_file());prior={r['path'] for r in before};new=sorted(current-prior)
roc_before=js(P/'evidence/roc_source_manifest.json');roc_changed=[r['path'] for r in roc_before if sha(ROOT/r['path'])!=r['sha256']]
cond=js(DATA/'experiment_conditions.json')['conditions'];master_matches=sha(Path(cond['plan']['master_path']))==cond['plan']['master_sha256'];e=js(DATA/'experiment.json');semantic_hash_matches=hashlib.sha256(json.dumps(e['books'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()==e['master_sha256']
df=pd.read_csv(P/'shelf_density_all_100.csv');presence=pd.read_csv(P/'book_presence_matrix.csv');books=js(P/'inputs/shelf_density_master_20261211.json')['books'];w={b['book_id']:b['width_mm'] for b in books}
for _,r in df.iterrows():
 row=presence[presence.experiment_id==r.experiment_id].iloc[0];present=[b for b in w if row[b]=='present'];absent=[b for b in w if row[b]=='absent'];assert len(present)==r.book_count;assert abs(sum(w[b] for b in present)-r.total_book_width_mm)<1e-6;assert abs(423-sum(w[b] for b in absent)-r.total_book_width_mm)<1e-6;assert abs(100*r.total_book_width_mm/450-r.filling_ratio_percent)<1e-7
summary=dict(source_files_checked=len(before),source_files_hashed=hashed,source_changes=changed,source_new_files=new,roc_evidence_files_hashed=len(roc_before),roc_evidence_changes=roc_changed,frozen_current_master_file_sha_matches=master_matches,experiment_books_semantic_sha_matches=semantic_hash_matches,formal_task_count=len(df),presence_matrix_shape=list(presence.shape),verified_images=len(list((P/'verification_images').glob('*_verified.png'))),png_figures=len(list((P/'figures').glob('*.png'))),pdf_figures=len(list((P/'figures').glob('*.pdf'))),all_a1_captures_before_reaching=all(r['acquired_before_reaching'] for r in rows),all_a1_capture_hashes_match=all(r['capture_rgb_sha_matches'] and r['copy_manifest_selected_artifacts_all_match'] for r in rows),independent_width_sum_checks_pass=True,unknown_presence_cells=int((presence=='unknown').sum().sum()))
(P/'evidence/validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2));assert not changed and not new and not roc_changed;assert summary['verified_images']==100 and summary['png_figures']>=7 and summary['pdf_figures']>=7 and master_matches and semantic_hash_matches
