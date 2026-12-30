from pathlib import Path
import json,hashlib,ast,subprocess,os
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent/'evidence';E=R/'analysis/recognition_offline_75mm_20261211'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
m=read(E/'evaluation_manifest.json');sources=read(E/'source_comparison.json')['sources']
result={'source_comparison':{},'models':{},'evaluation_programs':{},'runtime_100':{},'historical_matches':{}}
for name,v in sources.items():
 p=Path(name);a=sha(p) if p.exists() else None
 result['source_comparison'][name]={'dec11':v['actual'],'current':a,'equal':a==v['actual']}
for name,h in m['models_sha256'].items():result['models'][name]={'dec11':h,'current':sha(Path(name)),'equal':h==sha(Path(name))}
for name,h in m['evaluation_programs'].items():result['evaluation_programs'][name]={'expected':h,'current':sha(E/name),'equal':h==sha(E/name)}
oldmap={'ocr_worker_client.py':R/'detection/pro_handbook/sam_py_demo/ocr_worker_client.py.bak.20261212_180051','OCR/paddle_ocr_worker.py':R/'detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py.bak.20261212_174535'}
for rel,old in oldmap.items():
 cur=R/'detection/pro_handbook/sam_py_demo'/rel
 expected=sources[str(cur)]['actual'];assert sha(old)==expected
 oldf={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old.read_text()).body if isinstance(n,ast.FunctionDef)}
 newf={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(cur.read_text()).body if isinstance(n,ast.FunctionDef)}
 result['historical_matches'][rel]={'path':str(old.relative_to(R)),'sha256':expected,'changed_functions':[k for k in oldf if oldf[k]!=newf.get(k)],'new_functions':sorted(set(newf)-set(oldf))}
 (O/(cur.name+'.diff')).write_text(subprocess.run(['diff','-u',str(old),str(cur)],capture_output=True,text=True).stdout)
pids=[];angles=[];gpus=[];absent=[];events=[]
for p in sorted((E/'full').glob('[0-9][0-9][0-9][0-9]')):
 runtime=read(p/'ocr_runtime_info.json');measurement=read(p/'measurement.json')
 pids.append(runtime['worker_pid']);angles.append(runtime['extra_angles_deg']);gpus.append(runtime['device']['gpu_verified']);absent.append(measurement['timing']['ocr_worker_absent_after'])
 e=measurement['events'];events.append([x['stage'] for x in e if x['event']=='start'][:5])
result['runtime_100']={'cases':len(pids),'distinct_worker_pids':len(set(pids)),'all_angles_0_30_minus30':all(a==[0,30,-30] for a in angles),'all_gpu_verified':all(gpus),'all_worker_absent_after':all(absent),'event_start_prefix_first_scene':events[0]}
roc=R/'backups/roc_full_code_20261116_formal/Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'
result['hand']={'current_sha256':sha(R/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'),'roc_snapshot':str(roc.relative_to(R)),'roc_snapshot_sha256':sha(roc)}
(O/'hand_roc.diff').write_text(subprocess.run(['diff','-u',str(roc),str(R/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py')],capture_output=True,text=True).stdout)
(O/'provenance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({'sources_checked':len(sources),'changed_sources':[k for k,v in result['source_comparison'].items() if not v['equal']],'all_models_match':all(v['equal'] for v in result['models'].values()),'all_evaluator_hashes_match':all(v['equal'] for v in result['evaluation_programs'].values()),'historical_matches':result['historical_matches'],'runtime':result['runtime_100'],'hand':result['hand']},ensure_ascii=False,indent=2))
