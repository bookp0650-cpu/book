"""Freeze input identity against the December 10 evaluation, without inference."""
from pathlib import Path
import json, hashlib, csv, subprocess, ast
from datetime import datetime
from zoneinfo import ZoneInfo
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]; OLD=ROOT/'analysis/recognition_offline_current_20261210'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def write(n,v): (OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
 old=json.loads((OLD/'evaluation_manifest.json').read_text())
 paths={ROOT/p for s in old['scenes'] for p in s['paths']}
 paths.update(ROOT/p for p in ['captures/thesis/ret/camera_intrinsics.json','captures/thesis/ret/thesis_ret/labelmap.txt','master_json/master_20260216.json'])
 inputs={str(p):sha(p) for p in sorted(paths)}
 mismatch=[p for p,h in inputs.items() if old['protected_sha256_before'].get(p)!=h]
 rows=list(csv.DictReader((OLD/'recognition_results.csv').open(encoding='utf-8-sig')))
 assert len(rows)==100
 for s,r in zip(old['scenes'],rows):
  assert all(str(s[k])==str(r[k]) for k in ['case_id','book_index','target_title'])
  assert float(s['gt_width_mm'])==float(r['gt_width_mm'])
 write('input_manifest.json',dict(scenes=old['scenes'],sha256=inputs,baseline_manifest_sha256=sha(OLD/'evaluation_manifest.json'),baseline_results_sha256=sha(OLD/'recognition_results.csv'),mismatches=mismatch,scene_mapping_verified=True))
 assert not mismatch,mismatch
 models={p:dict(expected=h,actual=sha(p)) for p,h in old['models_sha256'].items()}
 assert all(v['expected']==v['actual'] for v in models.values())
 sources={p:dict(expected=h,actual=sha(p) if Path(p).exists() else None) for p,h in (old['protected_sha256_before']|old['supplemental_identity_sha256_recorded_during_evaluation']).items() if Path(p).suffix=='.py' and any(x in p for x in ['sam_py_demo','sam3_runtime','experiment_recognition','retrieval_100test_worker'])}
 changes={p:v for p,v in sources.items() if v['expected']!=v['actual']}
 assert not [p for p in changes if not p.endswith('retrieval_100test_worker.py')],changes
 write('source_comparison.json',dict(sources=sources,changes=changes))
 # Full baseline results and production sources/configuration are protected.
 protected={str(p):sha(p) for p in sorted(OLD.rglob('*')) if p.is_file()}
 protected.update({p:v['actual'] for p,v in sources.items()})
 protected.update(inputs);protected.update({p:v['actual'] for p,v in models.items()})
 write('protected_before.json',protected)
 worker=ROOT/'captures/thesis/manip_100test/script/retrieval_100test_worker.py'
 heights=[ast.literal_eval(k.value) for n in ast.walk(ast.parse(worker.read_text())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run_capture_and_pca_sam3_refined_sam2_width' for k in n.keywords if k.arg=='target_height_m']
 write('evaluation_manifest.json',dict(created_at_jst=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),baseline=str(OLD),scenes=old['scenes'],models_sha256={p:v['actual'] for p,v in models.items()},settings={**old['settings'],'target_height_m':0.075,'iou_threshold':0.6469755661501788,'sam3_endpoint':'http://127.0.0.1:18765','ocr_clockwise_angles_degrees':[90,60,120]},git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_changes_from_baseline=changes,live_worker_sha256=sha(worker),live_worker_explicit_target_heights=heights,live_consistency='Same common API; worker heights recorded from AST; no production modifications by this evaluation.',timing_definition='Same perf_counter boundary as Dec 10: preloaded RGB-D through common API return including OCR startup/init/inference/shutdown and internal saves; excluding SAM3 preload, capture, GT and evaluation writes.',sampling='Fixed 0001..0100 order; pilot 0001,0037,0100 separate, no selective replacement',status='prepared'))
 (OUT/'git_status_before.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=ROOT,text=True))
 print('Verified',len(inputs),'inputs;',len(models),'model assets;',len(sources),'sources;',len(changes),'source differences;',len(protected),'protected files')
if __name__=='__main__':main()
