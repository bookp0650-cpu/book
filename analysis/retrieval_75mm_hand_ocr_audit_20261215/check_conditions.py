"""Disk/AST/package metadata only; no device or model initialization."""
import sys,json,hashlib,csv,ast,subprocess,os
from pathlib import Path
r=Path('/home/book/pro_book_SAM3/pro_hand_book_python');out=Path(__file__).resolve().parent/'evidence'
sys.path.insert(0,str(r/'captures/thesis/manip_100test/script'))
import experiment_conditions as c
actual=c.collect_conditions();saved=json.loads((c.DEFAULT_RESULTS_ROOT/c.CONDITIONS_FILE).read_text());old=saved['conditions']
result={'different_top_level_keys':[k for k in actual if actual[k]!=old.get(k)],'frozen_source_count':len(old['source_sha256']),'current_source_count':len(actual['source_sha256']),'new_source_paths':sorted(set(actual['source_sha256'])-set(old['source_sha256'])),'missing_source_paths':sorted(set(old['source_sha256'])-set(actual['source_sha256'])),'model':actual['model'],'current_versions':actual['python_package_versions'],'current_environment':actual['environment'],'plan_matches_frozen':actual['plan']==old['plan'],'plan_file_sha256':c.sha256(c.DEFAULT_RESULTS_ROOT/'experiment_plan.csv'),'plan_hash_matches':c.sha256(c.DEFAULT_RESULTS_ROOT/'experiment_plan.csv')==saved['plan_sha256'],'formal_condition_hash':c.sha256(c.DEFAULT_RESULTS_ROOT/c.CONDITIONS_FILE)}
try:c.validate_prepared(c.DEFAULT_RESULTS_ROOT)
except Exception as e:result['validate_prepared_error']=str(e)
manifest=json.loads((r/'analysis/recognition_offline_75mm_20261211/evaluation_manifest.json').read_text())
result['evaluation_model_comparison']={p:{'expected':h,'actual':c.sha256(Path(p)) if Path(p).exists() else None} for p,h in manifest['models_sha256'].items()}
result['evaluation_model_all_match']=all(x['expected']==x['actual'] for x in result['evaluation_model_comparison'].values())
book=json.loads((c.DEFAULT_RESULTS_ROOT/'experiment.json').read_text());plan=list(csv.DictReader((c.DEFAULT_RESULTS_ROOT/'experiment_plan.csv').open()))
from collections import Counter
result['book_count']=len(book['books']);result['task_count']=len(plan);result['repetitions']=dict(Counter(x['book_id'] for x in plan));result['master_matches_registered']=actual['plan']['books']==book['books'];result['plan_ids_sequential']=[x['trial_id'] for x in plan]==[f'{i:03}' for i in range(1,101)]
result['registered_width_sum_mm']=sum(float(x['book_width']) for x in book['books'])
(out/'condition_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(out/'current_conditions.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('evaluation_model_comparison','current_environment','repetitions')},ensure_ascii=False,indent=2))
