"""Read-only backup comparison and stopped-process check. Outputs only this analysis folder."""
import sys,json,hashlib,csv
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'analysis/retrieval_y_correction_diagnosis_20261217'))
from backup import inv,idle,OLD,RUNTIME,sha
B=Path(str(OLD)+'_backups/discontinued_20261217_220146')
state=idle();original={'experiment':inv(OLD),'runtime':inv(RUNTIME)};copied={k:inv(B/k) for k in original};expected=json.loads((B/'FILE_MANIFEST.json').read_text())
assert original==copied==expected,'Mismatch: no overwrite or repair allowed'
summary=json.loads((OLD/'summary.json').read_text());journals=[json.loads(p.read_text()) for p in (OLD/'trials').glob('*/result.json')]
plan=list(csv.DictReader((OLD/'experiment_plan.csv').open()));nextrow=plan[44]
assert nextrow['trial_id']=='045' and nextrow['book_title']=='英語論文のミス100'
pending=[j['trial_id'] for j in journals if not j.get('result')];restore=[j['trial_id'] for j in journals if j.get('result') and not j.get('restoration_confirmed')]
assert (summary['completed_trials'],summary['success_count'],summary['failure_count'],summary['total_attempt_count'],summary['total_retry_count'])==(44,43,1,51,7)
assert pending==[] and restore==['044']
result=dict(checked_at=datetime.now().astimezone().isoformat(),original=str(OLD),backup=str(B),groups={k:dict(files=len(v),bytes=sum(x['bytes'] for x in v.values())) for k,v in original.items()},all_paths_sizes_sha256_match=True,process_before=state,process_after=idle(),summary=summary,pending=pending,restoration_waiting=restore,next_planned=nextrow,restoration_not_changed=True,copy_back_required=False)
(OUT/'preservation_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
record=dict(record_type='continuation_decision',recorded_at=datetime.now().astimezone().isoformat(),authority='User explicitly withdrew discontinuation and authorized same-condition continuation from 045 after additional offline investigation',reason='他の書籍で補正が有効に見え、対象書籍固有の問題も考えられるため、アルゴリズムを変更せず既存系列を継続する方針に変更。これは改善効果または安全性の実機検証結果ではない。',results_root=str(OLD),runtime=str(RUNTIME),superseded_decision_record=str(B/'DISCONTINUATION.json'),original_discontinuation_sha256=sha(B/'DISCONTINUATION.json'),condition_manifest_sha256=sha(OLD/'experiment_conditions.json'),preserved_counts={k:summary[k] for k in ['completed_trials','success_count','failure_count','total_attempt_count','total_retry_count']},pending=pending,restoration_waiting=restore,next_planned=nextrow,conditions_changed=False,experiment_started=False,physical_restoration_confirmed=False,discontinuation_record_retained=True,backup_unchanged=True)
(OUT/'CONTINUATION_DECISION.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='summary'},ensure_ascii=False,indent=2))
