"""Finalize this new report's inventories only; no experiment state writes."""
from pathlib import Path
import hashlib,json,subprocess
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;P=R/'captures/thesis/manip_100test/script/formal75'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for p in sorted(P.rglob('*')):
 if not p.is_file():continue
 old=P.parent/p.relative_to(P)
 records.append({'path':str(p.relative_to(R)),'sha256':sha(p),'bytes':p.stat().st_size,'origin':str(old.relative_to(R)) if old.exists() else None,'origin_sha256':sha(old) if old.exists() else None})
 if old.exists() and sha(old)!=sha(p):
  (O/'evidence/diffs'/(p.name+'.diff')).write_text(subprocess.run(['diff','-u',str(old),str(p)],capture_output=True,text=True).stdout)
(O/'evidence/added_files.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
syntax=[]
for p in sorted(P.rglob('*.py')):
 compile(p.read_text(),str(p),'exec');syntax.append(str(p.relative_to(R)))
(O/'evidence/syntax.json').write_text(json.dumps({'compiled_without_execution':syntax,'count':len(syntax),'success':True},ensure_ascii=False,indent=2))
last=next(l for l in (O/'evidence/tests_verified.log').read_text().splitlines() if l.startswith('AUDIT_TEST_SUMMARY'))
tests=json.loads(last.split(' ',1)[1]);assert tests['tests']==167 and not tests['failures'] and not tests['errors']
proposal=json.loads((O/'evidence/refreeze_proposal.json').read_text())
for path,h in proposal['candidate_conditions']['source_sha256'].items():assert sha(R/path)==h,path
for rel,meta in proposal['preserved_files'].items():
 assert sha(R/'captures/thesis/manip_100test_75mm_20261211'/rel)==meta['sha256']
 assert sha(O/'preserved_preparation'/rel)==meta['sha256']
report=O/'REPORT.md';report.write_text(report.read_text().replace('20.159秒',f"{tests['elapsed_s']:.3f}秒"))
(O/'evidence/final_validation.json').write_text(json.dumps({'tests':tests,'all_candidate_source_hashes_current':True,'all_preparation_hashes_preserved':True,'new_file_count':len(records),'report_sha256':sha(report),'proposal_sha256':sha(O/'evidence/refreeze_proposal.json')},ensure_ascii=False,indent=2))
print('Verified:',len(records),'new files,',len(syntax),'syntax,',tests['tests'],'tests; candidate and preparation hashes current')
