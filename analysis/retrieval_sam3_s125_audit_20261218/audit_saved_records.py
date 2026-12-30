#!/usr/bin/env python3
"""Read saved files only. No project imports, HTTP, model deserialization or inference.

Outputs are confined to this new audit directory. pickletools parses opcodes only;
it does not execute pickle or load tensors. Existing experiment files are untouched.
"""
import bisect
import csv
import datetime as dt
import hashlib
import json
import pickletools
import re
import subprocess
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OFF = ROOT / 'analysis/recognition_offline_75mm_20261211'
LIVE = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
RUNTIME = ROOT / 'detection/pro_handbook/sam3_runtime'
MODEL = RUNTIME / 'models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt'
OLD = MODEL.with_name('sam3_bookspine_expE_ck16_inference_old.pt')
DIST = Path('/home/book/ダウンロード/box_upload-selected/sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt')
JST = dt.timezone(dt.timedelta(hours=9))
evidence = {}

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def register(p):
    p = Path(p).resolve()
    if str(p) not in evidence:
        s = p.stat()
        evidence[str(p)] = {'path': str(p), 'sha256': sha(p), 'size_bytes': s.st_size,
                            'mtime_jst': dt.datetime.fromtimestamp(s.st_mtime, JST).isoformat()}
    return evidence[str(p)]

def read(p):
    register(p)
    return json.loads(p.read_text())

def rows(p):
    register(p)
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def csvsave(name, data):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)

def logindex(p):
    register(p)
    lines = p.read_text().splitlines()
    starts = [i+1 for i,s in enumerate(lines) if 'listening on http' in s]
    requests = {}
    for n,s in enumerate(lines, 1):
        m = re.search(r'request_id=([0-9a-f-]{36})', s)
        if m:
            requests.setdefault(m[1], []).append(n)
    return lines, starts, requests

def prior_start(starts, n):
    i = bisect.bisect_right(starts, n)-1
    return starts[i] if i >= 0 else None

def match_record(p, lines, starts, requests):
    d = read(p)
    rid = d['service_metadata']['request_id']
    matches = requests.get(rid, [])
    return {'prompt': d['prompt'], 'request_id': rid, 'log_matches': len(matches),
            'log_line': matches[0] if len(matches)==1 else '',
            'service_start_line': prior_start(starts, matches[0]) if len(matches)==1 else '',
            'request_has_checkpoint_hash': 'checkpoint_sha256_verified' in json.dumps(d),
            'inference_record': str(p), 'inference_record_sha256': register(p)['sha256']}

def checkpoint_opcodes(p, name):
    with zipfile.ZipFile(p) as z:
        member = next(n for n in z.namelist() if n.endswith('/data.pkl'))
        ops = list(pickletools.genops(z.read(member)))
    start = next(i for i,(op,arg,pos) in enumerate(ops) if arg == 'metadata')
    excerpt = '\n'.join(f'{pos}\t{op.name}\t{arg}' for op,arg,pos in ops[start:])
    (OUT / name).write_text('Non-executing pickletools opcode inspection; no torch.load.\n'+str(p)+'\n'+excerpt+'\n')
    # Scalar metadata only, extracted from adjacent literal opcodes.
    fields = {}
    for i,(op,arg,pos) in enumerate(ops[start:]):
        if arg in ('source_checkpoint','source_checkpoint_sha256','base_checkpoint_sha256','epoch','exported_at','dataset_identity'):
            for nop,narg,npos in ops[start+i+1:]:
                if nop.name in ('BINPUT','LONG_BINPUT','MEMOIZE'): continue
                fields[arg] = narg
                break
    return fields

def main():
    summary = {'audit_date_jst': '2026-12-18', 'scope': 'saved-data and source inspection only'}
    (OUT/'git_status_at_audit.txt').write_text(subprocess.check_output(
        ['git','status','--short','--untracked-files=no'],cwd=ROOT,text=True))
    model_records = []
    for label,p in [('S125_distribution',DIST),('current_spine',MODEL),('E16_preserved_export',OLD)]:
        model_records.append({'label':label, **register(p)})
    csvsave('model_files.csv', model_records)
    summary['model_files'] = model_records
    summary['S125_embedded_metadata'] = checkpoint_opcodes(DIST,'S125_metadata_opcodes.txt')
    summary['E16_embedded_metadata'] = checkpoint_opcodes(OLD,'E16_metadata_opcodes.txt')
    register(DIST.parent/'SHA256SUMS.txt')
    summary['replacement_metadata'] = read(MODEL.with_suffix('.metadata.json'))['replaced_20261127']
    register(MODEL.with_suffix('.metadata.json.orig_E16'))
    register(MODEL.parent/'README_ZH.md')

    manifest = read(OFF/'evaluation_manifest.json')
    full = rows(OFF/'full/recognition_results.csv')
    assert len(full)==100 and [r['case_id'] for r in full]==[f'{i:04}' for i in range(1,101)]
    olines,ostarts,oreqs=logindex(OFF/'service_logs/service.log')
    osc=[]
    for r in full:
        case=OFF/'full'/r['case_id']
        d=match_record(case/'sam3_service_inference.json',olines,ostarts,oreqs)
        osc.append({'scene_id':r['case_id'],**d,'iou':r['iou'],
                    'target_height_m':r['target_height_m'],'recognition_total_s':r['recognition_total_s']})
    csvsave('offline_scene_audit.csv',osc)
    before=read(OFF/'full/service_before.json'); after=read(OFF/'full/service_after.json')
    summary['offline']={'n':len(osc),'unique_request_ids':len({r['request_id'] for r in osc}),
      'log_matched':sum(r['log_matches']==1 for r in osc),'start_lines':sorted({r['service_start_line'] for r in osc}),
      'model_hash_in_manifest':manifest['models_sha256'][str(MODEL)],
      'created_at_jst':manifest['created_at_jst'],'finished_at_jst':manifest['finished_at_jst'],
      'before':before,'after':after,'summary':read(OFF/'full/summary.json'),
      'mtime_caution':'mtime is supporting evidence, not an explicit model-load timestamp',
      'before_file_mtime':register(OFF/'full/service_before.json')['mtime_jst'],
      'after_file_mtime':register(OFF/'full/service_after.json')['mtime_jst']}
    for n in ['REPORT.md','evaluate.py','prepare.py','service_launcher_executed.py.txt','owned_service_process.json',
              'full_run.log','input_manifest.json','source_comparison.json','recognition_results.csv',
              'recognition_summary.json','final_validation.json','post_run_process_state.json']:
        register(OFF/n)

    attempts=rows(LIVE/'attempts.csv'); results=rows(LIVE/'results.csv')
    assert len(attempts)==113 and len(results)==100
    assert {r['trial_id'] for r in results}=={f'{i:03}' for i in range(1,101)}
    lines,starts,requests=logindex(RUNTIME/'logs/service.log')
    stdout,sstarts,srequests=logindex(RUNTIME/'logs/service.stdout.log')
    live=[]
    for i,r in enumerate(attempts,1):
        p=Path(r['capture_path'])/'sam3_service_inference.json'
        d=match_record(p,lines,starts,requests)
        raw=Path(r['original_capture_path'])/'sam3_service_inference.json'
        sm=srequests.get(d['request_id'],[])
        live.append({'attempt_sequence':i,'trial_id':r['trial_id'],'attempt_id':r['attempt_id'],
          'trial_timestamp_jst':r['timestamp'],**d,'stdout_matches':len(sm),
          'stdout_line':sm[0] if len(sm)==1 else '',
          'stdout_start_line':prior_start(sstarts,sm[0]) if len(sm)==1 else '',
          'raw_capture_record_identical':register(raw)['sha256']==register(p)['sha256']})
    csvsave('formal_attempt_audit.csv',live)
    assert all(r['log_matches']==1 and r['stdout_matches']==1 for r in live)
    assert len({r['request_id'] for r in live})==113
    st=live[0]['service_start_line']; end=live[-1]['log_line']
    (OUT/'formal_service_log_excerpt.txt').write_text('Source: '+str(RUNTIME/'logs/service.log')+'\n'+
       '\n'.join(f'{i+1}: {lines[i]}' for i in range(st-1,end+1))+'\n')
    # Cross-workload service identity witnesses: NEVER added to formal outcome counts.
    witnesses=[]
    for p in sorted((ROOT/'captures_strage').glob('20261217*/**/merge_report.json')):
        d=json.loads(p.read_text()); meta=d.get('sam3_inference_metadata',{})
        rid=meta.get('request_id'); match=requests.get(rid,[])
        if len(match)==1 and prior_start(starts,match[0])==st and match[0]<live[0]['log_line']:
            cfg=meta.get('model_configuration',{}).get('book_spine',{})
            register(p)
            witnesses.append({'path':str(p),'request_id':rid,'service_log_line':match[0],
                              'service_start_line':st,'book_spine':cfg,
                              'book_end':meta.get('model_configuration',{}).get('book_end',{})})
    save('resident_service_identity_witnesses.json',witnesses)
    launches=[]
    for p in sorted((LIVE/'launches').glob('sam3_*.json')):
        d=read(p); h=d['health_payload']
        d['derived_module_initialization_jst']=(dt.datetime.fromisoformat(d['recorded_at'])-
             dt.timedelta(seconds=h['uptime_seconds'])).isoformat()
        launches.append({'path':str(p),**d})
    conditions=read(LIVE/'experiment_conditions.json')
    summary['formal']={'attempt_count':len(live),'task_count':len(results),
      'log_matched':sum(r['log_matches']==1 for r in live),'unique_request_ids':len({r['request_id'] for r in live}),
      'service_start_lines':sorted({r['service_start_line'] for r in live}),
      'stdout_start_lines':sorted({r['stdout_start_line'] for r in live}),
      'first':live[0],'last':live[-1], 'launches':launches,
      'model_in_conditions':conditions['conditions']['model'],
      'conditions_sha256':register(LIVE/'experiment_conditions.json')['sha256'],
      'summary':read(LIVE/'summary.json'),
      'before_pause_attempts':sum(int(r['trial_id'])<=44 for r in live),
      'after_pause_attempts':sum(int(r['trial_id'])>=45 for r in live),
      'same_segment_storage_identity_witnesses':len(witnesses),
      'single_requests_prior_to_formal':sum('request_id=' in s and ' spine_count=' not in s for s in lines[st-1:live[0]['log_line']-1]),
      'single_requests_during_formal':sum('request_id=' in s and ' spine_count=' not in s for s in lines[live[0]['log_line']-1:end])}
    for p in (LIVE/'launches').glob('*.json'):register(p)
    for p in (LIVE/'pauses').glob('*.json'):register(p)
    for n in ['experiment_start.json','experiment_plan.csv','preparation_evidence/verification.json']:
        register(LIVE/n)
    for n in ['README.md','launch.py','check.py','snapshot_provenance.json']:
        register(Path(str(LIVE)+'_runtime')/n)
    sources=[]
    for name in ['settings.py','model_loader.py','service.py','predictor.py','client.py']:
        rel='detection/pro_handbook/sam3_runtime/service/'+name
        current=register(ROOT/rel); saved=register(LIVE/'preparation_evidence/source_snapshot'/rel)
        sources.append({'source':rel,'expected':conditions['conditions']['source_sha256'].get(rel),
                        'saved_sha256':saved['sha256'],'current_sha256':current['sha256']})
    summary['service_source_verification']=sources
    assert all(s['expected']==s['saved_sha256']==s['current_sha256'] for s in sources)
    assert all(w['book_spine']['checkpoint_sha256_verified']==model_records[0]['sha256'] for w in witnesses)
    assert witnesses and len({r['service_start_line'] for r in live})==1
    assert model_records[0]['sha256']==model_records[1]['sha256']!=model_records[2]['sha256']
    save('audit_summary.json',summary)
    csvsave('evidence_files_sha256.csv',list(evidence.values()))
    print(json.dumps({'offline_scenes':len(osc),'formal_attempts':len(live),'identity_witnesses':len(witnesses),
                      'protected_evidence_files':len(evidence),'output':str(OUT)},ensure_ascii=False))

if __name__=='__main__':main()
