"""One-off offline correction. Formal application requires the external held lock.
No hardware/recognition imports. Backup and previous records are retained.
"""
import copy, csv, fcntl, hashlib, json, os, shlex, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path('/home/book/pro_book_SAM3/pro_hand_book_python')
R=P/'captures/thesis/manip_100test'
W=Path('/tmp/manip098_fix_workspace')
S=W/'project/captures/thesis/manip_100test'
paths=json.loads((W/'paths.json').read_text());B=Path(paths['backup']);A=Path(paths['audit'])
sys.path.insert(0,str(S/'script'))
import experiment_runtime as rt
CHANGED=['experiment_runtime.py','retrieval_100test.py','test_progress_gaps.py']
STATE=['results.csv','attempts.csv','book_summary.csv','summary.json']
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def info(p):return {'size':p.stat().st_size,'sha256':sha(p)}
def write(p,d):rt.atomic_json(p,d)
def csvout(p,fields,rows):rt.atomic_bytes(p,rt.csv_bytes(fields)+b''.join(rt.csv_bytes(fields,{k:r.get(k) for k in fields}) for r in rows))
def parent(root,n):return next((root/'trials').glob(n+'_*'))
def rebase(g,root):
    p=root/'trials'/Path(g['trial_directory']).name
    g['trial_directory']=str(p)
    for i,e in enumerate(g['attempts'],1):e['row']['capture_path']=str(p/str(i))
    if g['result']:g['result']['capture_path']=str(p)
    return g
def aggregates(root,groups):
    rows=[g['result'] for g in groups if g['result'] is not None]
    attempts=[e['row'] for g in groups for e in g['attempts'] if e['phase'] in ('recorded','finished')]
    books=read(root/'experiment.json')['books']
    csvout(root/'results.csv',rt.RESULT_FIELDS,rows);csvout(root/'attempts.csv',rt.ATTEMPT_FIELDS,attempts)
    csvout(root/'book_summary.csv',rt.BOOK_SUMMARY_FIELDS,rt.book_summary_for(books,rows,attempts))
    write(root/'summary.json',rt.summary_for(rows,attempts))
    return rows,attempts
def process_check():
    found=[]
    for line in subprocess.check_output(['ps','-eo','pid=,comm=,args='],text=True).splitlines():
        p=line.strip().split(None,2)
        if len(p)==3 and p[1].startswith(('python','retrieval')):
            if any(Path(a).name in {'retrieval_100test.py','retrieval_100test_worker.py','Retrieval_integration_from_capture_roop.py','backup_reset.py'} for a in shlex.split(p[2])):found.append(line)
    assert not found,found
    return found
def assert_guard():
    assert os.path.exists(f'/proc/{paths["guard_pid"]}')
    assert b'/tmp/manip098_fix_workspace/guard.py' in Path(f'/proc/{paths["guard_pid"]}/cmdline').read_bytes()
    with (R/'.experiment.lock').open('r+') as lock:
        assert os.fstat(lock.fileno()).st_ino==paths['lock_inode']
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError('Expected guard lock is not held')
    process_check()

def prepare():
    assert_guard()
    snapshot=B/'project/captures/thesis/manip_100test'
    for f in [*STATE,'experiment.json','experiment_plan.csv']:
        shutil.copy2(snapshot/f,S/f)
    original={n:read(parent(snapshot,n)/'result.json') for n in ['098','099','100']}
    g98=copy.deepcopy(original['098']);g99=copy.deepcopy(original['099'])
    assert g98['result']['manual_success']==g99['result']['manual_success']==1
    assert len(g98['attempts'])==len(g99['attempts'])==1
    assert g98['attempts'][0]['row']['program_status']=='recognition_failed'
    assert 'no_valid_slices' in g98['attempts'][0]['row']['failure_reason']
    assert g99['result']['program_status']=='success'
    assert original['100']['restoration_confirmed'] is False
    correction={'type':'posthoc_manual_retry_association','automatic_retry':False,
        'reason':'posthoc_record_correction_recognition_failed_manual_success_error',
        'recognition_failure':'book width estimation failed: no_valid_slices',
        'operator_statement':'User confirmed same view and shelving arrangement for original 098 and 099.',
        'recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),'backup_directory':str(B),
        'original_results':{n:original[n]['result'] for n in ['098','099']},
        'original_attempt_rows':{n:original[n]['attempts'][0]['row'] for n in ['098','099']},
        'mapping':[{'old_trial':'098','old_attempt':1,'new_trial':'098','new_attempt':1,'original_manual_success':1,'effective_attempt_manual_success':0},
                   {'old_trial':'099','old_attempt':1,'new_trial':'098','new_attempt':2,'original_manual_success':1,'effective_attempt_manual_success':1}],
        'unperformed_trial':'099','preserved_trial':'100','restoration_100_confirmed':False,
        'original_copy_manifests':{n:read(parent(snapshot,n)/'copy_manifest_1.json') for n in ['098','099']},
        'time_definition':'Sum of separately recorded attempt elapsed times; not a continuously measured automatic retry. Excludes the inter-experiment wait and manual input gap.',
        'original_attempt_elapsed_s':[original[n]['experiment_total_time_s'] for n in ['098','099']]}
    for n,g in [('098',g98),('099',g99)]:
        e=g['attempts'][0]
        e['record_correction']={**correction['mapping'][0 if n=='098' else 1],
            'type':correction['type'],'automatic_retry':False,'reason':correction['reason'],
            'source_capture_path':e['row']['capture_path'],'source_original_capture_path':e['row']['original_capture_path'],
            'original_retry_reason':e.get('details',{}).get('capture_provenance',{}).get('retry_reason'),
            'capture_provenance_kept_as_original_event':True}
    moved=g99['attempts'][0]
    moved['row'].update({k:g98[k] for k in rt.PLAN_FIELDS})
    moved['row'].update(attempt=2,attempt_id=2)
    g98['attempts'].append(moved)
    g98['experiment_total_time_s']=sum(correction['original_attempt_elapsed_s'])
    g98['details']['record_correction']=correction
    result=copy.deepcopy(g99['result'])
    result.update({k:g98[k] for k in rt.PLAN_FIELDS})
    result.update(timestamp=g98['timestamp'],attempt_count=2,retry_count=1,attempt=2,
                  retrieval_total_time_s=g98['experiment_total_time_s'],manual_success=1)
    g98['result']=result
    shutil.copytree(parent(S,'099')/'1',parent(S,'098')/'2')
    parent(S,'099').rename(W/'staged_original_099')
    groups=[]
    for p in sorted((S/'trials').iterdir()):
        g=g98 if p.name.startswith('098_') else read(p/'result.json')
        rebase(g,S);write(p/'result.json',g);groups.append(g)
    p98=parent(S,'098')
    for e in g98['attempts']:
        p=p98/str(e['row']['attempt_id'])
        for fn in ['attempt_result.json','result.json']:write(p/fn,{**e,'phase':'finished'})
        write(p98/f"copy_manifest_{e['row']['attempt_id']}.json",{str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()})
    write(p98/'record_correction.json',correction)
    rows,attempts=aggregates(S,groups)
    session=rt.Session(S);session.load()
    assert not session.pending and session.next_plan['trial_id']=='099'
    assert session.needs_restoration['trial_id']=='100'
    assert session.needs_restoration['restoration_confirmed'] is False
    try:session.preflight()
    except RuntimeError as e:assert 'restoration' in str(e)
    else:raise RuntimeError('Restoration gate did not block')
    stat=read(S/'summary.json')
    for k,v in {'completed_trials':99,'success_count':96,'failure_count':3,'total_attempt_count':110,'total_retry_count':11}.items():assert stat[k]==v
    # Preserve all unexecuted metrics, and every original field of attempt 098/1.
    before=original['098']['attempts'][0]['row'];after=g98['attempts'][0]['row']
    assert all(after[k]==v for k,v in before.items() if k!='capture_path')
    assert g98['attempts'][0]['record_correction']['effective_attempt_manual_success']==0
    assert all(g98['attempts'][1]['row'][k]==v for k,v in original['099']['attempts'][0]['row'].items() if k not in {*rt.PLAN_FIELDS,'attempt','attempt_id','capture_path'})
    # Comparison: keep original experiment identities, correct only the wrong Y.
    compare=A/'comparison_original_numbers';compare.mkdir()
    oldgroups=[read(p/'result.json') for p in sorted((snapshot/'trials').iterdir())]
    oldrows=[g['result'] for g in oldgroups];oldattempts=[e['row'] for g in oldgroups for e in g['attempts']]
    next(r for r in oldrows if r['trial_id']=='098')['manual_success']=0
    csvout(compare/'results.csv',rt.RESULT_FIELDS,oldrows)
    comparison=rt.summary_for(oldrows,oldattempts);write(compare/'summary.json',comparison)
    csvout(compare/'book_summary.csv',rt.BOOK_SUMMARY_FIELDS,rt.book_summary_for(session.books,oldrows,oldattempts))
    write(compare/'provenance.json',{'formal_result':False,'scenario':'Original IDs retained; only 098 manual_success corrected from 1 to 0','backup_directory':str(B),'path_fields_are_historical':True})
    assert (comparison['completed_trials'],comparison['success_count'],comparison['failure_count'])==(100,96,4)
    status=subprocess.run([sys.executable,'-B',str(S/'script/retrieval_100test.py'),'--status','--results-root',str(S)],capture_output=True,text=True,check=True)
    (A/'staging_status.txt').write_text(status.stdout)
    write(A/'staging_validation.json',{'verified':True,'summary':stat,'pending':[],'next_trial':'099','next_book':session.next_plan['book_title'],'restoration_required':'100','null_metrics_preserved':True,'attempts_in_order':[1,2],'source_metrics_preserved':True,'automatic_retry':False,'status_exit_code':status.returncode})
    print(status.stdout)

def apply():
    assert_guard()
    assert read(A/'staging_validation.json')['verified']
    assert read(A/'test_results.json')['unexpected_failures']==[]
    manifest=read(B/'backup_manifest.json')
    for rel,expected in manifest['files'].items():
        assert info(P/rel)==expected, f'Changed since backup: {rel}'
        assert info(B/'project'/rel)==expected, f'Backup mismatch: {rel}'
    p98=parent(R,'098');p99=parent(R,'099');s98=parent(S,'098')
    prepared=W/'formal_payload';prepared.mkdir()
    new98=prepared/p98.name;shutil.copytree(s98,new98)
    g98=rebase(read(new98/'result.json'),R);write(new98/'result.json',g98)
    for e in g98['attempts']:
        p=new98/str(e['row']['attempt_id'])
        for fn in ['attempt_result.json','result.json']:write(p/fn,{**e,'phase':'finished'})
        write(new98/f"copy_manifest_{e['row']['attempt_id']}.json",{str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()})
    groups=[rebase(read(p/'result.json'),R) for p in sorted((S/'trials').iterdir())]
    # Only 098 journal and aggregates are installed; other journals stay untouched.
    shutil.copy2(R/'experiment.json',prepared/'experiment.json')
    aggregates(prepared,groups)
    source_history={'event':'posthoc_manual_retry_098_099_and_gap_progress_support','recorded_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
        'backup_directory':str(B),'correction_record':str(p98/'record_correction.json'),
        'modified_sources':{n:sha(S/'script'/n) for n in CHANGED},'worker_changed':False,
        'recognition_motion_hand_safety_retry_conditions_changed':False,'automatic_retry':False,
        'next_trial':'099','restoration_confirmation_required':'100','hardware_actions_performed':False}
    history_name='experiment_history_20261209_222129_correction_098_099.json'
    moved98=moved99=installed98=False
    try:
        p98.rename(B/'original_098_trial');moved98=True
        shutil.move(str(new98),str(p98));installed98=True
        p99.rename(B/'original_099_trial');moved99=True
        for n in CHANGED:rt.atomic_bytes(R/'script'/n,(S/'script'/n).read_bytes())
        for n in STATE:rt.atomic_bytes(R/n,(prepared/n).read_bytes())
        write(R/'script'/history_name,source_history)
        session=rt.Session(R);session.load()
        assert session.next_plan['trial_id']=='099' and not session.pending
        assert session.needs_restoration['trial_id']=='100'
        assert read(R/'summary.json')==read(S/'summary.json')
        for n in ['098']:
            p=parent(R,n);g=read(p/'result.json')
            for i,e in enumerate(g['attempts'],1):
                assert read(p/str(i)/'attempt_result.json')['row']==e['row']
                assert all(sha(p/str(i)/f)==h for f,h in read(p/f'copy_manifest_{i}.json').items())
        # All 001-097/100, plan, metadata, masters, source captures, prior backups untouched.
        protected={rel:v for rel,v in manifest['files'].items() if not (
            rel.startswith(str(p98.relative_to(P))+'/') or rel.startswith(str(p99.relative_to(P))+'/') or
            rel in {str((R/f).relative_to(P)) for f in STATE} or rel in {str((R/'script'/n).relative_to(P)) for n in CHANGED})}
        assert all(info(P/rel)==v for rel,v in protected.items())
        assert all(info(B/'project'/rel)==v for rel,v in manifest['files'].items())
        status=subprocess.run([sys.executable,'-B',str(R/'script/retrieval_100test.py'),'--status'],capture_output=True,text=True,check=True)
        (A/'status_after.txt').write_text(status.stdout)
        for n in CHANGED:shutil.copy2(R/'script'/n,A/n)
        shutil.copy2(Path(__file__),A/'correct_records.py')
        write(A/'verification.json',{'applied':True,'backup_files':manifest['file_count'],'backup_bytes':manifest['total_bytes'],'backup_reverified':True,
            'protected_files_unchanged':len(protected),'trial_001_097_and_100_byte_identical':True,'master_plan_unchanged':True,
            'original_recognition_captures_unchanged':True,'exclusive_lock_inode':paths['lock_inode'],'active_experiments':process_check(),
            'summary':read(R/'summary.json'),'pending':[],'restoration_confirmation_required':'100','next_trial':'099','next_book':session.next_plan['book_title'],
            'hardware_calls':False,'recognition_executed':False,'status_exit_code':status.returncode,'corrected_trial_directory':str(p98)})
        print(status.stdout)
    except BaseException:
        # Restore the exact pre-change formal state; retain failed payload for diagnosis.
        if installed98:p98.rename(B/'failed_corrected_098')
        if moved98:(B/'original_098_trial').rename(p98)
        if moved99:(B/'original_099_trial').rename(p99)
        for n in STATE:shutil.copy2(B/'project'/(R/n).relative_to(P),R/n)
        for n in CHANGED:
            old=B/'project'/(R/'script'/n).relative_to(P)
            if old.exists():shutil.copy2(old,R/'script'/n)
            elif (R/'script'/n).exists():(R/'script'/n).unlink()
        if (R/'script'/history_name).exists():(R/'script'/history_name).unlink()
        raise

if __name__=='__main__':
    {'prepare':prepare,'apply':apply}[sys.argv[1]]()
