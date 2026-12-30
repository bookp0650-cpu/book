import copy, csv, fcntl, hashlib, io, json, os, re, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image

PROJECT=Path('/home/book/pro_book_SAM3/pro_hand_book_python')
ROOT=PROJECT/'captures/thesis/manip_100test'
sys.path.insert(0,str(ROOT/'script'))
from experiment_runtime import Session, summary_for, book_summary_for, plan_for, RESULT_FIELDS, ATTEMPT_FIELDS, csv_bytes

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return {'size_bytes':p.stat().st_size,'sha256':h.hexdigest()}
def files(paths):
    out=set()
    for p in paths:
        for f in p.rglob('*') if p.is_dir() else [p]:
            if f.is_symlink():raise RuntimeError(f'Symlink: {f}')
            if f.is_file():out.add(f)
    return sorted(out)
def inventory(paths):return {str(p):digest(p) for p in files(paths)}
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def process_check():
    result=subprocess.run(['ps','-eo','pid=,comm=,args='],capture_output=True,text=True,check=True)
    found=[]
    for line in result.stdout.splitlines():
        parts=line.strip().split(None,2)
        if len(parts)!=3 or not parts[1].startswith(('python','retrieval')):continue
        args=shlex.split(parts[2])
        if any(Path(a).name in {'retrieval_100test.py','retrieval_100test_worker.py','Retrieval_integration_from_capture_roop.py','backup_reset.py'} for a in args):found.append(line.strip())
    if found:raise RuntimeError(f'Active experiment: {found}')
    return {'checked_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),'active_experiments':found,'pid_namespace':os.readlink('/proc/self/ns/pid'),'process_count':len(result.stdout.splitlines())}

process_before=process_check()
with (ROOT/'.experiment.lock').open('r+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    process_locked=process_check()
    session=Session(ROOT);session.load()
    groups={g['trial_id']:g for g in session.manifests}
    assert len(groups['098']['attempts'])+len(groups['099']['attempts'])<=4
    resume=len(sys.argv)>1
    stamp=sys.argv[1] if resume else datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
    audit=PROJECT/'analysis'/('manip_098_099_audit_'+stamp)
    backup=ROOT/'backups'/('audit_098_099_'+stamp)
    if not resume:audit.mkdir();backup.mkdir()
    sources=[ROOT/n for n in ['results.csv','attempts.csv','book_summary.csv','summary.json','experiment.json','experiment_plan.csv','.experiment.lock']]
    for n in ['098','099']:
        sources.append(Path(groups[n]['trial_directory']))
        sources.extend(Path(e['row']['original_capture_path']) for e in groups[n]['attempts'])
    sources.extend([PROJECT/'captures/retrieval_log.ods',Path('/home/book/.ros/log/python_10710_1796819258940.log'),ROOT/'script',PROJECT/'Retrieval_integration.yaml',PROJECT/'master_json/master_20260216.json'])
    sources.extend(PROJECT/p for p in ['xarm7/control/xarm7.py','xarm7/control/xarm_monitor.py','Dynamixel_win_pro_hand_book/HandBook_Retrieval.py','Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml','detection/pro_handbook/sam_py_demo/get_book_points.py','detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py','detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py','detection/pro_handbook/sam_py_demo/modules/book_width.py'])
    before=inventory(sources)
    protected=inventory([ROOT/'trials',ROOT/'script',PROJECT/'master_json',PROJECT/'Retrieval_integration.yaml',ROOT/'experiment_plan.csv'])
    if resume:
        previous=json.loads((backup/'backup_manifest.json').read_text())
        assert before=={k:{x:v[x] for x in ['size_bytes','sha256']} for k,v in previous['files'].items()}
        assert protected==json.loads((audit/'protected_before.json').read_text())
    mapping={}
    for name,info in before.items():
        src=Path(name);rel=Path('project')/src.relative_to(PROJECT) if src.is_relative_to(PROJECT) else Path('external')/src.relative_to('/')
        dst=backup/rel
        if not resume:dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        assert digest(dst)==info
        mapping[name]=str(rel)
    assert inventory(sources)==before
    if not resume:write(backup/'backup_manifest.json',{'created_at':datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),'exclusive_lock':str(ROOT/'.experiment.lock'),'lock_inode':os.fstat(lock.fileno()).st_ino,'process_before':process_before,'process_locked':process_locked,'file_count':len(before),'total_bytes':sum(v['size_bytes'] for v in before.values()),'verified':True,'files':{k:{**v,'backup_path':mapping[k]} for k,v in before.items()}})
    print('BACKUP',backup,'FILES',len(before),'BYTES',sum(v['size_bytes'] for v in before.values()),flush=True)
    write(audit/'protected_before.json',protected)

    evidence={'backup':str(backup),'trial_groups':{n:{k:v for k,v in groups[n].items() if k!='attempts'} for n in ['098','099','100']},'artifacts':{},'copy_checks':{},'source_hash_checks':{}}
    masks=[];rgbs=[]
    for n in ['098','099']:
        g=groups[n];p=Path(g['trial_directory'])/'1';orig=Path(g['attempts'][0]['row']['original_capture_path'])
        expected=json.loads((p.parent/'copy_manifest_1.json').read_text())
        assert all(digest(p/f)['sha256']==h and digest(orig/f)['sha256']==h for f,h in expected.items())
        evidence['copy_checks'][n]={'verified':True,'manifest_file_count':len(expected),'trial_file_count':len(files([p])),'original_file_count':len(files([orig]))}
        m=np.array(Image.open(p/'selected_mask_refined.png'))>0;masks.append(m);rgbs.append(np.array(Image.open(p/'after_init_rgb.png')))
        e={'depth':{},'file_inventory':{str(f.relative_to(orig)):digest(f) for f in files([orig])},'initial_pose':g['details']['initial_capture_pose_mm_rad']}
        for fn in ['after_init_depth.npy','after_init_depth_raw.npy','refine_only_median_depth_filter_depth_masked.npy']:
            d=np.load(p/fn,allow_pickle=False);v=d[m]
            e['depth'][fn]={'dtype':str(d.dtype),'shape':list(d.shape),'full_65535_count':int((d==65535).sum()),'full_zero_count':int((d==0).sum()),'mask_count':int(m.sum()),'mask_65535_count':int((v==65535).sum()),'mask_median':float(np.median(v)),'mask_min':int(v.min()),'mask_max':int(v.max())}
        e['component_metrics']=json.loads((p/'component_metrics.json').read_text())
        e['capture_metadata']=json.loads((p/'realsense_capture_metadata.json').read_text())
        e['ocr_timing']=json.loads((p/'ocr_runtime_info.json').read_text())
        e['sam_timing']=json.loads((p/'sam3_service_inference.json').read_text())['service_metadata']
        with (p/'pointcloud_sent_to_pca.ply').open() as f:
            for line in f:
                if line.strip()=='end_header':break
            pts=np.loadtxt(f)
        e['saved_ply']={'count':len(pts),'min_xyz_m':pts[:,:3].min(0).tolist(),'max_xyz_m':pts[:,:3].max(0).tolist()}
        evidence['artifacts'][n]=e
    evidence['comparison']={'mask_iou':float((masks[0]&masks[1]).sum()/(masks[0]|masks[1]).sum()),'rgb_mae_0_255':float(np.abs(rgbs[0].astype(float)-rgbs[1]).mean()),'initial_pose_exact_match':evidence['artifacts']['098']['initial_pose']==evidence['artifacts']['099']['initial_pose'],'operator_statement':'099 was performed from the same view as 098; this does not assert identical lighting/depth/pressure.'}
    metadata=json.loads((ROOT/'experiment.json').read_text())
    for f,h in metadata['script_sha256'].items():
        p=ROOT/'script'/f
        evidence['source_hash_checks'][f]={'recorded_sha256':h,'current_sha256':digest(p)['sha256'],'match':digest(p)['sha256']==h}

    # Hypothetical corrected statistics only. Never load/write a modified formal root.
    rows=copy.deepcopy(session.rows);attempts=copy.deepcopy(session.attempt_rows)
    newresult=copy.deepcopy(groups['099']['result'])
    newresult.update({k:groups['098'][k] for k in ['trial_id','book_index','book_id','book_title','repetition','timestamp']})
    newresult.update(attempt_count=2,retry_count=1,attempt=2,capture_path=groups['098']['trial_directory'],retrieval_total_time_s=groups['098']['experiment_total_time_s']+groups['099']['experiment_total_time_s'])
    rows=[newresult if r['trial_id']=='098' else r for r in rows if r['trial_id']!='099']
    for r in attempts:
        if r['trial_id']=='099':r.update(trial_id='098',repetition=3,attempt_id=2,attempt=2,capture_path=str(Path(groups['098']['trial_directory'])/'2'))
    proposal={'applied':False,'reason':'Existing progress management cannot rerun only 099 while retaining completed 100 without program changes. Formal records remain unchanged.','manual_association':True,'automatic_retry':False,'association_reason':'posthoc_record_correction_recognition_failed_manual_success_error','mapping':[{'old_trial':'098','old_attempt':1,'proposed_trial':'098','proposed_attempt':1,'original_trial_manual_success':1,'corrected_attempt_outcome':'recognition_failed; no grasp/retrieval executed'},{'old_trial':'099','old_attempt':1,'proposed_trial':'098','proposed_attempt':2,'original_manual_success':1,'proposed_final_manual_success':1},{'old_trial':'100','old_attempt':1,'proposed_trial':'100','proposed_attempt':1,'action':'unchanged'}],'planned_unperformed_trial':'099','proposed_result_098':newresult,'sum_of_recorded_attempt_durations_s':newresult['retrieval_total_time_s'],'duration_definition':'Sum of saved attempt elapsed durations, excluding gap between independent experiments; not a measured continuous retry run. Unexecuted phase metrics remain null.','current_summary':summary_for(session.rows,session.attempt_rows),'hypothetical_summary':summary_for(rows,attempts),'hypothetical_book20':book_summary_for(session.books,rows,attempts)[-1]}
    write(audit/'correction_proposal_NOT_APPLIED.json',proposal)

    # Offline structural checks of the exact unmodified Session loader, using journals only.
    checks=[]
    with tempfile.TemporaryDirectory(prefix='audit_098_099_') as tmp:
        root=Path(tmp);(root/'trials').mkdir();shutil.copy2(ROOT/'experiment.json',root/'experiment.json')
        for n,g0 in groups.items():
            if n=='099':continue
            g=copy.deepcopy(g0);p=root/'trials'/Path(g['trial_directory']).name;p.mkdir();g['trial_directory']=str(p)
            for i,a in enumerate(g['attempts'],1):a['row']['capture_path']=str(p/str(i))
            write(p/'result.json',g)
        try:Session(root).load();raise AssertionError('Unexpected gap acceptance')
        except RuntimeError as exc:checks.append({'case':'Remove 099; retain completed 100','loader_error':str(exc)})
        g=copy.deepcopy(groups['099']);p=root/'trials'/Path(g['trial_directory']).name;p.mkdir();g.update(trial_directory=str(p),attempts=[],result=None,phase='running',restoration_confirmed=False);write(p/'result.json',g)
        saved=[json.loads((p/'result.json').read_text()) for p in sorted((root/'trials').iterdir())]
        result_rows=[g['result'] for g in saved if g['result'] is not None]
        attempt_rows=[e['row'] for g in saved for e in g['attempts']]
        (root/'results.csv').write_bytes(csv_bytes(RESULT_FIELDS)+b''.join(csv_bytes(RESULT_FIELDS,r) for r in result_rows))
        (root/'attempts.csv').write_bytes(csv_bytes(ATTEMPT_FIELDS)+b''.join(csv_bytes(ATTEMPT_FIELDS,r) for r in attempt_rows))
        empty=Session(root);empty.load()
        assert len(empty.rows)==99 and [g['trial_id'] for g in empty.pending]==['099']
        # With the 99 result rows that would be present in corrected CSV, current status/reserve use count+1.
        checks.append({'case':'Retain empty 099 placeholder; completed 001-098 and 100','result_count':len(rows),'pending_trial':'099','current_next_id_formula':plan_for(len(rows)+1,session.books)['trial_id'],'reserve_rejects_empty_pending_attempts':True,'source':'experiment_runtime.py:443-454; retrieval_100test.py:89'})
    evidence['progress_checks']=checks
    write(audit/'evidence.json',evidence)
    cmd=[sys.executable,'-B',str(ROOT/'script/retrieval_100test.py'),'--status']
    status=subprocess.run(cmd,capture_output=True,text=True,check=True)
    (audit/'status_unchanged.txt').write_text(status.stdout)
    final_process=process_check()
    assert inventory(sources)==before
    assert inventory([ROOT/'trials',ROOT/'script',PROJECT/'master_json',PROJECT/'Retrieval_integration.yaml',ROOT/'experiment_plan.csv'])==protected
    assert all(digest(backup/mapping[k])==v for k,v in before.items())
    write(audit/'verification.json',{'applied':False,'formal_sources_byte_identical':True,'all_trial_files_and_scripts_masters_plan_unchanged':True,'protected_file_count':len(protected),'protected_total_bytes':sum(v['size_bytes'] for v in protected.values()),'backup_reverified':True,'backup_file_count':len(before),'backup_total_bytes':sum(v['size_bytes'] for v in before.values()),'status_exit_code':status.returncode,'final_process_check':final_process,'exclusive_lock_held_during_audit':True,'hardware_calls':False,'recognition_rerun':False,'source_changes':False})
    print('AUDIT',audit,flush=True);print(status.stdout,flush=True)
    Path('/tmp/audit_098_099_paths.json').write_text(json.dumps({'audit':str(audit),'backup':str(backup)}))
