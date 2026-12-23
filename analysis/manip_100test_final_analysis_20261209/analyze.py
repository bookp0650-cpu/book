#!/usr/bin/env python3
"""Saved-data-only analysis. Never imports experiment or hardware modules.
Run: python -B analysis/manip_100test_final_analysis_20261209/analyze.py
All outputs are confined to this directory. CSV empty cells mean unmeasured.
"""
from pathlib import Path
import csv, json, hashlib, fcntl, collections, math, datetime, subprocess, os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/manip100_final_matplotlib")
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
DATA = ROOT / 'captures/thesis/manip_100test'
TIMES = ['recognition_time_s','tracking_time_s','correction_calculation_time_s',
         'tracking_to_correction_time_s','correction_motion_time_s','retrieval_total_time_s']
def read(p): return json.loads(Path(p).read_text())
def csvread(p): return list(csv.DictReader(Path(p).open()))
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def writecsv(name, rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows: w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def num(v):
    try: x=float(v); return x if math.isfinite(x) else None
    except (ValueError,TypeError): return None
def vals(rows,key): return [num(r.get(key)) for r in rows if num(r.get(key)) is not None]
def stats(v):
    a=np.array([x for x in v if x is not None],dtype=float)
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,median=float(np.median(a)) if len(a) else None,
                min=float(a.min()) if len(a) else None,max=float(a.max()) if len(a) else None,
                std=float(a.std(ddof=0)) if len(a) else None,std_ddof=0)
def wstats(rows):
    e=np.array(vals(rows,'width_error_mm')); a=abs(e)
    return dict(n=len(e),bias_mm=float(e.mean()) if len(e) else None,mae_mm=float(a.mean()) if len(e) else None,
        rmse_mm=float(np.sqrt(np.mean(e*e))) if len(e) else None,max_abs_error_mm=float(a.max()) if len(e) else None,
        std_abs_error_mm=float(a.std()) if len(e) else None,overestimate_count=int((e>0).sum()),underestimate_count=int((e<0).sum()),equal_count=int((e==0).sum()),std_ddof=0)
def fmt(v,d=3): return '未計測' if v is None else f'{v:.{d}f}' if isinstance(v,(float,np.floating)) else str(v)
def table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(fmt(v).replace('|','／').replace('\n',' ') for v in row)+'|' for row in rows])+'\n'
def hashfiles(paths):
    result={}
    for p in sorted(set(paths)):
        if not p.is_file(): continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        result[str(p.relative_to(ROOT))]={'size':p.stat().st_size,'sha256':h.hexdigest()}
    return result
def equals_csv(row, journal):
    return all(v==('' if journal.get(k) is None else str(journal[k])) for k,v in row.items())
def figsave(name):
    plt.tight_layout()
    for ext in ['png','pdf','svg']: plt.savefig(OUT/'figures'/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close()

def main():
    # The runner takes an exclusive flock on the same existing inode.
    lock=(DATA/'.experiment.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    experiments=csvread(DATA/'results.csv'); attempts=csvread(DATA/'attempts.csv');plan=csvread(DATA/'experiment_plan.csv')
    config=yaml.safe_load((ROOT/'Retrieval_integration.yaml').read_text())
    master_path=Path(config['books']['master_file']);master=read(master_path)
    assert master==read(DATA/'experiment.json')['books'], 'Master differs from experiment registration'
    books={b['ISBN_number']:b for b in master}
    journals={}
    for p in sorted((DATA/'trials').glob('*/result.json')):
        j=read(p);assert j['trial_id'] not in journals, 'Duplicate journal ID'
        journals[j['trial_id']]=(p,j)
    protected=[p for p in DATA.rglob('*') if 'backups' not in p.relative_to(DATA).parts and p.is_file()]
    for cap in {a['original_capture_path'] for a in attempts}: protected.extend(Path(cap).rglob('*'))
    protected += [master_path,ROOT/'Retrieval_integration.yaml',ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py',ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml']
    before=hashfiles(protected)
    if (OUT/'input_manifest.json').exists():
        assert read(OUT/'input_manifest.json')==before, 'Inputs differ from the first analysis snapshot'
    dump('input_manifest.json',before)
    print('Hashed input files:',len(before),flush=True)
    assert len({e['trial_id'] for e in experiments})==len(experiments)
    assert len({(a['trial_id'],a['attempt_id']) for a in attempts})==len(attempts)
    byid={e['trial_id']:e for e in experiments}
    planned={p['trial_id']:p for p in plan}
    assert set(byid)<=set(planned)
    for e in experiments:
        p,j=journals[e['trial_id']]; assert equals_csv(e,j['result']), str(p)
        assert e['book_id']==planned[e['trial_id']]['book_id']
        e['manual_success']=int(e['manual_success']);e['attempt_count']=int(e['attempt_count']);e['retry_count']=int(e['retry_count'])
        assert e['retry_count']==e['attempt_count']-1
        assert len(j['attempts'])==e['attempt_count']
        e['journal_path']=str(p);e['restoration_confirmed']=j['restoration_confirmed']
        e['experiment_total_time_s']=num(j.get('experiment_total_time_s'))
        e['timing_definition']='posthoc_sum_of_separate_runs' if e['trial_id']=='098' else 'continuous_experiment_elapsed'
        e['first_attempt_success']=int(e['manual_success']==1 and e['attempt_count']==1)
    entries={}; currents=[]; recognition_checks=[]
    for a in attempts:
        tid=a['trial_id']; n=int(a['attempt_id']);e=byid[tid];jp,j=journals[tid];entry=j['attempts'][n-1]
        assert equals_csv(a,entry['row']),f'CSV mismatch {tid}/{n}'
        entries[(tid,n)]=entry
        for k in list(a):
            if k.endswith(('_mm','_deg','_s','_px')) or k in ['current_threshold_detected','empty_grasp_detected']: a[k]=num(a[k])
        a['attempt_id']=n;a['is_final']=n==e['attempt_count'];a['experiment_success']=e['manual_success']
        a['attempt_success']=e['manual_success'] if a['is_final'] else (0 if a['program_status'] in ['current_threshold','recognition_failed','empty_grasp','correction_limit_exceeded'] else None)
        a['manual_failure_reason']=e['failure_reason']
        a['outcome_basis']='operator_final_decision' if a['is_final'] else 'documented_aborted_attempt'
        a['master_width_mm']=float(books[a['book_id']]['book_width']);a['master_source']=str(master_path)
        a['width_error_mm']=None if a['estimated_book_width_mm'] is None else a['estimated_book_width_mm']-a['master_width_mm']
        a['abs_width_error_mm']=None if a['width_error_mm'] is None else abs(a['width_error_mm'])
        a['width_error_percent']=None if a['width_error_mm'] is None else 100*a['width_error_mm']/a['master_width_mm']
        d=entry['details'];ins=d.get('insert_diagnostics',{});samples=ins.get('joint_samples',[])
        a['max_abs_j1_A']=max((abs(s['currents_A'][0]) for s in samples),default=None)
        crossed=[s for s in samples if abs(s['currents_A'][0])>=ins.get('j1_threshold_A',2.8)]
        a['first_threshold_sample_s']=crossed[0]['elapsed_s'] if crossed else None
        a['insertion_distance_at_threshold_mm']=None # No synchronized insertion TCP trace in these records.
        a['insertion_sample_count']=len(samples)
        if samples:
            assert math.isclose(a['max_abs_j1_A'],ins['max_abs_currents_A'][0])
        logs=sorted(Path(a['capture_path']).glob('j1_current_log_*.csv'))
        a['j1_current_csv_paths']=[str(p) for p in logs]
        for log in logs:
            rows=list(csv.reader(log.open()))
            header=next(i for i,row in enumerate(rows) if row and row[0]=='elapsed_sec')
            series=[float(row[2]) for row in rows[header+1:] if row]
            assert math.isclose(max(series),a['max_abs_j1_A']), str(log)
        a['insertion_sample_span_s']=samples[-1]['elapsed_s'] if samples else None
        for s in samples: currents.append(dict(trial_id=tid,attempt_id=n,elapsed_s=s['elapsed_s'],**{f'J{i+1}_A':v for i,v in enumerate(s['currents_A'])}))
        a['adjusted_roll_deg']=d.get('tcp_reaching_target',{}).get('adjusted_roll_deg')
        a['target_xyz_mm']=d.get('tcp_reaching_target',{}).get('xyz_mm')
        a['commanded_tcp_pose_mm_rad']=d.get('tcp_reaching_diagnostics',{}).get('commanded_tcp_pose')
        a['actual_tcp_after_reach_mm_rad']=d.get('tcp_reaching_diagnostics',{}).get('actual_tcp_pose_after_motion')
        a['reach_position_error_mm']=d.get('tcp_reaching_diagnostics',{}).get('command_minus_actual',{}).get('position_norm_mm')
        a['grasp_position']=d.get('grasp_result',{}).get('position');a['grasp_velocity']=d.get('grasp_result',{}).get('velocity')
        a['retry_capture_return_time_s']=d.get('retry_capture_return',{}).get('capture_return_time_s')
        a['incoming_retry_reason']=d.get('capture_provenance',{}).get('retry_reason')
        a['outgoing_retry']=int(not a['is_final'])
        a['retry_kind']='posthoc_manual' if tid=='098' else 'automatic' if e['attempt_count']>1 else None
        a['direct_failure_reason']='J1_current_threshold' if a['current_threshold_detected']==1 else 'book_width_estimation_failed:no_valid_slices' if tid=='098' and n==1 else None
        a['root_cause']='saved_depth_abnormal; upstream_origin_unknown' if tid=='098' and n==1 else 'undetermined' if a['direct_failure_reason'] else None
        a['stage']='recognition_width' if tid=='098' and n==1 else 'insertion' if a['current_threshold_detected']==1 else 'completed'
        rc=entry.get('record_correction',{})
        a['record_correction']=rc or None
        a['journal_path']=str(jp)
        a['width_source']='attempts.csv estimated_book_width_mm; validated against saved recognition JSON'
        rp=Path(a['capture_path'])/'sam3_refined_sam2_width_result.json'
        if rp.exists():
            r=read(rp);v=r.get('pred_book_width_mm');recognition_checks.append(dict(trial_id=tid,attempt_id=n,source=str(rp),estimated=v,csv=a['estimated_book_width_mm']))
            if v is not None and a['estimated_book_width_mm'] is not None: assert math.isclose(v,a['estimated_book_width_mm'],abs_tol=1e-9)
        cp=d.get('capture_provenance',{})
        a['capture_setup_to_rgbd_s']=None
        if cp.get('capture_started_at') and cp.get('rgbd_acquired_at'):
            a['capture_setup_to_rgbd_s']=(datetime.datetime.fromisoformat(cp['rgbd_acquired_at'])-datetime.datetime.fromisoformat(cp['capture_started_at'])).total_seconds()
        prev=next((q for q in attempts if q['trial_id']==tid and q['attempt_id']==n-1),None)
        for k in ['estimated_book_width_mm','adjusted_roll_deg','commanded_delta_y_mm']:
            a['change_from_previous_'+k]=a[k]-prev[k] if prev and a.get(k) is not None and prev.get(k) is not None else None
        a['target_xyz_change_from_previous_mm']=[x-y for x,y in zip(a['target_xyz_mm'],prev['target_xyz_mm'])] if prev and a.get('target_xyz_mm') and prev.get('target_xyz_mm') else None
    first=[a for a in attempts if a['attempt_id']==1];final=[a for a in attempts if a['is_final']]
    succ=[a for a in attempts if a['attempt_success']==1];fail=[a for a in attempts if a['attempt_success']==0]
    pops={'all_attempts':attempts,'first_attempts':first,'final_attempts':final,'successful_attempts':succ,'failed_attempts':fail,
          'successful_final_attempts':[a for a in final if a['attempt_success']==1],'failed_final_attempts':[a for a in final if a['attempt_success']==0]}
    retried=[e for e in experiments if e['retry_count']>0]
    summary=dict(target_book_count=len(master),planned_experiments=len(plan),completed_experiments=len(experiments),
       success_count=sum(e['manual_success'] for e in experiments),failure_count=sum(1-e['manual_success'] for e in experiments),
       first_success_count=sum(e['first_attempt_success'] for e in experiments),total_attempts=len(attempts),
       total_retries=sum(e['retry_count'] for e in experiments),retry_experiments=len(retried),
       retry_success_count=sum(e['manual_success'] for e in retried),retry_failure_count=sum(1-e['manual_success'] for e in retried),
       automatic_retries=sum(a['outgoing_retry'] for a in attempts if a['retry_kind']=='automatic'),posthoc_manual_retries=1,
       pending=[k for k,(p,j) in journals.items() if j.get('result') is None],missing_experiments=sorted(set(planned)-set(byid)),
       width_reference=str(master_path),std_ddof=0)
    for name,n,d in [('success_rate',summary['success_count'],len(experiments)),('first_success_rate',summary['first_success_count'],len(experiments)),('retry_experiment_rate',len(retried),len(experiments)),('retry_success_rate',summary['retry_success_count'],len(retried)),('attempt_success_rate',len(succ),len(succ)+len(fail))]: summary[name]=n/d if d else None
    assert summary['total_retries']==len(attempts)-len(experiments)
    assert all(len([a for a in attempts if a['trial_id']==e['trial_id']])==e['attempt_count'] for e in experiments)
    distribution=[dict(attempt_count=n,retry_count=n-1,experiments=sum(e['attempt_count']==n for e in experiments),success=sum(e['manual_success'] for e in experiments if e['attempt_count']==n),failure=sum(1-e['manual_success'] for e in experiments if e['attempt_count']==n)) for n in range(1,5)]
    cumulative=[dict(up_to_attempt=n,success_count=sum(e['manual_success'] for e in experiments if e['attempt_count']<=n),denominator=len(experiments)) for n in range(1,5)]
    summary['attempt_distribution']=distribution;summary['cumulative_success']=cumulative
    reasons=[]
    for reason in ['J1_current_threshold','book_width_estimation_failed:no_valid_slices','empty_grasp','correction_limit_exceeded','tracking_failure','communication_failure','other']:
        rr=[a for a in attempts if a['direct_failure_reason']==reason];ids={a['trial_id'] for a in rr}
        reasons.append(dict(reason=reason,events=len(rr),experiments=len(ids),additional_retries=sum(a['outgoing_retry'] for a in rr),automatic_retries=sum(a['outgoing_retry'] for a in rr if a['retry_kind']=='automatic'),posthoc_manual_retries=sum(a['outgoing_retry'] for a in rr if a['retry_kind']=='posthoc_manual'),final_success=sum(byid[i]['manual_success'] for i in ids),final_failure=sum(1-byid[i]['manual_success'] for i in ids)))
    widths=[dict(population=k,**wstats(v)) for k,v in pops.items()]
    width_groups=[]
    for k,rr in [('current_threshold',[a for a in attempts if a['current_threshold_detected']==1]),('no_current_threshold',[a for a in attempts if a['current_threshold_detected']==0])]+[(f'experiment_retry_count_{n}',[a for a in attempts if byid[a['trial_id']]['retry_count']==n]) for n in range(4)]:width_groups.append(dict(population=k,**wstats(rr)))
    corrections=[];timings=[];rolls=[]
    for pop,rr in pops.items():
        for key in ['commanded_delta_y_mm','actual_delta_y_mm','correction_deviation_mm','error_px']:
            for absolute in [False,True]: corrections.append(dict(population=pop,metric=('abs_' if absolute else '')+key,**stats([abs(v) if absolute else v for v in vals(rr,key)])))
        summary.setdefault('correction_counts',{})[pop]=dict(rows=len(rr),calculated=len(vals(rr,'commanded_delta_y_mm')),moved=sum(a['correction_status']=='completed' for a in rr),skipped=sum(a['correction_status']=='skipped_below_threshold' for a in rr),limit=sum(a['program_status']=='correction_limit_exceeded' for a in rr))
        for key in TIMES+['capture_setup_to_rgbd_s','retry_capture_return_time_s']:timings.append(dict(population=pop,metric=key,unit='s',**stats(vals(rr,key))))
        for key in ['estimated_book_roll_deg','adjusted_roll_deg']: rolls.append(dict(population=pop,metric=key,**stats(vals(rr,key))))
    fs=[a for a in final if byid[a['trial_id']]['first_attempt_success']]
    for key in TIMES: timings.append(dict(population='first_success_experiments',metric=key,unit='s',**stats(vals(fs,key))))
    for e in experiments:
        aa=[a for a in attempts if a['trial_id']==e['trial_id']]
        e['additional_elapsed_after_first_attempt_s']=e['experiment_total_time_s']-aa[0]['retrieval_total_time_s'] if e['retry_count'] else None
    for pop,ee in [('all_experiments',experiments),('automatic_retry_experiments',[e for e in retried if e['trial_id']!='098']),('posthoc_manual_retry_experiment',[e for e in retried if e['trial_id']=='098'])]:
        for key in ['experiment_total_time_s','additional_elapsed_after_first_attempt_s']:timings.append(dict(population=pop,metric=key,unit='s',**stats(vals(ee,key))))
    bookrows=[]
    for i,b in enumerate(master,1):
        ee=[e for e in experiments if e['book_id']==b['ISBN_number']];aa=[a for a in attempts if a['book_id']==b['ISBN_number']]
        bookrows.append(dict(book_index=i,title=b['book_name'],isbn=b['ISBN_number'],master_width_mm=float(b['book_width']),experiments=len(ee),first_success=sum(e['first_attempt_success'] for e in ee),success=sum(e['manual_success'] for e in ee),success_rate=sum(e['manual_success'] for e in ee)/len(ee),attempts=len(aa),retries=len(aa)-len(ee),width_mae_mm=wstats(aa)['mae_mm'],width_n=wstats(aa)['n'],mean_abs_y_mm=stats(vals(aa,'abs_actual_delta_y_mm'))['mean'],y_n=len(vals(aa,'abs_actual_delta_y_mm')),mean_attempt_retrieval_s=stats(vals(aa,'retrieval_total_time_s'))['mean'],mean_experiment_total_s=stats(vals(ee,'experiment_total_time_s'))['mean']))
    comparisons=[]
    for e in experiments:
        if e['manual_success']:continue
        aa=[a for a in attempts if a['trial_id']==e['trial_id']];ss=[a for a in succ if a['book_id']==e['book_id']]
        comparisons.append(dict(trial_id=e['trial_id'],title=e['book_title'],isbn=e['book_id'],master_width_mm=aa[0]['master_width_mm'],failed_estimates_mm=[a['estimated_book_width_mm'] for a in aa],failed_errors_mm=[a['width_error_mm'] for a in aa],failed_mae_mm=wstats(aa)['mae_mm'],success_ids=[f"{a['trial_id']}/{a['attempt_id']}" for a in ss],success_estimates_mm=[a['estimated_book_width_mm'] for a in ss],success_errors_mm=[a['width_error_mm'] for a in ss],success_mae_mm=wstats(ss)['mae_mm'],success_min_error_mm=min(vals(ss,'width_error_mm')),success_max_error_mm=max(vals(ss,'width_error_mm')),final_failed_error_mm=aa[-1]['width_error_mm'],failure_note=e['failure_reason']))
    oldsummary=read(DATA/'summary.json')
    for ours,theirs in [('completed_experiments','completed_trials'),('success_count','success_count'),('failure_count','failure_count'),('total_attempts','total_attempt_count'),('total_retries','total_retry_count'),('first_success_count','first_attempt_success_count')]: assert summary[ours]==oldsummary[theirs]
    for pop in ['all_attempts','final_attempts']:
        assert math.isclose(stats(vals(pops[pop],'abs_actual_delta_y_mm'))['mean'],oldsummary[pop]['mean_abs_actual_delta_y_mm'])
        for key in TIMES:assert math.isclose(stats(vals(pops[pop],key))['mean'],oldsummary[pop]['mean_times_s'][key])
    assert all(x['experiments']==5 for x in bookrows)
    oldbooks={b['book_id']:b for b in csvread(DATA/'book_summary.csv')}
    for b in bookrows:
        old=oldbooks[b['isbn']]
        for ours,theirs in [('experiments','completed_trials'),('success','success_count'),('attempts','total_attempt_count'),('retries','total_retry_count'),('first_success','first_attempt_success_count')]:
            assert b[ours]==int(old[theirs]), (b['isbn'],ours)
        assert math.isclose(b['mean_abs_y_mm'],float(old['all_attempts_mean_abs_actual_delta_y_mm']))
    assert set(a['program_status'] for a in attempts)=={'success','current_threshold','recognition_failed'}
    assert all(a['current_threshold_detected']==1 for a in attempts if a['program_status']=='current_threshold')
    assert all(a['program_status']=='success' for a in succ)
    assert len(vals(attempts,'width_error_mm'))==110 and len(succ)==97 and len(fail)==14
    assert sum(a['empty_grasp_detected']==1 for a in attempts)==0
    summary['width_statistics']=widths;summary['retry_reasons']=reasons;summary['same_book_comparisons']=comparisons
    summary['mean_experiment_total_s']=stats(vals(experiments,'experiment_total_time_s'))['mean']
    metrics=[]
    def metric(name,value,unit,n,formula,source,rounding=2,denominator=None):metrics.append(dict(metric=name,value=value,unit=unit,denominator=denominator,valid_n=n,formula=formula,source=source,recommended_decimal_places=rounding))
    for k in ['target_book_count','planned_experiments','completed_experiments','success_count','failure_count','first_success_count','total_attempts','total_retries','retry_experiments','retry_success_count','retry_failure_count','automatic_retries','posthoc_manual_retries']:metric(k,summary[k],'count',len(experiments),'count matching records','results.csv; attempts.csv; master JSON',0)
    for k,n,d in [('success_rate',97,100),('first_success_rate',95,100),('retry_experiment_rate',len(retried),len(experiments)),('retry_success_rate',summary['retry_success_count'],len(retried)),('attempt_success_rate',len(succ),len(succ)+len(fail))]:metric(k,100*n/d,'%',d,f'{n}/{d}*100','results.csv; attempts.csv + journal evidence',2,d)
    for rr in reasons:metric('events_'+rr['reason'],rr['events'],'events',len(attempts),'count documented cause (non-overlapping)','attempts.csv; result.json',0)
    for k,rr in [('all_attempts',attempts),('final_attempts',final)]:
        for key in TIMES:
            s=stats(vals(rr,key));metric(k+'_mean_'+key,s['mean'],'s',s['n'],'mean of non-null values','attempts.csv',6 if 'calculation' in key else 3)
        s=stats(vals(rr,'abs_actual_delta_y_mm'))
        for ag in ['mean','max']:metric(k+'_'+ag+'_abs_y_mm',s[ag],'mm',s['n'],ag+' abs(actual_delta_y_mm)','attempts.csv',3)
    for k in ['bias_mm','mae_mm','rmse_mm']:metric('width_'+k,wstats(attempts)[k],'mm',wstats(attempts)['n'],'e = estimate - master; '+k,'attempts.csv; '+str(master_path),3)
    metric('mean_experiment_total_s',summary['mean_experiment_total_s'],'s',len(experiments),'mean experiment elapsed; 098 separate-run sum','results.csv; journals',3)
    writecsv('paper_metrics.csv',metrics);writecsv('experiment_details.csv',experiments);writecsv('attempt_details.csv',attempts)
    writecsv('retry_details.csv',[a for a in attempts if byid[a['trial_id']]['retry_count']]);writecsv('retry_reason_summary.csv',reasons)
    writecsv('failure_details.csv',[a for a in attempts if not a['experiment_success']]);writecsv('correction_statistics.csv',corrections)
    writecsv('width_statistics.csv',widths);writecsv('width_relationships.csv',width_groups);writecsv('timing_statistics.csv',timings);writecsv('book_statistics.csv',bookrows)
    writecsv('same_book_width_comparison.csv',comparisons);writecsv('roll_statistics.csv',rolls);writecsv('insertion_current_samples.csv',currents)
    writecsv('width_saved_recognition_crosscheck.csv',recognition_checks)
    dump('summary.json',summary)
    dump('analysis_environment.json',dict(python=subprocess.check_output(['python','--version'],text=True).strip(),numpy=np.__version__,matplotlib=matplotlib.__version__,pyyaml=yaml.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    history_checks=[]
    for history in (DATA/'script').glob('experiment_history*.json'):
        record=read(history)
        for name,expected in record.get('modified_sources',record.get('script_sha256',{})).items():
            current=DATA/'script'/name
            if current.exists():history_checks.append(dict(history=str(history),source=str(current),historical_sha256=expected,current_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),matches=expected==hashlib.sha256(current.read_bytes()).hexdigest()))
    writecsv('source_history_checks.csv',history_checks)
    # Historical comparison: undo only the association, keep corrected failed 098,
    # restore ORIGINAL 099 (not the newly completed 099).
    hist=[]
    for e in experiments:
        if e['trial_id']=='099':continue
        row=dict(e)
        if e['trial_id']=='098':row.update(manual_success=0,attempt_count=1,retry_count=0,first_attempt_success=0,original_capture_path=next(a['original_capture_path'] for a in attempts if a['trial_id']=='098' and a['attempt_id']==1))
        hist.append(row)
    old99=dict(next(e for e in experiments if e['trial_id']=='098'));a98=next(a for a in attempts if a['trial_id']=='098' and a['attempt_id']==2)
    old99.update(trial_id='099',repetition='4',attempt_count=1,retry_count=0,first_attempt_success=1,original_capture_path=a98['original_capture_path'])
    # Avoid propagating corrected-parent metadata into the historical table.
    hrows=[{k:e[k] for k in ['trial_id','book_id','book_title','repetition','manual_success','attempt_count','retry_count','first_attempt_success','original_capture_path']} for e in hist+[old99]]
    hrows.sort(key=lambda x:x['trial_id']);writecsv('comparison_original_numbers.csv',hrows)
    dump('comparison_original_numbers.json',dict(experiments=len(hrows),success=sum(e['manual_success'] for e in hrows),failure=sum(1-e['manual_success'] for e in hrows),attempts=sum(e['attempt_count'] for e in hrows),retries=sum(e['retry_count'] for e in hrows),note='Historical original 100 runs; new rerun 099 excluded; original 098 erroneous Y corrected only. Width/timing original paths remain available in correction provenance.'))
    old66p=next((DATA/'backups/partial_reset_061_066_20261209_211111/original_trials').glob('066*/result.json'))
    old66=read(old66p);dump('excluded_old_066_reference.json',dict(source=str(old66p),phase=old66['phase'],result=old66['result'],attempt_rows=[a['row'] for a in old66['attempts']],included_in_main_analysis=False))
    (OUT/'figures').mkdir(exist_ok=True)
    plt.figure();plt.plot(range(1,5),[100*c['success_count']/c['denominator'] for c in cumulative],'o-');plt.xticks(range(1,5));plt.ylim(0,100);plt.xlabel('Maximum attempts');plt.ylabel('Cumulative successful experiments (%)');figsave('cumulative_success')
    plt.figure();plt.bar(range(4),[d['experiments'] for d in distribution]);plt.xticks(range(4));plt.xlabel('Retries per experiment');plt.ylabel('Experiments');figsave('retry_count')
    plt.figure();plt.bar(['J1 current','Width failure\n(depth anomaly)'],[reasons[0]['events'],reasons[1]['events']]);plt.ylabel('Detection events');figsave('retry_causes')
    plt.figure(figsize=(10,4));plt.bar(range(1,21),[100*b['success_rate'] for b in bookrows]);plt.xticks(range(1,21));plt.xlabel('Book index (see book_statistics.csv)');plt.ylabel('Final success (%)');figsave('book_success')
    plt.figure();plt.hist(vals(attempts,'actual_delta_y_mm'),bins=20);plt.xlabel('Measured TCP Y displacement (mm)');plt.ylabel('Attempts');figsave('y_correction_distribution')
    plt.figure();plt.hist(vals(attempts,'width_error_mm'),bins=20);plt.axvline(0,color='k',lw=1);plt.xlabel('Estimated width - master width (mm)');plt.ylabel('Attempts');figsave('width_error_distribution')
    plt.figure();plt.boxplot([vals(succ,'width_error_mm'),vals(fail,'width_error_mm')],tick_labels=[f'Success (n={len(vals(succ,"width_error_mm"))})',f'Failure (n={len(vals(fail,"width_error_mm"))})']);plt.axhline(0,color='k',lw=.7);plt.ylabel('Width error (mm)');figsave('width_success_failure')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,key in zip(axes.flat,TIMES):ax.hist(vals(attempts,key),bins=15);ax.set_title(key.replace('_time_s','').replace('_',' '));ax.set_xlabel('s');ax.set_ylabel('Attempts')
    figsave('timing_distributions')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,c in zip(axes,comparisons):
        ss=c['success_errors_mm'];ff=c['failed_errors_mm'];ax.scatter(range(1,len(ss)+1),ss,color='tab:green',label='Success');ax.plot(range(1,5),ff,'x--',color='tab:orange',label='Failed run attempts');ax.set_xticks(range(1,5));ax.axhline(0,color='k',lw=.5);ax.set_title(f"Book {byid[c['trial_id']]['book_index']}, failed {c['trial_id']}");ax.set_xlabel('Attempt / successful sample index');ax.set_ylabel('Width error (mm)');ax.legend(fontsize=8)
    figsave('same_book_width_comparison')
    fig,axes=plt.subplots(3,1,figsize=(9,9))
    for ax,tid in zip(axes,['053','069','090']):
        for n in range(1,5):
            ss=entries[(tid,n)]['details']['insert_diagnostics']['joint_samples'];ax.plot([s['elapsed_s'] for s in ss],[abs(s['currents_A'][0]) for s in ss],label=f'A{n}')
        ax.axhline(2.8,color='r',ls='--');ax.set_title(tid);ax.set_xlabel('Time from current-monitor start (s)');ax.set_ylabel('|J1 current| (A)');ax.legend()
    figsave('failure_current_traces')
    fig,axes=plt.subplots(3,2,figsize=(12,12));image_sources=[]
    for axrow,(stid,ftid) in zip(axes,[('054','053'),('068','069'),('089','090')]):
        for ax,tid in zip(axrow,[stid,ftid]):
            a=next(a for a in attempts if a['trial_id']==tid and a['attempt_id']==1);p=Path(a['capture_path'])/'selected_mask_refined_overlay.png'
            ax.imshow(plt.imread(p));ax.axis('off');ax.set_title(f"{tid}/1: {'success' if a['attempt_success'] else 'failed'}, error={a['width_error_mm']:+.3f} mm");image_sources.append(str(p))
    figsave('representative_saved_recognition');dump('figure_image_sources.json',image_sources)
    write_report(summary,experiments,attempts,widths,comparisons,distribution,cumulative,reasons,bookrows,timings,corrections)
    status=subprocess.run(['python','-B',str(DATA/'script/retrieval_100test.py'),'--status'],cwd=ROOT,capture_output=True,text=True,check=True)
    (OUT/'status.txt').write_text(status.stdout)
    after=hashfiles(protected);assert before==after,'Original data changed during analysis'
    dump('verification.json',dict(original_files_unchanged=True,file_count=len(before),bytes=sum(v['size'] for v in before.values()),csv_journal_agreement=True,summary_recomputed_agreement=True,book_summary_recomputed_agreement=True,master_matches_registered_books=True,plan_20_books_5_each=True,pending=summary['pending'],duplicate_ids=False,width_recognition_checks=len(recognition_checks),hardware_imports_or_actions=False))
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    print(json.dumps({k:summary[k] for k in ['completed_experiments','success_count','total_attempts','total_retries']},ensure_ascii=False),flush=True)
    print('Same-book comparison:',json.dumps(comparisons,ensure_ascii=False),flush=True)

def write_report(s,ee,aa,widths,comparisons,dist,cum,reasons,bookrows,timings,corrections):
    text='# 100回実機書籍出庫実験の最終解析\n\n'
    text+=table(['論文掲載項目','値','分母・定義'],[
       ['対象書籍／実験数','20冊／100実験','各書籍5実験'],['最終成功／失敗','97／3','100実験'],['最終成功率','97.00%','97/100'],['初回成功率','95.00%','95/100'],['総試行／追加リトライ','111／11','初回100＋自動10＋事後手動1'],['リトライ実験／成功／失敗','5／2／3','リトライ実験中成功2/5＝40%'],['試行単位成功率','87.39%','97/111；手動成功97，記録上失敗14'],['実測絶対Y移動量 平均／最大','1.333／3.922 mm','全試行中105計測；位置決め精度ではない'],['幅MAE／RMSE',f"{widths[0]['mae_mm']:.3f}／{widths[0]['rmse_mm']:.3f} mm",'有効110推定；マスター登録幅基準'],['平均認識／追跡時間','10.653／4.917 s','各110試行'],['平均補正計算／補正移動時間','0.000809／0.436 s','110／105試行'],['平均試行時間','31.289 s','111試行；失敗途中終了を含む'],['平均実験全体時間',f"{s['mean_experiment_total_s']:.3f} s",'100実験；098のみ別実施2試行の合計']])
    text+='\n## 幅誤差が疑われた失敗例と同一書籍の成功例\n\n'
    text+='設定ファイルが参照する `master_json/master_20260216.json` の ISBN と `book_width` を照合した．登録幅は実験開始時の `experiment.json` と20冊すべて一致した．マスターに誤差そのものは保存されていないため，誤差＝保存済み推定幅−マスター登録幅として計算した．正は過大推定，負は過小推定である．これは登録幅に対する誤差であり，今回の再実測ではない．\n\n'
    text+=table(['失敗実験','書籍','登録幅 mm','失敗4試行 MAE mm','同一書籍成功 MAE mm','成功誤差範囲 mm'],[[c['trial_id'],c['title'],c['master_width_mm'],c['failed_mae_mm'],c['success_mae_mm'],f"{c['success_min_error_mm']:+.3f} ～ {c['success_max_error_mm']:+.3f}"] for c in comparisons])
    for c in comparisons:
        tid=c['trial_id'];ff=[a for a in aa if a['trial_id']==tid];ss=[a for a in aa if a['book_id']==c['isbn'] and a['attempt_success']==1]
        text+=f"\n### 実験{tid}：{c['title']}（ISBN {c['isbn']}）\n\n原記録の操作者コメント：{c['failure_note']}．\n\n"
        text+=table(['実験/試行','成否','推定幅 mm','誤差 mm','誤差 %','指令開口引数 mm','調整後roll °','最大|J1| A','Y要求 mm','Y実測 mm'],[[f"{a['trial_id']}/{a['attempt_id']}",'成功' if a['attempt_success'] else '失敗',a['estimated_book_width_mm'],a['width_error_mm'],a['width_error_percent'],a['commanded_gripper_opening_mm'],a['adjusted_roll_deg'],a['max_abs_j1_A'],a['commanded_delta_y_mm'],a['actual_delta_y_mm']] for a in ff+ss])
    text+='\n同一書籍比較図の成功点は各成功実験のサンプル番号であり，失敗側の第1～4試行と一対一の対応を意味しない．\n'
    text+='''\n069では第1試行が−1.057 mmと過小推定だったが，第3・第4試行は−0.060／−0.078 mmであり，同一書籍の成功誤差範囲内でも異常電流が継続した．090は−0.442，+0.092，+0.478，+0.605 mmと過小推定から過大推定へ変化し，第2試行の誤差は成功例の範囲内だった．053も−0.465 mmから+0.795 mmへ変わり，第2試行は成功例の範囲内だった．したがって「すべて過小推定だったため失敗した」とは説明できない．\n\n全書籍をまとめた比較では，成功97試行の幅MAEは0.755 mm，幅が得られた失敗13試行では0.408 mmだった．失敗側で全体として誤差が大きいという傾向は確認されない．書籍別の幅や配架条件が異なるため，全体比較と同一書籍比較を併記する必要がある．\n\n3失敗実験はいずれも右側挿入中にJ1の2.8 A閾値を超え，4試行で打ち切られた．操作者の「推定幅誤差の疑い」は仮説として保持し，解析上の確認済み原因は「挿入中のJ1電流閾値検知」とする．幅誤差の平均は同じ書籍の成功例より大きい場合があるが，傾き・目標位置・接触状態が統制された比較ではなく，因果関係は確定できない．\n\n代表図では053/1と054/1，068/1と069/1，089/1と090/1で対象の背表紙・周辺書籍の傾きや配置が異なることが確認できる．同一ISBNの成功比較でも同一配架状態を保証しない．爪と書籍の接触点，挿入中の同期TCP位置，実際の爪間隔，外力は保存されていないため，異常電流時の挿入距離や干渉対象は確認不能である．最大電流と初回閾値越えの時刻は `failure_details.csv`，全7関節の保存電流系列は `insertion_current_samples.csv` に記録した．3失敗実験の全12試行で対象把持段階に到達しておらず，把持位置・速度は未計測である．異常後の退避・ハンド閉鎖は対象把持の成功を意味しない．\n\n`commanded_gripper_opening_mm` は `open_until_width` へ渡した推定幅であり，実測爪間隔ではない．現行ハンド実装は `calib_width(w)=(w-b)/a` と機構変換を適用する．この引数から実際の開口量が同じだったとは断定しない．\n\n## 成功率とリトライ\n\n'''
    text+=table(['試行数','リトライ数','実験数','成功','失敗'],[[d[k] for k in ['attempt_count','retry_count','experiments','success','failure']] for d in dist])
    text+='\n'+table(['試行まで','累積成功','累積成功率 %'],[[c['up_to_attempt'],c['success_count'],100*c['success_count']/c['denominator']] for c in cum])
    text+='\n'+table(['直接理由','検知件数','実験数','追加リトライ','自動','事後手動','最終成功','最終失敗'],[[r[k] for k in ['reason','events','experiments','additional_retries','automatic_retries','posthoc_manual_retries','final_success','final_failure']] for r in reasons])
    text+='\n全リトライ実験の試行推移：\n\n'
    text+=table(['実験/試行','書籍','試行成否','理由・段階','最大|J1| A','推定幅 mm','登録幅 mm','roll °','Y要求 mm','Y実測 mm','最終実験成否'],[[f"{a['trial_id']}/{a['attempt_id']}",a['book_title'],'成功' if a['attempt_success']==1 else '失敗',a['direct_failure_reason'] or '完了',a['max_abs_j1_A'],a['estimated_book_width_mm'],a['master_width_mm'],a['adjusted_roll_deg'],a['commanded_delta_y_mm'],a['actual_delta_y_mm'],'成功' if a['experiment_success'] else '失敗'] for a in aa if a['retry_kind']])
    text+='\n再認識後の幅・傾き・補正要求・目標XYZの前試行との差とログ保存先は `retry_details.csv` に保存した．推定目標の変化は実際の書籍移動量ではない．\n'
    text+='\nリトライ実験は052，053，069，090，098である．052は自動リトライで成功し，098は事後の記録訂正で成功へ対応付けた．したがって95%から97%への2ポイント増加のすべてを自動リトライの効果とは記載しない．自動リトライで成功したのは1実験，事後手動対応付けは1実験である．J1検知13件のうち最終第4試行の3件は追加試行を伴わず，自動追加リトライは10回となる．\n\n'
    text+='98/1は `book width estimation failed: no_valid_slices` により出庫未実行で，元のY入力を訂正済みである．元099/1を98/2へ対応付け，現在の099は別の再実施結果である．旧認識ディレクトリの番号を独立実験として数えなかった．Depth異常は98/1の幅推定失敗と同一事象であり，別イベントへ重複計上しない．上流の異常発生源は確定しない．\n\n'
    text+='試行成否は最終試行の操作者判定と，途中試行の明示的中止理由から定義した．97成功＋電流中止13＋認識失敗1＝111試行である．`program_status` の成功と操作者の出庫成功は別項目として保持した．成功入力は独立した画像・力覚による全試行の物理検証ではない．\n\n## 幅・傾き・位置補正の統計\n\n'
    text+=table(['集団','有効n','Bias mm','MAE mm','RMSE mm','最大絶対誤差 mm','絶対誤差SD mm','過大','過小'],[[r[k] for k in ['population','n','bias_mm','mae_mm','rmse_mm','max_abs_error_mm','std_abs_error_mm','overestimate_count','underestimate_count']] for r in widths])
    text+='\n全試行では幅推定110／111件，98/1は欠損のままとした．幅誤差と電流検知・実験リトライ回数の集団比較は `width_relationships.csv` に示す．複数試行が同一書籍・実験に属し独立ではないため，有意差や因果効果は主張しない．傾きの真値がないため推定精度は算出しない．生rollには符号・角度表現の違いがあるので，`roll_statistics.csv` の生roll平均を物理的な平均傾斜と解釈せず，制御用調整後rollも併記した．\n\n'
    text+=table(['集団','要求算出','移動','微小省略','上限'],[[k,v['calculated'],v['moved'],v['skipped'],v['limit']] for k,v in s['correction_counts'].items() if k in ['all_attempts','first_attempts','final_attempts','successful_final_attempts','failed_final_attempts']])
    text+='\n符号付き／絶対要求量，TCP実移動量，要求−実移動量，画像誤差pxのn・平均・中央値・最小・最大・母標準偏差は `correction_statistics.csv` に示す．微小省略5件の実移動量は未計測であり0を代入しない．補正後の対象端と手先の残差は再測定されておらず，移動量や指令追従差を位置決め精度・誤差改善量とは記載しない．\n\n## 処理時間\n\n'
    text+=table(['集団','項目','n','平均 s','中央値 s','最小 s','最大 s','母SD s'],[[r[k] for k in ['population','metric','n','mean','median','min','max','std']] for r in timings if r['population'] in ['all_attempts','successful_final_attempts','first_success_experiments','all_experiments','automatic_retry_experiments','posthoc_manual_retry_experiment']])
    text+='''\n`recognition_time_s` は撮影関数呼出しから戻りまでで，カメラ起動・ウォームアップ・RGB-D取得・認識を含む．外部サービスの事前モデル初期化はこの計時区間外であり，区間内に発生する初回読み込みは除去されない．各モデルの起動時間は独立計測できない．98/1は例外により認識時間未記録である．\n\n`tracking_time_s` は追跡開始から停止完了までで，リーチング・開口と並行し，停止要求後のフレーム取得・保存も含み得る．`correction_calculation_time_s` はY補正計算区間である．`tracking_to_correction_time_s` は追跡開始から補正計算終了までであり，追跡時間と重複する．`correction_motion_time_s` は同期Y移動呼出し区間である．これらを単純に足して出庫時間としない．\n\n試行 `retrieval_total_time_s` は試行ログ開始から動作終了・失敗回復までで，リトライ試行では撮影姿勢復帰と再認識も含む．実験全体時間は初回試行開始から最終動作終了までで，途中の保存処理も含む．実験開始前の準備移動，終了後のY/N・理由入力・再配架確認は含まない．追加所要時間は実験全体−初回試行時間と定義し，追加の試行・復帰・保存待ちを含む観測時間である．リトライがなかった反実仮想との時間差ではない．\n\n98の45.379434949 sは別々に実施した11.661107256 sと33.718327693 sの合計であり，連続した自動リトライの壁時計時間ではない．両試行間の操作者操作・待機時間を含まない．自動リトライ群と別集計も保存した．\n\n## 書籍別結果\n\n'''
    text+=table(['番号','書籍','幅 mm','実験','初回成功','最終成功','成功率 %','試行','リトライ','幅MAE mm','平均|Y| mm','平均試行 s'],[[b['book_index'],b['title'],b['master_width_mm'],b['experiments'],b['first_success'],b['success'],100*b['success_rate'],b['attempts'],b['retries'],b['width_mae_mm'],b['mean_abs_y_mm'],b['mean_attempt_retrieval_s']] for b in bookrows])
    text+='''\n各項目の有効nは `book_statistics.csv` に示す．書籍ごと5実験の小標本であり，書籍幅・傾き・棚位置を独立に変化させた実験ではない．\n\n## 履歴・整合性・論文への利用\n\n001～100はすべて確定済み，20冊各5実験，Pendingなしである．CSVと各実験ジャーナルの全項目を照合し，実験番号・試行番号重複を検査した．全111試行のうち有効幅110件を保存認識JSONとも照合した．集計はCSVと個別JSONから再計算し，既存summaryと照合した．原本・認識画像・コード・設定のSHA-256とサイズの前後照合は `verification.json`，一覧は `input_manifest.json` に保存した．解析コードは実験／ハードウェアモジュールをimportせず，既存ロックへ共有ロックを取得して読み取りのみ実行した．\n\n001～060と061以降では補正上限時の条件が異なる．正式111試行には補正上限到達が0件なので，当該分岐が実際に動作した正式試行はない．ただし同一仕様で全実験を行ったと記載しない．バックアップの旧066は−11.14 mmの補正要求で中断し，未確定のまま保管されている．主集計から除外し `excluded_old_066_reference.json` に別保存した．\n\n元番号のまま098誤成功だけを訂正する比較は `comparison_original_numbers.csv/json` に保存した．これは旧099を独立に数え，新099を含めない歴史的な100実験・96成功・4失敗・110試行・10リトライ（96%）である．現在の正式100実験・97成功・3失敗と同一の100回ではない．\n\n論文の転記先と推奨値：\n\n- Abstract／Conclusion：20冊×5実験，97/100成功（97.00%），初回95/100（95.00%）．自動リトライ成功1件と事後手動対応付け1件を区別する．\n- Experimental Setup：`experimental_conditions.md` のカメラ，J1閾値，試行上限，Y補正条件，履歴を使用する．\n- Robotic Retrieval Evaluation：実験単位の操作者判定，95→97→97→97の累積成功数，総111試行，追加11回を使用する．\n- Robotic Retrieval Performance：本報告冒頭の時間・Y移動量・幅誤差と有効nを使用する．Y移動量は残差精度ではない．\n- `tab:robotic_retrieval_results`：冒頭表と `paper_metrics.csv` を使用する．単位，母集団，式，有効n，推奨丸め桁を保持する．\n\n全標準偏差は母標準偏差（ddof=0），欠損は除外，途中計算は丸めていない．CSV空欄・JSON nullは未計測を表す．図は `figures/` にPNG・PDF・SVGで保存した．代表図は保存済み認識画像であり，成功後の出庫写真ではない．TeX・正式実験データ・コード・設定は変更していない．\n\n再現：プロジェクトルートから `python -B analysis/manip_100test_final_analysis_20261209/analyze.py`．元データが更新された場合は同一結果にならないため，入力マニフェストと照合する．\n'''
    (OUT/'REPORT.md').write_text(text)
    (OUT/'experimental_conditions.md').write_text('''# 実験条件と根拠\n\n|条件|保存値／現行コード値|根拠|\n|---|---|---|\n|対象|20冊，各5回，100実験|experiment_plan.csv，experiment.json，マスターISBN照合|\n|認識用RGB-D|RealSense D435I，1280×720，6 fps，BGR8／Z16，ウォームアップ10フレーム，color整列・depthフィルタ|script/experiment_recognition.py，realsense_capture_metadata.json|\n|追跡用RGB-D|1280×720，15 fps|script/experiment_tracking.py TrackerConfig|\n|目標高さ|0.09 m|worker.py 認識関数呼出し|\n|挿入監視|J1絶対電流2.8 A，1回検知，20 msサンプリング設定，10 s timeout|各insert_diagnostics|\n|空把持|把持後位置3200～3800 inclusive|worker.py EMPTY_GRASP_POSITION_MIN/MAX，grasp判定|\n|ハンド停止検出|速度閾値20，位置閾値150；空把持範囲判定とは別|保存grasp_result|\n|最大試行|初回を含め4回，追加最大3回；電流・空把持・061以降補正上限で共通枠|worker.py MAX_CURRENT_INSERT_ATTEMPTS|\n|Y補正|abs要求≥10 mmで上限，abs要求<0.10 mmで移動省略，20 mm/s，30 mm/s²，Y到達差許容1.5 mm|worker.py 定数と補正処理|\n|換算距離|固定185 mm；書籍rollのcosで補正，カメラX→ロボットY符号，整列係数絶対値下限0.35|tracking.py TCP再投影／worker.py correction計算|\n|追跡|初期ORB照合，LK flow，アフィンRANSAC；対象250／背景850特徴点上限，対象inlier≥5，背景≥12，初期照合≥12|experiment_tracking.py|\n|背景予測|最大4フレーム；終了時新規3フレーム，edge refine半径18 px／最小contrast7|TrackerConfig|\n|再試行|既存退避後，ハンド状態確認・初回撮影TCPへ復帰，到達を検証して新RGB-D・SAM3・OCR・幅推定を再実行|retry_capture.py，worker.py，capture_provenance|\n|手動入力|最終Y/N，失敗理由，再配架／停止確認；途中自動リトライにY/Nなし|experiment_runtime.py collect_manual/confirm_restored|\n|成功定義|指定書籍を完全に書架外へ取り出し，所定位置まで保持できた場合に操作者がY|experiment_runtime.py:624|\n\n成功入力はprogram_statusで自動拒否される実装ではないため，098のような誤入力が可能だった．本解析では訂正済み正式記録を採用した．各定数は現行ソースと保存診断の整合を確認した値であり，保存されていない全時点の実行環境を復元したものではない．\n\n`script/experiment_history_20261209_211111_restart_061.json` は061から補正上限リトライを有効化したことを記録する．001～060は上限時停止，061～100は退避・復帰・新規認識で共通4試行枠を使う．正式データの上限到達は0件である．旧066はバックアップのみの参考例である．\n\n`script/experiment_history_20261209_222129_correction_098_099.json` と098の `record_correction.json` は元099/1→098/2の事後手動対応付けと欠番進捗修正を記録する．元入力・番号・保存パスはそこに保持されている．今回新099は確定済みであり，全100実験が完了した．worker・arm・認識wrapper・追跡・retry_captureは061再開履歴のSHA-256と一致し，runtime・managerは後続の098/099訂正履歴と一致した．詳細は `source_history_checks.csv` を参照する．\n\n認識方法やハンド実装の全依存ファイルが実験時点でスナップショット化されているとは限らない．ソースコードの現在値と保存診断，履歴の明示的変更を区別した．安全条件・認識・動作コードの変更や実機検証は今回行っていない．\n''')

if __name__=='__main__': main()
