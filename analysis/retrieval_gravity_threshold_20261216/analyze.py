"""Saved-artifact-only analysis. Never imports robot/camera/experiment modules.
Run: MPLCONFIGDIR=/tmp/gravity-mpl .pro_hand_book_fixed/bin/python -B analysis/retrieval_gravity_threshold_20261216/analyze.py
Outputs are restricted to this script's directory. Missing evidence stays null.
"""
from pathlib import Path
import csv, json, math, hashlib, statistics, collections, io, tarfile, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

O=Path(__file__).resolve().parent; R=O.parents[1]; T=R/'captures/thesis'
inputs={}; exclusions=[]; duplicates=[]; conflicts=[]
def raw(p):
    p=Path(p); b=p.read_bytes(); inputs[str(p.relative_to(R))]=hashlib.sha256(b).hexdigest(); return b
def read(p): return json.loads(raw(p))
def optional(p): return read(p) if p.is_file() else {}
def rows_csv(p): return list(csv.DictReader(io.StringIO(raw(p).decode('utf-8-sig'))))
def dump(name,data): (O/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def outcsv(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def num(v):
    try: return float(v) if math.isfinite(float(v)) else None
    except (ValueError,TypeError): return None
def boolean(v):
    if v in (True,1,'1','true','True'): return 1
    if v in (False,0,'0','false','False'): return 0
    return None
def wrap(x): return (x+180)%360-180
def degpose(p): return math.degrees(p[3]) if isinstance(p,list) and len(p)>=6 else None
def current_csv(p):
    lines=raw(p).decode().splitlines(); d=dict(zip(next(csv.reader([lines[0]])),next(csv.reader([lines[1]]))))
    return num(d.get('max_j1_current_abs'))
def artifact_dir(gp,a):
    ar=a['row']; candidates=[gp.parent/str(ar.get('attempt_id',ar.get('attempt',1)))]
    candidates += [Path(ar[k]) for k in ['original_capture_path','capture_path'] if ar.get(k)]
    return next((p for p in candidates if (p/'after_init_rgb.png').is_file()),candidates[0])
def first_file(directory,names):
    return next((directory/n for n in names if (directory/n).is_file()),None)
def metrics(rs):
    d={'attempt_n':len(rs),'experiment_n':len(set(r['experiment_uid'] for r in rs)),'angle_n':sum(r['book_tilt_deg'] is not None for r in rs),'book_n':len(set(r['book_id'] for r in rs))}
    for k in ['first_success','retried','current_exceeded','empty_grasp','correction_limit','final_success']:
        vs=[r[k] for r in rs if r.get(k) is not None];d[k+'_n']=len(vs);d[k+'_count']=sum(vs);d[k+'_rate']=sum(vs)/len(vs) if vs else None
    vs=[r['j1_peak_A'] for r in rs if r.get('j1_peak_A') is not None]
    d.update(j1_n=len(vs),j1_mean_A=statistics.mean(vs) if vs else None,j1_median_A=statistics.median(vs) if vs else None,j1_max_A=max(vs) if vs else None)
    return d

# A trial UUID/time identifies execution, not its reuse of an experiment number.
paths=[]
for root in T.glob('manip_100test*'):
    for p in root.rglob('result.json'):
        if 'source_snapshot' in p.parts: continue
        d=read(p)
        if isinstance(d,dict) and isinstance(d.get('attempts'),list) and d.get('timestamp'):paths.append((p,d))
paths.sort(key=lambda x:('backups' in str(x[0]),len(x[0].parts),'original_trials' not in x[0].parts,str(x[0])))
seen={}; selected=[]
for p,d in paths:
    key=(d['timestamp'],d['trial_id'])
    if key in seen:
        oldp,old=seen[key];duplicates.append(dict(kind='journal',retained=str(oldp.relative_to(R)),duplicate=str(p.relative_to(R)),key=str(key)))
        if d.get('result')!=old.get('result'):conflicts.append(dict(retained=str(oldp.relative_to(R)),duplicate=str(p.relative_to(R)),reason='different result metadata; active journal takes precedence'))
    else: seen[key]=(p,d);selected.append((p,d))

rows=[]; journal_rows={}; cohort_roots={}
for p,g in selected:
    active='backups' not in str(p)
    if active: cohort=p.relative_to(T).parts[0]
    else:
        # Unique pre-reset executions retain their own archive cohort.
        parts=p.parts
        ix=next((i for i,x in enumerate(parts) if x=='backups' or x.endswith('_backups')),None)
        cohort='archive_'+parts[ix+1] if ix is not None else 'archive_unknown'
    expp=next((parent/'experiment.json' for parent in p.parents if (parent/'experiment.json').is_file()),None)
    exp=read(expp) if expp else {}; master={str(b.get('ISBN_number')):b for b in exp.get('books',[])}
    result=g.get('result') or {}; count=len(g['attempts']); final=boolean(result.get('manual_success'))
    uid=g['timestamp']+'|'+g['trial_id']; extracted=[]
    for a in g['attempts']:
        ar=a['row']; dt=a.get('details') or {}; n=int(ar.get('attempt_id',ar.get('attempt',1)));cap=artifact_dir(p,a)
        recp=first_file(cap,['offline_recognition_result.json','sam3_refined_sam2_width_result.json','result.json']); rec=read(recp) if recp else {}
        rawangle=num(ar.get('estimated_book_roll_deg'))
        if rawangle is None and num(rec.get('roll_rad')) is not None:rawangle=math.degrees(rec['roll_rad'])
        reach=num(dt.get('tcp_reaching_target',{}).get('adjusted_roll_deg'))
        if reach is None:reach=num(a.get('correction',{}).get('reaching_adjusted_roll_deg'))
        tilt=rawangle%180-90 if rawangle is not None else (-reach if reach is not None else None)
        width=num(ar.get('estimated_book_width_mm',rec.get('pred_book_width_mm')))
        measured=num(master.get(str(g['book_id']),{}).get('book_width'))
        op=optional(cap/'gripper_opening.json') or dt.get('gripper_opening',{}).get('evidence',{})
        gr=dt.get('gripper_opening') or {}
        ins=dt.get('insert_diagnostics') or {}; ir=dt.get('insert_result') or {}; samples=ins.get('joint_samples') or []
        peak=max((abs(s['currents_A'][0]) for s in samples if s.get('currents_A')),default=None)
        peaksource='insert_diagnostics.joint_samples' if peak is not None else ''
        if peak is None:peak=num(ir.get('max_j1_current_abs'));peaksource='insert_result.max_j1_current_abs' if peak is not None else ''
        if peak is None:
            logs=sorted(cap.glob('j1_current_log_*.csv'))
            if logs:peak=current_csv(logs[0]);peaksource=str(logs[0].relative_to(R))
        pose=dt.get('tcp_reaching_diagnostics',{}); actual=pose.get('actual_tcp_pose_after_motion'); before=pose.get('approach_pose_before_motion'); cmd=pose.get('commanded_tcp_pose')
        status=ar.get('program_status'); threshold=boolean(ar.get('current_threshold_detected'))
        # Logged defaults on attempts that never inserted are NOT observed negatives.
        if peak is None and not ir and status not in ('current_threshold','success'):threshold=None
        if peak is not None and threshold is None: threshold=int(peak>2.8)
        empty=boolean(ar.get('empty_grasp_detected'))
        if not dt.get('grasp_result') and status not in ('empty_grasp','success'):empty=None
        height=num(dt.get('requested_target_height_m',rec.get('target_longitudinal',{}).get('target_height_m')))
        r=dict(cohort=cohort,condition=('75mm' if height==.075 else '90mm' if height==.09 else 'height_unrecorded'),experiment_uid=uid,trial_id=g['trial_id'],attempt=n,timestamp=ar.get('timestamp'),book_id=g['book_id'],book_title=g['book_title'],master_width_mm=measured,master_width_source=str(expp.relative_to(R)) if expp else None,estimated_width_mm=width,width_error_mm=width-measured if width is not None and measured is not None else None,target_height_m=height,raw_pca_roll_deg=rawangle,book_tilt_deg=tilt,angle_source='raw_PCA_mod180_minus90' if rawangle is not None else 'negative_saved_reaching_roll' if reach is not None else None,reaching_roll_deg=reach,tcp_roll_deg=degpose(actual),tcp_pitch_deg=math.degrees(actual[4]) if actual else None,tcp_yaw_deg=math.degrees(actual[5]) if actual else None,tcp_roll_before_deg=degpose(before),tcp_roll_command_deg=degpose(cmd),actual_roll_delta_deg=wrap(degpose(actual)-degpose(before)) if actual and before else None,gravity=boolean(op.get('gravity',gr.get('gravity'))),gravity_evidence='opening_record' if op or 'gravity' in gr else None,opening_pre_counts=op.get('position_before_command'),opening_goal_counts=op.get('target_position'),opening_final_counts=op.get('final_position'),opening_requested_mm=op.get('requested_width_mm',gr.get('requested_width_mm')),y_correction_mm=num(ar.get('commanded_delta_y_mm')),j1_peak_A=peak,j1_peak_source=peaksource,current_exceeded=threshold,current_peak_over_2p8=int(peak>2.8) if peak is not None else None,empty_grasp=empty,correction_limit=int(status=='correction_limit_exceeded') if status else None,is_retry=int(n>1),retried=int(count>1) if g.get('phase')=='recorded' or count>1 else None,retry_reason=dt.get('retry_capture_return',{}).get('retry_reason'),failure_reason=ar.get('failure_reason'),attempt_status=status,attempt_success=int(status=='success') if status else None,final_success=final,first_success=int(count==1 and final==1) if final is not None else None,task_attempt_count=count,task_phase=g.get('phase'),source_journal=str(p.relative_to(R)),capture_dir=str(cap.relative_to(R)) if cap.is_relative_to(R) else str(cap),rgb_path=str((cap/'after_init_rgb.png').relative_to(R)) if (cap/'after_init_rgb.png').is_file() else None,physical_measured_jaw_gap_mm=None)
        correction_status=ar.get('correction_status')
        limit_evidence=bool(re.search(r'exceeds\s+10(?:\.0)?\s*mm\s+limit',str(ar.get('failure_reason')),re.I)) or status in ('correction_limit','correction_limit_exceeded')
        r['correction_limit']=1 if limit_evidence else 0 if correction_status in ('completed','skipped_below_threshold') else None
        r['retry_reason_for_next_attempt']=status if n<count else None
        rows.append(r);extracted.append(r)
    journal_rows[uid]=extracted

# ROC artificial-mask experiments: final dataset and historical CSV snapshots.
rocpaths=list((T/'ROC').glob('ret*/results/trials*'))
rocpaths=[p for p in rocpaths if p.is_file()]
rocpaths.sort(key=lambda p:(p!=T/'ROC/ret/results/trials.csv',len(p.parts),str(p)))
rocseen={}; roccsvsha={}
for p in rocpaths:
    rr=rows_csv(p);roccsvsha[hashlib.sha256(raw(p)).hexdigest()]=str(p.relative_to(R))
    for ar in rr:
        tid=ar.get('trial_id');timestamp=ar.get('timestamp');key=(tid,timestamp)
        if key in rocseen:
            duplicates.append(dict(kind='ROC_csv_row',retained=rocseen[key],duplicate=str(p.relative_to(R)),key=str(key)));continue
        rocseen[key]=str(p.relative_to(R));cap=p.parents[1]/'captures'/tid
        meta=optional(cap/'trial_metadata.json')
        metadata_join='exact_timestamp'
        if meta.get('timestamp')!=timestamp:
            if not timestamp and p==T/'ROC/ret/results/trials.csv' and meta.get('trial_id')==tid:
                metadata_join='current_final_csv_blank_timestamp_join_by_unique_trial_id'
            else:meta={};metadata_join='unmatched'
        if meta.get('dry_run') is True:
            exclusions.append(dict(path=str(p.relative_to(R)),trial_id=tid,timestamp=timestamp,reason='dry_run'));continue
        gp=json.loads(ar.get('calculated_grasp_position') or '{}') or meta.get('calculated_grasp_position') or {};pd=meta.get('position_diagnostics',{});rec=optional(cap/'downstream_result.json') if meta else {}
        if not pd and meta:pd=optional(cap/'position_diagnostics.json')
        rawangle=num(pd.get('estimated_orientation',{}).get('pca_roll_deg'))
        if rawangle is None and num(rec.get('roll_rad')) is not None:rawangle=math.degrees(rec['roll_rad'])
        reach=num(pd.get('adjusted_grasp_roll_deg',gp.get('roll_deg')));tilt=rawangle%180-90 if rawangle is not None else -reach if reach is not None else None
        final=boolean(ar.get('success'));live=meta.get('robot_motion_executed',meta.get('robot_motion_confirmed'));shot=Path(meta.get('recognition_shot_dir','/nonexistent'))
        peak=None;peaksource=None
        logs=sorted(shot.glob('j1_current_log_*.csv')) if shot.is_dir() else []
        if logs:peak=current_csv(logs[0]);peaksource=str(logs[0].relative_to(R))
        threshold=boolean(meta.get('collision_detected')) if meta.get('collision_type') in (None,'j1_current_threshold') else None
        if peak is not None and threshold is None:threshold=int(peak>2.8)
        pose=pd.get('actual_tcp_pose_after_motion');before=pd.get('approach_pose_before_motion');cmd=pd.get('commanded_tcp_pose')
        width=num(gp.get('book_width_mm')); uid='ROC|'+str(timestamp)+'|'+tid
        current=p==T/'ROC/ret/results/trials.csv';cohort='ROC75_no_correction_final' if current else 'ROC_archive_'+str(timestamp)[:10]
        r=dict(cohort=cohort,condition='ROC_artificial_mask_no_correction' if current else 'ROC_archived_condition_unverified',experiment_uid=uid,trial_id=tid,attempt=1,timestamp=timestamp,book_id=ar.get('book_id'),book_title=None,master_width_mm=None,master_width_source=None,estimated_width_mm=width,width_error_mm=None,target_height_m=num(rec.get('target_longitudinal',{}).get('target_height_m')),raw_pca_roll_deg=rawangle,book_tilt_deg=tilt,angle_source='raw_PCA_mod180_minus90' if rawangle is not None else 'negative_saved_reaching_roll' if reach is not None else None,reaching_roll_deg=reach,tcp_roll_deg=degpose(pose),tcp_pitch_deg=math.degrees(pose[4]) if pose else None,tcp_yaw_deg=math.degrees(pose[5]) if pose else None,tcp_roll_before_deg=degpose(before),tcp_roll_command_deg=degpose(cmd),actual_roll_delta_deg=wrap(degpose(pose)-degpose(before)) if pose and before else None,gravity=None,gravity_evidence='source call False; per-attempt value not saved',opening_pre_counts=None,opening_goal_counts=None,opening_final_counts=None,opening_requested_mm=width,y_correction_mm=None,j1_peak_A=peak,j1_peak_source=peaksource,current_exceeded=threshold,current_peak_over_2p8=int(peak>2.8) if peak is not None else None,empty_grasp=None,correction_limit=None,is_retry=0,retried=0 if current else None,retry_reason=None,failure_reason=meta.get('collision_type'),attempt_status='success' if final==1 else 'failure' if final==0 else None,attempt_success=final,final_success=final,first_success=final,task_attempt_count=1,task_phase='recorded',source_journal=str(p.relative_to(R)),capture_dir=str(cap.relative_to(R)),rgb_path=str((cap/'input_rgb.png').relative_to(R)) if meta and (cap/'input_rgb.png').is_file() else None,physical_measured_jaw_gap_mm=None,roc_actual_iou=num(ar.get('actual_iou')),roc_error_type=ar.get('error_type'),roc_live_motion_recorded=live,roc_collision_current_A=num(meta.get('collision_current_a')))
        r.update(metadata_join=metadata_join,execution_timestamp=meta.get('timestamp'),roc_gt_book_tilt_deg=(num(pd.get('gt_reference',{}).get('estimated_orientation',{}).get('pca_roll_deg'))%180-90) if num(pd.get('gt_reference',{}).get('estimated_orientation',{}).get('pca_roll_deg')) is not None else None)
        rows.append(r)

# Inspect archive CSV members without extracting or importing archived code.
archive_checks=[]
for p in (T/'ROC').glob('ret*.tar.gz'):
    with tarfile.open(p,'r:gz') as tf:
        members=[m for m in tf.getmembers() if m.name.endswith('/results/trials.csv')]
        for m in members:
            b=tf.extractfile(m).read();h=hashlib.sha256(b).hexdigest()
            archive_checks.append(dict(archive=str(p.relative_to(R)),member=m.name,csv_sha256=h,matching_extracted_csv=roccsvsha.get(h),duplicate=h in roccsvsha))
            assert h in roccsvsha, 'Unseen archive CSV requires separate extraction'

rows.sort(key=lambda r:(r['cohort'],r['experiment_uid'],r['attempt']))
outcsv('all_attempts.csv',rows);outcsv('deduplication.csv',duplicates);dump('deduplication_conflicts.json',conflicts);dump('exclusions.json',exclusions);dump('archive_checks.json',archive_checks)
cohorts=sorted(set(r['cohort'] for r in rows));first=[r for r in rows if r['attempt']==1]
summary=[dict(cohort=c,**metrics([r for r in first if r['cohort']==c]),all_attempt_n=sum(r['cohort']==c for r in rows)) for c in cohorts]
outcsv('cohort_summary.csv',summary)
edges=[-math.inf,-20,-15,-10,-5,0,5,10,15,20,math.inf]
labels=['<-20','[-20,-15)','[-15,-10)','[-10,-5)','[-5,0)','[0,5)','[5,10)','[10,15)','[15,20)','>=20']
angle=[]
for c in cohorts:
    for label,lo,hi in zip(labels,edges,edges[1:]):
        for mode in ['first_attempt','all_attempts_descriptive']:
            rs=[r for r in (first if mode=='first_attempt' else rows) if r['cohort']==c and r['book_tilt_deg'] is not None and lo<=r['book_tilt_deg']<hi]
            m=metrics(rs)
            if mode!='first_attempt':
                # Task outcomes appear only once per bin, regardless of retry count.
                unique=list({r['experiment_uid']:r for r in rs}.values());u=metrics(unique)
                for k in ['first_success','retried','final_success']:
                    for suf in ['_n','_count','_rate']:m[k+suf]=u[k+suf]
            angle.append(dict(cohort=c,analysis=mode,bin=label,**m))
outcsv('angle_statistics.csv',angle)
th=[]
for c in cohorts:
    rs=[r for r in first if r['cohort']==c and r['book_tilt_deg'] is not None]
    for cut in range(-1,-31,-1):
        for group in ['apply','not_apply']:
            ss=[r for r in rs if (r['book_tilt_deg']<=cut)==(group=='apply')]
            errors=[r['width_error_mm'] for r in ss if r['width_error_mm'] is not None]
            th.append(dict(cohort=c,threshold_deg=cut,group=group,rule='book_tilt_deg <= threshold_deg',**metrics(ss),width_error_n=len(errors),width_error_mean_mm=statistics.mean(errors) if errors else None,book_ids=';'.join(sorted(set(str(r['book_id']) for r in ss))),book_counts=json.dumps(dict(collections.Counter(str(r['book_id']) for r in ss)),ensure_ascii=False)))
outcsv('threshold_comparison.csv',th)
bookstats=[]
for c in cohorts:
    for bid in sorted(set(str(r['book_id']) for r in first if r['cohort']==c)):
        for side in ['left','nonleft']:
            rs=[r for r in first if r['cohort']==c and str(r['book_id'])==bid and r['book_tilt_deg'] is not None and (r['book_tilt_deg']<0)==(side=='left')]
            bookstats.append(dict(cohort=c,book_id=bid,side=side,**metrics(rs)))
outcsv('book_stratified_statistics.csv',bookstats)

plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25})
main=['manip_100test','manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216','ROC75_no_correction_final']
titles=['90 mm final (first attempts)','75 mm discontinued formal (first attempts)','75 mm pilot restart (first attempts)','ROC artificial masks, no Y correction']
def save(fig,name):
    fig.tight_layout();fig.savefig(O/'graphs'/f'{name}.png',dpi=170);fig.savefig(O/'graphs'/f'{name}.pdf');plt.close(fig)
def panels():return plt.subplots(2,2,figsize=(13,9))
fig,axs=panels()
for ax,c,title in zip(axs.flat,main,titles):
    for s,col,label in [(1,'#0072B2','First success'),(0,'#D55E00','First non-success')]:
        ss=[r for r in first if r['cohort']==c and r['first_success']==s and r['book_tilt_deg'] is not None and r['j1_peak_A'] is not None]
        ax.scatter([r['book_tilt_deg'] for r in ss],[r['j1_peak_A'] for r in ss],c=col,label=label,s=30,alpha=.75)
    ax.axhline(2.8,c='red',ls='--',label='2.8 A');ax.axvline(0,c='gray',lw=.7);ax.set(title=title,xlabel='Book tilt (deg; left negative)',ylabel='Insertion max |J1| (A)');ax.legend(fontsize=8)
save(fig,'angle_vs_j1')
for field,name in [('current_exceeded','current_exceedance_by_angle'),('retried','retry_by_angle')]:
    fig,axs=panels()
    for ax,c,title in zip(axs.flat,main,titles):
        ss=[r for r in angle if r['cohort']==c and r['analysis']=='first_attempt']; yy=[r[field+'_rate'] if r[field+'_rate'] is not None else np.nan for r in ss]
        ax.bar(range(10),yy,color='#0072B2');ax.set_xticks(range(10),labels,rotation=55,ha='right');ax.set_ylim(0,1.17);ax.set(title=title,ylabel=field+' rate')
        for i,r in enumerate(ss):ax.text(i,yy[i]+.02 if math.isfinite(yy[i]) else .03,str(r[field+'_n']),ha='center',fontsize=8)
    save(fig,name)
fig,axs=panels()
for ax,c,title in zip(axs.flat,main,titles):
    for s,col,label in [(1,'#0072B2','First success'),(0,'#D55E00','First non-success')]:
        aa=[r['book_tilt_deg'] for r in first if r['cohort']==c and r['first_success']==s and r['book_tilt_deg'] is not None]
        ax.hist(aa,bins=np.arange(-45,46,5),alpha=.6,color=col,label=label)
    ax.set(title=title,xlabel='Book tilt (deg)',ylabel='Experiments');ax.legend()
save(fig,'angle_histogram_first_outcome')
fig,axs=panels()
for ax,c,title in zip(axs.flat,main,titles):
    for s,col,label in [(1,'#0072B2','Final success'),(0,'#D55E00','Final failure')]:
        aa=[r['book_tilt_deg'] for r in first if r['cohort']==c and r['final_success']==s and r['book_tilt_deg'] is not None]
        ax.hist(aa,bins=np.arange(-45,46,5),alpha=.6,color=col,label=label)
    ax.set(title=title,xlabel='Initial book tilt (deg)',ylabel='Experiments');ax.legend()
save(fig,'angle_histogram_final_outcome')
fig,axs=panels()
for ax,c,title in zip(axs.flat,main,titles):
    ss=sorted([r for r in th if r['cohort']==c and r['group']=='apply'],key=lambda r:r['threshold_deg']);x=[r['threshold_deg'] for r in ss];ns=[r['experiment_n'] for r in ss];ok=[r['first_success_count'] for r in ss]
    ax.stackplot(x,ok,[n-o for n,o in zip(ns,ok)],labels=['Past first success','Other/unknown'],colors=['#0072B2','#999999'],alpha=.7)
    ax.plot(x,[r['current_exceeded_count'] for r in ss],c='#D55E00',label='Past current exceedance');ax.set(title=title,xlabel='Apply if book tilt <= threshold (deg)',ylabel='Experiments');ax.legend(fontsize=8)
save(fig,'threshold_coverage')

# Image comparisons selected by recorded angle/outcome, not resized geometry measurements.
chosen=[]
for c,ids in [('manip_100test',['045','053','068','069','078','090','099']),('manip_100test_75mm_formal_20261216',['005','010','014','015']),('manip_100test_75mm_pilot_v2_restart_20261216',['001','004'])]:
    for r in first:
        if r['cohort']==c and r['trial_id'] in ids and r['rgb_path']:
            chosen.append(r)
def contact(rs,name,crop=False):
    w,h=(360 if crop else 640),410;canvas=Image.new('RGB',(w*2,h*math.ceil(len(rs)/2)), 'white');draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(rs):
        p=R/r['rgb_path'];b=raw(p);im=Image.open(io.BytesIO(b)).convert('RGB').transpose(Image.Transpose.ROTATE_180)
        mp=p.parent/'selected_mask_refined.png'
        if mp.is_file():
            mask=np.asarray(Image.open(io.BytesIO(raw(mp))).convert('L').transpose(Image.Transpose.ROTATE_180))>0;yy,xx=np.where(mask)
            if len(xx):
                box=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()));ImageDraw.Draw(im).rectangle(box,outline='lime' if r['first_success']==1 else 'red',width=3)
                if crop:im=im.crop((max(0,box[0]-150),0,min(im.width,box[2]+150),im.height))
        im.thumbnail((w,360));x=(i%2)*w;y=(i//2)*h
        alias={'manip_100test':'90mm','manip_100test_75mm_formal_20261216':'75mm formal','manip_100test_75mm_pilot_v2_restart_20261216':'75mm pilot restart'}.get(r['cohort'],r['cohort'])
        canvas.paste(im,(x+(w-im.width)//2,y+48));draw.text((x+6,y+3),f"{alias} {r['trial_id']}-A1  | RGB rotated 180",fill='black')
        draw.text((x+6,y+20),f"tilt={r['book_tilt_deg']:.2f}  J1={r['j1_peak_A']:.3f} A  success={r['first_success']}",fill='black')
    canvas.save(O/'images'/name)
if chosen:
    contact(chosen,'left_success_failure_rgb.png')
    contact([r for r in chosen if r['cohort']=='manip_100test'],'90mm_left_comparison.png',True)
    contact([r for r in chosen if r['cohort']!='manip_100test'],'75mm_left_comparison.png',True)
outcsv('image_sources.csv',[{k:r[k] for k in ['cohort','trial_id','attempt','book_tilt_deg','j1_peak_A','first_success','rgb_path']} for r in chosen])

# Supplementary plots keep all archived/pilot cohorts separate.
fig,axs=plt.subplots(math.ceil(len(cohorts)/4),4,figsize=(19,4*math.ceil(len(cohorts)/4)))
for ax,c in zip(axs.flat,cohorts):
    rr=[r for r in first if r['cohort']==c and r['book_tilt_deg'] is not None and r['j1_peak_A'] is not None]
    ax.scatter([r['book_tilt_deg'] for r in rr],[r['j1_peak_A'] for r in rr],c=['#0072B2' if r['first_success']==1 else '#D55E00' for r in rr],s=18)
    ax.axhline(2.8,c='red',ls='--');ax.set_title(c.replace('manip_100test','M').replace('archive_','arch_'),fontsize=7);ax.set_xlabel('Book tilt (deg)');ax.set_ylabel('Max |J1| (A)')
for ax in list(axs.flat)[len(cohorts):]:ax.axis('off')
save(fig,'all_cohorts_angle_vs_j1')

# 800-count displacement translated through the saved model only (NOT measured jaw gaps).
sensitivity=[]
for r in rows:
    p=R/r['capture_dir']/'gripper_opening.json'
    if not p.is_file():continue
    op=read(p);c=op.get('configuration',{});goal=op.get('target_position');start=op.get('position_before_command')
    if not c or goal is None or start is None:continue
    def inv(p):return c['calib_a']*(80*(math.sin((p-start-c['backlash'])/(c['gear_ratio']*c['rad_to_step']))+c['theta_zero'])-20)+c['calib_b']
    hypothetical=max(c['close'],min(goal-c['backlash'],c['full_open']))
    sensitivity.append(dict(cohort=r['cohort'],trial_id=r['trial_id'],attempt=r['attempt'],actual_goal_counts=goal,hypothetical_gravity_true_goal_counts=hypothetical,goal_difference_counts=goal-hypothetical,model_width_difference_mm=inv(goal)-inv(hypothetical),physical_measured_difference_mm=None))
outcsv('backlash_model_sensitivity.csv',sensitivity)

# Diagnostics and source provenance; all read inputs are checked again at end.
checks=dict(unique_attempt_keys=len({(r['experiment_uid'],r['attempt']) for r in rows})==len(rows),rows=len(rows),experiments=len(first),journal_candidates=len(paths),unique_journals=len(selected),duplicate_records=len(duplicates),result_conflicts=len(conflicts),cohorts=summary)
checks['angle_vs_reaching_disagreements']=[{k:r[k] for k in ['cohort','trial_id','attempt','book_tilt_deg','reaching_roll_deg']} for r in rows if r['book_tilt_deg'] is not None and r['reaching_roll_deg'] is not None and abs(r['book_tilt_deg']+r['reaching_roll_deg'])>.001]
checks['current_flag_peak_disagreements']=[{k:r[k] for k in ['cohort','trial_id','attempt','current_exceeded','j1_peak_A']} for r in rows if r['current_exceeded'] is not None and r['current_peak_over_2p8'] is not None and r['current_exceeded']!=r['current_peak_over_2p8']]
for name in ['Dynamixel_win_pro_hand_book/HandBook_Retrieval.py','Dynamixel_win_pro_hand_book/HandBook_Retrieval_ver2.py','Dynamixel_win_pro_hand_book/HandBook_Retrieval_calibration.py','Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml','Retrieval_angle.py','Retrieval_by_Detection.py','Retrieval_integration_ROC.py','Retrieval_integration_from_capture_roop.py','xarm7/control/xarm7.py','captures/thesis/manip_100test/script/formal75/experiment_opening.py','captures/thesis/manip_100test/script/formal75/experiment_hand.py','captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py','analysis/retrieval_opening_diagnosis_20261216/REPORT.md']:
    raw(R/name)
frozen=read(T/'manip_100test_75mm_formal_20261216/experiment_conditions.json')['conditions']
frozen_checks={}
for name,h in frozen['source_sha256'].items():
    frozen_checks[name]=hashlib.sha256(raw(R/name)).hexdigest()==h
dump('frozen_source_validation.json',frozen_checks)
checks['frozen_source_matches']=sum(frozen_checks.values());checks['frozen_source_total']=len(frozen_checks)
checks['inputs_unchanged']=all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in inputs.items())
assert checks['unique_attempt_keys'] and checks['inputs_unchanged']
dump('input_hashes.json',inputs);dump('verification.json',checks)
print(json.dumps({k:v for k,v in checks.items() if k!='cohorts'},ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
