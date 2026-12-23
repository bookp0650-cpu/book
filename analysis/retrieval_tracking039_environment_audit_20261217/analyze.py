#!/usr/bin/env python3
"""Saved-data audit only. No robot/RealSense/service imports; writes beside this script.
Run: .pro_hand_book_fixed/bin/python -B analysis/retrieval_tracking039_environment_audit_20261217/analyze.py
Raw camera coordinates, no brightness adjustment in comparison images.
mtime intervals are SAVE intervals, never sensor inter-frame timestamps.
"""
import ast, csv, hashlib, json, os, sys, types
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452'
CODE = ROOT/'captures/thesis/manip_100test/script/formal75'
OLD = ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot'
cv2.setNumThreads(1)  # offline analysis only, never a setting in the live process

def read(p): return json.loads(p.read_text()) if p.exists() else {}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def write(name, obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def csvwrite(name, rows):
    if not rows:return
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def ts(v): return datetime.fromisoformat(v).timestamp() if v else None
def image_stats(p):
    bgr=cv2.imread(str(p));g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    return dict(mean_gray=float(g.mean()),median_gray=float(np.median(g)),
                gray_std=float(g.std()),laplacian_variance=float(cv2.Laplacian(g,cv2.CV_64F).var()),
                normalized_laplacian_variance=float(cv2.Laplacian(g.astype(np.float64)/max(g.std(),1),cv2.CV_64F).var()),
                dark_fraction=float((g<16).mean()),width=g.shape[1],height=g.shape[0])

def scan_current():
    attempts=list(csv.DictReader((RUN/'attempts.csv').open()))
    frames=[]; summaries=[]; journals={}
    for p in (RUN/'trials').glob('*/result.json'):
        d=read(p); journals[d['trial_id']]=d
    for a in attempts:
        p=Path(a['original_capture_path']); tr=p/'tracking'; s=read(tr/'tracking_summary.json')
        ident=f"{a['trial_id']}_A{a['attempt_id']}"
        fs=sorted((tr/'raw').glob('*_rgb.png')); start=fs[0].stat().st_mtime if fs else None
        rows=[]
        for f in fs:
            key=f.name.removesuffix('_rgb.png');meta=read(f.with_name(key+'.json'))
            with np.load(f.with_name(key+'.npz'),allow_pickle=False) as z:
                nt=len(z['target_points_xy']);nb=len(z['background_points_xy'])
            row=dict(attempt=ident,trial_id=a['trial_id'],attempt_id=a['attempt_id'],frame=key,
                     file=str(f),sha256=sha(f),save_mtime=f.stat().st_mtime,
                     save_elapsed_s=f.stat().st_mtime-start,**image_stats(f),
                     status=meta.get('status'),target_points=nt,background_points=nb,
                     target_inliers=meta.get('target_inliers'),background_inliers=meta.get('background_inliers'),
                     sensor_capture_timestamp=None,sensor_frame_interval_s=None)
            rows.append(row);frames.append(row)
        detail=read(p/'attempt_result.json').get('details',{})
        stage=next((x.get('at') for x in detail.get('execution_stages',[]) if x['stage']=='reaching'),None)
        cap=read(p/'realsense_capture_metadata.json');recogn=read(p/'recognition_capture.json')
        r=dict(attempt=ident,trial_id=a['trial_id'],attempt_id=a['attempt_id'],book=a['book_title'],
               program_status=a['program_status'],trial_result=json.dumps(journals[a['trial_id']].get('result'),ensure_ascii=False),
               raw_pca_roll_deg=a['estimated_book_roll_deg'],reaching_roll_deg=detail.get('tcp_reaching_target',{}).get('adjusted_roll_deg'),
               target_pose_mm_rad=json.dumps(detail.get('tcp_reaching_diagnostics',{}).get('commanded_tcp_pose')),
               tracking_status=s.get('status'),initial_matches=s.get('initial_matches'),tracking_duration_s=s.get('duration_s'),
               tracking_call_time_s=a['tracking_time_s'],recognition_time_s=a['recognition_time_s'],
               start_mean=rows[0]['mean_gray'],first_mean=rows[1]['mean_gray'],delta_mean=rows[1]['mean_gray']-rows[0]['mean_gray'],
               start_laplacian=rows[0]['laplacian_variance'],first_laplacian=rows[1]['laplacian_variance'],
               start_normalized_laplacian=rows[0]['normalized_laplacian_variance'],first_normalized_laplacian=rows[1]['normalized_laplacian_variance'],
               initial_target_points=rows[0]['target_points'],initial_background_points=rows[0]['background_points'],
               first_target_points=rows[1]['target_points'],first_background_points=rows[1]['background_points'],
               first_save_interval_s=rows[1]['save_elapsed_s'],
               reaching_stage_at=stage,start_save_to_reaching_stage_s=ts(stage)-start if stage else None,
               actual_arm_motion_start_at=None,actual_tracker_ready_at=None,
               lost_snapshots=sum(x['status']=='LOST' for x in rows),predicted_snapshots=sum(x['status']=='PREDICTED' for x in rows),
               capture_device=cap.get('serial_number'),firmware=cap.get('firmware_version'),
               recognition_rgb_mean=image_stats(p/'after_init_rgb.png')['mean_gray'],
               capture_stream=json.dumps(cap.get('requested_stream')),warmup_frames=cap.get('warmup_frame_count'),
               capture_elapsed_s=ts(cap.get('rgbd_acquired_at'))-ts(cap.get('capture_timestamp')),
               final_frame_numbers=json.dumps(s.get('post_reaching_capture',{}).get('frame_numbers_rgb_depth')),
               final_capture_error=s.get('post_reaching_capture',{}).get('capture_error'),raw_path=str(p))
        summaries.append(r)
    csvwrite('attempt_comparison.csv',summaries);csvwrite('saved_frames.csv',frames)
    return summaries,frames

def historical():
    groups=defaultdict(list)
    files=list((ROOT/'captures/thesis').rglob('tracking_summary.json'))
    for p in files:
        d=read(p); names=d.get('saved_images',[])
        # Saved absolute originating tracking path identifies one physical attempt;
        # backup and trials copies retain it. Never deduplicate by final status alone.
        key=str(Path(names[0]).parent) if names else 'no_origin:'+str(p.parent)
        groups[key].append(p)
    rows=[];dups=[]
    for origin, paths in sorted(groups.items()):
        orig=Path(origin)/'tracking_summary.json'
        p=orig if orig in paths else min(paths,key=lambda x:('backup' in str(x),'/trials/' in str(x),len(str(x))))
        d=read(p); rr=[]
        for q in sorted((p.parent/'raw').glob('*.json')):
            z=read(q); rr.append((q.stem,z.get('status')))
        hashes={sha(x) for x in paths}
        parts=Path(origin).parts
        if 'thesis' in parts:
            series=parts[parts.index('thesis')+1]
        else:
            pp=p.parts
            series=pp[pp.index('thesis')+1] if 'thesis' in pp else 'unknown'
            if series=='manip_100test':
                # Older tests were not all acquired with today's 90mm settings.
                if all('/backups/' in str(q) for q in paths):series+='/backup_only_historical'
                elif '/trials/' in str(p):series+='/retained_90mm_series'
                else:series+='/normal_retrieval_archives_separate_protocol'
        rows.append(dict(series=series,origin=origin,representative=str(p),copies=len(paths),distinct_summary_hashes=len(hashes),
                         final_status=d.get('status'),error=d.get('error'),initial_matches=d.get('initial_matches'),
                         sampled_states=';'.join(f'{k}:{v}' for k,v in rr),raw_state_count=len(rr),
                         lost_observed=any(v=='LOST' for k,v in rr) or d.get('status')=='LOST',
                         predicted_observed=any(v=='PREDICTED' for k,v in rr) or d.get('status')=='PREDICTED',
                         predicted_then_tracking=any(v=='PREDICTED' and any(w=='TRACKING' for _,w in rr[i+1:]) for i,(_,v) in enumerate(rr)),
                         lost_then_tracking=any(v=='LOST' and any(w=='TRACKING' for _,w in rr[i+1:]) for i,(_,v) in enumerate(rr))))
        dups += [dict(origin=origin,path=str(x),sha256=sha(x)) for x in paths]
    csvwrite('historical_tracking.csv',rows);csvwrite('historical_dedup.csv',dups)
    totals=[]
    for series in sorted(set(x['series'] for x in rows)):
        ss=[x for x in rows if x['series']==series]
        totals.append(dict(series=series,unique_attempts=len(ss),**{k:sum(bool(x[k]) for x in ss) for k in ['lost_observed','predicted_observed','predicted_then_tracking','lost_then_tracking']},
                           raw_state_records=sum(x['raw_state_count']>0 for x in ss),final_states=dict(Counter(x['final_status'] for x in ss))))
    write('historical_counts.json',dict(summary_files=len(files),unique_tracking_records=len(rows),groups=totals))
    return rows

def load_flow(path, name):
    tree=ast.parse(path.read_text())
    keep={'TrackerConfig','_gray','_corners','_affine','_warp_mask','_DualFlow'}
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep]
    mod=types.ModuleType(name);sys.modules[name]=mod
    import dataclasses
    mod.__dict__.update(cv2=cv2,np=np,dataclass=dataclasses.dataclass)
    exec(compile(tree,str(path),'exec'),mod.__dict__)
    return mod

def replay(summaries):
    rel=CODE.relative_to(ROOT)/'experiment_tracking.py'
    modules=[('saved_start',load_flow(OLD/rel,'saved_tracker')),('current',load_flow(ROOT/rel,'current_tracker'))]
    rows=[]
    for s in summaries:
        if int(s['trial_id']) not in [1,36,37,38,39]:continue
        raw=Path(s['raw_path'])/'tracking/raw'; fs=sorted(raw.glob('*_rgb.png'))
        for label,mod in modules:
            cv2.setRNGSeed(0)
            flow=mod._DualFlow(cv2.imread(str(fs[0])),cv2.imread(str(raw/'00_start_mask.png'),0),mod.TrackerConfig())
            with np.load(raw/'00_start.npz',allow_pickle=False) as z:
                flow.target=z['target_points_xy'].copy(); flow.background=z['background_points_xy'].copy()
            for f in fs[1:]:
                # These are DECIMATED frames (~0.7s), not adjacent 15fps frames.
                old_status=flow.status; new=cv2.imread(str(f));ng=mod._gray(new)
                to,tn=flow._flow(flow.gray,ng,flow.target);bo,bn=flow._flow(flow.gray,ng,flow.background)
                tm,tk=mod._affine(to,tn,5);bm,bk=mod._affine(bo,bn,12)
                flow.step(new)
                rows.append(dict(attempt=s['attempt'],version=label,frame=f.name,previous_status=old_status,
                                 target_fb_survivors=len(to),background_fb_survivors=len(bo),target_affine_valid=tm is not None,
                                 background_affine_valid=bm is not None,status=flow.status,target_inliers=flow.target_inliers,
                                 background_inliers=flow.background_inliers,target_points=len(flow.target),background_points=len(flow.background),
                                 mask_sha256=hashlib.sha256(flow.mask.tobytes()).hexdigest()))
    csvwrite('sparse_replay.csv',rows)
    aa=[{k:v for k,v in r.items() if k!='version'} for r in rows if r['version']=='saved_start']
    bb=[{k:v for k,v in r.items() if k!='version'} for r in rows if r['version']=='current']
    write('sparse_replay_summary.json',dict(old_sha256=sha(OLD/rel),current_sha256=sha(ROOT/rel),identical_outputs=aa==bb,
             attempts=len(set(r['attempt'] for r in rows)),comparisons=len(aa),cv2=cv2.__version__,numpy=np.__version__,
             limitation='Decimated saved frames only. Single CPU OpenCV thread, RNG seed 0, recorded initial points. Not a replay of original continuous stream or timing.'))

def plots(ss,fs):
    for d in ['graphs','images']:(OUT/d).mkdir(exist_ok=True)
    ids=[x['attempt'] for x in ss];xs=np.arange(len(ss));colors=['crimson' if x['trial_id']=='039' else 'steelblue' for x in ss]
    fig,axs=plt.subplots(3,1,figsize=(15,11),sharex=True)
    axs[0].plot(xs,[x['start_mean'] for x in ss],'o-',label='start');axs[0].plot(xs,[x['first_mean'] for x in ss],'.-',label='first saved intermediate');axs[0].set_ylabel('Mean grayscale [0..255]');axs[0].legend()
    axs[1].bar(xs,[x['delta_mean'] for x in ss],color=colors);axs[1].set_ylabel('First - start brightness')
    axs[2].bar(xs,[x['first_save_interval_s'] for x in ss],color=colors);axs[2].set_ylabel('SAVE interval [s], not frame dt');axs[2].set_xticks(xs,ids,rotation=90)
    fig.tight_layout();fig.savefig(OUT/'graphs/all_attempt_brightness_timing.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(15,8),sharex=True)
    for ax,k1,k2 in [(axs[0],'initial_target_points','first_target_points'),(axs[1],'initial_background_points','first_background_points')]:
        ax.plot(xs,[x[k1] for x in ss],'.-',label=k1);ax.plot(xs,[x[k2] for x in ss],'.-',label=k2);ax.legend();ax.set_ylabel('Saved point count')
    axs[-1].set_xticks(xs,ids,rotation=90);fig.tight_layout();fig.savefig(OUT/'graphs/initial_and_first_points.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,14))
    for ax,key in zip(axs,['target_points','background_points','mean_gray']):
        matrix=np.array([[x[key] for x in fs if x['attempt']==s['attempt']] for s in ss])
        im=ax.imshow(matrix,aspect='auto');ax.set_title(key);ax.set_yticks(xs,ids,fontsize=7)
        ax.set_xticks(range(7),['start','01','02','03','04','05','final'],rotation=90);fig.colorbar(im,ax=ax,shrink=.6)
    fig.suptitle('All saved snapshots (decimated; no data for skipped frames)');fig.tight_layout();fig.savefig(OUT/'graphs/all_snapshot_history.png',dpi=160);plt.close(fig)
    focus=[x for x in ss if int(x['trial_id']) in [36,37,38,39]]
    fig,axs=plt.subplots(3,1,figsize=(11,10))
    for s in focus:
        ff=[x for x in fs if x['attempt']==s['attempt']]
        for ax,key in zip(axs,['mean_gray','target_points','background_points']):
            ax.plot([x['save_elapsed_s'] for x in ff],[x[key] for x in ff],'o-',label=s['attempt']);ax.set_ylabel(key);ax.legend()
    axs[-1].set_xlabel('Elapsed SAVE time [s], not sensor frame timestamp');fig.tight_layout();fig.savefig(OUT/'graphs/036_039_history.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(15,8),sharex=True)
    for ax,keys in [(axs[0],['start_laplacian','first_laplacian']),(axs[1],['start_normalized_laplacian','first_normalized_laplacian'])]:
        for key in keys:ax.plot(xs,[x[key] for x in ss],'.-',label=key)
        ax.legend();ax.set_ylabel('Laplacian variance (scene/brightness dependent)')
    axs[-1].set_xticks(xs,ids,rotation=90);fig.tight_layout();fig.savefig(OUT/'graphs/sharpness_proxy.png',dpi=160);plt.close(fig)
    # Original raw pixels rescaled for layout only, never autocontrast or exposure normalized.
    for group_name,group in [('036_039',focus),('all_001_039',ss)]:
        pages=[group[i:i+8] for i in range(0,len(group),8)]
        for n,page in enumerate(pages,1):
            canvas=np.full((len(page)*215,960,3),245,np.uint8)
            for i,s in enumerate(page):
                raw=Path(s['raw_path'])/'tracking/raw'
                for j,key in enumerate(['00_start','01_reaching','99_final']):
                    im=cv2.imread(str(raw/(key+'_rgb.png')));im=cv2.resize(im,(320,180))
                    y=i*215;canvas[y+30:y+210,j*320:(j+1)*320]=im
                    mean=next(x['mean_gray'] for x in fs if x['attempt']==s['attempt'] and x['frame']==key)
                    cv2.putText(canvas,f"{s['attempt']} {key} mean={mean:.1f}",(j*320+4,y+20),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1,cv2.LINE_AA)
            cv2.imwrite(str(OUT/f'images/{group_name}_{n}.jpg'),canvas)

if __name__=='__main__':
    ss,fs=scan_current();print('current attempts',len(ss),flush=True)
    hh=historical();print('historical unique',len(hh),flush=True)
    replay(ss);plots(ss,fs)
    write('numeric_summary.json',dict(attempts=len(ss),previous_attempts=len(ss)-1,
          prior_brightness={k:dict(min=min(x[k] for x in ss[:-1]),max=max(x[k] for x in ss[:-1]),median=float(np.median([x[k] for x in ss[:-1]]))) for k in ['start_mean','first_mean','delta_mean','first_save_interval_s','start_save_to_reaching_stage_s']},
          focus=[x for x in ss if int(x['trial_id']) in [36,37,38,39]],
          snapshot_status_counts=dict(Counter(x['status'] for x in fs))))
    print('saved artifacts',OUT,flush=True)
