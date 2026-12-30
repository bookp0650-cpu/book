"""Saved-data analysis only. Does not import RealSense or production modules."""
import csv
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
HIST=REPO/'captures_strage/20261205_154207_live_sam3_refined_sam2_width'
NORMAL=REPO/'captures/retrieval/20261130_235751_live_sam3_refined_sam2_width'

def csvsave(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def visual(a,scale,percentile=False):
    valid=np.isfinite(a)&(a>0);u=np.zeros(a.shape,np.uint8)
    lo,hi=.1/scale,1/scale
    if percentile and valid.any():lo,hi=np.percentile(a[valid],[2,98]);hi=max(hi,lo+1)
    u[valid]=np.clip((a[valid]-lo)*255/(hi-lo),0,255).astype(np.uint8)
    im=cv2.applyColorMap(u,cv2.COLORMAP_TURBO);im[~valid]=0
    return im

def stats(a,scale,mask=None):
    v=a.ravel() if mask is None else a[mask]
    valid=np.isfinite(v)&(v>0);z=v[valid].astype(float)*scale
    vals,counts=np.unique(v,return_counts=True);i=int(counts.argmax()) if len(v) else 0
    d=dict(dtype=str(a.dtype),width=a.shape[1],height=a.shape[0],pixels=int(v.size),nonzero_fraction=float(valid.mean()) if v.size else None,zero_fraction=float((v==0).mean()) if v.size else None,saturated_65535_fraction=float((v==65535).mean()) if v.size and a.dtype==np.uint16 else None,plausible_0p1_1m_fraction=float(((v*scale>=.1)&(v*scale<=1.)).mean()) if v.size else None,mode_raw=float(vals[i]) if v.size else None,mode_fraction=float(counts[i]/v.size) if v.size else None)
    if z.size:
        d.update(min_m=float(z.min()),max_m=float(z.max()),mean_m=float(z.mean()),std_m=float(z.std()))
        d.update({f'p{q:02d}_m':float(np.percentile(z,q)) for q in [1,2,5,10,25,50,75,90,95,98,99]})
    return d

def roi(shape):
    h,w=shape;m=np.zeros(shape,bool);m[int(.2*h):int(.8*h),int(.1*w):int(.4*w)]=True;return m

def main():
    rows=[];settings=[];temporal=[];stage_changes=[]
    for p in [HIST,NORMAL]:
        label='historical_storage' if p==HIST else 'historical_retrieval'
        scale=json.loads((p/'camera_params.json').read_text())['depth_scale']
        mask=cv2.imread(str(p/'selected_mask_refined.png'),0)>0
        for f in p.glob('*.npy'):
            a=np.load(f,allow_pickle=False)
            if a.ndim!=2:continue
            for region,m in [('full',None),('saved_selected_book_mask',mask),('left_half',np.indices(a.shape)[1]<a.shape[1]//2),('right_half',np.indices(a.shape)[1]>=a.shape[1]//2)]:
                rows.append(dict(condition=label,frame='saved',stage=f.stem,region=region,path=str(f),**stats(a,scale,m)))
            cv2.imwrite(str(ROOT/'figures'/f'{label}_{f.stem}_common.png'),visual(a,scale))
            cv2.imwrite(str(ROOT/'figures'/f'{label}_{f.stem}_existing.png'),visual(a,scale,True))
        a=np.load(p/'after_init_depth.npy'); old=cv2.imread(str(p/'depth_raw_visualization.png'))
        if old is not None:
            regenerated=visual(a,scale,True)
            rows.append(dict(condition=label,frame='saved',stage='visualization_pixel_exact',region='full',path=str(p/'depth_raw_visualization.png'),pixels_equal=bool(np.array_equal(old,regenerated))))
        lines=(p/'pointcloud_sent_to_pca.ply').read_text().splitlines();pts=np.loadtxt(lines[lines.index('end_header')+1:])
        with (ROOT/'figures'/f'{label}_ply_statistics.json').open('w') as f:json.dump(dict(count=len(pts),min_xyz=pts[:,:3].min(axis=0).tolist(),max_xyz=pts[:,:3].max(axis=0).tolist(),median_xyz=np.median(pts[:,:3],axis=0).tolist()),f,indent=2)
    for runpath in sorted((ROOT/'captures').rglob('run.json')):
        run=json.loads(runpath.read_text());condition=str(runpath.parent.relative_to(ROOT/'captures'))
        scale=run.get('depth_scale',.001)
        for sensor in run.get('sensors',[]):
            for name,opt in sensor['options'].items():
                settings.append(dict(condition=condition,sensor=sensor['name'],setting=name,value=opt.get('value'),description=opt.get('description'),streams=json.dumps(run.get('streams')),filter_order=json.dumps(list(run.get('filter_options',{}))),status=run.get('status')))
        for name,opts in run.get('filter_options',{}).items():
            for k,v in opts.items():settings.append(dict(condition=condition,sensor='processing:'+name,setting=k,value=v.get('value'),description=v.get('description')))
        previous={}
        folders=sorted(runpath.parent.glob('frame_*/metadata.json'),key=lambda f:json.loads(f.read_text())['elapsed_s'])
        for mf in folders:
            meta=json.loads(mf.read_text());folder=mf.parent
            for f in sorted(folder.glob('*.npy')):
                a=np.load(f,allow_pickle=False)
                if a.ndim!=2 or f.stem.endswith('_xyz_m'):continue
                if a.dtype==np.uint32 and f.stem in ['03_disparity','03_spatial','03_temporal']:a=a.view(np.float32)
                if f.stem in ['03_disparity','03_spatial','03_temporal']:continue
                s=1 if f.stem=='05_meters' or f.stem.endswith('_meters') else scale
                regs=[('full',None)]
                if a.shape==(720,1280) and f.stem!='01_raw':regs.append(('manual_book_roi_proxy',roi(a.shape)))
                for region,m in regs:
                    rows.append(dict(condition=condition,frame=meta['tag'],time_s=meta['elapsed_s'],frame_number=meta['raw']['number'],stage=f.stem,region=region,path=str(f.relative_to(ROOT)),**stats(a,s,m)))
                if f.stem in ['01_raw','02_aligned','04_final_camera']:
                    prev=previous.get(f.stem)
                    if prev is not None:
                        old,tm=prev;both=(a>0)&(old>0)&(a<65535)&(old<65535);delta=(a.astype(float)-old.astype(float))*scale
                        temporal.append(dict(condition=condition,stage=f.stem,time_s=meta['elapsed_s'],previous_time_s=tm,common_valid_fraction=float(both.mean()),mean_absolute_diff_m=float(np.mean(np.abs(delta[both]))) if both.any() else None,median_absolute_diff_m=float(np.median(np.abs(delta[both]))) if both.any() else None,rmse_m=float(np.sqrt(np.mean(delta[both]**2))) if both.any() else None,zero_mask_changed_fraction=float(((a==0)!=(old==0)).mean()),saturation_mask_changed_fraction=float(((a==65535)!=(old==65535)).mean())))
                    previous[f.stem]=(a,meta['elapsed_s'])
            raw=np.load(folder/'01_raw.npy');aligned=np.load(folder/'02_aligned.npy');final=np.load(folder/'04_final_camera.npy')
            row=dict(condition=condition,frame=meta['tag'],time_s=meta['elapsed_s'],frames_seen=meta['frames_seen'],raw_frame_number=meta['raw']['number'],actual_exposure_us=meta['raw'].get('frame_metadata_value.actual_exposure'),actual_gain=meta['raw'].get('frame_metadata_value.gain_level'),ae=meta['raw'].get('frame_metadata_value.auto_exposure'),rgb_depth_timestamp_delta_ms=meta['color']['timestamp_ms']-meta['raw']['timestamp_ms'])
            for name,a in [('raw',raw),('aligned',aligned),('final',final)]:
                row.update({name+'_'+k:v for k,v in stats(a,scale).items() if k in ['nonzero_fraction','zero_fraction','saturated_65535_fraction','plausible_0p1_1m_fraction','p50_m']})
            stage_changes.append(row)
    csvsave('depth_statistics.csv',rows);csvsave('camera_settings_comparison.csv',settings);csvsave('frame_stability.csv',temporal);csvsave('capture_summary.csv',stage_changes)
    # Comparable charts use sensor-domain raw data, plus a separately labelled
    # aligned/final comparison. Different fields of view are never pixel-subtracted.
    reps=[('A Viewer',ROOT/'captures/realsense_viewer/extracted/frame_t10'),('B Python Viewer',ROOT/'captures/python_viewer_equivalent/frame_t10'),('C Retrieval',ROOT/'captures/normal_retrieval/repeat_async/frame_t10'),('D Storage',ROOT/'captures/storage_integration/repeat_async/frame_t10')]
    fig,ax=plt.subplots(4,4,figsize=(16,11))
    for r,(label,folder) in enumerate(reps):
        rgb=cv2.imread(str(folder/'rgb.png'));raw=np.load(folder/'01_raw.npy');final=np.load(folder/'04_final_camera.npy')
        ax[r,0].imshow(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB));ax[r,0].set_title(label+' RGB')
        ax[r,1].imshow(cv2.cvtColor(visual(raw,.001),cv2.COLOR_BGR2RGB));ax[r,1].set_title('Raw: common 0.1-1.0 m TURBO')
        ax[r,2].imshow(cv2.cvtColor(visual(final,.001),cv2.COLOR_BGR2RGB));ax[r,2].set_title('Processed: common scale')
        ax[r,3].hist(raw[(raw>0)&(raw<1000)]*.001,bins=np.linspace(.1,1,91),density=True);ax[r,3].set_title(f'Raw nonzero {100*(raw>0).mean():.2f}%');ax[r,3].set_xlabel('Depth (m)')
        for c in range(3):ax[r,c].axis('off')
    fig.tight_layout();fig.savefig(ROOT/'figures/conditions_comparison.png',dpi=140);plt.close(fig)
    folder=ROOT/'captures/storage_integration/repeat_async/frame_t0'
    stage_names=['01_raw','02_aligned','03_depth_from_disparity','03_hole_filling']
    fig,ax=plt.subplots(2,4,figsize=(16,7))
    for j,n in enumerate(stage_names):
        a=np.load(folder/(n+'.npy'));ax[0,j].imshow(cv2.cvtColor(visual(a,.001),cv2.COLOR_BGR2RGB));ax[0,j].set_title(n+f'\n65535: {100*(a==65535).mean():.2f}%');ax[0,j].axis('off')
        counts=[(a==0).mean(),((a>0)&(a<=1000)).mean(),((a>1000)&(a<65535)).mean(),(a==65535).mean()]
        ax[1,j].bar(['0','1-1000','1001-65534','65535'],np.array(counts)*100);ax[1,j].tick_params(axis='x',rotation=30);ax[1,j].set_ylim(0,100);ax[1,j].set_ylabel('% of all pixels')
    fig.tight_layout();fig.savefig(ROOT/'figures/first_abnormal_stage.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for condition in ['python_viewer_equivalent','normal_retrieval/repeat_async','storage_integration/repeat_async','parameter_sweep/depth848_fps6','parameter_sweep/depth1280_fps30']:
        rr=sorted([r for r in stage_changes if r['condition']==condition],key=lambda r:r['time_s'])
        if not rr:continue
        for axis,key,title in [(ax[0,0],'raw_nonzero_fraction','Raw nonzero fraction'),(ax[0,1],'final_saturated_65535_fraction','Final saturated fraction'),(ax[1,0],'actual_exposure_us','Actual exposure (us)'),(ax[1,1],'aligned_plausible_0p1_1m_fraction','Aligned fraction within 0.1-1 m')]:
            axis.plot([r['time_s'] for r in rr],[r[key] for r in rr],'.-',label=condition);axis.set_title(title);axis.set_xlabel('Seconds after pipeline.start returned');axis.grid(True,alpha=.3)
    ax[1,1].legend(fontsize=6);fig.tight_layout();fig.savefig(ROOT/'figures/stability.png',dpi=150);plt.close(fig)
    a=np.load(HIST/'after_init_depth.npy');fig,ax=plt.subplots(1,3,figsize=(14,4))
    ax[0].hist(a.ravel(),bins=np.r_[np.linspace(0,1000,101),65534,65536]);ax[0].set_yscale('log');ax[0].set_title('Historical raw-named processed data');ax[0].set_xlabel('Z16 count')
    ax[1].imshow(cv2.cvtColor(visual(a,.001,True),cv2.COLOR_BGR2RGB));ax[1].set_title('Existing percentile normalization');ax[1].axis('off')
    ax[2].imshow(cv2.cvtColor(visual(a,.001),cv2.COLOR_BGR2RGB));ax[2].set_title('Common fixed 0.1-1.0 m');ax[2].axis('off')
    fig.tight_layout();fig.savefig(ROOT/'figures/historical_depth.png',dpi=150);plt.close(fig)
    print('statistics rows',len(rows),'settings',len(settings),'frames',len(stage_changes))

if __name__=='__main__':main()
