"""Independent offline depth comparison. Imports numerical libraries and audited
pure numerical snapshots only; never imports the production package or camera.
Distances in meters internally; data provenance is kept separate from values.
"""
from pathlib import Path
import json,csv,time,hashlib,warnings,os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,cv2
from scipy import ndimage
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from geometry_pure_snapshot import pca_axes_fix_dir,find_target_point_longitudinal,estimate_mask_pca_width_modes,estimate_book_width
ROOT=Path(__file__).resolve().parents[1]
LOW,HIGH=.1,2.
def writecsv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def valid(a,scale):return np.isfinite(a)&(a>0)&(a!=65535)&(a*scale>=LOW)&(a*scale<=HIGH)
def neighborhoods(a,y,x,r=2):
    p=np.pad(a,r,constant_values=np.nan)
    return np.stack([p[y+r+dy,x+r+dx] for dy in range(-r,r+1) for dx in range(-r,r+1)],axis=1)
def smooth(z,mask,scope=True,gate=.010):
    y,x=np.where(mask);source=np.where(mask,z,np.nan) if scope else z.copy()
    vals=neighborhoods(source,y,x);center=z[y,x]
    vals[np.abs(vals-center[:,None])>gate]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(vals,axis=1)
    ok=np.isfinite(center)&(np.isfinite(vals).sum(axis=1)>=5)&np.isfinite(med)
    out=np.full(z.shape,np.nan);out[y,x]=center;out[y[ok],x[ok]]=med[ok]
    return out

def fill_small(raw,z,smoothed,mask,max_area=9,spread=.008):
    # Never repair a 65535/out-of-range pixel; only original zeros are holes.
    holes=mask&(raw==0);labels,n=ndimage.label(holes,structure=np.ones((3,3)));sizes=np.bincount(labels.ravel())
    inner=cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
    candidates=holes&inner&(sizes[labels]<=max_area)
    y,x=np.where(candidates);out=smoothed.copy();filled=np.zeros(mask.shape,bool)
    if not len(y):return out,filled
    vals=neighborhoods(np.where(mask,z,np.nan),y,x);good=np.isfinite(vals)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);span=np.nanmax(vals,axis=1)-np.nanmin(vals,axis=1);med=np.nanmedian(vals,axis=1)
    grid=good.reshape(-1,5,5)
    support=(grid[:,:,:2].any(axis=(1,2))&grid[:,:,3:].any(axis=(1,2))&grid[:,:2,:].any(axis=(1,2))&grid[:,3:,:].any(axis=(1,2)))
    ok=(good.sum(axis=1)>=12)&(span<=spread)&support&np.isfinite(med)
    out[y[ok],x[ok]]=med[ok];filled[y[ok],x[ok]]=True
    return out,filled

def xyz(depth,mask,intr,scale):
    y,x=np.where(mask&(depth>0)&np.isfinite(depth));z=depth[y,x].astype(float)*scale
    return np.column_stack(((x-intr['ppx'])/intr['fx']*z,(y-intr['ppy'])/intr['fy']*z,z)),np.column_stack((x,y))
def geometry(depth,mask,intr,scale,height):
    t=time.perf_counter();selected=mask&(depth>0)&np.isfinite(depth);values=depth[selected]
    if len(values)==0:return {'geometry_ok':False,'reason':'no_depth','points':0,'inliers':0},None,None
    median=int(np.median(values));chosen=selected&(depth>=median-30)&(depth<=median+30)
    pts,uv=xyz(depth,chosen,intr,scale);out=dict(median_gate_raw=median,points=len(pts),inliers=0,geometry_ok=False)
    if len(pts)<3:return {**out,'reason':'too_few_points'},None,None
    o3d.utility.random.seed(41)
    pc=o3d.geometry.PointCloud();pc.points=o3d.utility.Vector3dVector(pts)
    plane,idx=pc.segment_plane(distance_threshold=.008,ransac_n=3,num_iterations=1200)
    pp=pts[idx];plane=np.asarray(plane);res=np.abs(pp@plane[:3]+plane[3])/np.linalg.norm(plane[:3]);mean,pc1,pc2=pca_axes_fix_dir(pp)
    target=find_target_point_longitudinal(pp,pc1,target_height_m=height)
    # Preserve the production prerequisite that its initial 3-D width succeeds.
    basewidth=estimate_book_width(pp,mean,pc1,pc2)
    w=None
    try:w=estimate_mask_pca_width_modes(mask,np.where(chosen,depth,0),dict(intr,depth_scale=scale))['modes']['slice_minmax_median']['width_mm']
    except ValueError:pass
    ok=target['ok'] and w is not None and basewidth.get('av_book_width_m') is not None
    out.update(inliers=len(pp),inlier_ratio=len(pp)/len(pts),residual_rms_mm=float(np.sqrt(np.mean(res**2))*1000),residual_p95_mm=float(np.percentile(res,95)*1000),roll_deg=float(np.degrees(np.arctan2(pc1[1],pc1[0]))),width_mm=w,geometry_ok=bool(ok),reason='ok' if ok else target.get('reason','width_failed'),geometry_ms=(time.perf_counter()-t)*1000)
    for prefix,vec in [('centroid',mean),('pc1',pc1),('normal',plane[:3])]:
        for k,v in zip('xyz',vec):out[f'{prefix}_{k}']=float(v)
    if target['ok']:
        for k,v in zip('xyz',target['target_m']):out[f'target_{k}_mm']=float(v*1000)
    return out,pts,pp

def stats(depth,raw,mask,scale):
    vin=valid(raw,scale)&mask;vout=valid(depth,scale)&mask
    abnormal=mask&((~np.isfinite(depth))|((depth!=0)&~valid(depth,scale)))
    inputab=mask&((~np.isfinite(raw))|((raw!=0)&~valid(raw,scale)))
    filled=vout&~vin
    edge=mask&~cv2.erode(mask.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    inner=mask&~edge;core=depth[inner&vout]*scale
    vals=depth[vout]*scale;bvals=depth[edge&vout]*scale
    med=float(np.median(core)) if len(core) else np.nan
    out=dict(mask_pixels=int(mask.sum()),input_measured_pixels=int(vin.sum()),input_measured_ratio=float(vin.sum()/mask.sum()),input_abnormal_pixels=int(inputab.sum()),input_abnormal_ratio=float(inputab.sum()/mask.sum()),valid_measured_origin_pixels=int((vin&vout).sum()),valid_measured_origin_ratio=float((vin&vout).sum()/mask.sum()),filled_pixels=int(filled.sum()),filled_ratio=float(filled.sum()/mask.sum()),abnormal_pixels=int(abnormal.sum()),abnormal_ratio=float(abnormal.sum()/mask.sum()),invalid_pixels=int((mask&~vout).sum()),valid_ratio=float(vout.sum()/mask.sum()),modified_measured_pixels=int((vin&vout&(depth!=raw)).sum()),boundary_valid_pixels=len(bvals),boundary_far_from_core_pixels=int(np.sum(np.abs(bvals-med)>.030)) if np.isfinite(med) else 0)
    for key,v in [('depth',vals),('boundary',bvals)]:
        for name,p in [('min',0),('p01',1),('median',50),('p99',99),('max',100)]:out[key+'_'+name+'_mm']=float(np.percentile(v,p)*1000) if len(v) else None
    # Record pre-gate nonzero median too: A can be an all-65535 false plane.
    nonzero=depth[mask&(depth>0)&np.isfinite(depth)]
    out['nonzero_median_mm']=float(np.median(nonzero)*scale*1000) if len(nonzero) else None
    provenance=np.zeros(mask.shape,np.uint8);provenance[vin&vout]=1;provenance[filled]=2;provenance[abnormal]=3
    return out,provenance

def fig(m,rgb,raw,mask,variants,book,out):
    ys,xs=np.where(mask);box=(slice(max(0,ys.min()-8),min(mask.shape[0],ys.max()+9)),slice(max(0,xs.min()-8),min(mask.shape[1],xs.max()+9)))
    names=list(variants);fig,axes=plt.subplots(2,len(names)+1,figsize=(2.2*(len(names)+1),9),squeeze=False)
    axes[0,0].imshow(rgb[box][:,:,::-1]);axes[0,0].contour(mask[box],levels=[.5],colors=['cyan'],linewidths=.6);axes[0,0].set_title('RGB / frozen SAM3')
    for j,(name,(a,pr)) in enumerate(variants.items(),1):
        z=a.astype(float)*m['scale'];z[(a==0)|~mask]=np.nan
        im=axes[0,j].imshow(z[box],vmin=.1,vmax=1,cmap='turbo');axes[0,j].set_title(name)
        colors=np.array([[35,35,35],[40,190,90],[255,160,0],[220,40,230]],np.uint8)
        axes[1,j].imshow(colors[pr[box]]);axes[1,j].set_title(('green=measured origin' if m['kind']=='aligned_raw' else 'green=stored input origin')+'\norange=new fill; pink=abnormal',fontsize=7)
        v=z[mask&valid(a,m['scale'])];axes[1,0].hist(v,bins=np.linspace(.1,1,120),histtype='step',label=name)
    axes[1,0].legend(fontsize=7);axes[1,0].set_title('Valid metric histogram');axes[1,0].set_xlabel('m')
    for ax in axes[0]:ax.axis('off')
    for ax in axes[1,1:]:ax.axis('off')
    fig.suptitle(m['id']+' ['+m['kind']+'] / book '+str(book)+' (common TURBO 0.1–1.0 m; saturated values retained)')
    fig.tight_layout();fig.savefig(out,dpi=110);plt.close(fig)

def main():
    manifest=json.loads((ROOT/'captures/manifest.json').read_text());drows=[];grows=[];stable_inputs=[];validation=[]
    for m in manifest:
        print(m['id'],flush=True);raw=np.load(m['depth']);rgb=cv2.imread(m['rgb']);scale=m['scale'];vin=valid(raw,scale);z=np.where(vin,raw*scale,np.nan)
        masks=np.load(m['masks'])['masks'].astype(bool) if 'masks' in m else np.array([cv2.imread(m['mask_png'],0)>0])
        out=ROOT/'captures/comparison'/m['id'];out.mkdir(parents=True,exist_ok=False)
        cv2.imwrite(str(out/'rgb.png'),rgb);np.savez_compressed(out/'input.npz',depth=raw,masks=masks)
        if m['kind']=='aligned_raw':
            sdk=ROOT/'captures/sdk_replay'/m['id'];base={k:np.load(sdk/(k+'.npy')) for k in ['A','B','A_clean']};times=json.loads((sdk/'timing.json').read_text())
        else:base={'saved_existing':raw};times={}
        for bi,mask in enumerate(masks):
            ids=dict(frame=m['id'],sequence=m['sequence'],tag=m['tag'],kind=m['kind'],book=bi,elapsed_s=m['elapsed'],exposure_us=m['exposure'])
            t=time.perf_counter();c=np.where(mask&vin,raw,0);ct=(time.perf_counter()-t)*1000
            t=time.perf_counter();d=smooth(z,mask);dt=(time.perf_counter()-t)*1000
            t=time.perf_counter();e,ef=fill_small(raw,z,d,mask);et=(time.perf_counter()-t)*1000+dt
            t=time.perf_counter();f=smooth(z,mask,scope=False);ft=(time.perf_counter()-t)*1000
            def rawunits(arr):return np.where(np.isfinite(arr),np.rint(np.nan_to_num(arr)/scale),0).astype(np.uint16)
            variants={k:(np.where(mask,a,0),times.get(k,0),'whole_frame_sdk') for k,a in base.items()}
            variants.update(C=(c,ct,'per_mask'),D=(rawunits(d),dt,'per_mask'),E=(rawunits(e),et,'per_mask'),F_same_median_global=(rawunits(f),ft,'mask_evaluation_with_global_support'))
            panels={};outputs={};ys,xs=np.where(mask);box=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1))
            for name,(a,ms,timing_scope) in variants.items():
                st,pr=stats(a,raw,mask,scale);geo,pts,pp=geometry(a,mask,m['intr'],scale,m['target_height'])
                # Raw-input gate cannot be fooled by visually filled outputs.
                q=st['input_measured_ratio']>=.6 and st['input_abnormal_ratio']<=.01 and geo.get('points',0)>=500 and geo.get('inlier_ratio',0)>=.8 and geo.get('geometry_ok',False)
                st['input_valid_pixels']=st['input_measured_pixels'];st['input_valid_ratio']=st['input_measured_ratio']
                st['valid_input_origin_pixels']=st['valid_measured_origin_pixels'];st['valid_input_origin_ratio']=st['valid_measured_origin_ratio']
                st['newly_filled_pixels']=st['filled_pixels'];st['newly_filled_ratio']=st['filled_ratio']
                st['measurement_provenance_available']=m['kind']=='aligned_raw'
                if m['kind']!='aligned_raw':
                    for k in ['input_measured_pixels','input_measured_ratio','valid_measured_origin_pixels','valid_measured_origin_ratio','filled_pixels','filled_ratio']:st[k]=None
                drows.append(dict(**ids,condition=name,filter_ms=ms,timing_scope=timing_scope,**st))
                grows.append(dict(**ids,condition=name,spatial_quality_pass=bool(q),**geo))
                outputs[name]=a[box];outputs[name+'_origin']=pr[box];panels[name]=(a,pr)
                if name in ['C','D','E']:
                    assert not np.any(a[mask]==65535);assert np.all(a[~mask]==0)
                if name in ['C','D']:assert not np.any(valid(a,scale)&~vin)
                if name=='E':assert np.array_equal((a>0)&~vin,ef)
            np.savez_compressed(out/f'book_{bi:02d}.npz',bbox_yxyx=np.array([ys.min(),xs.min(),ys.max()+1,xs.max()+1]),mask=mask[box],**outputs)
            # Same-filter scope isolation: unmodified original observations only.
            different=(variants['D'][0]!=variants['F_same_median_global'][0])&mask
            validation.append(dict(frame=m['id'],book=bi,same_filter_scope_different_pixels=int(different.sum()),max_scope_delta_mm=float(np.max(np.abs(variants['D'][0].astype(float)-variants['F_same_median_global'][0]))*scale*1000),E_filled=int(ef.sum())))
            if bi in [0,5] and m['tag'] in ['frame_t0','frame_t10'] or m['kind']!='aligned_raw':
                fig(m,rgb,raw,mask,panels,bi,ROOT/'figures'/f"{m['id']}_book{bi}.png")
            # Keep only enough for temporal comparisons; arrays saved per frame too.
        writecsv(ROOT/'depth_filter_comparison.csv',drows);writecsv(ROOT/'geometry_comparison.csv',grows)
    (ROOT/'evidence/scope_comparison.json').write_text(json.dumps(validation,indent=2))
    print('DONE',len(drows),flush=True)
if __name__=='__main__':main()
