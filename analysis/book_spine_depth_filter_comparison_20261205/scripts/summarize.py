from pathlib import Path
import csv,json,hashlib
import numpy as np,cv2
from compare import ROOT,valid,writecsv,fig,geometry
import matplotlib.pyplot as plt

def loadcsv(n):return list(csv.DictReader(open(ROOT/n)))
def num(r,k):
    try:return float(r[k])
    except (KeyError,ValueError,TypeError):return np.nan

def main():
    manifests=json.loads((ROOT/'captures/manifest.json').read_text());byid={m['id']:m for m in manifests};d=loadcsv('depth_filter_comparison.csv');g=loadcsv('geometry_comparison.csv');s=loadcsv('frame_stability.csv');gi={(x['frame'],x['book'],x['condition']):x for x in g}
    # Backfill provenance columns in the first completed run. The main runner
    # now emits these columns itself; this is idempotent for reproducibility.
    for r in d:
        if 'input_valid_pixels' not in r:
            for a,b in [('input_valid_pixels','input_measured_pixels'),('input_valid_ratio','input_measured_ratio'),('valid_input_origin_pixels','valid_measured_origin_pixels'),('valid_input_origin_ratio','valid_measured_origin_ratio'),('newly_filled_pixels','filled_pixels'),('newly_filled_ratio','filled_ratio')]:r[a]=r[b]
        r['measurement_provenance_available']=r['kind']=='aligned_raw'
        if r['kind']!='aligned_raw':
            for k in ['input_measured_pixels','input_measured_ratio','valid_measured_origin_pixels','valid_measured_origin_ratio','filled_pixels','filled_ratio']:r[k]=''
    writecsv(ROOT/'depth_filter_comparison.csv',d)
    # Four stabilized observations, not independent scenes and not GT.
    summary=[];stableids=[m['id'] for m in manifests if m['kind']=='aligned_raw' and m['tag'] in ['frame_t5','frame_t10']]
    for bi in range(9):
        stable_masks=np.load(byid[stableids[0]]['masks'])['masks'];mask=stable_masks[bi]
        stack=[]
        for fid in stableids:
            mm=byid[fid];aa=np.load(mm['depth']);stack.append(np.where(valid(aa,mm['scale'])&mask,aa*mm['scale']*1000,np.nan)[mask])
        stack=np.array(stack);common=np.all(np.isfinite(stack),axis=0);pixelstd=np.std(stack[:,common],axis=0,ddof=1)
        for c in ['A','B','C','D','E','A_clean','F_same_median_global']:
            a=[x for x in g if x['frame'] in stableids and int(x['book'])==bi and x['condition']==c]
            dr=[x for x in d if x['frame'] in stableids and int(x['book'])==bi and x['condition']==c]
            row=dict(book=bi,condition=c,observations=len(a),raw_common_pixels=int(common.sum()),raw_pixel_temporal_std_median_mm=float(np.median(pixelstd)),raw_pixel_temporal_std_p95_mm=float(np.percentile(pixelstd,95)))
            for k in ['width_mm','roll_deg','target_x_mm','target_y_mm','target_z_mm','centroid_x','centroid_y','centroid_z','residual_rms_mm']:
                values=[num(x,k) for x in a];row[k+'_mean']=float(np.mean(values));row[k+'_std']=float(np.std(values,ddof=1));row[k+'_range']=float(np.ptp(values))
            row['depth_median_std_mm']=float(np.std([num(x,'depth_median_mm') for x in dr],ddof=1));summary.append(row)
    writecsv(ROOT/'frame_stability_summary.csv',summary)
    # Depth range sensitivity and spatial support diagnostics.
    support=[]
    for m in manifests:
        raw=np.load(m['depth']);v=valid(raw,m['scale']);masks=np.load(m['masks'])['masks'] if 'masks' in m else np.array([cv2.imread(m['mask_png'],0)>0])
        for bi,mask in enumerate(masks):
            y,x=np.where(mask);uv=np.column_stack((x,y));axis=np.linalg.eigh(np.cov(uv.T))[1][:,-1];t=uv@axis;edges=np.linspace(t.min(),t.max()+1e-5,11);total=np.histogram(t,edges)[0];ok=np.histogram(t[v[y,x]],edges)[0];ratios=ok/np.maximum(total,1)
            support.append(dict(frame=m['id'],book=bi,min_longitudinal_bin_valid_ratio=float(ratios.min()),longitudinal_bins_over_20percent=int((ratios>=.2).sum()),bin_valid_ratios=json.dumps(ratios.tolist())))
    writecsv(ROOT/'evidence/spatial_support.csv',support)
    # Summary plots across every book; show medians and extrema, not only examples.
    cond=['A','B','C','D','E','A_clean'];colors=['#c44','#a70','#1475c9','#309650','#7964c2','#dd8833']
    fig1,axs=plt.subplots(2,3,figsize=(14,8))
    spec=[('points','Geometry input points',g),('residual_rms_mm','Plane RMS residual [mm]',g),('newly_filled_ratio','New fill fraction',d),('target_displacement_mm','5s to 10s target change [mm]',s),('roll_change_deg','5s to 10s roll change [deg]',s),('width_change_mm','5s to 10s width change [mm]',s)]
    for ax,(key,label,data) in zip(axs.flat,spec):
        vals=[]
        for c in cond:
            rows=[r for r in data if r['condition']==c and (r.get('stable_window')=='True' if data is s else r['frame'] in stableids)]
            vals.append(np.array([abs(num(r,key)) for r in rows]))
        ax.boxplot(vals,tick_labels=cond,showfliers=True);ax.set_title(label);ax.grid(axis='y',alpha=.2)
    fig1.suptitle('Stable container: 9 fixed masks; 4 frames / 2 startup runs; no GT');fig1.tight_layout();fig1.savefig(ROOT/'figures/stable_summary.png',dpi=160);plt.close(fig1)
    fig1,axs=plt.subplots(1,3,figsize=(14,4))
    for c,col in zip(cond,colors):
        for ax,k in zip(axs,['input_valid_ratio','abnormal_ratio','newly_filled_ratio']):
            points=[]
            for m in sorted([m for m in manifests if m['sequence']=='storage_integration'],key=lambda m:m['elapsed']):
                rows=[x for x in d if x['frame']==m['id'] and x['condition']==c];values=np.array([num(x,k) for x in rows])*100
                points.append((m['elapsed'],np.median(values),values.min(),values.max()))
            p=np.array(points);ax.plot(p[:,0],p[:,1],label=c,color=col);ax.fill_between(p[:,0],p[:,2],p[:,3],color=col,alpha=.08);ax.set_title(k+' [%]');ax.set_xlabel('actual elapsed time [s]');ax.set_ylim(-3,103)
    axs[-1].legend();fig1.suptitle('Line=median over 9 books; shading=min to max; raw quality precedes all processing');fig1.tight_layout();fig1.savefig(ROOT/'figures/startup_quality.png',dpi=160);plt.close(fig1)
    # Stable scene overview and ring distributions for the book beside empty space.
    m=byid['normal_retrieval_frame_t10'];raw=np.load(m['depth']);rgb=cv2.imread(m['rgb']);masks=np.load(m['masks'])['masks'];mask=masks[5]
    p=ROOT/'captures/comparison'/m['id'];npz=np.load(p/'book_05.npz');y0,x0,y1,x1=npz['bbox_yxyx'];box=(slice(y0,y1),slice(x0,x1));variants={}
    for c in cond:
        a=np.zeros_like(raw);a[box]=npz[c];pr=np.zeros(raw.shape,np.uint8);pr[box]=npz[c+'_origin'];variants[c]=(a,pr)
    edge=mask&~cv2.erode(mask.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool);ring=cv2.dilate(mask.astype('uint8'),np.ones((11,11),np.uint8)).astype(bool)&~mask
    fig1,axs=plt.subplots(1,3,figsize=(15,4))
    axs[0].imshow(rgb[:,:,::-1]);axs[0].contour(mask,levels=[.5],colors='cyan');axs[0].set_title('Frozen mask 5 beside empty region');axs[0].axis('off')
    for c,(a,pr) in variants.items():axs[1].hist(a[edge&valid(a,m['scale'])]*m['scale']*1000,bins=np.linspace(280,460,91),histtype='step',label=c)
    axs[1].set_title('Inside boundary: valid depth');axs[1].set_xlabel('mm');axs[1].legend()
    for label,region in [('mask interior',mask&~edge),('inside boundary 3px',edge),('outside ring 5px',ring)]:axs[2].hist(raw[region&valid(raw,m['scale'])]*m['scale']*1000,bins=np.linspace(280,460,91),histtype='step',density=True,label=label)
    axs[2].set_title('Aligned input: existing boundary differences');axs[2].set_xlabel('mm');axs[2].legend(fontsize=8);fig1.tight_layout();fig1.savefig(ROOT/'figures/boundary_distribution.png',dpi=160);plt.close(fig1)
    # Numerical sample point clouds, including bad A as evidence, not accepted output.
    for fid,bi in [('normal_retrieval_frame_t10',5),('storage_integration_frame_t0',1)]:
        m=byid[fid];book=np.load(ROOT/'captures/comparison'/fid/f'book_{bi:02d}.npz');raw=np.load(m['depth']);mask=np.load(m['masks'])['masks'][bi];y0,x0,y1,x1=book['bbox_yxyx'];arrays={}
        for c in cond:
            a=np.zeros_like(raw);a[y0:y1,x0:x1]=book[c];geo,pts,pp=geometry(a,mask,m['intr'],m['scale'],m['target_height'])
            if pts is not None:arrays[c+'_input_xyz_m']=pts;arrays[c+'_inlier_xyz_m']=pp
        np.savez_compressed(ROOT/'captures/comparison'/fid/f'book_{bi:02d}_pointclouds.npz',**arrays)
    # Refresh historical figures to explicitly label stored (already filtered) provenance.
    for m in manifests:
        if m['kind']!='already_filtered_control':continue
        p=ROOT/'captures/comparison'/m['id'];raw=np.load(m['depth']);rgb=cv2.imread(m['rgb']);mask=cv2.imread(m['mask_png'],0)>0;book=np.load(p/'book_00.npz');y0,x0,y1,x1=book['bbox_yxyx'];variants={}
        for c in ['saved_existing','C','D','E','F_same_median_global']:
            a=np.zeros_like(raw);pr=np.zeros(raw.shape,np.uint8);a[y0:y1,x0:x1]=book[c];pr[y0:y1,x0:x1]=book[c+'_origin'];variants[c]=(a,pr)
        fig(m,rgb,raw,mask,variants,0,ROOT/'figures'/f"{m['id']}_book0.png")
    print('summary figures and temporal aggregates saved')
if __name__=='__main__':main()
