"""Offline provenance, saved geometry and supplemental comparison checks."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import cv2
import numpy as np
from analyze_depth import ROOT, HIST, NORMAL, visual, roi, csvsave

def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False))

def main():
    inventory=[]
    for p in sorted(HIST.rglob('*')):
        if not p.is_file():continue
        r=dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        if p.suffix=='.json':
            d=json.loads(p.read_text());r['json_top_level_keys']=list(d) if isinstance(d,dict) else f'list length {len(d)}'
        elif p.suffix=='.npz':
            with np.load(p,allow_pickle=False) as z:r['arrays']={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype)) for k in z.files}
        elif p.suffix=='.npy':
            a=np.load(p,allow_pickle=False);r.update(shape=list(a.shape),dtype=str(a.dtype))
        elif p.suffix=='.png':
            a=cv2.imread(str(p),cv2.IMREAD_UNCHANGED);r.update(shape=list(a.shape),dtype=str(a.dtype))
        inventory.append(r)
    dump(ROOT/'evidence/historical_file_inventory.json',inventory)
    out=ROOT/'captures/intermediate_depth/historical_storage';out.mkdir(exist_ok=True)
    a=np.load(HIST/'after_init_depth.npy');mask=cv2.imread(str(HIST/'selected_mask_refined.png'),0)>0
    masked=np.where(mask,a,0).astype(np.uint16);median=int(np.median(masked[masked>0]))
    ranged=masked.copy();ranged[(ranged<median-30)|(ranged>median+30)]=0
    camera=json.loads((HIST/'camera_params.json').read_text());scale=camera['depth_scale']
    for n,b in [('01_saved_filtered_depth',a),('02_mask_only',masked),('03_median_plusminus30',ranged)]:
        np.save(out/(n+'.npy'),b);cv2.imwrite(str(out/(n+'_common.png')),visual(b,scale));cv2.imwrite(str(out/(n+'_existing_percentile.png')),visual(b,scale,True))
    np.save(out/'04_pointcloud_depth_m.npy',ranged.astype(float)*scale)
    yy,xx=np.nonzero(ranged);z=ranged[yy,xx].astype(float)*scale
    pts=np.c_[(xx-camera['ppx'])/camera['fx']*z,(yy-camera['ppy'])/camera['fy']*z,z]
    np.save(out/'05_pointcloud_reconstructed_xyz_m.npy',pts)
    lines=(HIST/'pointcloud_sent_to_pca.ply').read_text().splitlines();saved=np.loadtxt(lines[lines.index('end_header')+1:])[:,:3]
    checks=dict(saved_depth_aliases_equal=bool(np.array_equal(a,np.load(HIST/'after_init_depth_raw.npy'))),masked_range_reproduction_exact=bool(np.array_equal(ranged,np.load(HIST/'refine_only_median_depth_filter_depth_masked.npy'))),median_raw=median,range_low=median-30,range_high=median+30,point_count=len(pts),saved_pca_count=len(saved),ply_xyz_max_abs_difference_m=float(np.max(np.abs(pts-saved))) if pts.shape==saved.shape else None)
    dump(out/'validation.json',checks)
    # Preserve first acquisition bytes. Export IEEE-754 interpretations separately.
    corrected=[]
    for folder in [ROOT/'captures/python_viewer_equivalent',ROOT/'captures/normal_retrieval',ROOT/'captures/storage_integration']:
        for frame in folder.glob('frame_*'):
            for name in ['03_disparity','03_spatial','03_temporal']:
                f=frame/(name+'.npy')
                if not f.exists():continue
                b=np.load(f)
                if b.dtype!=np.uint32:continue
                dest=ROOT/'captures/intermediate_depth/disparity_float32'/folder.name/frame.name;dest.mkdir(parents=True,exist_ok=True)
                b=b.view(np.float32);np.save(dest/(name+'.npy'),b);cv2.imwrite(str(dest/(name+'_scalar.png')),visual(b,1,True))
                corrected.append(dict(original=str(f.relative_to(ROOT)),corrected=str((dest/(name+'.npy')).relative_to(ROOT)),note='IEEE754 reinterpretation of original 32-bit SDK disparity buffer; no depth change'))
    dump(ROOT/'captures/intermediate_depth/disparity_interpretation.json',corrected)
    # Exact grayscale used by save_masked_and_cropped (including uint16 arithmetic).
    grayscale_checks=[]
    for f in [HIST/'refine_only_median_depth_filter_depth_masked.npy',NORMAL/'refine_only_median_depth_filter_depth_masked.npy']+list((ROOT/'captures').rglob('07_pointcloud_input_roi_proxy.npy')):
        a=np.load(f);v=a[a>0];g=np.zeros(a.shape,np.uint8)
        if v.size:
            lo,hi=int(v.min()),int(v.max())
            g[a>0]=((a[a>0]-lo)*255//max(1,hi-lo)).astype(np.uint8)
        if f.parent in [HIST,NORMAL]:
            name='historical_storage' if f.parent==HIST else 'historical_retrieval'
            cv2.imwrite(str(ROOT/'figures'/f'{name}_exact_masked_grayscale.png'),g)
            old=cv2.imread(str(f.with_name(f.stem+'_vis.png')),0)
            grayscale_checks.append(dict(condition=name,exact=bool(np.array_equal(g,old))))
        else:
            cv2.imwrite(str(f.with_name(f.stem+'_existing_grayscale.png')),g)
            np.save(f.with_name(f.stem+'_meters.npy'),a.astype(float)*.0010000000474974513)
    dump(ROOT/'evidence/grayscale_visualization_validation.json',grayscale_checks)
    # Late stability and missing-pixel change, in aligned RGB coordinates.
    late=[]
    for runpath in (ROOT/'captures').rglob('run.json'):
        p=runpath.parent
        if not (p/'frame_t5/02_aligned.npy').exists() or not (p/'frame_t10/02_aligned.npy').exists():continue
        a=np.load(p/'frame_t5/02_aligned.npy');b=np.load(p/'frame_t10/02_aligned.npy');m=roi(a.shape)
        v=m&(a>0)&(b>0)&(a<65535)&(b<65535);d=(b.astype(float)-a.astype(float))*.001
        late.append(dict(condition=str(p.relative_to(ROOT/'captures')),roi='manual book interior',common_pixels=int(v.sum()),median_depth_t5_m=float(np.median(a[m&(a>0)&(a<65535)])*.001),median_depth_t10_m=float(np.median(b[m&(b>0)&(b<65535)])*.001),mean_absolute_difference_m=float(np.abs(d[v]).mean()) if v.any() else None,median_absolute_difference_m=float(np.median(np.abs(d[v]))) if v.any() else None,temporal_two_sample_std_mean_m=float((np.abs(d[v])/2).mean()) if v.any() else None))
    csvsave('late_book_roi_stability.csv',late)
    final_inventory=ROOT/'evidence/camera_after_exact.json'
    if not final_inventory.exists():final_inventory=ROOT/'evidence/camera_after.json'
    aa=json.loads((ROOT/'evidence/camera_before.json').read_text());bb=json.loads(final_inventory.read_text())
    restoration=[]
    for sa,sb in zip(aa[0]['sensors'],bb[0]['sensors']):
        differences={k:[v.get('value'),sb['options'].get(k,{}).get('value')] for k,v in sa['options'].items() if v.get('value')!=sb['options'].get(k,{}).get('value')}
        restoration.append(dict(sensor=sa['name'],differences=differences,all_values_equal=not differences))
    dump(ROOT/'evidence/camera_restoration_validation.json',restoration)
    overview=[]
    for r in (ROOT/'captures').rglob('run.json'):
        d=json.loads(r.read_text()); row=dict(condition=str(r.parent.relative_to(ROOT/'captures')),streams=json.dumps(d.get('streams')),status=d['status'],depth_scale=d.get('depth_scale'),restore_errors=json.dumps(d.get('restore_errors')),colorizer='Jet; histogram equalization on; configured min=0 max=6 m',common_visualization='TURBO fixed 0.1-1.0 m')
        for sensor in d.get('sensors',[]):
            if sensor['name']=='Stereo Module':
                for k in ['Visual Preset','Laser Power','Emitter Enabled','Exposure','Enable Auto Exposure','Gain','Depth Units']:row[k]=sensor['options'].get(k,{}).get('value')
        ex=[f['raw'].get('frame_metadata_value.actual_exposure') for f in d.get('records',[])];ex=[x for x in ex if x is not None]
        if ex:row.update(actual_exposure_min_us=min(ex),actual_exposure_max_us=max(ex))
        overview.append(row)
    csvsave('camera_settings_overview.csv',overview)
    dump(ROOT/'evidence/environment_versions.json',{n:importlib.metadata.version(n) for n in ['pyrealsense2','numpy','opencv-python','matplotlib']})
    print(checks);print(restoration)

if __name__=='__main__':main()
