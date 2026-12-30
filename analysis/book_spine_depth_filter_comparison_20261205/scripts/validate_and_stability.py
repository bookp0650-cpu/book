"""Reproducibility, temporal statistics, mask-scope and hole-safety checks."""
from pathlib import Path
import csv,json,hashlib
import numpy as np,cv2
from compare import ROOT,valid,smooth,fill_small,geometry,writecsv

def number(r,k,default=np.nan):
    try:return float(r[k])
    except (KeyError,ValueError,TypeError):return default

def main():
    dr=list(csv.DictReader(open(ROOT/'depth_filter_comparison.csv')));gr=list(csv.DictReader(open(ROOT/'geometry_comparison.csv')))
    gi={(r['frame'],r['book'],r['condition']):r for r in gr};di={(r['frame'],r['book'],r['condition']):r for r in dr}
    manifests=json.loads((ROOT/'captures/manifest.json').read_text());byid={m['id']:m for m in manifests};rows=[];motion=[]
    for seq in ['normal_retrieval','storage_integration']:
        frames=sorted([m for m in manifests if m['sequence']==seq],key=lambda m:m['elapsed'])
        for prev,cur in zip(frames[:-1],frames[1:]):
            a=np.load(prev['depth']);b=np.load(cur['depth']);masks=np.load(cur['masks'])['masks'];va=valid(a,prev['scale']);vb=valid(b,cur['scale'])
            ra=cv2.imread(prev['rgb'],0);rb=cv2.imread(cur['rgb'],0);p0=cv2.goodFeaturesToTrack(ra,300,.01,12,mask=np.any(masks,axis=0).astype('uint8')*255)
            p1,ok,err=cv2.calcOpticalFlowPyrLK(ra,rb,p0,None);disp=np.linalg.norm((p1-p0).reshape(-1,2),axis=1)[ok.ravel()>0]
            try:
                ecc,warp=cv2.findTransformECC(ra,rb,np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-6),np.any(masks,axis=0).astype('uint8')*255,5)
                eccdata=dict(ecc_correlation=float(ecc),ecc_dx_px=float(warp[0,2]),ecc_dy_px=float(warp[1,2]))
            except cv2.error as ex:eccdata=dict(ecc_error=str(ex))
            motion.append(dict(sequence=seq,previous=prev['id'],current=cur['id'],tracked=len(disp),lk_median_shift_px=float(np.median(disp)),lk_p95_shift_px=float(np.percentile(disp,95)),**eccdata))
            for bi,mask in enumerate(masks):
                common=mask&va&vb;diff=np.abs(a.astype(float)*prev['scale']-b*cur['scale'])[common]*1000
                for condition in ['A','B','C','D','E','A_clean','F_same_median_global']:
                    key=(cur['id'],str(bi),condition);old=(prev['id'],str(bi),condition);g=gi[key];h=gi[old];d=di[key];e=di[old]
                    target=np.array([number(g,'target_'+k+'_mm') for k in 'xyz']);last=np.array([number(h,'target_'+k+'_mm') for k in 'xyz']);angle=abs(number(g,'roll_deg')-number(h,'roll_deg'))%180;angle=min(angle,180-angle)
                    centroid=np.array([number(g,'centroid_'+k) for k in 'xyz']);lc=np.array([number(h,'centroid_'+k) for k in 'xyz'])
                    direction=np.array([number(g,'pc1_'+k) for k in 'xyz']);ld=np.array([number(h,'pc1_'+k) for k in 'xyz'])
                    delta=np.degrees(np.arccos(np.clip(abs(np.dot(direction,ld)),0,1)))
                    vr=number(d,'input_measured_ratio');vprev=number(e,'input_measured_ratio')
                    temporal=(cur['elapsed']-prev['elapsed']>=1.) and vr>=.6 and vprev>=.6 and number(d,'input_abnormal_ratio')<=.01 and number(e,'input_abnormal_ratio')<=.01 and abs(vr-vprev)<=.05 and len(diff)>0 and np.median(diff)<=3 and abs(number(d,'depth_median_mm')-number(e,'depth_median_mm'))<=3 and abs(cur['exposure']/prev['exposure']-1)<=.05
                    rows.append(dict(sequence=seq,book=bi,condition=condition,previous=prev['id'],current=cur['id'],previous_elapsed_s=prev['elapsed'],current_elapsed_s=cur['elapsed'],stable_window=bool(prev['elapsed']>=5),common_raw_pixels=int(common.sum()),raw_pixel_absdiff_median_mm=float(np.median(diff)) if len(diff) else None,raw_pixel_absdiff_p95_mm=float(np.percentile(diff,95)) if len(diff) else None,raw_missing_xor_pixels=int(((va^vb)&mask).sum()),raw_missing_jaccard=float(((~va&~vb)&mask).sum()/max(1,((~va|~vb)&mask).sum())),valid_ratio_change=vr-vprev,depth_median_change_mm=number(d,'depth_median_mm')-number(e,'depth_median_mm'),target_displacement_mm=float(np.linalg.norm(target-last)),centroid_displacement_mm=float(np.linalg.norm(centroid-lc)*1000),roll_change_deg=angle,pc1_angle_change_deg=float(delta),width_change_mm=number(g,'width_mm')-number(h,'width_mm'),two_sample_temporal_pass=bool(temporal),accepted_with_two_sample_demo=bool(temporal and g['spatial_quality_pass']=='True')))
    writecsv(ROOT/'frame_stability.csv',rows);writecsv(ROOT/'evidence/rgb_registration_check.csv',motion)
    # Guardrail tests on a deliberately artificial fixture, not accuracy evidence.
    z=np.full((25,25),.4);mask=np.zeros(z.shape,bool);mask[4:21,4:21]=True
    z[~mask]=.9;raw=np.rint(z/.001).astype(np.uint16);raw[10,10]=0;raw[12,12]=65535;raw[15:19,8:12]=0
    clean=np.where(valid(raw,.001),raw*.001,np.nan);d=smooth(clean,mask);e,filled=fill_small(raw,clean,d,mask)
    other=clean.copy();other[~mask]=.401;d2=smooth(other,mask);e2,f2=fill_small(raw,other,d2,mask)
    assertions=dict(mask_outside_invariant=bool(np.allclose(d,d2,equal_nan=True) and np.allclose(e,e2,equal_nan=True)),zero_not_averaged=bool(abs(d[10,9]-.4)<1e-12),sentinel_not_filled=bool(not np.isfinite(e[12,12])),small_hole_filled=bool(filled[10,10]),large_hole_unfilled=bool(not filled[15:19,8:12].any()),no_chain=bool(np.allclose(fill_small(raw,clean,e,mask)[0],e,equal_nan=True)))
    gap=clean.copy();gap[8:13,11:13]=.43;_,fg=fill_small(raw,gap,smooth(gap,mask),mask);assertions['depth_discontinuity_rejected']=bool(not fg[10,10])
    assertions['nonfinite_invalid']=bool(not valid(np.array([np.nan,np.inf,-np.inf,0,65535]),.001).any())
    assert all(assertions.values()),assertions
    (ROOT/'evidence/filter_guardrail_tests.json').write_text(json.dumps(assertions,indent=2))
    # Compare saved selected-mask metric width against exact pure-function formula.
    regression=[]
    for m in manifests:
        if m['kind']!='already_filtered_control':continue
        p=Path(m['source']);result=json.loads((p/'offline_recognition_result.json').read_text());g=gi[(m['id'],'0','saved_existing')]
        savedheight=result['target_longitudinal']['target_height_m']
        same,_,_=geometry(np.load(m['depth']),cv2.imread(m['mask_png'],0)>0,m['intr'],m['scale'],savedheight)
        regression.append(dict(saved_target_height_m=savedheight,current_default_height_m=m['target_height'],matched_height_target_delta_mm=float(np.linalg.norm(np.array(result['point_3d'])*1000-np.array([same['target_'+k+'_mm'] for k in 'xyz']))),frame=m['id'],saved_width_mm=result['pred_book_width_mm'],computed_width_mm=number(g,'width_mm'),width_delta_mm=number(g,'width_mm')-result['pred_book_width_mm'],saved_roll_deg=float(np.degrees(result['roll_rad'])),computed_roll_deg=number(g,'roll_deg'),target_delta_mm=float(np.linalg.norm(np.array(result['point_3d'])*1000-np.array([number(g,'target_'+k+'_mm') for k in 'xyz'])))))
    (ROOT/'evidence/geometry_regression.json').write_text(json.dumps(regression,indent=2))
    # Distance-bound sensitivity; inspect all mask input values, not just medians.
    ranges=[]
    for m in manifests:
        a=np.load(m['depth']);masks=np.load(m['masks'])['masks'] if 'masks' in m else np.array([cv2.imread(m['mask_png'],0)>0])
        for bi,mask in enumerate(masks):
            for low,high in [(.05,1.),(.1,2.),(.15,3.)]:
                ok=mask&np.isfinite(a)&(a!=0)&(a!=65535)&(a*m['scale']>=low)&(a*m['scale']<=high)
                ranges.append(dict(frame=m['id'],book=bi,low_m=low,high_m=high,retained=int(ok.sum()),median_mm=float(np.median(a[ok])*m['scale']*1000) if ok.any() else None))
    writecsv(ROOT/'evidence/range_sensitivity.csv',ranges)
    # Paired effect against C for exact same book/frame; no GT error claim.
    changes=[]
    for g in gr:
        if g['condition']=='C':continue
        c=gi[(g['frame'],g['book'],'C')]
        changes.append(dict(frame=g['frame'],book=g['book'],kind=g['kind'],condition=g['condition'],width_minus_C_mm=number(g,'width_mm')-number(c,'width_mm'),roll_minus_C_deg=(number(g,'roll_deg')-number(c,'roll_deg')+90)%180-90,target_distance_from_C_mm=float(np.linalg.norm(np.array([number(g,'target_'+k+'_mm') for k in 'xyz'])-np.array([number(c,'target_'+k+'_mm') for k in 'xyz'])))))
    writecsv(ROOT/'evidence/paired_geometry_changes.csv',changes)
    checks={}
    for kind in ['source','input']:
        original=json.loads((ROOT/f'evidence/{kind}_sha256_before.json').read_text());checks[kind]=dict(files=len(original),unchanged=all(Path(p).exists() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original.items()))
    (ROOT/'evidence/integrity_after.json').write_text(json.dumps(checks,indent=2));assert all(c['unchanged'] for c in checks.values())
    print('guardrails',assertions,'regression',regression,'integrity',checks)
if __name__=='__main__':main()
