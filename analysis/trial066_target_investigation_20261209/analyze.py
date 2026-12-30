#!/usr/bin/env python3
"""Saved-data audit only. No robot/camera/inference imports; writes only beside this file.
Reconstruct exact PCA input from saved PLY UVs and saved integer depth, avoiding
PLY's six-decimal coordinate quantization. RANSAC is NOT rerun.
"""
from pathlib import Path
import ast, csv, hashlib, json, sys
from types import SimpleNamespace
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
SRC=ROOT/'detection/pro_handbook/sam_py_demo'
TRIALS=ROOT/'captures/thesis/manip_100test/trials'
INPUTS={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def note(p):
    p=Path(p); INPUTS[str(p.relative_to(ROOT))]={'size':p.stat().st_size,'sha256':sha(p)}; return p
def js(p): return json.loads(note(p).read_text()) if p.exists() else {}
def arr(p): return np.load(note(p),allow_pickle=False)
def im(p): return cv2.imread(str(note(p)),cv2.IMREAD_UNCHANGED)
def dump(name,obj):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=conv)+'\n')
def pure(path,names,ns):
    tree=ast.parse(note(path).read_text()); nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+nodes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),ns)
ns={'np':np,'cv2':cv2}
pure(SRC/'modules/pca_vector.py',['pca_axes_fix_dir'],ns)
pure(SRC/'modules/grip_point.py',['find_target_point_longitudinal'],ns)
pure(ROOT/'captures/thesis/manip_100test/script/experiment_tracking.py',['_gray','_robust_line_slope','_fit_target_rectangle','_right_edge_display','_line_params','_line_x_at_y','_refine_display_book_edge'],ns)

def xyz(uv,z,I):
    return np.column_stack(((uv[:,0]-I['ppx'])/I['fx']*z,(uv[:,1]-I['ppy'])/I['fy']*z,z))
def uv_of(pts,I):return np.column_stack((pts[:,0]/pts[:,2]*I['fx']+I['ppx'],pts[:,1]/pts[:,2]*I['fy']+I['ppy']))
def load(p):
    r=js(p/'sam3_refined_sam2_width_result.json'); t=r['target_longitudinal']; I=js(p/'camera_intrinsics.json')
    m=im(p/'selected_mask_raw.png')>0; f=im(p/'selected_mask_refined.png')>0
    d=arr(p/'after_init_depth.npy'); df=arr(p/'refine_only_median_depth_filter_depth_masked.npy')
    ply=note(p/'pointcloud_sent_to_pca.ply'); lines=ply.read_text().splitlines(); skip=lines.index('end_header')+1
    pp=np.loadtxt(lines[skip:],usecols=(0,1,2)); uv=np.rint(uv_of(pp,I)).astype(int)
    pts=xyz(uv,df[uv[:,1],uv[:,0]].astype(float)*I['depth_scale'],I)
    assert np.max(abs(pp-pts))<0.000000501
    assert len(np.unique(uv,axis=0))==len(uv)
    post=np.zeros_like(m);post[uv[:,1],uv[:,0]]=True
    assert np.all((df>0)[post])
    mean,pc1,pc2=ns['pca_axes_fix_dir'](pts)
    target=ns['find_target_point_longitudinal'](pts,pc1,target_height_m=t['target_height_m'])
    assert target['candidate_count']==t['candidate_count']
    assert np.max(abs(target['target_m']-t['target_xyz_m']))<1e-12
    assert np.max(abs(target['book_up_vector']-t['book_up_vector']))<1e-12
    assert abs(target['selected_height_from_bottom_m']-t['selected_height_from_bottom_m'])<1e-12
    med=int(np.median(d[f & (d>0)])); expected=np.where(f & (d>=med-30)&(d<=med+30),d,0)
    assert np.array_equal(expected,df)
    def heights(points):return ((points-np.array(t['origin_m']))@np.array(t['book_up_vector'])-t['bottom_longitudinal_m'])*1000
    stages={'raw_mask':m,'refined_mask':f,'valid_depth':f&(d>0),'median_range':df>0,'ransac':post}
    stage_counts={};stage_bands={}
    for name,mask in stages.items():
        stage_counts[name]=int(mask.sum())
        vu=np.column_stack(np.where(mask & (d>0)))[:,::-1]
        hh=heights(xyz(vu,d[vu[:,1],vu[:,0]].astype(float)*I['depth_scale'],I))
        stage_bands[name]={str(b):int(np.sum(abs(hh-t['target_height_m']*1000)<=b)) for b in (3,5,8)}
    h=heights(pts);cand=abs(h-t['target_height_m']*1000)<=t['used_tolerance_m']*1000 if t['used_tolerance_m'] is not None else abs(h-t['target_height_m']*1000)<=target['nearest_distance_m']*1000+0.5
    u,v=t['target_uv']; left=int(np.flatnonzero(f[v])[0]); right=int(np.flatnonzero(f[v])[-1]);gap=u-left
    # Plane-imputed coordinates are diagnostic reference geometry, NOT measurements.
    alluv=np.column_stack(np.where(f))[:,::-1]; plane=np.array(r['depth_flattening']['normal_ransac']['plane_model'])
    rays=xyz(alluv,np.ones(len(alluv)),I); zplane=-plane[3]/(rays@plane[:3]); planepts=rays*zplane[:,None]
    hplane=heights(planepts); plane_bands={}; edge_bands={}
    edge=np.zeros_like(f)
    for y in np.flatnonzero(f.any(axis=1)):
        x=np.flatnonzero(f[y])[0];edge[y,x:x+3]=f[y,x:x+3]
    for b in (3,5,8):
        bmask=np.zeros_like(f); vu=alluv[abs(hplane-90)<=b];bmask[vu[:,1],vu[:,0]]=True
        plane_bands[str(b)]={name:int((mask&bmask).sum()) for name,mask in stages.items()}
        edge_bands[str(b)]={name:int((mask&bmask&edge).sum()) for name,mask in stages.items()}
    a=js(p/'attempt_result.json'); row=a.get('row',{}); ref=js(p/'tracking/reference_error_mm.json'); reach=js(p/'experiment_tcp_reaching.json'); tj=js(p/'experiment_tcp_target.json')
    summary={'trial':p.parent.name.split('_')[0],'attempt':p.name,'path':str(p.relative_to(ROOT)),'title':r.get('query'),
      'width_mm':r['pred_book_width_mm'],'roll_deg':tj.get('adjusted_roll_deg'), 'target_u':u,'target_v':v,
      **stage_counts,'valid_depth_ratio':float((f&(d>0)).sum()/f.sum()),'median_raw':med,
      'median_removed':int((f&(d>0)&(df==0)).sum()),'ransac_removed':int((df>0).sum()-post.sum()),
      'band3':stage_bands['ransac']['3'],'band5':stage_bands['ransac']['5'],'band8':stage_bands['ransac']['8'],
      'candidate_count':t['candidate_count'],'tolerance_mm':None if t['used_tolerance_m'] is None else t['used_tolerance_m']*1000,
      'fallback':t['fallback_method'],'height_mm':t['selected_height_from_bottom_m']*1000,'height_error_mm':(t['selected_height_from_bottom_m']-t['target_height_m'])*1000,
      'mask_left_u_at_target':left,'mask_right_u_at_target':right,'target_inset_px':gap,'target_inset_mm_same_z':gap*t['target_xyz_m'][2]*1000/I['fx'],
      'raw_gap_mm':ref.get('raw_signed_gap_mm'),'refined_gap_mm':ref.get('signed_mean_perpendicular_distance_mm'),
      'commanded_delta_y_mm':row.get('commanded_delta_y_mm'),'correction_status':row.get('correction_status'),
      'program_status':row.get('program_status'),'book_y_mm':tj.get('xyz_mm',[None]*3)[1],
      'pca_xy_tilt_deg':t['book_tilt_camera_xy_deg'],'mask_xy_tilt_deg':float(np.degrees(np.arctan2(r['mask_pca_axis_uv'][0],r['mask_pca_axis_uv'][1]))),
      'reproduced':True}
    return locals()

def csvout(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def cropax(ax,data,title,pad=30):
    y,x=np.where(data['f']);ax.set_xlim(x.min()-pad,x.max()+pad);ax.set_ylim(y.max()+15,y.min()-15)
    ax.set_title(title,fontsize=10);ax.set_xlabel('raw camera u [px]');ax.set_ylabel('raw camera v [px]')
def overlay(ax,rgb,mask,color,alpha=.65):
    ax.imshow(rgb); rgba=np.zeros((*mask.shape,4));rgba[mask]=[*color,alpha];ax.imshow(rgba)
def savefig(name):plt.savefig(OUT/name,dpi=180,bbox_inches='tight');plt.close()
def visualize(q):
    p=q['p'];rgb=cv2.cvtColor(im(p/'after_init_rgb.png'),cv2.COLOR_BGR2RGB);q['rgb']=rgb
    fig,axs=plt.subplots(1,3,figsize=(15,6))
    axs[0].imshow(rgb);axs[0].set_title('Original saved RGB (unrotated)')
    overlay(axs[1],rgb,q['m'],(0,1,0),.35);cropax(axs[1],q,'SAM3 selected mask')
    overlay(axs[2],rgb,q['f'],(0,1,1),.35);cropax(axs[2],q,'Refined mask: identical, removed = 0')
    savefig('01_rgb_masks.png')
    fig,axs=plt.subplots(1,3,figsize=(13,6))
    dep=np.ma.masked_where(~q['f'],q['d']);v=axs[0].imshow(dep,cmap='turbo',vmin=390,vmax=540);cropax(axs[0],q,'Saved depth [Z16 ~ mm]');fig.colorbar(v,ax=axs[0],shrink=.7)
    cat=np.zeros(q['f'].shape,int);cat[q['f']]=1;cat[q['f']&(q['d']==0)]=2;cat[q['f']&(q['d']>0)&(q['df']==0)]=3;cat[(q['df']>0)&~q['post']]=4
    from matplotlib.colors import ListedColormap
    axs[1].imshow(rgb);axs[1].imshow(np.ma.masked_where(cat==0,cat),cmap=ListedColormap(['none','#36b96b','#000000','#f64242','#c235d4']),vmin=0,vmax=4,alpha=.8);cropax(axs[1],q,'Green retained / red depth-range removed\npurple RANSAC removed / black zero (none)')
    axs[2].hist(q['d'][q['f']],bins=np.arange(280,541),color='#3697c5');axs[2].axvspan(q['med']-30,q['med']+30,color='green',alpha=.15);axs[2].set_xlabel('Saved depth [Z16]');axs[2].set_ylabel('pixel count');axs[2].set_title('Median +/-30 gate; 531 and 287 excluded')
    savefig('02_depth_distribution_and_losses.png')
    fig,axs=plt.subplots(1,5,figsize=(17,6))
    for ax,(name,mask) in zip(axs,q['stages'].items()):
        overlay(ax,rgb,mask,(0,1,0));cropax(ax,q,f'{name}: {mask.sum()}')
    savefig('03_stage_reprojections.png')
    fig,axs=plt.subplots(1,2,figsize=(12,8))
    # Project 90 mm plane intersection with saved RANSAC plane to show missing band.
    hm=np.full(q['f'].shape,np.nan);hm[q['alluv'][:,1],q['alluv'][:,0]]=q['hplane']
    for ax in axs:
        ax.imshow(rgb);ax.contour(q['f'],levels=[.5],colors=['lime'],linewidths=.7)
        ax.contour(hm,levels=[82,87,90,93,98],colors=['orange','cyan','white','cyan','orange'],linewidths=1)
        uv=q['uv'][q['cand']];ax.scatter(uv[:,0],uv[:,1],s=35,facecolors='none',edgecolors='magenta',label='8 actual candidates')
        ax.scatter(*q['t']['target_uv'],s=90,c='red',marker='x',label='selected (1040,233)')
        ax.scatter(q['left'],q['v'],s=80,c='yellow',marker='+',label='mask edge at selected row')
    cropax(axs[0],q,'Saved RANSAC plane reference: white 90 mm\ncyan +/-3; orange +/-8; green mask')
    axs[1].set_xlim(1005,1058);axs[1].set_ylim(250,185);axs[1].grid(alpha=.25);axs[1].legend(fontsize=8,loc='lower left');axs[1].set_title('Depth dropout region and candidate detail')
    savefig('04_height_bands_and_8_candidates.png')
    fig,axs=plt.subplots(1,2,figsize=(12,7))
    axs[0].imshow(rgb);axs[0].scatter(q['left'],q['v'],c='yellow',marker='+',s=100);axs[0].scatter(q['u'],q['v'],c='red',s=30);cropax(axs[0],q,'Unrotated: select LEFT edge (camera -X)')
    axs[1].imshow(rgb[::-1,::-1]);axs[1].scatter(1279-q['left'],719-q['v'],c='yellow',marker='+',s=100);axs[1].scatter(1279-q['u'],719-q['v'],c='red',s=30)
    ys,xs=np.where(q['f']);axs[1].set_xlim(1279-xs.max()-30,1279-xs.min()+30);axs[1].set_ylim(719-ys.min()+15,719-ys.max()-15);axs[1].set_title('180-degree display: select RIGHT edge')
    savefig('05_orientation_and_intended_edge.png')

def main():
    summaries=[];errors=[]; selected=None; stage_rows=[]
    for parent in sorted(TRIALS.glob('*_*')):
        if not parent.name[:3].isdigit() or not 1<=int(parent.name[:3])<=66:continue
        for p in sorted(parent.iterdir()):
            if not p.is_dir() or not p.name.isdigit():continue
            if not (p/'sam3_refined_sam2_width_result.json').exists():errors.append({'path':str(p),'error':'recognition result missing'});continue
            try:q=load(p)
            except Exception as e:errors.append({'path':str(p),'error':repr(e)});continue
            summaries.append(q['summary'])
            for stage,counts in q['stage_bands'].items():
                stage_rows.append({'trial':q['summary']['trial'],'attempt':p.name,'stage':stage,'total_count':q['stage_counts'][stage],'band3':counts['3'],'band5':counts['5'],'band8':counts['8']})
            if parent.name=='066_20261209_190258_132106_1da8f60644bb' and p.name=='1':selected=q
    assert selected is not None
    csvout('all_attempts_comparison.csv',summaries);csvout('all_stage_band_counts.csv',stage_rows);dump('scan_errors.json',errors)
    q=selected;visualize(q)
    csvout('trial066_candidates.csv',[{'u':int(uv[0]),'v':int(uv[1]),'x_m':pt[0],'y_m':pt[1],'z_m':pt[2],'height_mm':hh,'selected':bool(np.array_equal(uv,q['t']['target_uv']))} for uv,pt,hh in zip(q['uv'][q['cand']],q['pts'][q['cand']],q['h'][q['cand']])])
    detail={'summary':q['summary'],'stage_counts':q['stage_counts'],'measured_height_band_counts_same_saved_axis':q['stage_bands'],'plane_reference_band_counts':q['plane_bands'],'plane_reference_left_3px_band_counts':q['edge_bands'],'target_reproduction':q['target'], 'depth_histogram':dict(zip(*[v.tolist() for v in np.unique(q['d'][q['f']],return_counts=True)]))}
    dump('trial066_evidence.json',detail)
    # Normal comparisons ranked by width, tilt, image location (transparent heuristic).
    normal=[s for s in summaries if s['trial']!='066' and s['program_status']=='success' and s['target_inset_px']<=2 and s['fallback']=='primary_band']
    for s in normal:s['similarity_cost']=abs(s['width_mm']-q['summary']['width_mm'])/5+abs(s['roll_deg']-q['summary']['roll_deg'])/5+abs(s['target_u']-q['u'])/200
    normal.sort(key=lambda s:s['similarity_cost']);chosen=normal[:3]
    dump('normal_selection.json',chosen)
    fig,axs=plt.subplots(2,4,figsize=(15,10))
    for col,s in enumerate([q['summary']]+chosen):
        c=q if col==0 else load(ROOT/s['path']);rgb=cv2.cvtColor(im(c['p']/'after_init_rgb.png'),cv2.COLOR_BGR2RGB)
        for row in range(2):
            mask=c['f'] if row==0 else c['post'];overlay(axs[row,col],rgb,mask,(0,1,0),.5)
            axs[row,col].scatter(*c['t']['target_uv'],c='red',s=35,marker='x');cropax(axs[row,col],c,f"{s['trial']} A{s['attempt']} {'mask' if row==0 else 'PCA points'}\nN={s['candidate_count']}; band={s['tolerance_mm']}mm; inset={s['target_inset_px']}px")
            axs[row,col].set_ylim(c['v']+65,c['v']-65)
    savefig('06_normal_comparison.png')
    # Keep source provenance for all relevant paths; source functions themselves never imported.
    for rel in ['captures/thesis/manip_100test/script/retrieval_100test_worker.py','captures/thesis/manip_100test/script/experiment_recognition.py','captures/thesis/manip_100test/script/experiment_arm.py','captures/thesis/manip_100test/script/experiment_runtime.py','detection/pro_handbook/sam_py_demo/get_book_points.py','detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py','detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py','detection/pro_handbook/sam_py_demo/sam3_mask_refinement.py','xarm7/control/xarm7.py','xarm7/control/robot_base_coordinate.py','xarm7/control/tracking.py','xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json','captures/thesis/manip_100test/results.csv','captures/thesis/manip_100test/attempts.csv']:
        note(ROOT/rel)
    dump('input_manifest.json',INPUTS)
    print(json.dumps({'attempts':len(summaries),'errors':errors,'trial066':q['summary'],'bands':q['stage_bands'],'plane_bands':q['plane_bands'],'edge_bands':q['edge_bands'],'normal':[(s['trial'],s['attempt']) for s in chosen]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
