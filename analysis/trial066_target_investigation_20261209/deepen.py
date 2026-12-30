#!/usr/bin/env python3
"""Deterministic saved-data sensitivity checks, geometry and provenance."""
import analyze as a
from types import SimpleNamespace
import numpy as np
import cv2,json,csv
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

a.INPUTS.update(json.loads((a.OUT/'input_manifest.json').read_text()))
p=a.TRIALS/'066_20261209_190258_132106_1da8f60644bb/1'
q=a.load(p);t=q['t'];I=q['I'];pts=q['pts'];f=q['f'];d=q['d'];rgb=cv2.cvtColor(a.im(p/'after_init_rgb.png'),cv2.COLOR_BGR2RGB)
cfg=SimpleNamespace(save_flip_code=-1,edge_refine_enabled=True,edge_refine_radius_px=18,edge_refine_min_contrast=7)
ref=a.js(p/'tracking/reference_error_mm.json');fit_saved=a.js(p/'tracking/final_rectangle_fit.json')['rectangle']
tracking=[]
for stem in ['00_start','01_reaching','02_reaching','03_reaching','04_reaching','99_final']:
    m=a.im(p/f'tracking/raw/{stem}_mask.png')>0
    frame=a.im(p/f'tracking/raw/{stem}_rgb.png')
    info=a.js(p/f'tracking/raw/{stem}.json');fit=a.ns['_fit_target_rectangle'](m,info['status'])
    edge=a.ns['_right_edge_display'](fit,cfg,1280,720);slope,inter=a.ns['_line_params'](edge,720)
    ytip=ref['tcp_projection']['uv_display_px'][1];utip=ref['tcp_projection']['uv_display_px'][0]
    gap=(utip-slope*(ytip-359.5)-inter)/np.hypot(1,slope)*185/I['fx']
    tracking.append({'stem':stem,'status':info['status'],'target_inliers':info['target_inliers'],'area':int(m.sum()),'raw_display_slope':slope,'raw_display_mid_intercept':inter,'raw_gap_at_fixed_tcp_mm':gap})
    if stem=='99_final':
        assert np.max(np.abs(np.array(fit['corners_xy_px_original'])-fit_saved['corners_xy_px_original']))<1e-10
        corners=np.asarray(fit['corners_xy_px_original']);ys=719-corners[:,1]
        _,_,seam=a.ns['_refine_display_book_edge'](frame[::-1,::-1],edge,max(480,ys.min()),min(719,ys.max()),cfg)
        assert abs(seam['offset_px']-ref['edge_refinement']['offset_px'])<1e-10
        final_frame=frame; final_mask=m; final_fit=fit
a.csvout('tracking_snapshots.csv',tracking)

original_fit=a.ns['_fit_target_rectangle'](f,'TRACKING')
initial_edge=a.ns['_right_edge_display'](original_fit,cfg,1280,720)
corners=np.asarray(original_fit['corners_xy_px_original']);ys=719-corners[:,1]
_,_,initial_seam=a.ns['_refine_display_book_edge'](cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)[::-1,::-1],initial_edge,max(480,ys.min()),min(719,ys.max()),cfg)
service=a.arr(p/'sam3_service_masks.npz');mask_index=q['r']['selected_mask_index']-1
assert np.array_equal(service['masks'][mask_index],q['m'])
assert np.array_equal(a.im(p/'original_prediction_mask.png')>0,q['m'])
# 00_selected_sam3_mask.png is an annotated RGB overlay, not a binary mask.
selection=a.js(p/'tracking/tracking_summary.json')['selection']
assert selection['mask_index']==mask_index
assert np.array_equal(a.arr(p/'after_init_depth_raw.npy'),d)

# Longitudinal height sensitivity: keep the same retained points; substitute only direction.
axism=np.r_[q['r']['mask_pca_axis_uv'],0.];axiso=np.r_[q['r']['ocr_axis_uv'],0.]
sensitivity={}
for name,axis,points in [('saved_3d_pca',t['book_up_vector'],pts),('mask_xy_axis',axism,pts),('ocr_xy_axis',axiso,pts),('plane_complete_mask',a.ns['pca_axes_fix_dir'](q['planepts'])[1],q['planepts']),('no_ransac',a.ns['pca_axes_fix_dir'](a.xyz(np.column_stack(np.where(q['df']>0))[:,::-1],q['df'][q['df']>0]*I['depth_scale'],I))[1],a.xyz(np.column_stack(np.where(q['df']>0))[:,::-1],q['df'][q['df']>0]*I['depth_scale'],I))]:
    tt=a.ns['find_target_point_longitudinal'](points,axis,target_height_m=.09)
    sensitivity[name]=dict(tt)
    if tt.get('ok'):sensitivity[name]['target_uv_float']=a.uv_of(np.asarray(tt['target_m']).reshape(1,3),I)[0]

# Missing-band distributions, same-row edge distance and lower-percentile geometry.
records=[]
for v in range(int(np.where(f)[0].min()),int(np.where(f)[0].max())+1):
    xs=np.flatnonzero(f[v]);
    if not len(xs):continue
    records.append({'v':v,'mask_n':len(xs),'u_left':int(xs[0]),'u_right':int(xs[-1]),'median_keep_n':int((q['df'][v]>0).sum()),'ransac_n':int(q['post'][v].sum()),'z_left':int(d[v,xs[0]]),'n_531':int(np.sum(d[v,xs]==531))})
a.csvout('trial066_row_depth_counts.csv',records)
missing_rows=[r['v'] for r in records if r['median_keep_n']==0]
band_depth={}
for b in (3,5,8):
    uv=q['alluv'][abs(q['hplane']-90)<=b];vs=d[uv[:,1],uv[:,0]]
    band_depth[str(b)]=dict(zip(*[x.tolist() for x in np.unique(vs,return_counts=True)]))
plane=q['plane'];bookup=np.asarray(t['book_up_vector']);origin=np.asarray(t['origin_m']);bottom=t['bottom_longitudinal_m']
u=q['left'];v=q['v'];edge_same=a.xyz(np.array([[u,v]]),np.array([t['target_xyz_m'][2]]),I)[0]
ray=a.xyz(np.array([[u,v]]),np.ones(1),I)[0];edge_plane=ray*(-plane[3]/(ray@plane[:3]))
# Intersection of mask's fitted left line, saved RANSAC plane, and h=90 plane.
corn=np.asarray(original_fit['corners_xy_px_original']);slope=(corn[3,0]-corn[0,0])/(corn[3,1]-corn[0,1]);inter=corn[0,0]-slope*corn[0,1]
# raw u = slope*v+inter -> fx X - slope*fy Y + (cx-slope*cy-inter) Z = 0.
row=np.array([I['fx'],-slope*I['fy'],I['ppx']-slope*I['ppy']-inter])
edge90=np.linalg.solve(np.vstack([plane[:3],bookup,row]),np.array([-plane[3],bottom+.09+origin@bookup,0.]))

reach=q['reach'];target_robot=q['tj']['xyz_mm'];capture_pose=reach['approach_pose_before_motion'];actual_pose=reach['actual_tcp_pose_after_motion']
hand=a.js(a.ROOT/'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json');T=np.asarray(hand['T_cam_tcp'])
Rcap=Rotation.from_euler('xyz',capture_pose[3:]).as_matrix();Rfinal=Rotation.from_euler('xyz',actual_pose[3:]).as_matrix()
def base(pt):return np.asarray(capture_pose[:3])+1000*(Rcap@(T[:3,:3]@pt+T[:3,3]))
reconstructed_robot=base(np.array(t['target_xyz_m']));assert np.max(abs(reconstructed_robot-target_robot))<1e-6
def offsets(y,roll):
    cy=.0056*y+.4879
    if -300<=y<=-200:cy+=-1.5*(1-((y+250)/50)**2)
    cy+=(4.1523*roll+.3206)/np.cos(roll)
    return np.array([-15+7e-5*y*y+.0691*y+18.852,cy,0.])
roll=np.radians(q['summary']['roll_deg']); current_off=offsets(target_robot[1],roll)
counter={}
for label,point in [('same_row_same_depth_mask_edge',edge_same),('same_row_plane_mask_edge',edge_plane),('90mm_plane_fitted_mask_edge',edge90)]:
    bp=base(point);new_off=offsets(bp[1],roll)
    counter[label]={'camera_xyz_m':point,'raw_uv':a.uv_of(point[None],I)[0],'base_target_difference_mm':bp-reconstructed_robot,'offset_change_mm':new_off-current_off,'commanded_xyz_difference_mm':bp+new_off-(reconstructed_robot+current_off)}
cos=abs(np.cos(roll));raw=ref['raw_signed_gap_mm'];final=ref['signed_mean_perpendicular_distance_mm']
causal={'reconstructed_robot_target_mm':reconstructed_robot,'saved_robot_target_mm':target_robot,'camera_x_base_y_at_reaching':float((Rfinal@T[:3,:3]@np.array([1,0,0]))[1]),'empirical_offset_mm':current_off,
 'raw_gap_mm':raw,'seam_extra_gap_mm':final-raw,'final_gap_mm':final,'raw_command_dy_mm':raw/cos,'final_command_dy_mm':final/cos,'cos_extra_mm':final/cos-final,'counterfactuals_geometry_only':counter,'initial_seam':initial_seam,'initial_fitted_mask':original_fit,'final_seam_reproduced':seam,'missing_median_rows':missing_rows,'plane_band_depth_histogram':band_depth,'sensitivity':sensitivity}
a.dump('causal_and_sensitivity.json',causal)

# Initial RGB boundary diagnostic: same seam detector, not a GT annotation.
fig,axs=plt.subplots(1,3,figsize=(14,8))
for ax in axs:
    ax.imshow(rgb);ax.set_xlim(998,1055);ax.set_ylim(310,120);ax.set_xlabel('raw camera u [px]');ax.set_ylabel('raw camera v [px]')
axs[0].set_title('Unannotated RGB / visible seam')
axs[1].contour(f,levels=[.5],colors=['lime'],linewidths=1);axs[1].set_title('SAM3 contour (green)')
vs=np.arange(120,311);sl,bi=initial_seam['raw_line_x_of_y']; rawx=1279-(sl*((719-vs)-359.5)+bi)
axs[2].plot(rawx,vs,c='yellow',label='fitted mask edge');axs[2].plot(rawx-initial_seam['offset_px'],vs,c='cyan',label='offline RGB dark seam')
axs[2].scatter(q['u'],q['v'],c='red',marker='x',s=70,label='selected target');axs[2].scatter(q['left'],q['v'],c='lime',marker='+',s=70,label='same-row mask edge');axs[2].set_title('Seam is an image proxy, not physical GT');axs[2].legend(fontsize=8)
a.savefig('09_initial_mask_vs_rgb_seam.png')

# Native stage losses in image coordinates, zoom, with numbers at the actual edge.
fig,axs=plt.subplots(1,4,figsize=(17,6))
for ax,(name,mask) in zip(axs,[('SAM3 mask',f),('saved depth = 531',f&(d==531)),('after median +/-30',q['df']>0),('after RANSAC',q['post'])]):
    a.overlay(ax,rgb,mask,(1,.1,.1) if '531' in name else (0,1,0),.6);ax.set_xlim(1005,1055);ax.set_ylim(250,180);ax.set_title(name);ax.scatter(q['u'],q['v'],c='yellow',marker='x',s=60);ax.scatter(q['left'],q['v'],c='cyan',marker='+',s=60);ax.set_xlabel('raw camera u');ax.set_ylabel('raw camera v')
a.savefig('07_local_loss_chain.png')
fig,axs=plt.subplots(1,3,figsize=(16,7))
for ax,stem in zip(axs,['00_start','02_reaching','99_final']):
    frame=a.im(p/f'tracking/raw/{stem}_rgb.png');m=a.im(p/f'tracking/raw/{stem}_mask.png')>0
    a.overlay(ax,cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)[::-1,::-1],m[::-1,::-1],(0,1,0),.25)
    fit=a.ns['_fit_target_rectangle'](m,'TRACKING');edge=a.ns['_right_edge_display'](fit,cfg,1280,720);ax.plot(edge[:,0],edge[:,1],c='yellow',lw=1.4)
    ys,xs=np.where(m[::-1,::-1]);ax.set_xlim(xs.min()-40,xs.max()+40);ax.set_ylim(719,max(0,ys.min()-15));ax.set_title(stem+' (180-degree display)')
    if stem=='99_final':
        slope,b0=ref['edge_refinement']['raw_line_x_of_y']; y=np.arange(480,720);ax.plot(slope*(y-359.5)+b0+seam['offset_px'],y,c='cyan',label='dark seam');ax.legend()
a.savefig('08_tracking_mask_and_edges.png')

# Hash all files in the two named 066 trees and compare their copies.
original=a.ROOT/q['row']['original_capture_path'];both={};differences=[]
for rel in sorted({str(x.relative_to(p)) for x in p.rglob('*') if x.is_file()}|{str(x.relative_to(original)) for x in original.rglob('*') if x.is_file()}):
    pair=[]
    for root in (p,original):
        pp=root/rel;pair.append(a.sha(a.note(pp)) if pp.is_file() else None)
    both[rel]=pair
    if pair[0]!=pair[1]:differences.append(rel)
a.dump('trial066_copy_comparison.json',{'files':len(both),'differences':differences,'sha256_trial_original':both})
a.dump('input_manifest.json',a.INPUTS)
print(json.dumps({k:v for k,v in causal.items() if k not in ['sensitivity','initial_fitted_mask','missing_median_rows']},default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x,indent=2))
print('sensitivity',[(k,v.get('candidate_count'),v.get('target_uv_float'),v.get('selected_height_from_bottom_m')) for k,v in sensitivity.items()]);print('missing rows',missing_rows);print('copy differences',differences)
