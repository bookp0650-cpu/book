#!/usr/bin/env python3
"""Independent coordinate construction and saved-artifact integrity checks; offline."""
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
O=Path(__file__).resolve().parent;ROOT=O.parents[1]
def rd(p):return list(csv.DictReader(p.open()))
def j(p):return json.loads(p.read_text())
def rotation(angles):
 r,p,y=angles;cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
 Rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
 Ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
 Rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
 return Rz@Ry@Rx
rows=rd(O/'depth_estimation_all_113.csv');assert len(rows)==113
errors={k:[] for k in ['target_camera_Z_mm','ray_plane_Z_mm','signed_normal_gap_mm','insertion_gap_mm','optical_gap_mm','baseline_command_mm']}
for r in rows:
 H=np.array(json.loads(r['handeye_T_TCP_C_mm']));Rh=H[:3,:3];th=H[:3,3]
 before=np.array(json.loads(r['initial_capture_tcp_pose_mm_rad']));after=np.array(json.loads(r['reaching_actual_tcp_pose_mm_rad']))
 R0=rotation(before[3:])@Rh;Rr=rotation(after[3:])@Rh
 c0=rotation(before[3:])@th+before[:3];cr=rotation(after[3:])@th+after[:3]
 p0=np.array(json.loads(r['initial_point_camera_mm']));pB=R0@p0+c0
 z=(Rr.T@(pB-cr))[2]
 plane=np.array(json.loads(r['initial_plane_n_d_mm']));nB=R0@plane[:3];dB=plane[3]-nB@c0
 q=-Rh.T@th;rayB=Rr@(q/q[2]);zr=-(nB@cr+dB)/(nB@rayB)
 # Orient the base plane to agree with the reported positive-camera-Z normal.
 orient=1 if (Rr.T@nB)[2]>0 else -1;nB*=orient;dB*=orient
 sd=nB@after[:3]+dB;di=-sd/nB[0];do=-sd/(nB@Rr[:,2])
 cor=j(ROOT/r['capture_path']/'tracking/reprojection_y_correction.json')
 ref=j(ROOT/r['capture_path']/'tracking/reference_error_mm.json')
 baseline=math.copysign(1,cor['camera_plus_x_in_robot_y'])*ref['signed_mean_perpendicular_distance_px']*185/ref['camera_fx_px']/abs(math.cos(math.radians(cor['reaching_adjusted_roll_deg'])))
 for k,a,b in [('target_camera_Z_mm',z,r['A_target_point_depth_mm']),('ray_plane_Z_mm',zr,r['B_TCP_ray_plane_depth_mm']),('signed_normal_gap_mm',sd,r['C_signed_point_plane_distance_mm']),('insertion_gap_mm',di,r['D_insertion_direction_clearance_mm']),('optical_gap_mm',do,r['E_optical_axis_clearance_mm']),('baseline_command_mm',baseline,r['saved_command_mm'])]:errors[k].append(abs(a-float(b)))
assert max(max(v) for v in errors.values())<1e-9
integrity=rd(O/'input_integrity.csv');changed=[]
for r in integrity:
 p=ROOT/r['path'];b=p.read_bytes()
 if hashlib.sha256(b).hexdigest()!=r['sha256_before'] or len(b)!=int(r['bytes_before']):changed.append(r['path'])
assert not changed
eh=rd(O/'evidence/source_evidence_hashes.csv')
assert all(hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256'] for r in eh)
sen=rd(O/'correction_sensitivity.csv');assert len(sen)==113*6
assert all(float(r['absolute_difference_from_A_mm'])==0 for r in sen if r['condition']=='A_fixed_185')
assert all(r['action_A']==r['counterfactual_action'] for r in sen)
assert sum(float(r['absolute_difference_from_A_mm'])>.6 for r in sen if r['condition']=='C_attempt_plane_ray' and r['correction_status']=='completed')==1
quality=rd(O/'independent_depth_regions.csv');assert len(quality)==113*5
assert all(r['usable']=='False' and r['representative_depth_mm']=='' for r in quality)
summary=j(O/'summary.json');assert summary['groups']=={'all_113':113,'correction_moved_111':111,'first_attempt_100':100}
assert summary['source_hash_matches']==183 and summary['source_hash_mismatches']==0
png=list((O/'figures').glob('*.png'));pdf=list((O/'figures').glob('*.pdf'));assert len(png)==len(pdf)==8
assert all(p.read_bytes().startswith(b'\x89PNG') for p in png)
assert all(p.read_bytes().startswith(b'%PDF') for p in pdf)
required=['REPORT.md','reaching_offset_analysis.md','tcp_camera_geometry.md','depth_estimation_all_113.csv','depth_statistics.csv','correction_sensitivity.csv','correction_sensitivity_summary.csv','paper_revision_suggestions.md','reproduce.py','README.md']
assert all((O/p).is_file() and (O/p).stat().st_size>0 for p in required)
v={'passed':True,'independent_method':'Explicit Rz Ry Rx, base-space ray-plane intersection, manual Euclidean point-plane distances; not physical measurement',
 'attempt_count':len(rows),'max_errors_mm':{k:max(v) for k,v in errors.items()},'input_files_rehashed':len(integrity),'changed_inputs':changed,'evidence_sources_rehashed':len(eh),
 'source_hash_matches':183,'sensitivity_rows':len(sen),'depth_region_rows':len(quality),'png_count':len(png),'pdf_count':len(pdf),'required_files_present':True}
(O/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
files=[p for p in O.rglob('*') if p.is_file() and 'mplconfig' not in p.parts and p.name!='output_sha256.csv']
with (O/'output_sha256.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader()
 for p in sorted(files):w.writerow({'path':str(p.relative_to(O)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps(v,indent=2))
