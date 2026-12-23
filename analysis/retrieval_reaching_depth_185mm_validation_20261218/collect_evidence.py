#!/usr/bin/env python3
"""Read-only source/history extraction. No project modules or hardware imports."""
from pathlib import Path
import csv, hashlib, json, subprocess
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
S='captures/thesis/manip_100test/script/formal75/'
R='captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
E=OUT/'evidence';E.mkdir(exist_ok=True)
spec={
 R+'_runtime/launch.py':[(1,250)],
 R+'_runtime/snapshot_provenance.json':[(1,150)],
 R+'/experiment_conditions.json':[(1,132),(300,490)],
 S+'retrieval_100test_worker.py':[(390,465),(630,710),(790,965)],
 S+'experiment_width.py':[(1,105)],
 S+'experiment_median.py':[(400,490)],
 S+'experiment_recognition.py':[(1,140)],
 S+'experiment_tracking.py':[(20,65),(550,600),(680,715),(1010,1045),(1140,1220)],
 S+'experiment_arm.py':[(460,495)],
 'detection/pro_handbook/sam_py_demo/modules/grip_point.py':[(1,140)],
 'xarm7/control/robot_base_coordinate.py':[(20,155)],
 'xarm7/control/xarm7.py':[(185,200),(385,405),(455,470),(570,595),(660,820),(835,860)],
 'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json':[(1,300)],
 'xarm7/tcp_calib_logs/tcp_pivot_result.json':[(1,300)],
 'xarm7/calibration/tcp_pivot_calibration.py':[(105,125),(340,370)],
 'xarm7/calibration/handeye_capture_charuco_5x7.py':[(270,285)],
 'xarm7/calibration/charuco_reaching_realsense_depth.py':[(200,225)],
 'xarm7/calibration/calibration_valid_pnp_charco_roop.py':[(200,225)],
 'xarm7/calibration/charuco_single_board_reaching_eval_live_base_compact_uv_mm_rad_with_z.csv':[(1,60)],
}
hashes=[];parts=[]
for rel,ranges in spec.items():
 p=ROOT/rel
 if not p.exists():parts.append(f'UNAVAILABLE: {rel}');continue
 b=p.read_bytes();h=hashlib.sha256(b).hexdigest();hashes.append({'path':rel,'sha256':h})
 lines=b.decode(errors='replace').splitlines();parts.append(f'\nFILE: {rel}\nSHA256: {h}')
 for lo,hi in ranges:
  parts.append('\n'.join(f'{i}: {lines[i-1]}' for i in range(lo,min(hi,len(lines))+1)))
(E/'numbered_source_excerpts.txt').write_text('\n'.join(parts)+'\n')
commands=[
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','-S','DISTANCE_CONVERSION_DEPTH_MM','--','xarm7/control/tracking.py'],
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','-S','DISTANCE_CONVERSION_DEPTH_MM','--','xarm7/control'],
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','-S','x_offset_mm = -15','--','xarm7/control/xarm7.py'],
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','-S','0.0691','--','xarm7/control/xarm7.py'],
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','-S','178.2','--','xarm7/calibration'],
 ['git','log','--all','--format=%H %ad %s','--date=iso-strict','--','xarm7/tcp_calib_logs/tcp_pivot_result.json'],
 ['git','show','fb593ed939ad088ad9313951312c15f492e3757d:xarm7/control/tracking.py'],
 ['rg','--files','-g','*.step','-g','*.stp','-g','*.STL','-g','*.stl','-g','*.FCStd','-g','*.urdf','-g','*spec*.md','-g','*寸法*','-g','!**/backups/**','-g','!**/backup/**','xarm7','Dynamixel_win_pro_hand_book'],
]
terms=['185','0.185','177.9','178','7 mm','0.007','15 mm','x_offset','fixed_depth','conversion_depth','reaching offset','TCP offset','カメラと爪先の距離','背表紙までの距離']
for term in terms:
 commands.append(['rg','-n','-i','-F',term,'-g','*.py','-g','*.md','-g','*.yaml','-g','!**/xarm_ros2/**','-g','!**/backup*/**','-g','!**/venv/**','-g','!**/.venv/**',
                  S,'xarm7/control','xarm7/calibration','Dynamixel_win_pro_hand_book/config','analysis/retrieval_seam_d0_audit_20261218/REPORT.md','analysis/retrieval_y_correction_diagnosis_20261217/REPORT.md'])
outputs=[]
for cmd in commands:
 run=subprocess.run(cmd,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
 outputs.append({'argv':cmd,'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
(E/'history_search.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2)+'\n')
with (E/'source_evidence_hashes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerows(hashes)
print(json.dumps({'source_files':len(hashes),'history_commands':len(commands),'command_errors':[x['argv'] for x in outputs if x['returncode'] not in (0,1)]}))
