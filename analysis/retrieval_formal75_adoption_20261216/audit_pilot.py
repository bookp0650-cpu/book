"""Saved-artifact audit only; no SDK, inference, or experiment-state writes."""
import sys,os,json,hashlib,csv,math
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;P=R/'captures/thesis/manip_100test_75mm_pilot_v2_restart_20261216'
sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'captures/thesis/manip_100test/script/formal75'))
def guard(event,args):
 if event=='import' and args[0].split('.')[0] in ('xarm','dynamixel_sdk','pyrealsense2','rclpy','torch','paddle'):raise RuntimeError('Hardware/model import forbidden')
 if event in ('socket.connect','socket.bind'):raise RuntimeError('Network forbidden')
 if event=='open' and isinstance(args[0],(str,bytes)) and (args[2] or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
  if not Path(os.fsdecode(args[0])).resolve().is_relative_to(O):raise RuntimeError('Write forbidden '+str(args[0]))
sys.addaudithook(guard)
import numpy as np
from PIL import Image
import experiment_runtime as rt

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def inv(root):return {str(p.relative_to(root)):{'size':p.stat().st_size,'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino} for p in sorted(root.rglob('*')) if p.is_file()}
def read(p):return json.loads(p.read_text())
def save(name,d):(O/'evidence'/name).write_text(json.dumps(d,ensure_ascii=False,indent=2))
checks=[]
def check(name,value):
 checks.append({'check':name,'passed':bool(value)})
 if not value:print('FAIL',name)
before=inv(P);save('pilot_inventory_before.json',before)
s=rt.Session(P);s.load();state=dict(completed=len(s.rows),success=sum(int(r['manual_success']) for r in s.rows),failure=sum(int(r['manual_success'])==0 for r in s.rows),attempts=len(s.attempt_rows),retries=sum(int(r['retry_count']) for r in s.rows),pending=[x['trial_id'] for x in s.pending],restoration_waiting=s.needs_restoration['trial_id'] if s.needs_restoration else None,next=s.next_plan['trial_id'])
check('4 tasks 7 attempts 3 successes 1 failure 3 retries',state==dict(completed=4,success=3,failure=1,attempts=7,retries=3,pending=[],restoration_waiting='004',next='005'))
required=['after_init_rgb.png','after_init_depth.npy','after_init_depth_raw.npy','realsense_capture_metadata.json','sam3_service_masks.npz','sam3_service_inference.json','ocr_result.json','ocr_result_0deg.json','ocr_result_p030.json','ocr_result_m030.json','ocr_runtime_info.json','similarity_scores.json','selected_mask_refined.png','offline_recognition_result.json','experiment_tcp_target.json','experiment_tcp_reaching.json','gripper_opening.json','tracking/raw/99_final_rgb.png','tracking/raw/99_final.npz','tracking/reference_error_mm.json','tracking/reprojection_y_correction.json','tracking/tracking_summary.json','experiment_insert_diagnostics.json','attempt_result.json']
rows=[];capture_ids=[];worker_ids=[];copy_count=0;decoded={'json':0,'png':0,'npy':0,'npz':0}
for gp in sorted((P/'trials').glob('*/result.json')):
 g=read(gp)
 for a in g['attempts']:
  row=a['row'];d=a['details'];key=f"{g['trial_id']}/A{row['attempt']}";raw=Path(row['original_capture_path']);copy=Path(row['capture_path']);missing=[n for n in required if not (raw/n).is_file()]
  check(key+' required files',not missing)
  for p in sorted(raw.rglob('*')):
   if not p.is_file():continue
   q=copy/p.relative_to(raw);check(key+' copy '+str(p.relative_to(raw)),q.is_file() and sha(p)==sha(q));copy_count+=1
   if p.suffix=='.json':read(p);decoded['json']+=1
   elif p.suffix=='.png':
    with Image.open(p) as im:im.load()
    decoded['png']+=1
   elif p.suffix=='.npy':np.load(p,allow_pickle=False);decoded['npy']+=1
   elif p.suffix=='.npz':
    with np.load(p,allow_pickle=False) as z:
     for k in z.files:z[k]
    decoded['npz']+=1
  opening=read(raw/'gripper_opening.json');tail=opening['samples'][-3:]
  check(key+' opening success single command stable thresholds',opening['success'] and opening['status']=='completed' and opening['command_count']==1 and opening['command_returned'] and len(tail)==3 and [t['stable_samples'] for t in tail]==[1,2,3] and all(abs(t['position']-opening['target_position'])<150 and abs(t['velocity'])<20 and t['motion_observed'] for t in tail))
  check(key+' opening evidence matches journal',opening==d['gripper_opening']['evidence'])
  check(key+' correction completed TCP difference',row['correction_status']=='completed' and abs(row['actual_delta_y_mm']-(row['tcp_y_after_mm']-row['tcp_y_before_mm']))<1e-9 and .1<=abs(row['commanded_delta_y_mm'])<10)
  check(key+' six timing values',all(math.isfinite(row[k]) and row[k]>0 for k in ['recognition_time_s','tracking_time_s','correction_calculation_time_s','tracking_to_correction_time_s','correction_motion_time_s','retrieval_total_time_s']))
  capture=d['capture_provenance'];capture_ids.append(capture['capture_request_id'])
  check(key+' fresh recognition capture',capture['status']=='capture_and_recognition_returned' and capture['recognition_result']=='completed' and not capture['destination_preexisted'])
  for name,proof in capture['artifacts'].items():check(key+' capture provenance '+name,sha(raw/name)==proof['sha256'] and (raw/name).stat().st_size==proof['size_bytes'])
  if row['attempt']>1:
   retry=d['retry_capture_return'];check(key+' retry pose complete before capture',retry['status']=='completed' and retry['motion_completed'] and retry['sdk_return']==0 and retry['position_error_mm']<=retry['position_tolerance_mm'] and max(abs(v) for v in retry['orientation_error_deg'])<=retry['orientation_tolerance_deg'] and datetime.fromisoformat(retry['finished_at'])<datetime.fromisoformat(capture['requested_at']) and retry['retry_reason']=='current_threshold')
  ocr=read(raw/'ocr_runtime_info.json');worker_ids.append(ocr['worker_pid']);check(key+' OCR conditions',not ocr['cached_worker'] and ocr['device']['gpu_verified'] and ocr['base_rotation']=='CW90' and ocr['extra_angles_deg']==[0.,30.,-30.])
  rec=read(raw/'offline_recognition_result.json');check(key+' recognition width tilt target',rec['success'] and math.isfinite(row['estimated_book_width_mm']) and math.isfinite(row['estimated_book_roll_deg']) and len(d['tcp_reaching_diagnostics']['commanded_tcp_pose'])==6)
  currents=d['insert_diagnostics'];check(key+' seven joint current history',len(currents['joint_samples'])>0 and all(len(v['currents_A'])==7 for v in currents['joint_samples']))
  check(key+' J1 CSV exists',len(list(raw.glob('j1_current_log_*.csv')))==1)
  check(key+' post correction disabled',d['post_correction_capture']['enabled']==False and d['post_correction_capture']['status']=='disabled_by_protocol')
  grasp=d.get('grasp_result');check(key+' grasp reached or not applicable',(grasp is not None and (raw/'experiment_grasp_result.json').exists()) if row['program_status']=='success' else (grasp is None and row['program_status']=='current_threshold'))
  rows.append(dict(trial_id=g['trial_id'],attempt=row['attempt'],status=row['program_status'],command_y_mm=row['commanded_delta_y_mm'],actual_y_mm=row['actual_delta_y_mm'],opening_target=opening['target_position'],opening_final=opening['final_position'],final_velocity=opening['final_velocity'],opening_seconds=opening['opening_time_s'],samples=len(opening['samples']),j1_peak_A=d['insert_result']['max_j1_current_abs'],retry_return=d.get('retry_capture_return'),grasp=grasp,missing=missing,raw_path=str(raw),recognition_time_s=row['recognition_time_s']))
check('7 independent captures and OCR workers',len(set(capture_ids))==7 and len(set(worker_ids))==7)
shutdown=[read(p) for p in sorted((P/'logs/shutdown').glob('*.json'))];check('main and OCR cleanup success',{d['phase'] for d in shutdown}=={'main','ocr'} and all(d['success'] and all(x['success'] for x in d['steps']) for d in shutdown))
check('OCR owner stopped',read(P/'logs/ocr_worker_owner.json')['status']=='stopped')
pauses=[read(p) for p in (P/'pauses').glob('*')];check('q pause unconfirmed 004 no reservation',len(pauses)==1 and pauses[0]['trial_id']=='004' and pauses[0]['restoration_confirmed']==False and pauses[0]['next_trial_reserved']==False)
check('pilot bytes and metadata unchanged',before==inv(P))
report=dict(state=state,attempts=rows,shutdown=shutdown,pauses=pauses,checks=checks,passed=all(x['passed'] for x in checks),copy_files_verified=copy_count,decoded_files=decoded,source_files=len(before),source_bytes=sum(x['size'] for x in before.values()),limits=['Current-threshold physical cause not determined','Physical book retention based on operator Y; encoder width is not measured jaw width','001 grasp not executed after insertion current threshold','004 physical restoration not confirmed; preserved'])
save('pilot_audit.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('checks','attempts')},ensure_ascii=False,indent=2));sys.exit(0 if report['passed'] else 1)
