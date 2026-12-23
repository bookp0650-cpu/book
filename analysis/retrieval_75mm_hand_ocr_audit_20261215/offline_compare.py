"""Three fixed saved scenes; fresh GPU OCR, saved SAM masks, real downstream geometry.
No SAM service request/start/stop, camera acquisition, robot or hand imports.
The camera function alone is replaced with saved-file copies in this process.
Results are diagnostic, not a new benchmark or replacement of historical rows.
"""
import os,sys,json,shutil,traceback,hashlib,csv,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
OLD=ROOT/'analysis/recognition_offline_75mm_20261211/full'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',BOOK_OCR_DEVICE='gpu',BOOK_OCR_RELOAD_EACH_SEQUENCE='1',BOOK_OCR_GPU_SAFE='1',BOOK_OCR_ANGLES='0,30,-30',BOOK_SEGMENTATION_BACKEND='sam3',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(OUT/'mpl_cache'))
os.environ.pop('BOOK_GPU_PHASE_LOG',None)
sys.path[:0]=[str(ROOT),str(ROOT/'captures/thesis/manip_100test/script'),str(ROOT/'detection/pro_handbook/sam_py_demo')]
def guard(event,args):
 if event in ('socket.connect','socket.connect_ex'):
  address=args[1]
  if not isinstance(address,(str,bytes)) or 'pro_book_paddle_ocr_worker_' not in str(address):
   raise RuntimeError('Network forbidden; only own local OCR IPC is permitted')
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=os.fsdecode(args[0])
  if p.startswith(('/dev/book','/dev/ttyUSB','/dev/ttyACM','/dev/video')):raise RuntimeError('Hardware open forbidden')
 if event=='import' and args[0].split('.')[0] in ('xarm','rclpy','dynamixel_sdk'):
  raise RuntimeError('Hardware import forbidden: '+args[0])
sys.addaudithook(guard)
import cv2,numpy as np,pyrealsense2 as rs
from types import SimpleNamespace

def forbidden(*a,**k):raise RuntimeError('Live camera/SAM acquisition forbidden')
rs.pipeline=forbidden;rs.context=forbidden
import experiment_recognition as live
from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_median_depth as refined
from detection.pro_handbook.sam_py_demo import ocr_worker_client as client
live.current._get_sam_runner_compat=lambda **k:None
live.current.depth_filter_like_viewer=forbidden

def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=OUT/'offline_comparison';root.mkdir(exist_ok=False)
rows=[]
for cid in ('0001','0037','0100'):
 src=OLD/cid;dest=root/cid
 title=read(src/'measurement.json')['result']['target_title']
 cam=read(src/'camera_intrinsics.json');intr=SimpleNamespace(**{k:v for k,v in cam.items() if k!='depth_scale'})
 scale=cam['depth_scale']
 def capture(shot_dir,**kw):
  for name in ('after_init_rgb.png','after_init_depth.npy','camera_intrinsics.json'):
   shutil.copy2(src/name,shot_dir/name)
  return None,None,intr,scale,{}
 live.capture_rgbd_once_no_mask_merge_no_side_filter=capture
 def infer(*a,**kw):
  with np.load(src/'sam3_service_masks.npz',allow_pickle=False) as z:masks=list(z['masks'].astype(bool))
  return masks,read(src/'sam3_service_inference.json')['instances']
 live.current._infer_masks_compat=infer
 row={'case_id':cid,'target_title':title,'error':None,'sam_source':'Dec11 saved SAM masks; no SAM inference',
      'rgb_sha256':digest(src/'after_init_rgb.png'),'depth_sha256':digest(src/'after_init_depth.npy')}
 try:
  roll,point,width,shot=live.run_capture_and_pca_sam3_refined_sam2_width(title,shot_dir=dest,target_height_m=.075)
  a=read(src/'ocr_result.json');b=read(dest/'ocr_result.json')
  arrays=[]
  def scan(x,prefix=''):
   if isinstance(x,dict):
    for k,v in x.items():
     p=prefix+'/'+k
     if k in ('rec_texts','rec_scores','dt_polys'):arrays.append(p)
     else:scan(v,p)
  scan(a)
  def at(x,path):
   for key in path.strip('/').split('/'):x=x[key]
   return x
  checks={}
  for path in arrays:
   aa,bb=at(a,path),at(b,path);info={'equal':aa==bb,'count_before':len(aa),'count_after':len(bb)}
   if not path.endswith('rec_texts') and np.asarray(aa).shape==np.asarray(bb).shape:
    info['max_abs_difference']=float(np.max(np.abs(np.asarray(aa)-np.asarray(bb)))) if len(aa) else 0.
   checks[path]=info
  row['ocr_arrays']=checks;row['ocr_all_arrays_exact']=all(v['equal'] for v in checks.values())
  row['similarity_scores_exact']=read(src/'similarity_scores.json')==read(dest/'similarity_scores.json')
  row['selected_text_before']=read(src/'offline_recognition_result.json').get('selected_ocr_text')
  row['selected_text_after']=read(dest/'offline_recognition_result.json').get('selected_ocr_text')
  for label,name in (('raw_mask','original_prediction_mask.png'),('final_mask','selected_mask_refined.png')):
   aa=cv2.imread(str(src/name),0)>0;bb=cv2.imread(str(dest/name),0)>0
   row[label+'_different_pixels']=int(np.count_nonzero(aa!=bb))
  row['width_before_mm']=read(src/'sam3_refined_sam2_width_result.json')['pred_book_width_mm']
  row['width_after_mm']=width;row['width_difference_mm']=width-row['width_before_mm']
  row['gpu_runtime']=read(dest/'ocr_runtime_info.json')['device']
  row['ocr_worker_pid']=read(dest/'ocr_runtime_info.json')['worker_pid']
 except BaseException as exc:
  row['error']=repr(exc);traceback.print_exc()
 finally:
  client.shutdown_ocr_worker()
  row['worker_absent_after']=not client._worker_alive()
 rows.append(row);write(root/'comparison.json',rows);print('CASE_RESULT',json.dumps(row,ensure_ascii=False),flush=True)
write(root/'summary.json',{'fixed_cases':['0001','0037','0100'],'completed':sum(r['error'] is None for r in rows),'failed':sum(r['error'] is not None for r in rows),'worker_absent_all':all(r['worker_absent_after'] for r in rows),'scope':'Fresh OCR and downstream geometry with historical SAM outputs; not SAM re-inference, not live proof, not timing benchmark'})
