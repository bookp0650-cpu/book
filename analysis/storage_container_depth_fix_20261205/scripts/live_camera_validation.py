"""Camera + unchanged OCR/SAM/geometry only. NEVER imports an integration entrypoint.
Audited import closure: evidence/import_audit.json. New per-process OCR worker;
its own lifecycle is managed by the existing client. No existing ROS/service stops.
"""
from pathlib import Path
import argparse,contextlib,json,os,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO),str(REPO/'detection/pro_handbook/sam_py_demo')]
os.environ['BOOK_OCR_ANGLES']='0'  # Same recognition setting as container caller.
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import pyrealsense2 as rs
from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width import run_capture_and_pca_sam3_refined_sam2_width
from detection.pro_handbook.sam_py_demo.modules.measured_depth import MeasuredDepthSession,DepthQualityConfig,DepthQualityError

def main():
 p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=10);p.add_argument('--prefix',default='startup');p.add_argument('--timeout-test',action='store_true');args=p.parse_args()
 devices=list(rs.context().query_devices());serials=[d.get_info(rs.camera_info.serial_number) for d in devices]
 if serials!=['420122071084']:raise RuntimeError(f'Expected only authorized D435i: {serials}')
 out=ROOT/'captures'/args.prefix;out.mkdir(exist_ok=False);rows=[]
 for i in range(args.trials):
  shot=out/f'trial_{i+1:02d}';start=time.monotonic();print('starting',shot,flush=True)
  with open(out/f'trial_{i+1:02d}.log','x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
   try:
    if args.timeout_test:
     shot.mkdir()
     with MeasuredDepthSession(shot,config=DepthQualityConfig(timeout_s=.05),serial='420122071084') as session:session.prepare_reference()
     raise AssertionError('forced timeout unexpectedly succeeded')
    result=run_capture_and_pca_sam3_refined_sam2_width(query='コンピューターがネットと出会ったら',sam_device='gpu',shot_dir=shot,target_height_m=.1,depth_processing_mode='measured_only')
    row=dict(trial=i+1,success=True,roll_rad=result[0],point_3d=result[1].tolist(),width_mm=result[2])
   except Exception as exc:
    traceback.print_exc();row=dict(trial=i+1,success=False,error_type=type(exc).__name__,error=str(exc))
  row['total_s']=time.monotonic()-start
  qp=shot/'depth_quality_result.json'
  if qp.exists():
   quality=json.loads(qp.read_text());row['quality_success']=quality.get('success');row['accepted_elapsed_s']=quality.get('accepted_elapsed_s');row['completed_elapsed_s']=quality.get('completed_elapsed_s')
  rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));print(row,flush=True)
  # Let the released USB pipeline settle; never reset the camera or other processes.
  if i+1<args.trials:time.sleep(.5)
 print('finished',str(out),flush=True)
if __name__=='__main__':main()
