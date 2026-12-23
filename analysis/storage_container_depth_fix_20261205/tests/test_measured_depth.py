from pathlib import Path
import ast,json,sys,time
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np,cv2,unittest
from contextlib import contextmanager

def raises(error):return unittest.TestCase().assertRaises(error)
def parameterize(name, values):
 def decorate(fn):
  fn.parameters=getattr(fn,"parameters",[])+[(name,values)]
  return fn
 return decorate
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO),str(REPO/'detection/pro_handbook/sam_py_demo')]
from detection.pro_handbook.sam_py_demo.modules.measured_depth import *
from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_sam2_width as width
from detection.pro_handbook.sam_py_demo import get_book_points_sam3_refined_median_depth as median
OLD=REPO/'analysis/storage_integration_depth_diagnostics_20261205/captures/normal_retrieval/repeat_async'
MASKS=np.load(REPO/'analysis/book_spine_depth_filter_comparison_20261205/captures/container_masks/sam3_masks.npz')['masks']

def frame(t=0,number=1,depth=None):
 return dict(aligned=np.full((100,100),400,np.uint16) if depth is None else depth.copy(),meta=dict(depth_frame_number=number,rgb_frame_number=number,depth_timestamp_ms=t*1000,rgb_timestamp_ms=t*1000+1,depth_domain='global',rgb_domain='global',exposure_us=7000))
def frames():return [frame(t,i+1) for i,t in enumerate(np.linspace(0,1.1,8))]

def test_scale_and_invalid():
 raw=np.array([[0,65535,np.nan,np.inf,-1,49,50,200,1000,1001]],float)
 clean,valid,ab=clean_depth(raw,.002)
 assert np.array_equal(valid,[[False,False,False,False,False,False,True,True,True,False]])
 assert np.array_equal(clean[valid],[50,200,1000]);assert raw[0,1]==65535
 assert np.isnan(raw[0,2]);assert ab[0,1] and not ab[0,0]
 with raises(DepthQualityError):clean_depth(raw,0)

def test_temporal_good():assert temporal_quality(frames(),np.ones((100,100),bool),.001)['passed']
@parameterize('fault',['duplicate','timestamps','domain','sync','exposure_missing','exposure_drift','depth_drift','gap','short','bad_spatial'])
def test_temporal_rejects(fault):
 fs=frames();mask=np.ones((100,100),bool)
 if fault=='duplicate':fs[-1]['meta']['depth_frame_number']=1
 if fault=='timestamps':fs[-1]['meta']['depth_timestamp_ms']=0
 if fault=='domain':fs[-1]['meta']['rgb_domain']='hardware'
 if fault=='sync':fs[-1]['meta']['rgb_timestamp_ms']+=100
 if fault=='exposure_missing':fs[-1]['meta']['exposure_us']=None
 if fault=='exposure_drift':fs[-1]['meta']['exposure_us']=7500
 if fault=='depth_drift':fs[-1]['aligned']+=4
 if fault=='gap':fs=fs[:1]+fs[-3:]
 if fault=='short':fs=fs[:3]
 if fault=='bad_spatial':fs[-1]['aligned'][:90]=0
 assert not temporal_quality(fs,mask,.001)['passed']

def test_large_empty_background_is_not_failure():
 mask=np.zeros((200,200),bool);mask[50:150,90:110]=True;d=np.zeros(mask.shape,np.uint16);d[mask]=400
 assert spatial_quality(d,mask,.001)['passed']
 d[50:80,90:110]=0
 assert not spatial_quality(d,mask,.001)['passed'] # Missing book end despite many points.

def test_rgb_old_mask_rejected():
 image=cv2.imread(str(OLD/'frame_t10/rgb.png'));mask=MASKS[0]
 assert rgb_correspondence(image,image,mask)['passed']
 shifted=cv2.warpAffine(image,np.array([[1,0,5],[0,1,0]],float),(image.shape[1],image.shape[0]))
 assert not rgb_correspondence(image,shifted,mask)['passed']
 assert not rgb_correspondence(np.zeros_like(image),np.zeros_like(image),mask)['passed']

def test_geometry_guards():
 p=np.zeros((1000,3));p[:,2]=.4
 guard_points(p,np.ones(1000,bool))
 p[0,2]=65.535
 with raises(DepthQualityError):guard_points(p)
 p[0,2]=.4
 with raises(DepthQualityError):guard_points(p,np.arange(1000)<799)
 with raises(DepthQualityError):guard_target([0,0,.4],[100,100],np.zeros((1000,2)))

def test_no_quality_session_no_result(tmp_path):
 with raises(DepthQualityError):width.run_capture_and_pca_offline_sam3_refined_sam2_width('query',tmp_path,depth_processing_mode='measured_only')
 with raises(ValueError):width.run_capture_and_pca_sam3_refined_sam2_width('query',shot_dir=tmp_path/'bad',depth_processing_mode='typo')
 assert not (tmp_path/'bad').exists()

def test_failure_scrubs_partial_grasp_and_stops(tmp_path):
 session=MeasuredDepthSession(tmp_path);session.pipe=Mock();pipe=session.pipe
 (tmp_path/'offline_recognition_result.json').write_text(json.dumps(dict(success=True,point_3d=[1,2,65.535])))
 assert session.__exit__(DepthQualityError,DepthQualityError('test'),None) is False
 assert pipe.stop.call_count==1
 j=json.loads((tmp_path/'offline_recognition_result.json').read_text());assert j['success'] is False and 'point_3d' not in j

def test_timeout_without_hardware(tmp_path):
 session=MeasuredDepthSession(tmp_path,config=DepthQualityConfig(timeout_s=.05));session.pipe=Mock();session.started=time.monotonic()
 def next_bad(deadline):
  time.sleep(.01);f=frame();f['meta']['exposure_us']=None;return f
 session._next=next_bad;session._save_frame=Mock()
 with raises(DepthQualityError):session.prepare_reference()
 assert len(session.log)>0

def extract_function(path,name,namespace):
 tree=ast.parse(Path(path).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
 return namespace[name]

def test_container_failure_propagation_mock_only():
 # Never import Strage integration: execute only this isolated function with mocks.
 class ContainerRecognitionError(RuntimeError):pass
 fn=extract_function(REPO/'Strage_integration_SAM3.py','recognize_container_book',dict(MAX_RECOGNITION_ATTEMPTS=3,np=np,Path=Path,ContainerRecognitionError=ContainerRecognitionError,time=SimpleNamespace(sleep=lambda _:None),traceback=SimpleNamespace(print_exc=lambda:None),run_capture_and_pca_sam3_refined_sam2_width=Mock(side_effect=DepthQualityError('bad depth')),organize_container_capture=Mock()))
 node=Mock()
 with raises(ContainerRecognitionError):fn(node,'book')
 assert fn.__globals__['run_capture_and_pca_sam3_refined_sam2_width'].call_count==3
 assert all(c.kwargs['depth_processing_mode']=='measured_only' for c in fn.__globals__['run_capture_and_pca_sam3_refined_sam2_width'].call_args_list)
 assert not fn.__globals__['organize_container_capture'].called

def test_legacy_live_dispatch_unchanged(tmp_path):
 result=dict(roll_rad=.4,point_3d=[0,0,.4],pred_book_width_mm=20)
 roc=SimpleNamespace(active=lambda _:False)
 with patch.object(width.stable,'capture_rgbd_once_no_mask_merge_no_side_filter',return_value=(None,None,'intr',.001,{})) as cap,patch.object(width,'run_capture_and_pca_offline_sam3_refined_sam2_width',return_value=result) as offline,patch.dict(sys.modules,{'detection.pro_handbook.thesis.roc_live':roc}):
  actual=width.run_capture_and_pca_sam3_refined_sam2_width('book',shot_dir=tmp_path/'legacy')
  assert actual[0]==.4 and actual[2]==20;assert cap.call_count==offline.call_count==1
  assert 'depth_processing_mode' not in offline.call_args.kwargs

@parameterize('seq',['normal_retrieval','storage_integration'])
@parameterize('tag',['t5','t10'])
@parameterize('bi',range(9))
def test_saved_C_actual_geometry(seq,tag,bi,tmp_path):
 folder=REPO/'analysis/storage_integration_depth_diagnostics_20261205/captures'/seq/'repeat_async'/('frame_'+tag)
 meta=json.loads((folder/'metadata.json').read_text());raw=np.load(folder/'02_aligned.npy');image=cv2.imread(str(folder/'rgb.png'));mask=MASKS[bi];scale=meta['depth_scale'];intr=SimpleNamespace(**meta['aligned']['intrinsics'])
 import open3d as o3d
 o3d.utility.random.seed(41)
 result=median._depth_and_pca(mode='refine_only',shot_dir=tmp_path,color_np=image,depth_raw=raw,raw_mask=mask,used_mask=mask,anchor_mask=mask,ocr_polygon=None,intr=intr,depth_scale=scale,depth_merge_tolerance_raw=30,target_height_m=.1,depth_processing_mode='measured_only')
 prior=np.load(REPO/'analysis/book_spine_depth_filter_comparison_20261205/captures/comparison'/f'{seq}_frame_{tag}'/f'book_{bi:02d}.npz');y0,x0,y1,x1=prior['bbox_yxyx']
 clean,_,_=clean_depth(raw,scale);values=clean[mask&(clean>0)];med=int(np.median(values));expected=np.where(mask&(clean>=med-30)&(clean<=med+30),clean,0)
 assert np.array_equal(np.load(tmp_path/'07_pointcloud_input_depth.npy'),expected)
 points=np.load(tmp_path/'08_pca_input_points_m.npy');assert np.isfinite(points).all() and points[:,2].max()<=2
 # Pure condition-C results from the previous experiment, same RANSAC seed.
 import csv
 rows=list(csv.DictReader(open(REPO/'analysis/book_spine_depth_filter_comparison_20261205/geometry_comparison.csv')))
 r=next(r for r in rows if r['frame']==f'{seq}_frame_{tag}' and r['book']==str(bi) and r['condition']=='C')
 assert len(points)==int(r['inliers'])
 assert np.allclose(result['point_3d'],[float(r['target_'+k+'_mm'])/1000 for k in 'xyz'],atol=1e-9)
 assert abs(np.degrees(result['roll_rad'])-float(r['roll_deg']))<2e-5
 from detection.pro_handbook.sam_py_demo.modules.sam2_compatible_geometry import estimate_mask_pca_width_modes
 actual_width=estimate_mask_pca_width_modes(mask,expected,dict(meta['aligned']['intrinsics'],depth_scale=scale))['modes']['slice_minmax_median']['width_mm']
 assert abs(actual_width-float(r['width_mm']))<1e-9

@parameterize('tag',['t0','t1'])
def test_saved_unstable_rejected(tag,tmp_path):
 folder=OLD/('frame_'+tag);m=json.loads((folder/'metadata.json').read_text());a=np.load(folder/'02_aligned.npy');mask=MASKS[1]
 assert not spatial_quality(a,mask,m['depth_scale'])['passed']
 with raises(DepthQualityError):median._depth_and_pca(mode='refine_only',shot_dir=tmp_path,color_np=cv2.imread(str(folder/'rgb.png')),depth_raw=a,raw_mask=mask,used_mask=mask,anchor_mask=mask,ocr_polygon=None,intr=SimpleNamespace(**m['aligned']['intrinsics']),depth_scale=m['depth_scale'],depth_merge_tolerance_raw=30,depth_processing_mode='measured_only')
 assert not (tmp_path/'pointcloud_sent_to_pca.ply').exists()


def test_integration_catch_paths_do_not_use_failed_grasp():
 tree=ast.parse((REPO/'Strage_integration_SAM3.py').read_text())
 seq=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_sequence')
 catches=[n for n in ast.walk(seq) if isinstance(n,ast.Try) and any(isinstance(a,ast.Call) and isinstance(a.func,ast.Name) and a.func.id=='recognize_container_book' for b in n.body for a in ast.walk(b))]
 assert len(catches)==2
 for block in catches:
  class ContainerRecognitionError(RuntimeError):pass
  failed=Mock(return_value={'result':'recognition_failed'});after=Mock()
  fn=ast.FunctionDef(name='isolated_catch',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=[block,ast.Expr(value=ast.Call(func=ast.Name(id='after',ctx=ast.Load()),args=[],keywords=[]))],decorator_list=[])
  ns=dict(recognize_container_book=Mock(side_effect=ContainerRecognitionError('quality failure')),ContainerRecognitionError=ContainerRecognitionError,node=Mock(),book_name='book',recognition_failed_return=failed,after=after)
  exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<catch only>','exec'),ns)
  assert ns['isolated_catch']()=={'result':'recognition_failed'}
  assert failed.call_count==1 and after.call_count==0


def test_camera_poll_timeout_respects_outer_deadline(tmp_path):
 session=MeasuredDepthSession(tmp_path);session.pipe=Mock();session.pipe.wait_for_frames.side_effect=RuntimeError('no frame')
 with raises(DepthQualityError):session._next(time.monotonic()+.01)
 assert session.pipe.wait_for_frames.call_count>1
