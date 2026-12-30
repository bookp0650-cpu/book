"""Read-only source analysis and isolated fake-adapter checks. Never import hardware."""
import ast,copy,contextlib,difflib,io,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
O=Path(__file__).resolve().parent;ROOT=O.parents[1];S=ROOT/'captures/thesis/manip_100test/script'
sys.dont_write_bytecode=True
sys.path.insert(0,str(S))
import test_experiment_diagnostics as diag
import test_retrieval_100test as harness

def method(path,name):
 tree=ast.parse(path.read_text())
 return next(n for cls in tree.body if isinstance(cls,ast.ClassDef) and cls.name=='ReachingBookTracker' for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
common=ROOT/'xarm7/control/tracking.py';dedicated=S/'experiment_tracking.py'
old=ast.parse(common.read_text());new=diag.RemoveLogAdditions().visit(ast.parse(dedicated.read_text()))
(O/'evidence/tracking_normalized.diff').write_text(''.join(difflib.unified_diff(ast.unparse(old).splitlines(True),ast.unparse(new).splitlines(True),fromfile=str(common),tofile=str(dedicated))))
def startup_nodes(path):
 nodes=next(n for n in method(path,'_run').body if isinstance(n,ast.Try)).body
 begin=next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='frames')
 end=next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='current')
 return nodes[begin:end]
class NormalizeStartup(ast.NodeTransformer):
 def visit_FunctionDef(self,n):
  if n.name=='_run':
   nodes=next(x for x in n.body if isinstance(x,ast.Try)).body
   begin=next(i for i,x in enumerate(nodes) if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='frames')
   end=next(i for i,x in enumerate(nodes) if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='current')
   nodes[begin:end]=[ast.Pass()]
  return self.generic_visit(n)
assert ast.dump(NormalizeStartup().visit(copy.deepcopy(old)))==ast.dump(NormalizeStartup().visit(copy.deepcopy(new)))
checks=[]
for label,events,cancel in [('normal',[],False),('one_timeout',['timeout'],False),('early_incomplete',['incomplete'],False),('three_timeouts',['timeout']*3,False),('cancelled',[],True)]:
 for route,path in [('common',common),('experiment',dedicated)]:
  calls=[];pending=list(events)
  class Frames:
   def __init__(self,valid):self.valid=valid
   def get_color_frame(self):return self.valid
   def get_depth_frame(self):return self.valid
  def wait_for_frames(timeout_ms):
   calls.append(timeout_ms)
   event=pending.pop(0) if pending else 'valid'
   if event=='timeout':raise RuntimeError('synthetic timeout')
   return Frames(event!='incomplete')
  env={'pipe':SimpleNamespace(wait_for_frames=wait_for_frames),'align':SimpleNamespace(process=lambda x:x),
       'time':SimpleNamespace(monotonic=lambda:0.),'self':SimpleNamespace(_stop=SimpleNamespace(is_set=lambda:cancel))}
  try:
   with contextlib.redirect_stdout(io.StringIO()):exec(compile(ast.Module(body=startup_nodes(path),type_ignores=[]),'<startup-fragment>','exec'),env)
   status='success'
  except RuntimeError as e:status=str(e)
  checks.append(dict(case=label,route=route,wait_calls=len(calls),outcome=status))
assert [r['outcome'] for r in checks if r['case']=='one_timeout']==['success','synthetic timeout']

def function(path,name):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
common_rec=ROOT/'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py'
wrapped_rec=S/'experiment_recognition.py'
name='run_capture_and_pca_sam3_refined_sam2_width'
(O/'evidence/recognition_wrapper.diff').write_text(''.join(difflib.unified_diff(ast.unparse(function(common_rec,name)).splitlines(True),ast.unparse(function(wrapped_rec,name)).splitlines(True),fromfile=str(common_rec),tofile=str(wrapped_rec))))
wrapper_results=[]
for route,path in [('common',common_rec),('experiment',wrapped_rec)]:
 node=function(path,name);node.body=[n for n in node.body if not isinstance(n,ast.ImportFrom)]
 def offline(query,shot_dir,sam_device='gpu',*,ocr_threshold=40,depth_processing_mode='legacy',**kw):
  wrapper_results.append(dict(route=route,target_height_m=kw['target_height_m'],ocr_threshold=ocr_threshold,depth_processing_mode=depth_processing_mode,mask_width_mode=kw['mask_width_mode'],sam_device=sam_device))
  return dict(roll_rad=.1,point_3d=[.1,.075,.4],pred_book_width_mm=15.)
 def capture(*a,**kw):return None,None,object(),.001,{}
 env=dict(Path=Path,np=np,DEFAULT_MASK_PCA_WIDTH_MODE='slice_minmax_median',validate_mode=lambda mode:None,MeasuredDepthSession=None,
          stable=SimpleNamespace(capture_rgbd_once_no_mask_merge_no_side_filter=capture),
          capture_rgbd_once_no_mask_merge_no_side_filter=capture,
          run_capture_and_pca_offline_sam3_refined_sam2_width=offline,roc_live=SimpleNamespace(active=lambda *a:False))
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<wrapper-fragment>','exec'),env)
 with tempfile.TemporaryDirectory() as temp:env[name]('book',shot_dir=Path(temp)/'capture',target_height_m=.075)
assert {k:v for k,v in wrapper_results[0].items() if k!='route'}=={k:v for k,v in wrapper_results[1].items() if k!='route'}
# Existing operator-Y handling is observed only in temporary mock experiments.
manual=[]
for scenario in ['recognition_exception','tracking_start_failure']:
 h=harness.Regression(methodName='runTest');h.setUp()
 try:
  result=h.run_sequence(scenario=scenario,answers=['Y'])
  row=h.rows()[0]
  manual.append(dict(scenario=scenario,manual_success=row['manual_success'],program_status=row['program_status'],attempt_count=row['attempt_count']))
 finally:h.doCleanups()
assert all(r['manual_success']=='1' for r in manual)
result=dict(tracking_only_semantic_difference_after_removing_existing_logging='startup frame acquisition',startup_mock_cases=checks,
            wrapper_effective_arguments=wrapper_results,operator_y_on_program_failure=manual,hardware_imports=False,real_frames=False,inference=False)
(O/'evidence/failed_test_effects.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
