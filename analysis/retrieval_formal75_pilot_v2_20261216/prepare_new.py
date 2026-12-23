"""Invoke the existing --prepare CLI for an absent root with hardware/write guards."""
import json,os,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
allowed_names=('manip_100test_75mm_pilot_v2_20261216',)
name=sys.argv[1]
if name not in allowed_names:raise SystemExit('Unexpected destination')
root=R/'captures/thesis'/name
if root.exists():raise SystemExit('Destination already exists; refusing initialization or overwrite')
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if isinstance(path,(str,bytes)) and ((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
   p=Path(os.fsdecode(path)).resolve()
   if not(p.is_relative_to(root) or p.is_relative_to(O)):
    raise RuntimeError('Preparation write guard: '+str(p))
 if event in ('socket.connect','socket.bind'):raise RuntimeError('Preparation forbids network/device connections')
 if event=='import' and args[0].split('.')[0] in ('pyrealsense2','xarm','rclpy','dynamixel_sdk','paddle','torch'):
  raise RuntimeError('Preparation forbids SDK/model import: '+args[0])
sys.addaudithook(audit)
sys.path.insert(0,str(R/'captures/thesis/manip_100test/script/formal75'))
import experiment_conditions as c
import retrieval_100test as cli
actual=c.collect_conditions()
old=json.loads((R/'captures/thesis/manip_100test_75mm_20261211/experiment_conditions.json').read_text())['conditions']
assert actual['target_height_m']==.075
assert actual['formal75_private']['post_correction_rgb']['enabled'] is False
assert actual['formal75_private']['gripper_opening']['velocity_threshold_raw']==20
assert actual['formal75_private']['gripper_opening']['position_threshold_counts']==150
assert actual['plan']['book_count']==20 and actual['plan']['repetitions']==5 and actual['plan']['trials']==100
for before,after in zip(old['plan']['books'],actual['plan']['books']):
 assert {k:v for k,v in before.items() if k!='bookshelf_ID'}=={k:v for k,v in after.items() if k!='bookshelf_ID'}
assert actual['plan']['books'][0]['bookshelf_ID']=='1-1-2-1'
assert actual['retry_rules']['maximum_attempts_including_initial']==4
assert actual['abnormal_current']=={'joint':1,'absolute_A':2.8,'comparison':'>','required_count':1}
assert actual['insertion_command_mm']==87 and actual['reference_distance_mm']==185
assert actual['position_correction']['REPROJECTION_MIN_CORRECTION_MM']==.1
assert actual['position_correction']['REPROJECTION_MAX_Y_CORRECTION_MM']==10
assert actual['empty_grasp']=={'EMPTY_GRASP_POSITION_MIN':3200,'EMPTY_GRASP_POSITION_MAX':3800}
assert actual['environment']['BOOK_OCR_RELOAD_EACH_SEQUENCE']=='1'
assert actual['environment']['BOOK_OCR_GPU_SAFE']=='1' and actual['environment']['BOOK_OCR_DEVICE']=='gpu'
(O/'evidence'/f'{name}_conditions_before.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
code=cli.main(['--prepare','--results-root',str(root)])
assert code==0,code
saved=c.validate_prepared(root)
assert actual==saved['conditions']
assert (root/'experiment_plan.csv').read_bytes()==(R/'captures/thesis/manip_100test_75mm_20261211/experiment_plan.csv').read_bytes()
assert not any((root/n).exists() for n in ('trials','raw_captures','launches','experiment_start.json','results.csv','attempts.csv'))
assert (root/'experiment_plan.csv').read_bytes()==(R/'captures/thesis/manip_100test_75mm_pilot_20261215/experiment_plan.csv').read_bytes()
print('Verified existing --prepare, conditions unchanged before/after, Dec11 plan byte-identical; no initialization or launch.')
