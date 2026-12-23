"""Run existing mock suite; refuse unmocked hardware module imports."""
import importlib.abc,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CODE=ROOT/'captures/thesis/manip_100test/script/formal75'
class NoHardware(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'pyrealsense2','rclpy','dynamixel_sdk','xarm'}:
   raise AssertionError('Real hardware import forbidden during mocks: '+fullname)
sys.meta_path.insert(0,NoHardware())
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(CODE))
suite=unittest.defaultTestLoader.discover(str(CODE),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
