"""Standard-library unittest runner; parameter combinations are independent cases."""
from pathlib import Path
import os
# Match the saved experiment's single-threaded, seeded Open3D RANSAC.
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import importlib.util,inspect,itertools,tempfile,unittest,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('depth_tests',ROOT/'tests/test_measured_depth.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
suite=unittest.TestSuite()
for name,fn in vars(mod).items():
 if not name.startswith('test_') or not callable(fn):continue
 params=getattr(fn,'parameters',[]);combos=itertools.product(*(p[1] for p in params)) if params else [()]
 for values in combos:
  args=dict(zip([p[0] for p in params],values));label=name+str(args)
  def run(fn=fn,args=args):
   with tempfile.TemporaryDirectory(prefix='depth-test-',dir=ROOT/'tests') as tmp:
    if 'tmp_path' in inspect.signature(fn).parameters:fn(**args,tmp_path=Path(tmp))
    else:fn(**args)
  suite.addTest(unittest.FunctionTestCase(run,description=label))
start=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(suite)
(ROOT/'evidence/unit_tests.json').write_text(json.dumps(dict(tests=result.testsRun,seconds=time.monotonic()-start,failures=[(str(a),b) for a,b in result.failures],errors=[(str(a),b) for a,b in result.errors],passed=result.wasSuccessful()),indent=2))
sys.exit(not result.wasSuccessful())
