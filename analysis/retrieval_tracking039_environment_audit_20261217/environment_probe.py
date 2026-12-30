"""Safe Python/cv2/numpy/path probe; never imports RS, xArm or worker entrypoints."""
import sys,os,json,hashlib,importlib.metadata as md,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CODE=ROOT/'captures/thesis/manip_100test/script/formal75'
# Mirror entrypoint/worker path inserts without executing either program.
sys.path[0]=str(CODE);sys.path.insert(0,str(CODE));sys.path.insert(0,str(ROOT))
import cv2,numpy as np
spec=importlib.util.spec_from_file_location('audit_safe_tracking',CODE/'experiment_tracking.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
packages={}
for name in ['numpy','opencv-python','opencv-python-headless','opencv-contrib-python','scipy','pyrealsense2','torch','PyYAML','xarm-python-sdk','pyserial','rclpy']:
 try:
  d=md.distribution(name);files=[]
  if name in ['opencv-python','opencv-contrib-python','pyrealsense2','numpy']:
   for f in d.files or []:
    if str(f).endswith('.so') and ('cv2.abi3' in str(f) or 'pyrealsense2.cpython' in str(f) or '_multiarray_umath' in str(f)):
     p=Path(d.locate_file(f)); files.append(dict(path=str(p),sha256=sha(p),mtime_ns=p.stat().st_mtime_ns,ctime_ns=p.stat().st_ctime_ns))
  packages[name]=dict(version=d.version,metadata=str(d._path),binaries=files)
 except md.PackageNotFoundError:packages[name]=None
storage=ROOT/'detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py'
keys=['PYTHONPATH','LD_LIBRARY_PATH','VIRTUAL_ENV','PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']
result=dict(executable=sys.executable,real_executable=os.path.realpath(sys.executable),python_version=sys.version,
            executable_sha256=sha(sys.executable),cwd=os.getcwd(),sys_path=sys.path,
            environment={k:os.environ.get(k) for k in keys},mount_namespace=os.readlink('/proc/self/ns/mnt'),
            cv2_version=cv2.__version__,cv2_file=cv2.__file__,cv2_threads=cv2.getNumThreads(),cv2_opencl_enabled=cv2.ocl.useOpenCL(),
            numpy_version=np.__version__,numpy_file=np.__file__,tracking_file=mod.__file__,tracking_sha256=sha(mod.__file__),
            storage_file=str(storage),storage_sha256=sha(storage),packages=packages,
            forbidden_imports=[k for k in sys.modules if k.startswith(('pyrealsense2','rclpy','xarm','Dynamixel'))],
            note='Offline probe with reconstructed entry path, not introspection of terminated worker sys.modules')
print(json.dumps(result,ensure_ascii=False,indent=2))
