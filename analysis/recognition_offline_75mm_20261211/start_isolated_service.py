"""Start only SAM3, on a private port, with private logs; no hardware imports."""
from pathlib import Path
import os,sys
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
(OUT/'service.pid').write_text(str(os.getpid())+'\n')
os.environ.update(SAM3_PORT='18765',SAM3_HOST='127.0.0.1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
from detection.pro_handbook.sam3_runtime.service import settings
settings.LOG_DIR=OUT/'service_logs'
from detection.pro_handbook.sam3_runtime.service.service import main
if __name__=='__main__':main()
