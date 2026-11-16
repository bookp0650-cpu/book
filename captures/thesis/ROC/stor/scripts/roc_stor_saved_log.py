#!/usr/bin/env python3
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[5]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.pro_handbook.thesis.roc_storage_saved_log import main


if __name__ == "__main__":
    raise SystemExit(main())
