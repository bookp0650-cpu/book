from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[6]
for path in (SCRIPTS, PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
