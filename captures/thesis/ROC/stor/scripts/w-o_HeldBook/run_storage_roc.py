#!/usr/bin/env python3
from pathlib import Path
import sys

COMMON = Path(__file__).resolve().parents[1] / "common"
PROJECT_ROOT = Path(__file__).resolve().parents[6]
for path in (PROJECT_ROOT, COMMON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from storage_roc_cli import main_for


if __name__ == "__main__":
    raise SystemExit(main_for("without_held_book"))

