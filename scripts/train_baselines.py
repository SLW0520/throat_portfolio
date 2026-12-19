#!/usr/bin/env python3
"""Convenience launcher for the four representative baseline families."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "baselines" / "duibi"


def main() -> None:
    for name in ("run_text_bert.py", "run_text_macbert.py", "run_mm_densenet_bert.py", "run_mm_swin_bert.py"):
        subprocess.run([sys.executable, str(SCRIPTS / name)], check=True)


if __name__ == "__main__":
    main()

