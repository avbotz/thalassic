"""Lets these scripts use this checkout's packages without a build."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2]
for package in ("sub_sim/sub_sim", "sub_description", "sub_vision/sub_vision"):
    if str(SOURCE / package) not in sys.path:
        sys.path.insert(0, str(SOURCE / package))
