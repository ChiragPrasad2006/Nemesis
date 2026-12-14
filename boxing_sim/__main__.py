"""Allow ``python -m boxing_sim`` from either the repo root or ``boxing_sim/``."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_CONTAINER = Path(__file__).resolve().parent
if str(_CONTAINER) not in sys.path:
    sys.path.insert(0, str(_CONTAINER))

# Remove any namespace-package entry pointing at _CONTAINER so the real
# inner boxing_sim package resolves cleanly.
sys.modules.pop("boxing_sim", None)
sys.modules.pop("boxing_sim.__main__", None)
runpy.run_module("boxing_sim", run_name="__main__")
