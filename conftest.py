"""Pytest configuration ensuring ``boxing_sim`` resolves to its package dir."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
BOXING_SIM_CONTAINER = REPO_ROOT / "boxing_sim"

for entry in (str(BOXING_SIM_CONTAINER), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
