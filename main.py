"""Project entry: ensure `phases/` is on sys.path, then run Phase 1."""

from __future__ import annotations

import sys
from pathlib import Path

_PHASES = Path(__file__).resolve().parent / "phases"
if str(_PHASES) not in sys.path:
    sys.path.insert(0, str(_PHASES))

from phase1_gnn import run_phase1


if __name__ == "__main__":
    run_phase1()
