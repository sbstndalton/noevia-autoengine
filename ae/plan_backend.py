"""Planner selection (lead 04:45Z: switch to the Rust planner ae-plan; the Python ae.planner stays the test oracle).
AE_PLANNER=python forces the Python planner; a missing binary falls back to it."""
from __future__ import annotations

import os

from . import planner as _py

try:
    from . import rust_plan as _rs
    _RS_OK = os.path.exists(_rs.BIN) and os.environ.get("AE_PLANNER", "rust") != "python"
except ImportError:      # pragma: no cover
    _RS_OK = False

BACKEND = "rust" if _RS_OK else "python"


def plan(*args, **kw):
    return (_rs.plan if _RS_OK else _py.plan)(*args, **kw)


def predict(*args, **kw):
    return (_rs.predict if _RS_OK else _py.predict)(*args, **kw)
