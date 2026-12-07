"""Vercel entrypoint.

Vercel's Python runtime looks for an ASGI application named `app` in this module. The
real application lives in `src/pm/serve.py`; this file only makes it reachable, so the
same code serves locally and on Vercel with no branching.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Vercel runs this file from the repository root, so src/ is not on the path yet.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pm.serve import app  # noqa: E402,F401
