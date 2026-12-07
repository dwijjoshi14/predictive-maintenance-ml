"""Vercel entrypoint.

Vercel reads requirements.txt, sees FastAPI, and looks for an ASGI `app` in index.py,
app.py, server.py, main.py, wsgi.py or asgi.py at the project root. The application
itself lives in src/pm/serve.py, so this file only puts src/ on the path and re-exports
it. What deploys is the same object the tests and the local server use, not a copy.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pm.serve import app  # noqa: E402,F401
