"""Separate, opt-in live integration; never represented as a unit-test result."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.live
@pytest.mark.skipif(os.getenv("NATEQ_BACKEND_RUN_LIVE") != "1", reason="Real AI integration requires explicit opt-in")
def test_actual_agent_rag_and_groq():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-B", str(root / "tests/backend/live_smoke.py")], cwd=root,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=1100,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert result.returncode == 0, "Live integration did not pass; see docs/backend/live-smoke-results.json"
