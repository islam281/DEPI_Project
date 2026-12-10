import ast
import os
from pathlib import Path
import subprocess
import sys

from src.backend.main import create_app
from fastapi.testclient import TestClient


def test_default_health_does_not_initialize_agent():
    app = create_app()
    with TestClient(app) as client:
        adapter = app.state.chat_service.agent
        assert not adapter.initialized
        assert client.get("/api/health").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert not adapter.initialized


def test_import_and_fake_http_work_when_ai_imports_are_forbidden():
    code = '''
import importlib.abc, sys
class BlockAI(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','langgraph','groq','chromadb','sentence_transformers'} or fullname.startswith(('src.agentic','src.retrival','src.application')):
            raise AssertionError('AI import forbidden: ' + fullname)
sys.meta_path.insert(0, BlockAI())
from src.backend.main import create_app
from fastapi.testclient import TestClient
from tests.backend.conftest import FakeAgent
with TestClient(create_app(agent=FakeAgent())) as client:
    assert client.post('/api/chat', json={'question':'Arabic question'}).status_code == 200
    assert client.get('/api/books').status_code == 200
'''
    # Avoid resolving an unrelated third-party package named tests.
    code = code.replace('from tests.backend.conftest import FakeAgent',
                        'import runpy\nFakeAgent = runpy.run_path("tests/backend/conftest.py")["FakeAgent"]')
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[2],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_api_and_business_services_do_not_import_concrete_ai():
    root = Path(__file__).resolve().parents[2] / "src" / "backend"
    for folder in ["api", "services", "ports", "schemas"]:
        for path in (root / folder).glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith(("src.agentic", "src.retrival", "langgraph", "src.backend.adapters"))
