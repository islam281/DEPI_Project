"""Actual loopback HTTP QA against Uvicorn, using an explicitly fake AgentPort."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
from time import perf_counter, sleep

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-B", "-m", "uvicorn", "fake_http_app:create_test_app", "--factory",
               "--app-dir", str(ROOT / "tests" / "backend"), "--host", "127.0.0.1", "--port", str(port),
               "--no-proxy-headers", "--no-access-log", "--log-level", "critical"]
    process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
            for _ in range(80):
                if process.poll() is not None:
                    raise AssertionError("HTTP test server failed to start")
                try:
                    if client.get("/api/health").status_code == 200:
                        break
                except httpx.TransportError:
                    sleep(.1)
            else:
                raise AssertionError("HTTP server startup timed out")
            assert client.get("/docs").status_code == 200
            assert "/api/chat" in client.get("/openapi.json").json()["paths"]
            books = client.get("/api/books").json()
            assert len(books) == 2
            first = client.post("/api/chat", json={"question": "أين ولد صلاح الدين؟", "book_id": books[0]["book_id"]})
            assert first.status_code == 200
            data = first.json()
            assert data["message"]["citations"][0]["source"]["page"] == 13
            session = data["session_id"]
            assert client.post("/api/chat", json={"question": "سؤال ثانٍ", "session_id": session}).json()["session_id"] == session
            assert client.post("/api/chat", json={"question": "سؤال", "book_id": "al_raheeq"}).json()["book_id"] == "al_raheeq"
            assert client.post("/api/chat", json={"question": "سؤال", "book_id": "unknown"}).status_code == 404
            assert client.post("/api/chat", json={"question": " "}).status_code == 422
            assert client.post("/api/chat", content=b"x" * 17000).status_code == 413
            # Streaming body without Content-Length must obey the same limit.
            assert client.post("/api/chat", content=iter([b"x" * 9000, b"x" * 9000])).status_code == 413
            error = client.post("/api/chat", json={"question": "simulate failure"})
            assert error.status_code == 500 and "TEST_SECRET" not in error.text
            cors = client.options("/api/chat", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
            assert cors.headers["access-control-allow-origin"] == "http://localhost:5173"

            normal, errors = [], []
            for _ in range(50):
                started = perf_counter()
                assert client.post("/api/chat", json={"question": "سؤال", "session_id": "latency"}).status_code == 200
                normal.append((perf_counter() - started) * 1000)
            for _ in range(20):
                started = perf_counter()
                assert client.post("/api/chat", json={"question": "simulate failure", "session_id": "errors"}).status_code == 500
                errors.append((perf_counter() - started) * 1000)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(client.post, "/api/chat", json={"question": "slow"})
                for _ in range(40):
                    if client.get("/api/health").json()["agent_busy"]:
                        break
                    sleep(.005)
                assert client.post("/api/chat", json={"question": "busy"}).status_code == 503
                assert pending.result().status_code == 200

            from src.backend.schemas.chat import ChatResponse
            model = ChatResponse.model_validate(data)
            started = perf_counter()
            for _ in range(1000):
                model.model_dump_json()
            serialization_ms = (perf_counter() - started) * 1000 / 1000
            report = {
                "transport": "actual HTTP via Uvicorn on loopback", "agent": "FAKE; no AI integration",
                "verified_endpoints": ["/api/health", "/docs", "/openapi.json", "/api/books", "/api/chat"],
                "requests_measured": 50, "success_median_ms": round(statistics.median(normal), 3),
                "success_p95_ms": round(sorted(normal)[47], 3),
                "error_median_ms": round(statistics.median(errors), 3),
                "serialization_mean_ms": round(serialization_ms, 4),
                "concurrency": "one active call; overlapping call returned 503; health stayed responsive",
                "groq_calls": 0, "groq_tokens": 0,
            }
            (ROOT / "docs/backend/http-smoke-results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            print(json.dumps(report, indent=2))
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    main()
