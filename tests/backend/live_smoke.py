"""Opt-in, budgeted real AgentService/RAG HTTP integration on disposable copies.

No original AI, source document, index, model cache, or frontend file is written.
Model weights are hardlinked read-only; writable Chroma databases are real copies.
"""
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class UsageBudget:
    def __init__(self):
        self.calls = 0
        self.reported_tokens = 0
        self.reserved_tokens = 0
        self.quota_blocked = False
        self.budget_blocked = False
        self.responses = []

    def before_request(self, request):
        if (request.url.scheme != "https" or request.url.host != "api.groq.com"
                or request.method != "POST" or request.url.path != "/openai/v1/chat/completions"):
            raise RuntimeError("Live test only permits the explicitly selected Groq completion endpoint")
        if self.quota_blocked:
            raise RuntimeError("Live test stopped after provider quota")
        payload = json.loads(request.content)
        output_cap = payload.get("max_completion_tokens", payload.get("max_tokens"))
        # Byte count is a deliberately conservative input-token upper estimate.
        reservation = len(request.content) + int(output_cap or 0)
        if not output_cap or self.calls >= 6 or self.reserved_tokens + reservation > 60000:
            self.budget_blocked = True
            raise RuntimeError("Live test budget guard")
        self.reserved_tokens += reservation
        self.calls += 1

    def after_response(self, response):
        response.read()
        self.responses.append(response.status_code)
        self.quota_blocked = self.quota_blocked or response.status_code == 429
        try:
            self.reported_tokens += int(response.json().get("usage", {}).get("total_tokens", 0))
        except (ValueError, TypeError, AttributeError):
            pass


def prepare_runtime():
    runtime = ROOT / "tests/backend/.runtime" / uuid4().hex
    runtime.mkdir(parents=True)
    shutil.copytree(ROOT / "data", runtime / "data")
    shutil.copytree(ROOT / "indexes", runtime / "indexes")
    linked = set()
    def link_file(source, destination):
        os.link(source, destination)
        linked.add(os.path.normcase(os.path.abspath(destination)))
        return destination
    shutil.copytree(ROOT / "models", runtime / "models", copy_function=link_file)
    # Offline loading avoids downloads and changes to the original model cache.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=str(runtime / "hf"), ANONYMIZED_TELEMETRY="False",
                      TOKENIZERS_PARALLELISM="false")
    protected_roots = [ROOT / name for name in ("src/agentic", "src/retrival", "src/application", "src/Config",
                                               "src/generation", "src/ingestion", "data", "models", "indexes", "frontend")]
    protected = [os.path.normcase(str(path.resolve())) + os.sep for path in protected_roots]
    existing_indexes = {os.path.normcase(str(path.parent.resolve())) for path in (runtime / "indexes").rglob("nateq_phase6_manifest.json")}

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2]
            writable = (isinstance(mode, str) and any(letter in mode for letter in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            if writable:
                path = os.path.normcase(os.path.abspath(args[0]))
                if path in linked or any(path.startswith(prefix) for prefix in protected):
                    raise PermissionError("Live test denies writes to original protected files")
        if event == "os.mkdir":
            path = os.path.normcase(os.path.abspath(args[0]))
            index_prefix = os.path.normcase(str((runtime / "indexes").resolve())) + os.sep
            # Existing index directories may be reopened; a new version must not be built.
            if path.startswith(index_prefix) and not os.path.isdir(path):
                if not any(path.startswith(folder + os.sep) for folder in existing_indexes):
                    raise PermissionError("Live test requires an existing compatible index")
    sys.addaudithook(audit)
    return runtime


def main():
    if os.getenv("NATEQ_BACKEND_RUN_LIVE") != "1":
        raise SystemExit("Set NATEQ_BACKEND_RUN_LIVE=1 explicitly for this separate live integration test.")
    budget = UsageBudget()
    report = {"integration": "actual AgentService + RAG + existing copied index + HTTP application boundary",
              "outcome": "not_started", "groq_calls": 0, "reported_tokens": 0, "reserved_token_upper_bound": 0}
    started = perf_counter()
    try:
        runtime = prepare_runtime()
        from dataclasses import replace
        from src.Config.settings import NateqSettings
        from src.application.book_manager import BookManager
        from src.generation.LLM import make_llm
        from src.agentic.service import AgentService
        from src.backend.adapters.agent_adapter import AgentAdapter
        from src.backend.config import Settings
        from src.backend.main import create_app
        from fastapi.testclient import TestClient

        manager = BookManager(data_dir=runtime / "data", settings=replace(NateqSettings(),
            index_root=str(runtime / "indexes"), models_dir=str(runtime / "models")))
        llm = make_llm(manager.settings)
        # Public injection, limited to this test. Model, prompts, retries and source files stay unchanged.
        llm.max_tokens = 1024
        llm.request_timeout = 45
        client = llm.client._client._client
        client.event_hooks.setdefault("request", []).append(budget.before_request)
        client.event_hooks.setdefault("response", []).append(budget.after_response)
        agent = AgentService(manager=manager, project_root=ROOT, llm=llm)
        class ObservedService:
            def __init__(self):
                self.manager = manager
            def answer(self, question, *, book_id, session_id):
                before = perf_counter()
                try:
                    return agent.answer(question, book_id=book_id, session_id=session_id)
                except Exception as error:
                    report["agent_exception_type"] = type(error).__name__
                    if isinstance(error, ModuleNotFoundError):
                        report["missing_dependency"] = error.name
                    raise
                finally:
                    report["actual_agent_latency_seconds"] = round(perf_counter() - before, 3)
            def close(self):
                agent.close()
        adapter = AgentAdapter(project_root=ROOT, service_factory=ObservedService)
        with TestClient(create_app(agent=adapter, settings=Settings(request_timeout_seconds=900))) as http:
            assert len(http.get("/api/books").json()) >= 1
            inference_started = perf_counter()
            response = http.post("/api/chat", json={"question": "أين ولد صلاح الدين الأيوبي؟",
                                                   "book_id": "salah_al_din", "session_id": "backend-live-smoke"})
            report["agent_and_http_latency_seconds"] = round(perf_counter() - inference_started, 3)
            report["http_status"] = response.status_code
            if response.status_code == 200:
                body = response.json()
                assert body["book_id"] == "salah_al_din"
                assert body["answer"] and body["session_id"] == "backend-live-smoke"
                assert body["citations"] == [source["reference"] for source in body["cited_sources"]]
                assert not body["message"]["isDemo"]
                report.update(outcome="passed", domain_status=body["status"], citation_count=len(body["cited_sources"]))
            elif budget.quota_blocked:
                report["outcome"] = "blocked_provider_quota"
            elif budget.budget_blocked:
                report["outcome"] = "blocked_test_budget"
            else:
                report.update(outcome="failed", error_code=response.json().get("error", {}).get("code"))
    except Exception as error:
        # Exception messages can contain SDK internals. Only the exception type is recorded.
        report.update(outcome="blocked_environment", exception_type=type(error).__name__)
        if isinstance(error, ModuleNotFoundError):
            report["missing_dependency"] = error.name
    finally:
        report.update(groq_calls=budget.calls, reported_tokens=budget.reported_tokens,
                      reserved_token_upper_bound=budget.reserved_tokens, provider_http_statuses=budget.responses,
                      elapsed_seconds=round(perf_counter() - started, 3),
                      output_cap_for_test=1024, automatic_retries=0)
        path = ROOT / "docs/backend/live-smoke-results.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report["outcome"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
