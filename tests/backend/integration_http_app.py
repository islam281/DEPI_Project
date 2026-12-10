"""Full-stack QA factory. Production continues to use src.backend.main:app."""
from dataclasses import replace
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "docs/integration/live-server-results.json"


class TokenBudget:
    """Keep spent/unknown usage plus the active request's worst case below the cap."""
    def __init__(self, report):
        self.report = report
        self.calls = 0
        self.reported = 0
        self.unreported_reservations = 0
        self.pending_reservation = 0
        self.prior = int(os.getenv("NATEQ_GROQ_PRIOR_TOKENS", "6832"))
        self.max_exposure = self.prior
        self.quota_blocked = False
        self.budget_blocked = False
        self.http_statuses = []
        self._lock = Lock()

    def save(self):
        self.report["usage"] = {"calls": self.calls, "reported_tokens": self.reported,
            "prior_known_tokens": self.prior, "unreported_reserved_tokens": self.unreported_reservations,
            "max_token_exposure": self.max_exposure, "limit": 60000,
            "quota_blocked": self.quota_blocked, "budget_blocked": self.budget_blocked,
            "provider_http_statuses": self.http_statuses, "automatic_retries": 0}
        RESULT.write_text(json.dumps(self.report, ensure_ascii=False, indent=2), encoding="utf8")

    def before(self, request):
        if (request.url.scheme != "https" or request.url.host != "api.groq.com"
            or request.url.path != "/openai/v1/chat/completions" or request.method != "POST"):
            raise RuntimeError("QA permits only the authorized Groq completion endpoint")
        with self._lock:
            payload = json.loads(request.content)
            cap = payload.get("max_completion_tokens", payload.get("max_tokens"))
            if self.pending_reservation:
                self.unreported_reservations += self.pending_reservation
                self.pending_reservation = 0
            reservation = len(request.content) + int(cap or 0)
            exposure = self.prior + self.reported + self.unreported_reservations + reservation
            if self.quota_blocked or not cap or exposure > 60000 or self.calls >= 18:
                self.budget_blocked = not self.quota_blocked
                self.save()
                raise RuntimeError("QA quota or token budget stop")
            self.pending_reservation = reservation
            self.max_exposure = max(self.max_exposure, exposure)
            self.calls += 1
            self.save()

    def after(self, response):
        response.read()
        with self._lock:
            self.http_statuses.append(response.status_code)
            self.quota_blocked |= response.status_code == 429
            try:
                usage = response.json().get("usage", {}).get("total_tokens")
            except (ValueError, AttributeError):
                usage = None
            if isinstance(usage, int):
                self.reported += usage
            elif response.status_code != 429:
                self.unreported_reservations += self.pending_reservation
            self.pending_reservation = 0
            self.save()


def create_integration_app():
    if os.getenv("NATEQ_INTEGRATION_LIVE") != "1":
        from fake_http_app import create_test_app
        return create_test_app()

    from live_smoke import prepare_runtime
    from src.backend.adapters.agent_adapter import AgentAdapter
    from src.backend.config import Settings
    from src.backend.main import create_app

    report = {"mode": "live", "answers": [], "output_cap_for_test": 1024,
              "runtime_directory": None, "models_loaded_lazily": True}
    budget = TokenBudget(report)

    class ObservedService:
        def __init__(self):
            from src.Config.settings import NateqSettings
            from src.application.book_manager import BookManager
            from src.generation.LLM import make_llm
            from src.agentic.service import AgentService
            runtime = prepare_runtime()
            report["runtime_directory"] = str(runtime)
            self.manager = BookManager(data_dir=runtime / "data", settings=replace(NateqSettings(),
                index_root=str(runtime / "indexes"), models_dir=str(runtime / "models")))
            llm = make_llm(self.manager.settings)
            llm.max_tokens = 1024  # Public test-only injection; no protected config file changes.
            self.provider = llm.client._client
            self.provider._client.event_hooks.setdefault("request", []).append(budget.before)
            self.provider._client.event_hooks.setdefault("response", []).append(budget.after)
            self.agent = AgentService(manager=self.manager, project_root=ROOT, llm=llm)
            budget.save()

        def answer(self, question, *, book_id, session_id):
            started = perf_counter()
            initial_calls, initial_tokens = budget.calls, budget.reported
            entry = {"question": question, "book_id": book_id, "session_id": session_id}
            try:
                result = self.agent.answer(question, book_id=book_id, session_id=session_id)
                entry.update(status=result["status"], citations=result["citations"])
                return result
            except Exception as error:
                entry["exception_type"] = type(error).__name__
                raise
            finally:
                entry.update(agent_duration_ms=round((perf_counter() - started) * 1000, 3),
                    groq_calls=budget.calls - initial_calls, reported_tokens=budget.reported - initial_tokens)
                report["answers"].append(entry)
                budget.save()

        def close(self):
            self.agent.close()
            self.provider.close()
            budget.save()

    return create_app(agent=AgentAdapter(project_root=ROOT, service_factory=ObservedService),
                      settings=Settings(request_timeout_seconds=900))
