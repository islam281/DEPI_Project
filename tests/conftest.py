"""Shared test isolation for tests/agentic and tests/backend."""
import pytest


@pytest.fixture(autouse=True)
def judge_on_generation_model(monkeypatch):
    """Keep tests independent of the developer's private .env judge settings.

    load_dotenv() never overrides a variable that is already set, so this keeps
    every test on the scripted generation model unless a test sets its own value.
    """
    monkeypatch.setenv("NATEQ_JUDGE_PROVIDER", "groq")
    # Empty means "no escalation model"; set (not deleted) so .env cannot fill it in.
    monkeypatch.setenv("NATEQ_ESCALATION_MODEL", "")
    # Real-run answer cache stays off in tests unless a test injects one.
    monkeypatch.setenv("NATEQ_ANSWER_CACHE", "0")
