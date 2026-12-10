"""Main model provider switch and OpenAI 429 handling; no provider requests."""
import httpx
import pytest

import src.generation.LLM as llm_module
from src.Config.settings import NateqSettings
from src.agentic.service import _provider_limit
from test_identity_grounding import forbid_provider_requests  # noqa: F401


@pytest.fixture
def llm_env(monkeypatch):
    """Isolate from the developer's private .env: only what a test sets is visible."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    for name in ("NATEQ_LLM_PROVIDER", "NATEQ_LLM_MODEL", "OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("env, error", [
    ({"NATEQ_LLM_PROVIDER": "anthropic"}, ValueError),
    ({"NATEQ_LLM_PROVIDER": "openai"}, ValueError),                                 # no model id
    ({"NATEQ_LLM_PROVIDER": "openai", "NATEQ_LLM_MODEL": "m"}, EnvironmentError),   # no key
    ({}, EnvironmentError),                                                        # Groq default, no key
])
def test_misconfiguration_fails_loudly(llm_env, env, error):
    for name, value in env.items():
        llm_env.setenv(name, value)
    with pytest.raises(error):
        llm_module.make_llm(NateqSettings())


def test_openai_main_model_has_no_retries_or_temperature(llm_env):
    pytest.importorskip("langchain_openai")
    llm_env.setenv("NATEQ_LLM_PROVIDER", "openai")
    llm_env.setenv("NATEQ_LLM_MODEL", "gpt-6.1-terra")
    llm_env.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")  # Constructing sends nothing.
    model = llm_module.make_llm(NateqSettings())
    assert (model.model_name, model.max_retries, model.temperature) == ("gpt-6.1-terra", 0, None)
    # The runtime attaches its 429 hooks to this HTTP client; retries must stay off there too.
    assert model.client._client.max_retries == 0
    assert isinstance(model.client._client._client.event_hooks, dict)


def test_groq_default_is_unchanged(llm_env):
    pytest.importorskip("langchain_groq")
    llm_env.setenv("GROQ_API_KEY", "gsk-test-not-a-real-key")
    model = llm_module.make_llm(NateqSettings())
    assert type(model).__name__ == "ChatGroq"
    assert model.model_name == NateqSettings().groq_model_name


@pytest.mark.parametrize("message, scope", [
    ("Rate limit reached for gpt-6.1-terra in organization org-x on tokens per min (TPM): "
     "Limit 30000, Used 29000, Requested 2000. Please try again in 2s.", "minute"),
    ("Rate limit reached for gpt-6.1-terra on requests per day (RPD): Limit 10000.", "daily"),
    ("You exceeded your current quota, please check your plan and billing details.", "unknown"),
])
def test_openai_rate_limit_bodies_are_classified(message, scope):
    response = httpx.Response(429, headers={"retry-after": "2"},
                              json={"error": {"message": message, "type": "tokens"}})
    error = _provider_limit(response)
    assert error.scope == scope
    assert error.retry_after == (2 if scope == "minute" else None)
