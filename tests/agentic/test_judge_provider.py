"""A separate judge model (e.g. OpenAI) for semantic/quality judging; no provider requests."""
from types import SimpleNamespace

import pytest

import src.generation.LLM as llm_module
from src.agentic.config import AgenticConfig
from src.agentic.context import AgentContext
from src.agentic.service import AgentRuntime
from test_identity_grounding import OfflineModel, forbid_provider_requests  # noqa: F401
from test_checkpoint_quota_resume import prepared_service


@pytest.fixture
def judge_env(monkeypatch):
    """Isolate from the developer's private .env: only what a test sets is visible."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    for name in ("NATEQ_JUDGE_PROVIDER", "NATEQ_JUDGE_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("provider", [None, "groq", " GROQ "])
def test_default_keeps_judging_on_the_generation_model(judge_env, provider):
    if provider is not None:
        judge_env.setenv("NATEQ_JUDGE_PROVIDER", provider)
    assert llm_module.make_judge_llm() is None


@pytest.mark.parametrize("env, error", [
    ({"NATEQ_JUDGE_PROVIDER": "anthropic"}, ValueError),
    ({"NATEQ_JUDGE_PROVIDER": "openai"}, ValueError),                       # no model id
    ({"NATEQ_JUDGE_PROVIDER": "openai", "NATEQ_JUDGE_MODEL": "m"}, EnvironmentError),  # no key
])
def test_misconfiguration_fails_loudly(judge_env, env, error):
    for name, value in env.items():
        judge_env.setenv(name, value)
    with pytest.raises(error):
        llm_module.make_judge_llm()


def test_openai_judge_is_built_without_retries_or_temperature(judge_env):
    pytest.importorskip("langchain_openai")
    judge_env.setenv("NATEQ_JUDGE_PROVIDER", "openai")
    judge_env.setenv("NATEQ_JUDGE_MODEL", "gpt-6.1-terra")
    judge_env.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")  # Constructing sends nothing.
    judge = llm_module.make_judge_llm()
    assert judge.model_name == "gpt-6.1-terra"
    assert judge.max_retries == 0
    assert judge.temperature is None


class Recorder:
    """Minimal chat-model double that remembers which model a binding came from."""

    def __init__(self, name):
        self.name = name

    def model_copy(self, **kwargs):
        return self

    def with_structured_output(self, *args, **kwargs):
        return SimpleNamespace(source=self.name)


def context_with(judge=None):
    return AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=Recorder("main"),
                        book_id="salah_al_din", config=AgenticConfig(), judge_llm=judge)


def test_judges_use_the_judge_model_and_generation_does_not():
    context = context_with(Recorder("judge"))
    for name in ("semantic_llm", "semantic_rescue_llm", "v11_judge_llm", "v11_recovery_llm",
                 "v12_judge_llm", "v12_recovery_llm", "quality_llm"):
        assert getattr(context, name).source == "judge", name
    for name in ("structured_llm", "router_llm"):
        assert getattr(context, name).source == "main", name


def test_without_a_judge_model_everything_stays_on_the_main_model():
    context = context_with()
    assert context.v12_judge_llm.source == "main"
    assert context.quality_llm.source == "main"


def runtime_with(**kwargs):
    rag = SimpleNamespace(llm=OfflineModel())
    manager = SimpleNamespace(registry=SimpleNamespace(get_book=lambda book_id=None: {
        "book_id": "al_raheeq", "title": "Test book"}), get_rag=lambda book_id: rag)
    return AgentRuntime(book_id="al_raheeq", manager=manager, **kwargs)


def test_injected_models_never_read_the_judge_environment(monkeypatch):
    def forbidden():
        raise AssertionError("Injected test models must not build a judge from the environment")
    monkeypatch.setattr(llm_module, "make_judge_llm", forbidden)
    judge = OfflineModel()
    assert runtime_with(llm=OfflineModel(), judge_llm=judge).namespace.judge_llm is judge
    runtime = runtime_with(llm=OfflineModel())
    assert runtime.namespace.judge_llm is runtime.namespace.llm


def test_real_runtime_uses_the_configured_judge(monkeypatch):
    judge = OfflineModel()
    monkeypatch.setattr(llm_module, "make_judge_llm", lambda: judge)
    assert runtime_with().namespace.judge_llm is judge


def test_judge_provider_failure_withholds_the_answer_without_blocking_groq(monkeypatch):
    service, runtime, context, calls, now, question = prepared_service(monkeypatch, "none", failures=0)

    def judge_failure(messages):
        raise RuntimeError("Synthetic judge provider 429")  # e.g. OpenAI rate limit
    context.v12_judge_llm = SimpleNamespace(invoke=judge_failure)
    result = service.answer(question, book_id="al_raheeq", session_id="s1")
    assert result["status"] != "answered"
    # The judge provider's error must not latch the generation provider (Groq).
    assert not runtime._quota_blocked and not service._quota_blocked
    service.close()
