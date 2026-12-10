"""Accepted-answer cache: real graph and checkpoints, temporary SQLite file, no provider requests."""
import logging

from langchain_core.messages import AIMessage, HumanMessage

from src.agentic.answer_cache import AnswerCache, normalize_question
from test_checkpoint_quota_resume import prepared_service
from test_escalation import with_escalation
from test_identity_grounding import forbid_provider_requests  # noqa: F401


def test_spelling_variants_share_one_key_and_other_questions_do_not():
    base = normalize_question("من هو العاضد؟")
    assert normalize_question("مَنْ هُوَ العاضدُ ?") == base
    assert normalize_question("  من   هو  العاضد ") == base
    assert normalize_question("مَن هو إبراهيم؟") == normalize_question("من هو ابراهيم")
    assert normalize_question("من هو العادل؟") != base


def test_keys_depend_on_book_and_fingerprint(tmp_path):
    key = AnswerCache.key("salah_al_din", "من هو العاضد؟", "fp1")
    assert key == AnswerCache.key("salah_al_din", "مَن هو العاضد", "fp1")
    assert key != AnswerCache.key("al_raheeq", "من هو العاضد؟", "fp1")
    assert key != AnswerCache.key("salah_al_din", "من هو العاضد؟", "fp2")


def test_entries_expire(tmp_path):
    now = [1000.0]
    cache = AnswerCache(tmp_path / "a.sqlite", max_age_days=1, clock=lambda: now[0])
    cache.put("k", "b", {"answer": "x"})
    assert cache.get("k") == {"answer": "x"}
    now[0] += 2 * 86400
    assert cache.get("k") is None
    cache.close()


def attach(runtime, tmp_path):
    cache = AnswerCache(tmp_path / "answers.sqlite")
    runtime._answer_cache, runtime._cache_fingerprint = cache, "test-fingerprint"
    return cache


def test_a_repeated_first_question_is_served_without_any_model_call(monkeypatch, tmp_path, caplog):
    service, runtime, context, calls, _, question = prepared_service(monkeypatch, "none", failures=0)
    attach(runtime, tmp_path)
    first = service.answer(question, book_id="al_raheeq", session_id="s1")
    assert first["status"] == "answered"
    before = dict(calls)
    with caplog.at_level(logging.WARNING):
        second = service.answer(question.strip() + " ؟", book_id="al_raheeq", session_id="s2")
    assert dict(calls) == before  # No router, generation or judge call.
    assert second["answer"] == first["answer"] and second["citations"] == first["citations"]
    assert second["session_id"] == "s2" and second["status"] == "answered"
    assert "answer_cache=hit" in "\n".join(record.getMessage() for record in caplog.records)
    # The hit is in s2's memory exactly like a generated turn, with nothing pending.
    state = context.graph.get_state({"configurable": {"thread_id": f"{runtime._thread_prefix}:s2"}})
    assert [type(m) for m in state.values["messages"]] == [HumanMessage, AIMessage]
    assert state.values["messages"][-1].content == first["answer"] and state.next == ()
    service.close()


def test_follow_ups_are_never_served_from_the_cache(monkeypatch, tmp_path):
    service, runtime, context, calls, _, question = prepared_service(monkeypatch, "none", failures=0)
    attach(runtime, tmp_path)
    service.answer(question, book_id="al_raheeq", session_id="s1")
    service.answer(question, book_id="al_raheeq", session_id="s2")  # Cache hit.
    generated = calls["generation"]
    service.answer(question, book_id="al_raheeq", session_id="s2")  # Same text, but a follow-up.
    assert calls["generation"] == generated + 1
    messages = context.graph.get_state(
        {"configurable": {"thread_id": f"{runtime._thread_prefix}:s2"}}).values["messages"]
    assert sum(isinstance(m, HumanMessage) for m in messages) == 2
    service.close()


def test_rejected_answers_are_not_stored(monkeypatch, tmp_path):
    service, runtime, _, calls, _, question = with_escalation(monkeypatch, ["unsupported", "unsupported"])
    runtime._escalation_generator = None
    attach(runtime, tmp_path)
    assert service.answer(question, book_id="al_raheeq", session_id="s1")["status"] == "grounding_failed"
    assert service.answer(question, book_id="al_raheeq", session_id="s2")["status"] == "grounding_failed"
    assert calls["generation"] == 2  # The second session asked the model again.
    service.close()


def test_the_cache_file_never_contains_the_question(monkeypatch, tmp_path):
    service, runtime, _, _, _, question = prepared_service(monkeypatch, "none", failures=0)
    cache = attach(runtime, tmp_path)
    service.answer(question, book_id="al_raheeq", session_id="s1")
    cache.close()
    raw = (tmp_path / "answers.sqlite").read_bytes()
    assert question.strip().encode() not in raw
    service.close()
