"""Lazy Python service for the existing NATEQ workflow and book-isolated memory."""

from dataclasses import replace
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import re
from threading import RLock
from time import monotonic
from uuid import uuid4
import logging

logger = logging.getLogger(__name__)


# A limit without a trusted provider wait (daily, unknown, or a minute limit with an
# invalid wait) admits one manual probe request after this interval. This is not a
# recovery promise: a repeated 429 blocks again, and time alone never sends a request.
QUOTA_PROBE_INTERVAL_SECONDS = 600.0

# Final statuses that send one question once to the escalation model (if configured).
# Provider/technical failures (exceptions, validation_error, quality_error) never escalate.
ESCALATION_STATUSES = frozenset({"partial_answer", "insufficient_evidence",
                                 "grounding_failed", "answer_quality_failed"})


def _model_id(model):
    return getattr(model, "model_name", None) or getattr(model, "model", None)


def _probe_seconds(value):
    """Validate the manual-probe interval; reject values that would allow tight loops."""
    if isinstance(value, bool):
        raise ValueError("quota_probe_seconds must be a number")
    seconds = float(value)
    if not (isfinite(seconds) and 60 <= seconds <= 86400):
        raise ValueError("quota_probe_seconds must be between 60 and 86400")
    return seconds


class ProviderRateLimitError(RuntimeError):
    """Public, sanitized quota metadata; never contains a provider response body.

    ``preflight`` is True only when a new manual call was rejected by the local
    latch before any graph node or provider request ran.
    """

    def __init__(self, message="Provider rate limit; no automatic retry", *, scope="unknown",
                 retry_after=None, preflight=False):
        super().__init__(message)
        self.scope = scope if isinstance(scope, str) and scope in {"minute", "daily", "unknown"} else "unknown"
        self.retry_after = _retry_seconds(retry_after) if self.scope == "minute" else None
        self.preflight = preflight is True


def _retry_seconds(value):
    """Accept the provider's numeric seconds only, bounded and never guessed."""
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return max(1, ceil(seconds)) if isfinite(seconds) and 0 <= seconds <= 86400 else None


def _provider_limit(response):
    """Classify an observed 429 without retaining/logging its raw body or secrets."""
    scope, retry_after = "unknown", None
    try:
        # HTTPX response hooks precede SDK body parsing. read() buffers this same
        # non-streamed response; it does not issue another provider request.
        read = getattr(response, "read", None)
        if callable(read):
            read()
        body = response.json()
        error = body.get("error", {}) if isinstance(body, dict) else {}
        message = error.get("message", "") if isinstance(error, dict) else ""
        if isinstance(message, str):
            if re.search(r"\b(?:TPD|RPD)\b|\b(?:tokens|requests)\s+per\s+day\b|\bdaily\b", message, re.I):
                scope = "daily"
            elif re.search(r"\b(?:TPM|RPM|ITPM|OTPM)\b|\b(?:tokens|requests)\s+per\s+minute\b", message, re.I):
                scope = "minute"
        if scope == "minute":
            retry_after = _retry_seconds(response.headers.get("retry-after"))
    except Exception:
        # Older test doubles and incomplete SDK responses remain safely blocked.
        pass
    return ProviderRateLimitError(scope=scope, retry_after=retry_after)


def _token_window_wait(response):
    """Read only the provider's documented TPM refill headers after success."""
    try:
        headers = response.headers
        limit = int(headers.get("x-ratelimit-limit-tokens", ""))
        remaining = int(headers.get("x-ratelimit-remaining-tokens", ""))
        value = headers.get("x-ratelimit-reset-tokens", "")
        if not (limit > 0 and 0 <= remaining < limit and isinstance(value, str)):
            return None
        duration = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value)
        if duration is None or not any(duration.groups()):
            return None
        seconds = sum(float(part or 0) * scale for part, scale in zip(duration.groups(), (3600, 60, 1)))
        return _retry_seconds(seconds) if seconds > 0 else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _block_provider(owner, error):
    now = monotonic()
    owner._quota_blocked = True
    owner._quota_error = error
    owner._quota_blocked_at = now
    owner._quota_resume_at = (now + error.retry_after
        if error.scope == "minute" and error.retry_after is not None else None)


def _release_provider(owner):
    owner._quota_blocked = False
    owner._quota_error = None
    owner._quota_resume_at = None
    owner._quota_blocked_at = None


def _check_provider(owner, *, new_manual_call=False):
    """Release a block only at a new public call, never in-flight.

    A trusted minute wait releases when it elapses. A block without a trusted
    wait admits one manual probe after the configured interval; the next 429
    blocks again through the normal response hook.
    """
    if not owner._quota_blocked:
        return
    error = getattr(owner, "_quota_error", None) or ProviderRateLimitError()
    resume_at = getattr(owner, "_quota_resume_at", None)
    now = monotonic()
    if new_manual_call:
        if error.scope == "minute" and resume_at is not None and now >= resume_at:
            _release_provider(owner)
            return
        blocked_at = getattr(owner, "_quota_blocked_at", None)
        interval = getattr(owner, "_quota_probe_seconds", QUOTA_PROBE_INTERVAL_SECONDS)
        if resume_at is None and blocked_at is not None and now - blocked_at >= interval:
            _release_provider(owner)
            return
    remaining = max(1, ceil(resume_at - now)) if resume_at is not None else None
    raise ProviderRateLimitError(scope=error.scope, retry_after=remaining,
                                 preflight=new_manual_call) from None


def _default_manager(root: Path, data_dir):
    """Resolve existing paths without changing any retrieval settings or files."""
    from src.application.book_manager import BookManager
    from src.Config.settings import NateqSettings

    settings = NateqSettings()
    settings = replace(settings, index_root=str(root / settings.index_root),
                       models_dir=str(root / settings.models_dir))
    return BookManager(data_dir=data_dir or root / "data", settings=settings)


def _validate_input(question, session_id):
    """Reject invalid questions and session identifiers before model loading."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    if session_id is not None and (
        not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 128
    ):
        raise ValueError("session_id must be a nonempty string of at most 128 characters")


def _validate_pages(pages):
    """None, or a (first, last) pair of page numbers with first <= last."""
    if pages is None:
        return None
    try:
        first, last = pages
    except (TypeError, ValueError):
        raise ValueError("pages must be (first, last)") from None
    if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 1 for value in (first, last)) \
            or first > last:
        raise ValueError("pages must be (first, last) page numbers")
    return (first, last)


class AgentRuntime:
    """Own one book's lazy graph, client hooks and short-term conversation state.

    This preserves the prior AgenticRuntime public ask/namespace contract while
    loading ordinary Python modules instead of reading or executing a notebook.
    """

    def __init__(self, *, book_id=None, data_dir=None, project_root=None,
                 manager=None, llm=None, config=None, judge_llm=None, escalation_llm=None,
                 answer_cache=None, quota_probe_seconds=QUOTA_PROBE_INTERVAL_SECONDS):
        """Validate settings and book selection without weights or API clients."""
        from src.agentic.config import AgenticConfig

        self._quota_probe_seconds = _probe_seconds(quota_probe_seconds)
        self._root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.manager = manager if manager is not None else _default_manager(self._root, data_dir)
        book = self.manager.registry.get_book(book_id)
        self._book_id, self._book_title = book["book_id"], book["title"]
        self.config = config or AgenticConfig()
        self._llm_override = llm
        self._judge_override = judge_llm
        self._escalation_override = escalation_llm
        self._escalation_generator = None
        self._escalation_model = None
        self._answer_cache_override = answer_cache
        self._answer_cache = None
        self._cache_fingerprint = None
        self._module = None
        self._http = None
        self._extra_http = []
        self._quota_blocked = False
        self._quota_error = None
        self._quota_resume_at = None
        self._quota_blocked_at = None
        self._next_question_at = None
        self._pending_turns = {}
        self._closed = False
        self._lock = RLock()
        self._thread_prefix = uuid4().hex

    @property
    def book_id(self):
        """Return the immutable book selection for this runtime's sessions."""
        return self._book_id

    @property
    def namespace(self):
        """Expose isolated Python bindings and the compiled graph for diagnostics."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The Agentic runtime is closed")
            if self._module is None:
                from src.agentic.context import AgentContext
                from src.agentic.graph import build_graph

                rag = self.manager.get_rag(self.book_id)
                llm = self._llm_override if self._llm_override is not None else rag.llm
                if self._llm_override is None:
                    # Which model answers (id only), so a provider switch is visible in the log.
                    logger.warning("agent_main_model model=%s",
                                   getattr(llm, "model_name", None) or getattr(llm, "model", None))
                judge = self._judge_override
                if judge is None and self._llm_override is None:
                    # Real runs only: an injected test model never reads the environment.
                    from src.generation.LLM import make_judge_llm
                    judge = make_judge_llm()
                if judge is not None:
                    # Model id only; keys and provider responses are never logged.
                    # WARNING level: the server shows only warnings from agent loggers.
                    logger.warning("agent_judge_model model=%s",
                                getattr(judge, "model_name", None) or getattr(judge, "model", None))
                context = AgentContext(manager=self.manager, rag=rag, llm=llm,
                                       book_id=self.book_id, config=self.config, judge_llm=judge)
                context.provider_quota_guard = lambda: _check_provider(self)
                context.graph = build_graph(context)
                self._http = self._hook_client(context.llm)
                escalation = self._escalation_override
                if escalation is None and self._llm_override is None:
                    # Real runs only, like the judge: test models never read the environment.
                    from src.generation.LLM import make_escalation_llm
                    escalation = make_escalation_llm()
                if escalation is not None:
                    self._escalation_model = _model_id(escalation)
                    logger.warning("agent_escalation_model model=%s", self._escalation_model)
                    structured = getattr(escalation, "with_structured_output", None)
                    from src.agentic.schemas.outputs import RAGAnswer
                    self._escalation_generator = structured(
                        RAGAnswer, method=self.config.structured_output_method,
                        strict=self.config.structured_output_strict) if callable(structured) else escalation
                    http = self._hook_client(escalation)
                    if http is not None and http is not self._http:
                        self._extra_http.append(http)
                self._open_answer_cache(rag, context)
                self._module = context
            return self._module

    def _open_answer_cache(self, rag, context):
        """Attach the accepted-answer cache and the fingerprint its keys depend on."""
        from src.agentic.answer_cache import AnswerCache, cache_enabled_path, code_fingerprint
        cache = self._answer_cache_override
        if cache is None and self._llm_override is None:
            # Real runs only: injected test models never touch the cache file.
            path = cache_enabled_path(self._root)
            cache = AnswerCache(path) if path is not None else None
        if cache is None:
            return
        index = str(getattr(getattr(rag, "settings", None), "index_root", "") or "")
        parts = [self.book_id, Path(index).name, code_fingerprint(self._root), repr(self.config),
                 _model_id(context.llm), _model_id(getattr(context, "judge_llm", None)),
                 self._escalation_model]
        self._cache_fingerprint = sha256(json.dumps(parts, default=str).encode()).hexdigest()
        self._answer_cache = cache
        logger.warning("agent_answer_cache enabled=yes")

    def _cached_answer(self, context, config, question, session):
        """Return a stored accepted answer for a first-turn question, or (key, None).

        Follow-up questions are never served from the cache, because their meaning
        depends on the conversation. A hit is recorded in the conversation memory
        exactly as if the graph had produced it, so later follow-ups still work.
        """
        from src.agentic.answer_cache import AnswerCache
        if self._answer_cache is None or context.graph.get_state(config).values.get("messages"):
            return None, None
        key = AnswerCache.key(self.book_id, question, self._cache_fingerprint)
        payload = self._answer_cache.get(key)
        if payload is None:
            return key, None
        from langchain_core.messages import AIMessage, HumanMessage
        context.graph.update_state(config, {
            "messages": [HumanMessage(content=question.strip()), AIMessage(content=payload["answer"])],
            "question": question.strip(), "answer": payload["answer"],
            "final_answer": payload["answer"], "status": payload["status"],
            "citations": list(payload.get("citations") or []),
            "cited_sources": list(payload.get("cited_sources") or []),
        }, as_node="final_response")
        return key, {**payload, "question": question.strip(), "session_id": session}

    def _hook_client(self, model):
        """Attach the 429 latch to a model's HTTP client; return that client or None."""
        client = getattr(getattr(model, "client", None), "_client", None)
        http = getattr(client, "_client", None)
        if not isinstance(getattr(http, "event_hooks", None), dict):
            return None
        if getattr(model, "max_retries", None) != 0 or getattr(client, "max_retries", None) != 0:
            raise ValueError("Provider retries must remain disabled")
        if self._before_request not in http.event_hooks.setdefault("request", []):
            http.event_hooks["request"].append(self._before_request)
            http.event_hooks.setdefault("response", []).append(self._after_response)
        return http

    def _before_request(self, request):
        """Reject later requests after the first observed provider rate limit."""
        _check_provider(self)

    def _after_response(self, response):
        """Record 429 and its safe cooldown; never retry the request here."""
        if response.status_code == 429:
            _block_provider(self, _provider_limit(response))
        elif 200 <= response.status_code < 300:
            wait = _token_window_wait(response)
            self._next_question_at = monotonic() + wait if wait is not None else None

    def ask(self, question: str, *, session_id: str | None = None,
            pages: tuple[int, int] | None = None) -> dict:
        """Run the unchanged graph and expose only its final, gated response.

        ``pages`` (first, last) restricts retrieval to one chapter for this
        question only. Such answers never use or fill the answer cache.
        """
        _validate_input(question, session_id)
        pages = _validate_pages(pages)
        with self._lock:
            _check_provider(self, new_manual_call=True)
            context = self.namespace
            from langchain_core.messages import HumanMessage

            session = session_id if session_id is not None else uuid4().hex
            config = {"configurable": {"thread_id": f"{self._thread_prefix}:{session}"},
                      "recursion_limit": self.config.recursion_limit}
            # A 429 leaves LangGraph's failed node pending in its checkpoint.
            # Resume only the same unfinished question in the same book/session.
            # A new input would restart routing/generation and append the user again.
            resume = self._pending_turns.pop(session, None) == question.strip()
            from src.agentic.token_usage import TokenUsageCallback
            usage = TokenUsageCallback()
            cache_key = None
            if not resume and pages is None:
                cache_key, cached = self._cached_answer(context, config, question, session)
                if cached is not None:
                    # No provider request was made for this answer.
                    usage.log(self.book_id, answer_cache="hit")
                    return cached
            escalated = False
            can_escalate = self._escalation_generator is not None and not resume
            # The conversation point before this turn; an escalated retry forks from it.
            before = context.graph.get_state(config) if can_escalate else None
            config["callbacks"] = [usage]
            # Set for this question only; the lock keeps other questions out meanwhile.
            context.PAGE_SCOPE = pages
            try:
                state = context.graph.invoke(None if resume else {
                    "messages": [HumanMessage(content=question.strip())]}, config)
                if can_escalate and self._should_escalate(state):
                    retried = self._escalate(context, config, before, question, state)
                    if retried is not None:
                        state, escalated = retried, True
            except Exception:
                # Any provider limit keeps the checkpoint resumable: a later manual
                # call (minute wait or probe) continues the failed node only.
                if self._quota_blocked and self._quota_error:
                    self._pending_turns[session] = question.strip()
                _check_provider(self)
                raise
            finally:
                context.PAGE_SCOPE = None
                # Counts only (node, role, model id, token integers); never question text.
                # miss: looked up, not found; skip: follow-up or resume; off: no cache.
                usage.log(self.book_id, escalated=escalated, answer_cache=(
                    "miss" if cache_key else "off" if self._answer_cache is None else "skip"))
            _check_provider(self)
            final = str(state.get("final_answer") or "")
            if not final:
                raise RuntimeError("The Agentic graph returned no final response")
            sources = list(state.get("cited_sources") or [])
            response = {
                "book_id": self.book_id, "book_title": self._book_title,
                "question": question.strip(), "session_id": session,
                "answer": final, "answer_with_sources": final,
                "status": state.get("status"), "citations": list(state.get("citations") or []),
                "sources": sources, "cited_sources": sources,
                "checks": {"structural": bool(state.get("validation_passed")),
                           "semantic": bool(state.get("semantic_passed")),
                           "quality": bool(state.get("quality_passed"))},
            }
            if cache_key and response["status"] == "answered" and all(response["checks"].values()):
                # Only fully accepted answers; never the question text or the session id.
                self._answer_cache.put(cache_key, self.book_id, {
                    name: value for name, value in response.items() if name not in {"question", "session_id"}})
            return response

    @staticmethod
    def _should_escalate(state):
        """Escalate a finished non-answer, but not one that had no retrieved sources."""
        status = state.get("status")
        if status not in ESCALATION_STATUSES:
            return False
        return status != "insufficient_evidence" or bool(state.get("sources"))

    def _escalate(self, context, config, before, question, primary):
        """Ask the same question once more with the escalation model writing the answer.

        Only answer generation changes; routing, retrieval, every validator and
        the judge stay the same. The retry forks from the checkpoint before this
        turn, so the conversation keeps only the answer that is returned. Returns
        the new final state, or None when the fork point cannot be established.
        """
        from langchain_core.messages import HumanMessage

        fork = {**config, "configurable": dict(config["configurable"])}
        checkpoint_id = ((getattr(before, "config", None) or {}).get("configurable") or {}).get("checkpoint_id")
        if checkpoint_id:
            fork["configurable"]["checkpoint_id"] = checkpoint_id
        else:
            # First turn of a session: discard the failed attempt instead of forking.
            delete = getattr(getattr(context.graph, "checkpointer", None), "delete_thread", None)
            if not callable(delete):
                return None
            delete(config["configurable"]["thread_id"])
        logger.warning("agent_escalated from=%s to=%s status=%s",
                       _model_id(context.llm), self._escalation_model, primary.get("status"))
        original = context.structured_llm
        context.structured_llm = self._escalation_generator
        try:
            return context.graph.invoke({"messages": [HumanMessage(content=question.strip())]}, fork)
        finally:
            context.structured_llm = original

    def forget_session(self, session_id: str) -> bool:
        """Delete one session's checkpoint thread; False if it cannot be confirmed."""
        with self._lock:
            self._pending_turns.pop(session_id, None)
            if self._module is None:
                return True  # The graph was never built, so no checkpoint exists.
            saver = getattr(self._module.graph, "checkpointer", None)
            delete = getattr(saver, "delete_thread", None)
            if not callable(delete):
                return False
            delete(f"{self._thread_prefix}:{session_id}")
            return True

    def close(self):
        """Remove owned hooks and discard in-memory bindings without touching RAG."""
        with self._lock:
            for http in [item for item in (self._http, *self._extra_http) if item is not None]:
                for event, hook in (("request", self._before_request), ("response", self._after_response)):
                    hooks = http.event_hooks.get(event, [])
                    if hook in hooks:
                        hooks.remove(hook)
            self._http = None
            self._extra_http = []
            if self._answer_cache is not None and self._answer_cache_override is None:
                self._answer_cache.close()
            self._answer_cache = None
            self._module = None
            self._pending_turns.clear()
            self._closed = True

    def __enter__(self):
        """Enter without eagerly loading models."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release owned bindings on normal completion or errors."""
        self.close()


class AgentService:
    """Serve multiple existing books with isolated sessions and one quota latch.

    Reuse this service across requests within one process. Memory is temporary;
    the same session identifier in another book always has a different graph.
    The lock serializes shared BookManager access and CPU model initialization.
    """

    def __init__(self, *, manager=None, data_dir=None, project_root=None, config=None, llm=None,
                 judge_llm=None, quota_probe_seconds=QUOTA_PROBE_INTERVAL_SECONDS):
        """Construct only a catalog and settings; model initialization stays lazy."""
        from src.agentic.config import AgenticConfig

        self._quota_probe_seconds = _probe_seconds(quota_probe_seconds)
        self._root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.manager = manager if manager is not None else _default_manager(self._root, data_dir)
        self.config = config or AgenticConfig()
        self._llm = llm
        self._judge_llm = judge_llm
        self._runtimes = {}
        self._closed = False
        self._quota_blocked = False
        self._quota_error = None
        self._quota_resume_at = None
        self._quota_blocked_at = None
        self._lock = RLock()

    def runtime_for(self, book_id=None):
        """Return a lazy book-specific runtime for diagnostics or explicit loading."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The Agentic service is closed")
            _check_provider(self, new_manual_call=True)
            book = self.manager.registry.get_book(book_id)
            key = book["book_id"]
            if key not in self._runtimes:
                self._runtimes[key] = AgentRuntime(book_id=key, manager=self.manager,
                    project_root=self._root, config=self.config, llm=self._llm,
                    judge_llm=self._judge_llm, quota_probe_seconds=self._quota_probe_seconds)
            return self._runtimes[key]

    @property
    def next_request_after_seconds(self):
        """Safe transport pacing metadata; no call is sent or scheduled by this read."""
        with self._lock:
            now = monotonic()
            return max((max(0, ceil(runtime._next_question_at - now))
                        for runtime in self._runtimes.values() if runtime._next_question_at is not None), default=0)

    def answer(self, question: str, *, book_id: str | None = None,
               session_id: str | None = None, pages: tuple[int, int] | None = None) -> dict:
        """Answer through the real workflow and preserve the established output schema."""
        _validate_input(question, session_id)
        with self._lock:
            runtime = self.runtime_for(book_id)
            # Books share one provider client, so every runtime's request hook sees
            # each request. A manual call must therefore pass every runtime latch,
            # otherwise another book's stale block would reject this book's request.
            for other in self._runtimes.values():
                _check_provider(other, new_manual_call=True)
            try:
                if pages is not None:
                    return runtime.ask(question, session_id=session_id, pages=pages)
                return runtime.ask(question, session_id=session_id)
            except ProviderRateLimitError as error:
                # A local preflight rejection must not restart an existing probe interval.
                if not (error.preflight and self._quota_blocked):
                    _block_provider(self, error)
                raise

    def forget_session(self, book_id: str, session_id: str) -> bool:
        """Drop an expired session's memory in its book runtime (no provider call)."""
        with self._lock:
            runtime = self._runtimes.get(book_id)
            return True if runtime is None else runtime.forget_session(session_id)

    def close(self):
        """Close every owned runtime without resetting or rebuilding book indexes."""
        with self._lock:
            for runtime in self._runtimes.values():
                runtime.close()
            self._runtimes.clear()
            self._closed = True

    def __enter__(self):
        """Support explicit application dependency lifecycle management."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release the service at application shutdown."""
        self.close()
