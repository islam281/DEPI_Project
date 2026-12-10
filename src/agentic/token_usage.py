"""Per-question token accounting by graph node and model role (counts only, no text).

A LangChain callback records the provider-reported usage of every chat-model call
made while one question runs. It never stores prompts, answers or provider bodies:
only node names, role tags, model ids and integer token counts.
"""

from collections import defaultdict
from threading import Lock
import logging

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)

# Role tags are attached to judge bindings in AgentContext; untagged calls are "main".
ROLE_TAG_PREFIX = "nateq:"


def _role(tags):
    for tag in tags or ():
        if isinstance(tag, str) and tag.startswith(ROLE_TAG_PREFIX):
            return tag[len(ROLE_TAG_PREFIX):]
    return "main"


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _usage(response):
    """Read provider-reported usage from an LLMResult; zeros when it is absent."""
    usage = None
    for generations in getattr(response, "generations", None) or ():
        for generation in generations or ():
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
            if usage:
                break
        if usage:
            break
    if usage:
        details_in = usage.get("input_token_details") or {}
        details_out = usage.get("output_token_details") or {}
        return (_int(usage.get("input_tokens")), _int(details_in.get("cache_read")),
                _int(usage.get("output_tokens")), _int(details_out.get("reasoning")))
    legacy = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    return (_int(legacy.get("prompt_tokens")), 0, _int(legacy.get("completion_tokens")), 0)


class TokenUsageCallback(BaseCallbackHandler):
    """Aggregate usage per (node, role, model) for one question."""

    raise_error = False  # Accounting must never break or alter an answer.

    def __init__(self):
        self._lock = Lock()
        self._runs = {}
        self._rows = defaultdict(lambda: {"calls": 0, "errors": 0, "input": 0,
                                          "cached": 0, "output": 0, "reasoning": 0})

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kwargs):
        metadata = metadata or {}
        node = metadata.get("langgraph_node") or "outside_graph"
        model = metadata.get("ls_model_name") or "unknown"
        with self._lock:
            self._runs[run_id] = (str(node), _role(tags), str(model))

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self._lock:
            key = self._runs.pop(run_id, None)
            if key is None:
                return
            row = self._rows[key]
            row["calls"] += 1
            for name, value in zip(("input", "cached", "output", "reasoning"), _usage(response)):
                row[name] += value

    def on_llm_error(self, error, *, run_id, **kwargs):
        # A failed call may still be billed; its usage is unknown, so only count it.
        with self._lock:
            key = self._runs.pop(run_id, None)
            if key is not None:
                self._rows[key]["calls"] += 1
                self._rows[key]["errors"] += 1

    def rows(self):
        """Return a sorted snapshot: [(node, role, model, counts_dict), ...]."""
        with self._lock:
            return [(node, role, model, dict(counts))
                    for (node, role, model), counts in sorted(self._rows.items())]

    def log(self, book_id, escalated=False, answer_cache="off"):
        """Write one WARNING line per row plus a total; ids and integers only."""
        total = defaultdict(int)
        for node, role, model, counts in self.rows():
            for name, value in counts.items():
                total[name] += value
            logger.warning(
                "agent_token_usage book=%s node=%s role=%s model=%s calls=%d errors=%d "
                "input=%d cached=%d output=%d reasoning=%d", book_id, node, role, model,
                counts["calls"], counts["errors"], counts["input"], counts["cached"],
                counts["output"], counts["reasoning"])
        logger.warning(
            "agent_token_total book=%s escalated=%s answer_cache=%s calls=%d errors=%d input=%d "
            "cached=%d output=%d reasoning=%d", book_id, "yes" if escalated else "no", answer_cache,
            total["calls"], total["errors"], total["input"], total["cached"],
            total["output"], total["reasoning"])
