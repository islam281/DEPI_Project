"""Extracted v15 behavior; no notebook execution or client initialization."""

import time
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.runnables import Runnable, RunnableConfig
from src.agentic.state import State


class MetricsNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def measured_node(self, node_name: str, original_node):
        """Wrap a normal node or a Runnable (ToolNode) for per-turn profiling.

    The callback observes usage metadata emitted by LangChain ChatModels,
    including when `with_structured_output()` returns a Pydantic instance.
    """
        def _run(state: State, config: RunnableConfig):
            """Run one bound node and record its real usage and elapsed time."""
            quota_guard = getattr(self, "provider_quota_guard", None)
            if quota_guard is not None:
                quota_guard()
            started = time.perf_counter()
            with get_usage_metadata_callback() as usage_callback:
                if isinstance(original_node, Runnable):
                    updates = original_node.invoke(state, config=config)
                else:
                    updates = original_node(state)
            # Some validators sanitize SDK errors into audit records. A quota
            # failure must suspend this node, rather than commit a failed verdict
            # and continue into repair/finalization. All validation gates still run
            # when this exact node is resumed after the provider's reset time.
            if quota_guard is not None:
                quota_guard()
            duration_ms = round((time.perf_counter() - started) * 1000, 2)

            by_model = dict(usage_callback.usage_metadata)
            input_tokens = sum(int(x.get("input_tokens", 0)) for x in by_model.values())
            output_tokens = sum(int(x.get("output_tokens", 0)) for x in by_model.values())
            total_tokens = sum(int(x.get("total_tokens", 0)) for x in by_model.values())
            stage_result = dict(updates)
            skipped_llm_call = (
                (node_name == "intent_router" and
                 str(stage_result.get("router_reason", "")).startswith("fast_path_"))
                or (node_name == "question_rewriter" and not self._recent_dialogue(state))
            )
            stage_metrics = {
                "node": node_name,
                "llm_call_skipped": bool(skipped_llm_call),
                "latency_ms": duration_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "usage_reported": bool(by_model),
                "model_usage": by_model,
            }
            # Checkpoints persist the State across turns; start fresh on each turn.
            previous = [] if node_name == "intent_router" else list(state.get("node_metrics") or [])
            stage_result["node_metrics"] = previous + [stage_metrics]
            return stage_result

        return _run
