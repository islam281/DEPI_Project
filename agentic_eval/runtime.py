"""Backward-compatible imports for the modular, notebook-independent service.

The CLI and existing callers retain AgenticRuntime.ask. Production behavior
lives in src.agentic; no notebook is opened or executed by this module.
"""

from src.agentic.service import AgentRuntime as AgenticRuntime, ProviderRateLimitError

__all__ = ["AgenticRuntime", "ProviderRateLimitError"]
