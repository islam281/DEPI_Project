"""Judge-model factories for ``scripts/judge_eval.py --factory`` (evaluation only).

The server never imports this file. Keys are read from the private .env and are
never printed or written anywhere.

Usage:
    python -B scripts/judge_eval.py --live --factory scripts.judge_factories:claude \
        --model claude-haiku-5-5 --label claude_haiku_x3 --repeat 3 --details --pause 3
    python -B scripts/judge_eval.py --live --factory scripts.judge_factories:openai \
        --model gpt-6.1-terra --label openai_terra_x3 --repeat 3 --details --pause 3
"""
from __future__ import annotations

import os


def claude(model_name: str | None = None):
    """Return a Claude chat model that the agent context can use as its judge."""
    from dotenv import load_dotenv
    from langchain_anthropic import ChatAnthropic

    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise EnvironmentError("Missing ANTHROPIC_API_KEY. Add it to your private .env")

    class JudgeClaude(ChatAnthropic):
        # AgentContext copies the judge with Groq's ``reasoning_effort``. Declaring the
        # field keeps that copy valid; ChatAnthropic does not send it to the API.
        reasoning_effort: str | None = None

    return JudgeClaude(
        model=model_name or "claude-haiku-5-5",
        # No ``temperature``: current Claude models reject sampling parameters (400).
        max_retries=0,       # Same as the Groq client: failures are reported, not hidden.
        max_tokens=3200,     # The context lowers this per judge where it sets its own cap.
    )


def openai(model_name: str | None = None):
    """Return an OpenAI chat model that the agent context can use as its judge.

    ChatOpenAI already has a ``reasoning_effort`` field, and the context's value
    ('low') is a valid OpenAI effort, so it is passed through unchanged.
    """
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("Missing OPENAI_API_KEY. Add it to your private .env")

    return ChatOpenAI(
        model=model_name or "gpt-6.1-terra",
        # No ``temperature``: reasoning models may reject sampling parameters.
        max_retries=0,       # Same as the Groq client: failures are reported, not hidden.
        max_tokens=3200,     # The context lowers this per judge where it sets its own cap.
    )
