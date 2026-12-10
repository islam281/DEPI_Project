"""Existing graph channels and the original add_messages reducer."""

from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    intent: str
    router_reason: str
    standalone_question: str
    answer: str
    status: str
    citations: list[str]
    sources: list[dict]
    citation_audit: dict
    validation_passed: bool
    semantic_passed: bool
    semantic_audit: dict
    quality_passed: bool
    quality_audit: dict
    quality_verdict: str
    final_answer: str
    cited_sources: list[dict]
    repair_attempts: int
    repair_audit: dict
    rejected_citations: list[str]
    node_metrics: list[dict]
