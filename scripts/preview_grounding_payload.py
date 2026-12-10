"""Inspect serialized diagnostic JSON with a fake key and no network transport."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
from langchain_groq import ChatGroq
from dotenv import load_dotenv

from scripts.diagnose_grounding import prepare, payload_digest
from src.agentic.context import AgentContext


def main():
    # Match runtime settings; the fake explicit credential remains in force.
    load_dotenv(ROOT / ".env")
    state, prepared = prepare()
    output = ROOT / "docs/grounding-diagnostic/payload-review"
    output.mkdir(parents=True, exist_ok=True)
    captures = []

    def capture(request):
        body = json.loads(request.content)
        serialized = json.dumps(body, ensure_ascii=False)
        forbidden = ("GROQ_API_KEY", "gsk_", "C:\\Users", "D:\\2-NATEQ", "islam281")
        if any(value in serialized for value in forbidden):
            raise AssertionError("Unexpected private identifier in request JSON")
        captures.append(body)
        spans = [{"answer_span_id": aid, "verdict": "uncertain", "evidence_ids": []}
                 for aid in prepared["answer_spans"]]
        return httpx.Response(200, json={
            "id": "offline-payload-preview", "object": "chat.completion",
            "created": 0, "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps({"spans": spans})}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })

    with httpx.Client(transport=httpx.MockTransport(capture)) as client:
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=0,
                       groq_api_key="offline-placeholder-not-a-secret", http_client=client)
        context = AgentContext(manager=SimpleNamespace(), rag=SimpleNamespace(), llm=llm, book_id="salah_al_din")
        context.semantic_validation_node(state)
    if len(captures) != 1:
        raise AssertionError("Unexpected serialized request count")
    (output / "request-body.json").write_text(json.dumps(captures[0], ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "network_transport": "httpx.MockTransport: no external connection",
        "actual_provider_requests": 0,
        "intended_destination": "https://api.groq.com/openai/v1/chat/completions",
        "payload_description": "Static validation instructions, who-is-Al-Adid question, source-bound answer, and historical book excerpts from pages 193 and 195 only",
        "contains_conversation_history": False, "contains_local_file_paths": False,
        "contains_credentials_in_json": False,
        "message_count": len(captures[0]["messages"]),
        "request_fields": list(captures[0]),
        "reviewed_payload_sha256": payload_digest(captures[0]),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
