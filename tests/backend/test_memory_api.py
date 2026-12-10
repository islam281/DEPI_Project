"""Long-term memory over HTTP with the model-free agent (no provider calls)."""
import pytest
from fastapi.testclient import TestClient

from src.backend.config import Settings
from src.backend.main import create_app

KEY = "X-Nateq-Key"


@pytest.fixture
def memory_client(fake, tmp_path):
    settings = Settings(rate_limit_requests=1000, request_timeout_seconds=2,
                        memory_path=tmp_path / "memory.sqlite", memory_key_rate_limit_requests=3)
    with TestClient(create_app(agent=fake, settings=settings), raise_server_exceptions=False) as client:
        yield client


def new_key(client):
    reply = client.post("/api/memory/key")
    assert reply.status_code == 201 and reply.headers["cache-control"] == "no-store"
    return reply.json()["key"]


def test_test_agent_has_no_memory_without_an_explicit_path(client):
    assert client.get("/api/memory/status").json() == {"enabled": False}
    assert client.post("/api/memory/key").json()["error"]["code"] == "memory_unavailable"
    # A key on a chat request never blocks the answer.
    reply = client.post("/api/chat", json={"question": "سؤال"}, headers={KEY: "NATEQ-AAAA-AAAA-AAAA-AAAA-AAAA"})
    assert reply.status_code == 200 and reply.json()["memory_saved"] is False


def test_chat_without_a_key_is_unchanged(memory_client):
    body = memory_client.post("/api/chat", json={"question": "سؤال"}).json()
    assert body["conversation_id"] is None and body["memory_saved"] is None


def test_turns_are_saved_and_continue_in_one_conversation(memory_client, fake):
    key = new_key(memory_client)
    first = memory_client.post("/api/chat", json={"question": "من هو العاضد؟"}, headers={KEY: key}).json()
    assert first["memory_saved"] is True and first["conversation_id"] == first["session_id"]
    # Continuing later: a fresh agent session, the same saved conversation.
    memory_client.post("/api/chat", json={"question": "ومتى توفي؟", "session_id": "fresh1", "via": "voice",
                                          "conversation_id": first["conversation_id"]}, headers={KEY: key})
    listed = memory_client.get("/api/memory/conversations", headers={KEY: key}).json()["conversations"]
    assert len(listed) == 1 and listed[0]["turns"] == 2 and listed[0]["title"] == "من هو العاضد؟"
    opened = memory_client.get(f"/api/memory/conversations/{first['conversation_id']}", headers={KEY: key}).json()
    assert [m["role"] for m in opened["messages"]] == ["user", "assistant"] * 2
    assert opened["messages"][2]["via"] == "voice" and opened["messages"][1]["citations"][0]["id"] == "E1"
    assert len(fake.calls) == 2  # Nothing about memory reached the agent.


def test_wrong_key_still_answers_but_saves_nothing(memory_client):
    new_key(memory_client)
    reply = memory_client.post("/api/chat", json={"question": "سؤال"}, headers={KEY: "NATEQ-AAAA-AAAA-AAAA-AAAA-AAAA"})
    assert reply.status_code == 200 and reply.json()["memory_saved"] is False


def test_memory_routes_need_a_valid_key(memory_client):
    for path in ["/api/memory/me", "/api/memory/conversations", "/api/memory/export", "/api/memory/preferences"]:
        assert memory_client.get(path).json()["error"]["code"] == "memory_key_invalid"
        assert memory_client.get(path, headers={KEY: "bad"}).status_code == 401


def test_others_cannot_open_or_delete_a_conversation(memory_client):
    alice, bob = new_key(memory_client), new_key(memory_client)
    conversation = memory_client.post("/api/chat", json={"question": "سؤال"}, headers={KEY: alice}).json()["conversation_id"]
    assert memory_client.get(f"/api/memory/conversations/{conversation}", headers={KEY: bob}).status_code == 404
    assert memory_client.delete(f"/api/memory/conversations/{conversation}", headers={KEY: bob}).status_code == 404
    assert memory_client.delete(f"/api/memory/conversations/{conversation}", headers={KEY: alice}).json() == {"deleted": True}


def test_reading_preferences_export_and_forget(memory_client):
    key = new_key(memory_client)
    headers = {KEY: key}
    assert memory_client.put("/api/memory/reading/al_raheeq", json={"chapter": 4, "scroll": 0.5}, headers=headers).status_code == 200
    assert memory_client.get("/api/memory/reading/al_raheeq", headers=headers).json()["reading"]["chapter"] == 4
    assert memory_client.put("/api/memory/reading/al_raheeq", json={"chapter": 4, "scroll": 2}, headers=headers).status_code == 422
    saved = memory_client.put("/api/memory/preferences", json={"voice": "male", "notes": ["  إجابات   قصيرة "]}, headers=headers)
    assert saved.json()["preferences"] == {"voice": "male", "notes": ["إجابات قصيرة"]}
    assert memory_client.put("/api/memory/preferences", json={"voice": "robot"}, headers=headers).status_code == 422
    exported = memory_client.get("/api/memory/export", headers=headers)
    assert "attachment" in exported.headers["content-disposition"] and exported.json()["preferences"]["voice"] == "male"
    assert memory_client.delete("/api/memory/me", headers=headers).json() == {"deleted": True}
    assert memory_client.get("/api/memory/me", headers=headers).status_code == 401


def test_key_creation_is_rate_limited(memory_client):
    for _ in range(3):
        new_key(memory_client)
    reply = memory_client.post("/api/memory/key")
    assert reply.status_code == 429 and reply.json()["error"]["code"] == "memory_rate_limited"


def test_browser_may_send_the_key_header(memory_client):
    reply = memory_client.options("/api/memory/me", headers={
        "Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": "x-nateq-key"})
    assert reply.status_code == 200
    assert "x-nateq-key" in reply.headers["access-control-allow-headers"].lower()
