import pytest

from src.backend.config import Settings
from src.backend.core.exceptions import SessionCapacity, SessionExpired, SessionTurnLimit
from src.backend.services.session_service import SessionService


def test_generated_session_and_reuse(client, fake):
    first = client.post("/api/chat", json={"question": "سؤال أول"}).json()
    second = client.post("/api/chat", json={"question": "سؤال ثانٍ", "session_id": first["session_id"]}).json()
    assert first["session_id"] == second["session_id"]
    assert fake.calls[0][2] == fake.calls[1][2]


def test_same_external_session_is_isolated_by_book(client, fake):
    for book in ["salah_al_din", "al_raheeq", "salah_al_din"]:
        assert client.post("/api/chat", json={"question": "سؤال", "book_id": book, "session_id": "shared"}).status_code == 200
    assert fake.calls[0][2] != fake.calls[1][2]
    assert fake.calls[0][2] == fake.calls[2][2]


def test_different_guests_are_isolated(client, fake):
    for session in ["guest-one", "guest-two"]:
        client.post("/api/chat", json={"question": "سؤال", "session_id": session})
    assert fake.calls[0][2] != fake.calls[1][2]


def test_expiration_capacity_and_turn_limits_are_bounded():
    now = [0.0]
    sessions = SessionService(Settings(max_sessions=2, max_turns_per_session=2, session_ttl_seconds=10), clock=lambda: now[0])
    first = sessions.start_turn("guest", "book")
    assert sessions.start_turn("guest", "book") is first
    with pytest.raises(SessionTurnLimit):
        sessions.start_turn("guest", "book")
    sessions.start_turn("other", "book")
    with pytest.raises(SessionCapacity):
        sessions.start_turn("third", "book")
    now[0] = 11
    with pytest.raises(SessionExpired):
        sessions.start_turn("guest", "book")
    with pytest.raises(SessionCapacity):
        sessions.start_turn("new", "book")


def test_restart_never_reuses_agent_session_identity():
    a, b = SessionService(Settings()), SessionService(Settings())
    assert a.start_turn("same", "book").agent_id != b.start_turn("same", "book").agent_id


def test_cancelled_turn_restores_count_touch_time_and_unused_session():
    now = [0.0]
    sessions = SessionService(Settings(max_sessions=1, max_turns_per_session=2, session_ttl_seconds=10), clock=lambda: now[0])
    first = sessions.start_turn("guest", "book")
    now[0] = 5
    second = sessions.start_turn("guest", "book")
    sessions.cancel_turn(second)
    assert first.turns == 1 and first.touched_at == 0
    now[0] = 10  # TTL still counts from the last real turn.
    with pytest.raises(SessionExpired):
        sessions.start_turn("guest", "book")

    fresh = SessionService(Settings(max_sessions=1), clock=lambda: now[0])
    created = fresh.start_turn("new", "book")
    fresh.cancel_turn(created)
    fresh.cancel_turn(created)  # Idempotent for an already removed session.
    assert fresh.start_turn("other", "book").turns == 1  # Capacity was released.


def test_full_store_evicts_expired_sessions_through_the_agent():
    now, released = [0.0], []
    def forget(book_id, agent_id):
        released.append((book_id, agent_id))
        return True
    sessions = SessionService(Settings(max_sessions=1, session_ttl_seconds=10),
                              clock=lambda: now[0], on_evict=forget)
    old = sessions.start_turn("guest", "book")
    with pytest.raises(SessionCapacity):
        sessions.start_turn("other", "book")  # Not expired yet: nothing is evicted.
    assert released == []
    now[0] = 11
    assert sessions.start_turn("other", "book").turns == 1
    assert released == [("book", old.agent_id)]
    # A returning client is told its session expired, not silently given a fresh memory.
    with pytest.raises(SessionExpired):
        sessions.start_turn("guest", "book")


@pytest.mark.parametrize("forget", [lambda book, agent: False,
                                    lambda book, agent: (_ for _ in ()).throw(RuntimeError("x"))])
def test_session_is_kept_when_agent_cannot_confirm_release(forget):
    now = [0.0]
    sessions = SessionService(Settings(max_sessions=1, session_ttl_seconds=10),
                              clock=lambda: now[0], on_evict=forget)
    sessions.start_turn("guest", "book")
    now[0] = 11
    with pytest.raises(SessionCapacity):
        sessions.start_turn("other", "book")


def test_book_list_does_not_wait_for_a_running_answer(client, fake):
    fake.delay = 1
    from threading import Thread
    worker = Thread(target=lambda: client.post("/api/chat", json={"question": "سؤال"}))
    worker.start()
    assert fake.started.wait(2)
    response = client.get("/api/books")
    worker.join()
    assert response.status_code == 200
    assert [book["book_id"] for book in response.json()] == ["salah_al_din", "al_raheeq"]
