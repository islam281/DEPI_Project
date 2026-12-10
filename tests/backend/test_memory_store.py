"""Long-term memory storage: keys, ownership, limits, deletion and export (no network)."""
import sqlite3

import pytest

from src.backend.core.exceptions import MemoryKeyInvalid, MemoryLimit, MemoryUnavailable, UnknownConversation
from src.backend.services.memory_store import MemoryStore, normalize_key


@pytest.fixture
def store(tmp_path):
    memory = MemoryStore(tmp_path / "memory" / "memory.sqlite", max_conversations=3, max_messages=4)
    yield memory
    memory.close()


def turn(store, user, conversation="c1", question="من هو العاضد؟", **extra):
    values = dict(book_id="salah_al_din", question=question, via=None, asked_at="2026-12-08T10:00:00.000+00:00",
                  answer="إجابة.", status="answered", citations=[{"id": "E1", "source": {"page": 13}}],
                  scope=None, answered_at="2026-12-08T10:00:05.000+00:00")
    values.update(extra)
    store.save_turn(user, conversation, **values)


def test_key_is_shown_once_and_only_its_hash_is_kept(store, tmp_path):
    key = store.create_key()
    assert normalize_key(key) == key and key.startswith("NATEQ-") and len(key.split("-")) == 6
    user = store.user_for(key)
    # Typed on a phone: lower case, spaces, missing dashes all lead to the same person.
    assert store.user_for(key.lower().replace("-", " ")) == user
    db = sqlite3.connect(tmp_path / "memory" / "memory.sqlite")
    stored = db.execute("SELECT key_hash FROM users").fetchone()[0]
    assert key not in stored and len(stored) == 64
    db.close()


@pytest.mark.parametrize("raw", [None, "", "NATEQ-AAAA", "XXXXX-AAAA-AAAA-AAAA-AAAA-AAAA",
                                 "NATEQ-AAAA-AAAA-AAAA-AAAA-AAA1", "N" * 200])
def test_malformed_keys_are_rejected(store, raw):
    with pytest.raises(MemoryKeyInvalid):
        store.user_for(raw)


def test_unknown_key_is_rejected(store):
    store.create_key()
    with pytest.raises(MemoryKeyInvalid):
        store.user_for("NATEQ-AAAA-AAAA-AAAA-AAAA-AAAA")


def test_turns_are_saved_in_order_with_sources_and_voice_flag(store):
    user = store.user_for(store.create_key())
    turn(store, user, question="  من   هو العاضد؟  ")
    turn(store, user, question="ومتى توفي؟", via="voice", scope={"index": 4, "title": "فصل"})
    saved = store.conversation(user, "c1")
    assert saved["title"] == "من هو العاضد؟" and saved["turns"] == 2
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant", "user", "assistant"]
    assert saved["messages"][1]["citations"] == [{"id": "E1", "source": {"page": 13}}]
    assert saved["messages"][2]["via"] == "voice" and saved["messages"][3]["scope"]["index"] == 4
    assert "via" not in saved["messages"][0]


def test_people_never_see_each_others_conversations(store):
    alice, bob = store.user_for(store.create_key()), store.user_for(store.create_key())
    turn(store, alice)
    turn(store, bob, question="سؤال آخر")  # Same conversation id, separate records.
    assert store.conversation(alice, "c1")["title"] == "من هو العاضد؟"
    assert store.conversation(bob, "c1")["title"] == "سؤال آخر"
    store.delete_conversation(bob, "c1")
    assert store.conversation(alice, "c1")["turns"] == 1
    with pytest.raises(UnknownConversation):
        store.conversation(bob, "c1")
    with pytest.raises(UnknownConversation):
        store.delete_conversation(bob, "c1")


def test_limits_keep_earlier_data_intact(store):
    user = store.user_for(store.create_key())
    turn(store, user)
    turn(store, user)
    with pytest.raises(MemoryLimit):  # max_messages=4 → two turns per conversation.
        turn(store, user)
    assert store.conversation(user, "c1")["turns"] == 2
    turn(store, user, conversation="c2")
    turn(store, user, conversation="c3")
    with pytest.raises(MemoryLimit):  # max_conversations=3
        turn(store, user, conversation="c4")
    assert len(store.conversations(user)) == 3


def test_list_is_newest_first_and_filters_by_book(store):
    user = store.user_for(store.create_key())
    turn(store, user, conversation="old", answered_at="2026-12-01T00:00:00.000+00:00")
    turn(store, user, conversation="new", book_id="al_raheeq", answered_at="2026-12-07T00:00:00.000+00:00")
    assert [c["id"] for c in store.conversations(user)] == ["new", "old"]
    assert [c["id"] for c in store.conversations(user, book_id="al_raheeq")] == ["new"]
    assert [c["id"] for c in store.conversations(user, before="2026-12-07T00:00:00.000+00:00")] == ["old"]


def test_oversized_sources_do_not_block_saving_the_text(tmp_path):
    store = MemoryStore(tmp_path / "m.sqlite", max_citations_bytes=100)
    user = store.user_for(store.create_key())
    turn(store, user, citations=[{"content": "نص" * 500}])
    assert store.conversation(user, "c1")["messages"][1]["citations"] == []
    store.close()


def test_reading_progress_and_preferences(store):
    user = store.user_for(store.create_key())
    assert store.reading(user, "al_raheeq") is None
    store.save_reading(user, "al_raheeq", 5, 0.25)
    store.save_reading(user, "al_raheeq", 7, 0.5)
    assert store.reading(user, "al_raheeq")["chapter"] == 7
    assert [r["book_id"] for r in store.reading(user)] == ["al_raheeq"]
    assert store.preferences(user) == {}
    store.save_preferences(user, {"voice": "male", "notes": ["إجابات قصيرة"]})
    assert store.preferences(user)["notes"] == ["إجابات قصيرة"]


def test_export_then_forget_everything(store):
    key = store.create_key()
    user = store.user_for(key)
    turn(store, user)
    store.save_reading(user, "salah_al_din", 2, 0.1)
    store.save_preferences(user, {"theme": "light"})
    data = store.export(user)
    assert data["format"] == "nateq-memory/1" and data["conversations"][0]["messages"][0]["content"]
    assert data["preferences"] == {"theme": "light"} and data["reading"][0]["chapter"] == 2
    other = store.user_for(store.create_key())
    turn(store, other)
    store.forget_user(user)
    with pytest.raises(MemoryKeyInvalid):
        store.user_for(key)
    assert store.conversation(other, "c1")["turns"] == 1


def test_disabled_store_refuses_every_call():
    store = MemoryStore(None)
    assert not store.available
    with pytest.raises(MemoryUnavailable):
        store.create_key()
    with pytest.raises(MemoryUnavailable):
        store.user_for("NATEQ-AAAA-AAAA-AAAA-AAAA-AAAA")
