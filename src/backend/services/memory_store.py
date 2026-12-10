"""Long-term memory, phase 1: what a person keeps on the server under a personal key.

Stored: whole conversations (typed and spoken) with their sources, reading progress per
book, and preferences the person sets. Nothing here is read by the agent: answers are
unchanged until phase 2 is approved and measured.

The key is shown once and never stored; only its SHA-256 is kept. A key carries 100
random bits, so a plain hash is enough (no password stretching is needed). Every row
belongs to one person and every query is filtered by that person, so a conversation
identifier from someone else can never be read, changed or deleted.
"""
import json
import logging
import secrets
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock

from src.backend.core.exceptions import (
    MemoryKeyInvalid, MemoryLimit, MemoryUnavailable, UnknownConversation,
)

log = logging.getLogger(__name__)

KEY_HEADER = "X-Nateq-Key"
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"  # RFC 4648 base32: no 0/1/8/9 to confuse.
_GROUPS, _GROUP = 5, 4
_PREFIX = "NATEQ"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    key_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    seen_at TEXT NOT NULL,
    preferences TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS conversations (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    turns INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, id)
);
CREATE INDEX IF NOT EXISTS conversations_recent ON conversations(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS messages (
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    via TEXT,
    status TEXT,
    citations TEXT NOT NULL DEFAULT '[]',
    scope TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, conversation_id, seq),
    FOREIGN KEY (user_id, conversation_id) REFERENCES conversations(user_id, id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS reading (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    book_id TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    scroll REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, book_id)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def normalize_key(raw: str | None) -> str | None:
    """Accept the key as typed (spaces, dashes, lower case); return the canonical form or None."""
    if not isinstance(raw, str) or len(raw) > 80:
        return None
    letters = "".join(char for char in raw.upper() if char not in " -\t")
    if not letters.startswith(_PREFIX):
        return None
    body = letters[len(_PREFIX):]
    if len(body) != _GROUPS * _GROUP or any(char not in _ALPHABET for char in body):
        return None
    return "-".join([_PREFIX, *(body[i:i + _GROUP] for i in range(0, len(body), _GROUP))])


def _hash(key: str) -> str:
    return sha256(key.encode("ascii")).hexdigest()


class MemoryStore:
    def __init__(self, path: Path | None, *, max_conversations=1000, max_messages=600,
                 max_content_chars=40000, max_citations_bytes=400_000, max_notes=20, max_note_chars=200):
        self.path = path
        self.max_conversations = max_conversations
        self.max_messages = max_messages
        self.max_content_chars = max_content_chars
        self.max_citations_bytes = max_citations_bytes
        self.max_notes, self.max_note_chars = max_notes, max_note_chars
        self._lock = Lock()
        self._db = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(SCHEMA)

    @property
    def available(self) -> bool:
        return self._db is not None

    def close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _require(self):
        if self._db is None:
            raise MemoryUnavailable()
        return self._db

    # Keys -----------------------------------------------------------------

    def create_key(self) -> str:
        """A new person: the key is returned once and only its hash is kept."""
        db = self._require()
        body = "".join(secrets.choice(_ALPHABET) for _ in range(_GROUPS * _GROUP))
        key = normalize_key(_PREFIX + body)
        now = _now()
        with self._lock:
            db.execute("INSERT INTO users (id, key_hash, created_at, seen_at) VALUES (?, ?, ?, ?)",
                       (secrets.token_hex(16), _hash(key), now, now))
        return key

    def user_for(self, raw_key: str | None) -> str:
        """The person a key belongs to; MemoryKeyInvalid for a malformed or unknown key."""
        db = self._require()
        key = normalize_key(raw_key)
        if key is None:
            raise MemoryKeyInvalid()
        with self._lock:
            row = db.execute("SELECT id, seen_at FROM users WHERE key_hash = ?", (_hash(key),)).fetchone()
            if row is None:
                raise MemoryKeyInvalid()
            now = _now()
            if row["seen_at"][:10] != now[:10]:  # At most one write a day for "last seen".
                db.execute("UPDATE users SET seen_at = ? WHERE id = ?", (now, row["id"]))
        return row["id"]

    def summary(self, user_id: str) -> dict:
        db = self._require()
        with self._lock:
            user = db.execute("SELECT created_at FROM users WHERE id = ?", (user_id,)).fetchone()
            count = db.execute("SELECT COUNT(*) FROM conversations WHERE user_id = ?", (user_id,)).fetchone()[0]
        return {"created_at": user["created_at"], "conversations": count}

    def forget_user(self, user_id: str) -> None:
        """Delete the person and everything kept for them; the key stops working."""
        db = self._require()
        with self._lock:
            db.execute("BEGIN")
            try:
                db.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
                db.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
                db.execute("DELETE FROM reading WHERE user_id = ?", (user_id,))
                db.execute("DELETE FROM users WHERE id = ?", (user_id,))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    # Conversations --------------------------------------------------------

    def save_turn(self, user_id: str, conversation_id: str, *, book_id: str, question: str, via: str | None,
                  asked_at: str, answer: str, status: str, citations: list, scope: dict | None,
                  answered_at: str) -> None:
        """Append one question and its answer, creating the conversation on its first turn."""
        db = self._require()
        cited = json.dumps(citations, ensure_ascii=False, default=str)
        if len(cited.encode()) > self.max_citations_bytes:
            cited = "[]"  # Keep the text; an oversized source list is not worth a failed save.
        with self._lock:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT turns FROM conversations WHERE user_id = ? AND id = ?",
                                 (user_id, conversation_id)).fetchone()
                if row is None:
                    count = db.execute("SELECT COUNT(*) FROM conversations WHERE user_id = ?",
                                       (user_id,)).fetchone()[0]
                    if count >= self.max_conversations:
                        raise MemoryLimit()
                    title = " ".join(question.split())[:80]
                    db.execute("INSERT INTO conversations (user_id, id, book_id, title, created_at, updated_at)"
                               " VALUES (?, ?, ?, ?, ?, ?)",
                               (user_id, conversation_id, book_id, title, asked_at, answered_at))
                    seq = 0
                else:
                    seq = db.execute("SELECT COALESCE(MAX(seq) + 1, 0) FROM messages"
                                     " WHERE user_id = ? AND conversation_id = ?",
                                     (user_id, conversation_id)).fetchone()[0]
                    if seq + 2 > self.max_messages:
                        raise MemoryLimit()
                db.execute("INSERT INTO messages (user_id, conversation_id, seq, role, content, via, created_at)"
                           " VALUES (?, ?, ?, 'user', ?, ?, ?)",
                           (user_id, conversation_id, seq, question[:self.max_content_chars], via, asked_at))
                db.execute("INSERT INTO messages (user_id, conversation_id, seq, role, content, via, status,"
                           " citations, scope, created_at) VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?)",
                           (user_id, conversation_id, seq + 1, answer[:self.max_content_chars], via, status,
                            cited, json.dumps(scope, ensure_ascii=False) if scope else None, answered_at))
                db.execute("UPDATE conversations SET updated_at = ?, turns = turns + 1"
                           " WHERE user_id = ? AND id = ?", (answered_at, user_id, conversation_id))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    def conversations(self, user_id: str, *, book_id: str | None = None, limit: int = 50,
                      before: str | None = None) -> list[dict]:
        db = self._require()
        query = "SELECT id, book_id, title, created_at, updated_at, turns FROM conversations WHERE user_id = ?"
        params: list = [user_id]
        if book_id:
            query += " AND book_id = ?"
            params.append(book_id)
        if before:
            query += " AND updated_at < ?"
            params.append(before)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        with self._lock:
            return [dict(row) for row in db.execute(query, params).fetchall()]

    def conversation(self, user_id: str, conversation_id: str) -> dict:
        db = self._require()
        with self._lock:
            head = db.execute("SELECT id, book_id, title, created_at, updated_at, turns FROM conversations"
                              " WHERE user_id = ? AND id = ?", (user_id, conversation_id)).fetchone()
            if head is None:
                raise UnknownConversation()
            rows = db.execute("SELECT seq, role, content, via, status, citations, scope, created_at FROM messages"
                              " WHERE user_id = ? AND conversation_id = ? ORDER BY seq",
                              (user_id, conversation_id)).fetchall()
        messages = []
        for row in rows:
            item = {"seq": row["seq"], "role": row["role"], "content": row["content"],
                    "createdAt": row["created_at"]}
            if row["via"]:
                item["via"] = row["via"]
            if row["role"] == "assistant":
                item["status"] = row["status"]
                item["citations"] = json.loads(row["citations"])
                if row["scope"]:
                    item["scope"] = json.loads(row["scope"])
            messages.append(item)
        return {**dict(head), "messages": messages}

    def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        db = self._require()
        with self._lock:
            db.execute("BEGIN")
            try:
                db.execute("DELETE FROM messages WHERE user_id = ? AND conversation_id = ?", (user_id, conversation_id))
                gone = db.execute("DELETE FROM conversations WHERE user_id = ? AND id = ?",
                                  (user_id, conversation_id)).rowcount
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        if not gone:
            raise UnknownConversation()

    # Reading progress -----------------------------------------------------

    def reading(self, user_id: str, book_id: str | None = None):
        db = self._require()
        with self._lock:
            if book_id is None:
                rows = db.execute("SELECT book_id, chapter, scroll, updated_at FROM reading WHERE user_id = ?",
                                  (user_id,)).fetchall()
                return [dict(row) for row in rows]
            row = db.execute("SELECT book_id, chapter, scroll, updated_at FROM reading"
                             " WHERE user_id = ? AND book_id = ?", (user_id, book_id)).fetchone()
        return dict(row) if row else None

    def save_reading(self, user_id: str, book_id: str, chapter: int, scroll: float) -> dict:
        db = self._require()
        now = _now()
        with self._lock:
            db.execute("INSERT INTO reading (user_id, book_id, chapter, scroll, updated_at) VALUES (?, ?, ?, ?, ?)"
                       " ON CONFLICT(user_id, book_id) DO UPDATE SET chapter = excluded.chapter,"
                       " scroll = excluded.scroll, updated_at = excluded.updated_at",
                       (user_id, book_id, chapter, scroll, now))
        return {"book_id": book_id, "chapter": chapter, "scroll": scroll, "updated_at": now}

    # Preferences ----------------------------------------------------------

    def preferences(self, user_id: str) -> dict:
        db = self._require()
        with self._lock:
            row = db.execute("SELECT preferences FROM users WHERE id = ?", (user_id,)).fetchone()
        return json.loads(row["preferences"]) if row else {}

    def save_preferences(self, user_id: str, values: dict) -> dict:
        """Replace the stored preferences (already validated by the request schema)."""
        db = self._require()
        with self._lock:
            db.execute("UPDATE users SET preferences = ? WHERE id = ?",
                       (json.dumps(values, ensure_ascii=False), user_id))
        return values

    # Export ---------------------------------------------------------------

    def export(self, user_id: str) -> dict:
        summary = self.summary(user_id)
        db = self._require()
        with self._lock:
            ids = [row[0] for row in db.execute("SELECT id FROM conversations WHERE user_id = ?"
                                                " ORDER BY updated_at DESC", (user_id,)).fetchall()]
        conversations = [self.conversation(user_id, conversation_id) for conversation_id in ids]
        return {"format": "nateq-memory/1", "exported_at": _now(), "created_at": summary["created_at"],
                "preferences": self.preferences(user_id), "reading": self.reading(user_id),
                "conversations": conversations}
