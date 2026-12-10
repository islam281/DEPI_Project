"""Persistent cache of accepted answers to repeated first-turn questions.

A stored answer is reused only when everything that produced it is unchanged:
the book index version, the generation and judge model ids, the agent settings
and the source of every prompt, guard and node (any code edit starts a new cache).
Only fully accepted answers ("answered" with every check passed) are stored.

Privacy: the question itself is never stored, only a SHA-256 of its normalized
form. The stored payload is the public response (answer, status, citations and
cited book passages) without the question or the session id.
"""

from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import time
import json
import os
import re
import sqlite3

SCHEMA_VERSION = 1
DEFAULT_MAX_AGE_DAYS = 30

# Arabic diacritics (tashkeel, Quranic marks) and tatweel.
_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_PUNCTUATION = re.compile(r"[،؛؟٪-٭۔!-/:-@\[-`{-~«»]")


def normalize_question(question: str) -> str:
    """Spelling-tolerant form: no marks or punctuation, unified alef/ya/ta marbuta."""
    text = _MARKS.sub("", str(question or ""))
    text = re.sub(r"[آأإٱ]", "ا", text)  # آ أ إ ٱ -> ا
    text = text.replace("ى", "ي").replace("ة", "ه")  # ى -> ي, ة -> ه
    text = _PUNCTUATION.sub(" ", text)
    return " ".join(text.split()).casefold()


def code_fingerprint(root: Path) -> str:
    """Hash the source of the agent, its guards and the generation prompt."""
    digest = sha256()
    for folder in ("src/agentic", "agentic_eval", "src/generation"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def cache_enabled_path(root: Path):
    """Return the cache file from NATEQ_ANSWER_CACHE, or None when it is off.

    Unset: <project>/cache/answers.sqlite. "0", "off" or "false": disabled.
    Any other value: that file path.
    """
    value = (os.getenv("NATEQ_ANSWER_CACHE") or "").strip()
    if value.lower() in {"0", "off", "false", "no"}:
        return None
    return Path(value) if value else root / "cache" / "answers.sqlite"


class AnswerCache:
    """Small SQLite key-value store; safe to share between book runtimes."""

    def __init__(self, path, *, max_age_days=DEFAULT_MAX_AGE_DAYS, clock=time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._max_age = max_age_days * 86400
        self._clock = clock
        self._lock = Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, "
                         "book_id TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL, "
                         "hits INTEGER NOT NULL DEFAULT 0)")
        self._db.commit()

    @staticmethod
    def key(book_id: str, question: str, fingerprint: str) -> str:
        material = json.dumps([SCHEMA_VERSION, book_id, normalize_question(question), fingerprint])
        return sha256(material.encode()).hexdigest()

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT payload, created FROM answers WHERE key = ?", (key,)).fetchone()
            if row is None or self._clock() - row[1] > self._max_age:
                return None
            self._db.execute("UPDATE answers SET hits = hits + 1 WHERE key = ?", (key,))
            self._db.commit()
            return json.loads(row[0])

    def put(self, key: str, book_id: str, payload: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO answers (key, book_id, payload, created, hits) "
                             "VALUES (?, ?, ?, ?, 0)",
                             (key, book_id, json.dumps(payload, ensure_ascii=False), self._clock()))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
