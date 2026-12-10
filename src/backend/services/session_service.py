"""Bounded transport bookkeeping; conversation text stays exclusively in the agent."""
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from uuid import uuid4

from src.backend.config import Settings
from src.backend.core.exceptions import SessionCapacity, SessionExpired, SessionTurnLimit


@dataclass
class Session:
    external_id: str
    book_id: str
    agent_id: str
    touched_at: float
    turns: int = 0
    previous_touched_at: float | None = None


class SessionService:
    def __init__(self, settings: Settings, clock: Callable[[], float] = monotonic,
                 on_evict: Callable[[str, str], bool] | None = None):
        self._settings = settings
        self._clock = clock
        self._sessions: dict[tuple[str, str], Session] = {}
        # Evicted keys still answer "expired", so a returning client is not silently
        # given a fresh agent memory. Bounded: oldest tombstones are dropped first.
        self._evicted: OrderedDict[tuple[str, str], None] = OrderedDict()
        # on_evict(book_id, agent_id) must drop the agent's checkpoint and return True.
        # Without it, sessions are never recycled (the agent keeps their checkpoints).
        self._on_evict = on_evict
        self._lock = RLock()

    def _evict_expired(self, now: float) -> None:
        if self._on_evict is None:
            return
        for key, session in list(self._sessions.items()):
            if now - session.touched_at < self._settings.session_ttl_seconds:
                continue
            try:
                released = bool(self._on_evict(session.book_id, session.agent_id))
            except Exception:
                released = False  # Keep the slot rather than lose track of live agent state.
            if released:
                del self._sessions[key]
                self._evicted[key] = None
                while len(self._evicted) > 4 * self._settings.max_sessions:
                    self._evicted.popitem(last=False)

    def start_turn(self, session_id: str | None, book_id: str) -> Session:
        with self._lock:
            now = self._clock()
            external_id = session_id or uuid4().hex
            key = (external_id, book_id)
            session = self._sessions.get(key)
            if session is None and key in self._evicted:
                raise SessionExpired()
            if session is not None:
                if now - session.touched_at >= self._settings.session_ttl_seconds:
                    raise SessionExpired()
                if session.turns >= self._settings.max_turns_per_session:
                    raise SessionTurnLimit()
            else:
                # Never recycle identifiers while the agent still retains their checkpoints.
                # The current public AgentService has no delete-session method.
                if len(self._sessions) >= self._settings.max_sessions:
                    self._evict_expired(now)
                if len(self._sessions) >= self._settings.max_sessions:
                    raise SessionCapacity()
                session = Session(external_id, book_id, uuid4().hex, now)
                self._sessions[key] = session
            session.previous_touched_at = session.touched_at
            session.touched_at = now
            session.turns += 1
            return session

    def cancel_turn(self, session: Session) -> None:
        """Undo a turn the agent rejected before running; no conversation state exists for it."""
        with self._lock:
            key = (session.external_id, session.book_id)
            if self._sessions.get(key) is not session or session.turns <= 0:
                return
            session.turns -= 1
            if session.previous_touched_at is not None:
                session.touched_at = session.previous_touched_at
                session.previous_touched_at = None
            if session.turns == 0:
                # Created by the cancelled turn; the agent never saw this identifier.
                del self._sessions[key]
