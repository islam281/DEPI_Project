"""One bounded worker. HTTP cancellation never frees a still-running AI slot."""
import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock
from typing import TypeVar

from src.backend.core.exceptions import AgentBusy, AgentTimedOut
from src.backend.ports.agent_port import AgentPort

T = TypeVar("T")


class ExecutionService:
    def __init__(self, agent: AgentPort, timeout: float):
        self._agent = agent
        self._timeout = timeout
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nateq-agent")
        self._gate = Lock()
        self._closed = False

    @property
    def busy(self):
        return self._gate.locked()

    async def run(self, function: Callable[[], T]) -> T:
        if self._closed or not self._gate.acquire(blocking=False):
            raise AgentBusy(retry_after=1)
        try:
            future = self._executor.submit(copy_context().run, function)
        except BaseException:
            self._gate.release()
            raise
        future.add_done_callback(lambda _: self._gate.release())
        wrapped = asyncio.wrap_future(future)
        # Retrieve failures even when HTTP timed out, avoiding unhandled Future logs.
        wrapped.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        try:
            return await asyncio.wait_for(asyncio.shield(wrapped), timeout=self._timeout)
        except TimeoutError:
            raise AgentTimedOut() from None

    async def close(self):
        self._closed = True
        def finish():
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._agent.close()
        await asyncio.to_thread(finish)
