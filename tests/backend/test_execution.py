import asyncio
from threading import Event

import pytest

from src.backend.core.exceptions import AgentBusy
from src.backend.core.execution import ExecutionService


def test_cancelled_http_task_retains_worker_until_actual_completion(fake):
    async def scenario():
        release = Event()
        started = Event()
        execution = ExecutionService(fake, timeout=2)
        def work():
            started.set()
            release.wait(2)
            return "finished"
        task = asyncio.create_task(execution.run(work))
        while not started.is_set():
            await asyncio.sleep(.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert execution.busy
        with pytest.raises(AgentBusy):
            await execution.run(lambda: "replacement")
        release.set()
        await execution.close()
        assert fake.closed
    asyncio.run(scenario())


def test_session_limits_are_json_http_errors(fake):
    from fastapi.testclient import TestClient
    from src.backend.config import Settings
    from src.backend.main import create_app
    with TestClient(create_app(agent=fake, settings=Settings(max_sessions=1, max_turns_per_session=1))) as client:
        assert client.post("/api/chat", json={"question": "سؤال", "session_id": "one"}).status_code == 200
        turn = client.post("/api/chat", json={"question": "سؤال", "session_id": "one"})
        assert turn.status_code == 429 and turn.json()["error"]["code"] == "session_turn_limit"
        capacity = client.post("/api/chat", json={"question": "سؤال", "session_id": "two"})
        assert capacity.status_code == 503 and capacity.json()["error"]["code"] == "session_capacity"
