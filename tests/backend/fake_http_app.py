"""Explicit HTTP-test fixture; never selected by the production entry point."""
from time import sleep

from conftest import FakeAgent
from src.backend.config import Settings
from src.backend.main import create_app


class HTTPFake(FakeAgent):
    def answer(self, question, *, book_id, session_id):
        if question == "simulate failure":
            raise RuntimeError("TEST_SECRET must never appear in HTTP responses")
        if question == "slow":
            sleep(.2)
        return super().answer(question, book_id=book_id, session_id=session_id)


def create_test_app():
    return create_app(agent=HTTPFake(), settings=Settings(rate_limit_requests=10000, max_turns_per_session=200))
