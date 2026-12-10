import pytest


def test_valid_arabic_and_frontend_envelope(client, fake):
    response = client.post("/api/chat", json={"question": " أين ولد صلاح الدين؟ ", "book_id": "salah_al_din"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "أين ولد صلاح الدين؟"
    assert body["answer"] == body["message"]["content"] == "إجابة اختبار عربية."
    assert body["session_id"] == body["sessionId"]
    assert body["citations"] == ["E1"]
    citation = body["message"]["citations"][0]
    assert citation["id"] == "E1" and citation["source"]["page"] == 13
    assert citation["source"]["isDemo"] is False
    assert body["message"]["isDemo"] is False
    assert fake.calls[0][2] != body["session_id"]


def test_accepts_frontend_camel_case(client):
    result = client.post("/api/chat", json={"question": "سؤال", "bookId": "al_raheeq", "sessionId": "guest-123"})
    assert result.status_code == 200
    assert result.json()["sessionId"] == "guest-123"
    assert result.json()["book_id"] == "al_raheeq"


@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": " \n\t "}, {"question": "س" * 2001},
    {"question": None}, {"question": 123}, {"question": "س\x00"},
    {"question": "سؤال", "unexpected": "secret"},
    {"question": "سؤال", "book_id": "../data"},
    {"question": "سؤال", "session_id": ""},
    {"question": "سؤال", "session_id": "a" * 129},
    {"question": "سؤال", "session_id": "bad session"},
    {"question": "سؤال", "session_id": "عربي"},
    {"question": "سؤال", "session_id": "one", "sessionId": "two"},
])
def test_invalid_input_never_reaches_agent(client, fake, body):
    response = client.post("/api/chat", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert fake.calls == []
    assert "secret" not in response.text


@pytest.mark.parametrize("status", ["partial_answer", "insufficient_evidence", "grounding_failed", "answer_quality_failed",
                                   "validation_error", "quality_error", "conversational", "out_of_scope"])
def test_domain_status_is_preserved_as_normal_http_response(client, fake, status):
    fake.status = status
    response = client.post("/api/chat", json={"question": "سؤال"})
    assert response.status_code == 200
    assert response.json()["status"] == status
    if status != "partial_answer":
        assert response.json()["message"]["citations"] == []


def test_oversized_body_and_invalid_json_are_safe(client, fake):
    assert client.post("/api/chat", content=b"x" * 17000).status_code == 413
    result = client.post("/api/chat", content=b'{"question":secret', headers={"Content-Type": "application/json"})
    assert result.status_code == 422 and "secret" not in result.text
    assert fake.calls == []
