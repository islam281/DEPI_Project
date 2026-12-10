def test_books_are_actual_port_metadata_not_hardcoded(client, fake):
    assert client.get("/api/books").json() == [book.model_dump() for book in fake.books]
    fake.books[1].title = "عنوان معدّل في سجل الاختبار"
    assert client.get("/api/books").json()[1]["title"] == fake.books[1].title


def test_unknown_book_does_not_allocate_or_call_agent(client, fake):
    response = client.post("/api/chat", json={"question": "سؤال", "book_id": "missing"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_book"
    assert fake.calls == []


def test_default_book_follows_registered_catalog(client, fake):
    fake.books[0].is_default = False
    fake.books[1].is_default = True
    assert client.post("/api/chat", json={"question": "سؤال"}).json()["book_id"] == "al_raheeq"
