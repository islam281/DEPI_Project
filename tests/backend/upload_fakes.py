"""Shared model-free fakes for the book upload tests."""

PDF = b"%PDF-1.7\n" + b"0" * 100
PAGES = {"pages": [{"page_content": "نص الصفحة الأولى", "metadata": {"page_number": 1}},
                   {"page_content": "نص الصفحة الثانية", "page_number": 2}]}


class FakeIngestor:
    def __init__(self):
        self.books, self.titles = 0, set()
        self.registered, self.published, self.discarded = [], [], []
        self.failure = None
        self.pages = 3
        self.saved_bytes = None

    def book_count(self):
        return self.books

    def has_title(self, title):
        return title in self.titles

    def register(self, *, book_id, title, pdf_path=None, json_path=None):
        path = pdf_path or json_path
        self.saved_bytes = path.read_bytes()
        self.registered.append((book_id, title, "pdf" if pdf_path else "json"))

    def build(self, book_id, progress):
        progress("extracting", 0, self.pages)
        for page in range(1, self.pages + 1):
            progress("extracting", page, self.pages)
        progress("preparing", 0, 0)
        if self.failure is not None:
            raise self.failure
        progress("indexing", 0, 64)
        progress("indexing", 64, 64)

    def publish(self, book_id):
        self.published.append(book_id)

    def discard(self, book_id):
        self.discarded.append(book_id)
