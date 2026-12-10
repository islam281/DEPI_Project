"""Real pdfplumber on a generated text-less PDF: progress per page, scanned-PDF error."""
import pytest

from src.ingestion.pdf_loader import UnreadablePdfError, extract_pdf_to_json


def blank_pdf(pages=2) -> bytes:
    # A minimal valid PDF whose pages have no text layer (like a scanned book).
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{3 + i} 0 R" for i in range(pages)), pages)]
    objects += ["<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>"] * pages
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_text_less_pdf_reports_progress_then_fails_clearly(tmp_path):
    pdf = tmp_path / "scanned.pdf"
    pdf.write_bytes(blank_pdf(2))
    seen = []
    with pytest.raises(UnreadablePdfError):
        extract_pdf_to_json(pdf, tmp_path / "out.json", book_id="book_x1", title="t",
                            progress=lambda done, total: seen.append((done, total)))
    assert seen == [(0, 2), (1, 2), (2, 2)]
    assert not (tmp_path / "out.json").exists()
