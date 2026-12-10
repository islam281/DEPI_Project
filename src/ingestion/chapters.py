"""Split a book into chapters for reading, from its PDF layout or its prepared JSON.

No model is used. Order of preference:

1. "provided": chapters listed in the prepared JSON (``{"chapters": [{"title", "page"}]}``).
2. "headings": lines whose PDF style (font family, size, bold) differs from the
   body text and repeats like a heading style. The style only locates a heading;
   its text always comes from the indexed page text, never from PDF glyphs,
   which are often reversed or split in Arabic PDFs.
3. "pages": fixed page windows when neither is available. This is said plainly
   in the result so the reader is never shown guessed titles.

Book text is never changed here. Running headers/footers are only hidden from
the reading view.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

DETECTOR_VERSION = "nateq-chapters-v2"
CENTER_TOLERANCE = 15      # Points a centered title's middle may sit off the text column's middle.
ROW_TOLERANCE = 6          # PDF fragments (diacritics) within this many points form one visual row.
WINDOW_PAGES = 10          # Page-window size when no headings are found.
MAX_CHAPTER_PAGES = 15     # Longer chapters are split into numbered parts.
EDGE_LINE_SHARE = 0.2      # A first/last line repeated on this share of pages is a running header.
MAX_HEADING_CHARS = 90
MIN_MATCH = 0.6
MIN_HEADING_PAGES = 3      # A chapter style must recur across pages (a cover title does not).
MAX_CHAPTER_SHARE = 0.5    # One detected chapter covering more of the book means detection failed.
MIN_PURITY = 0.8           # Share of a line's glyphs in its dominant style (marks and ﷺ vary).
# A heading line that starts a new numbered or bracketed heading is never joined to the one above.
_NEW_HEADING = re.compile(r"^\s*[\(\[\]\)]?\s*[\d\u0660-\u0669]|^\s*[\[\]]")
FRONT_MATTER_TITLE = "بداية الكتاب"
# A centered line ending like a sentence ("... في أبيات .") is body text, not a title.
# PDF text may be stored reversed, so either end counts.
_SENTENCE_END = re.compile(r"^\s*[.:،؛؟]|[.:،؛؟]\s*$")

_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ‌-‏]")
_NOT_LETTER = re.compile(r"[^\w]|[\d_]", re.UNICODE)


@dataclass(frozen=True)
class StyledLine:
    """One PDF text line and its dominant style. ``raw`` is only used for matching."""
    page: int
    top: float
    size: float
    font: str
    bold: bool
    chars: int
    purity: float
    raw: str
    x0: float = 0.0        # Horizontal extent, used only to find centered titles.
    x1: float = 0.0

    @property
    def style(self) -> tuple[float, str, bool]:
        return (self.size, self.font, self.bold)


def normalize(text: str) -> str:
    """Letters only, for comparing a PDF line with an extracted line."""
    text = _MARKS.sub("", unicodedata.normalize("NFKC", text))
    text = text.translate(str.maketrans("أإآٱىة", "اااايه"))
    return _NOT_LETTER.sub("", text)


def _font_family(fontname: str) -> tuple[str, bool]:
    name = fontname.split("+", 1)[-1]
    bold = bool(re.search(r"bold|black|heavy", name, re.IGNORECASE))
    family = re.split(r"[,-](?=(?:bold|regular|light|italic|black|heavy|medium)\b)|,", name, flags=re.IGNORECASE)[0]
    return family.strip() or name, bold


def read_pdf_lines(pdf_path: str | Path, progress=None) -> list[StyledLine]:
    """Read every text line's dominant style. ``progress(done, total)`` per page."""
    import pdfplumber

    lines: list[StyledLine] = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for number, page in enumerate(pdf.pages, start=1):
            for line in page.extract_text_lines(return_chars=True, strip=True):
                chars = [char for char in line["chars"] if char["text"].strip()]
                if not chars:
                    continue
                styles = Counter((round(char["size"], 1), *_font_family(char["fontname"])) for char in chars)
                (size, family, bold), count = styles.most_common(1)[0]
                lines.append(StyledLine(number, float(line["top"]), size, family, bold, len(chars),
                                        count / len(chars), line["text"],
                                        float(line["x0"]), float(line["x1"])))
            if progress is not None:
                progress(number, total)
    return lines


def _edge_keys(lines_by_page: dict[int, list[str]]) -> set[str]:
    """Normalized first/last lines that repeat across pages: running headers and footers."""
    counts: Counter[str] = Counter()
    for lines in lines_by_page.values():
        edges = {normalize(line) for line in (lines[:1] + lines[-1:]) if normalize(line)}
        counts.update(edges)
    floor = max(3, EDGE_LINE_SHARE * len(lines_by_page))
    return {key for key, count in counts.items() if count >= floor}


def _pdf_running_keys(lines: list[StyledLine], page_count: int) -> set[str]:
    counts = Counter()
    for page, keys in _group(lines, lambda line: line.page, lambda line: normalize(line.raw)).items():
        counts.update(set(keys))
    floor = max(3, EDGE_LINE_SHARE * page_count)
    return {key for key, count in counts.items() if key and count >= floor}


def _group(items, key, value):
    grouped = defaultdict(list)
    for item in items:
        grouped[key(item)].append(value(item))
    return grouped


def pick_heading_styles(lines: list[StyledLine], page_count: int):
    """Return (chapter_style, part_styles), or (None, []) when the layout has no headings.

    A heading style is not the body style, is at least body size, is used on
    short, single-style lines, and repeats. The most used such style marks
    chapters; rarer, larger styles above it mark parts.
    """
    if not lines or page_count <= 0:
        return None, []
    by_chars = Counter()
    for line in lines:
        by_chars[line.style] += line.chars
    body = by_chars.most_common(1)[0][0]
    running = _pdf_running_keys(lines, page_count)
    candidates = {}
    for style, group in _group(lines, lambda line: line.style, lambda line: line).items():
        if style == body or style[0] < body[0] - 0.05:
            continue
        if style[1] == body[1] and style[2] == body[2] and style[0] <= body[0] + 0.5:
            continue  # Same face, about the same size: just body text.
        heads = [line for line in group if line.purity >= MIN_PURITY and line.chars <= MAX_HEADING_CHARS
                 and normalize(line.raw) not in running and len(normalize(line.raw)) >= 2]
        if not heads:
            continue
        pages = {line.page for line in heads}
        median_chars = statistics.median(line.chars for line in heads)
        # Inline emphasis (quotes, hadith in bold) makes long lines and many per page.
        if median_chars > 45 or len(heads) > 3 * page_count or len(heads) / len(group) < 0.6:
            continue
        candidates[style] = (len(heads), len(pages))
    # Chapters repeat; a part title may appear only once (one larger style above them).
    chapters = {style: counts for style, counts in candidates.items() if counts[1] >= MIN_HEADING_PAGES}
    if not chapters:
        return None, []
    chapter = max(chapters, key=lambda style: (chapters[style][1], style[0]))
    parts = [style for style in candidates if style != chapter and style[0] > chapter[0]
             and candidates[style][0] < candidates[chapter][0]]
    return chapter, parts


def _page_lines(pages: list[dict]) -> dict[int, list[str]]:
    return {int(page["metadata"]["page_number"]): [line for line in page["page_content"].split("\n") if line.strip()]
            for page in pages}


def _match(raw_lines: list[str], page_lines: list[str], start: int) -> tuple[int, int] | None:
    """Find the extracted line(s) that a PDF heading (possibly multi-line) corresponds to."""
    wanted = normalize("".join(raw_lines))
    if not wanted:
        return None
    best, best_score = None, 0.0
    for index in range(start, len(page_lines)):
        for span in (1, 2, 3):
            if index + span > len(page_lines):
                break
            have = normalize("".join(page_lines[index:index + span]))
            if not have:
                continue
            score = max(SequenceMatcher(None, wanted, have).ratio(),
                        SequenceMatcher(None, wanted[::-1], have).ratio())
            if score > best_score:
                best, best_score = (index, span), score
    return best if best_score >= MIN_MATCH else None


def _heading_anchors(lines: list[StyledLine], page_lines: dict[int, list[str]], chapter_style, part_styles):
    """Anchor each heading line in the extracted text; join a heading's continuation lines."""
    wanted = {chapter_style, *part_styles}
    running = _pdf_running_keys(lines, len(page_lines))
    anchors, cursor = [], defaultdict(int)
    for line in lines:
        if line.style not in wanted or line.purity < MIN_PURITY or line.chars > MAX_HEADING_CHARS \
                or normalize(line.raw) in running:
            continue
        page = line.page
        found = _match([line.raw], page_lines.get(page, []), cursor[page])
        if found is None:
            continue  # Never invent a title from broken PDF glyphs.
        index, span = found
        cursor[page] = index + span
        title = " ".join(" ".join(page_lines[page][index:index + span]).split())
        level = "part" if line.style in part_styles else "chapter"
        last = anchors[-1] if anchors else None
        if (last and last["page"] == page and last["line"] + last["span"] == index
                and last["level"] == level and not _NEW_HEADING.match(title)):
            # A long heading wrapped onto a second line: one heading, one title.
            last["span"] += span
            last["title"] = f'{last["title"]} {title}'
            continue
        anchors.append({"page": page, "line": index, "span": span, "title": title, "level": level})
    return anchors


def _rows(lines: list[StyledLine]) -> list[tuple[int, float, float, float, str]]:
    """Join fragments of one visual row: (page, top, x0, x1, raw)."""
    rows: list[list] = []
    for line in sorted(lines, key=lambda item: (item.page, item.top)):
        if rows and rows[-1][0] == line.page and line.top - rows[-1][1] <= ROW_TOLERANCE:
            row = rows[-1]
            row[2], row[3] = min(row[2], line.x0), max(row[3], line.x1)
            row[4] += " " + line.raw
        else:
            rows.append([line.page, line.top, line.x0, line.x1, line.raw])
    return [tuple(row) for row in rows]


def _centered_anchors(lines: list[StyledLine], page_lines: dict[int, list[str]]) -> list[dict]:
    """Titles printed alone and centered at the top of a page, for books whose
    headings share the body font. Poetry (``**``) and page numbers are skipped."""
    rows = [row for row in _rows(lines) if row[3] > row[2]]
    wide = [row for row in rows if len(normalize(row[4])) >= 40]
    if not wide:
        return []
    left = statistics.median(row[2] for row in wide)
    right = statistics.median(row[3] for row in wide)
    middle, column = (left + right) / 2, right - left
    first_tops = Counter(round(min(row[1] for row in rows if row[0] == page))
                         for page in {row[0] for row in rows})
    page_top = first_tops.most_common(1)[0][0]
    running = _pdf_running_keys(lines, len(page_lines))
    anchors, cursor = [], defaultdict(int)
    for page, top, x0, x1, raw in rows:
        letters = normalize(raw)
        if (top > page_top + ROW_TOLERANCE or abs((x0 + x1) / 2 - middle) > CENTER_TOLERANCE
                or x1 - x0 > 0.75 * column or len(letters) < 4 or "*" in raw or letters in running
                or _SENTENCE_END.search(raw)):
            continue
        found = _match([raw], page_lines.get(page, []), cursor[page])
        if found is None or found[0] > 1:
            continue  # Must be the page's first line, and its text must come from the extracted page.
        index, span = found
        cursor[page] = index + span
        title = " ".join(" ".join(page_lines[page][index:index + span]).split())
        anchors.append({"page": page, "line": index, "span": span, "title": title, "level": "chapter"})
    return anchors


def _body_lines(page_lines: dict[int, list[str]], edges: set[str]):
    """Yield (page, line_index) of every readable line, without running headers."""
    for page in sorted(page_lines):
        for index, line in enumerate(page_lines[page]):
            if normalize(line) not in edges:
                yield page, index


def _build(anchors, page_lines, edges) -> list[dict]:
    """Turn heading anchors into chapter ranges; empty headings label the next chapter."""
    body = list(_body_lines(page_lines, edges))
    if not body:
        return []
    position = {key: number for number, key in enumerate(body)}
    starts, part, pending = [], None, []
    for anchor in sorted(anchors, key=lambda item: (item["page"], item["line"])):
        key = (anchor["page"], anchor["line"])
        if key not in position:
            continue
        if anchor["level"] == "part":
            part = anchor["title"]
        starts.append((position[key], anchor["span"], anchor["title"], part, anchor["level"]))
    chapters = []
    if not starts or starts[0][0] > 0:
        first = starts[0][0] if starts else len(body)
        chapters.append({"title": FRONT_MATTER_TITLE, "part": None, "from": 0, "to": first})
    for number, (begin, span, title, part, level) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(body)
        chapters.append({"title": title, "part": part if level == "chapter" else title,
                         "from": begin, "to": end, "heading_lines": span})
    # A heading with nothing under it (a part title right before a chapter) is merged forward.
    # Its heading line stays visible at the top of the next chapter.
    merged, carry, carry_from = [], None, None
    for chapter in chapters:
        if chapter["to"] - chapter["from"] <= chapter.get("heading_lines", 0):
            if carry is None:
                carry, carry_from = chapter["title"], chapter["from"]
            continue
        if carry is not None:
            chapter["part"] = chapter["part"] or carry
            chapter["from"] = carry_from
            carry, carry_from = None, None
        merged.append(chapter)
    return [{"title": item["title"], "part": item["part"],
             "start": body[item["from"]], "end": body[item["to"] - 1]} for item in merged if item["to"] > item["from"]]


def _split_long(chapters: list[dict]) -> list[dict]:
    result = []
    for chapter in chapters:
        first, last = chapter["start"][0], chapter["end"][0]
        if last - first + 1 <= MAX_CHAPTER_PAGES:
            result.append(chapter)
            continue
        # Equal parts, so a long chapter never ends in a one-page leftover.
        total = last - first + 1
        count = -(-total // MAX_CHAPTER_PAGES)
        cut_pages = [first + (total * part) // count for part in range(count)]
        for number, page in enumerate(cut_pages, start=1):
            start = chapter["start"] if number == 1 else (page, 0)
            end_page = cut_pages[number] - 1 if number < count else last
            end = chapter["end"] if end_page == last else (end_page, -1)
            result.append({**chapter, "title": f'{chapter["title"]} ({number})', "start": start, "end": end})
    return result


def _windows(page_lines) -> list[dict]:
    numbers = sorted(number for number, lines in page_lines.items() if lines)
    chapters = []
    for offset in range(0, len(numbers), WINDOW_PAGES):
        chunk = numbers[offset:offset + WINDOW_PAGES]
        chapters.append({"title": f"الصفحات {chunk[0]}–{chunk[-1]}", "part": None,
                         "start": (chunk[0], 0), "end": (chunk[-1], -1)})
    return chapters


def _provided(provided, page_lines) -> list[dict]:
    numbers = sorted(number for number, lines in page_lines.items() if lines)
    if not numbers:
        return []
    marks = sorted({(int(item["page"]), " ".join(str(item["title"]).split())) for item in provided
                    if numbers[0] <= int(item["page"]) <= numbers[-1]})
    chapters = []
    if marks and marks[0][0] > numbers[0]:
        chapters.append({"title": FRONT_MATTER_TITLE, "part": None, "start": (numbers[0], 0),
                         "end": (marks[0][0] - 1, -1)})
    for number, (page, title) in enumerate(marks):
        last = marks[number + 1][0] - 1 if number + 1 < len(marks) else numbers[-1]
        if last >= page:
            chapters.append({"title": title, "part": None, "start": (page, 0), "end": (last, -1)})
    return chapters


def detect_chapters(pages: list[dict], *, pdf_lines: list[StyledLine] | None = None,
                    provided: list[dict] | None = None) -> dict:
    """Return {"method", "edges", "chapters": [{index, title, part, start, end}]}.

    ``pages`` are the extracted pages (only readable ones should be passed).
    ``start``/``end`` are (page_number, line_index); an end line of -1 means
    the last line of that page.
    """
    page_lines = _page_lines(pages)
    edges = _edge_keys(page_lines)
    method, chapters = "pages", []
    if provided:
        method, chapters = "provided", _split_long(_provided(provided, page_lines))
    elif pdf_lines:
        chapter_style, part_styles = pick_heading_styles(pdf_lines, max(page_lines, default=0))
        if chapter_style is not None:
            anchors = _heading_anchors(pdf_lines, page_lines, chapter_style, part_styles)
            found = _build(anchors, page_lines, edges)
            readable = len([number for number, lines in page_lines.items() if lines])
            widest = max((chapter["end"][0] - chapter["start"][0] + 1 for chapter in found), default=0)
            if sum(1 for chapter in found if chapter["title"] != FRONT_MATTER_TITLE) >= 2 \
                    and widest <= MAX_CHAPTER_SHARE * readable:
                method, chapters = "headings", _split_long(found)
        if not chapters:
            anchors = _centered_anchors(pdf_lines, page_lines)
            if len({anchor["page"] for anchor in anchors}) >= MIN_HEADING_PAGES:
                found = _build(anchors, page_lines, edges)
                readable = len([number for number, lines in page_lines.items() if lines])
                widest = max((chapter["end"][0] - chapter["start"][0] + 1 for chapter in found), default=0)
                if widest <= MAX_CHAPTER_SHARE * readable:
                    method, chapters = "headings", _split_long(found)
    if not chapters:
        method, chapters = "pages", _windows(page_lines)
    return {"method": method, "edges": sorted(edges),
            "chapters": [{"index": number, **chapter} for number, chapter in enumerate(chapters)]}


def chapter_pages(pages: list[dict], chapter: dict, edges: set[str] | list[str]) -> list[dict]:
    """Original text of one chapter, page by page, without running headers."""
    page_lines = _page_lines(pages)
    edges = set(edges)
    (first_page, first_line), (last_page, last_line) = chapter["start"], chapter["end"]
    result = []
    for number in range(first_page, last_page + 1):
        lines = page_lines.get(number)
        if not lines:
            continue
        begin = first_line if number == first_page else 0
        end = (len(lines) if last_line == -1 else last_line + 1) if number == last_page else len(lines)
        kept = [line.strip() for line in lines[begin:end] if normalize(line) not in edges]
        if kept:
            result.append({"page_number": number, "text": "\n".join(kept)})
    return result
