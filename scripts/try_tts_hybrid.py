"""Local trial: luna diacritization + CATT for the gaps + name lexicon (no API calls, no cost).

It reuses the luna output already saved by try_diacritize.py --effort none
(docs/tts-trial/diacritized-none/report.json); no model is called again.

For every phrase the speech model reads:
  1. CATT diacritizes it (as the model always does).
  2. Each CATT word is aligned with luna's words by bare letters. luna's form is used
     only when the bare letters are identical AND luna marked every letter that needs
     a mark (and put no vowel on a plain alif); otherwise the CATT form stays (this also covers luna's "نبي نا" join).
  3. The name lexicon (from try_tts_lexicon.py) is applied last.
  Stray marks with no letter (e.g. "سِتٍّ ٍ") are dropped on the way.

The front-end fixes in tts_frontend_fix.py are on by default (files end in _hybrid_fixed);
--no-fix writes *_hybrid.wav as before.

Output: docs/tts-trial/hybrid/<voice>_<case>_hybrid_fixed.wav and report_hybrid_fixed.json, to compare by ear
with docs/tts-trial/lexicon/*_catt.wav and *_lexicon.wav.

Usage:
    python -B scripts/try_tts_hybrid.py
    python -B scripts/try_tts_hybrid.py --voice arcs_male
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from try_local_tts import PASSAGES, SAMPLE_RATE, ensure_model, prepare_for_speech  # noqa: E402
from try_tts_lexicon import LEXICON_FORMS, MARKS, apply_lexicon, build_lexicon, strip_marks  # noqa: E402

LUNA_REPORT = ROOT / "docs" / "tts-trial" / "diacritized-none" / "report.json"
LUNA_MODEL = "gpt-6-luna"
_PUNCT = re.compile(r"[،,.:;؛؟?!()\[\]«»\"'…\-]")
_NO_MARK_NEEDED = set("اويىآ")


def luna_words(text: str) -> list[str]:
    """luna text -> diacritized words; tokens with no letters (stray marks) are dropped."""
    out = []
    for token in _PUNCT.sub(" ", text).split():
        if strip_marks(token):
            out.append(token)
    return out


def fully_marked(word: str) -> bool:
    """True when every letter that needs a mark has one (last letter, long-vowel
    letters and the article's alif/lam are exempt)."""
    letters = []
    for ch in word:
        if ch in MARKS and letters:
            letters[-1][1] = True
        elif ch not in MARKS:
            letters.append([ch, False])
    bare = "".join(c for c, _ in letters)
    article = re.match(r"^(?:[وف]?[بك]?)ال", bare)
    article_letters = {article.end() - 2, article.end() - 1} if article else set()   # its alif and lam only
    for i, (ch, marked) in enumerate(letters[:-1]):
        if marked or i in article_letters or (ch in _NO_MARK_NEEDED and not (i == 0 and ch in "وي")):
            continue
        return False
    return True


def usable(word: str) -> bool:
    """luna's form is used only if fully marked and no vowel sits on a plain alif
    (e.g. "الْاِهْتِمَامِ", which the speech front end would read as a long a)."""
    return fully_marked(word) and not re.search("ا[ًٌٍَُِ]", word)


class Merger:
    """Walks through luna's words while the speech model asks for one phrase at a time."""

    def __init__(self, words: list[str]):
        self.words = words
        self.bare = [strip_marks(w) for w in words]
        self.cursor = 0
        self.stats = {"luna": 0, "catt_rejected": 0, "catt_unmatched": 0}

    def merge(self, catt_phrase: str) -> str:
        catt = catt_phrase.split(" ")
        catt_bare = [strip_marks(w) for w in catt]
        window = self.bare[self.cursor:self.cursor + 2 * len(catt) + 10]
        matcher = difflib.SequenceMatcher(None, catt_bare, window, autojunk=False)
        chosen = {}
        last = -1
        for a, b, size in matcher.get_matching_blocks():
            for k in range(size):
                chosen[a + k] = self.cursor + b + k
                last = max(last, self.cursor + b + k)
        out = []
        for i, word in enumerate(catt):
            j = chosen.get(i)
            if j is None:
                self.stats["catt_unmatched"] += 1
                out.append(word)
            elif usable(self.words[j]):
                self.stats["luna"] += 1
                out.append(self.words[j])
            else:
                self.stats["catt_rejected"] += 1
                out.append(word)
        if last >= 0:
            self.cursor = last + 1
        return " ".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="arcs_female", choices=["arcs_female", "arcs_male"])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-fix", action="store_true",
                        help="skip the front-end fixes (tts_frontend_fix.py), for comparison")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "tts-trial" / "hybrid")
    args = parser.parse_args()

    if not LUNA_REPORT.is_file():
        sys.exit(f"missing {LUNA_REPORT}; run try_diacritize.py --effort none first")
    luna = {r["case"]: r["diacritized"] for r in json.loads(LUNA_REPORT.read_text(encoding="utf-8"))["rows"]
            if r.get("model") == LUNA_MODEL and "diacritized" in r}

    import soundfile as sf

    model_dir = ensure_model()
    os.environ["DIZIONE_DATA"] = str(model_dir / "phonemizer")
    sys.path.insert(0, str(model_dir / "code"))
    from tiny_voca import arabic_frontend as af
    from tiny_voca import text as tv_text
    from tiny_voca.infer import load_model, speak_text

    if not args.no_fix:
        from tts_frontend_fix import patch
        patch(af)
    suffix = "hybrid" if args.no_fix else "hybrid_fixed"

    lexicon = build_lexicon(LEXICON_FORMS)
    original = tv_text._diacritized
    state = {"merger": None, "hits": []}

    def hybrid(phrases):
        result = original(phrases)
        merged = []
        for d in result:
            if state["merger"] is not None:
                d = state["merger"].merge(d)
            d, hits = apply_lexicon(d, lexicon)
            state["hits"].extend(hits)
            merged.append(d)
        return merged

    tv_text._diacritized = hybrid
    model = load_model(str(model_dir / "tiny-voca-arabic-code-switching.pt"))
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, original_text in PASSAGES:
        if name not in luna:
            print(f"{name}: no luna output, skipped")
            continue
        text = prepare_for_speech(original_text)
        merger = Merger(luna_words(luna[name]))
        state["merger"], state["hits"] = merger, []
        started = time.perf_counter()
        wave, spoken = speak_text(model, text, args.voice, speed=args.speed, seed=0)
        seconds = time.perf_counter() - started
        path = args.output / f"{args.voice}_{name}_{suffix}.wav"
        sf.write(str(path), wave, SAMPLE_RATE)
        rows.append({"case": name, "prepared_text": text, "luna": luna[name],
                     "hybrid_diacritized": " | ".join(d for p in spoken for d in p.diacritized),
                     "word_sources": dict(merger.stats), "lexicon_hits": sorted(set(state["hits"])),
                     "seconds": round(seconds, 2), "file": path.name})
        print(f"{name}: {merger.stats} lexicon {sorted(set(state['hits'])) or 'none'}")

    report = {"voice": args.voice, "frontend_fix": not args.no_fix, "luna_source": str(LUNA_REPORT.relative_to(ROOT)), "rows": rows}
    (args.output / f"report_{suffix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
