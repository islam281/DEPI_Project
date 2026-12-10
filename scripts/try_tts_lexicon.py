"""Local trial: CATT diacritization + a small name pronunciation lexicon (no API, no cost).

Two questions:
  1. Probe: does CATT keep diacritics that are already in the text? (e.g. "حِطِّين")
     If yes, pre-diacritizing names in the text would be enough. If no, the lexicon
     must be applied after CATT, which is what part 2 does.
  2. For the same 7 passages as try_local_tts.py, write two WAV files per passage:
       <case>_catt.wav     the model as it is (CATT diacritizes everything)
       <case>_lexicon.wav  CATT output, then lexicon words replaced (only when a word matched)
     so you can compare them by ear.

The lexicon is applied inside the model's front end by wrapping tiny_voca.text._diacritized.
Book text and the model files are not changed. A replacement is accepted only when the bare
letters stay identical (the same safety check as the LLM trial).

The lexicon forms below are taken from the gpt-6.1-terra diacritization trial (--effort none);
in the app they would be built once per book and reviewable.

Usage:
    python -B scripts/try_tts_lexicon.py
    python -B scripts/try_tts_lexicon.py --voice arcs_male
Output: docs/tts-trial/lexicon/*.wav and report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from try_local_tts import PASSAGES, SAMPLE_RATE, ensure_model, prepare_for_speech  # noqa: E402

LEXICON_FORMS = ["حِطِّين", "شِيرْكُوه", "زَنْكِي", "تِكْرِيت", "شَاذِي", "أَرْنَاط", "بَعْلَبَكّ"]
PREFIXES = ("وب", "فب", "و", "ف", "ب", "ل", "ك")

# Pre-diacritized phrases for the probe; the name in each should survive CATT if it keeps marks.
PROBE = ["في واقعة حِطِّين", "وأخوه أسد الدين شِيرْكُوه", "بقلعة تِكْرِيت"]

MARKS = set("ًٌٍَُِّْٰ")


def strip_marks(text: str) -> str:
    return "".join(c for c in text if c not in MARKS)


def build_lexicon(forms):
    return {strip_marks(f): f for f in forms}


def _split_prefix(word: str, n_letters: int) -> tuple[str, str]:
    """Split a diacritized word after its first n letters (keeping their marks)."""
    count = 0
    for i, ch in enumerate(word):
        if ch not in MARKS:
            if count == n_letters:
                return word[:i], word[i:]
            count += 1
    return word, ""


def apply_lexicon(diacritized: str, lexicon: dict) -> tuple[str, list]:
    """Replace lexicon words in a CATT-diacritized phrase. Returns (phrase, replaced bare words)."""
    out, hits = [], []
    for word in diacritized.split(" "):
        bare = strip_marks(word)
        new = None
        if bare in lexicon:
            new = lexicon[bare]
        else:
            for pre in PREFIXES:
                if bare.startswith(pre) and bare[len(pre):] in lexicon:
                    head, _ = _split_prefix(word, len(pre))
                    new = head + lexicon[bare[len(pre):]]
                    break
        if new is not None and strip_marks(new) == bare:
            if new != word:
                hits.append(bare)
            out.append(new)
        else:
            out.append(word)
    return " ".join(out), hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="arcs_female", choices=["arcs_female", "arcs_male"])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "tts-trial" / "lexicon")
    args = parser.parse_args()

    import soundfile as sf

    model_dir = ensure_model()
    os.environ["DIZIONE_DATA"] = str(model_dir / "phonemizer")
    sys.path.insert(0, str(model_dir / "code"))
    from tiny_voca import arabic_frontend as af
    from tiny_voca import text as tv_text
    from tiny_voca.infer import load_model, speak_text

    lexicon = build_lexicon(LEXICON_FORMS)

    # 1. Probe: does CATT keep existing diacritics?
    probe_rows = []
    for phrase, out in zip(PROBE, af.diacritize(PROBE)):
        name = phrase.split()[-1]
        kept = name in out.split()
        probe_rows.append({"input": phrase, "catt": out, "name": name, "name_kept": kept})
        print(f"probe: {phrase} -> {out}  | name kept: {kept}")

    # 2. Wrap the front end's diacritizer so the lexicon can be switched on per run.
    original = tv_text._diacritized
    state = {"on": False, "hits": []}

    def with_lexicon(phrases):
        result = original(phrases)
        if not state["on"]:
            return result
        fixed = []
        for d in result:
            new, hits = apply_lexicon(d, lexicon)
            state["hits"].extend(hits)
            fixed.append(new)
        return fixed

    tv_text._diacritized = with_lexicon

    model = load_model(str(model_dir / "tiny-voca-arabic-code-switching.pt"))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, original_text in PASSAGES:
        text = prepare_for_speech(original_text)
        row = {"case": name, "prepared_text": text}
        for mode in ("catt", "lexicon"):
            state["on"] = mode == "lexicon"
            state["hits"] = []
            started = time.perf_counter()
            wave, spoken = speak_text(model, text, args.voice, speed=args.speed, seed=0)
            seconds = time.perf_counter() - started
            row[f"{mode}_diacritized"] = " | ".join(d for p in spoken for d in p.diacritized)
            row[f"{mode}_seconds"] = round(seconds, 2)
            if mode == "lexicon":
                row["lexicon_hits"] = sorted(set(state["hits"]))
                if not state["hits"]:
                    continue  # same audio as catt
            path = args.output / f"{args.voice}_{name}_{mode}.wav"
            sf.write(str(path), wave, SAMPLE_RATE)
            row[f"{mode}_file"] = path.name
        rows.append(row)
        print(f"{name}: lexicon hits {row['lexicon_hits'] or 'none'}")

    report = {"voice": args.voice, "lexicon": LEXICON_FORMS, "probe": probe_rows, "rows": rows}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
