"""Listening trial for a local Arabic text-to-speech model (no API, no cost).

Model: oddadmix/tiny-voca-arabic-code-switching (Apache-2.0, 4.5M parameters, MSA).
It is downloaded once to models/tiny-voca-arabic-code-switching. Nothing in the
app changes: this only writes WAV files and a report for you to listen to.

The text is prepared for speech first (the same rules the app would use):
Quran verses are not synthesized (a generated voice may mispronounce them), and
are replaced by "(آية كريمة)"; "ﷺ" is spoken in full; reference marks are dropped.

Usage:
    python -B scripts/try_local_tts.py
    python -B scripts/try_local_tts.py --voice arcs_female --speed 0.95
Output: docs/tts-trial/<voice>_<n>.wav and docs/tts-trial/report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "oddadmix/tiny-voca-arabic-code-switching"
MODEL_DIR = ROOT / "models" / "tiny-voca-arabic-code-switching"
SAMPLE_RATE = 24000

# Real passages from the three books (verbatim extracted text), plus one app-style answer.
PASSAGES = [
    ("birth_and_numbers", "مولده على ما تقتضيه صناعة التنجيم في شهور سنة اثنين وثلاثين وخمسمائة، "
     "وذلك بقلعة تكريت، وكان والده أيوب بن شاذي — رحمه الله تعالى — والياً بها."),
    ("names_shirkuh", "وكان والده محترمًا هو وأخوه أسد الدين شيركوه عند أتابك زنكي، "
     "واتفق لوالده الانتقال إلى الشام، وأعُطي بعلبك، وأقام بها مدة."),
    ("names_hattin", "أرناط صاحب الكرك مع ملك الإفرنج بالساحل لما أسرهما في واقعة حطين "
     "في شهور سنة ثلاث وثمانين وخمسمائة."),
    ("names_al_adid", "ولم يزل السلطان وزيراً محكمًا حتى مات العاضد أبو محمد عبد الله، "
     "وبه خُتم أمر المصريين. وأما نور الدين فإنه أخذ الرقة في المحرم سنة ست ٍّ وستين."),
    ("prophet_diacritics", "الحمدُ لله، والصلاةُ والسلامُ على نبيِّ نا وحبيبنِا محمدٍ رسول الله ﷺ، "
     "وعلى آلهِ وصحبهِ."),
    ("quran_skipped", "ولقد كان شديد الاهتمام بأمر الجهاد، قال الله — تعالى: ﴿واَل َّذِينَ جَاهَدُوا فِيناَ "
     "لنَهَْدِينَهُ َّ مْ سُبلُنَاَ﴾ ونصوص الجهاد كثيرة."),
    ("app_answer_digits", "وُلد صلاح الدين سنة 532 هـ في قلعة تكريت [E1]، وكان أبوه نجم الدين أيوب "
     "واليًا عليها [E2]. وانتصر على الصليبيين في حطين سنة 583 هـ [E3]."),
]

# Quran-font glyphs (e.g. "ڄ ڃ چ ڇ ڍ") that some PDFs extract instead of verse text.
_QURAN_FONT = "ڀ-ڇڊ-ڏڠ-ڨڰ-ڿ"


def prepare_for_speech(text: str) -> str:
    """Make extracted book text safe and readable for a speech model. Book text is never edited."""
    text = re.sub(r"\[\s*E\d+\s*\]", "", text)                                   # citation marks
    text = re.sub(r"﴿[^﴾]*﴾|\{[^{}]*\}", " (آية كريمة) ", text)                  # verses
    text = re.sub(rf"[()]\s*[{_QURAN_FONT}\s]+[()]", " (آية كريمة) ", text)       # verses in a Quran font
    text = re.sub(r"[\[\]]\s*[ء-يً-ْ\s]+:\s*[\d\-–\s]*[\[\]]", "", text)  # [السورة: 3-5]
    text = re.sub(r"[()]\s*\d+\s*[()]", "", text)                                # footnote marks (1)
    text = text.replace("ﷺ", "صلى الله عليه وسلم").replace("االله", "الله")
    text = text.replace("—", "،").replace("هـ", "هجرية")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([،.:؛؟!])", r"\1", text).strip()


def ensure_model() -> Path:
    if not (MODEL_DIR / "tiny-voca-arabic-code-switching.pt").is_file():
        from huggingface_hub import snapshot_download
        print(f"Downloading {REPO_ID} (about 66 MB) ...")
        snapshot_download(REPO_ID, local_dir=str(MODEL_DIR))
    return MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", action="append", choices=["arcs_female", "arcs_male"],
                        help="repeatable; default: both voices")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "tts-trial")
    args = parser.parse_args()
    voices = args.voice or ["arcs_female", "arcs_male"]

    import soundfile as sf

    model_dir = ensure_model()
    # The model's own code expects these, as in its README.
    os.environ["DIZIONE_DATA"] = str(model_dir / "phonemizer")
    sys.path.insert(0, str(model_dir / "code"))
    from tiny_voca.infer import load_model, speak_text

    started = time.perf_counter()
    model = load_model(str(model_dir / "tiny-voca-arabic-code-switching.pt"))
    load_seconds = time.perf_counter() - started
    print(f"model loaded in {load_seconds:.1f}s")

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for voice in voices:
        for number, (name, original) in enumerate(PASSAGES, start=1):
            text = prepare_for_speech(original)
            started = time.perf_counter()
            wave, spoken = speak_text(model, text, voice, speed=args.speed, seed=0)
            seconds = time.perf_counter() - started
            path = args.output / f"{voice}_{number}_{name}.wav"
            sf.write(str(path), wave, SAMPLE_RATE)
            audio_seconds = len(wave) / SAMPLE_RATE
            rows.append({"voice": voice, "file": path.name, "case": name, "prepared_text": text,
                         "spoken_form": str(spoken), "synthesis_seconds": round(seconds, 2),
                         "audio_seconds": round(audio_seconds, 2),
                         "real_time_factor": round(seconds / audio_seconds, 3) if audio_seconds else None})
            print(f"{path.name}: {audio_seconds:.1f}s audio in {seconds:.2f}s")
    report = {"model": REPO_ID, "load_seconds": round(load_seconds, 1), "speed": args.speed, "rows": rows}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
