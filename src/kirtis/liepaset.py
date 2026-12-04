"""Read phrases of the LIEPA speech-synthesis voices as a second-tool stress reference.

`meldynamics/liepa-tts` (CC BY 4.0) holds the prompts four speakers read for the Vilnius University
LIEPA synthesizer, with stress reconstructed by that synthesizer's text processor and partly
corrected by listening. The stress is not hand-verified, and a word left without a mark is valid
there, so this is an *agreement* reference scored on marked words only. Its text is independent
of `meldynamics/lt-stressed-corpus` and its stress comes from a different tool than that corpus's.

Only the text columns are fetched (a few megabytes); the audio is never downloaded. Fetching needs
the `corpus` extra (`huggingface-hub`, `pyarrow`); reading a cached file needs nothing.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from .morphology import default_cache_dir
from .phonology import TOKEN_RE, normalize_kirtis, stress_of, validate_kirtis, word_key

LIEPA_SOURCE: dict[str, Any] = {
    "id": "liepa-tts",
    "title": "LIEPA TTS",
    "repo": "meldynamics/liepa-tts",
    "url": "https://huggingface.co/datasets/meldynamics/liepa-tts",
    "licence": "CC BY 4.0",
    "attribution": "Vilnius University and the LIEPA project (recordings, synthesis resources, source annotations); "
    "MEL DYNAMICS, meldynamics/liepa-tts (structured edition, transcript repairs, stress representations)",
    "stress": "Variant A: reconstructed by the LIEPA synthesizer's text processor (phonology_engine), with listener-confirmed "
    "corrections on a subset; not hand-verified. Words without a mark are valid and are not scored.",
}
TEXT_COLUMNS = ("transcription", "text_stressed_unicode_a", "fullname", "filename")
PARQUET_FILES = ("data/test-00000-of-00001.parquet", *(f"data/train-0000{i}-of-00004.parquet" for i in range(4)))
_ACUTE, _GRAVE = "́", "̀"


def to_standard_notation(form: str) -> str:
    """Rewrite LIEPA's acute on a short `i`/`u` (`dírba`, `púlti`) as the standard grave (`dìrba`, `pùlti`).

    LIEPA marks the first element of a mixed diphthong with an acute whatever the vowel; standard
    notation uses a grave on `i` and `u` there. The form is changed only if it is illegal as written
    and legal after the swap, so every other mark is left exactly as the source has it.
    """
    norm = normalize_kirtis(form)
    if not validate_kirtis(norm):
        return norm
    chars = list(unicodedata.normalize("NFD", norm))
    for i in range(1, len(chars)):
        if chars[i] == _ACUTE and chars[i - 1].lower() in ("i", "u"):
            chars[i] = _GRAVE
            fixed = normalize_kirtis(unicodedata.normalize("NFC", "".join(chars)))
            return fixed if not validate_kirtis(fixed) else norm
    return norm


def liepa_cache_dir() -> Path:
    return default_cache_dir() / "sources" / "liepa_tts"


def fetch_liepa_text(dest: Path | None = None) -> Path:
    """Write the text columns of every recording to a JSON-lines file, reading no audio."""
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Fetching LIEPA text needs the corpus extra: pip install 'kirtis[corpus]'") from exc
    target = dest or (liepa_cache_dir() / "liepa_tts_text.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for name in PARQUET_FILES:
            with fs.open(f"datasets/{LIEPA_SOURCE['repo']}/{name}", "rb", block_size=4 * 1024 * 1024) as fh:
                table = pq.ParquetFile(fh).read(columns=list(TEXT_COLUMNS))
            for row in table.to_pylist():
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(target)
    return target


def _alpha_words(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(normalize_kirtis(text or "")) if t and t[0].isalpha()]


def phrase_words(row: dict[str, Any]) -> tuple[list[str], list[str]] | None:
    """`(plain words, reference words)` of one recording, or None when the two texts do not line up."""
    plain = _alpha_words(str(row.get("transcription") or ""))
    ref = _alpha_words(str(row.get("text_stressed_unicode_a") or ""))
    if not plain or len(plain) != len(ref) or any(word_key(p) != word_key(r) for p, r in zip(plain, ref, strict=False)):
        return None
    out: list[str] = []
    for word, form in zip(plain, ref, strict=False):
        std = to_standard_notation(form)
        # A mark that is still illegal after the notation change is dropped: the word is then not scored.
        out.append(word if stress_of(std) is not None and validate_kirtis(std) else std)
    return plain, out


def load_liepa_phrases(path: Path | None = None, *, download: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Unique phrases as `{"text", "words", "reference"}` rows, plus counts describing what was read.

    The four speakers read the same prompts, so recordings are merged by their word sequence. Where
    speakers' stress differs for a word, the mark is dropped for that word (it is then not scored).
    """
    src = path or (liepa_cache_dir() / "liepa_tts_text.jsonl")
    if not src.is_file():
        if path is not None or not download:
            raise FileNotFoundError(f"{src} is missing")
        src = fetch_liepa_text(src)

    merged: dict[tuple[str, ...], dict[str, Any]] = {}
    recordings = misaligned = 0
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            recordings += 1
            row = json.loads(line)
            parsed = phrase_words(row)
            if parsed is None:
                misaligned += 1
                continue
            plain, ref = parsed
            key = tuple(word_key(w) for w in plain)
            cur = merged.get(key)
            if cur is None:
                merged[key] = {"text": " ".join(str(row["transcription"]).split()), "words": plain, "reference": ref, "conflicts": 0}
                continue
            for i, form in enumerate(ref):
                old = cur["reference"][i]
                if stress_of(old) is None:
                    continue
                if stress_of(form) is not None and form.casefold() != old.casefold():
                    cur["reference"][i] = cur["words"][i]  # speakers disagree: leave the word unscored
                    cur["conflicts"] += 1
    phrases = list(merged.values())
    stats = {
        **{k: LIEPA_SOURCE[k] for k in ("id", "title", "repo", "url", "licence", "attribution", "stress")},
        "recordings": recordings,
        "recordings_misaligned": misaligned,
        "unique_phrases": len(phrases),
        "words": sum(len(p["words"]) for p in phrases),
        "words_marked": sum(1 for p in phrases for f in p["reference"] if stress_of(f) is not None),
        "words_unmarked_after_speaker_conflict": sum(p["conflicts"] for p in phrases),
    }
    return phrases, stats
