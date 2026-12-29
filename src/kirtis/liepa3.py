"""Transfer the stress encoded in LIEPA-3 PHON phrase annotations."""

from __future__ import annotations

from typing import Any

from .corpus.builder import decode_liepa3_stress
from .phonology import WORD_OR_NUM_RE, match_case, word_key
from .tts import pronunciation_record


def annotate_phon(text: str, phono: str) -> dict[str, Any] | None:
    """Align the PHON word separators with a transcript, preserving unknown stress.

    The SAMPA-style tier comes from the source corpus. The decoded accent and
    Kirtis IPA are derived labels. For mismatched word counts, abstain on the
    whole phrase instead of shifting labels onto the following words.
    """
    spans = list(WORD_OR_NUM_RE.finditer(text))
    words = [chunk.strip() for chunk in phono.split("+") if chunk.strip() not in ("", "_")]
    if not spans or len(words) != len(spans):
        return None

    chunks: list[str] = []
    end = 0
    for span, codes in zip(spans, words, strict=True):
        raw = span.group()
        marked = decode_liepa3_stress(raw, codes.replace("-", " "))
        chunks.append(text[end:span.start()])
        chunks.append(match_case(raw, marked) if marked and word_key(marked) == word_key(raw) else raw)
        end = span.end()
    chunks.append(text[end:])
    return pronunciation_record(text, "".join(chunks), source="liepa-3:phono:decoded")
