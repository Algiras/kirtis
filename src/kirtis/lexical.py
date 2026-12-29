"""Context cues for homographs whose readings share their grammar (`data/lexical_homographs.json`).

The tagger gives both readings of such a word the same tags, so the choice rests on a reviewed default
(the reading most sentences have) and on short lists of neighbouring words that mark the other one.
"""

from __future__ import annotations

from typing import Any

from .phonology import word_key

NEAR_WINDOW = 3
# Confidence reported when a cue decides. A fixed value, not a calibrated probability.
CUE_CONFIDENCE = 0.95


def _hit(words: list[str], patterns: list[str]) -> bool:
    """True when any word equals a pattern, or starts with a pattern that ends in `*`."""
    return any(w.startswith(p[:-1]) if p.endswith("*") else w == p for w in words for p in patterns)


def cue_matches(cue: dict[str, Any], tokens: list[str], idx: int) -> bool:
    """Every condition of `cue` holds for the word at `tokens[idx]`.

    - `prev`: the words right before it end with one of these phrases ("ant", "iki pat")
    - `prev_number`: a number written in digits comes right before it ("2,5 metro")
    - `next`: the word right after it, with no punctuation between, matches one of these
    - `near`: one of these is within `NEAR_WINDOW` words on either side
    - `sentence`: one of these is anywhere in the sentence
    - `not_next_ending`: the word right after it does not end like this
    - `not_next`, `unless`: none of these comes right after it, or anywhere in the sentence
    """
    is_word = [bool(t) and t[0].isalpha() for t in tokens]
    before = [word_key(t) for t, w in zip(tokens[:idx], is_word[:idx], strict=True) if w]
    after = [word_key(t) for t, w in zip(tokens[idx + 1 :], is_word[idx + 1 :], strict=True) if w]
    nxt = [word_key(tokens[idx + 1])] if idx + 1 < len(tokens) and is_word[idx + 1] else []
    if "prev" in cue and not any(before[-len(p.split()) :] == p.split() for p in cue["prev"]):
        return False
    if cue.get("prev_number") and not (idx and tokens[idx - 1].isdigit()):
        return False
    if "next" in cue and not _hit(nxt, cue["next"]):
        return False
    if "near" in cue and not _hit(before[-NEAR_WINDOW:] + after[:NEAR_WINDOW], cue["near"]):
        return False
    if "sentence" in cue and not _hit(before + after, cue["sentence"]):
        return False
    if "not_next_ending" in cue and nxt and nxt[0].endswith(tuple(cue["not_next_ending"])):
        return False
    if "not_next" in cue and _hit(nxt, cue["not_next"]):
        return False
    return not ("unless" in cue and _hit(before + after, cue["unless"]))


def choose_reading(readings: list[dict[str, Any]], tokens: list[str], idx: int) -> tuple[dict[str, Any], bool, float] | None:
    """`(reading, decided by a cue, confidence)`, or None when the entry has no default."""
    for r in readings:
        if any(cue_matches(c, tokens, idx) for c in r.get("cues") or []):
            return r, True, CUE_CONFIDENCE
    for r in readings:
        if r.get("default"):
            return r, False, float(r["share"])
    return None
