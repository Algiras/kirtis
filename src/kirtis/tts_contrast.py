"""Build and check same-text Lithuanian pronunciation contrasts."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .adversarial import pick_adversarial_trap
from .phonology import apply_stress, match_case, normalize_kirtis, valid_stress_cells, word_key
from .tts import pronunciation_record


def _form_key(form: str) -> str:
    return normalize_kirtis(form).casefold()


def contrast_pair(record: dict[str, Any], index: int, *, kind: str = "stress_position") -> dict[str, Any] | None:
    """Change one source-marked word while preserving spelling and all other labels."""
    original = record["tokens"][index]
    if original["stress_nucleus"] is None:
        return None
    plain, correct = original["text"], original["accented"]
    accepted = {_form_key(form) for form in [correct, *original["alternatives"]]}
    trap = pick_adversarial_trap(plain, correct)
    forms = [trap] if trap else []
    forms.extend(
        match_case(plain, apply_stress(plain, pos, mark))
        for pos, mark in sorted(valid_stress_cells(plain))
    )
    for rejected in dict.fromkeys(forms):
        if _form_key(rejected) in accepted:
            continue
        alternate = pronunciation_record(plain, rejected, source="synthetic_contrast")["tokens"][0]
        if alternate["stress_nucleus"] is None:
            continue
        actual = "stress_position" if alternate["stress_nucleus"] != original["stress_nucleus"] else "pitch_accent"
        if actual != kind or (kind == "pitch_accent" and alternate["accent"] == original["accent"]):
            continue
        alternate.update(start=original["start"], end=original["end"])
        tokens = list(record["tokens"])
        tokens[index] = alternate
        text = record["normalized_text"]
        chunks: list[str] = []
        cursor = 0
        for token in tokens:
            chunks.extend((text[cursor:token["start"]], token["accented"]))
            cursor = token["end"]
        chunks.append(text[cursor:])
        contrast = dict(record, tokens=tokens, accented_text="".join(chunks))
        contrast.pop("audio", None)
        return {
            "id": f"{record['id']}:{original['start']}:{kind}",
            "kind": kind,
            "target_index": index,
            "preferred": record,
            "contrast": contrast,
            "training_status": "candidate",
        }
    return None


def source_pairs(records: list[dict[str, Any]], *, kind: str = "stress_position") -> Iterator[dict[str, Any]]:
    """One pair per group, abstaining if aligned recordings disagree on the whole pronunciation."""
    references: dict[str, dict[str, Any]] = {}
    disputed: set[str] = set()
    for rec in records:
        group = rec["group"]
        old = references.setdefault(group, rec)
        if _form_key(old["accented_text"]) != _form_key(rec["accented_text"]):
            disputed.add(group)

    used_words: set[str] = set()
    for group, record in references.items():
        if group in disputed:
            continue
        for index, token in enumerate(record["tokens"]):
            key = token["text"].casefold()
            if key in used_words or token["nucleus_count"] < 2:
                continue
            pair = contrast_pair(record, index, kind=kind)
            if pair is not None:
                used_words.add(key)
                yield pair
                break


def pair_verdict(
    pair: dict[str, Any], preferred_report: dict[str, Any], contrast_report: dict[str, Any],
) -> str:
    """Screen a pair from independent acoustics against the same source reference in both arms."""
    index: int = pair["target_index"]
    original = pair["preferred"]["tokens"][index]
    rejected = pair["contrast"]["tokens"][index]
    preferred_forms = {_form_key(f) for f in [original["accented"], *original["alternatives"]]}

    def target(report: dict[str, Any]) -> dict[str, Any] | None:
        words: list[dict[str, Any]] = report.get("words", [])
        if report.get("error") or len(words) != len(pair["preferred"]["tokens"]):
            return None
        word = words[index]
        # Verify the full spelling sequence before trusting the ordinal of a repeated word.
        expected = pair["preferred"]["tokens"]
        if any(word_key(observed["word"]) != word_key(token["text"])
               for observed, token in zip(words, expected, strict=True)):
            return None
        if word.get("i") != index or word.get("t0") is None or word.get("t1") is None or word["t0"] >= word["t1"]:
            return None
        return word

    positive, negative = target(preferred_report), target(contrast_report)
    if not positive or not negative or any(w["verdict"] == "unclear" for w in (positive, negative)):
        return "unscored"
    if _form_key(positive.get("best_form") or "") not in preferred_forms:
        return "reference_not_realized"
    if (
        negative["verdict"] != "mismatch"
        or negative.get("kind") != pair["kind"]
        or _form_key(negative.get("best_form") or "") != _form_key(rejected["accented"])
    ):
        return "contrast_not_realized"
    return "supported"
