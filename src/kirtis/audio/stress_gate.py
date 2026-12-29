"""Strict admission of a synthesized take against precomputed Kirtis targets.

Pass the returned expectations' text to ltstress check (without --annotate).
Only an accept decision is eligible for output or training.
"""
from __future__ import annotations

from ..phonology import normalize_kirtis, strip_kirtis
from ..tts import pronunciation_record


def expectations(take_id: str, marked_words: list[str]) -> dict:
    """Freeze targets before synthesis from [t.kirtis for t in result.tokens]."""
    text = " ".join(marked_words)
    record = pronunciation_record(strip_kirtis(text), text, source="kirtis")
    words = record["tokens"]
    if not take_id or not words or len(words) != len(marked_words):
        raise ValueError("Expected a take ID and one Kirtis token per word")
    return {"id": take_id, "text": text, "targets": words}


def evaluate_take(plan: dict, report: dict) -> dict:
    """Reject explicit mismatches. Missing or uncertain evidence blocks acceptance."""
    expected = plan["targets"]
    observed = report.get("words") or []
    if (not expected or report.get("error") or report.get("id") != plan["id"]
            or report.get("format") != "ltstress-check-1" or len(observed) != len(expected)):
        return {"id": plan["id"], "decision": "review", "reason": "invalid_report", "words": []}

    results = []
    for i, (target, hit) in enumerate(zip(expected, observed, strict=True)):
        form = target["accented"]
        heard = hit.get("best_form")
        result, reason = "review", hit.get("reason") or "inconclusive"
        if hit.get("i") != i or normalize_kirtis(hit.get("word") or "") != form:
            reason = "wrong_target"
        elif hit.get("verdict") == "mismatch":
            result, reason = "reject", hit.get("kind") or "mismatch"
        elif target["stress_syllable"] is None or not target["accent"]:
            reason = "missing_expectation"
        elif hit.get("verdict") == "match" and heard:
            if normalize_kirtis(heard).casefold() == form.casefold():
                result, reason = "accept", "match"
            else:
                reason = "inconsistent_match"
        results.append({"index": i, "expected": form, "syllable": target["stress_syllable"],
                        "accent": target["accent"], "heard": heard, "decision": result,
                        "reason": reason})
    decisions = {w["decision"] for w in results}
    decision = "reject" if "reject" in decisions else "review" if "review" in decisions else "accept"
    return {"id": plan["id"], "decision": decision, "words": results}
