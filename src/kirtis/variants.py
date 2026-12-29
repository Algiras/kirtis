"""Accepted stress variants for scoring: which other stress a standard dictionary allows for a word.

Used by the benchmark only. The engine, its lexicon and its overrides never read this data.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .phonology import normalize_kirtis, strip_kirtis, word_key

ACCEPTED = "accepted"
ATTESTED = "attested"
# Sources that describe today's standard language. LKŽ also records historical and dialect usage,
# so a form found only there is `attested` and earns no credit.
STANDARD_SOURCES = frozenset({"DŽ", "BŽ"})


def _form_key(form: str) -> str:
    return normalize_kirtis(form).casefold()


class VariantTable:
    """Stress variants by spelling.

    Each entry covers one lemma. Its `forms` map a spelling to a list of *cells*: the forms that are
    interchangeable in one grammatical slot (`"audra": [["audrà", "áudra"]]`). A cell with one
    form is a slot without a variant. A prediction is matched only when it is in every cell that
    holds the reference form: if the reference could also be a case, or another word, where the
    other stress is wrong, there is no match.
    """

    def __init__(self, entries: Iterable[dict[str, Any]]) -> None:
        self._cells: dict[str, dict[str, list[frozenset[str]]]] = {ACCEPTED: {}, ATTESTED: {}}
        for entry in entries:
            status = entry["status"]
            if status not in self._cells:
                raise ValueError(f"{entry.get('lemma')}: unknown status {status!r}")
            if status == ACCEPTED and not STANDARD_SOURCES & {s["dictionary"] for s in entry["sources"]}:
                raise ValueError(f"{entry.get('lemma')}: an accepted variant needs DŽ or BŽ as a source")
            for spelling, cells in entry["forms"].items():
                for cell in cells:
                    if any(strip_kirtis(form) != spelling for form in cell):
                        raise ValueError(f"{entry.get('lemma')}: {cell} is not spelled {spelling!r}")
                    self._cells[status].setdefault(word_key(spelling), []).append(frozenset(map(_form_key, cell)))

    def match(self, word: str, pred: str, reference: str) -> str | None:
        """`"accepted"` or `"attested"` when `pred` is a listed variant of `reference`, else None."""
        p, r = _form_key(pred), _form_key(reference)
        if p == r:
            return None
        for status in (ACCEPTED, ATTESTED):
            holding = [cell for cell in self._cells[status].get(word_key(word), ()) if r in cell]
            if holding and all(p in cell for cell in holding):
                return status
        return None


def load_variants(path: Path) -> tuple[VariantTable, dict[str, Any]]:
    """Read a variant file and return `(table, the whole document)`."""
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return VariantTable(doc["entries"]), doc


def estimate_full_credit(
    credited: Mapping[str, int], sample: Mapping[str, Iterable[str]], population: int, *, n_boot: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Estimate how many tokens would be credited if every word in the pool had been looked up.

    `credited` counts credited tokens by spelling, `sample` maps each randomly drawn lemma to its
    spellings, and `population` is the number of lemmas it was drawn from. Credit outside the sample
    is counted as it is; credit in the sample is scaled up. The 95% interval resamples lemmas.
    """
    per_lemma = [sum(credited.get(word_key(w), 0) for w in words) for words in sample.values()]
    outside = sum(credited.values()) - sum(per_lemma)
    scale = population / len(per_lemma)
    rng = random.Random(seed)
    totals = sorted(outside + scale * sum(rng.choices(per_lemma, k=len(per_lemma))) for _ in range(n_boot))
    return {
        "credited_in_sample": sum(per_lemma),
        "tokens": round(outside + scale * sum(per_lemma)),
        "ci95": [round(totals[int(0.025 * n_boot)]), round(totals[int(0.975 * n_boot) - 1])],
    }
