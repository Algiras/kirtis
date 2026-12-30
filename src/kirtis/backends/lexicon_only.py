"""Zero-dependency lexicon + phonology fallback backend (runs without torch/onnx/transformers)."""

from __future__ import annotations

from typing import Any

from ..morphology import HOMOGRAPH_PARADIGMS, MorphLexicon
from ..phonology import (
    ACUTE,
    TILDE,
    VOW,
    nucleus_groups,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    valid_stress_cell,
    valid_stress_cells,
    word_key,
)


class LexiconBackend:
    """Fast pure-Python stress backend backed by `MorphLexicon` + phonological defaults."""

    name = "lexicon_only"

    def __init__(self, morph_lexicon: MorphLexicon | None = None) -> None:
        self.morph_lexicon = morph_lexicon or MorphLexicon()
        self.parsed_labels: list[tuple[str, dict[str, str]]] = []

    def _heuristic_cell(self, word: str) -> tuple[int, str] | None:
        w = word_key(word)
        cells = sorted(valid_stress_cells(w))
        if not cells:
            return None
        groups = nucleus_groups(w)
        if not groups:
            return cells[0]
        # Penultimate acute/tilde preference on polysyllables as a lightweight statistical fallback
        target_syl = max(0, len(groups) - 2) if len(groups) >= 2 else 0
        g = groups[target_syl]
        for pos, mark in cells:
            if pos in g and mark in (ACUTE, TILDE):
                return (pos, mark)
        for pos, mark in cells:
            if pos in g:
                return (pos, mark)
        for pos, mark in cells:
            if w[pos : pos + 1] in VOW:
                return (pos, mark)
        return cells[0]

    def predict_tokens(self, tokens: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for tok in tokens:
            if not tok or not tok[0].isalpha() or should_skip_stress(tok):
                results.append(
                    {
                        "pos_label": "X",
                        "pos_conf": 0.0,
                        "pos_probs": [],
                        "no_stress_prob": 1.0,
                        "stress_probs": {},
                    }
                )
                continue
            clean = strip_kirtis(tok)
            key = word_key(clean)
            cells = sorted(valid_stress_cells(clean))
            stress_probs: dict[tuple[int, str], float] = {c: 0.02 for c in cells}

            stress_source = "lexicon_heuristic"
            entry = self.morph_lexicon.lookup(clean)
            if entry:
                total = max(1, int(entry.get("total_count") or 1))
                for var in entry.get("variants") or []:
                    st = stress_of(str(var.get("form") or ""))
                    if st and valid_stress_cell(clean, st[0], st[1]):
                        stress_probs[st] = max(stress_probs.get(st, 0.0), float(var.get("count", 1)) / total)
            elif key in HOMOGRAPH_PARADIGMS:
                c0 = HOMOGRAPH_PARADIGMS[key][0]
                st = stress_of(c0.form)
                if st and valid_stress_cell(clean, st[0], st[1]):
                    stress_probs[st] = 0.85
            elif (by_ending := self.morph_lexicon.ending_stress(clean)) is not None:
                # The rule decides, so its cell stays on top even when few words agree with it
                stress_probs[by_ending[0]] = max(by_ending[1], 0.03)
                stress_source = "ending_rule"
            else:
                heur = self._heuristic_cell(clean)
                if heur:
                    stress_probs[heur] = 0.65

            s_sum = sum(stress_probs.values())
            if s_sum > 0:
                stress_probs = {k: v / s_sum for k, v in stress_probs.items()}
            results.append(
                {
                    "pos_label": "X",
                    "pos_conf": 0.0,
                    "pos_probs": [],
                    "no_stress_prob": 0.05,
                    "stress_probs": stress_probs,
                    "stress_source": stress_source,
                }
            )
        return results
