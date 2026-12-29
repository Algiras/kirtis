"""Banano-kirtis-v2 XLM-RoBERTa-large syllable + pitch-accent token classifier backend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..phonology import (
    ACC_NAMES,
    apply_stress,
    mark_word,
    match_case,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    valid_stress_cell,
)


def stress_distribution(word: str, probs: Sequence[float]) -> dict[str, Any]:
    clean = strip_kirtis(word)
    cells: dict[tuple[int, str], float] = {}
    for cls_id in range(1, len(probs)):
        prob = float(probs[cls_id])
        if prob < 1e-6:
            continue
        syl, acc = divmod(cls_id - 1, len(ACC_NAMES))
        stress = stress_of(mark_word(clean, syl, ACC_NAMES[acc]))
        if stress and valid_stress_cell(clean, *stress):
            cells[stress] = cells.get(stress, 0.0) + prob
    mass = sum(cells.values())
    if mass:
        cells = {cell: prob / mass for cell, prob in cells.items()}
    return {"no_stress_prob": float(probs[0]), "stress_probs": cells}


def decode_word(word: str, distribution: dict[str, Any]) -> tuple[str, float]:
    clean = strip_kirtis(word)
    no_stress = float(distribution["no_stress_prob"])
    cells = distribution["stress_probs"]
    if should_skip_stress(clean) or no_stress > 0.5 or not cells:
        return clean, no_stress
    cell, confidence = max(cells.items(), key=lambda item: item[1])
    return match_case(clean, apply_stress(clean, *cell)), float(confidence)


def _require_torch_transformers() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "BananoBackend requires optional `[neural]` dependencies. "
            "Install with: pip install 'kirtis[neural]'"
        ) from exc
    return torch, AutoModelForTokenClassification, AutoTokenizer


class BananoBackend:
    """PyTorch wrapper for `kristijonas/banano-kirtis-v2` with CPU/MPS/CUDA support."""

    MODEL_ID = "kristijonas/banano-kirtis-v2"
    name = "banano_v2"

    def __init__(self, model_id: str | None = None, *, device: str | None = None) -> None:
        torch, AutoModelForTokenClassification, AutoTokenizer = _require_torch_transformers()
        self.torch = torch
        self.model_id = model_id or self.MODEL_ID
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        if device is not None:
            chosen = device
        elif torch.cuda.is_available():
            chosen = "cuda"
        elif torch.backends.mps.is_available():
            chosen = "mps"
        else:
            chosen = "cpu"

        self.device = chosen
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_id).eval()
        if self.device != "cpu":
            try:
                self.model = self.model.to(self.device)
                if self.device == "mps":
                    self.predict_tokens(["Labas", "."])
            except Exception:
                self.device = "cpu"
                self.model = self.model.to("cpu")

    def predict_tokens(self, tokens: list[str]) -> list[dict[str, Any]]:
        if not tokens:
            return []
        if len(tokens) > 90:
            out: list[dict[str, Any]] = []
            for start in range(0, len(tokens), 90):
                out.extend(self.predict_tokens(tokens[start : start + 90]))
            return out

        enc = self.tokenizer(
            [tokens], is_split_into_words=True, truncation=True, max_length=256, return_tensors="pt"
        )
        enc_dev = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = self.model(**enc_dev).logits[0].float().cpu()
        probs_tensor = self.torch.softmax(logits, dim=-1).numpy()

        first: dict[int, int] = {}
        for sw_idx, wid in enumerate(enc.word_ids(0)):
            if wid is not None and wid not in first:
                first[wid] = sw_idx

        results: list[dict[str, Any]] = []
        for i, tok in enumerate(tokens):
            sw = first.get(i)
            if sw is None or not tok or not tok[0].isalpha():
                results.append({"no_stress_prob": 1.0, "stress_probs": {}})
                continue
            results.append(stress_distribution(tok, probs_tensor[sw]))
        return results
