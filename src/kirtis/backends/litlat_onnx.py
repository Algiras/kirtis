"""LitLat-BERT ONNX joint character-attention accentuator + 804-tag morphological backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..morphology import parse_pos_label
from ..phonology import MARKS, valid_stress_cell, word_key


def _require_neural_deps() -> tuple[Any, Any, Any, Any]:
    try:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise ImportError(
            "LitLatOnnxBackend requires optional `[neural]` dependencies. "
            "Install with: pip install 'kirtis[neural]'"
        ) from exc
    return np, ort, snapshot_download, PreTrainedTokenizerFast


class LitLatOnnxBackend:
    """ONNX Runtime wrapper for `alexbalandi/litlat-bert-lithuanian-accentuator`."""

    MODEL_ID = "alexbalandi/litlat-bert-lithuanian-accentuator"
    name = "litlat_onnx"

    def __init__(self, model_id: str | None = None, *, local_files_only: bool | None = None) -> None:
        np, ort, snapshot_download, PreTrainedTokenizerFast = _require_neural_deps()
        self._np = np
        self.model_id = model_id or self.MODEL_ID
        local_only = self._has_local_cache() if local_files_only is None else local_files_only
        snap = Path(
            snapshot_download(
                self.model_id,
                allow_patterns=[
                    "joint.onnx",
                    "joint.meta.json",
                    "labels.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "sentencepiece.bpe.model",
                    "special_tokens_map.json",
                ],
                local_files_only=local_only,
            )
        )
        self.meta = json.loads((snap / "joint.meta.json").read_text(encoding="utf-8"))
        self.labels: list[str] = list(self.meta["labels"])
        self.parsed_labels = [parse_pos_label(lbl) for lbl in self.labels]
        self.char_vocab: dict[str, int] = dict(self.meta["char_vocab"])
        self.max_chars: int = int(self.meta.get("max_chars", 30))
        self.max_subwords: int = int(self.meta.get("max_subwords", 128))
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(snap / "tokenizer.json"),
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            sep_token="</s>",
            pad_token="<pad>",
            cls_token="<s>",
            mask_token="<mask>",
        )
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 2
        sess_opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(snap / "joint.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _has_local_cache() -> bool:
        hub = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--alexbalandi--litlat-bert-lithuanian-accentuator"
            / "snapshots"
        )
        return hub.exists() and any(p.joinpath("joint.onnx").exists() for p in hub.iterdir() if p.is_dir())

    def _softmax(self, vec: Any) -> Any:
        np = self._np
        arr = np.asarray(vec, dtype=np.float64)
        arr = arr - np.max(arr, axis=-1, keepdims=True)
        exp = np.exp(arr)
        return exp / np.sum(exp, axis=-1, keepdims=True)

    def predict_tokens(self, tokens: list[str]) -> list[dict[str, Any]]:
        np = self._np
        if not tokens:
            return []
        encoded_check = self.tokenizer([tokens], is_split_into_words=True, truncation=False)
        if len(encoded_check["input_ids"][0]) > self.max_subwords - 4 and len(tokens) > 1:
            mid = len(tokens) // 2
            return self.predict_tokens(tokens[:mid]) + self.predict_tokens(tokens[mid:])

        encoded = self.tokenizer(
            [tokens],
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=self.max_subwords,
            return_tensors="np",
        )
        word_ids = list(encoded.word_ids(batch_index=0))
        n_tok = len(tokens)
        first = np.full((1, n_tok), -1, dtype=np.int64)
        last = np.full((1, n_tok), -1, dtype=np.int64)
        for sw_idx, wid in enumerate(word_ids):
            if wid is None or wid < 0 or wid >= n_tok:
                continue
            if first[0, wid] == -1:
                first[0, wid] = sw_idx
            last[0, wid] = sw_idx

        char_ids = np.zeros((1, n_tok, self.max_chars), dtype=np.int64)
        for ti, tok in enumerate(tokens):
            chars = word_key(tok)
            for ci, ch in enumerate(chars[: self.max_chars]):
                char_ids[0, ti, ci] = self.char_vocab.get(ch, 1)

        ort_inputs = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
            "char_ids": char_ids,
            "first_subword": np.maximum(first, 0),
            "last_subword": np.maximum(last, 0),
        }
        pos_logits, stress_logits, no_stress_logits = self.session.run(None, ort_inputs)

        results: list[dict[str, Any]] = []
        for ti, tok in enumerate(tokens):
            if first[0, ti] == -1:
                results.append(
                    {
                        "pos_label": "X",
                        "pos_conf": 0.0,
                        "pos_probs": np.zeros(len(self.labels)),
                        "no_stress_prob": 1.0,
                        "stress_probs": {},
                    }
                )
                continue
            p_probs = self._softmax(pos_logits[0, ti])
            best_pos = int(np.argmax(p_probs))
            pos_label = self.labels[best_pos]
            pos_conf = float(p_probs[best_pos])

            chars = word_key(tok)
            n_chars = min(len(chars), self.max_chars)
            valid_list: list[tuple[int, str]] = []
            valid_logits: list[float] = []
            for ci in range(n_chars):
                for mi, mark in enumerate(MARKS):
                    if valid_stress_cell(chars, ci, mark):
                        valid_list.append((ci, mark))
                        valid_logits.append(float(stress_logits[0, ti, ci, mi]))

            all_logits = valid_logits + [float(no_stress_logits[0, ti])]
            all_probs = self._softmax(np.asarray(all_logits, dtype=np.float64))
            no_stress_prob = float(all_probs[-1])
            stress_probs = {cell: float(prob) for cell, prob in zip(valid_list, all_probs[:-1], strict=False)}
            st_sum = sum(stress_probs.values())
            if st_sum > 0:
                stress_probs = {k: v / st_sum for k, v in stress_probs.items()}

            results.append(
                {
                    "pos_label": pos_label,
                    "pos_conf": pos_conf,
                    "pos_probs": p_probs,
                    "no_stress_prob": no_stress_prob,
                    "stress_probs": stress_probs,
                }
            )
        return results
