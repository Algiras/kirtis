"""Backend protocol & capability detection for pluggable accentuation models."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class BackendPrediction:
    """Normalized per-token prediction returned by any stress backend."""

    no_stress_prob: float
    stress_probs: dict[tuple[int, str], float] = field(default_factory=dict)
    pos_label: str = "X"
    pos_conf: float = 0.0
    pos_probs: list[float] | Any = field(default_factory=list)


class StressBackend(Protocol):
    """Protocol implemented by all `kirtis` accentuation backends."""

    name: str

    def predict_tokens(self, tokens: list[str]) -> list[dict[str, Any]]:
        """Predict per-token stress distributions (and optional morph distributions)."""
        ...


def has_neural_deps() -> bool:
    """True when all optional `[neural]` libraries are importable."""
    required = ("torch", "transformers", "onnxruntime", "huggingface_hub", "numpy")
    return all(importlib.util.find_spec(mod) is not None for mod in required)
