"""Pluggable Lithuanian accentuation backends (neural & lexicon-only)."""

from .banano import BananoBackend
from .base import BackendPrediction, StressBackend, has_neural_deps
from .lexicon_only import LexiconBackend
from .litlat_onnx import LitLatOnnxBackend

__all__ = [
    "BackendPrediction",
    "StressBackend",
    "BananoBackend",
    "LexiconBackend",
    "LitLatOnnxBackend",
    "has_neural_deps",
]
