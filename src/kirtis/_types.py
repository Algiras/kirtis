"""Typed data structures shared across `kirtis` modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class StressCell:
    """Single Lithuanian stress placement in 0-based NFC base-character coordinates."""

    char_index: int
    mark: str  # "\u0300" (grave/short), "\u0301" (acute), "\u0303" (tilde)
    accent: str  # "short" | "acute" | "tilde"


@dataclass(frozen=True)
class ValidationIssue:
    """Explanation for why a stress mark placement violates Lithuanian phonology."""

    word: str
    code: str
    message: str


@dataclass(frozen=True)
class TokenStress:
    """Per-token prediction and disambiguation metadata."""

    word: str
    kirtis: str
    key: str
    changed: bool
    source: str
    confidence: float
    agreed: bool
    tts_hint: str
    syllables: list[str]
    ipa: str
    homograph: bool = False
    distinguishable_morph: bool = False
    lemma: str | None = None
    variants: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""
    # The spelling has readings that grammar cannot separate, so `kirtis` is a guess between `variants`
    ambiguous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AccentResult:
    """Full result of accentuating text with `KirtisEngine`."""

    original: str
    text: str
    tokens: list[TokenStress]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "text": self.text,
            "tokens": [t.to_dict() for t in self.tokens],
            "stats": dict(self.stats),
        }


@dataclass(frozen=True)
class AdversarialTarget:
    """Expected stress vs plausible mis-stress trap for TTS prompting & audio QA."""

    word: str
    key: str
    expected_kirtis: str
    tts_hint: str
    caps_cue: str
    ipa: str
    trap_kirtis: str
    trap_caps: str
    source: str
    homograph: bool = False
    variants: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdversarialAuditPlan:
    """Sentence-aware pronunciation watchlist, TTS hints, and contrastive judge guide."""

    targets: list[AdversarialTarget]
    stress_hints: dict[str, str]
    sentence_stress_hints: list[dict[str, str]]
    adversarial_guide: str
    accented_sentences: list[str]
    sentence_results: list[dict[str, Any]] = field(default_factory=list)
    # Words whose readings grammar cannot separate: `{word, key, predicted, readings}`, never a target
    ambiguous: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": [t.to_dict() for t in self.targets],
            "stress_hints": dict(self.stress_hints),
            "sentence_stress_hints": [dict(m) for m in self.sentence_stress_hints],
            "adversarial_guide": self.adversarial_guide,
            "accented_sentences": list(self.accented_sentences),
            "sentence_results": list(self.sentence_results),
            "ambiguous": list(self.ambiguous),
        }


@dataclass(frozen=True)
class WordAudioVerdict:
    """Word-level alignment, acoustic prominence, and judge status in `(text, audio)` verification."""

    index: int
    word: str
    expected_kirtis: str
    caps_cue: str
    tts_hint: str
    ipa: str
    expected_syllable: int | None
    syllable_count: int
    start: float | None
    end: float | None
    status: str  # "ok" | "suspicious" | "mismatch" | "monosyllabic" | "unaligned"
    acoustic: dict[str, Any] = field(default_factory=dict)
    judge_issue: dict[str, Any] | None = None
    ctc_heard: str | None = None
    homograph: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioVerifyResult:
    """Complete result of matching expected Lithuanian stress against spoken audio."""

    text: str
    accented_text: str
    audio_path: str
    duration_sec: float
    alignment_method: str
    ctc_cer: float | None
    ctc_transcript: str
    passed: bool
    summary: dict[str, int]
    words: list[WordAudioVerdict]
    judge: dict[str, Any] | None = None
    adversarial_guide: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "accented_text": self.accented_text,
            "audio_path": self.audio_path,
            "duration_sec": self.duration_sec,
            "alignment_method": self.alignment_method,
            "ctc_cer": self.ctc_cer,
            "ctc_transcript": self.ctc_transcript,
            "passed": self.passed,
            "summary": dict(self.summary),
            "words": [w.to_dict() for w in self.words],
            "judge": self.judge,
            "adversarial_guide": self.adversarial_guide,
        }
