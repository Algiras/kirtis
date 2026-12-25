"""kirtis: Lithuanian accentuation (kirčiavimas), phonology, morphology, IPA, and audio stress verification."""

from __future__ import annotations

from ._types import (
    AccentResult,
    AdversarialAuditPlan,
    AdversarialTarget,
    AudioVerifyResult,
    TokenStress,
    ValidationIssue,
    WordAudioVerdict,
)
from .adversarial import build_adversarial_audit, pick_adversarial_trap
from .audio.verify import verify_audio
from .engine import KirtisEngine, UserLexicon, fuse_stress_distributions
from .engine import (
    SotaKirtisEngine as SotaKirtisEngine,  # deprecated alias, importable but not advertised
)
from .morphology import HOMOGRAPH_PARADIGMS, MorphLexicon, MorphLexiconStore
from .phonology import (
    ACUTE,
    GRAVE,
    TILDE,
    apply_stress,
    kirtis_to_tts_hint,
    mark_word,
    normalize_kirtis,
    nucleus_groups,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    syllabify,
    syllable_caps_cue,
    text_to_ipa,
    valid_stress_cell,
    valid_stress_cells,
    validate_kirtis,
    word_key,
    word_to_ipa,
)

__version__ = "0.1.0"


def accentuate(
    text: str,
    *,
    mode: str = "auto",
    lexicon_db: str | None = None,
    user_lexicon: dict[str, str] | str | None = None,
    overrides: bool = True,
) -> str:
    """Convenience one-liner to accentuate Lithuanian text using `KirtisEngine`."""
    return KirtisEngine(
        mode=mode,
        lexicon_db=lexicon_db,
        user_lexicon=user_lexicon,
        overrides=overrides,
    ).accentuate_text(text)


def predict(
    text: str,
    *,
    mode: str = "auto",
    lexicon_db: str | None = None,
    user_lexicon: dict[str, str] | str | None = None,
    overrides: bool = True,
) -> AccentResult:
    """Convenience helper returning full token stress, syllabification, IPA, and confidences."""
    return KirtisEngine(
        mode=mode,
        lexicon_db=lexicon_db,
        user_lexicon=user_lexicon,
        overrides=overrides,
    ).accentuate(text)


__all__ = [
    "__version__",
    "ACUTE",
    "GRAVE",
    "TILDE",
    "AccentResult",
    "AdversarialAuditPlan",
    "AdversarialTarget",
    "AudioVerifyResult",
    "HOMOGRAPH_PARADIGMS",
    "KirtisEngine",
    "MorphLexicon",
    "MorphLexiconStore",
    "TokenStress",
    "UserLexicon",
    "ValidationIssue",
    "WordAudioVerdict",
    "accentuate",
    "apply_stress",
    "build_adversarial_audit",
    "fuse_stress_distributions",
    "kirtis_to_tts_hint",
    "mark_word",
    "normalize_kirtis",
    "nucleus_groups",
    "pick_adversarial_trap",
    "predict",
    "should_skip_stress",
    "stress_of",
    "strip_kirtis",
    "syllabify",
    "syllable_caps_cue",
    "text_to_ipa",
    "valid_stress_cell",
    "valid_stress_cells",
    "validate_kirtis",
    "verify_audio",
    "word_key",
    "word_to_ipa",
]
