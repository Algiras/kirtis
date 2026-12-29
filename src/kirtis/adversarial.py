"""Adversarial Lithuanian stress trap selection & contrastive TTS/audio QA guides."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from ._types import AdversarialAuditPlan, AdversarialTarget
from .phonology import (
    TILDE,
    kirtis_to_tts_hint,
    mark_word,
    match_case,
    nucleus_groups,
    stress_of,
    strip_kirtis,
    syllable_caps_cue,
    valid_stress_cell,
    word_key,
    word_to_ipa,
)

if TYPE_CHECKING:
    from .engine import KirtisEngine

INLINE_TTS_TAG_RE = re.compile(
    r"</?(?:speak|break|prosody|emphasis|say-as|phoneme|sub|audio|mark|p|s)\b[^>]*>"
    r"|<(?:short pause|long pause|pause|breath|sigh|yawn|whispers?|laughs?|softly|slowly)>"
    r"|\[(?!(?:\d{1,4}|pvz\.|past\.|red\.)\b)[^\]\n0-9]{1,40}\]",
    re.IGNORECASE,
)


def strip_tts_tags(text: str) -> str:
    """Remove SSML tags and inline stage cues while preserving numeric/editorial brackets."""
    cleaned = INLINE_TTS_TAG_RE.sub(" ", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return cleaned.strip()


def _is_legal_trap(clean: str, cand: str) -> bool:
    """True iff `cand` has a legal stress cell and avoids unrealistic tilde on short final endings."""
    st = stress_of(cand)
    if st is None or not valid_stress_cell(clean, st[0], st[1]):
        return False
    groups = nucleus_groups(clean)
    if groups and st[0] >= groups[-1][0] and st[1] == TILDE:
        low = clean.casefold()
        if low.endswith(("je", "se", "te", "si", "as", "is", "us", "es")):
            return False
        if low[-1:] in ("a", "e", "i", "u") and not low.endswith(("ai", "ei", "ui", "oi", "ie", "uo")):
            return False
    return True


def _legal_trap_accents(clean: str, syl_idx: int, groups: list[list[int]]) -> tuple[str, ...]:
    """Return phonologically realistic Lithuanian accent types for an adversarial trap syllable."""
    if syl_idx == len(groups) - 1:
        low = clean.casefold()
        if low.endswith(("je", "se", "te", "si", "as", "is", "us", "es")):
            return ("short",)
        if low[-1:] in ("a", "e", "i", "u") and not low.endswith(("ai", "ei", "ui", "oi", "ie", "uo")):
            return ("short",)
    return ("tilde", "acute", "short")


def pick_adversarial_trap(
    word: str,
    expected_kirtis: str,
    variants: list[dict[str, Any]] | None = None,
) -> str | None:
    """Pick the most plausible wrong-syllable or competing-stress trap for contrastive audio checks."""
    clean = strip_kirtis(word)
    exp_st = stress_of(expected_kirtis)
    if exp_st is None:
        return None
    groups = nucleus_groups(clean)
    variants = variants or []

    def _syl_of(pos: int) -> int:
        for idx, g in enumerate(groups):
            if g[0] <= pos <= g[-1]:
                return idx
        return -1

    exp_syl = _syl_of(exp_st[0])

    # 1. Competing attested variant on a different syllable
    for v in variants:
        vk = str(v.get("kirtis") or "")
        vst = stress_of(vk)
        if vst and vst != exp_st and _syl_of(vst[0]) != exp_syl and _is_legal_trap(clean, vk):
            return match_case(clean, vk)
    # 2. Competing attested variant on same syllable with different tone
    for v in variants:
        vk = str(v.get("kirtis") or "")
        vst = stress_of(vk)
        if vst and vst != exp_st and _is_legal_trap(clean, vk):
            return match_case(clean, vk)

    # 3. Adjacent stem syllable distractors, then remaining stem syllables, then legal ending stress
    if len(groups) >= 2:
        n = len(groups)
        cand_syls: list[int] = []
        for s in (exp_syl + 1, exp_syl - 1):
            if 0 <= s < n - 1 and s not in cand_syls and s != exp_syl:
                cand_syls.append(s)
        for s in range(n - 1):
            if s != exp_syl and s not in cand_syls:
                cand_syls.append(s)
        if n - 1 != exp_syl:
            cand_syls.append(n - 1)
        for s_idx in cand_syls:
            for acc in _legal_trap_accents(clean, s_idx, groups):
                cand = mark_word(clean, s_idx, acc)
                cst = stress_of(cand)
                if cst and cst != exp_st and _is_legal_trap(clean, cand):
                    return match_case(clean, cand)
    return None


def build_adversarial_audit(
    sentences: list[str],
    engine: KirtisEngine,
    *,
    custom_words: list[str] | None = None,
    language: str = "lt",
) -> AdversarialAuditPlan:
    """Build sentence-aware stress targets, plain-letter TTS hints, and a contrastive audio guide.

    Targets are keyed by `(word_key, expected_kirtis)` so opposing homograph roles in
    different sentences within the same passage stay strictly separated.
    """
    clean_sents = [strip_tts_tags(s) for s in sentences]
    accented_sents: list[str] = []
    sent_results: list[dict[str, Any]] = []
    targets: list[AdversarialTarget] = []
    seen_target_pairs: set[tuple[str, str]] = set()
    target_contexts: dict[tuple[str, str], str] = {}
    sent_hint_maps: list[dict[str, str]] = []
    hint_variants: dict[str, set[str]] = {}
    hint_first: dict[str, str] = {}
    custom_keys = {word_key(w) for w in (custom_words or []) if word_key(w)}
    ambiguous: list[dict[str, Any]] = []
    seen_ambiguous: set[str] = set()

    for sent in clean_sents:
        res = engine.accentuate(sent).to_dict()
        sent_results.append(res)
        accented_sents.append(str(res.get("text") or sent))
        sent_hints: dict[str, str] = {}
        sent_hint_variants: dict[str, set[str]] = {}
        tokens_list = list(res.get("tokens") or [])

        for tok_idx, tok in enumerate(tokens_list):
            word = str(tok.get("word") or "")
            kirtis = str(tok.get("kirtis") or word)
            key = str(tok.get("key") or word_key(word))
            if not key or len(nucleus_groups(word)) < 2:
                continue

            variants = list(tok.get("variants") or [])
            if tok.get("ambiguous"):
                # Grammar cannot choose between the readings, so the prediction is a guess: it is neither
                # hinted to the TTS nor set against the other reading as a trap.
                readings = [
                    {"kirtis": str(v["kirtis"]), "lemma": str(v["lemma"]), "meaning": str(v.get("meaning") or "")}
                    | ({"also": list(v["also"])} if v.get("also") else {})
                    for v in variants
                    if v.get("lemma")
                ]
                if key not in seen_ambiguous and len(readings) >= 2:
                    seen_ambiguous.add(key)
                    ambiguous.append({"word": strip_kirtis(word), "key": key, "predicted": kirtis, "readings": readings})
                continue
            is_homograph = bool(tok.get("homograph"))
            conf = float(tok.get("confidence") or 1.0)
            src = str(tok.get("source") or "")
            is_user = src == "user_lexicon" or key in custom_keys
            is_oov_rule = src == "oov_morph_rule"
            is_risky = (
                is_homograph
                or is_user
                or is_oov_rule
                or not bool(tok.get("agreed", True))
                or conf < 0.85
                or (word[:1].isupper() and src != "lexicon")
            )
            if not is_risky:
                continue

            exp_st = stress_of(kirtis)
            if exp_st is None:
                continue
            hint = str(tok.get("tts_hint") or kirtis_to_tts_hint(kirtis))
            sent_hints[key] = hint
            sent_hint_variants.setdefault(key, set()).add(hint)
            hint_variants.setdefault(key, set()).add(hint)
            hint_first.setdefault(key, hint)

            pair = (key, kirtis)
            if pair not in target_contexts:
                prev_w = (
                    str(tokens_list[tok_idx - 1].get("kirtis") or tokens_list[tok_idx - 1].get("word") or "")
                    if tok_idx > 0
                    else ""
                )
                next_w = (
                    str(tokens_list[tok_idx + 1].get("kirtis") or tokens_list[tok_idx + 1].get("word") or "")
                    if tok_idx + 1 < len(tokens_list)
                    else ""
                )
                target_contexts[pair] = " ".join(p for p in (prev_w, kirtis, next_w) if p)

            if pair in seen_target_pairs:
                continue
            trap = pick_adversarial_trap(word, kirtis, variants)
            if not trap:
                continue
            seen_target_pairs.add(pair)
            targets.append(
                AdversarialTarget(
                    word=strip_kirtis(word),
                    key=key,
                    expected_kirtis=kirtis,
                    tts_hint=hint,
                    caps_cue=syllable_caps_cue(kirtis),
                    ipa=word_to_ipa(kirtis),
                    trap_kirtis=trap,
                    trap_caps=syllable_caps_cue(trap),
                    source=src,
                    homograph=is_homograph,
                    variants=variants[:4],
                )
            )
        clean_sent_hints = {k: sent_hints[k] for k, vals in sent_hint_variants.items() if len(vals) == 1}
        sent_hint_maps.append(clean_sent_hints)

    # Scene-level hints only when unambiguous across all sentences
    stress_hints = {
        key: hint_first[key]
        for key, vals in hint_variants.items()
        if len(vals) == 1 and hint_first[key] != key
    }

    guide_lines: list[str] = []
    if targets:
        prioritized = sorted(
            targets,
            key=lambda t: (
                0 if t.homograph else (1 if t.source == "user_lexicon" else 2),
                t.key,
            ),
        )[:18]
        key_counts = Counter(t.key for t in prioritized)
        if language == "en":
            guide_lines.append(
                "ADVERSARIAL LITHUANIAN STRESS WATCHLIST — listen closely for the exact stressed syllable; "
                "flag ANY word pronounced like its forbidden TRAP form as severity='high':"
            )
            for t in prioritized:
                tag = " [HOMOGRAPH]" if t.homograph else ""
                ctx = target_contexts.get((t.key, t.expected_kirtis), "") if key_counts[t.key] > 1 else ""
                ctx_sfx = f' [in: "{ctx}"]' if ctx else ""
                guide_lines.append(
                    f"- {t.word}{tag}: CORRECT {t.expected_kirtis} ({t.caps_cue}, /{t.ipa}/) "
                    f"≠ TRAP {t.trap_kirtis} ({t.trap_caps}){ctx_sfx}"
                )
        else:
            guide_lines.append(
                "ADVERSARINĖ KIRČIŲ PATIKRA — klausykite itin įdėmiai šių žodžių kirčio vietos ir priegaidės; "
                "JEI girdite DRAUDŽIAMĄ tarimą (SPĄSTAI), būtinai pažymėkite su severity='high':"
            )
            for t in prioritized:
                tag = " [HOMOGRAFAS]" if t.homograph else ""
                ctx = target_contexts.get((t.key, t.expected_kirtis), "") if key_counts[t.key] > 1 else ""
                ctx_sfx = f' [kontekstas: "{ctx}"]' if ctx else ""
                guide_lines.append(
                    f"- {t.word}{tag}: TEISINGA {t.expected_kirtis} ({t.caps_cue}, /{t.ipa}/) "
                    f"≠ SPĄSTAI {t.trap_kirtis} ({t.trap_caps}){ctx_sfx}"
                )

    if ambiguous:
        if language == "en":
            guide_lines.append(
                "AMBIGUOUS WORDS — one spelling and one grammatical form, two different words. Spelling and "
                "grammar do not show which is meant, so the written accent is a guess: decide from the meaning, and do not flag "
                "either reading as an error on stress alone:"
            )
            for a in ambiguous:
                opts = " OR ".join(f"{r['kirtis']} ({r['lemma']}: {r['meaning']})" for r in a["readings"])
                guide_lines.append(f"- {a['word']}: {opts}; the text has {a['predicted']}")
        else:
            guide_lines.append(
                "DVIPRASMĖS FORMOS — ta pati rašyba ir ta pati gramatinė forma, bet skirtingi žodžiai. Iš rašybos ir "
                "gramatikos negalima nustatyti, kuris žodis pavartotas, todėl užrašytas kirtis yra spėjimas: spręskite pagal "
                "prasmę ir nė vieno iš šių tarimų nežymėkite kaip klaidos vien dėl kirčio:"
            )
            for a in ambiguous:
                opts = " ARBA ".join(f"{r['kirtis']} ({r['lemma']})" for r in a["readings"])
                guide_lines.append(f"- {a['word']}: {opts}; tekste parašyta {a['predicted']}")

    return AdversarialAuditPlan(
        targets=targets,
        stress_hints=stress_hints,
        sentence_stress_hints=sent_hint_maps,
        adversarial_guide="\n".join(guide_lines),
        accented_sentences=accented_sents,
        sentence_results=sent_results,
        ambiguous=ambiguous,
    )
