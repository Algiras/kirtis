"""Main Lithuanian accentuation engine (`KirtisEngine`) and log-linear distribution fusion."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ._types import AccentResult, AdversarialAuditPlan, TokenStress
from .adversarial import build_adversarial_audit
from .backends import BananoBackend, LexiconBackend, LitLatOnnxBackend, has_neural_deps
from .lexical import choose_reading
from .morphology import (
    HOMOGRAPH_PARADIGMS,
    MorphLexicon,
    _upos_compatible,
    describe_pos_lt,
    has_distinguishable_morph,
    oov_morph_prior,
    parse_pos_label,
    reading_in_lexicon,
    resolve_homograph_by_morph,
    score_morph_variants,
)
from .phonology import (
    KNOWN_ACRONYMS,
    LT_DIACRITIC_CHARS,
    MARK_TO_ACC,
    TOKEN_RE,
    URL_OR_EMAIL_RE,
    apply_stress,
    kirtis_to_tts_hint,
    match_case,
    normalize_kirtis,
    should_skip_stress,
    split_sentence_spans,
    stress_of,
    strip_kirtis,
    syllabify,
    valid_stress_cell,
    valid_stress_cells,
    validate_kirtis,
    word_key,
    word_to_ipa,
)

# Human-reviewed whole-paradigm fixes shipped with the package (`UserLexicon` format plus sources)
OVERRIDES_PATH = Path(__file__).parent / "data" / "overrides.json"
# Spellings whose readings share their grammar and differ only in lemma: chosen by default and context cue
LEXICAL_HOMOGRAPHS_PATH = Path(__file__).parent / "data" / "lexical_homographs.json"


def _variant_headwords(raw: Any) -> list[dict[str, str]]:
    """The complete items of a reading's `also`: `{lemma, headword, accent_class, source}` and an optional `note`."""
    out: list[dict[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        also = {f: str(item.get(f) or "").strip() for f in ("lemma", "headword", "accent_class", "source")}
        also["headword"] = normalize_kirtis(also["headword"])
        if all(also.values()) and stress_of(also["headword"]) and not validate_kirtis(also["headword"]):
            note = str(item.get("note") or "").strip()
            out.append({**also, "note": note} if note else also)
    return out


def load_lexical_homographs(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Read `{entries: [{word, readings: [{kirtis, lemma, gloss}]}]}` into `{word key: readings}`.

    A reading that is illegal or spells another word is dropped, and so is an entry left with fewer
    than two stress patterns. A file that cannot be read is reported and flags nothing.
    """
    p = Path(path).expanduser()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        warnings.warn(f"kirtis: homograph list {p} cannot be read ({exc}); no word is flagged from it", RuntimeWarning, stacklevel=2)
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        warnings.warn(f"kirtis: homograph list {p} has no `entries` list; no word is flagged from it", RuntimeWarning, stacklevel=2)
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = word_key(str(entry.get("word") or ""))
        readings: list[dict[str, Any]] = []
        default = normalize_kirtis(str(entry.get("default") or ""))
        right, total = entry.get("default_counts") or (0, 0)
        raw = entry.get("readings")
        for r in raw if isinstance(raw, list) else []:
            if not isinstance(r, dict):
                continue
            form = normalize_kirtis(str(r.get("kirtis") or ""))
            if key and word_key(form) == key and stress_of(form) and not validate_kirtis(form):
                reading: dict[str, Any] = {
                    "kirtis": form,
                    "lemma": str(r.get("lemma") or "").strip(),
                    "gloss": str(r.get("gloss") or "").strip(),
                    "cues": [c for c in r.get("cues") or [] if isinstance(c, dict) and c],
                    # Variant headwords of another reading's word that give this same form
                    "also": _variant_headwords(r.get("also")),
                }
                if form == default:
                    # Share of the default among the sentences read, pulled in from 1 for small counts
                    reading.update(default=True, share=(right + 1) / (total + 2))
                readings.append(reading)
        if len({stress_of(r["kirtis"]) for r in readings}) >= 2:
            out[key] = readings
    return out


@dataclass(frozen=True)
class FusionProfile:
    """Every constant of the fusion step, so a profile is plain data that can be measured and swapped.

    `primary` is the XLM-R syllable/accent model, `secondary` is LitLat's character head.
    The morphology paths (`curated`, `sqlite`, `oov`) add `w * log(p)` for the cells they support.
    """

    name: str
    w_primary: float = 0.52
    w_secondary: float = 0.48
    # Lexicon agreement bonuses for unambiguous lexicon words
    w_dict: float = 0.35
    dict_disagree_bonus: float = 1.4
    dict_low_neural_bonus: float = 3.5
    # Bonus for lexicon-attested cells when the primary picks an unattested one below this confidence
    w_lex_support: float = 0.0
    lex_support_max_primary: float = 0.96
    # Replaces the two values above, at any primary confidence, when the tagged reading is one the
    # lexicon entry was attested with; 0 turns it off
    w_lex_reading: float = 0.0
    # Curated HOMOGRAPH_PARADIGMS scored with LitLat's morphological tags
    w_morph_curated: float = 2.4
    # Lexicon homograph variants scored with LitLat's morphological tags
    w_morph_sqlite: float = 1.8
    sqlite_min_top: float = 0.68
    sqlite_max_primary: float | None = None  # None: consult regardless of primary confidence
    sqlite_when_primary_unattested: bool = False
    # Productive passive-participle rule for words missing from the lexicon
    w_morph_oov: float = 1.6
    oov_max_primary: float | None = None
    oov_min_pos_conf: float = 0.0


# Constants of the 0.1.0 release. Kept only so earlier benchmark tables can be reproduced.
BANANO_PROFILE = FusionProfile(name="banano")
# Trusts the primary model far more than LitLat and gates the morphology overrides.
KIRTIS_PROFILE = FusionProfile(
    name="kirtis",
    w_primary=0.88,
    w_secondary=0.12,
    w_dict=0.15,
    dict_disagree_bonus=0.25,
    dict_low_neural_bonus=1.8,
    w_lex_support=3.2,
    lex_support_max_primary=0.96,
    w_morph_sqlite=1.6,
    sqlite_min_top=0.72,
    sqlite_max_primary=0.94,
    sqlite_when_primary_unattested=True,
    w_morph_oov=1.4,
    oov_max_primary=0.92,
    oov_min_pos_conf=0.85,
)
# Default for every backbone: the `kirtis` weights with the passive-participle rule left ungated.
# Chosen on corpus documents ste-001-doc1/doc2 and the curated suites, then checked on the other
# tail documents (see the README benchmark section for the numbers).
DEFAULT_PROFILE = replace(
    KIRTIS_PROFILE,
    name="default",
    w_morph_oov=1.6,
    oov_max_primary=None,
    oov_min_pos_conf=0.0,
)
# Opt-in: trusts the lexicon more when the tagger agrees with its reading. The bonus was chosen on
# isolated words; the README has the results and why it is not the default.
LEXICON_PROFILE = replace(DEFAULT_PROFILE, name="lexicon", w_lex_reading=5.0)
FUSION_PROFILES: dict[str, FusionProfile] = {
    "default": DEFAULT_PROFILE,
    "lexicon": LEXICON_PROFILE,
    "banano": BANANO_PROFILE,
    "kirtis": KIRTIS_PROFILE,
}


def _softmax_list(scores: list[float]) -> list[float]:
    if not scores:
        return []
    mx = max(scores)
    exps = [math.exp(s - mx) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def fuse_stress_distributions(
    word: str,
    primary_probs: dict[tuple[int, str], float],
    secondary_probs: dict[tuple[int, str], float],
    morph_probs: dict[tuple[int, str], float] | None = None,
    dict_cell: tuple[int, str] | None = None,
    *,
    w_primary: float = 0.52,
    w_secondary: float = 0.48,
    w_morph: float = 2.4,
    w_dict: float = 0.35,
    lex_cells: set[tuple[int, str]] | None = None,
    w_lex_support: float = 0.0,
    lex_support_max_primary: float = 0.96,
    dict_disagree_bonus: float = 1.4,
    dict_low_neural_bonus: float = 3.5,
) -> tuple[tuple[int, str] | None, float, bool, list[tuple[tuple[int, str], float]]]:
    """Log-linear fusion strictly over phonologically valid Lithuanian stress cells.

    Returns `(best_cell, posterior_conf, agreed, ranked_cells)`.
    """
    cells = sorted(valid_stress_cells(word))
    if not cells:
        return None, 0.0, False, []

    p_top = max(primary_probs.items(), key=lambda x: x[1])[0] if primary_probs else None
    p_max = max(primary_probs.values()) if primary_probs else 0.0
    s_top = max(secondary_probs.items(), key=lambda x: x[1])[0] if secondary_probs else None
    agreed = p_top is not None and p_top == s_top
    apply_lex_support = bool(
        lex_cells
        and w_lex_support > 0.0
        and not morph_probs
        and p_top not in lex_cells
        and p_max < lex_support_max_primary
    )

    eps = 1e-5
    scores: list[float] = []
    for cell in cells:
        pp = max(primary_probs.get(cell, 0.0), eps)
        sp = max(secondary_probs.get(cell, 0.0), eps)
        sc = w_primary * math.log(pp) + w_secondary * math.log(sp)
        if morph_probs:
            pm = morph_probs.get(cell, 0.0)
            sc += w_morph * math.log(max(pm, eps))
        if apply_lex_support and lex_cells and cell in lex_cells:
            sc += w_lex_support
        if dict_cell is not None and cell == dict_cell and not morph_probs:
            max_neural = max(
                p_max,
                max(secondary_probs.values()) if secondary_probs else 0.0,
            )
            if agreed:
                bonus = w_dict
            elif max_neural < 0.65:
                bonus = dict_low_neural_bonus
            else:
                bonus = dict_disagree_bonus
            sc += bonus
        scores.append(sc)

    probs = _softmax_list(scores)
    ranked = sorted(zip(cells, probs, strict=False), key=lambda x: -x[1])
    best_cell, conf = ranked[0]
    return best_cell, conf, agreed, ranked


class UserLexicon:
    """Project/domain word overrides supporting `{word: kirtis}` dicts or `{entries: [...]}` JSON."""

    def __init__(self, source: dict[str, Any] | str | Path | None = None) -> None:
        self._forms: dict[str, dict[str, str]] = {}
        if source is not None:
            self.load(source)

    def load(self, source: dict[str, Any] | str | Path) -> None:
        if isinstance(source, (str, Path)):
            p = Path(source).expanduser()
            # A file that was asked for and cannot be used is reported: without it the words it
            # lists silently fall back to the models.
            if not p.is_file():
                warnings.warn(f"kirtis: lexicon file {p} not found; its entries are not applied", RuntimeWarning, stacklevel=3)
                return
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                warnings.warn(f"kirtis: lexicon file {p} is not valid JSON ({exc}); its entries are not applied", RuntimeWarning, stacklevel=3)
                return
            if not isinstance(data, dict):
                warnings.warn(f"kirtis: lexicon file {p} is not a JSON object; its entries are not applied", RuntimeWarning, stacklevel=3)
                return
        elif isinstance(source, dict):
            data = source
        else:
            return
        if not isinstance(data, dict):
            return

        forms: dict[str, dict[str, str]] = {}
        entries = data.get("entries") if isinstance(data.get("entries"), list) else None
        if entries is not None:
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                lemma = str(entry.get("lemma") or "").strip()
                note = str(entry.get("note") or "").strip()
                upos = str(entry.get("upos") or "").strip()
                raw_forms = entry.get("forms")
                if not isinstance(raw_forms, dict):
                    continue
                for raw_w, val in raw_forms.items():
                    kirtis = str(val.get("kirtis") if isinstance(val, dict) else val or "").strip()
                    clean = word_key(raw_w)
                    norm_k = normalize_kirtis(kirtis)
                    if (
                        clean
                        and norm_k
                        and stress_of(norm_k) is not None
                        and word_key(norm_k) == clean
                        and not validate_kirtis(norm_k)
                    ):
                        forms[clean] = {"kirtis": norm_k, "lemma": lemma or raw_w, "note": note, "upos": upos}
        else:
            for raw_w, val in data.items():
                if isinstance(val, dict):
                    kirtis = str(val.get("kirtis") or "").strip()
                    lemma = str(val.get("lemma") or raw_w).strip()
                    note = str(val.get("note") or "").strip()
                else:
                    kirtis = str(val or "").strip()
                    lemma = str(raw_w)
                    note = ""
                clean = word_key(raw_w)
                norm_k = normalize_kirtis(kirtis)
                if (
                    clean
                    and norm_k
                    and stress_of(norm_k) is not None
                    and word_key(norm_k) == clean
                    and not validate_kirtis(norm_k)
                ):
                    forms[clean] = {"kirtis": norm_k, "lemma": lemma, "note": note}
        self._forms = forms

    def __len__(self) -> int:
        return len(self._forms)

    def get(self, key: str) -> dict[str, str] | None:
        return self._forms.get(word_key(key))

    def keys(self) -> list[str]:
        return list(self._forms.keys())

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return word_key(key) in self._forms


class KirtisEngine:
    """Dual-neural + morphological paradigm + 328k lexicon Lithuanian accentuation engine."""

    def __init__(
        self,
        *,
        mode: str = "auto",  # "auto" | "ensemble" | "lexicon"
        lexicon_db: str | Path | None = None,
        user_lexicon: dict[str, Any] | str | Path | None = None,
        overrides: bool = True,  # apply the bundled, human-reviewed `OVERRIDES_PATH` and `LEXICAL_HOMOGRAPHS_PATH`
        banano_model: str | None = None,
        fusion_profile: str | FusionProfile = "auto",  # "auto" | "default" | "lexicon" | "banano" | "kirtis" | FusionProfile
        device: str | None = None,
        lazy: bool = True,
    ) -> None:
        if mode not in ("auto", "ensemble", "lexicon"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'ensemble', or 'lexicon'.")
        if not isinstance(fusion_profile, FusionProfile) and fusion_profile not in ("auto", *FUSION_PROFILES):
            raise ValueError(
                f"Unsupported fusion_profile {fusion_profile!r}; expected 'auto', 'default', 'lexicon', 'banano', "
                "'kirtis', or a FusionProfile."
            )
        self.mode = mode
        self.banano_model = banano_model
        self.fusion_profile = fusion_profile
        self.device = device
        self.morph_lexicon = MorphLexicon(lexicon_db)
        self.user_lexicon = UserLexicon(user_lexicon)
        self.overrides = UserLexicon(OVERRIDES_PATH if overrides else None)
        self.lexical_homographs = load_lexical_homographs(LEXICAL_HOMOGRAPHS_PATH)
        self.use_overrides = overrides
        self._litlat: LitLatOnnxBackend | None = None
        self._banano: BananoBackend | None = None
        self._lex_backend: LexiconBackend | None = None
        self._resolved_mode: str | None = None
        if not lazy:
            self._ensure_backends()

    def _effective_fusion_profile(self) -> str:
        return self._profile().name

    def _profile(self) -> FusionProfile:
        if isinstance(self.fusion_profile, FusionProfile):
            return self.fusion_profile
        if self.fusion_profile != "auto":
            return FUSION_PROFILES[self.fusion_profile]
        return DEFAULT_PROFILE

    @property
    def active_mode(self) -> str:
        if self._resolved_mode is not None:
            return self._resolved_mode
        if self.mode == "lexicon":
            return "lexicon"
        if self.mode == "ensemble" or has_neural_deps():
            return "ensemble"
        return "lexicon"

    def _ensure_backends(self) -> None:
        if self._resolved_mode is not None:
            return
        if self.mode == "lexicon" or (self.mode == "auto" and not has_neural_deps()):
            self._lex_backend = LexiconBackend(self.morph_lexicon)
            self._resolved_mode = "lexicon"
            return
        if self._litlat is None:
            self._litlat = LitLatOnnxBackend()
        if self._banano is None:
            self._banano = BananoBackend(model_id=self.banano_model, device=self.device)
        self._resolved_mode = "ensemble"

    def accentuate(
        self,
        text: str,
        *,
        use_user_lexicon: bool = True,
        target_words: list[str] | None = None,
    ) -> AccentResult:
        """Accentuate Lithuanian text and return structured word-by-word metadata."""
        self._ensure_backends()
        t0 = time.perf_counter()
        clean_input = strip_kirtis(text)
        stripped_input = clean_input.strip()
        sentence_spans = split_sentence_spans(stripped_input)
        if not sentence_spans:
            return AccentResult(
                original=text,
                text=clean_input,
                tokens=[],
                stats={"mode": self.active_mode, "latency_ms": 0.0, "word_count": 0},
            )

        rebuilt_parts: list[str] = []
        prev_span_end = 0
        token_records: list[TokenStress] = []
        use_ensemble = self._resolved_mode == "ensemble"
        profile = self._profile()
        parsed_labels = self._litlat.parsed_labels if self._litlat is not None else []

        for span_start, span_end in sentence_spans:
            sent = stripped_input[span_start:span_end]
            # Keep the original whitespace between sentences (line breaks, paragraph gaps)
            rebuilt_parts.append(stripped_input[prev_span_end:span_start])
            prev_span_end = span_end
            matches = list(TOKEN_RE.finditer(sent))
            tokens = [m.group(0) for m in matches]
            protected_spans = [sp.span() for sp in URL_OR_EMAIL_RE.finditer(sent)]
            protected_flags = [
                any(ps <= m.start() and m.end() <= pe for ps, pe in protected_spans)
                for m in matches
            ]
            alpha_clean = [
                strip_kirtis(t)
                for t, prot in zip(tokens, protected_flags, strict=False)
                if not prot and t and t[0].isalpha()
            ]
            long_alpha = [w for w in alpha_clean if len(w) >= 2]
            is_all_caps_sent = len(long_alpha) >= 2 and all(w.isupper() for w in long_alpha)

            allow_caps_flags: list[bool] = []
            model_tokens: list[str] = []
            saw_sent_alpha = False
            for tok, is_prot in zip(tokens, protected_flags, strict=False):
                clean_t = strip_kirtis(tok) if (not is_prot and tok and tok[0].isalpha()) else ""
                allow_caps = bool(
                    len(clean_t) >= 2
                    and clean_t.isupper()
                    and clean_t not in KNOWN_ACRONYMS
                    and (
                        is_all_caps_sent
                        or (
                            len(clean_t) >= 5
                            and (
                                self.morph_lexicon.lookup(clean_t) is not None
                                or any(c in LT_DIACRITIC_CHARS for c in clean_t)
                            )
                        )
                    )
                )
                allow_caps_flags.append(allow_caps)
                if allow_caps:
                    if is_all_caps_sent:
                        if not saw_sent_alpha:
                            model_tokens.append(tok.capitalize())
                            saw_sent_alpha = True
                        else:
                            model_tokens.append(tok.lower())
                    else:
                        model_tokens.append(tok.capitalize())
                else:
                    if clean_t:
                        saw_sent_alpha = True
                    model_tokens.append(tok)

            if use_ensemble:
                assert self._litlat is not None and self._banano is not None
                lit_out = self._litlat.predict_tokens(model_tokens)
                ban_out = self._banano.predict_tokens(model_tokens)
            else:
                assert self._lex_backend is not None
                lit_out = self._lex_backend.predict_tokens(model_tokens)
                ban_out = lit_out

            sent_out_parts: list[str] = []
            last_end = 0

            for tok_idx, (m, tok, is_prot, allow_caps, l_res, b_res) in enumerate(
                zip(matches, tokens, protected_flags, allow_caps_flags, lit_out, ban_out, strict=False)
            ):
                sent_out_parts.append(sent[last_end : m.start()])
                last_end = m.end()
                if is_prot:
                    sent_out_parts.append(tok)
                    if tok and tok[0].isalpha():
                        clean_tok = strip_kirtis(tok)
                        token_records.append(
                            TokenStress(
                                word=clean_tok,
                                kirtis=tok,
                                key=word_key(clean_tok),
                                changed=False,
                                source="skip_unadapted",
                                confidence=1.0,
                                agreed=True,
                                tts_hint=tok,
                                syllables=[tok],
                                ipa=tok,
                                lemma=clean_tok,
                            )
                        )
                    continue
                if not tok or not tok[0].isalpha():
                    sent_out_parts.append(tok)
                    continue

                clean = strip_kirtis(tok)
                key = word_key(clean)
                upos, feats = parse_pos_label(str(l_res.get("pos_label") or "X"))
                pos_lt = describe_pos_lt(upos, feats)
                morph_entry = self.morph_lexicon.lookup(clean)

                followed_by_dot = sent[m.end() : m.end() + 1] == "."
                is_single_initial = (
                    len(clean) == 1 and clean.isupper() and (followed_by_dot or key not in ("o", "į", "a"))
                )
                # Tier 0: Explicit user lexicon, then the bundled reviewed overrides. Looked up before the
                # no-stress skip below, so a listed word is not dropped as unadapted when the models
                # give it no stress.
                u_entry = self.user_lexicon.get(key) if use_user_lexicon else None
                u_source = "user_lexicon"
                if u_entry is None:
                    u_entry = self.overrides.get(key)
                    u_source = "curated_override"
                    # Same spelling, other part of speech: `sūri ašara` is the adjective sūrùs, not sū́ris.
                    # `X` means the tagger has no part of speech for the word, so it does not block.
                    if u_entry is not None and use_ensemble and upos != "X" and not _upos_compatible(upos, u_entry["upos"]):
                        u_entry = None

                l_no = float(l_res.get("no_stress_prob", 0.0))
                b_no = float(b_res.get("no_stress_prob", 0.0))
                avg_no = (l_no + b_no) / 2.0
                if should_skip_stress(clean, allow_all_caps=allow_caps) or is_single_initial or (
                    use_ensemble
                    and (l_no > 0.65 or b_no > 0.85 or avg_no > 0.60)
                    and key not in HOMOGRAPH_PARADIGMS
                    and morph_entry is None
                    and u_entry is None
                ):
                    sent_out_parts.append(clean)
                    token_records.append(
                        TokenStress(
                            word=clean,
                            kirtis=clean,
                            key=key,
                            changed=False,
                            source="skip_unadapted",
                            confidence=round(l_no, 4),
                            agreed=True,
                            tts_hint=clean,
                            syllables=syllabify(clean),
                            ipa=word_to_ipa(clean),
                            lemma=clean,
                        )
                    )
                    continue

                if u_entry is not None:
                    matched_kirtis = match_case(clean, u_entry["kirtis"])
                    sent_out_parts.append(matched_kirtis)
                    token_records.append(
                        TokenStress(
                            word=clean,
                            kirtis=matched_kirtis,
                            key=key,
                            changed=matched_kirtis != clean,
                            source=u_source,
                            confidence=1.0,
                            agreed=True,
                            tts_hint=kirtis_to_tts_hint(matched_kirtis),
                            syllables=syllabify(matched_kirtis),
                            ipa=word_to_ipa(matched_kirtis),
                            homograph=bool(morph_entry and morph_entry["is_homograph"]),
                            lemma=u_entry["lemma"],
                            note=u_entry.get("note", ""),
                        )
                    )
                    continue

                # Tier 1: Morphology-guided homograph paradigm resolution
                morph_probs: dict[tuple[int, str], float] = {}
                morph_variants: list[dict[str, Any]] = []
                morph_top = 0.0
                morph_lemma: str | None = None
                morph_source: str | None = None

                primary_probs = b_res["stress_probs"]
                primary_max = max(primary_probs.values()) if primary_probs else 0.0
                primary_top = max(primary_probs.items(), key=lambda x: x[1])[0] if primary_probs else None

                lex_cells: set[tuple[int, str]] = set()
                if morph_entry:
                    for var in morph_entry.get("variants") or []:
                        vst = stress_of(str(var.get("form") or ""))
                        if vst and valid_stress_cell(clean, vst[0], vst[1]):
                            lex_cells.add(vst)

                if use_ensemble and parsed_labels:
                    morph_probs, morph_variants, morph_top = resolve_homograph_by_morph(
                        clean, parsed_labels, l_res["pos_probs"]
                    )
                    morph_weight = profile.w_morph_curated
                    if morph_probs:
                        morph_source = "curated_morph"
                    elif morph_entry and morph_entry["is_homograph"] and has_distinguishable_morph(morph_entry["variants"]):
                        m_cells, m_vars, m_top, m_lem = score_morph_variants(
                            clean, morph_entry["variants"], parsed_labels, l_res["pos_probs"]
                        )
                        morph_variants = m_vars
                        morph_lemma = m_lem
                        allow_sq = (
                            profile.sqlite_max_primary is None
                            or primary_max < profile.sqlite_max_primary
                            or (
                                profile.sqlite_when_primary_unattested
                                and bool(lex_cells)
                                and primary_top not in lex_cells
                            )
                        )
                        if allow_sq and m_cells and m_top >= profile.sqlite_min_top:
                            morph_probs = m_cells
                            morph_top = m_top
                            morph_weight = profile.w_morph_sqlite
                            morph_source = "sqlite_morph"
                    if not morph_probs:
                        pos_conf = float(l_res.get("pos_conf", 0.0))
                        allow_oov = pos_conf >= profile.oov_min_pos_conf and (
                            profile.oov_max_primary is None or primary_max < profile.oov_max_primary
                        )
                        if allow_oov:
                            oov_cell = oov_morph_prior(clean, upos, feats, pos_conf)
                            if oov_cell is not None:
                                morph_probs = {oov_cell: 0.90}
                                morph_top = 0.90
                                morph_weight = profile.w_morph_oov
                                morph_source = "oov_morph_rule"
                else:
                    morph_weight = 2.0

                dict_cell: tuple[int, str] | None = None
                if morph_entry and not morph_entry["is_homograph"]:
                    mst = stress_of(str(morph_entry.get("default_form") or ""))
                    if mst and valid_stress_cell(clean, mst[0], mst[1]):
                        dict_cell = mst

                trust_reading = bool(
                    profile.w_lex_reading > 0.0
                    and morph_entry
                    and reading_in_lexicon(morph_entry.get("variants") or [], upos, feats)
                )

                if use_ensemble:
                    best_cell, conf, agreed, ranked = fuse_stress_distributions(
                        clean,
                        primary_probs,
                        l_res["stress_probs"],
                        morph_probs=morph_probs or None,
                        dict_cell=dict_cell,
                        w_primary=profile.w_primary,
                        w_secondary=profile.w_secondary,
                        w_morph=morph_weight,
                        w_dict=profile.w_dict,
                        dict_disagree_bonus=profile.dict_disagree_bonus,
                        dict_low_neural_bonus=profile.dict_low_neural_bonus,
                        lex_cells=lex_cells or None,
                        w_lex_support=profile.w_lex_reading if trust_reading else profile.w_lex_support,
                        lex_support_max_primary=math.inf if trust_reading else profile.lex_support_max_primary,
                    )
                else:
                    # Pure lexicon/heuristic distribution
                    if dict_cell is not None:
                        best_cell = dict_cell
                        conf = 0.95
                        agreed = True
                        ranked = [(dict_cell, 0.95)]
                    else:
                        sp = b_res.get("stress_probs") or {}
                        ranked = sorted(sp.items(), key=lambda x: -x[1])
                        best_cell, conf = ranked[0] if ranked else (None, 0.0)
                        agreed = True

                if best_cell is None:
                    accented = clean
                    source = "fallback_bare"
                else:
                    accented = match_case(clean, apply_stress(clean, best_cell[0], best_cell[1]))
                    if not use_ensemble:
                        source = "lexicon" if dict_cell is not None else str(b_res.get("stress_source") or "lexicon_heuristic")
                    elif morph_source in ("curated_morph", "sqlite_morph") and morph_top >= 0.55:
                        source = morph_source
                    elif morph_source == "oov_morph_rule":
                        source = "oov_morph_rule"
                    elif agreed:
                        source = "dual_consensus"
                    else:
                        source = "dual_fused"

                # Readings that grammar cannot separate: a reviewed default, or a neighbouring word, decides
                lex_readings = self.lexical_homographs.get(key)
                lex_cue = False
                lex_choice = choose_reading(lex_readings, tokens, tok_idx) if lex_readings and self.use_overrides else None
                if lex_choice is not None:
                    chosen, lex_cue, conf = lex_choice
                    accented = match_case(clean, chosen["kirtis"])
                    source = "lexical_context" if lex_cue else "lexical_default"
                    agreed = lex_cue

                is_hom = bool(morph_entry and morph_entry["is_homograph"]) or key in HOMOGRAPH_PARADIGMS
                dist_morph = bool(morph_entry and has_distinguishable_morph(morph_entry["variants"]))
                resolved_lemma = clean
                if morph_entry:
                    win_lower = accented.casefold()
                    matched_var = next((v for v in morph_entry["variants"] if v.get("form") == win_lower), None)
                    resolved_lemma = str(
                        (matched_var or {}).get("lemma")
                        or morph_lemma
                        or morph_entry.get("default_lemma")
                        or clean
                    )

                variants_out: list[dict[str, Any]] = []
                seen_v: set[str] = set()
                for mv in morph_variants:
                    if mv["kirtis"] not in seen_v:
                        seen_v.add(mv["kirtis"])
                        variants_out.append(mv)
                for cell, prob in ranked[:3]:
                    if prob < 0.03 and len(variants_out) >= 1:
                        continue
                    vk = match_case(clean, apply_stress(clean, cell[0], cell[1]))
                    if vk not in seen_v:
                        seen_v.add(vk)
                        variants_out.append(
                            {
                                "kirtis": vk,
                                "meaning": pos_lt or MARK_TO_ACC.get(cell[1], ""),
                                "prob": round(prob, 4),
                            }
                        )

                lex_note = ""
                if lex_readings:
                    is_hom = True
                    cell_prob = dict(ranked)
                    by_form = {v["kirtis"]: v for v in variants_out}
                    lex_out: list[dict[str, Any]] = []
                    for r in lex_readings:
                        vk = match_case(clean, r["kirtis"])
                        r_cell = stress_of(r["kirtis"])
                        own_prob = float(cell_prob.get(r_cell, 0.0)) if r_cell else 0.0
                        prob = by_form.get(vk, {}).get("prob", round(own_prob, 4))
                        if lex_choice is not None:
                            prob = round(conf if vk == accented else (1.0 - conf) / (len(lex_readings) - 1), 4)
                        lex_var = {"kirtis": vk, "meaning": r["gloss"], "prob": prob, "lemma": r["lemma"]}
                        if r.get("also"):
                            lex_var["also"] = [dict(a) for a in r["also"]]
                        lex_out.append(lex_var)
                        if vk == accented:
                            resolved_lemma = r["lemma"]
                    lex_out.sort(key=lambda v: v["kirtis"] != accented)
                    listed = {v["kirtis"] for v in lex_out}
                    variants_out = lex_out + [v for v in variants_out if v["kirtis"] not in listed]
                    lex_note = "same grammar, different word: " + " / ".join(f"{r['kirtis']} ({r['lemma']})" for r in lex_readings)
                    for r in lex_readings:
                        for a in r.get("also") or []:
                            lex_note += f"; {r['kirtis']} also {a['lemma']}, as {a['headword']} ({a['accent_class']}) in {a['source']}"

                sent_out_parts.append(accented)
                token_records.append(
                    TokenStress(
                        word=clean,
                        kirtis=accented,
                        key=key,
                        changed=accented != clean,
                        source=source,
                        confidence=round(conf, 4),
                        agreed=agreed,
                        tts_hint=kirtis_to_tts_hint(accented),
                        syllables=syllabify(accented),
                        ipa=word_to_ipa(accented),
                        homograph=is_hom,
                        distinguishable_morph=dist_morph,
                        lemma=resolved_lemma,
                        variants=variants_out[:4],
                        note=lex_note,
                        ambiguous=bool(lex_readings) and not lex_cue,
                    )
                )

            sent_out_parts.append(sent[last_end:])
            rebuilt_parts.append("".join(sent_out_parts))

        if target_words:
            want = {word_key(w) for w in target_words}
            filtered = [t for t in token_records if t.key in want]
        else:
            filtered = token_records

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return AccentResult(
            original=text,
            text="".join(rebuilt_parts),
            tokens=filtered,
            stats={
                "mode": self._resolved_mode or self.active_mode,
                "latency_ms": latency_ms,
                "word_count": len(filtered),
                "homograph_count": sum(1 for t in filtered if t.homograph),
            },
        )

    def accentuate_text(self, text: str, *, use_user_lexicon: bool = True) -> str:
        """Return accentuated Lithuanian text as a single string."""
        return self.accentuate(text, use_user_lexicon=use_user_lexicon).text

    def build_adversarial_audit(
        self,
        sentences: list[str],
        *,
        custom_words: list[str] | None = None,
        language: str = "lt",
    ) -> AdversarialAuditPlan:
        """Build sentence-aware stress targets, plain-letter TTS hints, and an adversarial guide."""
        return build_adversarial_audit(
            sentences,
            self,
            custom_words=custom_words,
            language=language,
        )


def serve_stdio(engine: KirtisEngine) -> None:
    """Persistent JSON-lines server over stdin/stdout for Node/Go/Rust IPC."""
    print(json.dumps({"ready": True, "mode": engine.active_mode}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("Request must be a JSON object.")
            req_id = req.get("id")
            action = str(req.get("action") or "accentuate")
            if action == "adversarial_tts_audit":
                plan = engine.build_adversarial_audit(
                    [str(s) for s in (req.get("sentences") or [])],
                    custom_words=[str(w) for w in (req.get("custom_words") or [])],
                    language=str(req.get("language") or "lt"),
                )
                res: dict[str, Any] = plan.to_dict()
            else:
                text = str(req.get("text") or "")
                use_lex = bool(req.get("use_user_lexicon", True))
                target_words = req.get("words")
                out = engine.accentuate(
                    text,
                    use_user_lexicon=use_lex,
                    target_words=list(target_words) if isinstance(target_words, list) else None,
                )
                res = out.to_dict()
            res["id"] = req_id
            print(json.dumps(res, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"id": req_id, "error": str(exc)}, ensure_ascii=False), flush=True)


# Deprecated alias kept so existing imports keep working; use `KirtisEngine`.
SotaKirtisEngine = KirtisEngine
