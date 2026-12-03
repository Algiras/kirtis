"""Main SOTA Lithuanian accentuation engine (`KirtisEngine`) and log-linear distribution fusion."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from ._types import AccentResult, AdversarialAuditPlan, TokenStress
from .adversarial import build_adversarial_audit
from .backends import BananoBackend, LexiconBackend, LitLatOnnxBackend, has_neural_deps
from .morphology import (
    HOMOGRAPH_PARADIGMS,
    MorphLexicon,
    describe_pos_lt,
    has_distinguishable_morph,
    oov_morph_prior,
    parse_pos_label,
    resolve_homograph_by_morph,
    score_morph_variants,
)
from .phonology import (
    KNOWN_ACRONYMS,
    LT_DIACRITIC_CHARS,
    MARK_TO_ACC,
    SENT_SPLIT_RE,
    TOKEN_RE,
    URL_OR_EMAIL_RE,
    apply_stress,
    kirtis_to_tts_hint,
    match_case,
    normalize_kirtis,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    syllabify,
    valid_stress_cell,
    valid_stress_cells,
    validate_kirtis,
    word_key,
    word_to_ipa,
)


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
) -> tuple[tuple[int, str] | None, float, bool, list[tuple[tuple[int, str], float]]]:
    """Log-linear fusion strictly over phonologically valid Lithuanian stress cells.

    Returns `(best_cell, posterior_conf, agreed, ranked_cells)`.
    """
    cells = sorted(valid_stress_cells(word))
    if not cells:
        return None, 0.0, False, []

    p_top = max(primary_probs.items(), key=lambda x: x[1])[0] if primary_probs else None
    s_top = max(secondary_probs.items(), key=lambda x: x[1])[0] if secondary_probs else None
    agreed = p_top is not None and p_top == s_top

    eps = 1e-5
    scores: list[float] = []
    for cell in cells:
        pp = max(primary_probs.get(cell, 0.0), eps)
        sp = max(secondary_probs.get(cell, 0.0), eps)
        sc = w_primary * math.log(pp) + w_secondary * math.log(sp)
        if morph_probs:
            pm = morph_probs.get(cell, 0.0)
            sc += w_morph * math.log(max(pm, eps))
        if dict_cell is not None and cell == dict_cell and not morph_probs:
            max_neural = max(
                max(primary_probs.values()) if primary_probs else 0.0,
                max(secondary_probs.values()) if secondary_probs else 0.0,
            )
            if agreed:
                bonus = w_dict
            elif max_neural < 0.65:
                bonus = 3.5
            else:
                bonus = 1.4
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
            if not p.is_file():
                return
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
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
                        forms[clean] = {"kirtis": norm_k, "lemma": lemma or raw_w, "note": note}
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
        device: str | None = None,
        lazy: bool = True,
    ) -> None:
        if mode not in ("auto", "ensemble", "lexicon"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'ensemble', or 'lexicon'.")
        self.mode = mode
        self.device = device
        self.morph_lexicon = MorphLexicon(lexicon_db)
        self.user_lexicon = UserLexicon(user_lexicon)
        self._litlat: LitLatOnnxBackend | None = None
        self._banano: BananoBackend | None = None
        self._lex_backend: LexiconBackend | None = None
        self._resolved_mode: str | None = None
        if not lazy:
            self._ensure_backends()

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
            self._banano = BananoBackend(device=self.device)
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
        sentences = [s for s in SENT_SPLIT_RE.split(clean_input.strip()) if s]
        if not sentences:
            return AccentResult(
                original=text,
                text=clean_input,
                tokens=[],
                stats={"mode": self.active_mode, "latency_ms": 0.0, "word_count": 0},
            )

        rebuilt_sentences: list[str] = []
        token_records: list[TokenStress] = []
        use_ensemble = self._resolved_mode == "ensemble"
        parsed_labels = self._litlat.parsed_labels if self._litlat is not None else []

        for sent in sentences:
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

            for m, tok, is_prot, allow_caps, l_res, b_res in zip(
                matches, tokens, protected_flags, allow_caps_flags, lit_out, ban_out, strict=False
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
                l_no = float(l_res.get("no_stress_prob", 0.0))
                b_no = float(b_res.get("no_stress_prob", 0.0))
                avg_no = (l_no + b_no) / 2.0
                if should_skip_stress(clean, allow_all_caps=allow_caps) or is_single_initial or (
                    use_ensemble
                    and (l_no > 0.65 or b_no > 0.85 or avg_no > 0.60)
                    and key not in HOMOGRAPH_PARADIGMS
                    and morph_entry is None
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

                # Tier 0: Explicit user lexicon override
                u_entry = self.user_lexicon.get(key) if use_user_lexicon else None
                if u_entry is not None:
                    matched_kirtis = match_case(clean, u_entry["kirtis"])
                    sent_out_parts.append(matched_kirtis)
                    token_records.append(
                        TokenStress(
                            word=clean,
                            kirtis=matched_kirtis,
                            key=key,
                            changed=matched_kirtis != clean,
                            source="user_lexicon",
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

                if use_ensemble and parsed_labels:
                    morph_probs, morph_variants, morph_top = resolve_homograph_by_morph(
                        clean, parsed_labels, l_res["pos_probs"]
                    )
                    morph_weight = 2.4
                    if morph_probs:
                        morph_source = "curated_morph"
                    elif morph_entry and morph_entry["is_homograph"] and has_distinguishable_morph(morph_entry["variants"]):
                        m_cells, m_vars, m_top, m_lem = score_morph_variants(
                            clean, morph_entry["variants"], parsed_labels, l_res["pos_probs"]
                        )
                        morph_variants = m_vars
                        morph_lemma = m_lem
                        if m_cells and m_top >= 0.68:
                            morph_probs = m_cells
                            morph_top = m_top
                            morph_weight = 1.8
                            morph_source = "sqlite_morph"
                    if not morph_probs:
                        oov_cell = oov_morph_prior(clean, upos, feats, float(l_res.get("pos_conf", 0.0)))
                        if oov_cell is not None:
                            morph_probs = {oov_cell: 0.90}
                            morph_top = 0.90
                            morph_weight = 1.6
                            morph_source = "oov_morph_rule"
                else:
                    morph_weight = 2.0

                dict_cell: tuple[int, str] | None = None
                if morph_entry and not morph_entry["is_homograph"]:
                    mst = stress_of(str(morph_entry.get("default_form") or ""))
                    if mst and valid_stress_cell(clean, mst[0], mst[1]):
                        dict_cell = mst

                if use_ensemble:
                    best_cell, conf, agreed, ranked = fuse_stress_distributions(
                        clean,
                        b_res["stress_probs"],
                        l_res["stress_probs"],
                        morph_probs=morph_probs or None,
                        dict_cell=dict_cell,
                        w_morph=morph_weight,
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
                        source = "lexicon" if dict_cell is not None else "lexicon_heuristic"
                    elif morph_source in ("curated_morph", "sqlite_morph") and morph_top >= 0.55:
                        source = morph_source
                    elif morph_source == "oov_morph_rule":
                        source = "oov_morph_rule"
                    elif agreed:
                        source = "dual_consensus"
                    else:
                        source = "dual_fused"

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
                    )
                )

            sent_out_parts.append(sent[last_end:])
            rebuilt_sentences.append("".join(sent_out_parts))

        if target_words:
            want = {word_key(w) for w in target_words}
            filtered = [t for t in token_records if t.key in want]
        else:
            filtered = token_records

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return AccentResult(
            original=text,
            text=" ".join(rebuilt_sentences),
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


# Backwards-compatible alias
SotaKirtisEngine = KirtisEngine
