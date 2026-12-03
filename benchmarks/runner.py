#!/usr/bin/env python3
"""Open benchmark runner for `kirtis` across adversarial, held-out corpus, property, and TTS QA suites."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kirtis.adversarial import _is_legal_trap
from kirtis.backends import BananoBackend, LitLatOnnxBackend, has_neural_deps
from kirtis.engine import KirtisEngine
from kirtis.evalstats import (
    ERROR_KINDS,
    classify_stress_error,
    cluster_bootstrap_diff,
    expected_calibration_error,
    mcnemar_exact,
    wilson_interval,
)
from kirtis.morphology import default_cache_dir
from kirtis.phonology import (
    TOKEN_RE,
    apply_stress,
    match_case,
    normalize_kirtis,
    should_skip_stress,
    stress_of,
    strip_kirtis,
    valid_stress_cell,
    word_key,
)

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"

PredictorFn = Callable[[str, list[str]], list[dict[str, Any]]]

HELDOUT_START_ROW = 100_000
SUITE_2_REFERENCE_NOTES = [
    "Reference stress marks in meldynamics/lt-stressed-corpus are automatic (mostly the former VDU "
    "Kirtis service), not human-verified: every figure is agreement with that layer, not accuracy.",
    "Rows >= 100,000 are five Seimas-transcript documents (MATAS ste-001..003): one genre. "
    "Document ste-001-doc1 also has 234 sentences below row 100,000, i.e. inside the lexicon and "
    "fine-tuning data.",
    "kristijonas/banano-kirtis-v2 was trained on 108,324 of the corpus's 111,719 sentences, so most "
    "of this slice is training data for it and for anything fine-tuned from it. Only the lexicon "
    "and the kirtis-v1 fine-tuning step are held out here.",
    "The fusion weights and curated homograph rules were adjusted while looking at the first 492 "
    "sentences of this slice; documents other than ste-001-doc1 were not used for that.",
]


class MemoBackend:
    """Share one backend's outputs between the standalone baseline and the ensemble."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._memo: dict[tuple[str, ...], list[dict[str, Any]]] = {}

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def predict_tokens(self, tokens: list[str]) -> list[dict[str, Any]]:
        key = tuple(tokens)
        hit = self._memo.get(key)
        if hit is None:
            hit = self._inner.predict_tokens(tokens)
            self._memo[key] = hit
        return hit


def _pct(k: int, n: int) -> float:
    return round(100.0 * k / max(1, n), 2)


def _ci95(k: int, n: int) -> list[float]:
    lo, hi = wilson_interval(k, n)
    return [round(100.0 * lo, 2), round(100.0 * hi, 2)]


def _token_class(word: str, gold: str) -> str:
    """`unmarked`: the corpus leaves the token bare (initials, acronyms); else ALL-CAPS or regular."""
    if stress_of(gold) is None:
        return "unmarked"
    if len(word) >= 2 and word.isupper():
        return "all_caps"
    return "regular"


def position_matches(pred: str, accepted: set[str], raw_word: str) -> bool:
    pred_n = normalize_kirtis(pred)
    if pred_n in accepted:
        return True
    p_st = stress_of(pred_n)
    if p_st is None:
        return strip_kirtis(raw_word) in accepted
    return any((st is not None and st[0] == p_st[0]) for st in (stress_of(a) for a in accepted))


def align_predictions(target_words: list[str], pred_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx = 0
    for tw in target_words:
        tk = word_key(tw)
        chosen: dict[str, Any] = {"word": tw, "kirtis": tw, "conf": 0.0, "source": "unaligned"}
        for j in range(idx, min(len(pred_entries), idx + 6)):
            if word_key(str(pred_entries[j].get("word") or "")) == tk:
                chosen = pred_entries[j]
                idx = j + 1
                break
        out.append(chosen)
    return out


def _standalone_predictor(backend: Any, source: str) -> PredictorFn:
    """Argmax of one backend's own distribution, with no lexicon, morphology or fusion."""

    def predict(text: str, words: list[str]) -> list[dict[str, Any]]:
        toks = [t for t in TOKEN_RE.findall(normalize_kirtis(text)) if t]
        preds = backend.predict_tokens(toks)
        entries: list[dict[str, Any]] = []
        for tok, r in zip(toks, preds, strict=False):
            if not tok or not tok[0].isalpha():
                continue
            clean = strip_kirtis(tok)
            if should_skip_stress(clean) or r["no_stress_prob"] > 0.5 or not r["stress_probs"]:
                entries.append({"word": clean, "kirtis": clean, "conf": float(r["no_stress_prob"]), "source": source})
            else:
                cell, prob = max(r["stress_probs"].items(), key=lambda x: x[1])
                entries.append(
                    {
                        "word": clean,
                        "kirtis": match_case(clean, apply_stress(clean, cell[0], cell[1])),
                        "conf": float(prob),
                        "source": source,
                    }
                )
        return align_predictions(words, entries)

    return predict


def _engine_predictor(eng: KirtisEngine) -> PredictorFn:
    def predict(text: str, words: list[str]) -> list[dict[str, Any]]:
        res = eng.accentuate(text, use_user_lexicon=False)
        return align_predictions(words, [t.to_dict() for t in res.tokens])

    return predict


def build_predictors(
    engine: KirtisEngine,
    *,
    include_baselines: bool = True,
    alt_model: str | None = None,
    alt_label: str | None = None,
    engines_out: dict[str, KirtisEngine] | None = None,
) -> list[tuple[str, PredictorFn]]:
    """Systems to compare. `alt_model` adds a second XLM-R backbone, standalone and inside the ensemble.

    `engines_out`, when given, receives every ensemble engine by its system name.
    """
    predictors: list[tuple[str, PredictorFn]] = []
    lex_eng = KirtisEngine(mode="lexicon", lexicon_db=engine.morph_lexicon.db_path)
    predictors.append(("Lexicon-Only", _engine_predictor(lex_eng)))

    if engine.active_mode != "ensemble":
        return predictors

    engine._ensure_backends()
    # Memoise so the ensemble reuses the baselines' forward passes on identical token lists.
    litlat = MemoBackend(engine._litlat or LitLatOnnxBackend())
    banano = MemoBackend(engine._banano or BananoBackend(device=engine.device))
    engine._litlat = litlat  # type: ignore[assignment]
    engine._banano = banano  # type: ignore[assignment]

    if include_baselines and has_neural_deps():
        predictors.append(("LitLat-BERT ONNX", _standalone_predictor(litlat, "litlat")))
        predictors.append(("Banano-kirtis-v2", _standalone_predictor(banano, "banano")))

    alt_predictors: list[tuple[str, PredictorFn]] = []
    if alt_model:
        label = alt_label or Path(alt_model).name
        alt_backend = MemoBackend(BananoBackend(model_id=alt_model, device=engine.device))
        alt_engine = KirtisEngine(
            mode="ensemble",
            lexicon_db=engine.morph_lexicon.db_path,
            banano_model=alt_model,
            fusion_profile=engine.fusion_profile,
            device=engine.device,
        )
        alt_engine._litlat = litlat  # type: ignore[assignment]
        alt_engine._banano = alt_backend  # type: ignore[assignment]
        alt_engine._resolved_mode = "ensemble"
        if include_baselines:
            predictors.append((f"{label} (standalone)", _standalone_predictor(alt_backend, label)))
        alt_predictors.append((f"kirtis Ensemble ({label})", _engine_predictor(alt_engine)))
        if engines_out is not None:
            engines_out[f"kirtis Ensemble ({label})"] = alt_engine

    predictors.append(("kirtis Ensemble", _engine_predictor(engine)))
    if engines_out is not None:
        engines_out["kirtis Ensemble"] = engine
    predictors.extend(alt_predictors)
    return predictors


def run_suite_1(adv: dict[str, Any], predictors: list[tuple[str, PredictorFn]]) -> dict[str, Any]:
    """Curated 6-category adversarial stress & minimal-pair homograph benchmark."""
    sentences = adv["sentences"]
    pairs = adv["minimal_pairs"]
    results = []
    for sys_name, fn in predictors:
        tot_tok = exact_tok = pos_tok = sent_exact = 0
        t0 = time.perf_counter()
        errors: list[dict[str, Any]] = []
        for s in sentences:
            words = [t["word"] for t in s["tokens"]]
            preds = fn(s["text"], words)
            all_ok = True
            for g, p in zip(s["tokens"], preds, strict=False):
                tot_tok += 1
                acc = {normalize_kirtis(a) for a in g["accepted"]}
                pk = normalize_kirtis(str(p["kirtis"]))
                if position_matches(pk, acc, g["word"]):
                    pos_tok += 1
                if pk in acc:
                    exact_tok += 1
                else:
                    all_ok = False
                    errors.append({"id": s["id"], "word": g["word"], "pred": pk, "accepted": g["accepted"]})
            if all_ok:
                sent_exact += 1

        mp_pass = 0
        for mp in pairs:
            wa = [t for t in TOKEN_RE.findall(mp["sent_a"]) if t[0].isalpha()]
            wb = [t for t in TOKEN_RE.findall(mp["sent_b"]) if t[0].isalpha()]
            pa = normalize_kirtis(str(fn(mp["sent_a"], wa)[mp["idx_a"]]["kirtis"]))
            pb = normalize_kirtis(str(fn(mp["sent_b"], wb)[mp["idx_b"]]["kirtis"]))
            if pa in {normalize_kirtis(x) for x in mp["expected_a"]} and pb in {normalize_kirtis(x) for x in mp["expected_b"]}:
                mp_pass += 1

        results.append(
            {
                "system": sys_name,
                "token_exact": exact_tok,
                "token_total": tot_tok,
                "token_pct": round(100.0 * exact_tok / max(1, tot_tok), 2),
                "pos_pct": round(100.0 * pos_tok / max(1, tot_tok), 2),
                "sent_exact": sent_exact,
                "sent_total": len(sentences),
                "sent_pct": round(100.0 * sent_exact / max(1, len(sentences)), 2),
                "pair_exact": mp_pass,
                "pair_total": len(pairs),
                "pair_pct": round(100.0 * mp_pass / max(1, len(pairs)), 2),
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "errors": errors[:15],
            }
        )
    return {"systems": results}


def fetch_heldout_meldynamics(heldout_n: int = 200) -> tuple[list[dict[str, Any]], int]:
    """Load deduplicated tail rows (`>= 100,000`) of `meldynamics/lt-stressed-corpus` in corpus order.

    `heldout_n <= 0` loads every eligible row. Each row carries its source document id (`doc`).
    """
    want = heldout_n if heldout_n > 0 else 10**9
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        pq_path = hf_hub_download(
            "meldynamics/lt-stressed-corpus",
            "data/default/train.parquet",
            repo_type="dataset",
            local_files_only=True,
        )
        pf = pq.ParquetFile(pq_path)
        train_plain: set[str] = set()
        seen_eval_plain: set[str] = set()
        rows: list[dict[str, Any]] = []
        dups_skipped = 0
        seen = 0
        for batch in pf.iter_batches(
            batch_size=4096, columns=["source_dataset", "newdoc_id", "stressed_text_unicode", "tokens"]
        ):
            for sd, doc, stxt, toks in zip(
                batch.column("source_dataset").to_pylist(),
                batch.column("newdoc_id").to_pylist(),
                batch.column("stressed_text_unicode").to_pylist(),
                batch.column("tokens").to_pylist(), strict=False,
            ):
                stressed = str(stxt or "").strip()
                plain_norm = strip_kirtis(stressed).strip()
                if seen < HELDOUT_START_ROW:
                    if plain_norm:
                        train_plain.add(plain_norm)
                else:
                    orig = " ".join(str(t.get("form") or "") for t in (toks or []) if t.get("form"))
                    if orig and stressed and len(orig.split()) >= 4:
                        if plain_norm in train_plain or plain_norm in seen_eval_plain:
                            dups_skipped += 1
                        else:
                            seen_eval_plain.add(plain_norm)
                            rows.append(
                                {
                                    "source_dataset": sd,
                                    "doc": str(doc or "unknown"),
                                    "original_text": orig,
                                    "stressed_text_unicode": stressed,
                                }
                            )
                            if len(rows) >= want:
                                return rows, dups_skipped
                seen += 1
        if rows:
            return rows, dups_skipped
    except Exception:
        pass

    cache_file = default_cache_dir() / f"meldynamics_heldout_dedup_{heldout_n}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8")), 0

    rows = []
    seen_plain: set[str] = set()
    offset = HELDOUT_START_ROW
    while len(rows) < want:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=meldynamics/lt-stressed-corpus&config=default&split=train&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "kirtis-benchmark/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        batch_rows = data.get("rows", [])
        if not batch_rows:
            break
        for item in batch_rows:
            row = item.get("row") or {}
            orig = str(row.get("original_text") or "").strip()
            stressed = str(row.get("stressed_text_unicode") or "").strip()
            plain_norm = strip_kirtis(stressed).strip()
            if orig and stressed and len(orig.split()) >= 4 and plain_norm not in seen_plain:
                seen_plain.add(plain_norm)
                rows.append(
                    {
                        "source_dataset": row.get("source_dataset"),
                        "doc": str(row.get("newdoc_id") or "unknown"),
                        "original_text": orig,
                        "stressed_text_unicode": stressed,
                    }
                )
                if len(rows) >= want:
                    break
        offset += 100
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, 0


def _compute_ece(conf_correct_pairs: list[tuple[float, bool]], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    return round(expected_calibration_error(conf_correct_pairs, n_bins), 4)


def run_suite_2(
    predictors: list[tuple[str, PredictorFn]],
    engine: KirtisEngine,
    heldout_n: int = 200,
    *,
    docs: set[str] | None = None,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Agreement with the automatic stress layer of `meldynamics/lt-stressed-corpus` rows `>= 100,000`.

    Reports Wilson 95% intervals, per-document and per-token-class breakdowns, error kinds, and a
    paired comparison (discordant counts, sentence-cluster bootstrap, exact McNemar) of the last
    system against every other one. See `SUITE_2_REFERENCE_NOTES` for what this slice can and
    cannot show.
    """
    try:
        rows, dups_skipped = fetch_heldout_meldynamics(heldout_n)
    except Exception as exc:
        return {"error": str(exc), "systems": []}

    aligned_rows: list[tuple[str, list[str], list[str], str]] = []
    for row in rows:
        doc = str(row.get("doc") or "unknown")
        if docs and doc not in docs:
            continue
        orig_w = [t for t in TOKEN_RE.findall(row["original_text"]) if t[0].isalpha()]
        gold_toks = TOKEN_RE.findall(normalize_kirtis(row["stressed_text_unicode"]))
        gold_w = [normalize_kirtis(t) for t in gold_toks if t[0].isalpha()]
        if len(orig_w) == len(gold_w) and len(orig_w) >= 3 and all(word_key(o) == word_key(g) for o, g in zip(orig_w, gold_w, strict=False)):
            aligned_rows.append((row["original_text"], orig_w, gold_w, doc))

    # Flat per-token bookkeeping shared by every system
    tok_sent: list[int] = []
    tok_doc: list[str] = []
    tok_stratum: list[str] = []
    tok_class: list[str] = []
    for si, (_orig_txt, orig_w, gold_w, doc) in enumerate(aligned_rows):
        for ow, gw in zip(orig_w, gold_w, strict=False):
            me = engine.morph_lexicon.lookup(ow)
            tok_sent.append(si)
            tok_doc.append(doc)
            tok_stratum.append("oov" if me is None else ("homograph" if me.get("is_homograph") else "unambig_lex"))
            tok_class.append(_token_class(ow, gw))
    n_tok = len(tok_sent)
    n_sent = len(aligned_rows)
    doc_names = sorted(set(tok_doc))

    results = []
    sys_hits: dict[str, list[bool]] = {}
    for sys_name, fn in predictors:
        hits: list[bool] = []
        pos_ok = 0
        cal_pairs: list[tuple[float, bool]] = []
        kinds = dict.fromkeys(ERROR_KINDS, 0)
        t0 = time.perf_counter()
        for orig_txt, orig_w, gold_w, _doc in aligned_rows:
            preds = fn(orig_txt, orig_w)
            for ow, gw, p_item in zip(orig_w, gold_w, preds, strict=False):
                pw = normalize_kirtis(str(p_item["kirtis"]))
                is_exact = pw == gw
                hits.append(is_exact)
                conf = float(p_item.get("conf", p_item.get("confidence", 1.0)))
                cal_pairs.append((max(0.0, min(1.0, conf)), is_exact))
                if is_exact or position_matches(pw, {gw}, ow):
                    pos_ok += 1
                if not is_exact:
                    kinds[classify_stress_error(pw, gw) or "other"] += 1
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        sys_hits[sys_name] = hits

        exact = sum(hits)
        bad_sents = {tok_sent[i] for i, ok in enumerate(hits) if not ok}
        sent_ok = n_sent - len(bad_sents)

        def _group(labels: list[str], name: str, hits: list[bool] = hits) -> dict[str, Any]:
            idx = [i for i, lab in enumerate(labels) if lab == name]
            k = sum(1 for i in idx if hits[i])
            return {"exact": k, "total": len(idx), "pct": _pct(k, len(idx)) if idx else None, "ci95": _ci95(k, len(idx)) if idx else None}

        hom = _group(tok_stratum, "homograph")
        oov = _group(tok_stratum, "oov")
        results.append(
            {
                "system": sys_name,
                "token_exact": exact,
                "token_total": n_tok,
                "token_pct": _pct(exact, n_tok),
                "token_ci95": _ci95(exact, n_tok),
                "token_errors": n_tok - exact,
                "pos_pct": _pct(pos_ok, n_tok),
                "sent_exact": sent_ok,
                "sent_total": n_sent,
                "sent_pct": _pct(sent_ok, n_sent),
                "sent_ci95": _ci95(sent_ok, n_sent),
                "homograph_exact": hom["exact"],
                "homograph_total": hom["total"],
                "homograph_pct": hom["pct"],
                "oov_exact": oov["exact"],
                "oov_total": oov["total"],
                "oov_pct": oov["pct"],
                "ece": _compute_ece(cal_pairs),
                "error_kinds": kinds,
                "by_class": {c: _group(tok_class, c) for c in ("regular", "all_caps", "unmarked")},
                "by_doc": {d: _group(tok_doc, d) for d in doc_names},
                "tok_per_sec": round(n_tok / elapsed_s, 1),
                "ms": round(elapsed_s * 1000.0, 1),
            }
        )

    # Paired comparison of the last (primary) system against each other system
    paired: list[dict[str, Any]] = []
    if len(predictors) >= 2:
        primary = predictors[-1][0]
        ph = sys_hits[primary]
        for other, _fn in predictors[:-1]:
            oh = sys_hits[other]
            only_p = sum(1 for a, b in zip(ph, oh, strict=False) if a and not b)
            only_o = sum(1 for a, b in zip(ph, oh, strict=False) if b and not a)
            diff, lo, hi = cluster_bootstrap_diff(ph, oh, tok_sent, n_boot=n_boot)
            paired.append(
                {
                    "system": primary,
                    "versus": other,
                    "only_system_correct": only_p,
                    "only_versus_correct": only_o,
                    "diff_pp": round(100.0 * diff, 3),
                    "diff_ci95_pp": [round(100.0 * lo, 3), round(100.0 * hi, 3)],
                    "mcnemar_p": mcnemar_exact(only_p, only_o),
                }
            )

    fixed_vs_banano = broke_vs_banano = 0
    if "Banano-kirtis-v2" in sys_hits and "kirtis Ensemble" in sys_hits:
        for bw, sw in zip(sys_hits["Banano-kirtis-v2"], sys_hits["kirtis Ensemble"], strict=False):
            if sw and not bw:
                fixed_vs_banano += 1
            elif bw and not sw:
                broke_vs_banano += 1

    return {
        "reference_notes": SUITE_2_REFERENCE_NOTES,
        "sentences_used": n_sent,
        "tokens_used": n_tok,
        "duplicates_skipped": dups_skipped,
        "docs": {d: {"sentences": len({tok_sent[i] for i in range(n_tok) if tok_doc[i] == d}), "tokens": tok_doc.count(d)} for d in doc_names},
        "token_classes": {c: tok_class.count(c) for c in ("regular", "all_caps", "unmarked")},
        "homograph_tokens": tok_stratum.count("homograph"),
        "oov_tokens": tok_stratum.count("oov"),
        "timing_note": "Ensemble rows reuse the standalone rows' memoised model outputs, so their tok_per_sec excludes model inference.",
        "systems": results,
        "paired": paired,
        "kirtis_fixed_banano": fixed_vs_banano,
        "kirtis_broke_banano": broke_vs_banano,
    }


def run_suite_4(engine: KirtisEngine, adv: dict[str, Any]) -> dict[str, Any]:
    """Metamorphic & phonological property invariants (idempotency, spelling, legality, quote-invariance, U+0307)."""
    import unicodedata

    idemp_fails = spell_fails = legality_fails = quote_fails = 0
    for s in adv["sentences"]:
        txt = s["text"]
        r1 = engine.accentuate(txt, use_user_lexicon=False)
        r2 = engine.accentuate(r1.text, use_user_lexicon=False)
        if r1.text != r2.text:
            idemp_fails += 1
        alpha_gold = [t["word"] for t in s["tokens"] if t["word"] and t["word"][0].isalpha()]
        if len(alpha_gold) != len(r1.tokens):
            spell_fails += 1
        for w_orig, t_res in zip(alpha_gold, r1.tokens, strict=False):
            if word_key(t_res.kirtis) != word_key(w_orig):
                spell_fails += 1
            st = stress_of(t_res.kirtis)
            if st is not None and not valid_stress_cell(w_orig, st[0], st[1]):
                legality_fails += 1
        if len(s["tokens"]) <= 12:
            wrapped = f"„{txt}“ — tarė jis."
            rw = engine.accentuate(wrapped, use_user_lexicon=False)
            if [t.kirtis.lower() for t in r1.tokens] != [t.kirtis.lower() for t in rw.tokens[: len(r1.tokens)]]:
                quote_fails += 1

    corrupted_in = "Švytėjo mažasis Ai\u0307\u0303tvaras ypati\u0307\u0300ngoje pirkiojè."
    corrupted_out = engine.accentuate_text(corrupted_in, use_user_lexicon=False)
    nfd = unicodedata.normalize("NFD", corrupted_out)
    has_bad_dot = any(ord(c) == 0x0307 and i > 0 and nfd[i - 1] in ("i", "I") for i, c in enumerate(nfd))
    return {
        "idempotency_passed": idemp_fails == 0,
        "spelling_passed": spell_fails == 0,
        "legality_passed": legality_fails == 0,
        "quote_wrap_mismatches": quote_fails,
        "u0307_hygiene_passed": not has_bad_dot,
    }


def _find_target_pred(sent_text: str, target_word: str, fn: PredictorFn) -> str:
    words = [t for t in TOKEN_RE.findall(sent_text) if t and t[0].isalpha()]
    preds = fn(sent_text, words)
    tk = word_key(target_word)
    for w, p in zip(words, preds, strict=False):
        if word_key(w) == tk:
            return normalize_kirtis(str(p["kirtis"]))
    return target_word


def run_suite_5(morph_adv: dict[str, Any], predictors: list[tuple[str, PredictorFn]]) -> dict[str, Any]:
    """25 minimal morph-contrast pairs + complex morphosyntax sentences."""
    pairs = morph_adv["minimal_pairs"]
    complex_sents = morph_adv.get("complex_sentences") or []
    results = []
    for sys_name, fn in predictors:
        pair_pass = 0
        t0 = time.perf_counter()
        for mp in pairs:
            pa = _find_target_pred(mp["sent_a"], mp["word"], fn)
            pb = _find_target_pred(mp["sent_b"], mp["word"], fn)
            if pa in {normalize_kirtis(x) for x in mp["expected_a"]} and pb in {normalize_kirtis(x) for x in mp["expected_b"]}:
                pair_pass += 1
        cmp_exact = cmp_total = 0
        for cs in complex_sents:
            words = [t["word"] for t in cs["tokens"]]
            preds = fn(cs["text"], words)
            for g, p in zip(cs["tokens"], preds, strict=False):
                cmp_total += 1
                if normalize_kirtis(str(p["kirtis"])) in {normalize_kirtis(a) for a in g["accepted"]}:
                    cmp_exact += 1
        results.append(
            {
                "system": sys_name,
                "pair_exact": pair_pass,
                "pair_total": len(pairs),
                "pair_pct": round(100.0 * pair_pass / max(1, len(pairs)), 2),
                "complex_exact": cmp_exact,
                "complex_total": cmp_total,
                "complex_pct": round(100.0 * cmp_exact / max(1, cmp_total), 2),
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        )
    return {"systems": results}


def run_suite_6(engine: KirtisEngine, tts_adv: dict[str, Any], fn: PredictorFn) -> dict[str, Any]:
    """TTS adversarial watchlist checks: trap legality, tag stripping, per-sentence homographs, 60 hard tokens."""
    illegal_traps = 0
    tag_leaks = 0
    per_sent_fails = 0
    tag_words = {"short", "long", "pause", "breath", "sigh", "yawn", "whispers", "whispering"}

    for sc in tts_adv.get("multi_sentence_scenes", []):
        plan = engine.build_adversarial_audit(sc["sentences"])
        for k in plan.stress_hints:
            if k in tag_words:
                tag_leaks += 1
        for t in plan.targets:
            if t.key in tag_words:
                tag_leaks += 1
            if t.trap_kirtis and not _is_legal_trap(t.word, t.trap_kirtis):
                illegal_traps += 1
        for s_idx, exp_map in enumerate(sc.get("expected_per_sentence", [])):
            toks_by_key = {
                t["key"]: t["kirtis"]
                for t in (plan.sentence_results[s_idx].get("tokens") or [])
            }
            for wkey, acc_list in exp_map.items():
                got = normalize_kirtis(str(toks_by_key.get(word_key(wkey)) or ""))
                if got.casefold() not in {normalize_kirtis(a).casefold() for a in acc_list}:
                    per_sent_fails += 1
        for dw in sc.get("distinct_stress_words", []):
            exps = {t.expected_kirtis.casefold() for t in plan.targets if t.key == word_key(dw)}
            if len(exps) < 2:
                per_sent_fails += 1

    hard_tot = hard_exact = hard_pos = 0
    hard_errors: list[dict[str, Any]] = []
    for hs in tts_adv.get("hard_sentences", []):
        words = [t["word"] for t in hs["tokens"]]
        preds = fn(hs["text"], words)
        for g, p in zip(hs["tokens"], preds, strict=False):
            hard_tot += 1
            acc = {normalize_kirtis(a) for a in g["accepted"]}
            pk = normalize_kirtis(str(p["kirtis"]))
            if pk in acc:
                hard_exact += 1
                hard_pos += 1
            else:
                if position_matches(pk, acc, g["word"]):
                    hard_pos += 1
                hard_errors.append({"id": hs["id"], "word": g["word"], "pred": pk, "accepted": g["accepted"]})

    return {
        "trap_legality_passed": illegal_traps == 0,
        "tag_cleanliness_passed": tag_leaks == 0,
        "per_sentence_homograph_passed": per_sent_fails == 0,
        "hard_token_exact": hard_exact,
        "hard_token_total": hard_tot,
        "hard_token_pct": round(100.0 * hard_exact / max(1, hard_tot), 2),
        "hard_pos_pct": round(100.0 * hard_pos / max(1, hard_tot), 2),
        "hard_errors": hard_errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run kirtis open Lithuanian accentuation benchmark suites")
    ap.add_argument("--suites", default="1,4,5,6", help="Comma-separated suite IDs among 1,2,4,5,6")
    ap.add_argument("--heldout-n", type=int, default=200, help="Tail sentences for Suite 2 (0 = every eligible row)")
    ap.add_argument("--heldout-docs", default="", help="Comma-separated newdoc_id values to keep in Suite 2")
    ap.add_argument("--model", default=None, help="Extra XLM-R backbone (HF id or local path) to benchmark standalone and in the ensemble")
    ap.add_argument("--model-label", default=None, help="Display name for --model")
    ap.add_argument("--fusion-profile", default="auto", choices=("auto", "default", "kirtis", "banano"), help="Fusion profile of the ensembles")
    ap.add_argument("--lexicon-only", action="store_true", help="Benchmark zero-ML lexicon mode only")
    ap.add_argument("--lexicon-db", type=Path, help="Optional path to lt_morph_lexicon.sqlite")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    suite_ids = {s.strip() for s in args.suites.split(",") if s.strip()}
    engine = KirtisEngine(
        mode="lexicon" if args.lexicon_only else "auto",
        lexicon_db=args.lexicon_db,
        fusion_profile=args.fusion_profile,
        lazy=False,
    )
    engines: dict[str, KirtisEngine] = {}
    predictors = build_predictors(
        engine,
        include_baselines=not args.lexicon_only,
        alt_model=None if args.lexicon_only else args.model,
        alt_label=args.model_label,
        engines_out=engines,
    )
    by_name = dict(predictors)
    primary_fn = by_name.get("kirtis Ensemble", predictors[-1][1])
    alt_engines = {name: eng for name, eng in engines.items() if name != "kirtis Ensemble"}
    adv = json.loads((DATA_DIR / "curated_adversarial.json").read_text(encoding="utf-8"))
    morph_adv = json.loads((DATA_DIR / "morph_minimal_pairs.json").read_text(encoding="utf-8"))
    tts_adv = json.loads((DATA_DIR / "tts_adversarial.json").read_text(encoding="utf-8"))

    lex_stats = engine.morph_lexicon.stats()
    lex_stats["db_path"] = Path(str(lex_stats.get("db_path") or "")).name  # no local paths in reports
    report: dict[str, Any] = {
        "engine_mode": engine.active_mode,
        "fusion_profile": engine._effective_fusion_profile(),
        "lexicon_stats": lex_stats,
    }
    if "1" in suite_ids:
        report["suite_1"] = run_suite_1(adv, predictors)
    if "2" in suite_ids:
        docs = {d.strip() for d in args.heldout_docs.split(",") if d.strip()}
        report["suite_2"] = run_suite_2(predictors, engine=engine, heldout_n=args.heldout_n, docs=docs or None)
    if "4" in suite_ids:
        report["suite_4"] = run_suite_4(engine, adv)
        for name, eng in alt_engines.items():
            report.setdefault("suite_4_alt", {})[name] = run_suite_4(eng, adv)
    if "5" in suite_ids:
        report["suite_5"] = run_suite_5(morph_adv, predictors)
    if "6" in suite_ids:
        report["suite_6"] = run_suite_6(engine, tts_adv, primary_fn)
        for name, eng in alt_engines.items():
            report.setdefault("suite_6_alt", {})[name] = run_suite_6(eng, tts_adv, by_name[name])

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
