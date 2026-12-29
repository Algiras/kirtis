#!/usr/bin/env python3
"""Open benchmark runner for `kirtis`: adversarial, corpus-agreement, hand-stressed gold, property, and TTS QA suites."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter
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
from kirtis.goldset import gold_words, load_gold_sentences, stress_mark_count
from kirtis.liepaset import load_liepa_phrases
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
from kirtis.variants import ACCEPTED, ATTESTED, VariantTable, estimate_full_credit, load_variants

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
VARIANTS_FILE = DATA_DIR / "accent_variants.json"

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


SUITE_3_REFERENCE_NOTES = [
    "Reference stress was placed by hand by the book's editor after Dabartinės lietuvių kalbos žodynas "
    "(7th ed., 2012) and VLKK recommendations, so these figures are accuracy against one human "
    "annotator, with no second annotator to measure agreement against.",
    "Where a word has accepted stress variants the book prints the first one, or the second where "
    "verse metre needs it. The main (strict) score counts a prediction equal to an accepted variant "
    "the book did not print as an error; `variant_aware` is a second score that credits it.",
    "The text is literary: poetry and prose by 50 authors from the 16th to the 21st century, with "
    "archaic, dialectal and clipped verse forms. It does not represent news, speech or technical text.",
    "The reference reaches the scorer through PDF text extraction. Tokens with no stress mark in it "
    "(foreign words, initials, letter names, and a few words the print leaves bare) are scored as "
    "'should stay unmarked' and reported as their own class.",
    "No fusion constant, rule or model was tuned on this set. It stops being a clean test set the "
    "moment anything is.",
]
VARIANT_NOTES = [
    "The strict score is the main one. The variant-aware score also counts a prediction as right when DŽ or BŽ lists "
    "it as a stress variant of the form the book prints, in the same grammatical slot.",
    "The variant list was written after the systems' errors on this text were known. The words were taken from the "
    "tokens that any benchmarked system gets wrong, pooled over all systems, and one list is applied to all of them. "
    "It can only raise a score, so the variant-aware figures are not a clean test result.",
    "A form found only in LKŽ (historical or dialect usage) is counted as attested and gets no credit.",
    "Words that were not looked up get no credit, so the variant-aware score misses accepted variants. "
    "`estimated_full_credit` scales the credit found in a random sample of the less frequent words to all of them; "
    "it rests on a few credited tokens, so its interval is wide and approximate.",
]
TIMING_NOTE = "Ensemble rows reuse the standalone rows' memoised model outputs, so their tok_per_sec excludes model inference."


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
    alt_models: list[tuple[str, str | None]] | None = None,
    engines_out: dict[str, KirtisEngine] | None = None,
) -> list[tuple[str, PredictorFn]]:
    """Systems to compare. Each `(model, label)` of `alt_models` adds one more XLM-R backbone,
    standalone and inside the ensemble.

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
    for alt_model, alt_label in alt_models or ():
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


def _score_systems(
    aligned_rows: list[tuple[str, list[str], list[str], str]],
    predictors: list[tuple[str, PredictorFn]],
    engine: KirtisEngine,
    *,
    n_boot: int = 1000,
    all_pairs: bool = False,
    top_errors: int = 0,
    extra_pairs: list[tuple[str, str]] | None = None,
    only_marked: bool = False,
    variants: VariantTable | None = None,
) -> dict[str, Any]:
    """Score every system on `(text, words, reference_words, group)` rows against one reference.

    Shared by Suite 2 (automatic reference) and Suite 3 (hand-stressed reference): exact-match
    counts with Wilson 95% intervals, per-group and per-token-class breakdowns, error kinds, and
    paired comparisons (discordant counts, sentence-cluster bootstrap, exact McNemar) of the last
    system against every other one, or of every pair when `all_pairs` is set. `extra_pairs` are
    further `(system, versus)` comparisons, returned separately as `paired_extra`. With `only_marked`,
    words the reference leaves without a stress mark are not scored at all (for references where a
    missing mark means "no hint given", not "unstressed"). With `variants`, a second set of counts,
    intervals and paired tests that credits accepted stress variants is returned as `variant_aware`;
    every other figure stays strict.
    """
    # Flat per-token bookkeeping shared by every system
    tok_sent: list[int] = []
    tok_doc: list[str] = []
    tok_stratum: list[str] = []
    tok_class: list[str] = []
    tok_key: list[str] = []
    for si, (_orig_txt, orig_w, gold_w, doc) in enumerate(aligned_rows):
        for ow, gw in zip(orig_w, gold_w, strict=False):
            if only_marked and stress_of(gw) is None:
                continue
            me = engine.morph_lexicon.lookup(ow)
            tok_sent.append(si)
            tok_doc.append(doc)
            tok_stratum.append("oov" if me is None else ("homograph" if me.get("is_homograph") else "unambig_lex"))
            tok_class.append(_token_class(ow, gw))
            tok_key.append(word_key(ow))
    n_tok = len(tok_sent)
    n_sent = len(aligned_rows)
    doc_names = sorted(set(tok_doc))

    results = []
    sys_hits: dict[str, list[bool]] = {}
    lenient_hits: dict[str, list[bool]] = {}
    lenient_rows: list[dict[str, Any]] = []
    for sys_name, fn in predictors:
        hits: list[bool] = []
        pos_ok = 0
        cal_pairs: list[tuple[float, bool]] = []
        kinds = dict.fromkeys(ERROR_KINDS, 0)
        misses: dict[tuple[str, str], int] = {}
        matches: list[str | None] = []
        t0 = time.perf_counter()
        for orig_txt, orig_w, gold_w, _doc in aligned_rows:
            preds = fn(orig_txt, orig_w)
            for ow, gw, p_item in zip(orig_w, gold_w, preds, strict=False):
                if only_marked and stress_of(gw) is None:
                    continue
                pw = normalize_kirtis(str(p_item["kirtis"]))
                is_exact = pw == gw
                hits.append(is_exact)
                conf = float(p_item.get("conf", p_item.get("confidence", 1.0)))
                cal_pairs.append((max(0.0, min(1.0, conf)), is_exact))
                if is_exact or position_matches(pw, {gw}, ow):
                    pos_ok += 1
                if variants is not None:
                    matches.append(None if is_exact else variants.match(ow, pw, gw))
                if not is_exact:
                    kinds[classify_stress_error(pw, gw) or "other"] += 1
                    if top_errors:
                        miss_key = (pw.casefold(), gw.casefold())
                        misses[miss_key] = misses.get(miss_key, 0) + 1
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
        if top_errors:
            # Isolated word forms only: no reference sentence text leaves this function.
            ranked = sorted(misses.items(), key=lambda kv: (-kv[1], kv[0]))[:top_errors]
            results[-1]["top_errors"] = [{"pred": p, "reference": g, "count": c} for (p, g), c in ranked]

        if variants is not None:
            lenient = [ok or m == ACCEPTED for ok, m in zip(hits, matches, strict=True)]
            lenient_hits[sys_name] = lenient
            k = sum(lenient)
            k_sent = n_sent - len({tok_sent[i] for i, ok in enumerate(lenient) if not ok})
            lenient_rows.append(
                {
                    "system": sys_name,
                    "strict_exact": exact,
                    "token_exact": k,
                    "token_total": n_tok,
                    "token_pct": _pct(k, n_tok),
                    "token_ci95": _ci95(k, n_tok),
                    "credited": k - exact,
                    "attested_not_credited": matches.count(ATTESTED),
                    "sent_exact": k_sent,
                    "sent_total": n_sent,
                    "sent_pct": _pct(k_sent, n_sent),
                    "sent_ci95": _ci95(k_sent, n_sent),
                    "missed_by_spelling": Counter(k for k, ok in zip(tok_key, hits, strict=True) if not ok),
                    "credited_by_spelling": Counter(k for k, m in zip(tok_key, matches, strict=True) if m == ACCEPTED),
                }
            )

    # Paired comparisons: the last (primary) system against each other one, or every pair
    names = [name for name, _fn in predictors]
    pairs = (
        [(names[j], names[i]) for j in range(len(names) - 1, 0, -1) for i in range(j)]
        if all_pairs
        else [(names[-1], other) for other in names[:-1]]
    )

    def _compare(primary: str, other: str, by_system: dict[str, list[bool]] = sys_hits) -> dict[str, Any]:
        ph, oh = by_system[primary], by_system[other]
        only_p = sum(1 for a, b in zip(ph, oh, strict=False) if a and not b)
        only_o = sum(1 for a, b in zip(ph, oh, strict=False) if b and not a)
        diff, lo, hi = cluster_bootstrap_diff(ph, oh, tok_sent, n_boot=n_boot)
        return {
            "system": primary,
            "versus": other,
            "only_system_correct": only_p,
            "only_versus_correct": only_o,
            "diff_pp": round(100.0 * diff, 3),
            "diff_ci95_pp": [round(100.0 * lo, 3), round(100.0 * hi, 3)],
            "mcnemar_p": mcnemar_exact(only_p, only_o),
        }

    paired = [_compare(primary, other) for primary, other in pairs]
    paired_extra = [_compare(a, b) for a, b in extra_pairs or () if a in sys_hits and b in sys_hits]

    variant_aware = None
    if variants is not None:
        missed = [k for k, oks in zip(tok_key, zip(*sys_hits.values(), strict=True), strict=True) if not all(oks)]
        variant_aware = {
            "pool_tokens": len(missed),
            "pool_spellings": dict(Counter(missed)),
            "systems": lenient_rows,
            "paired": [_compare(primary, other, lenient_hits) for primary, other in pairs],
        }

    return {
        "sentences_used": n_sent,
        "tokens_used": n_tok,
        "docs": {d: {"sentences": len({tok_sent[i] for i in range(n_tok) if tok_doc[i] == d}), "tokens": tok_doc.count(d)} for d in doc_names},
        "token_classes": {c: tok_class.count(c) for c in ("regular", "all_caps", "unmarked")},
        "homograph_tokens": tok_stratum.count("homograph"),
        "oov_tokens": tok_stratum.count("oov"),
        "systems": results,
        "paired": paired,
        "paired_extra": paired_extra,
        "hits": sys_hits,
        "variant_aware": variant_aware,
    }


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

    # With several extra backbones, also compare them with each other standalone (later against earlier)
    standalone = [name for name, _fn in predictors if name.endswith(" (standalone)")]
    model_pairs = [(standalone[j], standalone[i]) for j in range(len(standalone) - 1, 0, -1) for i in range(j)]
    scored = _score_systems(aligned_rows, predictors, engine, n_boot=n_boot, extra_pairs=model_pairs)
    sys_hits = scored["hits"]

    fixed_vs_banano = broke_vs_banano = 0
    if "Banano-kirtis-v2" in sys_hits and "kirtis Ensemble" in sys_hits:
        for bw, sw in zip(sys_hits["Banano-kirtis-v2"], sys_hits["kirtis Ensemble"], strict=False):
            if sw and not bw:
                fixed_vs_banano += 1
            elif bw and not sw:
                broke_vs_banano += 1

    return {
        "reference_notes": SUITE_2_REFERENCE_NOTES,
        "sentences_used": scored["sentences_used"],
        "tokens_used": scored["tokens_used"],
        "duplicates_skipped": dups_skipped,
        "docs": scored["docs"],
        "token_classes": scored["token_classes"],
        "homograph_tokens": scored["homograph_tokens"],
        "oov_tokens": scored["oov_tokens"],
        "timing_note": TIMING_NOTE,
        "systems": scored["systems"],
        "paired": scored["paired"],
        **({"paired_models": scored["paired_extra"]} if scored["paired_extra"] else {}),
        "kirtis_fixed_banano": fixed_vs_banano,
        "kirtis_broke_banano": broke_vs_banano,
    }


def corpus_ngram_overlap(sentences: list[list[str]], n: int = 6) -> dict[str, Any] | None:
    """Count sentences sharing an `n`-word sequence with `meldynamics/lt-stressed-corpus`.

    A leak check for Suite 3: the corpus is training data for the lexicon and the XLM-R
    backbones. Returns None when the corpus parquet is not in the local Hugging Face cache.
    """
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        pq_path = hf_hub_download(
            "meldynamics/lt-stressed-corpus", "data/default/train.parquet", repo_type="dataset", local_files_only=True
        )
        pf = pq.ParquetFile(pq_path)
    except Exception:
        return None
    wanted: dict[tuple[str, ...], list[int]] = {}
    checkable = 0
    for si, words in enumerate(sentences):
        keys = [word_key(w) for w in words]
        if len(keys) >= n:
            checkable += 1
        for i in range(len(keys) - n + 1):
            wanted.setdefault(tuple(keys[i : i + n]), []).append(si)
    hit_train: set[int] = set()
    hit_tail: set[int] = set()
    row = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["tokens"]):
        for toks in batch.column("tokens").to_pylist():
            forms = [str(t.get("form") or "").casefold() for t in (toks or [])]
            forms = [f for f in forms if f and f[0].isalpha()]
            for i in range(len(forms) - n + 1):
                hit = wanted.get(tuple(forms[i : i + n]))
                if hit:
                    (hit_train if row < HELDOUT_START_ROW else hit_tail).update(hit)
            row += 1
    return {
        "ngram": n,
        "sentences_checked": checkable,
        "sentences_too_short": len(sentences) - checkable,
        "shared_with_rows_below_100k": len(hit_train),
        "shared_with_rows_from_100k": len(hit_tail - hit_train),
        "corpus_rows_scanned": row,
    }


def run_suite_3(
    predictors: list[tuple[str, PredictorFn]],
    engine: KirtisEngine,
    *,
    gold_file: Path | None = None,
    gold_n: int = 0,
    n_boot: int = 1000,
    check_corpus_overlap: bool = True,
    variants_file: Path | None = VARIANTS_FILE,
) -> dict[str, Any]:
    """Accuracy against hand-placed stress (see `kirtis.goldset` for the source and its licence).

    Same machinery and report shape as Suite 2, with genre parts in place of documents and a
    paired comparison of every pair of systems. `gold_n > 0` keeps an evenly spaced subsample.
    `variants_file` adds the second, variant-aware score next to the strict one (None leaves it out).
    No reference sentence text is written to the report, only counts and isolated word forms.
    """
    try:
        rows, source = load_gold_sentences(gold_file)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "systems": []}

    aligned_rows: list[tuple[str, list[str], list[str], str]] = []
    seen_plain: set[str] = set()
    dups_skipped = misaligned = 0
    for row in rows:
        plain_text = strip_kirtis(row["text"])
        plain_w, gold_w = gold_words(row["text"])
        if len(plain_w) < 3:
            misaligned += 1
            continue
        if plain_text in seen_plain:
            dups_skipped += 1
            continue
        seen_plain.add(plain_text)
        aligned_rows.append((plain_text, plain_w, gold_w, str(row.get("part") or "unknown")))
    if gold_n > 0 and len(aligned_rows) > gold_n:
        step = len(aligned_rows) / gold_n
        aligned_rows = [aligned_rows[int(i * step)] for i in range(gold_n)]

    table, variants_doc = load_variants(variants_file) if variants_file else (None, None)
    scored = _score_systems(aligned_rows, predictors, engine, n_boot=n_boot, all_pairs=True, top_errors=25, variants=table)
    for y in scored["systems"]:
        y["by_part"] = y.pop("by_doc")
    variant_aware = scored["variant_aware"]
    if variant_aware and variants_doc:
        # Coverage: how much of the pool of tokens that some system gets wrong was looked up at all
        pool = variant_aware.pop("pool_spellings")
        looked_up = {word_key(w) for w in variants_doc["looked_up"]}
        sample = variants_doc.get("selection", {}).get("random_sample")
        for y in variant_aware["systems"]:
            y["errors_looked_up"] = sum(n for w, n in y.pop("missed_by_spelling").items() if w in looked_up)
            credited = y.pop("credited_by_spelling")
            if sample:
                y["estimated_full_credit"] = estimate_full_credit(credited, sample["lemmas"], sample["population"])
        variant_aware = {
            "notes": VARIANT_NOTES,
            "dictionaries_accessed": variants_doc["accessed"],
            "pool_tokens": variant_aware["pool_tokens"],
            "pool_spellings": len(pool),
            "looked_up_tokens": sum(n for w, n in pool.items() if w in looked_up),
            "looked_up_spellings": sum(1 for w in pool if w in looked_up),
            "accepted_entries": sum(1 for e in variants_doc["entries"] if e["status"] == ACCEPTED),
            "attested_entries": sum(1 for e in variants_doc["entries"] if e["status"] == ATTESTED),
            "systems": variant_aware["systems"],
            "paired": variant_aware["paired"],
        }
    return {
        "reference_notes": SUITE_3_REFERENCE_NOTES,
        "source": source,
        "sentences_extracted": len(rows),
        "sentences_used": scored["sentences_used"],
        "tokens_used": scored["tokens_used"],
        "stress_marks": sum(stress_mark_count(g) for _t, _w, gold_w, _p in aligned_rows for g in gold_w),
        "duplicates_skipped": dups_skipped,
        "unaligned_skipped": misaligned,
        "subsample": gold_n if gold_n > 0 else None,
        "parts": scored["docs"],
        "token_classes": scored["token_classes"],
        "homograph_tokens": scored["homograph_tokens"],
        "oov_tokens": scored["oov_tokens"],
        "corpus_overlap": corpus_ngram_overlap([w for _t, w, _g, _p in aligned_rows]) if check_corpus_overlap else None,
        "timing_note": TIMING_NOTE,
        "systems": scored["systems"],
        "paired": scored["paired"],
        **({"variant_aware": variant_aware} if variant_aware else {}),
    }


SUITE_7_REFERENCE_NOTES = [
    "Reference stress was reconstructed by the LIEPA synthesizer's text processor (phonology_engine) and "
    "corrected by listening on a subset. It is not hand-verified, so these figures are agreement with a "
    "second tool, not accuracy.",
    "A word without a mark in the reference carries no information there (hints are optional), so only "
    "marked words are scored; a phrase counts as whole when all its marked words agree.",
    "LIEPA writes an acute on the short i/u of a mixed diphthong; those marks are rewritten as the standard "
    "grave before scoring. Marks that stay illegal, and words the four speakers' transcripts stress differently, are not scored.",
    "The phrases are short read prompts (about five words), often sentence fragments without punctuation, "
    "so systems get less context than in running text.",
]


def run_suite_7(
    predictors: list[tuple[str, PredictorFn]],
    engine: KirtisEngine,
    *,
    liepa_file: Path | None = None,
    min_words: int = 3,
    n_boot: int = 1000,
    check_corpus_overlap: bool = True,
) -> dict[str, Any]:
    """Agreement with the stress of the LIEPA synthesis prompts (see `kirtis.liepaset`), on marked words only."""
    try:
        phrases, source = load_liepa_phrases(liepa_file)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "systems": []}

    aligned_rows: list[tuple[str, list[str], list[str], str]] = []
    too_short = no_marks = 0
    for ph in phrases:
        if len(ph["words"]) < min_words:
            too_short += 1
            continue
        if not any(stress_of(f) is not None for f in ph["reference"]):
            no_marks += 1
            continue
        aligned_rows.append((ph["text"], ph["words"], ph["reference"], "phrases"))

    scored = _score_systems(aligned_rows, predictors, engine, n_boot=n_boot, all_pairs=True, top_errors=25, only_marked=True)
    for y in scored["systems"]:
        y.pop("by_doc", None)
    return {
        "reference_notes": SUITE_7_REFERENCE_NOTES,
        "source": source,
        "phrases_used": scored["sentences_used"],
        "phrases_too_short": too_short,
        "phrases_without_marks": no_marks,
        "words_in_phrases": sum(len(w) for _t, w, _g, _d in aligned_rows),
        "sentences_used": scored["sentences_used"],
        "tokens_used": scored["tokens_used"],
        "token_classes": scored["token_classes"],
        "homograph_tokens": scored["homograph_tokens"],
        "oov_tokens": scored["oov_tokens"],
        "corpus_overlap": corpus_ngram_overlap([w for _t, w, _g, _p in aligned_rows]) if check_corpus_overlap else None,
        "timing_note": TIMING_NOTE,
        "systems": scored["systems"],
        "paired": scored["paired"],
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
    ap.add_argument("--suites", default="1,4,5,6", help="Comma-separated suite IDs among 1,2,3,4,5,6,7")
    ap.add_argument("--heldout-n", type=int, default=200, help="Tail sentences for Suite 2 (0 = every eligible row)")
    ap.add_argument("--heldout-docs", default="", help="Comma-separated newdoc_id values to keep in Suite 2")
    ap.add_argument(
        "--gold-file",
        type=Path,
        help="Suite 3 reference: the chrestomathy PDF, or hand-accented .jsonl/.txt (default: download the PDF into the cache)",
    )
    ap.add_argument("--liepa-file", type=Path, help="Suite 7 reference: a cached liepa_tts_text.jsonl (default: fetch the text columns into the cache)")
    ap.add_argument("--gold-n", type=int, default=0, help="Evenly spaced Suite 3 subsample size (0 = every sentence)")
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        help="Extra XLM-R backbone (HF id or local path) to benchmark standalone and in the ensemble; repeat to compare several",
    )
    ap.add_argument("--model-label", action="append", default=[], help="Display name for --model, in the same order")
    ap.add_argument("--fusion-profile", default="auto", choices=("auto", "default", "lexicon", "kirtis", "banano"), help="Fusion profile of the ensembles")
    ap.add_argument("--lexicon-only", action="store_true", help="Benchmark zero-ML lexicon mode only")
    ap.add_argument("--lexicon-db", type=Path, help="Optional path to lt_morph_lexicon.sqlite")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    suite_ids = {s.strip() for s in args.suites.split(",") if s.strip()}
    if len(args.model_label) > len(args.model):
        ap.error("more --model-label values than --model values")
    alt_models = [(m, args.model_label[i] if i < len(args.model_label) else None) for i, m in enumerate(args.model)]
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
        alt_models=None if args.lexicon_only else alt_models,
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
    if "3" in suite_ids:
        report["suite_3"] = run_suite_3(predictors, engine=engine, gold_file=args.gold_file, gold_n=args.gold_n)
    if "7" in suite_ids:
        report["suite_7"] = run_suite_7(predictors, engine=engine, liepa_file=args.liepa_file)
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
