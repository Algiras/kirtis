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


def build_predictors(engine: KirtisEngine, *, include_baselines: bool = True) -> list[tuple[str, PredictorFn]]:
    predictors: list[tuple[str, PredictorFn]] = []

    def lexicon_only(text: str, words: list[str]) -> list[dict[str, Any]]:
        lex_eng = KirtisEngine(mode="lexicon", lexicon_db=engine.morph_lexicon.db_path)
        res = lex_eng.accentuate(text, use_user_lexicon=False)
        return align_predictions(words, [t.to_dict() for t in res.tokens])

    predictors.append(("Lexicon-Only", lexicon_only))

    if include_baselines and engine.active_mode == "ensemble" and has_neural_deps():
        litlat = engine._litlat or LitLatOnnxBackend()
        banano = engine._banano or BananoBackend(device=engine.device)

        def litlat_only(text: str, words: list[str]) -> list[dict[str, Any]]:
            toks = [t for t in TOKEN_RE.findall(normalize_kirtis(text)) if t]
            preds = litlat.predict_tokens(toks)
            entries: list[dict[str, Any]] = []
            for tok, r in zip(toks, preds, strict=False):
                if not tok or not tok[0].isalpha():
                    continue
                clean = strip_kirtis(tok)
                if should_skip_stress(clean) or r["no_stress_prob"] > 0.5 or not r["stress_probs"]:
                    entries.append({"word": clean, "kirtis": clean, "conf": float(r["no_stress_prob"]), "source": "litlat"})
                else:
                    cell, prob = max(r["stress_probs"].items(), key=lambda x: x[1])
                    entries.append(
                        {
                            "word": clean,
                            "kirtis": match_case(clean, apply_stress(clean, cell[0], cell[1])),
                            "conf": float(prob),
                            "source": "litlat",
                        }
                    )
            return align_predictions(words, entries)

        def banano_only(text: str, words: list[str]) -> list[dict[str, Any]]:
            toks = [t for t in TOKEN_RE.findall(normalize_kirtis(text)) if t]
            preds = banano.predict_tokens(toks)
            entries: list[dict[str, Any]] = []
            for tok, r in zip(toks, preds, strict=False):
                if not tok or not tok[0].isalpha():
                    continue
                clean = strip_kirtis(tok)
                if should_skip_stress(clean) or r["no_stress_prob"] > 0.5 or not r["stress_probs"]:
                    entries.append({"word": clean, "kirtis": clean, "conf": float(r["no_stress_prob"]), "source": "banano"})
                else:
                    cell, prob = max(r["stress_probs"].items(), key=lambda x: x[1])
                    entries.append(
                        {
                            "word": clean,
                            "kirtis": match_case(clean, apply_stress(clean, cell[0], cell[1])),
                            "conf": float(prob),
                            "source": "banano",
                        }
                    )
            return align_predictions(words, entries)

        predictors.append(("LitLat-BERT ONNX", litlat_only))
        predictors.append(("Banano-kirtis-v2", banano_only))

    if engine.active_mode == "ensemble":
        def kirtis_ensemble(text: str, words: list[str]) -> list[dict[str, Any]]:
            res = engine.accentuate(text, use_user_lexicon=False)
            return align_predictions(words, [t.to_dict() for t in res.tokens])

        predictors.append(("kirtis Ensemble", kirtis_ensemble))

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
    """Load strictly held-out, deduplicated rows (`>= 100,000`) from `meldynamics/lt-stressed-corpus`."""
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
        for batch in pf.iter_batches(batch_size=4096, columns=["source_dataset", "stressed_text_unicode", "tokens"]):
            for sd, stxt, toks in zip(
                batch.column("source_dataset").to_pylist(),
                batch.column("stressed_text_unicode").to_pylist(),
                batch.column("tokens").to_pylist(), strict=False,
            ):
                stressed = str(stxt or "").strip()
                plain_norm = strip_kirtis(stressed).strip()
                if seen < 100_000:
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
                                {"source_dataset": sd, "original_text": orig, "stressed_text_unicode": stressed}
                            )
                            if len(rows) >= heldout_n:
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
    offset = 100_000
    while len(rows) < heldout_n:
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
                rows.append({"source_dataset": row.get("source_dataset"), "original_text": orig, "stressed_text_unicode": stressed})
                if len(rows) >= heldout_n:
                    break
        offset += 100
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, 0


def _compute_ece(conf_correct_pairs: list[tuple[float, bool]], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    if not conf_correct_pairs:
        return 0.0
    total = len(conf_correct_pairs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [
            (c, ok)
            for c, ok in conf_correct_pairs
            if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
        ]
        if not bucket:
            continue
        acc = sum(1 for _c, ok in bucket if ok) / len(bucket)
        avg_conf = sum(c for c, _ok in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - avg_conf)
    return round(ece, 4)


def run_suite_2(
    predictors: list[tuple[str, PredictorFn]],
    engine: KirtisEngine,
    heldout_n: int = 200,
) -> dict[str, Any]:
    """Zero-leakage, deduplicated & stratified evaluation on `meldynamics/lt-stressed-corpus` (>= 100k)."""
    try:
        rows, dups_skipped = fetch_heldout_meldynamics(heldout_n)
    except Exception as exc:
        return {"error": str(exc), "systems": []}

    aligned_rows: list[tuple[str, list[str], list[str]]] = []
    for row in rows:
        orig_w = [t for t in TOKEN_RE.findall(row["original_text"]) if t[0].isalpha()]
        gold_toks = TOKEN_RE.findall(normalize_kirtis(row["stressed_text_unicode"]))
        gold_w = [normalize_kirtis(t) for t in gold_toks if t[0].isalpha()]
        if len(orig_w) == len(gold_w) and len(orig_w) >= 3 and all(word_key(o) == word_key(g) for o, g in zip(orig_w, gold_w, strict=False)):
            aligned_rows.append((row["original_text"], orig_w, gold_w))

    token_strata: list[list[str]] = []
    hom_tot_ref = oov_tot_ref = 0
    for _orig_txt, orig_w, _gold_w in aligned_rows:
        row_s: list[str] = []
        for ow in orig_w:
            me = engine.morph_lexicon.lookup(ow)
            if me is None:
                row_s.append("oov")
                oov_tot_ref += 1
            elif me.get("is_homograph"):
                row_s.append("homograph")
                hom_tot_ref += 1
            else:
                row_s.append("unambig_lex")
        token_strata.append(row_s)

    results = []
    sys_preds: dict[str, list[list[str]]] = {}
    for sys_name, fn in predictors:
        tot = exact = pos_ok = sent_ok = 0
        hom_tot = hom_ok = oov_tot = oov_ok = 0
        cal_pairs: list[tuple[float, bool]] = []
        per_sent: list[list[str]] = []
        t0 = time.perf_counter()
        for (orig_txt, orig_w, gold_w), strata in zip(aligned_rows, token_strata, strict=False):
            preds = fn(orig_txt, orig_w)
            p_strs = [normalize_kirtis(str(p["kirtis"])) for p in preds]
            per_sent.append(p_strs)
            s_good = True
            for ow, gw, p_item, pw, st_cls in zip(orig_w, gold_w, preds, p_strs, strata, strict=False):
                tot += 1
                is_exact = pw == gw
                conf = float(p_item.get("conf", p_item.get("confidence", 1.0)))
                cal_pairs.append((max(0.0, min(1.0, conf)), is_exact))
                if st_cls == "homograph":
                    hom_tot += 1
                    if is_exact:
                        hom_ok += 1
                elif st_cls == "oov":
                    oov_tot += 1
                    if is_exact:
                        oov_ok += 1
                if is_exact:
                    exact += 1
                    pos_ok += 1
                else:
                    s_good = False
                    if position_matches(pw, {gw}, ow):
                        pos_ok += 1
            if s_good:
                sent_ok += 1
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        sys_preds[sys_name] = per_sent
        results.append(
            {
                "system": sys_name,
                "token_exact": exact,
                "token_total": tot,
                "token_pct": round(100.0 * exact / max(1, tot), 2),
                "pos_pct": round(100.0 * pos_ok / max(1, tot), 2),
                "sent_exact": sent_ok,
                "sent_total": len(aligned_rows),
                "sent_pct": round(100.0 * sent_ok / max(1, len(aligned_rows)), 2),
                "homograph_exact": hom_ok,
                "homograph_total": hom_tot,
                "homograph_pct": round(100.0 * hom_ok / max(1, hom_tot), 2) if hom_tot else None,
                "oov_exact": oov_ok,
                "oov_total": oov_tot,
                "oov_pct": round(100.0 * oov_ok / max(1, oov_tot), 2) if oov_tot else None,
                "ece": _compute_ece(cal_pairs),
                "tok_per_sec": round(tot / elapsed_s, 1),
                "ms": round(elapsed_s * 1000.0, 1),
            }
        )

    fixed_vs_banano = broke_vs_banano = 0
    if "Banano-kirtis-v2" in sys_preds and "kirtis Ensemble" in sys_preds:
        for (_txt, _ow, gold_w), bp_s, sp_s in zip(aligned_rows, sys_preds["Banano-kirtis-v2"], sys_preds["kirtis Ensemble"], strict=False):
            for gw, bw, sw in zip(gold_w, bp_s, sp_s, strict=False):
                if bw != gw and sw == gw:
                    fixed_vs_banano += 1
                elif bw == gw and sw != gw:
                    broke_vs_banano += 1

    return {
        "sentences_used": len(aligned_rows),
        "duplicates_skipped": dups_skipped,
        "homograph_tokens": hom_tot_ref,
        "oov_tokens": oov_tot_ref,
        "systems": results,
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
    ap.add_argument("--heldout-n", type=int, default=200, help="Held-out sentences for Suite 2")
    ap.add_argument("--lexicon-only", action="store_true", help="Benchmark zero-ML lexicon mode only")
    ap.add_argument("--lexicon-db", type=Path, help="Optional path to lt_morph_lexicon.sqlite")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    suite_ids = {s.strip() for s in args.suites.split(",") if s.strip()}
    engine = KirtisEngine(
        mode="lexicon" if args.lexicon_only else "auto",
        lexicon_db=args.lexicon_db,
        lazy=False,
    )
    predictors = build_predictors(engine, include_baselines=not args.lexicon_only)
    adv = json.loads((DATA_DIR / "curated_adversarial.json").read_text(encoding="utf-8"))
    morph_adv = json.loads((DATA_DIR / "morph_minimal_pairs.json").read_text(encoding="utf-8"))
    tts_adv = json.loads((DATA_DIR / "tts_adversarial.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "engine_mode": engine.active_mode,
        "lexicon_stats": engine.morph_lexicon.stats(),
    }
    if "1" in suite_ids:
        report["suite_1"] = run_suite_1(adv, predictors)
    if "2" in suite_ids:
        report["suite_2"] = run_suite_2(predictors, engine=engine, heldout_n=args.heldout_n)
    if "4" in suite_ids:
        report["suite_4"] = run_suite_4(engine, adv)
    if "5" in suite_ids:
        report["suite_5"] = run_suite_5(morph_adv, predictors)
    if "6" in suite_ids:
        report["suite_6"] = run_suite_6(engine, tts_adv, predictors[-1][1])

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
