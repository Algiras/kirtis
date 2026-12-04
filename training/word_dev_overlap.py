#!/usr/bin/env python3
"""Measure how much of the word-level dev set also occurs in the training sentences.

The word dev file holds every form of lemmas that were held out of the *word list*. The sentence
part of the training data is a separate source, so a held-out form can still occur in a training
sentence. This script counts those forms and, for each `--model`, reports accuracy separately on
dev words that occur in the training sentences and on those that do not.

With `--metrics`, the result is stored in that `training_metrics.json` under `word_dev_overlap`,
where `scripts/render_model_card.py` picks it up.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyarrow.parquet as pq  # noqa: E402
import train_kirtis_v1 as tm  # noqa: E402

from kirtis.phonology import normalize_kirtis, word_key  # noqa: E402


def training_sentences(parquet_path: Path, max_train: int) -> tuple[list[str], int]:
    """The plain sentences `train_kirtis_v1.py` trains on for this `--max-train`, and how many were available."""
    blocked = tm.load_blocked_sentences()
    rows = pq.read_table(parquet_path, columns=["original_text", "stressed_text_unicode"]).to_pylist()
    seen: set[str] = set()
    pairs: list[str] = []
    for row in rows[:98_000]:
        plain = " ".join(str(row["original_text"] or "").split())
        gold = " ".join(str(row["stressed_text_unicode"] or "").split())
        if not plain or not gold:
            continue
        key = plain.casefold()
        if key in blocked or key in seen:
            continue
        seen.add(key)
        pairs.append(plain)
    available = len(pairs)
    if available > max_train:
        step = available / float(max_train)
        pairs = [pairs[int(i * step)] for i in range(max_train)]
    return pairs, available


def sentence_vocabulary(sentences: list[str]) -> set[str]:
    vocab: set[str] = set()
    for sent in sentences:
        for m in tm.TOKEN_RE.finditer(sent):
            tok = m.group(0)
            if tok and tok[0].isalpha():
                vocab.add(word_key(tok))
    return vocab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--word-dev", type=Path, required=True, help="word_stress_dev.jsonl")
    ap.add_argument("--parquet", type=Path, default=None, help="Corpus parquet (default: the cached meldynamics/lt-stressed-corpus)")
    ap.add_argument("--max-train", type=int, default=36_000, help="The --max-train of the training run being described")
    ap.add_argument("--max-word-dev", type=int, default=400)
    ap.add_argument("--words-per-example", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=PATH", help="Model to score on the evaluated sample; repeatable")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--metrics", type=Path, help="training_metrics.json to update with the result")
    args = ap.parse_args(argv)

    parquet = args.parquet or tm.find_cached_parquet()
    sentences, available = training_sentences(parquet, args.max_train)
    vocab = sentence_vocabulary(sentences)

    records: list[tuple[str, str]] = []
    with args.word_dev.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                word, stressed = str(rec.get("word") or ""), str(rec.get("stressed") or "")
                if word and stressed and " " not in word:
                    records.append((word, stressed))
    # Same shuffle and cut as `load_word_examples`, so this is the sample the training run scored.
    random.Random(args.seed).shuffle(records)
    sample = records[: args.max_word_dev * args.words_per_example]
    in_sent = [word_key(w) in vocab for w, _ in sample]

    result: dict[str, Any] = {
        "training_sentences": len(sentences),
        "training_sentences_available": available,
        "dev_forms": len(records),
        "dev_forms_in_training_sentences": sum(word_key(w) in vocab for w, _ in records),
        "sample_forms": len(sample),
        "sample_forms_in_training_sentences": sum(in_sent),
        "systems": {},
    }

    if args.model:
        from benchmarks.runner import _standalone_predictor

        from kirtis.backends import BananoBackend

        for spec in args.model:
            label, sep, path = spec.partition("=")
            if not sep:
                ap.error(f"--model expects LABEL=PATH, got {spec!r}")
            fn = _standalone_predictor(BananoBackend(model_id=path, device=args.device), label)
            hits: list[bool] = []
            for i in range(0, len(sample), args.words_per_example):
                chunk = sample[i : i + args.words_per_example]
                words = [w for w, _ in chunk]
                preds = fn(" ".join(words), words)
                hits += [normalize_kirtis(str(p["kirtis"])) == normalize_kirtis(g) for p, (_w, g) in zip(preds, chunk, strict=False)]
            seen_hits = [h for h, s in zip(hits, in_sent, strict=False) if s]
            new_hits = [h for h, s in zip(hits, in_sent, strict=False) if not s]
            result["systems"][label] = {
                "all": [sum(hits), len(hits)],
                "in_training_sentences": [sum(seen_hits), len(seen_hits)],
                "not_in_training_sentences": [sum(new_hits), len(new_hits)],
            }
            print(f"[overlap] {label}: {result['systems'][label]}", flush=True)

    if args.metrics:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        metrics["word_dev_overlap"] = result
        args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
