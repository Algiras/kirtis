"""Fine-tune `Algimantas/kirtis-v1` from Banano-kirtis-v2 on `meldynamics/lt-stressed-corpus`.

Train rows 0..97,999, dev rows 98,000..99,999; rows >= 100,000 are never read here.
Two limits on what the resulting numbers mean: the corpus stress layer is automatic
(VDU Kirtis output, not hand-verified), and the base model was itself trained on
most of the corpus, including rows used for dev and for benchmark Suite 2.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from kirtis.backends.banano import decode_word, stress_distribution
from kirtis.phonology import (
    ACC_NAMES,
    MARK_TO_ACC,
    TOKEN_RE,
    mark_word,
    normalize_kirtis,
    nucleus_groups,
    stress_of,
    strip_kirtis,
    validate_kirtis,
    word_key,
)
from kirtis.training_labels import corpus_labels

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benchmarks" / "data"
DEFAULT_OUT = ROOT / "out" / "kirtis-v1"


def find_cached_parquet() -> Path:
    """Locate the cached `meldynamics/lt-stressed-corpus` parquet snapshot."""
    pattern = str(
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--meldynamics--lt-stressed-corpus"
        / "snapshots"
        / "*"
        / "data"
        / "*"
        / "*.parquet"
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            "Cached meldynamics/lt-stressed-corpus parquet not found under ~/.cache/huggingface/hub."
        )
    return Path(matches[0])


def load_blocked_sentences(data_dir: Path = DATA_DIR) -> set[str]:
    """Collect every normalized benchmark sentence so training/dev stay 100% leak-free."""
    blocked: set[str] = set()
    for fname in ("curated_adversarial.json", "morph_minimal_pairs.json", "tts_adversarial.json"):
        p = data_dir / fname
        if not p.is_file():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        for mp in payload.get("minimal_pairs") or []:
            for k in ("sent_a", "sent_b"):
                s = " ".join(str(mp.get(k) or "").split()).casefold()
                if s:
                    blocked.add(s)
        for key in ("sentences", "complex_sentences", "hard_sentences"):
            for item in payload.get(key) or []:
                s = " ".join(str(item.get("text") or "").split()).casefold()
                if s:
                    blocked.add(s)
        for scene in payload.get("multi_sentence_scenes") or []:
            for raw_s in scene.get("sentences") or []:
                s = " ".join(str(raw_s).split()).casefold()
                if s:
                    blocked.add(s)
    return blocked


@dataclass
class EncodedExample:
    tokens: list[str]
    word_labels: list[int]
    gold_words: list[str]
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    word_subword_pos: list[tuple[int, int]]  # (word_idx, first_subword_idx)


def _encode_word_labels(
    plain_tokens: list[str],
    gold_tokens: list[str | None],
    stats: dict[str, int],
) -> list[int] | None:
    if len(plain_tokens) != len(gold_tokens) or not plain_tokens:
        return None
    out: list[int] = []
    for p_tok, g_tok in zip(plain_tokens, gold_tokens, strict=False):
        if not p_tok or not p_tok[0].isalpha():
            out.append(-100)
            continue
        if g_tok is None:
            stats["masked_unknown_or_fallback"] = stats.get("masked_unknown_or_fallback", 0) + 1
            out.append(-100)
            continue
        if word_key(p_tok) != word_key(g_tok):
            return None

        clean = strip_kirtis(p_tok)
        g_norm = normalize_kirtis(g_tok)
        st = stress_of(g_norm)
        if st is None:
            stats["unaccented_alpha"] += 1
            out.append(0)
            continue

        stats["stressed_alpha"] += 1
        if validate_kirtis(g_norm):
            stats["skipped_illegal"] += 1
            out.append(-100)
            continue

        pos, mark = st
        acc = MARK_TO_ACC.get(mark)
        if acc is None:
            stats["skipped_unmapped"] += 1
            out.append(-100)
            continue
        acc_idx = ACC_NAMES.index(acc)
        groups = nucleus_groups(clean)
        chosen_syl: int | None = None
        for si in range(min(12, len(groups))):
            if normalize_kirtis(mark_word(clean, si, acc)) == g_norm:
                chosen_syl = si
                break
        if chosen_syl is None:
            for si, grp in enumerate(groups):
                if si < 12 and pos in grp and normalize_kirtis(mark_word(clean, si, acc)) == g_norm:
                    chosen_syl = si
                    break
        if chosen_syl is None:
            stats["skipped_unmapped"] += 1
            out.append(-100)
            continue

        stats["mapped_stressed"] += 1
        out.append(1 + chosen_syl * 3 + acc_idx)
    return out


def _tokenize_example(
    tokens: list[str],
    word_labels: list[int],
    gold_words: list[str],
    tokenizer: Any,
    max_length: int,
) -> EncodedExample | None:
    enc = tokenizer(
        [tokens],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(enc["input_ids"][0])
    attn_mask = list(enc["attention_mask"][0])
    word_ids = enc.word_ids(0)
    labels = [-100] * len(input_ids)
    word_subword_pos: list[tuple[int, int]] = []
    seen_words: set[int] = set()
    has_label = False
    for sw_idx, wid in enumerate(word_ids):
        if wid is None or wid in seen_words:
            continue
        seen_words.add(wid)
        lbl = word_labels[wid]
        if lbl != -100:
            labels[sw_idx] = lbl
            word_subword_pos.append((wid, sw_idx))
            has_label = True
    if not has_label:
        return None
    return EncodedExample(
        tokens=tokens,
        word_labels=word_labels,
        gold_words=gold_words,
        input_ids=input_ids,
        attention_mask=attn_mask,
        labels=labels,
        word_subword_pos=word_subword_pos,
    )


def build_datasets(
    parquet_path: Path,
    tokenizer: Any,
    *,
    max_train: int = 36_000,
    max_dev: int = 1_500,
    max_length: int = 160,
    caps_prob: float = 0.03,
    seed: int = 42,
    label_policy: str = "legacy",
) -> tuple[list[EncodedExample], list[EncodedExample], dict[str, int]]:
    """Build row-based dev and exclude its documents from the fine-tuning split."""
    blocked = load_blocked_sentences()
    pf = pq.ParquetFile(parquet_path)
    columns = ["original_text", "stressed_text_unicode", "source_file", "newdoc_id"]
    if label_policy == "provenance":
        columns.append("tokens")
    doc_columns = ["source_file", "newdoc_id"]
    dev_docs = set()
    offset = 0
    for batch in pf.iter_batches(batch_size=8192, columns=doc_columns):
        start = max(0, 98_000 - offset)
        stop = min(batch.num_rows, 100_000 - offset)
        if start < stop:
            dev_docs.update(
                (row["source_file"], row["newdoc_id"])
                for row in batch.slice(start, stop - start).to_pylist()
            )
        offset += batch.num_rows
        if offset >= 100_000:
            break

    seen_norm: set[str] = set()
    train_pairs: list[tuple[list[str], list[str | None]]] = []
    dev_pairs: list[tuple[list[str], list[str | None]]] = []
    row_idx = 0
    doc_filtered = 0
    unmapped_rows = 0
    for batch in pf.iter_batches(batch_size=2048, columns=columns):
        for row in batch.slice(0, min(batch.num_rows, 100_000 - row_idx)).to_pylist():
            cur_idx = row_idx
            row_idx += 1
            if cur_idx < 98_000 and (row["source_file"], row["newdoc_id"]) in dev_docs:
                doc_filtered += 1
                continue
            plain = " ".join(str(row["original_text"] or "").split())
            gold = " ".join(str(row["stressed_text_unicode"] or "").split())
            if not plain or not gold:
                continue
            norm_key = normalize_kirtis(strip_kirtis(plain)).casefold()
            if norm_key in blocked or norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            p_toks = TOKEN_RE.findall(plain)
            gold_toks: list[str | None]
            if label_policy == "provenance":
                aligned = corpus_labels(p_toks, row["tokens"])
                if aligned is None:
                    unmapped_rows += 1
                    continue
                gold_toks = aligned
            else:
                gold_toks = list(TOKEN_RE.findall(gold))
            (train_pairs if cur_idx < 98_000 else dev_pairs).append((p_toks, gold_toks))
        if row_idx >= 100_000:
            break

    rng = random.Random(seed)
    if len(train_pairs) > max_train:
        step = len(train_pairs) / float(max_train)
        train_pairs = [train_pairs[int(i * step)] for i in range(max_train)]
    if len(dev_pairs) > max_dev:
        dev_pairs = dev_pairs[:max_dev]

    stats: dict[str, int] = {
        "rows_scanned": row_idx,
        "train_candidates": len(train_pairs),
        "dev_candidates": len(dev_pairs),
        "unaccented_alpha": 0,
        "stressed_alpha": 0,
        "mapped_stressed": 0,
        "skipped_illegal": 0,
        "skipped_unmapped": 0,
        "caps_augmented": 0,
    }

    stats["train_rows_in_dev_documents"] = doc_filtered
    stats["dev_document_count"] = len(dev_docs)

    stats["unmapped_rows"] = unmapped_rows

    def encode_rows(
        rows: list[tuple[list[str], list[str | None]]], *, augment: bool
    ) -> list[EncodedExample]:
        examples = []
        for p_toks, gold in rows:
            w_labels = _encode_word_labels(p_toks, gold, stats)
            if w_labels is None:
                continue
            # Keep evaluation spelling in sync with augmentation.
            if augment and rng.random() < caps_prob:
                p_toks = [t.upper() for t in p_toks]
                gold = [g.upper() if g else None for g in gold]
                stats["caps_augmented"] += 1
            ex = _tokenize_example(
                p_toks, w_labels, [g or p for p, g in zip(p_toks, gold, strict=True)],
                tokenizer, max_length,
            )
            if ex is not None:
                examples.append(ex)
        return examples

    train_ex = encode_rows(train_pairs, augment=True)
    dev_ex = encode_rows(dev_pairs, augment=False)

    stats["train_examples"] = len(train_ex)
    stats["dev_examples"] = len(dev_ex)
    return train_ex, dev_ex, stats


def load_word_examples(
    path: Path,
    tokenizer: Any,
    *,
    words_per_example: int = 12,
    max_examples: int = 12_000,
    max_length: int = 160,
    seed: int = 42,
    stats: dict[str, int] | None = None,
) -> list[EncodedExample]:
    """Turn `build_word_dataset.py` records into training examples of `words_per_example` isolated words.

    Each record is `{"word": plain, "stressed": form}` with one known stress pattern. Words are
    shuffled and packed several per example, so the model has to stress each one without context.
    """
    stats = stats if stats is not None else {}
    for key in ("unaccented_alpha", "stressed_alpha", "mapped_stressed", "skipped_illegal", "skipped_unmapped"):
        stats.setdefault(key, 0)
    records: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            word, stressed = str(rec.get("word") or ""), str(rec.get("stressed") or "")
            if word and stressed and " " not in word:
                records.append((word, stressed))
    random.Random(seed).shuffle(records)
    examples: list[EncodedExample] = []
    for i in range(0, len(records), max(1, words_per_example)):
        if len(examples) >= max_examples:
            break
        chunk = records[i : i + words_per_example]
        p_toks = [w for w, _ in chunk]
        g_toks = [g for _, g in chunk]
        w_labels = _encode_word_labels(p_toks, g_toks, stats)
        if w_labels is None:
            continue
        ex = _tokenize_example(p_toks, w_labels, g_toks, tokenizer, max_length)
        if ex is not None:
            examples.append(ex)
    stats["word_records"] = len(records)
    stats["word_examples"] = len(examples)
    return examples


class _TokenDataset(Dataset[EncodedExample]):
    def __init__(self, items: list[EncodedExample]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> EncodedExample:
        return self.items[idx]


def _make_collate_fn(pad_token_id: int) -> Any:
    def _collate(batch: list[EncodedExample]) -> dict[str, Any]:
        max_l = max(len(x.input_ids) for x in batch)
        input_ids: list[list[int]] = []
        attn_masks: list[list[int]] = []
        labels: list[list[int]] = []
        for ex in batch:
            pad_n = max_l - len(ex.input_ids)
            input_ids.append(ex.input_ids + [pad_token_id] * pad_n)
            attn_masks.append(ex.attention_mask + [0] * pad_n)
            labels.append(ex.labels + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "examples": batch,
        }

    return _collate


def _build_length_bucketed_batches(
    items: list[EncodedExample],
    batch_size: int,
    rng: random.Random,
) -> list[list[EncodedExample]]:
    ordered = sorted(items, key=lambda x: len(x.input_ids))
    # Add light chunk-shuffle so sequence lengths stay tight while batches vary each epoch
    buckets = [ordered[i : i + batch_size * 8] for i in range(0, len(ordered), batch_size * 8)]
    batches: list[list[EncodedExample]] = []
    for bkt in buckets:
        rng.shuffle(bkt)
        for i in range(0, len(bkt), batch_size):
            batches.append(bkt[i : i + batch_size])
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate_dev(
    model: Any,
    dev_items: list[EncodedExample],
    pad_token_id: int,
    device: str,
    batch_size: int = 32,
) -> dict[str, float]:
    """Token accuracy, sentence exactness and ECE on `dev_items`, counting words the reference leaves unmarked."""
    model.eval()
    collate = _make_collate_fn(pad_token_id)
    loader = DataLoader(_TokenDataset(dev_items), batch_size=batch_size, shuffle=False, collate_fn=collate)

    tok_ok = 0
    tok_tot = 0
    sent_ok = 0
    sent_tot = 0
    conf_pairs: list[tuple[float, bool]] = []

    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits.float().cpu()
        probs = torch.softmax(logits, dim=-1).numpy()

        for b_idx, ex in enumerate(batch["examples"]):
            sent_all_ok = True
            sent_has_tok = False
            for wid, sw_idx in ex.word_subword_pos:
                gold_w = normalize_kirtis(ex.gold_words[wid])
                sent_has_tok = True
                word = ex.tokens[wid]
                pred_w, conf = decode_word(word, stress_distribution(word, probs[b_idx, sw_idx]))
                pred_w = normalize_kirtis(pred_w)

                correct = pred_w == gold_w
                tok_tot += 1
                if correct:
                    tok_ok += 1
                else:
                    sent_all_ok = False
                conf_pairs.append((conf, correct))
            if sent_has_tok:
                sent_tot += 1
                if sent_all_ok:
                    sent_ok += 1

    # Expected Calibration Error (10 bins)
    ece = 0.0
    if conf_pairs:
        for b in range(10):
            lo, hi = b / 10.0, (b + 1) / 10.0
            in_bin = [pair for pair in conf_pairs if (lo <= pair[0] < hi or (b == 9 and pair[0] == 1.0))]
            if not in_bin:
                continue
            avg_c = sum(p for p, _ in in_bin) / len(in_bin)
            avg_a = sum(1.0 for _, ok in in_bin if ok) / len(in_bin)
            ece += (len(in_bin) / len(conf_pairs)) * abs(avg_c - avg_a)

    model.train()
    return {
        "dev_tok_acc": round(100.0 * tok_ok / max(1, tok_tot), 3),
        "dev_tok_exact": tok_ok,
        "dev_tok_total": tok_tot,
        "dev_sent_acc": round(100.0 * sent_ok / max(1, sent_tot), 3),
        "dev_sent_exact": sent_ok,
        "dev_sent_total": sent_tot,
        "dev_ece": round(ece, 5),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune Algimantas/kirtis-v1 on meldynamics/lt-stressed-corpus rows 0..97,999.")
    ap.add_argument("--base-model", type=str, default="kristijonas/banano-kirtis-v2")
    ap.add_argument("--base-revision", help="Hugging Face model commit SHA")
    ap.add_argument(
        "--label-policy",
        choices=("legacy", "provenance"),
        default="legacy",
        help="legacy: words without a mark are taught as unstressed. provenance: only marks from trusted sources are "
        "used and every other word is ignored, so nothing teaches or checks unstressed words.",
    )
    ap.add_argument("--parquet", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-train", type=int, default=36_000)
    ap.add_argument("--max-dev", type=int, default=1_500)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze-layers", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--caps-prob", type=float, default=0.03)
    ap.add_argument("--kl-weight", type=float, default=0.0, help="Optional KL anchoring weight against frozen base model")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay for trainable weights (e.g. 0.999)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--word-data", type=Path, default=None, help="word_stress_train.jsonl from build_word_dataset.py: isolated stressed words mixed into training")
    ap.add_argument("--word-dev", type=Path, default=None, help="word_stress_dev.jsonl: words of lemmas absent from --word-data, evaluated separately")
    ap.add_argument("--words-per-example", type=int, default=12)
    ap.add_argument("--max-word-examples", type=int, default=12_000)
    ap.add_argument("--max-word-dev", type=int, default=400, help="Word-dev examples (each holds --words-per-example words)")
    ap.add_argument(
        "--select-on",
        choices=("sentence", "word", "mean"),
        default="sentence",
        help="Which dev accuracy picks the saved checkpoint; 'word' and 'mean' need --word-dev",
    )
    ap.add_argument("--dry-run", action="store_true", help="Build the datasets, score the base model on a dev sample, take two training steps, save nothing")
    args = ap.parse_args(argv)
    if args.select_on != "sentence" and args.word_dev is None:
        ap.error("--select-on word/mean needs --word-dev")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    pq_path = args.parquet or find_cached_parquet()
    print(f"[kirtis-v1] device={device} base={args.base_model} parquet={pq_path}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision, local_files_only=True)
    train_items, dev_items, data_stats = build_datasets(
        pq_path,
        tokenizer,
        max_train=args.max_train,
        max_dev=args.max_dev,
        max_length=args.max_length,
        caps_prob=args.caps_prob,
        seed=args.seed,
        label_policy=args.label_policy,
    )
    map_rate = 100.0 * data_stats["mapped_stressed"] / max(1, data_stats["stressed_alpha"])
    print(f"[kirtis-v1] dataset stats: {json.dumps(data_stats)} map_rate={map_rate:.2f}%", flush=True)

    word_stats: dict[str, int] = {}
    word_dev_items: list[EncodedExample] = []
    if args.word_data is not None:
        word_train = load_word_examples(
            args.word_data,
            tokenizer,
            words_per_example=args.words_per_example,
            max_examples=args.max_word_examples,
            max_length=args.max_length,
            seed=args.seed,
            stats=word_stats,
        )
        train_items = train_items + word_train
    if args.word_dev is not None:
        word_dev_stats: dict[str, int] = {}
        word_dev_items = load_word_examples(
            args.word_dev,
            tokenizer,
            words_per_example=args.words_per_example,
            max_examples=args.max_word_dev,
            max_length=args.max_length,
            seed=args.seed,
            stats=word_dev_stats,
        )
        word_stats["word_dev_examples"] = len(word_dev_items)
    if word_stats:
        print(f"[kirtis-v1] word data: {json.dumps(word_stats)} train_examples_total={len(train_items)}", flush=True)
    if args.dry_run:
        dev_items = dev_items[:64]
        word_dev_items = word_dev_items[:64]

    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        revision=args.base_revision,
        local_files_only=True,
        attn_implementation="eager",
    )
    if hasattr(model, "roberta"):
        for param in model.roberta.embeddings.parameters():
            param.requires_grad = False
        for layer_idx in range(min(args.freeze_layers, len(model.roberta.encoder.layer))):
            for param in model.roberta.encoder.layer[layer_idx].parameters():
                param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[kirtis-v1] trainable={trainable_params / 1e6:.1f}M / total={total_params / 1e6:.1f}M "
        f"(frozen_layers=0..{args.freeze_layers - 1})",
        flush=True,
    )
    model.to(device)

    teacher_model: Any | None = None
    if args.kl_weight > 0.0:
        teacher_model = AutoModelForTokenClassification.from_pretrained(
            args.base_model,
            revision=args.base_revision,
            local_files_only=True,
            attn_implementation="eager",
        ).eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
        teacher_model.to(device)

    ema_shadow: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0.0:
        ema_shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _eval_all() -> dict[str, float]:
        """Sentence dev metrics, plus `word_dev_*` on unseen-lemma words, plus the checkpoint-selection score."""
        ev = evaluate_dev(model, dev_items, pad_id, device, batch_size=args.batch_size)
        if word_dev_items:
            wv = evaluate_dev(model, word_dev_items, pad_id, device, batch_size=args.batch_size)
            ev.update({"word_" + k: v for k, v in wv.items() if k in ("dev_tok_acc", "dev_tok_exact", "dev_tok_total", "dev_ece")})
        if args.select_on == "word":
            ev["select_score"] = ev["word_dev_tok_acc"]
        elif args.select_on == "mean":
            ev["select_score"] = round((ev["dev_tok_acc"] + ev["word_dev_tok_acc"]) / 2.0, 3)
        else:
            ev["select_score"] = ev["dev_tok_acc"]
        return ev

    def _eval_with_ema() -> dict[str, float]:
        if ema_shadow is None:
            return _eval_all()
        backup = {name: p.detach().clone() for name, p in model.named_parameters() if name in ema_shadow}
        for name, param in model.named_parameters():
            if name in ema_shadow:
                param.data.copy_(ema_shadow[name].data)
        try:
            return _eval_all()
        finally:
            for name, param in model.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name].data)

    def _save_best(out_dir: Path) -> None:
        if ema_shadow is None:
            model.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
            return
        backup = {name: p.detach().clone() for name, p in model.named_parameters() if name in ema_shadow}
        for name, param in model.named_parameters():
            if name in ema_shadow:
                param.data.copy_(ema_shadow[name].data)
        try:
            model.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
        finally:
            for name, param in model.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name].data)

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)
    collate = _make_collate_fn(pad_id)
    steps_per_epoch = math.ceil(len(train_items) / max(1, args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    init_eval = _eval_all()
    print(f"[kirtis-v1] step=0 (base) dev={json.dumps(init_eval)}", flush=True)

    best_tok_acc = -1.0  # best --select-on score so far
    best_dev_acc = -1.0  # sentence-dev token accuracy of that checkpoint
    history: list[dict[str, Any]] = [{"step": 0, **init_eval}]
    global_step = 0
    rng = random.Random(args.seed)
    t_train0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = _build_length_bucketed_batches(train_items, args.batch_size, rng)
        running_loss = 0.0
        running_toks = 0
        t_log = time.perf_counter()

        for raw_batch in batches:
            batch = collate(raw_batch)
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
            )
            loss = F.cross_entropy(
                out.logits.view(-1, out.logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=0.02,
            )
            if teacher_model is not None and args.kl_weight > 0.0:
                with torch.no_grad():
                    t_logits = teacher_model(input_ids=input_ids, attention_mask=attn_mask).logits
                valid_mask = targets.view(-1) != -100
                if bool(valid_mask.any()):
                    s_logp = F.log_softmax(out.logits.view(-1, out.logits.size(-1))[valid_mask], dim=-1)
                    t_prob = F.softmax(t_logits.view(-1, t_logits.size(-1))[valid_mask], dim=-1)
                    kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean")
                    loss = loss + args.kl_weight * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if ema_shadow is not None:
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in ema_shadow:
                            ema_shadow[name].mul_(args.ema_decay).add_(param.detach(), alpha=1.0 - args.ema_decay)

            global_step += 1
            if args.dry_run and global_step >= 2:
                print(f"[kirtis-v1] dry run: 2 steps taken, last loss={float(loss.item()):.4f}; nothing saved", flush=True)
                return 0
            running_loss += float(loss.item())
            running_toks += int(batch["attention_mask"].sum().item())

            if global_step % 100 == 0 or global_step == total_steps:
                dt = max(1e-3, time.perf_counter() - t_log)
                cur_lr = float(scheduler.get_last_lr()[0])
                print(
                    f"[kirtis-v1] epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={running_loss / 100.0:.4f} lr={cur_lr:.2e} "
                    f"speed={running_toks / dt:.0f} subtok/s elapsed={time.perf_counter() - t_train0:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_toks = 0
                t_log = time.perf_counter()

            if global_step % args.eval_every == 0:
                ev = _eval_with_ema()
                history.append({"step": global_step, "epoch": epoch, **ev})
                print(f"[kirtis-v1] EVAL step={global_step}: {json.dumps(ev)}", flush=True)
                if ev["select_score"] > best_tok_acc:
                    best_tok_acc = ev["select_score"]
                    best_dev_acc = ev["dev_tok_acc"]
                    _save_best(args.out_dir)
                    print(f"[kirtis-v1] Saved new best checkpoint ({args.select_on} score {best_tok_acc:.3f}%)", flush=True)

        ev = _eval_with_ema()
        history.append({"step": global_step, "epoch": epoch, "end_of_epoch": True, **ev})
        print(f"[kirtis-v1] EPOCH {epoch} EVAL: {json.dumps(ev)}", flush=True)
        if ev["select_score"] > best_tok_acc:
            best_tok_acc = ev["select_score"]
            best_dev_acc = ev["dev_tok_acc"]
            _save_best(args.out_dir)
            print(f"[kirtis-v1] Saved new best checkpoint ({args.select_on} score {best_tok_acc:.3f}%)", flush=True)

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    summary = {
        "base_model": args.base_model,
        "base_revision": args.base_revision or getattr(model.config, "_commit_hash", None),
        "inputs_sha256": {
            name: sha256(path) for name, path in (
                ("parquet", pq_path), ("word_data", args.word_data), ("word_dev", args.word_dev)
            ) if path is not None
        },
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": device,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_dev_tok_acc": best_dev_acc,
        "best_select_score": best_tok_acc,
        "select_on": args.select_on,
        "seed": args.seed,
        "data_stats": data_stats,
        "word_stats": word_stats,
        "map_rate_pct": round(map_rate, 3),
        "total_train_sec": round(time.perf_counter() - t_train0, 2),
        "history": history,
    }
    (args.out_dir / "training_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[kirtis-v1] DONE:", json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
