#!/usr/bin/env python3
"""Build a word-form inventory of Lithuanian and a word-level stress training set from it.

Source: "Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora"
(V. Dadurkevičius, CLARIN-LT, hdl 20.500.11821/36, CC BY 4.0; the Hunspell files inside are
MPL 1.1 / GPL 3+ / LGPL 3+). It holds the lemma list of *Dabartinės lietuvių kalbos žodynas* (6th ed.),
a Hunspell dictionary whose affix rules describe every inflected form, and the frequency of every
word type in a 1.3-billion-token corpus. None of it carries stress marks.

What this script writes (into `~/.cache/kirtis/wordlists` by default, never into the repository):

- `lt_wordforms.sqlite`: every form that is attested in the corpus list or present in the kirtis
  lexicon, with frequency, lemma, part of speech, morphological analyses and - where the kirtis
  lexicon has exactly one stress pattern for it - the stressed form.
- `word_stress_train.jsonl` / `word_stress_dev.jsonl`: the forms with a known, unambiguous, legal
  stress, split **by lemma** so the dev file only holds words whose whole paradigm is unseen.
- `word_dataset_stats.json`: counts and coverage, including (with `--gold`) how much of the
  hand-stressed gold set's out-of-lexicon vocabulary the inventory recognises.

Stress here comes only from the kirtis lexicon. Forms without it are an unlabelled pool, not training data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
import urllib.request
import zipfile
import zlib
from array import array
from collections import Counter
from pathlib import Path
from typing import Any

from kirtis.corpus.hunspell import HunspellDictionary
from kirtis.morphology import default_cache_dir, resolve_lexicon_db
from kirtis.phonology import (
    match_case,
    normalize_kirtis,
    stress_of,
    strip_kirtis,
    validate_kirtis,
    word_key,
)

SOURCE: dict[str, Any] = {
    "title": "Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora",
    "author": "Virginijus Dadurkevičius",
    "handle": "https://hdl.handle.net/20.500.11821/36",
    "url": "https://clarin-repo.lt/server/api/core/bitstreams/190231ad-0d8a-411e-9292-1f35a93e2c17/content",
    "file": "DML6_vs_JCL.zip",
    "md5": "9e85178f4dbe65d28ef9d0f0049911f6",
    "bytes": 23_396_854,
    "licence": "CC BY 4.0 (Hunspell .aff/.dic inside: MPL 1.1 / GPL 3+ / LGPL 3+)",
}
INNER = "DML6_vs_JCL"
AFF, DIC = "lt_LT_DML6.aff", "lt_LT_DML6.dic"
TYPES, MISSING = "JCL_types_vs_DML6.txt", "JCL_types_missing_in_DML6_(filtered_list).txt"


def wordlist_cache_dir() -> Path:
    return default_cache_dir() / "wordlists"


def ensure_archive(cache_dir: Path, *, download: bool, timeout: float = 300.0) -> Path:
    """Return the directory holding the unpacked source files, fetching the archive if allowed."""
    src_dir = cache_dir / "dml6_vs_jcl"
    inner = src_dir / INNER
    if all((inner / name).is_file() for name in (AFF, DIC, TYPES, MISSING)):
        return inner
    zip_path = src_dir / SOURCE["file"]
    if not zip_path.is_file():
        if not download:
            raise FileNotFoundError(f"{zip_path} is missing; rerun with --download to fetch it ({SOURCE['bytes']:,} bytes).")
        src_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SOURCE["url"], headers={"User-Agent": "kirtis-wordlist-builder"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
            zip_path.write_bytes(resp.read())
    digest = hashlib.md5(zip_path.read_bytes()).hexdigest()  # noqa: S324 - the repository publishes MD5
    if digest != SOURCE["md5"]:
        raise ValueError(f"{zip_path.name}: MD5 {digest} does not match the published {SOURCE['md5']}.")
    with zipfile.ZipFile(zip_path) as zf:
        for name in (AFF, DIC, TYPES, MISSING):
            zf.extract(f"{INNER}/{name}", src_dir)
    return inner


def load_type_frequencies(path: Path) -> tuple[dict[str, int], set[str]]:
    """`{type: corpus count}` and the set of types the source marks as recognised by its dictionary."""
    freq: dict[str, int] = {}
    recognised: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            freq[parts[0]] = int(parts[1])
            if parts[2] != "0":
                recognised.add(parts[0])
    return freq, recognised


def load_missing_list(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].isdigit() and parts[0]:
                out[parts[0]] = int(parts[1])
    return out


def lemma_split(lemma: str, dev_percent: int) -> str:
    """Stable train/dev assignment by lemma, so every form of a lemma lands on the same side."""
    return "dev" if zlib.crc32(lemma.casefold().encode("utf-8")) % 100 < dev_percent else "train"


def usable_stress(key: str, stressed: str) -> bool:
    """A lexicon form is a training label only if it is one legal stress mark on exactly this word."""
    form = normalize_kirtis(stressed)
    return bool(form) and stress_of(form) is not None and word_key(form) == key and not validate_kirtis(form)


def load_lexicon(db_path: Path) -> dict[str, tuple[int, str, str, int]]:
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute("SELECT word, is_homograph, default_form, default_lemma, total_count FROM words").fetchall()
    finally:
        con.close()
    return {str(w): (int(h), str(f), str(lem), int(c)) for w, h, f, lem, c in rows}


def gold_oov_keys(lexicon: dict[str, Any]) -> Counter[str]:
    """Gold-set tokens (by key) that the kirtis lexicon does not know. Used for measurement only."""
    from kirtis.goldset import gold_words, load_gold_sentences

    sentences, _meta = load_gold_sentences(download=False)
    out: Counter[str] = Counter()
    for sent in sentences:
        plain, _gold = gold_words(str(sent["text"]))
        for w in plain:
            key = word_key(w)
            if key and key not in lexicon:
                out[key] += 1
    return out


def _count_distinct(hashes: array[int]) -> int:
    """Distinct 64-bit hashes; numpy keeps this to a few hundred MB for ~50M forms."""
    try:
        import numpy as np
    except ImportError:
        return len(set(hashes))
    return int(np.unique(np.frombuffer(hashes, dtype=np.uint64)).size)


def build(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    src = ensure_archive(out_dir, download=args.download)

    db_path = resolve_lexicon_db(args.lexicon_db)
    if db_path is None:
        raise FileNotFoundError("kirtis lexicon not found; run `kirtis corpus-build --download` first.")
    lexicon = load_lexicon(db_path)
    freq, recognised = load_type_frequencies(src / TYPES)
    missing = load_missing_list(src / MISSING)
    total_tokens = sum(freq.values())
    print(f"[words] lexicon={len(lexicon):,} corpus types={len(freq):,} ({total_tokens:,} tokens) missing-list={len(missing):,}", flush=True)

    watch: Counter[str] = Counter()
    if args.gold:
        watch = gold_oov_keys(lexicon)
    watch_hit: set[str] = set()

    hd = HunspellDictionary.load(src / AFF, src / DIC)
    db_file = out_dir / "lt_wordforms.sqlite"
    if db_file.exists():
        db_file.unlink()
    con = sqlite3.connect(db_file)
    con.executescript(
        """
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE analyses (form TEXT NOT NULL, lemma TEXT NOT NULL, pos TEXT NOT NULL, tags TEXT NOT NULL);
        CREATE TABLE forms (
            form TEXT PRIMARY KEY, freq INTEGER NOT NULL, in_hunspell INTEGER NOT NULL, in_lexicon INTEGER NOT NULL,
            is_homograph INTEGER NOT NULL, lemma TEXT NOT NULL, pos TEXT NOT NULL, proper INTEGER NOT NULL,
            stressed TEXT, split TEXT NOT NULL
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )

    # Pass 1: expand every dictionary entry; keep analyses of forms that are attested or in the lexicon.
    hashes = array("Q")
    first: dict[str, tuple[str, str, int]] = {}  # key -> (lemma, pos, proper)
    pairs = kept_pairs = 0
    batch: list[tuple[str, str, str, str]] = []
    pos_entries: Counter[str] = Counter()
    for entry in hd.entries:
        pos_entries[next((m[3:] for m in entry.morph if m.startswith("po:")), "")] += 1
        for wf in hd.expand_entry(entry):
            pairs += 1
            key = wf.form.casefold()
            hashes.append(zlib.crc32(key.encode("utf-8")) | (zlib.adler32(key.encode("utf-8")) << 32))
            if key in watch:
                watch_hit.add(key)
            if key in freq or key in lexicon:
                kept_pairs += 1
                batch.append((key, wf.lemma, wf.pos, " ".join(wf.tags)))
                if key not in first:
                    first[key] = (wf.lemma, wf.pos, int(wf.form[:1].isupper()))
                if len(batch) >= 50_000:
                    con.executemany("INSERT INTO analyses VALUES (?,?,?,?)", batch)
                    batch.clear()
    if batch:
        con.executemany("INSERT INTO analyses VALUES (?,?,?,?)", batch)
    distinct_generated = _count_distinct(hashes)
    del hashes
    print(f"[words] expanded {len(hd.entries):,} entries -> {pairs:,} form-analysis pairs, {distinct_generated:,} distinct forms ({time.time() - t0:.0f}s)", flush=True)

    # Pass 2: one row per form.
    keys = set(first) | set(lexicon) | set(missing)
    rows: list[tuple[Any, ...]] = []
    n_train = n_dev = 0
    label_stats: Counter[str] = Counter()
    mass: Counter[str] = Counter()
    train_fh = (out_dir / "word_stress_train.jsonl").open("w", encoding="utf-8")
    dev_fh = (out_dir / "word_stress_dev.jsonl").open("w", encoding="utf-8")
    try:
        for key in sorted(keys):
            f = freq.get(key, missing.get(key, 0))
            lex = lexicon.get(key)
            hun = first.get(key)
            lemma = hun[0] if hun else (lex[2] if lex else "")
            pos = hun[1] if hun else ""
            proper = hun[2] if hun else 0
            split = lemma_split(lemma or key, args.dev_percent)
            stressed: str | None = None
            if lex is None:
                label_stats["no_lexicon_entry"] += 1
                mass["hunspell_only" if hun else "missing_list_only"] += f
            elif lex[0]:
                label_stats["homograph_skipped"] += 1
                mass["lexicon_homograph"] += f
            elif not usable_stress(key, lex[1]):
                label_stats["unusable_label"] += 1
                mass["lexicon_unusable"] += f
            else:
                stressed = normalize_kirtis(lex[1])
                label_stats["labelled"] += 1
                mass["lexicon_labelled"] += f
                word = strip_kirtis(stressed)
                if proper:
                    word = word[:1].upper() + word[1:]
                    stressed = match_case(word, stressed)
                rec = {"word": word, "stressed": stressed, "lemma": lemma, "pos": pos, "freq": f, "in_hunspell": bool(hun)}
                if split == "dev":
                    n_dev += 1
                    dev_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    n_train += 1
                    train_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append((key, f, int(bool(hun)), int(lex is not None), int(bool(lex and lex[0])), lemma, pos, proper, stressed, split))
    finally:
        train_fh.close()
        dev_fh.close()
    con.executemany("INSERT INTO forms VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("CREATE INDEX analyses_form ON analyses(form)")
    con.execute("CREATE INDEX forms_lemma ON forms(lemma)")

    covered = sum(c for k, c in freq.items() if k in first or k in lexicon)
    recognised_found = sum(1 for k in recognised if k in first)
    stats: dict[str, Any] = {
        "source": {k: SOURCE[k] for k in ("title", "author", "handle", "licence", "md5")},
        "hunspell": {
            "entries": len(hd.entries),
            "entries_by_pos": dict(pos_entries.most_common()),
            "form_analysis_pairs": pairs,
            "distinct_forms": distinct_generated,
            "third_level_suffixes_skipped": hd.unsupported_depth,
        },
        "corpus_list": {
            "types": len(freq),
            "tokens": total_tokens,
            "types_marked_recognised": len(recognised),
            "recognised_types_reproduced": recognised_found,
            "recognised_types_reproduced_pct": round(100.0 * recognised_found / max(1, len(recognised)), 2),
            "token_mass_with_analysis_or_lexicon_pct": round(100.0 * covered / max(1, total_tokens), 2),
        },
        "inventory": {
            "forms": len(rows),
            "analyses_stored": kept_pairs,
            "in_hunspell": sum(1 for r in rows if r[2]),
            "in_lexicon": sum(1 for r in rows if r[3]),
            "label_status": dict(label_stats),
            "corpus_token_mass_pct": {k: round(100.0 * v / max(1, total_tokens), 2) for k, v in mass.most_common()},
        },
        "training_words": {"train": n_train, "dev": n_dev, "dev_percent_of_lemmas": args.dev_percent, "split": "by lemma (crc32)"},
    }
    if args.gold:
        tok = sum(watch.values())
        hit_tok = sum(c for k, c in watch.items() if k in watch_hit)
        in_freq = sum(c for k, c in watch.items() if k in freq)
        stats["gold_out_of_lexicon"] = {
            "note": "Measurement only: gold text is never written to the inventory or the training files.",
            "types": len(watch),
            "tokens": tok,
            "tokens_generated_by_hunspell": hit_tok,
            "tokens_generated_by_hunspell_pct": round(100.0 * hit_tok / max(1, tok), 2),
            "tokens_attested_in_corpus_list": in_freq,
            "tokens_attested_in_corpus_list_pct": round(100.0 * in_freq / max(1, tok), 2),
        }
    con.executemany("INSERT INTO meta VALUES (?,?)", [("stats", json.dumps(stats, ensure_ascii=False)), ("built_at_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))])
    con.commit()
    con.close()
    (out_dir / "word_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[words] wrote {db_file.name}, word_stress_train.jsonl ({n_train:,}), word_stress_dev.jsonl ({n_dev:,}) in {time.time() - t0:.0f}s", flush=True)
    return stats


HF_CARD = """---
license: cc-by-sa-4.0
language:
  - lt
task_categories:
  - token-classification
pretty_name: kirtis Lithuanian word stress
size_categories:
  - 100K<n<1M
tags:
  - lithuanian
  - accentuation
  - kirciavimas
  - stress
  - morphology
  - lexicon
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/validation.jsonl
---

# `kirtis-word-stress`

{n_total:,} Lithuanian word forms, each with one stress mark (*kirtis*), a lemma, a part of speech and a corpus frequency.
Built by [`training/build_word_dataset.py`](https://github.com/Algiras/kirtis/blob/main/training/build_word_dataset.py) of the
[`Algiras/kirtis`](https://github.com/Algiras/kirtis) accentuation toolkit, as isolated-word training data for stress models.

| Split | Word forms | Lemmas | Analysed by the dictionary |
| --- | --- | --- | --- |
| `train` | {n_train:,} | {lemmas_train:,} | {hs_train:,} ({hs_train_pct:.1f}%) |
| `validation` | {n_dev:,} | {lemmas_dev:,} | {hs_dev:,} ({hs_dev_pct:.1f}%) |

The split is **by lemma**: {dev_percent}% of lemmas were assigned to `validation` with all their forms, so no lemma appears on both sides
({lemma_overlap} shared lemmas). A model trained only on `train` is therefore scored on paradigms it has not seen.

**This does not make `validation` unseen vocabulary for a model that is also trained on sentences.** The stress labels come largely from
`meldynamics/lt-stressed-corpus`, so the same forms occur in that corpus: {val_in_corpus:,} of the {n_dev:,} `validation` forms
({val_in_corpus_pct:.1f}%) appear in its sentences below row 98,000. Count the overlap with your own training text before calling
a `validation` score "unseen"; [`training/word_dev_overlap.py`](https://github.com/Algiras/kirtis/blob/main/training/word_dev_overlap.py) does that.

## Columns

| Column | Meaning |
| --- | --- |
| `word` | The form without stress marks, as it is written. |
| `stressed` | The same form with its stress mark (grave, acute or tilde on the stressed syllable). |
| `lemma` | Dictionary form. From the Hunspell analysis when `in_hunspell` is true, otherwise the kirtis lexicon's lemma. |
| `pos` | Part of speech of that Hunspell analysis; empty when `in_hunspell` is false. |
| `freq` | Occurrences of the form in the 1.3-billion-token corpus list of the source; 0 if it is not in that list. |
| `in_hunspell` | Whether the dictionary's affix rules generate this form. |

Parts of speech in `train`: {pos_train}.

## How it was built

1. **Forms.** The Hunspell dictionary in *Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora*
   ({n_entries:,} entries, built from the word list of *Dabartinės lietuvių kalbos žodynas*, 6th ed.) was expanded into its inflected forms, each with lemma,
   part of speech and morphological tags. The expander reproduces {repro_pct}% of the corpus types the source itself marks as recognised.
   Forms were kept if they occur in the source's corpus frequency list or in the kirtis lexicon.
2. **Stress.** That source has no stress marks. The stress comes from the kirtis lexicon, which is compiled from the automatic stress layer
   of rows 0 to 99,999 of `meldynamics/lt-stressed-corpus`, from Lithuanian Wiktionary paradigms (Kaikki / Wiktextract) and from the
   `svogunas/g2p-lt-lexicon` pronunciation lexicon.
3. **Filter.** A form is included only if the lexicon has exactly one stress pattern for it and that pattern passes the toolkit's
   legality check. {n_homograph:,} homographs (forms with more than one stress pattern) are left out, as are
   {n_unlabelled:,} inventory forms for which the lexicon has no stress.

## Limits

- **The stress marks are not hand-verified.** Most come from automatic accentuation of a corpus, so they contain that tool's errors.
  This is training data, not a reference for evaluation.
- Homographs are excluded, so the set says nothing about choosing a stress from context.
- `lemma` and `pos` are one analysis of the form; a form with several analyses is not disambiguated.
- {n_caps:,} forms are capitalised (names and place names).

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo}")
print(ds["train"][0])
```

## Licence and attribution

Released under **CC BY-SA 4.0**, because part of the stress information derives from Wiktionary (CC BY-SA 4.0). Sources:

- *Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora*, Virginijus Dadurkevičius, CLARIN-LT,
  [hdl 20.500.11821/36](https://hdl.handle.net/20.500.11821/36), CC BY 4.0 (forms, lemmas, parts of speech, frequencies).
- [`meldynamics/lt-stressed-corpus`](https://huggingface.co/datasets/meldynamics/lt-stressed-corpus), CC BY 4.0.
- [Kaikki / Wiktextract Lithuanian](https://kaikki.org/dictionary/Lithuanian/), derived from Wiktionary, CC BY-SA 4.0.
- [`svogunas/g2p-lt-lexicon`](https://huggingface.co/datasets/svogunas/g2p-lt-lexicon): Lithuanian pronunciation lexicon derived from
  LIEPA-3 and the VDU Lithuanian emotional-speech corpus (EMO), distributed via CLARIN-LT, CC BY 4.0.
"""


def export_hf(cache_dir: Path, out_dir: Path, repo: str, *, val_in_corpus: int) -> dict[str, Any]:
    """Stage the built training files and a dataset card in `out_dir` for a Hugging Face dataset repo.

    `val_in_corpus` is the number of validation forms that occur in the corpus sentences below row 98,000
    (`dev_forms_in_training_sentences` of `training/word_dev_overlap.py --max-train 200000`).
    """
    stats = json.loads((cache_dir / "word_dataset_stats.json").read_text(encoding="utf-8"))
    info: dict[str, Any] = {}
    lemmas: dict[str, set[str]] = {}
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    for split, src_name, dst_name in (("train", "word_stress_train.jsonl", "train.jsonl"), ("dev", "word_stress_dev.jsonl", "validation.jsonl")):
        n = hs = caps = 0
        pos: Counter[str] = Counter()
        lemmas[split] = set()
        with (cache_dir / src_name).open(encoding="utf-8") as src, (out_dir / "data" / dst_name).open("w", encoding="utf-8") as dst:
            for line in src:
                rec = json.loads(line)
                n += 1
                hs += bool(rec["in_hunspell"])
                caps += rec["word"] != rec["word"].lower()
                pos[rec["pos"] or "(not analysed)"] += 1
                lemmas[split].add(rec["lemma"].casefold())
                dst.write(line)
        info[split] = {"n": n, "hs": hs, "caps": caps, "pos": pos}
    tr, dv = info["train"], info["dev"]
    card = HF_CARD.format(
        repo=repo,
        n_total=tr["n"] + dv["n"],
        n_train=tr["n"],
        n_dev=dv["n"],
        lemmas_train=len(lemmas["train"]),
        lemmas_dev=len(lemmas["dev"]),
        hs_train=tr["hs"],
        hs_dev=dv["hs"],
        hs_train_pct=100.0 * tr["hs"] / tr["n"],
        hs_dev_pct=100.0 * dv["hs"] / dv["n"],
        dev_percent=stats["training_words"]["dev_percent_of_lemmas"],
        lemma_overlap=len(lemmas["train"] & lemmas["dev"]),
        pos_train=", ".join(f"{name} {count:,}" for name, count in tr["pos"].most_common(8)),
        n_entries=stats["hunspell"]["entries"],
        repro_pct=stats["corpus_list"]["recognised_types_reproduced_pct"],
        n_homograph=stats["inventory"]["label_status"]["homograph_skipped"],
        n_unlabelled=stats["inventory"]["label_status"]["no_lexicon_entry"],
        n_caps=tr["caps"] + dv["caps"],
        val_in_corpus=val_in_corpus,
        val_in_corpus_pct=100.0 * val_in_corpus / dv["n"],
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    return {"train": tr["n"], "validation": dv["n"], "lemma_overlap": len(lemmas["train"] & lemmas["dev"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=wordlist_cache_dir())
    ap.add_argument("--download", action="store_true", help=f"Fetch {SOURCE['file']} ({SOURCE['bytes']:,} bytes) from CLARIN-LT if it is not cached")
    ap.add_argument("--lexicon-db", type=Path, default=None)
    ap.add_argument("--dev-percent", type=int, default=5, help="Share of lemmas held out as word-level dev data")
    ap.add_argument("--gold", action="store_true", help="Also measure coverage of the gold set's out-of-lexicon words (needs the cached gold set)")
    ap.add_argument("--export-hf", type=Path, metavar="DIR", help="Skip the build: stage the already built training files and a dataset card in DIR")
    ap.add_argument("--hf-repo", default="Algimantas/kirtis-word-stress", help="Repo id named in the staged dataset card")
    ap.add_argument(
        "--val-in-corpus",
        type=int,
        help="With --export-hf: validation forms that occur in the corpus sentences (from training/word_dev_overlap.py --max-train 200000)",
    )
    args = ap.parse_args(argv)
    if args.export_hf:
        if args.val_in_corpus is None:
            ap.error("--export-hf needs --val-in-corpus (run training/word_dev_overlap.py --max-train 200000 first)")
        print(json.dumps(export_hf(args.out_dir, args.export_hf, args.hf_repo, val_in_corpus=args.val_in_corpus), indent=2))
        return 0
    stats = build(args)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
