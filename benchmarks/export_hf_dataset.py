"""Export `kirtis` MIT benchmark suites as a validated Hugging Face Dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kirtis.phonology import validate_kirtis

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "out" / "hf_benchmarks"

DATASET_CARD_MD = """---
license: mit
language:
  - lt
task_categories:
  - token-classification
  - text2text-generation
pretty_name: kirtis Lithuanian Accentuation & TTS Benchmarks
tags:
  - lithuanian
  - accentuation
  - kirciavimas
  - phonology
  - morphology
  - homographs
  - tts
configs:
  - config_name: minimal_pairs
    data_files:
      - split: test
        path: data/minimal_pairs/test.jsonl
  - config_name: curated_sentences
    data_files:
      - split: test
        path: data/curated_sentences/test.jsonl
  - config_name: complex_morphosyntax
    data_files:
      - split: test
        path: data/complex_morphosyntax/test.jsonl
  - config_name: tts_hard_tokens
    data_files:
      - split: test
        path: data/tts_hard_tokens/test.jsonl
  - config_name: tts_scenes
    data_files:
      - split: test
        path: data/tts_scenes/test.jsonl
---

# `kirtis-benchmarks`

Open MIT-licensed Lithuanian accentuation (*kirčiavimas*), morphological disambiguation, and TTS adversarial stress evaluation suites from [`Algiras/kirtis`](https://github.com/Algiras/kirtis).

All accepted gold stress forms in every subset are verified against VLKK phonological legality rules (`validate_kirtis == []`).

## Subsets

| Config | Rows | Description |
| --- | --- | --- |
| `minimal_pairs` | {n_minimal_pairs} | Context-sensitive contrastive minimal pairs (homographs, participle `-tì` vs infinitive `-ti`, noun/verb/adverb oppositions). |
| `curated_sentences` | {n_curated_sentences} | 6-category adversarial Lithuanian sentences (`204` annotated tokens total). |
| `complex_morphosyntax` | {n_complex_morphosyntax} | Multi-clause sentences testing definite adjectives, reflexives, comparatives, and clitics (`50` annotated tokens total). |
| `tts_hard_tokens` | {n_tts_hard_tokens} | Hard TTS tokens covering neuter passive participles, definite oblique adjectives, and loanwords. |
| `tts_scenes` | {n_tts_scenes} | Multi-sentence TTS narration scenes with inline pause/whisper tags and opposing homographs across sentences. |

## Usage

```python
from datasets import load_dataset

pairs = load_dataset("Algimantas/kirtis-benchmarks", "minimal_pairs", split="test")
hard = load_dataset("Algimantas/kirtis-benchmarks", "tts_hard_tokens", split="test")
```

## Benchmark Summary (`kirtis` v0.1.0)

- **`minimal_pairs` (`curated_adversarial`):** `13/13` (`100.00%`)
- **`curated_sentences`:** `204/204` (`100.00%`) tokens · `15/15` (`100.00%`) sentences
- **`complex_morphosyntax` + `morph_minimal_pairs`:** `28/29` (`96.55%`) pairs · `49/50` (`98.00%`) complex tokens
- **`tts_hard_tokens`:** `59/61` (`96.72%`) tokens

## License & Citation

MIT License ([Algiras/kirtis](https://github.com/Algiras/kirtis)).
Live demo: [Algimantas/kirtis Space](https://huggingface.co/spaces/Algimantas/kirtis).
"""


def _assert_valid_forms(forms: list[str], *, context: str) -> None:
    for form in forms:
        issues = validate_kirtis(form)
        if issues:
            msg = "; ".join(i.message for i in issues)
            raise ValueError(f"Illegal gold stress form {form!r} in {context}: {msg}")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_hf_dataset(
    *,
    data_dir: Path = DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, int]:
    """Validate and export all MIT benchmark JSONs into `out_dir` for Hugging Face upload."""
    curated = json.loads((data_dir / "curated_adversarial.json").read_text(encoding="utf-8"))
    morph = json.loads((data_dir / "morph_minimal_pairs.json").read_text(encoding="utf-8"))
    tts = json.loads((data_dir / "tts_adversarial.json").read_text(encoding="utf-8"))

    minimal_pairs: list[dict[str, Any]] = []
    for mp in curated.get("minimal_pairs") or []:
        exp_a = [str(x) for x in mp["expected_a"]]
        exp_b = [str(x) for x in mp["expected_b"]]
        _assert_valid_forms(exp_a + exp_b, context=f"curated minimal_pair {mp['pair_id']}")
        minimal_pairs.append(
            {
                "pair_id": str(mp["pair_id"]),
                "suite": "curated_adversarial",
                "category": "homograph_minimal_pair",
                "word": str(mp["word"]),
                "sent_a": str(mp["sent_a"]),
                "expected_a": exp_a,
                "sent_b": str(mp["sent_b"]),
                "expected_b": exp_b,
            }
        )
    for mp in morph.get("minimal_pairs") or []:
        exp_a = [str(x) for x in mp["expected_a"]]
        exp_b = [str(x) for x in mp["expected_b"]]
        _assert_valid_forms(exp_a + exp_b, context=f"morph minimal_pair {mp['pair_id']}")
        minimal_pairs.append(
            {
                "pair_id": str(mp["pair_id"]),
                "suite": "morph_minimal_pairs",
                "category": str(mp.get("category") or "morph"),
                "word": str(mp["word"]),
                "sent_a": str(mp["sent_a"]),
                "expected_a": exp_a,
                "sent_b": str(mp["sent_b"]),
                "expected_b": exp_b,
            }
        )

    curated_sentences: list[dict[str, Any]] = []
    for sent in curated.get("sentences") or []:
        toks = sent.get("tokens") or []
        for t in toks:
            _assert_valid_forms([str(x) for x in t["accepted"]], context=f"curated {sent['id']}")
        curated_sentences.append(
            {
                "id": str(sent["id"]),
                "category": str(sent.get("category") or "curated"),
                "text": str(sent["text"]),
                "targets_json": json.dumps(toks, ensure_ascii=False),
                "token_count": len(toks),
            }
        )

    complex_morphosyntax: list[dict[str, Any]] = []
    for sent in morph.get("complex_sentences") or []:
        toks = sent.get("tokens") or []
        for t in toks:
            _assert_valid_forms([str(x) for x in t["accepted"]], context=f"complex {sent['id']}")
        complex_morphosyntax.append(
            {
                "id": str(sent["id"]),
                "category": str(sent.get("category") or "complex_morphosyntax"),
                "text": str(sent["text"]),
                "targets_json": json.dumps(toks, ensure_ascii=False),
                "token_count": len(toks),
            }
        )

    tts_hard_tokens: list[dict[str, Any]] = []
    for sent in tts.get("hard_sentences") or []:
        sid = str(sent["id"])
        cat = str(sent.get("category") or "tts_hard")
        txt = str(sent["text"])
        for idx, t in enumerate(sent.get("tokens") or []):
            acc = [str(x) for x in t["accepted"]]
            _assert_valid_forms(acc, context=f"tts_hard {sid}:{idx}")
            tts_hard_tokens.append(
                {
                    "id": sid,
                    "category": cat,
                    "sentence": txt,
                    "token_index": idx,
                    "word": str(t["word"]),
                    "accepted": acc,
                }
            )

    tts_scenes: list[dict[str, Any]] = []
    for scene in tts.get("multi_sentence_scenes") or []:
        sc_id = str(scene["id"])
        exp_per = scene.get("expected_per_sentence") or []
        for sent_map in exp_per:
            for _w, forms in sent_map.items():
                _assert_valid_forms([str(x) for x in forms], context=f"tts_scene {sc_id}")
        tts_scenes.append(
            {
                "id": sc_id,
                "description": str(scene.get("description") or ""),
                "sentences": [str(s) for s in (scene.get("sentences") or [])],
                "expected_per_sentence_json": json.dumps(exp_per, ensure_ascii=False),
                "distinct_stress_words": [str(w) for w in (scene.get("distinct_stress_words") or [])],
            }
        )

    _write_jsonl(out_dir / "data" / "minimal_pairs" / "test.jsonl", minimal_pairs)
    _write_jsonl(out_dir / "data" / "curated_sentences" / "test.jsonl", curated_sentences)
    _write_jsonl(out_dir / "data" / "complex_morphosyntax" / "test.jsonl", complex_morphosyntax)
    _write_jsonl(out_dir / "data" / "tts_hard_tokens" / "test.jsonl", tts_hard_tokens)
    _write_jsonl(out_dir / "data" / "tts_scenes" / "test.jsonl", tts_scenes)

    counts = {
        "n_minimal_pairs": len(minimal_pairs),
        "n_curated_sentences": len(curated_sentences),
        "n_complex_morphosyntax": len(complex_morphosyntax),
        "n_tts_hard_tokens": len(tts_hard_tokens),
        "n_tts_scenes": len(tts_scenes),
    }
    (out_dir / "README.md").write_text(DATASET_CARD_MD.format(**counts), encoding="utf-8")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Export MIT kirtis benchmarks for Hugging Face Hub.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    counts = export_hf_dataset(out_dir=args.out_dir)
    print(json.dumps({"out_dir": str(args.out_dir), "counts": counts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
