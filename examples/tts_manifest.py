"""Export Lithuanian pronunciation JSONL for a TTS frontend or text/audio trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kirtis.engine import KirtisEngine
from kirtis.tts import pronunciation_record
from kirtis.tts_sources import SourcePronunciations


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream) if path.suffix == ".json" else [
            json.loads(line) for line in stream if line.strip()
        ]


def export_row(
    row: dict[str, Any],
    engine: KirtisEngine | None,
    sources: SourcePronunciations | None = None,
) -> dict[str, Any]:
    original = row["text"]
    text = row.get("normalized_text", original)
    accented = row.get("accented_text")
    if accented is not None:
        source = row["label_source"]
    elif engine is not None:
        result = engine.accentuate(text)
        accented = result.text
        source = f"kirtis:{engine.active_mode}:{engine.banano_model or 'default'}"
    elif sources is None:
        raise ValueError(f"{row['id']} needs accented_text or a pronunciation source")

    if accented is None and sources is not None:
        record = sources.resolve(text, utterance_id=row["id"])
        record["original_text"] = original
    else:
        record = pronunciation_record(
            text, accented, source=source, utterance_id=row["id"], original_text=original,
            reviewed_tokens={int(k): v for k, v in row.get("reviewed_tokens", {}).items()},
        )
    for field in ("audio", "speaker", "group", "category", "split", "reference_draft"):
        if field in row:
            record[field] = row[field]
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON array or JSONL input")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--lexicon-db", type=Path)
    parser.add_argument("--mode", choices=("auto", "ensemble", "lexicon"), default="auto")
    parser.add_argument("--supplied-labels-only", action="store_true")
    parser.add_argument("--reference-corpus", type=Path, help="Contextual pronunciation JSONL (source-only)")
    parser.add_argument("--pronunciation-lexicon", type=Path, help="Word pronunciation JSONL (source-only)")
    args = parser.parse_args()
    rows = load_rows(args.input)
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        parser.error("Input IDs must be unique")
    references = ((args.reference_corpus, True), (args.pronunciation_lexicon, False))
    sources = None
    if any(path is not None for path, _ in references):
        sources = SourcePronunciations(row.get("normalized_text", row["text"]) for row in rows)
        for path, contextual in references:
            if path is not None:
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            sources.add(json.loads(line), contextual=contextual)
    engine = None if sources is not None or args.supplied_labels_only else KirtisEngine(
        mode=args.mode, banano_model=args.model, lexicon_db=args.lexicon_db,
    )
    records = [export_row(row, engine, sources) for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
