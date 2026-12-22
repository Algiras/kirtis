"""Render a blind stock-versus-Kirtis listening bundle for Reginutė/Piper."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import secrets
import sys
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any

from kirtis.engine import KirtisEngine
from kirtis.phonology import WORD_OR_NUM_RE
from kirtis.tts import overlay_fragment, pronunciation_record
from tts_manifest import load_rows


class StressOverlay:
    """Apply Kirtis accent categories to the stock voice's own phonemes."""

    def __init__(self, stock: Any, phonology: Any, record: dict[str, Any]) -> None:
        self.stock = stock
        self.phonology = phonology
        self.record = record
        self.cursor = 0
        self.counts: Counter[str] = Counter()
        self.applied_offsets: set[int] = set()

    def map_word(self, phonemes: str, token: dict[str, Any]) -> str:
        accent = token["accent"]
        index = token["stress_nucleus"]
        if accent is None or index is None or not token["text"].isalpha():
            return phonemes
        if len(self.phonology.ipa_vowel_groups(phonemes)) != token["nucleus_count"]:
            self.counts["nucleus_mismatch"] += 1
            return phonemes
        marks = {
            "acute": self.phonology.ACUTE,
            "circumflex": self.phonology.CIRCUMFLEX,
            "short": self.phonology.GRAVE,
        }
        self.applied_offsets.add(token["start"])
        mapped = self.phonology.place_accent(phonemes, index, marks[accent])
        self.counts["changed" if mapped != phonemes else "unchanged"] += 1
        return mapped

    def phonemize_sentence(self, fragment: str) -> str:
        phonemes = self.stock.phonemize_sentence(fragment)
        start = self.record["normalized_text"].find(fragment, self.cursor)
        if start < 0:
            self.counts["fragment_not_aligned"] += 1
            return phonemes
        self.cursor = start + len(fragment)
        # The stock frontend groups whitespace tokens. Overlay only near one-to-one
        # correspondence so hyphens or internal punctuation cannot shift every later word.
        pieces = fragment.split()
        if any(len(WORD_OR_NUM_RE.findall(piece)) > 1 for piece in pieces):
            self.counts["compound_fragment"] += 1
            return phonemes
        return overlay_fragment(self.record["tokens"], start, self.cursor, phonemes, self.map_word)


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else hashlib.sha256(stream.read()).hexdigest()


def write_wav(path: Path, synth: Any, text: str, int16: Any) -> None:
    samples = synth.synthesize(text)
    if not samples.any():
        raise ValueError(f"Synthesis was silent for {path.name}")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, synth.sr, 0, "NONE", "not compressed"))
        stream.writeframes(int16(samples))


def read_references(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    rows = load_rows(path)
    references = {row["id"]: row for row in rows}
    if len(references) != len(rows):
        raise ValueError("Reference IDs must be unique")
    return references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("voice_dir", type=Path, help="Local trusted Reginutė snapshot")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model", default="Algimantas/kirtis-v2")
    parser.add_argument("--lexicon-db", type=Path)
    parser.add_argument("--ids", nargs="+", help="Render only these prompt IDs")
    parser.add_argument("--reference", type=Path, help="Reviewed normalized and accented text")
    parser.add_argument("--seed", type=int, help="Optional seed for restoring a previously generated private file order")
    args = parser.parse_args()
    rows = load_rows(args.prompts)
    if args.ids:
        ids = set(args.ids)
        rows = [row for row in rows if row["id"] in ids]
        if {row["id"] for row in rows} != ids:
            parser.error("Unknown prompt ID")
    if not rows or len({row["id"] for row in rows}) != len(rows):
        parser.error("Supply at least one prompt and use unique IDs")
    references = read_references(args.reference)
    if args.reference and any(row["id"] not in references for row in rows):
        parser.error("A supplied reference must cover every selected prompt")

    voice_dir = args.voice_dir.resolve()
    sys.path.insert(0, str(voice_dir))
    import phonemize_lithuanian as phonology
    from piper import PiperVoice
    from skaiciu_pletiklis import isplesk
    from synth_reginute import ReginuteSynth, i_int16, valyk_teksta

    voice_path = voice_dir / "lt_LT-reginute1-medium.onnx"
    voice = PiperVoice.load(voice_path)
    stock = phonology.LithuanianPhonemizer()
    engine = KirtisEngine(mode="ensemble", banano_model=args.model, lexicon_db=args.lexicon_db)
    plan = [
        (row, arm) for row in rows for arm in
        (("stock", "kirtis", "reference") if args.reference else ("stock", "kirtis"))
    ]
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    random.Random(seed).shuffle(plan)
    by_prompt: dict[str, tuple[str, dict[str, Any]]] = {}
    listening_rows = []
    private_key = []
    audio_dir = args.out_dir / "listen" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=False)
    for i, (row, arm) in enumerate(plan, 1):
        utterance_id = row["id"]
        if utterance_id not in by_prompt:
            # Normalize once, before contextual accentuation, for every condition.
            normalized = valyk_teksta(isplesk(valyk_teksta(row["text"])))
            result = engine.accentuate(normalized)
            manifest = pronunciation_record(
                normalized, result.text, source=f"kirtis:{args.model}",
                utterance_id=utterance_id, original_text=row["text"],
            )
            by_prompt[utterance_id] = (normalized, manifest)
        normalized, manifest = by_prompt[utterance_id]
        if arm == "reference":
            ref = references[utterance_id]
            if ref["normalized_text"] != normalized:
                raise ValueError(f"Reference normalization differs for {utterance_id}")
            manifest = pronunciation_record(
                normalized, ref["accented_text"], source=ref["label_source"],
                utterance_id=utterance_id, original_text=row["text"],
            )

        frontend = stock if arm == "stock" else StressOverlay(stock, phonology, manifest)
        synth = ReginuteSynth(voice, frontend, expand_text=None)
        clip_id = f"clip-{i:04d}"
        write_wav(audio_dir / f"{clip_id}.wav", synth, normalized, i_int16)
        listening_rows.append({
            "clip_id": clip_id, "utterance_id": utterance_id,
            "text": row["text"], "stress_position_correct": "", "accent_type_correct": "",
            "naturalness_1_to_5": "", "notes": "",
        })
        private_key.append({
            "clip_id": clip_id, "utterance_id": utterance_id, "arm": arm,
            "overlay": dict(frontend.counts) if arm != "stock" else {},
        })
    with (args.out_dir / "listen" / "ratings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(listening_rows[0]))
        writer.writeheader()
        writer.writerows(listening_rows)
    with (args.out_dir / "pronunciation.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(by_prompt[row["id"]][1], ensure_ascii=False) + "\n")
    report = {
        "voice": voice_path.name,
        "voice_sha256": file_digest(voice_path),
        "voice_resources": {
            path.name: file_digest(path) for path in sorted(voice_dir.iterdir())
            if path.suffix in {".tsv", ".py", ".json"} and path.is_file()
        },
        "piper_version": version("piper-tts"),
        "backbone": args.model,
        "lexicon_sha256": file_digest(args.lexicon_db) if args.lexicon_db else None,
        "prompt_sha256": file_digest(args.prompts),
        "sample_rate_hz": voice.config.sample_rate,
        "seed": seed,
        "clips": private_key,
    }
    (args.out_dir / "arm-key.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(plan)} clips for {len(rows)} prompts to {args.out_dir}")


if __name__ == "__main__":
    main()
