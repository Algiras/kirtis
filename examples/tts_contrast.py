"""Create source-based pronunciation contrasts, render them, and screen both audio arms."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any

from kirtis.tts_contrast import pair_verdict, source_pairs
from reginute_ab import StressOverlay, write_wav
from tts_manifest import load_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for record in rows:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def build_references(args: argparse.Namespace) -> None:
    rows = [r for r in load_rows(args.manifest) if r.get("split") == args.split]
    pairs = list(islice(source_pairs(rows, kind=args.kind), args.limit))
    write_jsonl(args.output, pairs)
    print(f"Wrote {len(pairs)} source pronunciation contrasts")


def render(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.voice_dir.resolve()))
    import phonemize_lithuanian as phonology
    from piper import PiperVoice
    from synth_reginute import ReginuteSynth, i_int16

    voice = PiperVoice.load(args.voice_dir / "lt_LT-reginute1-medium.onnx")
    stock = phonology.LithuanianPhonemizer()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for i, pair in enumerate(load_rows(args.pairs), 1):
        output = {"pair": pair, "audio": {}}
        for arm in ("preferred", "contrast"):
            manifest = pair[arm]
            overlay = StressOverlay(stock, phonology, manifest)
            synth = ReginuteSynth(voice, overlay, expand_text=None)
            wav = args.out_dir / f"pair-{i:04d}-{arm}.wav"
            write_wav(wav, synth, manifest["normalized_text"], i_int16)
            offset = manifest["tokens"][pair["target_index"]]["start"]
            output["audio"][arm] = {
                "path": str(wav), "overlay": dict(overlay.counts),
                "target_mapped": offset in overlay.applied_offsets,
            }
        outputs.append(output)
    write_jsonl(args.out_dir / "rendered.jsonl", outputs)
    print(f"Rendered {len(outputs) * 2} candidates using source labels and their controlled contrasts")


def make_audio_checker(
    align_model: Path, stress_model: Path, device: str, thresholds_path: Path | None = None,
) -> Any:
    from ltstress.alignment import Aligner
    from ltstress.check import Checker, FrameModel, load_thresholds

    class PortableFrameModel(FrameModel):
        def _logits(self, model: Any, device: str, x: Any, mask: Any) -> Any:
            # ltstress converts these posteriors to NumPy.
            return super()._logits(model, device, x, mask).cpu()

    thresholds, source = load_thresholds(thresholds_path, stress_model)
    aligner = Aligner(model=str(align_model), device=device)
    detector = PortableFrameModel(stress_model, device=device)
    if device.startswith("mps"):
        # The upstream code otherwise aliases MPS modules as CPU fallbacks.
        aligner._cpu = None
        detector._cpu = None
    return Checker(
        aligner, detector, thresholds,
        model_name=str(stress_model), thresholds_path=source,
    )


def check_audio(args: argparse.Namespace) -> None:
    import torch
    from ltstress.check import process_record

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    checker = make_audio_checker(args.align_model, args.stress_model, args.device, args.thresholds)
    if args.recordings is not None:
        checks = [process_record(checker, row, None) for row in load_rows(args.recordings)]
        write_jsonl(args.output, checks)
        print(f"Checked {len(checks)} recordings")
        return

    counts: Counter[str] = Counter()
    outputs = []
    for row in load_rows(args.rendered):
        pair = row["pair"]
        expected = pair["preferred"]
        reports = {}
        for arm in ("preferred", "contrast"):
            reports[arm] = process_record(checker, {
                "id": f"{pair['id']}:{arm}",
                "audio_path": row["audio"][arm]["path"],
                "text": expected["accented_text"],
            }, None)
        verdict = pair_verdict(pair, reports["preferred"], reports["contrast"])
        if any(not entry.get("target_mapped", True) for entry in row["audio"].values()):
            verdict = "unmapped_target"
        counts[verdict] += 1
        outputs.append({
            **row, "audio_evidence": reports, "screening": verdict,
            "training_status": "candidate_after_screening" if verdict == "supported" else "needs_review",
        })
    write_jsonl(args.output, outputs)
    print(json.dumps({"pairs": len(outputs), "screening": counts}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build")
    build.add_argument("manifest", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--split", choices=("train", "dev", "test"), default="train")
    build.add_argument("--kind", choices=("stress_position", "pitch_accent"), default="stress_position")
    build.add_argument("--limit", type=int, default=300)
    build.set_defaults(run=build_references)

    synth = commands.add_parser("render")
    synth.add_argument("pairs", type=Path)
    synth.add_argument("voice_dir", type=Path)
    synth.add_argument("out_dir", type=Path)
    synth.set_defaults(run=render)

    check = commands.add_parser("check")
    inputs = check.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--rendered", type=Path, help="Paired audio manifest from render")
    inputs.add_argument("--recordings", type=Path, help="JSONL records with id, audio_path and expected accentuated text")
    check.add_argument("output", type=Path)
    check.add_argument("--stress-model", type=Path, required=True)
    check.add_argument("--align-model", type=Path, required=True)
    check.add_argument("--thresholds", type=Path)
    check.add_argument("--device", default="cpu")
    check.add_argument("--threads", type=int, default=4)
    check.set_defaults(run=check_audio)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
