"""Measure shuffled versus length-bucketed Piper training on Apple Metal."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "out/native-voice"
PIPER = PILOT / "piper"
SAMPLE_RATE = 22_050


def result(seconds: float, audio: int, padded: int, updates: int) -> dict[str, float | int]:
    return {
        "updates": updates,
        "training_seconds": seconds,
        "audio_seconds": audio / SAMPLE_RATE,
        "audio_hours_per_training_hour": audio / SAMPLE_RATE / seconds,
        "audio_padding_percent": 100 * (padded - audio) / padded,
    }


def benchmark(args: argparse.Namespace) -> None:
    import lightning as lightning
    import torch
    from fit_multispeaker import GlobalSpeakerSplit, initialize, prepare, render

    if not torch.backends.mps.is_available():
        raise SystemExit("This benchmark requires an available Apple Metal device.")
    torch.set_num_threads(int(os.environ["KIRTIS_TRAIN_THREADS"]))

    class Measure(lightning.Callback):
        def __init__(self) -> None:
            self.samples = []
            self.padded = 0

        def on_train_start(self, trainer, model) -> None:
            torch.mps.synchronize()
            self.started = time.perf_counter()

        def on_train_batch_start(self, trainer, model, batch, batch_idx) -> None:
            self.samples.append(batch.audio_lengths)
            self.padded += batch.audios.numel()

        def on_train_end(self, trainer, model) -> None:
            torch.mps.synchronize()
            self.seconds = time.perf_counter() - self.started

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    training = [row for row in rows if row["split"] == "train"]
    development = [row for row in rows if row["split"] == "dev"]
    count = args.clips
    if len(training) < count:
        raise SystemExit(f"The manifest has only {len(training)} training clips.")
    selected = random.Random(37).sample(training, count)
    speakers = {row["speaker"] for row in selected}
    development = [row for row in development if row["speaker"] in speakers]
    if len(speakers) < 2 or not development:
        raise SystemExit("The benchmark subset needs at least two speakers and matching development clips.")

    samples: dict[str, dict[str, float | int]] = {}
    updates = count // args.batch
    order = ("bucketed", "shuffled") if args.bucket_first else ("shuffled", "bucketed")
    with tempfile.TemporaryDirectory(dir=args.output, prefix="scratch-") as directory:
        scratch = Path(directory)
        manifest = scratch / "manifest.jsonl"
        with manifest.open("w", encoding="utf-8") as stream:
            for row in selected + development:
                print(json.dumps({**row, "audio_path": str(ROOT / row["audio_path"])}, ensure_ascii=False), file=stream)
        train, dev, mapping, added, speaker_map = prepare(manifest, args.mapping, scratch)

        def data_for(arm: str):
            return GlobalSpeakerSplit(
                len(train), len(dev), speaker_map, csv_path=scratch / "metadata.csv",
                cache_dir=scratch / "cache", espeak_voice="lt", config_path=scratch / "voice.onnx.json",
                voice_name="kirtis-lt-benchmark", num_symbols=256, batch_size=args.batch,
                num_workers=0, trim_silence=False, phoneme_type="text", dataset_type="phoneme_ids",
                phonemes_path=scratch / "mapping.json", length_bucketing=arm == "bucketed",
            )

        warm_cache = data_for(order[0])
        started = time.perf_counter()
        warm_cache.prepare_data()
        staging = time.perf_counter() - started
        del warm_cache
        for arm in order:
            lightning.seed_everything(128, workers=True)
            data = data_for(arm)
            model = initialize(args.batch, mapping, added, len(speaker_map))
            measure = Measure()
            trainer = lightning.Trainer(
                accelerator="mps", devices=1, max_epochs=1, logger=False,
                enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, limit_val_batches=0,
                default_root_dir=scratch, callbacks=[measure],
            )
            trainer.fit(model, datamodule=data)
            if len(measure.samples) != updates or sum(t.numel() for t in measure.samples) != count:
                raise RuntimeError(f"{arm} did not complete the expected single pass")
            audio = int(torch.cat(measure.samples).sum().item())
            samples[arm] = result(measure.seconds, audio, measure.padded, updates)
            print(f"{arm}: {json.dumps(samples[arm])}", flush=True)
            render(model, dev[:3], mapping, speaker_map, args.output / arm)
            del trainer, data, model, measure
            gc.collect()
            torch.mps.empty_cache()

    if samples["shuffled"]["audio_seconds"] != samples["bucketed"]["audio_seconds"]:
        raise RuntimeError("The training modes processed different amounts of audio")
    report = {
        "clips_per_arm": count, "batch_size": args.batch, "order": order,
        "shared_feature_staging_seconds": staging, "arms": samples,
        "bucketed_vs_shuffled_throughput": (
            samples["bucketed"]["audio_hours_per_training_hour"]
            / samples["shuffled"]["audio_hours_per_training_hour"]
        ),
    }
    destination = args.output / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--bucket-first", action="store_true", help="Reverse run order for a second measurement")
    parser.add_argument("--manifest", type=Path, default=PILOT / "larger-data/read-pilot/manifest.jsonl")
    parser.add_argument("--mapping", type=Path, default=PIPER / "clean/mapping.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch < 2 or args.clips < args.batch * 2 or args.clips % args.batch:
        parser.error("--clips must be a multiple of --batch and cover at least two batches")
    if args.worker:
        benchmark(args)
        return 0
    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    python = PIPER / "venv/bin/python"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (PIPER, PIPER / "source/src", ROOT / "src")))}
    # Resolve relative inputs against the caller's working directory before starting the worker.
    command = [
        sys.executable, str(ROOT / "training/mac_training_guard.py"), "--scratch", str(args.output),
        "--lock", str(PILOT / ".mac-training.lock"), "--max-growth-gib", "1",
        "--", str(python), str(Path(__file__).resolve()), "--worker",
        "--output", str(args.output), "--manifest", str(args.manifest.resolve()),
        "--mapping", str(args.mapping.resolve()), "--clips", str(args.clips), "--batch", str(args.batch),
    ]
    if args.bucket_first:
        command.append("--bucket-first")
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
