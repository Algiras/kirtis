"""Use fewer host transfers for Piper's monotonic alignment on Apple Metal."""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from piper_tts.train.vits import monotonic_align

_original = monotonic_align.maximum_path


def maximum_path(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if scores.device.type != "mps":
        return _original(scores, mask)

    # Piper supplies a rectangular padding mask. The two boundary slices
    # reproduce the upstream lengths without reducing the full alignment grid.
    lengths = torch.stack((mask[:, :, 0].sum(dim=1), mask[:, 0, :].sum(dim=1))).to(
        device="cpu", dtype=torch.int32
    ).numpy()
    # The Cython search updates its score workspace in place.
    values = scores.detach().to(
        device="cpu", dtype=torch.float32, copy=True, memory_format=torch.contiguous_format
    ).numpy()
    path = np.zeros(values.shape, dtype=np.int32)
    monotonic_align.maximum_path_c(path, values, *lengths)
    return torch.from_numpy(path).to(device=scores.device, dtype=scores.dtype)


def install() -> None:
    monotonic_align.maximum_path = maximum_path


def check() -> None:
    """Check path parity and time both implementations with Metal synchronization."""
    if not torch.backends.mps.is_available():
        raise SystemExit("Apple Metal is required for the alignment check")
    generator = torch.Generator().manual_seed(7)
    batches = []
    for frames, phones in ((25, 16), (90, 50), (225, 125), (420, 250)):
        frame_lengths = torch.randint(phones, frames + 1, (8,), generator=generator)
        phone_lengths = torch.randint(1, phones + 1, (8,), generator=generator)
        mask = (
            (torch.arange(frames)[None, :, None] < frame_lengths[:, None, None])
            & (torch.arange(phones)[None, None, :] < phone_lengths[:, None, None])
        ).float().to("mps")
        scores = torch.randn((8, frames, phones), generator=generator).to("mps")
        original_scores = scores.clone()
        assert torch.equal(maximum_path(scores, mask), _original(scores, mask))
        assert torch.equal(scores, original_scores)
        batches.append((scores, mask))
    for fn in (_original, maximum_path):
        for batch in batches:
            fn(*batch)
    times: dict[str, list[float]] = {"original": [], "mac": []}
    for order in ((("original", _original), ("mac", maximum_path)), (("mac", maximum_path), ("original", _original))):
        for name, fn in order:
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(12):
                for batch in batches:
                    fn(*batch)
            torch.mps.synchronize()
            times[name].append((time.perf_counter() - start) * 1000 / (12 * len(batches)))
    print(json.dumps({"identical_paths": 32, "milliseconds_per_batch": times}))


if __name__ == "__main__":
    check()
