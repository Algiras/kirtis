"""Wav2Vec2 CTC forced word alignment and voiced-energy fallback aligner."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from ..phonology import strip_kirtis, word_key
from .metrics import align_word_mismatches, compute_error_rate, normalize_lt_letters

LT_CTC_MODEL = "m3hrdadfi/wav2vec2-large-xlsr-lithuanian"
_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Audio alignment requires `numpy`. Install with: pip install 'kirtis[audio]'"
        ) from exc
    return np


def load_audio_16k_mono(audio_path: Path | str) -> Any:
    """Decode any audio file into float32 mono 16kHz numpy array (`soundfile`, `ffmpeg`, or stdlib `wave`)."""
    np = _require_numpy()
    p = Path(audio_path)

    # Prefer ffmpeg when available so MP3/WAV/M4A/OGG/sample-rate conversion works uniformly
    if shutil.which("ffmpeg"):
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(p), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(res.stdout, dtype="<f4").copy()

    # Fallback: soundfile + scipy.signal.resample_poly
    try:
        import soundfile as sf

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != 16000:
            import math

            from scipy.signal import resample_poly

            g = math.gcd(sr, 16000)
            mono = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
        return mono
    except ImportError:
        pass

    # Last-resort stdlib WAV reader
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise RuntimeError(f"Unsupported WAV sample width {sw} without ffmpeg/soundfile installed.")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    if sr != 16000 and len(pcm) > 0:
        ratio = 16000.0 / float(sr)
        out_len = max(1, int(round(len(pcm) * ratio)))
        xs_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        xs_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        pcm = np.interp(xs_new, xs_old, pcm).astype(np.float32)
    return pcm


def split_audio_at_pauses(
    audio: Any,
    sr: int = 16000,
    max_sec: float = 15.0,
    min_sec: float = 4.0,
) -> list[Any]:
    """Split a long waveform into manageable chunks at lowest-RMS breath pauses."""
    np = _require_numpy()
    n = len(audio)
    max_samples = max(sr, int(round(max_sec * sr)))
    min_samples = max(sr // 2, min(max_samples - sr, int(round(min_sec * sr))))
    if n <= max_samples:
        return [audio] if n > 0 else []

    hop = max(1, int(round(0.2 * sr)))
    chunks: list[Any] = []
    start = 0
    while start < n:
        if n - start <= max_samples:
            chunks.append(audio[start:])
            break
        search_lo = min(n - 1, start + min_samples)
        search_hi = min(n, start + max_samples)
        best_cut = search_hi
        best_rms = float("inf")
        pos = search_lo
        while pos + hop <= search_hi:
            frame_rms = float(np.sqrt(np.mean(audio[pos : pos + hop] ** 2) + 1e-12))
            if frame_rms < best_rms:
                best_rms = frame_rms
                best_cut = pos + hop // 2
            pos += hop
        if best_cut <= start:
            best_cut = min(n, start + max_samples)
        chunks.append(audio[start:best_cut])
        start = best_cut
    return chunks


def _viterbi_ctc_align(
    log_probs: Any, token_ids: list[int], blank_id: int = 0
) -> list[tuple[int, int]] | None:
    """Vectorized NumPy CTC Viterbi forced alignment returning `(start_frame, end_frame)` per token."""
    np = _require_numpy()
    T, _V = log_probs.shape
    L = len(token_ids)
    if L == 0 or T < L:
        return None
    S = 2 * L + 1
    states = np.asarray(
        [blank_id if s % 2 == 0 else token_ids[s // 2] for s in range(S)], dtype=np.int32
    )
    neg_inf = -1e30

    can_skip = np.zeros(S, dtype=bool)
    if S > 2:
        can_skip[2:] = (states[2:] != blank_id) & (states[2:] != states[:-2])

    state_lp = log_probs[:, states]
    dp = np.full(S, neg_inf, dtype=np.float64)
    bp = np.full((T, S), -1, dtype=np.int32)
    dp[0] = float(state_lp[0, 0])
    if S > 1:
        dp[1] = float(state_lp[0, 1])

    s_idx = np.arange(S, dtype=np.int32)
    prev_minus1 = np.empty(S, dtype=np.float64)
    prev_minus2 = np.empty(S, dtype=np.float64)
    cands = np.empty((3, S), dtype=np.float64)

    for t in range(1, T):
        prev_minus1[0] = neg_inf
        prev_minus1[1:] = dp[:-1]
        prev_minus2[:2] = neg_inf
        if S > 2:
            prev_minus2[2:] = np.where(can_skip[2:], dp[:-2], neg_inf)
        cands[0] = dp
        cands[1] = prev_minus1
        cands[2] = prev_minus2
        best_choice = np.argmax(cands, axis=0)
        best_val = np.take_along_axis(cands, best_choice[None, :], axis=0)[0]
        dp = best_val + state_lp[t]
        bp[t] = s_idx - best_choice.astype(np.int32)

    last_s = S - 1 if (S == 1 or dp[S - 1] >= dp[S - 2]) else S - 2
    if dp[last_s] <= neg_inf / 2:
        return None

    path = np.empty(T, dtype=np.int32)
    cur = last_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur = max(0, int(bp[t, cur]))

    spans: list[tuple[int, int]] = []
    for tok_i in range(L):
        frames = np.where(path == (2 * tok_i + 1))[0]
        if frames.size:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
        else:
            prev_end = spans[-1][1] if spans else 0
            spans.append((prev_end, min(T, prev_end + 1)))
    return spans


def ctc_forced_align_words(
    audio_16k: Any,
    sr: int,
    words: list[str],
    *,
    model_id: str = LT_CTC_MODEL,
) -> dict[str, Any] | None:
    """Align words to `audio_16k` using Wav2Vec2 CTC emissions + Viterbi forced alignment."""
    np = _require_numpy()
    if not words or len(audio_16k) < 800:
        return None
    total_dur = float(len(audio_16k)) / float(sr)
    if total_dur > 180.0:
        return None

    try:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    except ImportError:
        return None

    try:
        if model_id in _MODEL_CACHE:
            processor, model, device = _MODEL_CACHE[model_id]
        else:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            processor = Wav2Vec2Processor.from_pretrained(model_id)
            model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
            model.eval()
            _MODEL_CACHE[model_id] = (processor, model, device)
    except Exception:
        return None

    vocab = processor.tokenizer.get_vocab()
    blank_id = int(processor.tokenizer.pad_token_id or 0)
    sep_id = vocab.get("|", blank_id)
    unk_id = vocab.get("<unk>", blank_id)

    token_ids: list[int] = []
    word_char_ranges: list[tuple[int, int]] = []
    norm_words: list[str] = []
    for wi, w in enumerate(words):
        wn = normalize_lt_letters(strip_kirtis(w)).replace(" ", "") or word_key(w)
        norm_words.append(wn)
        if wi > 0 and sep_id != blank_id:
            token_ids.append(sep_id)
        start_idx = len(token_ids)
        for ch in wn:
            token_ids.append(int(vocab.get(ch, unk_id)))
        end_idx = len(token_ids)
        word_char_ranges.append((start_idx, max(start_idx + 1, end_idx)))

    chunks = split_audio_at_pauses(audio_16k, sr=sr, max_sec=15.0, min_sec=4.0) or [audio_16k]
    lp_parts: list[Any] = []
    heard_parts: list[str] = []
    for chunk in chunks:
        if len(chunk) < 800:
            continue
        inputs = processor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        try:
            with torch.no_grad():
                logits = model(input_values).logits[0]
        except RuntimeError:
            device = "cpu"
            model = model.to("cpu")
            _MODEL_CACHE[model_id] = (processor, model, "cpu")
            with torch.no_grad():
                logits = model(input_values.to("cpu")).logits[0]
        lp_chunk = torch.log_softmax(logits.float().cpu(), dim=-1).numpy()
        lp_parts.append(lp_chunk)
        p_chunk = np.argmax(lp_chunk, axis=-1)
        h_chunk = processor.batch_decode(torch.tensor(p_chunk).unsqueeze(0))[0].strip()
        if h_chunk:
            heard_parts.append(h_chunk)

    if not lp_parts:
        return None
    log_probs = np.concatenate(lp_parts, axis=0)
    heard_norm = normalize_lt_letters(" ".join(heard_parts))

    T = log_probs.shape[0]
    char_spans = _viterbi_ctc_align(log_probs, token_ids, blank_id=blank_id)
    if char_spans is None:
        return None

    sec_per_frame = total_dur / float(max(1, T))
    word_spans: list[tuple[float, float]] = []
    for s_tok, e_tok in word_char_ranges:
        f_start = char_spans[s_tok][0]
        f_end = char_spans[min(len(char_spans) - 1, e_tok - 1)][1]
        a = round(max(0.0, f_start * sec_per_frame), 3)
        b = round(min(total_dur, max(a + 0.04, f_end * sec_per_frame)), 3)
        word_spans.append((a, b))

    expected_str = " ".join(norm_words)
    ctc_mismatches = align_word_mismatches(expected_str, heard_norm)
    ctc_cer = compute_error_rate(expected_str.replace(" ", ""), heard_norm.replace(" ", ""))

    return {
        "method": "wav2vec2_ctc",
        "spans": word_spans,
        "heard_text": heard_norm,
        "ctc_cer": round(float(ctc_cer), 4),
        "mismatches": ctc_mismatches,
    }


def _energy_align_words(audio_16k: Any, sr: int, words: list[str]) -> list[tuple[float, float]]:
    np = _require_numpy()
    total_dur = float(len(audio_16k)) / float(sr) if len(audio_16k) else 0.0
    if not words or total_dur <= 0.0:
        return [(0.0, 0.0) for _ in words]

    frame = max(160, int(round(0.02 * sr)))
    n_frames = max(1, len(audio_16k) // frame)
    rms = np.array(
        [float(np.sqrt(np.mean(audio_16k[i * frame : (i + 1) * frame] ** 2) + 1e-12)) for i in range(n_frames)],
        dtype=np.float64,
    )
    peak = float(np.max(rms)) if rms.size else 0.0
    thresh = max(1e-4, peak * 0.04)
    active = np.where(rms >= thresh)[0]
    speech_start = float(active[0] * frame) / sr if active.size else 0.0
    speech_end = float((active[-1] + 1) * frame) / sr if active.size else total_dur
    speech_dur = max(0.05 * len(words), speech_end - speech_start)

    weights = [float(max(2, len(word_key(w)))) for w in words]
    tot_w = max(1.0, sum(weights))
    spans: list[tuple[float, float]] = []
    cur = speech_start
    for wt in weights:
        dur = speech_dur * (wt / tot_w)
        spans.append((round(cur, 3), round(min(total_dur, cur + dur), 3)))
        cur += dur
    return spans


def _parse_words_json(raw: Any, expected_len: int, dur: float) -> list[tuple[float, float]] | None:
    items = raw.get("words") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or len(items) != expected_len:
        return None
    spans: list[tuple[float, float]] = []
    for item in items:
        if isinstance(item, dict):
            s0_raw, s1_raw = item.get("start"), item.get("end")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            s0_raw, s1_raw = item[0], item[1]
        else:
            return None
        if s0_raw is None or s1_raw is None:
            return None
        try:
            s0 = float(s0_raw)
            s1 = float(s1_raw)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(s0) and math.isfinite(s1)) or s1 < s0:
            return None
        a = round(max(0.0, min(dur, s0)) if dur > 0 else max(0.0, s0), 3)
        b = round(max(a, min(dur, s1)) if dur > 0 else max(a, s1), 3)
        spans.append((a, b))
    return spans


def align_words_to_audio(
    audio_path: Path | str,
    words: list[str],
    *,
    words_json: Path | str | None = None,
    mode: str = "auto",
    audio_16k: Any = None,
) -> dict[str, Any]:
    """Align `words` to `audio_path`, returning spans, method, and CTC transcript diagnostics."""
    audio = audio_16k if audio_16k is not None else load_audio_16k_mono(audio_path)
    sr = 16000
    dur = float(len(audio)) / float(sr) if len(audio) else 0.0

    ctc_info: dict[str, Any] | None = None
    if mode in ("ctc", "auto") and words:
        ctc_info = ctc_forced_align_words(audio, sr, words)

    wj_path = Path(words_json) if words_json is not None else None
    if mode in ("words_json", "auto") and wj_path and wj_path.is_file():
        try:
            raw_payload = json.loads(wj_path.read_text(encoding="utf-8"))
            spans = _parse_words_json(raw_payload, len(words), dur)
            if spans is not None:
                return {
                    "method": "words_json",
                    "duration_s": round(dur, 3),
                    "spans": spans,
                    "audio_16k": audio,
                    "ctc_cer": ctc_info["ctc_cer"] if ctc_info else None,
                    "heard_text": ctc_info["heard_text"] if ctc_info else None,
                    "ctc_mismatches": ctc_info["mismatches"] if ctc_info else [],
                }
        except Exception:
            pass

    if ctc_info is not None:
        return {
            "method": "wav2vec2_ctc",
            "duration_s": round(dur, 3),
            "spans": ctc_info["spans"],
            "audio_16k": audio,
            "ctc_cer": ctc_info["ctc_cer"],
            "heard_text": ctc_info["heard_text"],
            "ctc_mismatches": ctc_info["mismatches"],
        }

    return {
        "method": "voiced_energy",
        "duration_s": round(dur, 3),
        "spans": _energy_align_words(audio, sr, words),
        "audio_16k": audio,
        "ctc_cer": None,
        "heard_text": None,
        "ctc_mismatches": [],
    }
