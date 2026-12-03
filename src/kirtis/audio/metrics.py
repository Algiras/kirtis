"""Lithuanian phonetic error rates (CER, voicing-weighted CER) and acoustic stress prominence."""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from typing import Any

from ..phonology import LONG_VOW, nucleus_groups, stress_of, strip_kirtis, word_key

WHISPER_VOICING_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset(("b", "p")),
        frozenset(("d", "t")),
        frozenset(("g", "k")),
        frozenset(("z", "s")),
        frozenset(("ž", "š")),
        frozenset(("v", "f")),
    }
)


def normalize_lt_letters(text: str) -> str:
    """Lowercase text keeping only Lithuanian letters (`a-z`, `ąčęėįšųūž`) and single spaces."""
    without_tags = re.sub(r"<[^>]+>", " ", text)
    plain = strip_kirtis(without_tags)
    cleaned = re.sub(r"[^a-ząčęėįšųūž\s]", " ", plain.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_error_rate(ref: Sequence[Any], hyp: Sequence[Any]) -> float:
    """Compute length-normalized edit error rate (CER or PER)."""
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0
    return levenshtein_distance(ref, hyp) / float(len(ref))


def weighted_lt_phonetic_distance(a: str, b: str, voicing_cost: float = 0.45) -> float:
    """Edit distance discounting gentle voicing swaps (`b/p, d/t, g/k, z/s, ž/š, v/f`)."""
    la, lb = len(a), len(b)
    if la == 0:
        return float(lb)
    if lb == 0:
        return float(la)
    prev = [float(j) for j in range(lb + 1)]
    for i, ca in enumerate(a, start=1):
        curr = [float(i)]
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                sub_cost = 0.0
            elif frozenset((ca, cb)) in WHISPER_VOICING_PAIRS:
                sub_cost = voicing_cost
            else:
                sub_cost = 1.0
            curr.append(min(prev[j] + 1.0, curr[j - 1] + 1.0, prev[j - 1] + sub_cost))
        prev = curr
    return prev[-1]


def compute_weighted_word_cer(expected: str, heard: str) -> float:
    """Voicing-aware normalized word CER."""
    if not expected:
        return 0.0 if not heard else 1.0
    return weighted_lt_phonetic_distance(expected, heard) / float(len(expected))


def align_word_mismatches(
    expected_text: str,
    heard_text: str,
    word_cer_threshold: float = 0.28,
) -> list[dict[str, Any]]:
    """Align expected Lithuanian words against CTC output via character mapping."""
    exp_words = normalize_lt_letters(expected_text).split()
    hyp_str = normalize_lt_letters(heard_text)
    if not exp_words:
        return []

    exp_str = " ".join(exp_words)
    exp_spans: list[tuple[str, int, int]] = []
    pos = 0
    for w in exp_words:
        exp_spans.append((w, pos, pos + len(w)))
        pos += len(w) + 1

    sm = difflib.SequenceMatcher(a=exp_str, b=hyp_str, autojunk=False)
    char_map_start = [len(hyp_str)] * (len(exp_str) + 1)
    char_map_end = [0] * (len(exp_str) + 1)
    for _, i1, i2, j1, j2 in sm.get_opcodes():
        span = max(1, i2 - i1)
        for offset, ei in enumerate(range(i1, i2)):
            hj1 = j1 + int(round((offset / span) * (j2 - j1)))
            hj2 = j1 + int(round(((offset + 1) / span) * (j2 - j1)))
            char_map_start[ei] = hj1
            char_map_end[ei] = hj2
        if i1 == i2 and i1 <= len(exp_str):
            char_map_start[i1] = min(char_map_start[i1], j1)
            char_map_end[i1] = max(char_map_end[i1], j2)

    mismatches: list[dict[str, Any]] = []
    for ew, s_idx, e_idx in exp_spans:
        h_s = min(char_map_start[i] for i in range(s_idx, e_idx))
        h_e = max(char_map_end[i] for i in range(s_idx, e_idx))
        raw_slice = hyp_str[h_s:h_e].strip()
        aligned_word = raw_slice.replace(" ", "")
        if not aligned_word:
            mismatches.append({"expected": ew, "heard": "<missing>", "word_cer": 1.0, "severity": "high"})
            continue
        wcer = compute_weighted_word_cer(ew, aligned_word)
        if round(wcer, 6) >= word_cer_threshold:
            mismatches.append(
                {
                    "expected": ew,
                    "heard": raw_slice,
                    "word_cer": round(wcer, 3),
                    "severity": "high" if wcer >= 0.50 else "low",
                }
            )
    return mismatches


def _syllable_index_of(word: str, kirtis: str) -> int | None:
    st = stress_of(kirtis)
    groups = nucleus_groups(word)
    if st is None or not groups:
        return None
    for idx, g in enumerate(groups):
        if g[0] <= st[0] <= g[-1]:
            return idx
    return min(range(len(groups)), key=lambda idx: min(abs(i - st[0]) for i in groups[idx]))


def _estimate_f0_score(seg: Any, sr: int) -> float:
    import numpy as np

    if len(seg) < int(0.025 * sr):
        return 0.0
    x = seg - float(np.mean(seg))
    energy = float(np.dot(x, x))
    if energy <= 1e-8:
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lo = max(1, int(sr / 360.0))
    hi = min(len(ac) - 1, int(sr / 80.0))
    if hi <= lo:
        return 0.0
    return float(np.max(ac[lo : hi + 1]) / energy)


def analyze_word_acoustic_stress(
    audio_16k: Any,
    sr: int,
    word: str,
    expected_kirtis: str,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Advisory acoustic syllable prominence estimator combining RMS energy + F0 voicing."""
    import numpy as np

    groups = nucleus_groups(word)
    exp_syl = _syllable_index_of(word, expected_kirtis)
    if len(groups) <= 1 or exp_syl is None or end_s - start_s < 0.08 or len(audio_16k) == 0:
        return {
            "expected_syl": exp_syl,
            "syllable_count": len(groups),
            "acoustic_peak_syl": exp_syl,
            "prominence_margin_db": 0.0,
            "acoustic_status": "single_or_short",
        }

    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(audio_16k), int(round(end_s * sr)))
    seg = audio_16k[i0:i1]
    if len(seg) < int(0.08 * sr):
        return {
            "expected_syl": exp_syl,
            "syllable_count": len(groups),
            "acoustic_peak_syl": exp_syl,
            "prominence_margin_db": 0.0,
            "acoustic_status": "single_or_short",
        }

    abs_seg = np.abs(seg)
    pk = float(np.max(abs_seg))
    if pk <= 1e-5:
        return {
            "expected_syl": exp_syl,
            "syllable_count": len(groups),
            "acoustic_peak_syl": None,
            "prominence_margin_db": 0.0,
            "acoustic_status": "silent",
        }
    active = np.where(abs_seg >= pk * 0.08)[0]
    if active.size and (active[-1] - active[0]) >= int(0.06 * sr):
        seg = seg[active[0] : active[-1] + 1]

    w_key = word_key(word)
    bin_weights: list[float] = []
    intrinsic_adjs: list[float] = []
    for g in groups:
        ch0 = w_key[g[0]] if g[0] < len(w_key) else "a"
        ch1 = w_key[g[1]] if len(g) >= 2 and g[1] < len(w_key) else ""
        bin_weights.append(1.25 if (len(g) >= 2 or ch0 in LONG_VOW) else 1.0)
        if ch0 in ("i", "y", "į", "u", "ū", "ų") and ch1 not in ("a", "ą", "e", "ę", "o", "u"):
            intrinsic_adjs.append(1.5)
        elif ch0 in ("a", "ą", "o", "e", "ę"):
            intrinsic_adjs.append(-1.5)
        else:
            intrinsic_adjs.append(0.0)
    tot_bw = sum(bin_weights) or 1.0

    scores: list[float] = []
    cursor = 0
    for idx, bw in enumerate(bin_weights):
        n_samp = int(round(len(seg) * (bw / tot_bw)))
        end_idx = len(seg) if idx == len(bin_weights) - 1 else min(len(seg), max(cursor + 1, cursor + n_samp))
        sub = seg[cursor:end_idx]
        cursor = end_idx
        rms = float(np.sqrt(np.mean(sub**2) + 1e-12)) if len(sub) else 1e-6
        db = 20.0 * float(np.log10(max(rms, 1e-6)))
        f0_s = _estimate_f0_score(sub, sr)
        scores.append(db + intrinsic_adjs[idx] + 6.0 * f0_s)

    ranked = sorted(enumerate(scores), key=lambda x: -x[1])
    peak_syl, peak_val = ranked[0]
    exp_val = scores[exp_syl]
    margin = round(float(peak_val - exp_val), 2)

    if peak_syl == exp_syl:
        status = "match"
    elif margin >= 3.0:
        status = "suspect"
    else:
        status = "uncertain"

    return {
        "expected_syl": exp_syl,
        "syllable_count": len(groups),
        "acoustic_peak_syl": peak_syl,
        "prominence_margin_db": margin,
        "acoustic_status": status,
    }
