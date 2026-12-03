"""Zero-dependency statistics for reporting accentuation benchmark results honestly.

Every helper here exists so a benchmark table can carry an uncertainty estimate and a
paired significance test instead of a bare percentage.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .phonology import normalize_kirtis, nucleus_groups, stress_of, strip_kirtis

ERROR_KINDS = ("missing_mark", "spurious_mark", "wrong_syllable", "wrong_tone", "other")


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%), as fractions in `[0, 1]`."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts of a paired comparison.

    `only_a` = items system A got right and B got wrong; `only_b` = the reverse.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    # log-space binomial tail keeps this exact enough for n in the tens of thousands
    log_half_n = n * math.log(0.5)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def cluster_bootstrap_diff(
    hits_a: Sequence[bool],
    hits_b: Sequence[bool],
    clusters: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Accuracy difference `A - B` with a 95% percentile interval, resampling whole clusters.

    Tokens inside one sentence are not independent, so sentences (`clusters`) are the
    resampling unit. Returns `(diff, lo, hi)` as fractions.
    """
    if not (len(hits_a) == len(hits_b) == len(clusters)):
        raise ValueError("hits_a, hits_b and clusters must have equal length.")
    if not hits_a:
        return (0.0, 0.0, 0.0)
    per: dict[int, list[int]] = {}
    for a, b, c in zip(hits_a, hits_b, clusters, strict=False):
        slot = per.setdefault(c, [0, 0, 0])
        slot[0] += int(a)
        slot[1] += int(b)
        slot[2] += 1
    units = list(per.values())
    total = len(hits_a)
    point = (sum(u[0] for u in units) - sum(u[1] for u in units)) / total
    rng = random.Random(seed)
    n_units = len(units)
    diffs: list[float] = []
    for _ in range(n_boot):
        sa = sb = sn = 0
        for _i in range(n_units):
            u = units[rng.randrange(n_units)]
            sa += u[0]
            sb += u[1]
            sn += u[2]
        diffs.append((sa - sb) / sn if sn else 0.0)
    diffs.sort()
    lo = diffs[int(0.025 * (n_boot - 1))]
    hi = diffs[int(0.975 * (n_boot - 1))]
    return (point, lo, hi)


def expected_calibration_error(pairs: Sequence[tuple[float, bool]], n_bins: int = 10) -> float:
    """Equal-width-bin Expected Calibration Error over `(confidence, correct)` pairs."""
    if not pairs:
        return 0.0
    bins: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(n_bins)]
    for conf, ok in pairs:
        c = max(0.0, min(1.0, float(conf)))
        b = min(n_bins - 1, int(c * n_bins))
        bins[b][0] += 1.0
        bins[b][1] += c
        bins[b][2] += 1.0 if ok else 0.0
    total = float(len(pairs))
    return sum((n / total) * abs(hit / n - conf / n) for n, conf, hit in bins if n)


def classify_stress_error(pred: str, gold: str) -> str | None:
    """Name the kind of disagreement between a predicted and a reference accented word.

    Returns None when the two agree, else one of `ERROR_KINDS`:
    `missing_mark` (reference is accented, prediction is bare), `spurious_mark` (the reverse),
    `wrong_syllable`, `wrong_tone` (right syllable, wrong accent or wrong letter of a diphthong).
    """
    p = normalize_kirtis(pred)
    g = normalize_kirtis(gold)
    if p == g:
        return None
    ps, gs = stress_of(p), stress_of(g)
    if gs is not None and ps is None:
        return "missing_mark"
    if gs is None and ps is not None:
        return "spurious_mark"
    if ps is None or gs is None:
        return "other"
    groups = nucleus_groups(strip_kirtis(g))

    def syl(pos: int) -> int | None:
        for i, grp in enumerate(groups):
            if grp[0] <= pos <= grp[-1]:
                return i
        return None

    sp, sg = syl(ps[0]), syl(gs[0])
    if sp is not None and sp == sg:
        return "wrong_tone"
    if sp is None or sg is None:
        return "wrong_tone" if ps[0] == gs[0] else "other"
    return "wrong_syllable"
