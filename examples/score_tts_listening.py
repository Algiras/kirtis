"""Score completed blind listening forms against the separately stored arm key."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from kirtis.evalstats import cluster_bootstrap_diff

BINARY = ("stress_position_correct", "accent_type_correct")
NATURALNESS = "naturalness_1_to_5"


def scores(arm_key: Path, forms: list[Path]) -> dict:
    key = json.loads(arm_key.read_text(encoding="utf-8"))["clips"]
    by_clip = {row["clip_id"]: row for row in key}
    arms = sorted({row["arm"] for row in key})
    metrics: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    pairs: dict[str, dict[tuple[int, str], dict[str, int]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for reviewer, path in enumerate(forms):
        seen: set[str] = set()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                clip = row["clip_id"]
                if clip not in by_clip or clip in seen:
                    raise ValueError(f"{path}: unknown or repeated clip {clip}")
                seen.add(clip)
                arm_row = by_clip[clip]
                arm = arm_row["arm"]
                for field in (*BINARY, NATURALNESS):
                    raw = row[field].strip()
                    if not raw:
                        continue
                    value = int(raw)
                    valid = value in (0, 1) if field in BINARY else 1 <= value <= 5
                    if not valid:
                        raise ValueError(f"{path}: {clip}: invalid {field}")
                    metrics[field][arm].append(value)
                    pairs[field][(reviewer, arm_row["utterance_id"])][arm] = value

    result: dict = {"reviewer_forms": len(forms), "metrics": {}, "paired_vs_stock": {}}
    for metric, groups in metrics.items():
        result["metrics"][metric] = {
            arm: {"n": len(vals), "mean": mean(vals)} for arm, vals in groups.items()
        }
        if metric not in BINARY:
            continue
        paired = result["paired_vs_stock"][metric] = {}
        for arm in arms:
            if arm == "stock":
                continue
            matched = [
                (utterance, row[arm], row["stock"])
                for (_, utterance), row in pairs[metric].items() if arm in row and "stock" in row
            ]
            if matched:
                first = [bool(a) for _, a, _ in matched]
                second = [bool(b) for _, _, b in matched]
                ids = {utterance for utterance, _, _ in matched}
                index = {utterance: i for i, utterance in enumerate(sorted(ids))}
                prompts = [index[utterance] for utterance, _, _ in matched]
                delta, low, high = cluster_bootstrap_diff(first, second, prompts)
                paired[arm] = {"n": len(matched), "delta": delta, "ci95": [low, high]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm_key", type=Path)
    parser.add_argument("ratings", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(scores(args.arm_key, args.ratings), indent=2))


if __name__ == "__main__":
    main()
