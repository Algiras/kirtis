"""Generate Kirtis targets, then filter ltstress check reports.

python examples/gate_tts_audio.py plan inputs.jsonl > planned.jsonl
ltstress check --input planned.jsonl --output scored.jsonl
python examples/gate_tts_audio.py filter planned.jsonl scored.jsonl > accepted.jsonl 2> blocked.jsonl

Input rows need id, text and audio_path. Use fresh IDs and reports for each render.
"""
import json
import sys

from kirtis.audio.stress_gate import evaluate_take, expectations


def read(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main(args):
    stage, path, *extra = args
    rows = read(path)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate ID")
    if stage == "plan":
        from kirtis import KirtisEngine
        engine = KirtisEngine(mode="auto")
        for r in rows:
            tokens = engine.accentuate(r["text"]).tokens
            plan = expectations(r["id"], [t.kirtis for t in tokens])
            print(json.dumps({**plan, "audio_path": r["audio_path"]}, ensure_ascii=False))
    elif stage == "filter":
        scores = read(extra[0])
        reports = {r["id"]: r for r in scores}
        if len(reports) != len(scores):
            raise ValueError("Duplicate score ID")
        for plan in rows:
            report = reports.get(plan["id"], {})
            if report.get("audio_path") != plan["audio_path"]:
                report = {}
            verdict = evaluate_take(plan, report)
            if verdict["decision"] == "accept":
                print(json.dumps(plan, ensure_ascii=False))
            else:
                print(json.dumps(verdict, ensure_ascii=False), file=sys.stderr)
    else:
        raise ValueError("Use plan or filter")


if __name__ == "__main__":
    main(sys.argv[1:])
