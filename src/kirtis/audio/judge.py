"""Optional multimodal Gemini audio stress judge adapter for `kirtis.audio.verify`."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .verify import AudioJudgeFn

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def build_gemini_stress_prompt(text: str, adversarial_guide: str) -> str:
    """Build a strict Lithuanian stress-QA evaluation prompt embedding `adversarial_guide`."""
    guide_block = adversarial_guide.strip() or "(No specific watchlist targets; check all multi-syllable words.)"
    return (
        "You are an expert Lithuanian phonetician auditing synthesized/recorded speech for word stress (kirtis) accuracy.\n"
        "Listen carefully to the attached audio alongside the expected text and watchlist.\n"
        "Report ONLY genuinely audible stress-syllable placement errors or severely mispronounced words.\n\n"
        f"EXPECTED TEXT:\n{text}\n\n"
        f"ADVERSARIAL STRESS WATCHLIST:\n{guide_block}\n\n"
        "Respond with a single strict JSON object matching this schema:\n"
        "{\n"
        '  "passed": true or false,\n'
        '  "high_count": integer count of severity=="high" issues,\n'
        '  "issues": [\n'
        "    {\n"
        '      "word": "plain word",\n'
        '      "expected": "expected accented form",\n'
        '      "heard": "what syllable/form was heard",\n'
        '      "severity": "high" or "low",\n'
        '      "note": "brief phonetic explanation"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def parse_judge_json(raw: str) -> dict[str, Any]:
    """Extract and normalize an audio judge verdict dict from raw model text."""
    text = (raw or "").strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None

    if parsed is None:
        return {
            "passed": False,
            "high_count": 0,
            "issues": [],
            "raw": raw,
            "parse_error": "Could not parse judge JSON output.",
        }

    norm_issues: list[dict[str, str]] = []
    raw_issues = parsed.get("issues")
    if isinstance(raw_issues, list):
        for item in raw_issues:
            if not isinstance(item, dict):
                continue
            sev_raw = str(item.get("severity") or "low").strip().lower()
            sev = "high" if sev_raw in ("high", "critical", "error") else "low"
            norm_issues.append(
                {
                    "word": str(item.get("word") or ""),
                    "expected": str(item.get("expected") or ""),
                    "heard": str(item.get("heard") or ""),
                    "severity": sev,
                    "note": str(item.get("note") or ""),
                }
            )

    high_count = sum(1 for it in norm_issues if it["severity"] == "high")
    passed_val = parsed.get("passed")
    passed = bool(passed_val) if isinstance(passed_val, bool) else (high_count == 0)
    if high_count > 0:
        passed = False
    return {
        "passed": passed,
        "high_count": high_count,
        "issues": norm_issues,
    }


def _infer_audio_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".flac":
        return "audio/flac"
    if ext == ".ogg":
        return "audio/ogg"
    if ext in (".m4a", ".mp4"):
        return "audio/mp4"
    return "audio/wav"


def make_gemini_audio_judge(
    *,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> AudioJudgeFn:
    """Create a Gemini multimodal `AudioJudgeFn` using lazy `google.genai` import."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "Gemini audio judge requires the optional `google-genai` package. "
            "Install with: pip install 'kirtis[judge]' (or pip install google-genai)"
        ) from exc

    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY (or pass api_key=...) to use Gemini audio judge.")

    client = genai.Client(api_key=key)

    def _judge(wav: Path, text: str, adversarial_guide: str) -> dict[str, Any]:
        prompt = build_gemini_stress_prompt(text, adversarial_guide)
        audio_bytes = Path(wav).read_bytes()
        mime_type = _infer_audio_mime(Path(wav))
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        verdict = parse_judge_json(response.text or "")
        verdict["model"] = model
        return verdict

    return _judge
