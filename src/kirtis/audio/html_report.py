"""Standalone interactive HTML player for `(text, audio)` stress inspection."""

from __future__ import annotations

import html as html_lib
import math
from pathlib import Path
from typing import Any

from .._types import AudioVerifyResult


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val if val is not None else default)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val if val is not None else default)
    except (TypeError, ValueError):
        return default


def render_verify_html(
    report: AudioVerifyResult | dict[str, Any],
    *,
    audio_src: str | None = None,
) -> str:
    """Render an interactive word-by-word HTML audio-stress verification report."""
    data = report.to_dict() if isinstance(report, AudioVerifyResult) else report
    src = audio_src or Path(str(data.get("audio_path") or "")).name
    summary = data.get("summary") or {}
    passed = bool(data.get("passed", True))
    mismatch_cnt = _safe_int(summary.get("mismatch"), 0)
    sus_cnt = _safe_int(summary.get("suspicious"), 0)
    status_cls = "ok" if passed else "bad"
    status_txt = "PASS" if passed else f"FAIL ({mismatch_cnt} mismatch)"

    rows_html: list[str] = []
    for w in data.get("words") or []:
        st = str(w.get("status") or "ok")
        vcls = "ok" if st in ("ok", "monosyllabic") else ("warn" if st == "suspicious" else "bad")
        start_s = _safe_float(w.get("start"), 0.0)
        end_s = _safe_float(w.get("end"), 0.0)
        ac = w.get("acoustic") or {}
        margin = _safe_float(ac.get("prominence_margin_db"), 0.0)
        ac_status = str(ac.get("acoustic_status") or "-")
        j_issue = w.get("judge_issue") or {}
        heard = j_issue.get("heard") or w.get("ctc_heard") or "ok"
        fix_tts = str(w.get("tts_hint") or "") if st in ("suspicious", "mismatch") else ""
        hom_badge = " <small>[HOM]</small>" if w.get("homograph") else ""
        rows_html.append(
            f"<tr>"
            f"<td><button type='button' onclick='playSpan({start_s},{end_s})'>▶ {start_s:.2f}s</button></td>"
            f"<td><b>{html_lib.escape(str(w.get('word') or ''))}</b>{hom_badge}<br/><small>/{html_lib.escape(str(w.get('ipa') or ''))}/</small></td>"
            f"<td><b>{html_lib.escape(str(w.get('expected_kirtis') or ''))}</b> <small>[{html_lib.escape(str(w.get('caps_cue') or ''))}]</small></td>"
            f"<td>{html_lib.escape(ac_status)} <small>({margin:+.1f} dB)</small></td>"
            f"<td>{html_lib.escape(str(heard))}</td>"
            f"<td class='{vcls}'><b>{html_lib.escape(st.upper())}</b></td>"
            f"<td><code>{html_lib.escape(fix_tts)}</code></td>"
            f"</tr>"
        )

    return f"""<!doctype html>
<html lang="lt"><head><meta charset="utf-8" /><title>kirtis · Audio Stress Report</title>
<style>
  body {{ background:#0f1218; color:#e6e9f2; font-family:system-ui,-apple-system,sans-serif; max-width:1180px; margin:2rem auto; padding:0 1rem; }}
  .card {{ background:#181d27; border:1px solid #2b3344; border-radius:12px; padding:1.2rem; margin:1rem 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
  th, td {{ border-bottom:1px solid #252c3b; padding:.45rem .55rem; text-align:left; vertical-align:top; }}
  th {{ color:#94a0b8; }} small {{ color:#94a0b8; }}
  button {{ background:#273146; color:#eef2fb; border:1px solid #3f4d6d; border-radius:6px; padding:.22rem .5rem; cursor:pointer; }}
  .ok {{ color:#5fd38d; }} .warn {{ color:#f5c451; }} .bad {{ color:#ff7b7b; }}
</style></head><body>
<h1>kirtis · Kirčiavimo &amp; Garso Patikra</h1>
<div class="card">
  <p>Status: <b class="{status_cls}">{status_txt}</b> · Align: <b>{html_lib.escape(str(data.get('alignment_method')))}</b> · CTC CER: <b>{html_lib.escape(str(data.get('ctc_cer'))) if data.get('ctc_cer') is None else f"{_safe_float(data.get('ctc_cer')):.4f}"}</b> · Suspicious: <b>{sus_cnt}</b></p>
  <audio id="player" controls src="{html_lib.escape(src)}" style="width:100%"></audio>
  <p><b>Accented text:</b> {html_lib.escape(str(data.get('accented_text') or ''))}</p>
</div>
<div class="card">
  <table><thead><tr><th>Time</th><th>Word / IPA</th><th>Expected Kirtis</th><th>Acoustic Prominence</th><th>CTC / Judge</th><th>Verdict</th><th>TTS Hint</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody></table>
</div>
<script>
const p = document.getElementById('player');
let stopTimer = null;
function playSpan(a, b) {{
  clearTimeout(stopTimer);
  p.currentTime = Math.max(0, a - 0.05);
  p.play();
  stopTimer = setTimeout(() => p.pause(), Math.max(250, (b - a + 0.15) * 1000));
}}
</script></body></html>"""
