"""Gradio Space interactive UI for `kirtis` Lithuanian accentuation and audio stress QA."""

from __future__ import annotations

import html as html_lib
import json
import re
import threading
from pathlib import Path
from typing import Any

from kirtis import (
    KirtisEngine,
    syllabify,
    syllable_caps_cue,
    text_to_ipa,
    validate_kirtis,
    verify_audio,
)
from kirtis.phonology import split_sentences

try:
    import gradio as gr
except ImportError:  # pragma: no cover - optional local UI dependency
    gr = None

_ENGINE_LOCK = threading.Lock()
_ENGINE: KirtisEngine | None = None
_OUTER_PUNCT = ".,!?;:„“\"'()[]{}«»—–"


def get_engine() -> KirtisEngine:
    """Thread-safe lazy singleton for `KirtisEngine`."""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = KirtisEngine(mode="auto", lazy=True)
    return _ENGINE


def _render_token_table(tokens: list[Any]) -> str:
    if not tokens:
        return "<p><em>No alphabetic tokens to display.</em></p>"
    rows: list[str] = []
    for tok in tokens:
        vars_txt = ""
        if tok.variants:
            top_vars = ", ".join(
                f"{html_lib.escape(str(v.get('kirtis', '')))} "
                f"({html_lib.escape(str(v.get('meaning', '')))}, {float(v.get('prob', 0.0)):.2f})"
                for v in tok.variants[:3]
            )
            vars_txt = top_vars
        elif tok.homograph:
            vars_txt = "homograph"
        rows.append(
            "<tr>"
            f"<td>{html_lib.escape(tok.word)}</td>"
            f"<td><b>{html_lib.escape(tok.kirtis)}</b></td>"
            f"<td>{html_lib.escape('·'.join(tok.syllables))}</td>"
            f"<td><code>{html_lib.escape(syllable_caps_cue(tok.kirtis))}</code></td>"
            f"<td>{html_lib.escape(tok.tts_hint)}</td>"
            f"<td><code>/{html_lib.escape(tok.ipa)}/</code></td>"
            f"<td><code>{html_lib.escape(tok.source)}</code></td>"
            f"<td>{float(tok.confidence):.3f}</td>"
            f"<td>{vars_txt}</td>"
            "</tr>"
        )
    return (
        '<div style="overflow-x:auto">'
        '<table style="width:100%;border-collapse:collapse;font-size:14px">'
        "<thead><tr>"
        "<th>Word</th><th>Kirtis</th><th>Syllables</th><th>CAPS Cue</th>"
        "<th>TTS Hint</th><th>IPA</th><th>Source</th><th>Conf</th><th>Homograph / Variants</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def handle_accent(text: str, narrow_ipa: bool = False) -> tuple[str, str, str]:
    """Accentuate text, transcribe IPA, and render HTML token breakdown."""
    if not text or not text.strip():
        return "", "", "<p><em>Enter Lithuanian text above.</em></p>"
    engine = get_engine()
    res = engine.accentuate(text)
    ipa = text_to_ipa(res.text, narrow=narrow_ipa)
    table = _render_token_table(res.tokens)
    return res.text, ipa, table


def handle_validate(text: str) -> str:
    """Validate accented/plain Lithuanian text against VLKK phonology and show syllabification."""
    if not text or not text.strip():
        return "_Enter Lithuanian text or accented words to validate._"
    issues = validate_kirtis(text)
    lines: list[str] = []
    if not issues:
        lines.append("### PASS — All stress marks are phonologically valid.")
    else:
        lines.append(f"### FAIL — {len(issues)} validation issue(s) found:")
        for iss in issues:
            lines.append(f"- **`{iss.word}`** (`{iss.code}`): {iss.message}")

    lines.append("\n#### Syllabification & IPA")
    for m in re.finditer(r"[^\s]+", text.strip()):
        tok = m.group(0).strip(_OUTER_PUNCT)
        if not tok:
            continue
        syls = syllabify(tok)
        ipa = text_to_ipa(tok)
        lines.append(f"- `{tok}` → `{'-'.join(syls)}` · `/{ipa}/`")
    return "\n".join(lines)


def handle_adversarial(text: str, language: str = "lt") -> tuple[str, str]:
    """Build an adversarial TTS watchlist guide and JSON summary for multi-sentence narration."""
    if not text or not text.strip():
        return "Enter one or more Lithuanian sentences.", "{}"
    sents = [
        s.strip()
        for line in text.splitlines()
        for s in split_sentences(line)
        if s.strip()
    ]
    if not sents:
        sents = [text.strip()]
    plan = get_engine().build_adversarial_audit(sents, language=language)
    return plan.adversarial_guide, json.dumps(plan.to_dict(), ensure_ascii=False, indent=2)


def handle_verify_audio(
    audio_path: str | None,
    text: str,
    align_mode: str = "auto",
) -> tuple[str, str]:
    """Verify spoken Lithuanian audio against expected text accents."""
    if not audio_path or not Path(audio_path).is_file():
        return "_Upload or record a Lithuanian audio file first._", ""
    if not text or not text.strip():
        return "_Enter expected Lithuanian text first._", ""

    rep = verify_audio(
        text,
        audio_path,
        engine=get_engine(),
        align_mode=align_mode,
    )
    status_lbl = "PASS" if rep.passed else "FAIL"
    summary_md = (
        f"### {status_lbl}\n"
        f"- **Duration:** {rep.duration_sec:.2f}s · **Alignment:** `{rep.alignment_method}` · "
        f"**CTC CER:** `{rep.ctc_cer}`\n"
        f"- **Accented text:** {rep.accented_text}\n"
        f"- **CTC heard:** `{rep.ctc_transcript or '-'}`\n"
        f"- **Counts:** {json.dumps(rep.summary, ensure_ascii=False)}"
    )
    rows: list[str] = []
    for w in rep.words:
        ac = w.acoustic or {}
        heard = w.ctc_heard or (w.judge_issue or {}).get("heard") or "-"
        rows.append(
            "<tr>"
            f"<td>{html_lib.escape(w.word)}</td>"
            f"<td><b>{html_lib.escape(w.expected_kirtis)}</b></td>"
            f"<td><code>{html_lib.escape(w.caps_cue)}</code></td>"
            f"<td><code>{float(w.start):.2f}s–{float(w.end):.2f}s</code></td>"
            f"<td><b>{html_lib.escape(w.status)}</b></td>"
            f"<td>{html_lib.escape(str(ac.get('acoustic_status', '-')))} "
            f"({float(ac.get('prominence_margin_db') or 0.0):+.1f} dB)</td>"
            f"<td>{html_lib.escape(str(heard))}</td>"
            "</tr>"
        )
    table_html = (
        '<div style="overflow-x:auto">'
        '<table style="width:100%;border-collapse:collapse;font-size:14px">'
        "<thead><tr>"
        "<th>Word</th><th>Expected</th><th>CAPS Cue</th><th>Span</th>"
        "<th>Status</th><th>Acoustic</th><th>CTC / Judge</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )
    return summary_md, table_html


def build_demo() -> Any:
    """Construct the Gradio Blocks application."""
    assert gr is not None
    with gr.Blocks(title="kirtis — Lithuanian Accentuation & Audio Stress QA") as app:
        gr.Markdown(
            "# `kirtis` — Lithuanian Accentuation (*kirčiavimas*), IPA & Audio Stress QA\n"
            "Zero-dependency VLKK phonology core + dual-neural morphology ensemble. Measured: `99.58%` token agreement "
            "(95% CI `99.53–99.62`) with the automatic stress marks of an 80,222-token parliamentary-transcript slice; "
            "not a human-gold accuracy figure. "
            "[GitHub](https://github.com/Algiras/kirtis) · "
            "[Benchmarks Dataset](https://huggingface.co/datasets/Algimantas/kirtis-benchmarks)"
        )

        with gr.Tab("Accentuate & IPA"):
            inp_text = gr.Textbox(
                label="Lithuanian text",
                lines=3,
                value="Trečias namo aukštas švietė šiltai, kai grįžome namo.",
            )
            chk_narrow = gr.Checkbox(label="Narrow IPA (tone contours & final devoicing)", value=False)
            btn_acc = gr.Button("Accentuate & Transcribe IPA", variant="primary")
            out_acc = gr.Textbox(label="Accented text", lines=2)
            out_ipa = gr.Textbox(label="IPA", lines=2)
            out_tbl = gr.HTML(label="Token breakdown")
            btn_acc.click(handle_accent, [inp_text, chk_narrow], [out_acc, out_ipa, out_tbl])
            gr.Examples(
                examples=[
                    ["Trečias namo aukštas švietė šiltai, kai grįžome namo.", False],
                    ["Šios kalbos žodynas yra turtingas, o visos kalbos skamba švelniai.", False],
                    ["LIETUVOS RESPUBLIKOS SEIMAS PRIĖMĖ ĮSTATYMĄ.", False],
                    ["Lopšelis-darželis kviečia rašyti info@mokykla.lt arba https://lrt.lt!", True],
                ],
                inputs=[inp_text, chk_narrow],
            )

        with gr.Tab("VLKK Validator"):
            inp_val = gr.Textbox(
                label="Accented or plain Lithuanian text / words",
                lines=3,
                value="Lãbas, rýtas! lopšẽlis-daržẽlis Cześć świecie! pĺytų ũžti",
            )
            btn_val = gr.Button("Validate & Syllabify", variant="primary")
            out_val = gr.Markdown()
            btn_val.click(handle_validate, [inp_val], [out_val])

        with gr.Tab("Adversarial TTS Watchlist"):
            inp_adv = gr.Textbox(
                label="Narration sentences",
                lines=4,
                value=(
                    "Senos kalbos garsai skambėjo tyliai.\n"
                    "Ilgos ir gražios kalbos tęsėsi iki vidurnakčio."
                ),
            )
            inp_lang = gr.Radio(["lt", "en"], value="lt", label="Guide language")
            btn_adv = gr.Button("Build Adversarial Watchlist", variant="primary")
            out_guide = gr.Textbox(label="Contrastive TTS Watchlist Guide", lines=10)
            out_adv_json = gr.Code(label="Structured JSON Audit Plan", language="json")
            btn_adv.click(handle_adversarial, [inp_adv, inp_lang], [out_guide, out_adv_json])

        with gr.Tab("Audio Stress Verification"):
            inp_aud = gr.Audio(label="Lithuanian speech recording", type="filepath")
            inp_aud_txt = gr.Textbox(
                label="Expected Lithuanian text",
                lines=2,
                value="Senos kalbos garsai skambėjo tyliai.",
            )
            inp_align = gr.Radio(["auto", "energy", "ctc"], value="auto", label="Alignment mode")
            btn_ver = gr.Button("Verify Audio Stress", variant="primary")
            out_ver_md = gr.Markdown()
            out_ver_tbl = gr.HTML()
            btn_ver.click(handle_verify_audio, [inp_aud, inp_aud_txt, inp_align], [out_ver_md, out_ver_tbl])

    return app


demo = build_demo() if gr is not None else None

if __name__ == "__main__" and demo is not None:  # pragma: no cover
    demo.launch()
