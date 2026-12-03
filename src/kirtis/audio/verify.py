"""End-to-end `(text, audio)` Lithuanian stress verification."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._types import AudioVerifyResult, WordAudioVerdict
from ..adversarial import strip_tts_tags
from ..engine import KirtisEngine
from ..phonology import SENT_SPLIT_RE, kirtis_to_tts_hint, strip_kirtis, syllable_caps_cue, word_key
from .align import align_words_to_audio
from .metrics import analyze_word_acoustic_stress

AudioJudgeFn = Callable[[Path, str, str], dict[str, Any]]


def _map_issues_to_indices(words: list[str], issues: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    mapped: dict[int, dict[str, Any]] = {}
    used: set[int] = set()
    word_keys = [word_key(w) for w in words]
    for it in issues:
        iw = str(it.get("word") or it.get("expected") or "")
        ik = word_key(iw)
        if not ik:
            continue
        for idx, wk in enumerate(word_keys):
            if wk == ik and idx not in used:
                mapped[idx] = it
                used.add(idx)
                break
        else:
            for idx, wk in enumerate(word_keys):
                if wk == ik:
                    mapped[idx] = it
                    break
    return mapped


def verify_audio(
    text: str,
    audio_path: str | Path,
    *,
    engine: KirtisEngine | None = None,
    words_json: str | Path | None = None,
    align_mode: str = "auto",
    judge: AudioJudgeFn | None = None,
    custom_words: list[str] | None = None,
    language: str = "lt",
    max_ctc_cer: float = 0.35,
) -> AudioVerifyResult:
    """Match expected SOTA accents against spoken audio using alignment, acoustics, and optional judge."""
    wav = Path(audio_path)
    if not wav.is_file():
        raise FileNotFoundError(f"Audio file not found: {wav}")

    eng = engine or KirtisEngine(mode="auto")
    clean_text = strip_tts_tags(strip_kirtis(text))
    acc_res = eng.accentuate(clean_text)
    sents = [s for s in SENT_SPLIT_RE.split(clean_text) if s.strip()] or [clean_text]
    adv_plan = eng.build_adversarial_audit(sents, custom_words=custom_words, language=language)

    plain_words = [t.word for t in acc_res.tokens]
    align_res = align_words_to_audio(wav, plain_words, words_json=words_json, mode=align_mode)
    audio_16k = align_res["audio_16k"]
    spans = align_res["spans"]

    judge_res: dict[str, Any] = {"passed": True, "high_count": 0, "issues": []}
    if judge is not None:
        judge_res = judge(wav, clean_text, adv_plan.adversarial_guide)

    judge_by_idx = _map_issues_to_indices(plain_words, list(judge_res.get("issues") or []))
    ctc_by_idx = _map_issues_to_indices(plain_words, list(align_res.get("ctc_mismatches") or []))

    verdicts: list[WordAudioVerdict] = []
    ok_cnt = 0
    sus_cnt = 0
    mis_cnt = 0
    mono_cnt = 0

    ctc_cer_raw = align_res.get("ctc_cer")
    ctc_cer_failed = ctc_cer_raw is not None and float(ctc_cer_raw) > max_ctc_cer

    for idx, tok in enumerate(acc_res.tokens):
        start_s, end_s = spans[idx] if idx < len(spans) else (0.0, 0.0)
        ac = analyze_word_acoustic_stress(audio_16k, 16000, tok.word, tok.kirtis, start_s, end_s)
        j_it = judge_by_idx.get(idx)
        c_it = ctc_by_idx.get(idx)
        j_sev = str(j_it.get("severity") or "") if j_it else ""

        if j_sev == "high" or (ctc_cer_failed and c_it and c_it.get("severity") == "high"):
            status = "mismatch"
            mis_cnt += 1
        elif j_sev == "low" or (c_it and c_it.get("severity") == "high") or ac["acoustic_status"] in ("suspect", "silent"):
            status = "suspicious"
            sus_cnt += 1
        elif ac["syllable_count"] <= 1:
            status = "monosyllabic"
            mono_cnt += 1
        else:
            status = "ok"
            ok_cnt += 1

        verdicts.append(
            WordAudioVerdict(
                index=idx,
                word=tok.word,
                expected_kirtis=tok.kirtis,
                caps_cue=syllable_caps_cue(tok.kirtis),
                tts_hint=tok.tts_hint or kirtis_to_tts_hint(tok.kirtis),
                ipa=tok.ipa,
                expected_syllable=ac["expected_syl"],
                syllable_count=int(ac["syllable_count"]),
                start=start_s,
                end=end_s,
                status=status,
                acoustic=ac,
                judge_issue=j_it,
                ctc_heard=str(c_it.get("heard")) if c_it and c_it.get("heard") is not None else None,
                homograph=tok.homograph,
            )
        )

    empty_audio_fail = len(verdicts) > 0 and float(align_res["duration_s"]) <= 0.0
    passed = bool(judge_res.get("passed", True)) and mis_cnt == 0 and not empty_audio_fail and not ctc_cer_failed
    return AudioVerifyResult(
        text=clean_text,
        accented_text=acc_res.text,
        audio_path=str(wav),
        duration_sec=float(align_res["duration_s"]),
        alignment_method=str(align_res["method"]),
        ctc_cer=ctc_cer_raw,
        ctc_transcript=str(align_res.get("heard_text") or ""),
        passed=passed,
        summary={
            "total": len(verdicts),
            "ok": ok_cnt,
            "monosyllabic": mono_cnt,
            "suspicious": sus_cnt,
            "mismatch": mis_cnt,
            "ctc_cer_exceeded": ctc_cer_failed,
        },
        words=verdicts,
        judge=judge_res if judge is not None else None,
        adversarial_guide=adv_plan.adversarial_guide,
    )
