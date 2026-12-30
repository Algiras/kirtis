"""Unified CLI (`kirtis`) for Lithuanian accentuation, phonology, IPA, corpus building, and audio verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import KirtisEngine, serve_stdio
from .morphology import MorphLexicon, resolve_lexicon_db
from .phonology import syllabify, text_to_ipa, validate_kirtis


def _read_text_arg(text: str, file_path: Path | None, ap: argparse.ArgumentParser) -> str:
    if file_path is not None:
        return file_path.read_text(encoding="utf-8")
    if text.strip():
        return text
    ap.error("Provide --text or --file")
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kirtis", description="Lithuanian accentuation and language toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, help_txt in (
        ("accent", "Accentuate Lithuanian text"),
        ("predict", "Predict accents, IPA, CAPS cues, TTS hints, and adversarial homograph traps"),
        ("adversarial", "Generate an adversarial stress watchlist / guide for TTS prompts and judges"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("positional", nargs="?", default="", help="Inline Lithuanian text")
        p.add_argument("--text", type=str, default="")
        p.add_argument("--file", type=Path)
        p.add_argument("--mode", choices=("auto", "ensemble", "lexicon"), default="auto")
        p.add_argument("--model", type=str, default=None, help="Backbone HF model ID or local path (e.g. Algimantas/kirtis-v1)")
        p.add_argument("--fusion-profile", choices=("auto", "default", "lexicon", "kirtis", "banano"), default="auto")
        p.add_argument("--lexicon-db", type=Path)
        p.add_argument("--user-lexicon", type=Path)
        p.add_argument("--no-overrides", action="store_true", help="Do not apply the bundled reviewed stress overrides")
        p.add_argument("--lang", choices=("lt", "en"), default="lt")
        p.add_argument("--json", action="store_true")

    p_syl = sub.add_parser("syllabify", help="Syllabify Lithuanian word(s)")
    p_syl.add_argument("words", nargs="+")

    p_ipa = sub.add_parser("ipa", help="Convert Lithuanian text (plain or accented) to IPA")
    p_ipa.add_argument("text")
    p_ipa.add_argument("--narrow", action="store_true", help="Include pitch contours and final devoicing")

    p_val = sub.add_parser("validate", help="Validate Lithuanian accent placement against VLKK phonology")
    p_val.add_argument("words", nargs="+")

    p_lk = sub.add_parser("lookup", help="Look up word paradigms in the compiled SQLite morph lexicon")
    p_lk.add_argument("word")
    p_lk.add_argument("--lexicon-db", type=Path)

    p_par = sub.add_parser("paradigm", help="Look up full inflected paradigm & VLKK kirčiuotė class for a lemma")
    p_par.add_argument("lemma")
    p_par.add_argument("--lexicon-db", type=Path)
    p_par.add_argument("--limit", type=int, default=40)

    p_ver = sub.add_parser("verify", help="Verify text stress marks against an audio recording")
    p_ver.add_argument("--audio", type=Path, required=True)
    p_ver.add_argument("--text", type=str, default="")
    p_ver.add_argument("--file", type=Path)
    p_ver.add_argument("--words-json", type=Path)
    p_ver.add_argument("--align", choices=("auto", "words_json", "ctc", "energy"), default="auto")
    p_ver.add_argument("--mode", choices=("auto", "ensemble", "lexicon"), default="auto")
    p_ver.add_argument("--model", type=str, default=None, help="Backbone HF model ID or local path (e.g. Algimantas/kirtis-v1)")
    p_ver.add_argument("--fusion-profile", choices=("auto", "default", "lexicon", "kirtis", "banano"), default="auto")
    p_ver.add_argument("--lexicon-db", type=Path)
    p_ver.add_argument("--judge", choices=("none", "gemini"), default="none")
    p_ver.add_argument("--judge-model", type=str, default="gemini-2.5-flash")
    p_ver.add_argument("--html", type=Path)
    p_ver.add_argument("--json", action="store_true")

    p_cb = sub.add_parser("corpus-build", help="Compile the 328k Lithuanian SQLite morphological lexicon")
    p_cb.add_argument("--out", type=Path)
    p_cb.add_argument("--sources-dir", type=Path)
    p_cb.add_argument("--download", action="store_true", help="Download Kaikki JSONL + HuggingFace sources")
    p_cb.add_argument("--no-kaikki", action="store_true")
    p_cb.add_argument("--no-g2p", action="store_true")
    p_cb.add_argument("--max-rows", type=int, default=100_000)

    p_cr = sub.add_parser("corpus-rules", help="Add word-ending stress rules to an existing SQLite lexicon")
    p_cr.add_argument("--lexicon-db", type=Path)
    p_cr.add_argument("--min-words", type=int, help="Fewest words an ending needs to become a rule (default: the tuned value)")

    p_srv = sub.add_parser("serve", help="Run persistent JSON-lines stdio IPC server")
    p_srv.add_argument("--mode", choices=("auto", "ensemble", "lexicon"), default="auto")
    p_srv.add_argument("--model", type=str, default=None, help="Backbone HF model ID or local path (e.g. Algimantas/kirtis-v1)")
    p_srv.add_argument("--fusion-profile", choices=("auto", "default", "lexicon", "kirtis", "banano"), default="auto")
    p_srv.add_argument("--lexicon-db", type=Path)
    p_srv.add_argument("--user-lexicon", type=Path)
    p_srv.add_argument("--no-overrides", action="store_true", help="Do not apply the bundled reviewed stress overrides")

    args = ap.parse_args(argv)

    if args.cmd == "syllabify":
        for w in args.words:
            print("-".join(syllabify(w)))
        return 0

    if args.cmd == "ipa":
        print(text_to_ipa(args.text, narrow=args.narrow))
        return 0

    if args.cmd == "validate":
        bad = 0
        for w in args.words:
            issues = validate_kirtis(w)
            if issues:
                bad += 1
                print(f"INVALID {w}: " + "; ".join(i.message for i in issues))
            else:
                print(f"OK      {w}")
        return 1 if bad else 0

    if args.cmd == "lookup":
        lex = MorphLexicon(args.lexicon_db)
        entry = lex.lookup(args.word)
        if not entry:
            print(json.dumps({"word": args.word, "found": False, "db_available": lex.available}))
            return 1
        print(json.dumps({"word": args.word, "found": True, **entry}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "paradigm":
        lex = MorphLexicon(args.lexicon_db)
        par = lex.paradigm(args.lemma, limit=args.limit)
        if not par:
            print(json.dumps({"lemma": args.lemma, "found": False, "db_available": lex.available}))
            return 1
        print(json.dumps({"found": True, **par}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "corpus-build":
        from .corpus import build_lexicon

        stats = build_lexicon(
            out_db=args.out,
            sources_dir=args.sources_dir,
            max_rows=args.max_rows,
            use_kaikki=not args.no_kaikki,
            use_g2p=not args.no_g2p,
            download_sources=args.download,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "corpus-rules":
        from .corpus import write_ending_rules
        from .corpus.endings import MIN_WORDS

        try:
            stats = write_ending_rules(resolve_lexicon_db(args.lexicon_db), min_words=args.min_words or MIN_WORDS)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "serve":
        engine = KirtisEngine(
            mode=args.mode,
            lexicon_db=args.lexicon_db,
            user_lexicon=args.user_lexicon,
            overrides=not args.no_overrides,
            banano_model=args.model,
            fusion_profile=args.fusion_profile,
            lazy=False,
        )
        serve_stdio(engine)
        return 0

    if args.cmd in ("accent", "predict", "adversarial"):
        inline = args.text or args.positional
        text = _read_text_arg(inline, args.file, ap)
        engine = KirtisEngine(
            mode=args.mode,
            lexicon_db=args.lexicon_db,
            user_lexicon=args.user_lexicon,
            overrides=not args.no_overrides,
            banano_model=args.model,
            fusion_profile=args.fusion_profile,
        )
        if args.cmd == "accent":
            res = engine.accentuate(text)
            if args.json:
                print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(res.text)
            return 0
        if args.cmd == "predict":
            res = engine.accentuate(text)
            adv = engine.build_adversarial_audit([text], language=args.lang)
            if args.json:
                print(json.dumps({"accent": res.to_dict(), "adversarial": adv.to_dict()}, ensure_ascii=False, indent=2))
            else:
                print("ACCENTED:", res.text)
                for tok in res.tokens:
                    print(
                        f"  {tok.word:16s} -> {tok.kirtis:16s} | syl={'-'.join(tok.syllables):16s} "
                        f"| /{tok.ipa}/ | tts={tok.tts_hint} ({tok.source}, {tok.confidence:.2f})"
                    )
                if adv.adversarial_guide:
                    print("\n" + adv.adversarial_guide)
            return 0

        sents = [s for s in text.splitlines() if s.strip()] or [text]
        adv = engine.build_adversarial_audit(sents, language=args.lang)
        if args.json:
            print(json.dumps(adv.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(adv.adversarial_guide or "(no high-risk homograph/stress targets detected)")
        return 0

    # args.cmd == "verify"
    from .audio import make_gemini_audio_judge, render_verify_html, verify_audio

    text = _read_text_arg(args.text, args.file, ap)
    engine = KirtisEngine(
        mode=args.mode,
        lexicon_db=args.lexicon_db,
        banano_model=args.model,
        fusion_profile=args.fusion_profile,
    )
    judge_fn = make_gemini_audio_judge(model=args.judge_model) if args.judge == "gemini" else None
    rep = verify_audio(
        text,
        args.audio,
        engine=engine,
        words_json=args.words_json,
        align_mode=args.align,
        judge=judge_fn,
    )
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_verify_html(rep), encoding="utf-8")
    if args.json:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"VERIFY {'PASS' if rep.passed else 'FAIL'} | align={rep.alignment_method} "
            f"| ctc_cer={rep.ctc_cer} | summary={rep.summary}"
        )
        print("ACCENTED:", rep.accented_text)
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
