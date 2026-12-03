"""Minimal quickstart example demonstrating accentuation, syllabification, IPA, and validation."""

from kirtis import KirtisEngine, syllabify, text_to_ipa, validate_kirtis


def main() -> None:
    engine = KirtisEngine(mode="auto")
    text = "Trečias namo aukštas švietė šiltai, kai grįžome namo."
    res = engine.accentuate(text)

    print("Mode     :", res.stats["mode"])
    print("Accented :", res.text)
    print("IPA      :", text_to_ipa(res.text))
    for tok in res.tokens:
        if tok.homograph:
            print(
                f"  HOMOGRAPH {tok.word:10s} -> {tok.kirtis:10s} "
                f"(syl={'-'.join(syllabify(tok.kirtis))}, /{tok.ipa}/, tts={tok.tts_hint})"
            )

    issues = validate_kirtis("pĺytų")
    print("Validation check on 'pĺytų':", [i.message for i in issues])


if __name__ == "__main__":
    main()
