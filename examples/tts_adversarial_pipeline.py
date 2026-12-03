"""Example: Generate an adversarial stress watchlist & TTS respelling hints before synthesis."""

from kirtis import KirtisEngine


def main() -> None:
    engine = KirtisEngine(mode="auto")
    sentences = [
        "Senos kalbos garsai skambėjo prie Trakų pilies.",
        "Ilgos ir gražios kalbos tęsėsi iki vidurnakčio.",
        "Vėliava buvo iškelta virš aukšto bokšto.",
        "Vėliau buvo iškelta daug svarbių minčių.",
    ]
    plan = engine.build_adversarial_audit(sentences, language="en")
    print("=== Accentuated Sentences ===")
    for s in plan.accented_sentences:
        print(" ", s)
    print("\n=== Contrastive Adversarial Stress Watchlist ===")
    print(plan.adversarial_guide)


if __name__ == "__main__":
    main()
