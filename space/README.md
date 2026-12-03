---
title: kirtis — Lithuanian Accentuation & Audio Stress QA
emoji: 🇱🇹
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: mit
short_description: SOTA Lithuanian accentuation (99.47%), IPA, morphology, and audio stress QA
---

# `kirtis` — SOTA Lithuanian Accentuation (*kirčiavimas*) & Audio Stress QA

Interactive demo of **[`Algiras/kirtis`](https://github.com/Algiras/kirtis)**:

- **Accentuate & IPA:** Context-sensitive dual-neural + morphological ensemble (`99.47%` token accuracy / `95.12%` whole-sentence accuracy on deduplicated held-out text; `100%` on curated homograph minimal pairs).
- **VLKK Phonology Validator:** Checks stress legality, syllabification, hyphenated compounds, ALL-CAPS headlines, URLs/emails, and foreign diacritics.
- **Adversarial TTS Watchlist:** Generates contrastive homograph stress traps (`TEISINGA kalbõs ≠ SPĄSTAI kal̃bos`) and plain-letter vowel-doubling TTS cues.
- **Audio Stress Verification:** Aligns spoken audio to text via Wav2Vec2 CTC Viterbi or voiced energy and inspects word/syllable stress prominence.

Benchmarks dataset: [`Algimantas/kirtis-benchmarks`](https://huggingface.co/datasets/Algimantas/kirtis-benchmarks)
