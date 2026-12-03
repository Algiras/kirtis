---
title: kirtis — Lithuanian Accentuation & Audio Stress QA
emoji: ⚡
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: mit
short_description: Lithuanian accentuation, IPA & audio stress QA
---

# `kirtis` — Lithuanian Accentuation (*kirčiavimas*) & Audio Stress QA

Interactive demo of **[`Algiras/kirtis`](https://github.com/Algiras/kirtis)**:

- **Accentuate & IPA:** Context-sensitive dual-neural + morphological ensemble. Measured on 7,138 sentences / 80,222 tokens of parliamentary transcripts, it agrees with the corpus's automatic stress marks on `99.58%` of tokens (95% CI `99.53–99.62`) and `95.46%` of whole sentences. That is agreement with an automatic reference on one genre, not accuracy against human gold; the [README](https://github.com/Algiras/kirtis#benchmarks) has the breakdowns and caveats.
- **VLKK Phonology Validator:** Checks stress legality, syllabification, hyphenated compounds, ALL-CAPS headlines, URLs/emails, and foreign diacritics.
- **Adversarial TTS Watchlist:** Generates contrastive homograph stress traps (`TEISINGA kalbõs ≠ SPĄSTAI kal̃bos`) and plain-letter vowel-doubling TTS cues.
- **Audio Stress Check:** Aligns spoken audio to text via Wav2Vec2 CTC Viterbi or voiced energy and inspects word/syllable stress prominence. The prominence check is an advisory heuristic that has not been scored against labelled recordings.

Benchmarks dataset: [`Algimantas/kirtis-benchmarks`](https://huggingface.co/datasets/Algimantas/kirtis-benchmarks)
