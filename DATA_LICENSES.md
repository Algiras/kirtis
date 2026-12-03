# Data & Model Provenance and Licenses

All Python source code in **`kirtis`** is licensed under the **MIT License** ([LICENSE](LICENSE)).

When installing optional neural weights, audio forced-alignment models, or compiling the full morphological SQLite lexicon, the software downloads third-party artifacts at runtime under their respective upstream licenses and terms:

| Resource | Role in `kirtis` | Upstream Source | Attribution & License Notes |
| --- | --- | --- | --- |
| **Banano Kirtis v2** | XLM-RoBERTa-large syllable + pitch-accent classifier | [`kristijonas/banano-kirtis-v2`](https://huggingface.co/kristijonas/banano-kirtis-v2) | Created by Kristijonas; fetched on demand via Hugging Face Hub (`CC-BY-4.0`). |
| **`kirtis-v1`** | Fine-tuned XLM-RoBERTa-large accentuator (optional backbone; measurements in the README) | [`Algimantas/kirtis-v1`](https://huggingface.co/Algimantas/kirtis-v1) | Derived from `kristijonas/banano-kirtis-v2` + `meldynamics/lt-stressed-corpus` (`rows 0..99,999`); **CC-BY-4.0**. |
| **LitLat-BERT Lithuanian Accentuator** | ONNX joint character-attention accentuator + 804-tag morph Tagger | [`alexbalandi/litlat-bert-lithuanian-accentuator`](https://huggingface.co/alexbalandi/litlat-bert-lithuanian-accentuator) | Created by Aleksandras Balandis; fetched on demand via Hugging Face Hub (**CC-BY-SA 4.0**). |
| **Lithuanian Stressed Corpus** | Source rows `0..99,999` for the morph lexicon and `kirtis-v1` fine-tuning; rows `>= 100,000` are the Suite 2 evaluation tail | [`meldynamics/lt-stressed-corpus`](https://huggingface.co/datasets/meldynamics/lt-stressed-corpus) | Fetched via Hugging Face Datasets / Hub when running corpus build or Suite 2 eval. Its stress layer was produced automatically (VDU Kirtis), not hand-verified. |
| **Kaikki / Wiktextract Lithuanian** | Inflected morphological paradigms, VLKK stress classes, UD grammatical features | [`kaikki.org` Lithuanian JSONL](https://kaikki.org/dictionary/Lithuanian/) | Derived from English Wiktionary via `wiktextract`; **CC-BY-SA 4.0**. |
| **Lithuanian G2P / LIEPA-3 + VDU EMO Lexicon** | ~233k stress-annotated pronunciation lexicon (OOV coverage expansion) | [`svogunas/g2p-lt-lexicon`](https://github.com/svogunas/g2p-lt-lexicon) / HF mirror | Based on LIEPA-3 and VDU EMO pronunciation resources; follow upstream repo attribution. |
| **Wav2Vec2 XLSR Lithuanian** | CTC character posterior forced word alignment (`words_json`-free audio verification) | [`m3hrdadfi/wav2vec2-large-xlsr-lithuanian`](https://huggingface.co/m3hrdadfi/wav2vec2-large-xlsr-lithuanian) | Fine-tuned XLSR-53 Lithuanian ASR model; **Apache-2.0**. |

> **Important:** The compiled SQLite lexicon (`lt_morph_lexicon.sqlite`) is **not** committed to git. Users compile it locally via `kirtis corpus-build` so provenance, filtering, and held-out split boundaries (`rows >= 100,000`) remain reproducible.
