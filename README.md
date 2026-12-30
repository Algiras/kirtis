# kirtis

**Lithuanian accentuation (*kirčiavimas*), phonology, morphology, G2P-IPA, and text-to-audio stress checking toolkit, with measured results and their limits stated in [Benchmarks](#benchmarks).**

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-Algiras%2Fkirtis-181717?style=flat-square&logo=github)](https://github.com/Algiras/kirtis)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Algimantas%2Fkirtis-FFD21E?style=flat-square)](https://huggingface.co/spaces/Algimantas/kirtis)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Algimantas%2Fkirtis--v1-FFD21E?style=flat-square)](https://huggingface.co/Algimantas/kirtis-v1)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmarks-Algimantas%2Fkirtis--benchmarks-FFD21E?style=flat-square)](https://huggingface.co/datasets/Algimantas/kirtis-benchmarks)

Lithuanian is a free-stress, pitch-accent language (`\u0300` grave/short *kairinis*, `\u0301` acute *dešininis*, `\u0303` tilde *riestinis*) where thousands of word forms change stress position or tone across grammatical cases, numbers, parts of speech, and syntactic contexts (*kalbõs* vs *kal̃bos*, *nãmo* vs *namõ*, *iškeltà* vs *ìškelta*).

**`kirtis`** combines phonological legality constraints, morphology-aware SQLite paradigm disambiguation (327,980 word forms / 6,076 multi-stress homographs / 5,362 lemmas with *kirčiuotė*), and dual-neural log-linear ensemble fusion (`banano-kirtis-v2` + `litlat-bert`) into one modular library and CLI — while keeping the core Python package **zero-dependency**.

---

## Highlights

- **Pure-Python Phonology & VLKK Validation (`0` dependencies):**
  - Canonical NFC normalization & stray `U+0307` cleanup (`normalize_kirtis`, `strip_kirtis`, preserving foreign consonant acutes and URLs/emails).
  - Syllabification preserving diphthongs, affricates, palatalization, prefix hiatus (`pa-im-ti`), hyphenated compounds, and mixed codas (`syllabify("pir̃kioje") -> ["pir̃", "kio", "je"]`).
  - Stress- & assimilation-aware G2P → IPA phonemizer (`word_to_ipa`, `text_to_ipa`, broad & narrow tone contours).
  - Phonological legality checker (`validate_kirtis`) catching impossible marks (e.g. acute/tilde on short vowels or non-nucleus consonants).
- **Dual-Neural + Morphological Ensemble, with an optional fine-tuned backbone:**
  - Validity-masked log-linear fusion over [`kristijonas/banano-kirtis-v2`](https://huggingface.co/kristijonas/banano-kirtis-v2) + [`alexbalandi/litlat-bert-lithuanian-accentuator`](https://huggingface.co/alexbalandi/litlat-bert-lithuanian-accentuator) + 804-tag morphological paradigm scoring + curated & 328k SQLite homograph priors + OOV passive-participle rules. Every fusion constant lives in one `FusionProfile` dataclass.
  - Measured on 7,138 sentences / 80,222 tokens of parliamentary transcripts: the default ensemble agrees with the corpus's automatic stress marks on `99.58%` of tokens (95% CI `99.53–99.62`) and `95.46%` of whole sentences; with the fine-tuned [`Algimantas/kirtis-v1`](https://huggingface.co/Algimantas/kirtis-v1) backbone (`KirtisEngine(banano_model="Algimantas/kirtis-v1")`) `99.66%` (`99.62–99.70`) and `96.27%`. `kirtis-v1` alone, in a single forward pass, reaches `99.61%` (`99.56–99.65`).
  - These are agreement rates with an automatic reference on one genre that the neural backbones were largely trained on, not accuracy against human gold.
  - Against hand-placed stress in literary text (3,619 sentences / 42,793 tokens of poetry and prose) the same two ensembles get `97.31%` (95% CI `97.15–97.46`) and `97.34%` (`97.19–97.49`) of tokens right, and `75.7%` and `75.9%` of whole sentences. On that set `kirtis-v1` alone (`97.03%`) is not distinguishable from Banano-kirtis-v2 (`96.96%`). [Benchmarks](#benchmarks) has the breakdowns and the caveats.
- **328k Morphological & Homograph Lexicon Compiler (`kirtis corpus-build`, `kirtis paradigm`):**
  - Reproducibly compiles `lt_morph_lexicon.sqlite` (verified `0` illegal stress marks across all 334,125 variant forms) from [`meldynamics/lt-stressed-corpus`](https://huggingface.co/datasets/meldynamics/lt-stressed-corpus) (`0..99,999`, holding out `>= 100,000`), Kaikki/Wiktextract Lithuanian JSONL (including lemma *kirčiuotė* classes `1`–`4`), and [`svogunas/g2p-lt-lexicon`](https://github.com/svogunas/g2p-lt-lexicon).
- **Adversarial TTS Stress QA & Text-to-Audio Verification (`kirtis verify`, `kirtis adversarial`):**
  - Selects phonologically legal contrastive stress traps (`TEISINGA kalbõs ≠ SPĄSTAI kal̃bos`) and plain-letter TTS vowel-doubling hints (`Kauukas`, `naamo`) per sentence.
  - Matches predicted text accents against audio recordings using `words.json`, vectorized NumPy Wav2Vec2 CTC Viterbi forced alignment (`m3hrdadfi/wav2vec2-large-xlsr-lithuanian`), or voiced-energy fallback, paired with syllable prominence checks and an interactive clickable HTML inspector. The prominence check is an advisory heuristic: it has not been scored against labelled recordings (see [What is not measured](#what-is-not-measured)).
- **Persistent JSON-lines IPC Daemon (`kirtis serve`):**
  - Zero-startup-latency stdio worker protocol for Node/TypeScript, Go, or Rust pipelines.

---

## Architecture

```mermaid
flowchart LR
    T["Input Lithuanian Text"] --> P["Phonology & Normalization<br/>(strip_kirtis, TOKEN_RE, valid_stress_cells)"]
    P --> U{"Tier 0: User Lexicon,<br/>then reviewed overrides?"}
    U -- "match" --> OUT["Accented Tokens + Syllables + IPA"]
    U -- "pass" --> B["XLM-R backbone<br/>(Banano-kirtis-v2 or kirtis-v1:<br/>Syllable/Accent Probs)"]
    U -- "pass" --> L["LitLat-BERT ONNX<br/>(Char Stress Probs + 804-Tag Morph)"]
    L --> M["Tier 1: Morph Disambiguation<br/>(HOMOGRAPH_PARADIGMS + 328k SQLite + OOV Rules)"]
    B --> F["Log-Linear Validity-Masked Fusion"]
    M --> F
    F --> OUT
    OUT --> ADV["Adversarial Watchlist & TTS Hints<br/>(build_adversarial_audit)"]
    OUT --> VER["Audio Stress Verifier<br/>(Wav2Vec2 CTC Viterbi + Acoustic Prominence + HTML)"]
```

**Reviewed overrides.** [`src/kirtis/data/overrides.json`](src/kirtis/data/overrides.json) fixes words that the automatic corpus, and models trained on it, stress wrongly (e.g. *sū́rio* "cheese", which the corpus marks *sū̃rio*). It is applied before fusion, unless the tagger reports a different part of speech, and reported as `source: "curated_override"`. A `--user-lexicon` entry still wins, and `KirtisEngine(overrides=False)` or the CLI flag `--no-overrides` turns it off. A lexicon or override file that is missing or not valid JSON raises a `RuntimeWarning`. The curated suites (1, 4, 5, 6) below were run with this layer. The main tables for Suites 2, 3 and 7 were produced before it existed; [a rerun](#rerun-with-the-override-layer-and-the-newer-homograph-rules) gives what it changed there.

**Homographs that grammar cannot separate.** Some spellings have two readings with the same part of speech and the same grammatical tags (*klausė*: *kláusė* "asked" and *klaũsė* "listened"; *kelių*: *kẽlių* "of knees" and *kelių̃* "of roads"), so the tagger gives no way to choose. For the 20 spellings in [`src/kirtis/data/lexical_homographs.json`](src/kirtis/data/lexical_homographs.json) kirtis writes a default reading unless a neighbouring word marks the other one (*ant kelių*, *klausė muzikos*, *pusantro metro*). The default is the meaning found in most of the corpus sentences below row 100,000 that hold the word; the file gives the counts. Tokens decided by a neighbouring word have `source: "lexical_context"`. Tokens decided by the default alone have `source: "lexical_default"` and `ambiguous: true`, and `kirtis adversarial` lists them apart from the stress traps with both readings, without calling either one correct. `variants` holds every reading with its lemma. `overrides=False` or `--no-overrides` turns the choice off and keeps the flag.

LKŽ sometimes lists a second headword with its own accent class, and its forms can coincide with the other word. "Knee" is *kẽlis* (2) and also *kelỹs* (4), so *kelių̃* is "of roads" and, by *kelỹs*, "of knees". For *kelių*, *kelyje*, *keliais*, *keliai* and *audinių* (*audìnė* (2), *audinė̃* (3a) "mink") the end-stressed variant carries this in `also`: the lemma, the headword, its accent class, the dictionary, and what the standard dictionaries give. LKŽ records historical and dialect usage, and the standard *Dabartinės lietuvių kalbos žodynas* (DŽ) gives only *kẽlis* (2) and *audìnė* (2), so the variant is reported and does not change which reading is written, and the benchmarks give no credit for it (the variant-aware score of Suite 3 counts it as attested only).

On the sentences of Suites 2, 3 and 7 that hold one of these words, right (Suite 3) or in agreement (2 and 7) without and with this step:

| Suite | Tokens | Default ensemble | Ensemble with `kirtis-v2` |
| --- | --- | --- | --- |
| 3, hand-placed stress | 33 | 19 → 29 (10 gained, 0 lost) | 12 → 29 (17 gained, 0 lost) |
| 2, automatic reference | 24 | 21 → 12 (1 gained, 10 lost) | 24 → 12 (0 gained, 12 lost) |
| 7, automatic reference | 14 | 14 → 12 (0 gained, 2 lost) | 13 → 12 (1 gained, 2 lost) |

The automatic reference of Suite 2 nearly always writes the "listened" stress for *klausė*, *paklausė* and their other persons, also in *aš klausiau, kas oponuoja* "I asked who objects", so agreement drops there. Reading the lost sentences of Suites 2 and 7, the new stress is right in all but two: *aš ilgai klausiau, ką kalbėjo...* means "listened", and *daugelis to paklausė* most likely "obeyed". Both come from the default and are marked `ambiguous`. One person read them.

The rules were written on corpus rows below 100,000 and fixed before these suites were run. Two later changes: some cues were narrowed with sentences written to break them (*abiejų kelių sankryžoje*, *klausė muzikos mokytojo*), and *pečių*, *pečiais* and *keliuose* were taken out of the list again. A Suite 7 sentence (*koklinį pečių*, a stove) showed the default overruling a correct prediction, and the training rows then showed that the models already get these three right without help. Other phrases can still trigger a wrong cue. No other word changes. The tables below for Suites 2, 3 and 7 were produced before this step existed; the curated suites were rerun with it.

---

## Lithuanian TTS resources

Export pronunciation data for a TTS engine, pair LIEPA recordings with stress and IPA labels for training, or run a blinded frontend comparison on the same Piper voice. The resource pack includes 300 original review prompts and a versioned JSONL schema. [Public resource dataset](https://huggingface.co/datasets/Algimantas/kirtis-tts-resources) · [Integration and evaluation guide](benchmarks/data/tts/README.md)

## Benchmarks

Everything below is generated by [`benchmarks/runner.py`](benchmarks/runner.py) and [`benchmarks/render_tables.py`](benchmarks/render_tables.py); the raw reports are [`benchmarks/results/2026-12-03-full-tail.json`](benchmarks/results/2026-12-03-full-tail.json) (Suite 2), [`benchmarks/results/2026-12-03-gold.json`](benchmarks/results/2026-12-03-gold.json) (Suite 3) and [`benchmarks/results/2026-12-25-curated-context.json`](benchmarks/results/2026-12-25-curated-context.json) (Suites 1, 4, 5, 6); Suite 7 and the three-model comparison come from [`benchmarks/results/2026-12-04-suites-2-3-7.json`](benchmarks/results/2026-12-04-suites-2-3-7.json), and the rerun of Suites 2, 3 and 7 on the current engine from [`benchmarks/results/2026-12-25-suites-2-3-7.json`](benchmarks/results/2026-12-25-suites-2-3-7.json). The strict and variant-aware scores of Suite 3 come from [`benchmarks/results/2026-12-26-gold-variants.json`](benchmarks/results/2026-12-26-gold-variants.json). The `kirtis-v1` rows were produced from the local fine-tuning checkpoint. Intervals are Wilson 95% intervals; paired differences use a sentence-cluster bootstrap and an exact McNemar test ([`src/kirtis/evalstats.py`](src/kirtis/evalstats.py)).

### How to read these numbers

- **Agreement, not accuracy.** The stress marks in `meldynamics/lt-stressed-corpus` were produced automatically (mostly by the former VDU Kirtis service) and were not hand-verified. Every corpus figure here is the rate of agreement with that automatic layer. The LitLat model card reports the VDU tool itself at 95.8% token-exact on a hand-stressed chrestomathy, so a system that agrees with its output 99.6% of the time also reproduces its mistakes. [Suite 3](#suite-3-accuracy-against-hand-verified-stress) is the only table here that measures accuracy.
- **One genre.** Rows `>= 100,000` are five transcripts of Seimas (parliament) sittings. Suite 3 adds literary poetry and prose, and Suite 7 short read prompts written for speech synthesis. Nothing here measures news, technical text, dialect, or names outside those settings.
- **The neural backbones have seen this text.** `kristijonas/banano-kirtis-v2` was trained on 108,324 of the corpus's 111,719 sentences, so most of this slice is training data for it and for `kirtis-v1`, which is fine-tuned from it. Only the SQLite lexicon and the `kirtis-v1` fine-tuning step exclude these rows. Document `ste-001-doc1` also has 234 sentences below row 100,000.
- **Tuning disclosure.** The 0.1.0 fusion constants and curated homograph rules were adjusted while looking at the first 492 sentences of `ste-001-doc1`. The current default constants were compared against the alternatives on `ste-001-doc1` and `ste-001-doc2`; the other three documents were used to confirm the choice, not to make it.
- **Curated suites are regression tests.** 24 of the 25 words with hand-written paradigm rules are words those suites test, so a perfect score there shows the rules work on the cases they were written for, not that the method generalises.

### Suite 2: agreement with the corpus stress layer

7,138 sentences / 80,222 word tokens from 5 documents (646 duplicate sentences skipped). Token classes: 79,031 regular words, 87 ALL-CAPS words, 1,104 tokens the corpus leaves unmarked (initials, acronyms, foreign words). Strata: 6,650 lexicon homographs, 2,500 tokens absent from the lexicon.

| System | Token agreement | 95% CI | Errors | Whole sentences | 95% CI | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `78,058/80,222` (97.30%) | 97.19–97.41 | 2,164 | `5,406/7,138` (75.74%) | 74.73–76.72 | 0.0514 |
| LitLat-BERT ONNX | `71,788/80,222` (89.49%) | 89.27–89.70 | 8,434 | `2,609/7,138` (36.55%) | 35.44–37.67 | 0.0701 |
| Banano-kirtis-v2 | `78,628/80,222` (98.01%) | 97.91–98.11 | 1,594 | `5,740/7,138` (80.41%) | 79.48–81.32 | 0.0169 |
| kirtis-v1 (standalone) | `79,909/80,222` (99.61%) | 99.56–99.65 | 313 | `6,840/7,138` (95.83%) | 95.34–96.27 | 0.0020 |
| kirtis Ensemble | `79,882/80,222` (99.58%) | 99.53–99.62 | 340 | `6,814/7,138` (95.46%) | 94.95–95.92 | 0.0061 |
| kirtis Ensemble (kirtis-v1) | `79,949/80,222` (99.66%) | 99.62–99.70 | 273 | `6,872/7,138` (96.27%) | 95.81–96.69 | 0.0045 |

By token class and lexicon stratum (agreement %, count in the header):

| System | Regular words (79,031) | ALL-CAPS (87) | Unmarked (1,104) | Homographs (6,650) | Not in lexicon (2,500) |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 97.38 | 88.51 | 92.66 | 88.71 | 51.92 |
| LitLat-BERT ONNX | 89.80 | 0.00 | 74.18 | 85.85 | 73.56 |
| Banano-kirtis-v2 | 98.10 | 0.00 | 99.55 | 99.55 | 93.12 |
| kirtis-v1 (standalone) | 99.72 | 0.00 | 99.55 | 99.62 | 93.36 |
| kirtis Ensemble | 99.64 | 93.10 | 95.83 | 99.43 | 93.56 |
| kirtis Ensemble (kirtis-v1) | 99.72 | 95.40 | 95.74 | 99.44 | 93.72 |

By document (token agreement %, tokens in the header):

| System | ste-001-doc1 (19,366) | ste-001-doc2 (14,707) | ste-001-doc3 (14,864) | ste-002-doc1 (13,989) | ste-003-doc1 (17,296) |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 97.31 | 96.95 | 97.40 | 97.54 | 97.32 |
| LitLat-BERT ONNX | 90.03 | 89.24 | 89.96 | 88.85 | 89.20 |
| Banano-kirtis-v2 | 97.99 | 98.01 | 98.19 | 97.92 | 97.96 |
| kirtis-v1 (standalone) | 99.60 | 99.60 | 99.69 | 99.52 | 99.64 |
| kirtis Ensemble | 99.50 | 99.46 | 99.63 | 99.54 | 99.75 |
| kirtis Ensemble (kirtis-v1) | 99.59 | 99.56 | 99.70 | 99.59 | 99.84 |

Disagreements by kind:

| System | Wrong syllable | Wrong tone | Missing mark | Spurious mark | Other |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 1,718 | 351 | 13 | 81 | 1 |
| LitLat-BERT ONNX | 6,054 | 1,988 | 106 | 285 | 1 |
| Banano-kirtis-v2 | 1,358 | 97 | 133 | 5 | 1 |
| kirtis-v1 (standalone) | 144 | 61 | 102 | 5 | 1 |
| kirtis Ensemble | 191 | 86 | 16 | 46 | 1 |
| kirtis Ensemble (kirtis-v1) | 151 | 61 | 13 | 47 | 1 |

Paired comparison of **kirtis Ensemble (kirtis-v1)** against each other system on the same tokens:

| Versus | Only it is right | Only the other is right | Difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 1,999 | 108 | +2.36 | +2.23 to +2.48 | < 1e-300 |
| LitLat-BERT ONNX | 8,197 | 36 | +10.17 | +9.95 to +10.39 | < 1e-300 |
| Banano-kirtis-v2 | 1,416 | 95 | +1.65 | +1.56 to +1.74 | < 1e-300 |
| kirtis-v1 (standalone) | 130 | 90 | +0.05 | +0.01 to +0.09 | 0.008 |
| kirtis Ensemble | 94 | 27 | +0.08 | +0.06 to +0.11 | 7e-10 |

Notes on this table:

- "kirtis Ensemble" is the default configuration (Banano-kirtis-v2 backbone); "kirtis Ensemble (kirtis-v1)" swaps in the fine-tuned backbone with the same fusion constants.
- The standalone wrappers leave ALL-CAPS words unmarked, which is why those rows score 0% on that class (87 tokens, about 0.1 pp).
- The ensembles add a mark to 46–47 tokens the corpus leaves bare (`abejo`, the conjunction `o`, single letters and word fragments quoted in speech); those count as disagreements.
- ECE is the expected calibration error of each system's own confidence. Speed is not in the table because the ensemble rows reuse the standalone rows' model outputs; in an unshared run on an Apple-silicon laptop (MPS) the lexicon mode handles about 5,000 tokens/s, each neural model alone about 360–460 tokens/s, and the two-model ensemble about 170 tokens/s.

#### One word accounts for most of the Banano gap

`yra` ("is") occurs 1,281 times in this slice. Banano-kirtis-v2 writes `ỹra`, the reference has `yrà`, and that single word is 1,205 of Banano's 1,594 disagreements. With `yra` tokens removed (78,941 tokens left):

| System | Token agreement without `yra` | 95% CI | Errors |
| --- | --- | --- | --- |
| Banano-kirtis-v2 | `78,552/78,941` (99.51%) | 99.46–99.55 | 389 |
| Ensemble with the 0.1.0 fusion constants | `78,420/78,941` (99.34%) | 99.28–99.39 | 521 |
| kirtis-v1 (standalone) | `78,628/78,941` (99.60%) | 99.56–99.64 | 313 |
| kirtis Ensemble | `78,601/78,941` (99.57%) | 99.52–99.61 | 340 |
| kirtis Ensemble (kirtis-v1) | `78,668/78,941` (99.65%) | 99.61–99.69 | 273 |

So the 0.1.0 ensemble beat its backbone only through the `yra` rule and was worse than it on everything else. On regular words the current default ensemble makes 288 errors against 297 for Banano-without-`yra`, and with the `kirtis-v1` backbone the fusion step changes nothing measurable there (222 errors against 221 standalone): its remaining advantage is ALL-CAPS handling (4 errors against 87), partly offset by the 47 extra marks above.

#### Tuning documents and confirmation documents

| System | `ste-001-doc1` + `doc2` (tuned on) | 95% CI | Other three documents (confirmation) | 95% CI |
| --- | --- | --- | --- | --- |
| Banano-kirtis-v2 | `33,391/34,073` (98.00%) | 97.84–98.14 | `45,237/46,149` (98.02%) | 97.89–98.15 |
| kirtis-v1 (standalone) | `33,936/34,073` (99.60%) | 99.52–99.66 | `45,973/46,149` (99.62%) | 99.56–99.67 |
| kirtis Ensemble | `33,897/34,073` (99.48%) | 99.40–99.55 | `45,985/46,149` (99.64%) | 99.59–99.69 |
| kirtis Ensemble (kirtis-v1) | `33,928/34,073` (99.57%) | 99.50–99.64 | `46,021/46,149` (99.72%) | 99.67–99.77 |

#### Change since 0.1.0 on the same 80,222 tokens

| Configuration | Token agreement | 95% CI | Errors | Whole sentences |
| --- | --- | --- | --- | --- |
| 0.1.0 release | `79,678/80,222` (99.32%) | 99.26–99.38 | 544 | `6,627/7,138` (92.84%) |
| + sentence splitter that keeps initials and abbreviations in their sentence | `79,701/80,222` (99.35%) | 99.29–99.40 | 521 | not rerun |
| + default fusion constants (this version) | `79,882/80,222` (99.58%) | 99.53–99.62 | 340 | `6,814/7,138` (95.46%) |
| + `kirtis-v1` backbone | `79,949/80,222` (99.66%) | 99.62–99.70 | 273 | `6,872/7,138` (96.27%) |

The second row was replayed from cached model outputs rather than rerun end to end. The figure published with 0.1.0 (`4,671/4,696`, 99.47%, 95% CI 99.22–99.64) covered the first 492 of these sentences, all from the document the constants were tuned on.

### Suite 3: accuracy against hand-verified stress

The reference is *Kirčiuotų tekstų chrestomatija. Lietuvių poezija ir proza* (ed. Vidas Kavaliauskas, Lietuvos edukologijos universitetas, 2014): texts by 50 Lithuanian authors from the 16th to the 21st century, stressed by hand after *Dabartinės lietuvių kalbos žodynas* (7th ed., 2012) and VLKK recommendations. It is the same book the LitLat model card reports on.

- **Licence.** The book is all rights reserved and has no open licence, so none of its text is in this repository. `--suites 3` downloads the PDF from the Internet Archive into `~/.cache/kirtis/gold` (SHA-256 checked) and extracts it there, or reads a copy passed with `--gold-file`. The report holds counts and isolated word forms only. See [DATA_LICENSES.md](DATA_LICENSES.md).
- **Sample.** 3,637 sentences were extracted from pages 11–199; 18 repeats were dropped, leaving 3,619 sentences / 42,793 word tokens: 9,180 tokens of poetry and 33,613 of prose. One genre family (literary), one annotator.
- **Not tuned on.** The models, rules and fusion constants were fixed before this set was first scored, and nothing was changed afterwards. One change was made to the reference side after a first lexicon-only run: the PDF writes `į` under a stress mark with an explicit dot (U+0307), which made about 700 correct answers look wrong, so the loader now strips that dot. This holds for the tables in this section (2026-12-03). The override layer and five homograph rules were added later; see [the rerun](#rerun-with-the-override-layer-and-the-newer-homograph-rules) for what that means for this set.

3,619 sentences / 42,793 word tokens carrying 42,738 hand-placed stress marks, from *Kirčiuotų tekstų chrestomatija. Lietuvių poezija ir proza* (ed. Vidas Kavaliauskas; Lietuvos edukologijos universitetas, Vilnius, 2014; ISBN 978-609-417-088-1): poetry 801 sentences / 9,180 tokens, prose 2,818 sentences / 33,613 tokens. 18 repeated sentences skipped. Token classes: 42,733 regular words, 5 ALL-CAPS words, 55 tokens the reference leaves unmarked (foreign words, initials, letter names, a few bare words in the print). Strata: 2,992 lexicon homographs, 4,056 tokens absent from the lexicon.

Overlap with the training corpus: 3 of the 2,806 sentences long enough to check share a 6-word sequence with rows below 100,000 of `meldynamics/lt-stressed-corpus`, and 0 more with the rows from 100,000 on.

| System | Token accuracy | 95% CI | Errors | Whole sentences | 95% CI | Right letter, any mark | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `39,111/42,793` (91.40%) | 91.13–91.66 | 3,682 | `1,649/3,619` (45.57%) | 43.95–47.19 | 92.97% | 0.0732 |
| LitLat-BERT ONNX | `38,939/42,793` (90.99%) | 90.72–91.26 | 3,854 | `1,576/3,619` (43.55%) | 41.94–45.17 | 92.55% | 0.0396 |
| Banano-kirtis-v2 | `41,492/42,793` (96.96%) | 96.79–97.12 | 1,301 | `2,652/3,619` (73.28%) | 71.81–74.70 | 97.28% | 0.0246 |
| kirtis-v1 (standalone) | `41,521/42,793` (97.03%) | 96.86–97.18 | 1,272 | `2,658/3,619` (73.45%) | 71.98–74.86 | 97.33% | 0.0194 |
| kirtis Ensemble | `41,642/42,793` (97.31%) | 97.15–97.46 | 1,151 | `2,739/3,619` (75.68%) | 74.26–77.05 | 97.60% | 0.0217 |
| kirtis Ensemble (kirtis-v1) | `41,656/42,793` (97.34%) | 97.19–97.49 | 1,137 | `2,745/3,619` (75.85%) | 74.43–77.22 | 97.59% | 0.0172 |

By genre (token accuracy with its 95% CI; tokens in the header):

| System | Poetry (9,180) | 95% CI | Prose (33,613) | 95% CI |
| --- | --- | --- | --- | --- |
| Lexicon-Only | 91.08 | 90.48–91.64 | 91.48 | 91.18–91.78 |
| LitLat-BERT ONNX | 90.21 | 89.58–90.80 | 91.21 | 90.90–91.51 |
| Banano-kirtis-v2 | 96.33 | 95.92–96.69 | 97.13 | 96.95–97.31 |
| kirtis-v1 (standalone) | 96.29 | 95.88–96.65 | 97.23 | 97.05–97.40 |
| kirtis Ensemble | 96.76 | 96.38–97.11 | 97.46 | 97.29–97.62 |
| kirtis Ensemble (kirtis-v1) | 96.91 | 96.53–97.24 | 97.46 | 97.29–97.63 |

By token class and lexicon stratum (accuracy %, count in the header):

| System | Regular words (42,733) | ALL-CAPS (5) | Unmarked (55) | Homographs (2,992) | Not in lexicon (4,056) |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 91.47 | 80.00 | 30.91 | 79.91 | 31.90 |
| LitLat-BERT ONNX | 91.08 | 0.00 | 34.55 | 81.95 | 69.13 |
| Banano-kirtis-v2 | 97.02 | 0.00 | 58.18 | 92.41 | 85.70 |
| kirtis-v1 (standalone) | 97.10 | 0.00 | 52.73 | 92.38 | 85.77 |
| kirtis Ensemble | 97.37 | 100.00 | 49.09 | 92.65 | 86.00 |
| kirtis Ensemble (kirtis-v1) | 97.41 | 100.00 | 45.45 | 92.91 | 86.34 |

Errors by kind:

| System | Wrong syllable | Wrong tone | Missing mark | Spurious mark | Other |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 2,594 | 1,045 | 5 | 38 | 0 |
| LitLat-BERT ONNX | 2,465 | 1,344 | 9 | 36 | 0 |
| Banano-kirtis-v2 | 871 | 366 | 41 | 23 | 0 |
| kirtis-v1 (standalone) | 855 | 367 | 24 | 26 | 0 |
| kirtis Ensemble | 757 | 346 | 20 | 28 | 0 |
| kirtis Ensemble (kirtis-v1) | 761 | 334 | 12 | 30 | 0 |

Paired comparison of every two systems on the same tokens (difference = first minus second; p-values are not adjusted for the number of comparisons):

| System | Versus | Only the first is right | Only the second is right | Difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| kirtis Ensemble (kirtis-v1) | Lexicon-Only | 2,871 | 326 | +5.95 | +5.67 to +6.20 | < 1e-300 |
| kirtis Ensemble (kirtis-v1) | LitLat-BERT ONNX | 3,210 | 493 | +6.35 | +6.03 to +6.63 | < 1e-300 |
| kirtis Ensemble (kirtis-v1) | Banano-kirtis-v2 | 348 | 184 | +0.38 | +0.27 to +0.48 | 1e-12 |
| kirtis Ensemble (kirtis-v1) | kirtis-v1 (standalone) | 199 | 64 | +0.32 | +0.24 to +0.39 | 3e-17 |
| kirtis Ensemble (kirtis-v1) | kirtis Ensemble | 171 | 157 | +0.03 | -0.05 to +0.11 | 0.473 |
| kirtis Ensemble | Lexicon-Only | 2,886 | 355 | +5.92 | +5.64 to +6.19 | < 1e-300 |
| kirtis Ensemble | LitLat-BERT ONNX | 3,197 | 494 | +6.32 | +6.01 to +6.61 | < 1e-300 |
| kirtis Ensemble | Banano-kirtis-v2 | 211 | 61 | +0.35 | +0.27 to +0.43 | 2e-20 |
| kirtis Ensemble | kirtis-v1 (standalone) | 275 | 154 | +0.28 | +0.18 to +0.38 | 5e-9 |
| kirtis-v1 (standalone) | Lexicon-Only | 2,864 | 454 | +5.63 | +5.35 to +5.89 | < 1e-300 |
| kirtis-v1 (standalone) | LitLat-BERT ONNX | 3,171 | 589 | +6.03 | +5.73 to +6.33 | < 1e-300 |
| kirtis-v1 (standalone) | Banano-kirtis-v2 | 222 | 193 | +0.07 | -0.03 to +0.16 | 0.169 |
| Banano-kirtis-v2 | Lexicon-Only | 2,900 | 519 | +5.56 | +5.30 to +5.83 | < 1e-300 |
| Banano-kirtis-v2 | LitLat-BERT ONNX | 3,127 | 574 | +5.97 | +5.65 to +6.27 | < 1e-300 |
| LitLat-BERT ONNX | Lexicon-Only | 2,418 | 2,590 | -0.40 | -0.75 to -0.05 | 0.016 |

Notes on this table:

- **Agreement overstated accuracy.** The default ensemble agrees with the automatic corpus layer on 99.58% of tokens (Suite 2) and is right on 97.31% here. The two sets differ in genre as well as in reference, so the 2.3 pp gap cannot be split between "harder text" and "the automatic reference shares the systems' mistakes".
- **The fine-tune did not carry over.** `kirtis-v1` alone beats Banano-kirtis-v2 by 1.60 pp of agreement in Suite 2 and by +0.07 pp here (95% CI −0.03 to +0.16, p = 0.169): not distinguishable. Banano's most frequent error here, `ỹra` for `yrà` (46 tokens), is absent from `kirtis-v1`'s frequent errors, but it loses about as much elsewhere: 222 tokens only it gets right, 193 only Banano. The two ensembles are not distinguishable either (+0.03 pp, −0.05 to +0.11).
- **Fusion helps by about a third of a point.** Each ensemble is ahead of its own backbone: +0.35 pp (+0.27 to +0.43) with Banano-kirtis-v2 and +0.32 pp (+0.24 to +0.39) with `kirtis-v1`.
- **Where the errors are.** About one sentence in four contains an error. Lexicon homographs (92.7–92.9%) and words absent from the lexicon (86.0–86.3%) are well below the average, and for the ensembles poetry is 0.5–0.7 pp below prose. The most frequent ensemble errors are `tiẽk` for `tíek` (15–16), `tõlo` for `tólo` (11), `visà` for `vìsa` (11), `paskuĩ` for `pãskui` (8), and the names of characters and places in single works (`Baltaragis`, `Strypeikienė`, `Paudruvė`).
- **The intervals are probably too narrow.** Wilson intervals treat tokens as independent and the bootstrap resamples sentences, but errors repeat within a work (the same name, the same author's vocabulary), and 50 authors is a small number of independent units.
- **Variants count as errors.** Where a word has two accepted stress patterns the book prints one, so a prediction of the other is scored wrong in the tables above. [A second score](#strict-and-variant-aware-scores) credits the variants a standard dictionary lists; this strict one stays the main score.
- **The 55 unmarked tokens** are foreign words, initials, letter names, and a few words the print leaves bare (`iš` in `iš tólo`, 9 times). Systems that mark them are scored wrong; this is 0.13% of tokens.
- **Comparison with published figures.** The LitLat model card reports its model at 89.9% token-exact, 92.1% right letter and 37.6% whole sentences on its own extraction of this book (2,969 sentences / 43.2k tokens); the same model scores 90.99%, 92.55% and 43.55% here, on a different sentence split and normalisation. The card reports the VDU kirčiuoklė + UDPipe pipeline at 95.8% on that extraction. That pipeline was not run here, and the extractions differ, so these tables do not rank `kirtis` against it.
- **Extraction check.** A second PDF text extractor (`pdftotext`) yields the identical accented form for 43,101 of the 43,302 stressed tokens on those pages; the other 201 are glyphs it drops.

#### Strict and variant-aware scores

The strict score above is the main one. This second score also counts a prediction as right when *Dabartinės lietuvių kalbos žodynas* (DŽ) or *Bendrinės lietuvių kalbos žodynas* (BŽ) lists it as a stress variant of the form the book prints, in the same case or tense (*audrà* and *áudra*, *šità* and *šìta*). The words, headwords, accent classes and sources are in [`benchmarks/data/accent_variants.json`](benchmarks/data/accent_variants.json), and one list is applied to every system. This is a run on the engine as of 2026-12-26 ([report](benchmarks/results/2026-12-26-gold-variants.json)), before later overrides and homograph rules, so its strict counts differ slightly from the 2026-12-03 tables above; the ensembles and Lexicon-Only are 10 to 17 tokens above the 2026-12-25 rerun, most likely from the homograph defaults added since (not traced token by token).

6,597 of the 42,793 tokens (4,737 spellings) are wrong under the strict score in at least one system. 931 of those spellings, holding 2,169 of the tokens (32.9%), were looked up; the rest get no credit. The last column estimates the credit if all had been looked up, from a random sample of the less frequent words. The list has 36 words with an accepted variant and 8 attested only in LKŽ.

| System | Strict (main) | 95% CI | Variant-aware | 95% CI | Credited | LKŽ only, not credited | Errors looked up | Whole sentences, strict → variant-aware | Estimated credit with full lookup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `39,139/42,793` (91.46%) | 91.19–91.72 | `39,169/42,793` (91.53%) | 91.26–91.79 | 30 | 47 | `939/3,654` | 1,662 → 1,673 (45.92% → 46.23%) | 84 (28–167) |
| LitLat-BERT ONNX | `38,939/42,793` (90.99%) | 90.72–91.26 | `39,042/42,793` (91.23%) | 90.96–91.50 | 103 | 47 | `1,397/3,854` | 1,576 → 1,600 (43.55% → 44.21%) | 371 (204–594) |
| Banano-kirtis-v2 | `41,492/42,793` (96.96%) | 96.79–97.12 | `41,522/42,793` (97.03%) | 96.86–97.19 | 30 | 19 | `513/1,301` | 2,652 → 2,672 (73.28% → 73.83%) | 111 (27–222) |
| kirtis-v1 (standalone) | `41,521/42,793` (97.03%) | 96.86–97.18 | `41,553/42,793` (97.10%) | 96.94–97.26 | 32 | 32 | `489/1,272` | 2,658 → 2,678 (73.45% → 74.00%) | 113 (29–224) |
| kirtis-v2 (standalone) | `41,555/42,793` (97.11%) | 96.94–97.26 | `41,589/42,793` (97.19%) | 97.03–97.34 | 34 | 33 | `487/1,238` | 2,672 → 2,693 (73.83% → 74.41%) | 115 (31–226) |
| kirtis-full (standalone) | `41,534/42,793` (97.06%) | 96.89–97.21 | `41,566/42,793` (97.13%) | 96.97–97.29 | 32 | 33 | `488/1,259` | 2,662 → 2,683 (73.56% → 74.14%) | 113 (29–224) |
| kirtis Ensemble | `41,669/42,793` (97.37%) | 97.22–97.52 | `41,701/42,793` (97.45%) | 97.29–97.59 | 32 | 25 | `410/1,124` | 2,759 → 2,779 (76.24% → 76.79%) | 113 (29–224) |
| kirtis Ensemble (kirtis-v1) | `41,695/42,793` (97.43%) | 97.28–97.58 | `41,729/42,793` (97.51%) | 97.36–97.66 | 34 | 30 | `413/1,098` | 2,776 → 2,797 (76.71% → 77.29%) | 115 (31–226) |
| kirtis Ensemble (kirtis-v2) | `41,714/42,793` (97.48%) | 97.33–97.62 | `41,752/42,793` (97.57%) | 97.42–97.71 | 38 | 31 | `419/1,079` | 2,787 → 2,810 (77.01% → 77.65%) | 119 (35–230) |
| kirtis Ensemble (kirtis-full) | `41,716/42,793` (97.48%) | 97.33–97.63 | `41,750/42,793` (97.56%) | 97.41–97.70 | 34 | 31 | `413/1,077` | 2,790 → 2,813 (77.09% → 77.73%) | 115 (31–226) |

Paired comparisons under both scores for 19 of the 45 pairs; the rest are in the report (difference = first minus second; p-values are not adjusted for the number of comparisons):

| System | Versus | Strict: difference (pp) | 95% CI (pp) | McNemar p | Variant-aware: difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kirtis Ensemble (kirtis-full) | kirtis-full (standalone) | +0.42 | +0.35 to +0.51 | 2e-27 | +0.43 | +0.36 to +0.51 | 4e-28 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble | +0.11 | +0.03 to +0.20 | 0.014 | +0.12 | +0.03 to +0.20 | 0.010 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble (kirtis-v1) | +0.05 | -0.02 to +0.13 | 0.190 | +0.05 | -0.02 to +0.13 | 0.190 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble (kirtis-v2) | +0.01 | -0.07 to +0.08 | 0.949 | -0.01 | -0.08 to +0.07 | 0.948 |
| kirtis Ensemble (kirtis-v2) | kirtis-v2 (standalone) | +0.37 | +0.29 to +0.46 | 5e-19 | +0.38 | +0.29 to +0.47 | 3e-20 |
| kirtis Ensemble (kirtis-v2) | kirtis Ensemble | +0.10 | +0.02 to +0.19 | 0.022 | +0.12 | +0.04 to +0.20 | 0.009 |
| kirtis Ensemble (kirtis-v2) | kirtis Ensemble (kirtis-v1) | +0.04 | -0.03 to +0.11 | 0.211 | +0.05 | -0.01 to +0.12 | 0.122 |
| kirtis Ensemble (kirtis-v1) | kirtis-v1 (standalone) | +0.41 | +0.33 to +0.49 | 7e-25 | +0.41 | +0.33 to +0.49 | 2e-25 |
| kirtis Ensemble (kirtis-v1) | kirtis Ensemble | +0.06 | -0.02 to +0.14 | 0.154 | +0.07 | -0.02 to +0.14 | 0.124 |
| kirtis Ensemble | Lexicon-Only | +5.91 | +5.64 to +6.18 | < 1e-300 | +5.92 | +5.66 to +6.18 | < 1e-300 |
| kirtis Ensemble | LitLat-BERT ONNX | +6.38 | +6.07 to +6.67 | < 1e-300 | +6.21 | +5.91 to +6.50 | < 1e-300 |
| kirtis Ensemble | Banano-kirtis-v2 | +0.41 | +0.33 to +0.49 | 7e-26 | +0.42 | +0.34 to +0.50 | 2e-26 |
| kirtis-full (standalone) | Banano-kirtis-v2 | +0.10 | -0.00 to +0.19 | 0.058 | +0.10 | +0.00 to +0.20 | 0.047 |
| kirtis-full (standalone) | kirtis-v1 (standalone) | +0.03 | -0.04 to +0.11 | 0.469 | +0.03 | -0.04 to +0.11 | 0.469 |
| kirtis-full (standalone) | kirtis-v2 (standalone) | -0.05 | -0.12 to +0.02 | 0.223 | -0.05 | -0.13 to +0.02 | 0.178 |
| kirtis-v2 (standalone) | Banano-kirtis-v2 | +0.15 | +0.04 to +0.24 | 0.003 | +0.16 | +0.06 to +0.25 | 0.002 |
| kirtis-v2 (standalone) | kirtis-v1 (standalone) | +0.08 | +0.01 to +0.15 | 0.032 | +0.08 | +0.01 to +0.15 | 0.023 |
| kirtis-v1 (standalone) | Banano-kirtis-v2 | +0.07 | -0.03 to +0.16 | 0.169 | +0.07 | -0.02 to +0.17 | 0.141 |
| LitLat-BERT ONNX | Lexicon-Only | -0.47 | -0.82 to -0.11 | 0.005 | -0.30 | -0.65 to +0.05 | 0.073 |

- **The list was written after the errors were known.** It can only raise a score, so this is not a clean test result. To avoid favouring a system, the words come from the tokens that any of the ten systems gets wrong, pooled over all of them.
- **Not every pooled word was looked up.** The dictionaries are under copyright and were read one word at a time, not downloaded. All 324 lemmas with at least four pooled tokens were looked up, plus a random sample of 120 of the other 3,341. Words outside these two groups get no credit, so the variant-aware counts are too low. The last column of the first table estimates the full credit from the sample. It rests on 2 to 10 credited tokens per system, so treat it as an order of magnitude. It leaves out 937 pooled tokens (mostly names and diminutives) for which the word list used here has no lemma.
- **The coverage differs by system.** The four-token rule covers frequent words, which make up a larger part of some systems' errors than of others (column "Errors looked up"). Small differences between systems under this score should not be read as real.
- **LKŽ-only forms get no credit.** *Lietuvių kalbos žodynas* records historical and dialect usage. For the 40 most frequent pooled lemmas without an accepted variant it was checked too; eight have one there (*tolỹs* beside *tõlis*, *spindùlis* beside *spindulỹs*), counted in their own column.
- **When in doubt, no credit.** If the book's form could also be another case or another word whose stress is fixed, the variant is not credited: *rim̃tas* for *rìmtas* stays an error, because *rìmtas* is also a feminine accusative plural. The inflected forms were derived from the headwords and accent classes and have not been checked by a second reader.
- **The dictionaries have limits of their own.** BŽ is unfinished and lacks many words. DŽ was read in its 8th edition (2021), while the book follows the 7th (2012).
- **What changes.** Nine of the ten systems gain 30 to 38 tokens (0.07 to 0.09 points) and LitLat-BERT ONNX gains 103 (0.24 points). Two of the 45 comparisons cross the 5% line. LitLat-BERT ONNX against Lexicon-Only goes from −0.47 pp (p = 0.005) to −0.30 pp (p = 0.073). `kirtis-full` against Banano-kirtis-v2, both standalone, stays at +0.10 pp and goes from p = 0.058 to p = 0.047, which is not evidence of a difference with 45 unadjusted comparisons. No other comparison does.

### Suite 7: agreement with LIEPA synthesizer stress

The reference is the stress layer of [`meldynamics/liepa-tts`](https://huggingface.co/datasets/meldynamics/liepa-tts): the prompts read for the LIEPA speech-synthesis voices, with stress reconstructed by the LIEPA synthesizer's own text processor and corrected by listening on a subset.

- **Agreement with a second tool, not accuracy.** The marks were not verified by hand. The tool is a different one from the VDU service behind Suite 2, so this is a second, separate automatic reference.
- **Only marked words are scored.** A word the reference leaves bare carries no information there, so it is skipped; "whole sentences" in the table means phrases whose marked words all agree.
- **Short prompts.** About five words each, often fragments without punctuation, so every system has less context than in running text.
- **Not independent of the lexicon.** The SQLite lexicon includes [`svogunas/g2p-lt-lexicon`](https://github.com/svogunas/g2p-lt-lexicon), which is built on LIEPA-3 pronunciation resources, and the word-level training data for `kirtis-v2` and `kirtis-full` takes its stress from that lexicon.
- **Not tuned on.** No fusion constant, rule or model was changed after this set was first scored.

5,118 unique phrases of [`meldynamics/liepa-tts`](https://huggingface.co/datasets/meldynamics/liepa-tts) (CC BY 4.0) holding 27,188 words, of which the reference marks 21,187; only those are scored. 20,180 recordings by four speakers reduce to 5,302 phrases; 174 with fewer than three words and 10 without any mark are left out. Strata of the scored words: 1,285 lexicon homographs, 1,269 absent from the lexicon.

Overlap with the training corpus: 1 of the 1,953 phrases long enough to check share a 6-word sequence with rows below 100,000 of `meldynamics/lt-stressed-corpus`, and 0 more with the rows from 100,000 on.

| System | Token agreement | 95% CI | Errors | Whole sentences | 95% CI | Right letter, any mark | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `19,835/21,187` (93.62%) | 93.28–93.94 | 1,352 | `3,951/5,118` (77.20%) | 76.03–78.33 | 94.74% | 0.0568 |
| LitLat-BERT ONNX | `18,335/21,187` (86.54%) | 86.07–86.99 | 2,852 | `2,872/5,118` (56.12%) | 54.75–57.47 | 89.10% | 0.0672 |
| Banano-kirtis-v2 | `20,157/21,187` (95.14%) | 94.84–95.42 | 1,030 | `4,218/5,118` (82.42%) | 81.35–83.43 | 95.60% | 0.0431 |
| kirtis-v1 (standalone) | `20,296/21,187` (95.79%) | 95.52–96.06 | 891 | `4,340/5,118` (84.80%) | 83.79–85.76 | 96.27% | 0.0325 |
| kirtis-v2 (standalone) | `20,316/21,187` (95.89%) | 95.61–96.15 | 871 | `4,353/5,118` (85.05%) | 84.05–86.00 | 96.36% | 0.0301 |
| kirtis-full (standalone) | `20,333/21,187` (95.97%) | 95.70–96.23 | 854 | `4,367/5,118` (85.33%) | 84.33–86.27 | 96.43% | 0.0303 |
| kirtis Ensemble | `20,457/21,187` (96.55%) | 96.30–96.79 | 730 | `4,453/5,118` (87.01%) | 86.06–87.90 | 97.03% | 0.0244 |
| kirtis Ensemble (kirtis-v1) | `20,492/21,187` (96.72%) | 96.47–96.95 | 695 | `4,485/5,118` (87.63%) | 86.70–88.51 | 97.12% | 0.0198 |
| kirtis Ensemble (kirtis-v2) | `20,511/21,187` (96.81%) | 96.56–97.04 | 676 | `4,500/5,118` (87.92%) | 87.00–88.79 | 97.21% | 0.0180 |
| kirtis Ensemble (kirtis-full) | `20,524/21,187` (96.87%) | 96.63–97.10 | 663 | `4,507/5,118` (88.06%) | 87.14–88.92 | 97.27% | 0.0188 |

By lexicon stratum (agreement %, scored words in the header):

| System | Homographs (1,285) | Not in lexicon (1,269) |
| --- | --- | --- |
| Lexicon-Only | 88.56 | 21.51 |
| LitLat-BERT ONNX | 81.09 | 60.28 |
| Banano-kirtis-v2 | 85.29 | 80.69 |
| kirtis-v1 (standalone) | 84.98 | 81.25 |
| kirtis-v2 (standalone) | 85.06 | 81.72 |
| kirtis-full (standalone) | 84.75 | 82.19 |
| kirtis Ensemble | 85.53 | 80.69 |
| kirtis Ensemble (kirtis-v1) | 85.45 | 81.56 |
| kirtis Ensemble (kirtis-v2) | 85.29 | 82.51 |
| kirtis Ensemble (kirtis-full) | 85.37 | 83.06 |

Disagreements by kind:

| System | Wrong syllable | Wrong tone | Missing mark | Spurious mark | Other |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only | 917 | 370 | 65 | 0 | 0 |
| LitLat-BERT ONNX | 1,898 | 918 | 36 | 0 | 0 |
| Banano-kirtis-v2 | 583 | 198 | 249 | 0 | 0 |
| kirtis-v1 (standalone) | 465 | 194 | 232 | 0 | 0 |
| kirtis-v2 (standalone) | 466 | 191 | 214 | 0 | 0 |
| kirtis-full (standalone) | 456 | 186 | 212 | 0 | 0 |
| kirtis Ensemble | 411 | 188 | 131 | 0 | 0 |
| kirtis Ensemble (kirtis-v1) | 397 | 170 | 128 | 0 | 0 |
| kirtis Ensemble (kirtis-v2) | 392 | 173 | 111 | 0 | 0 |
| kirtis Ensemble (kirtis-full) | 382 | 171 | 110 | 0 | 0 |

Paired comparison on the same words for 18 of the 45 pairs of systems; the rest are in the report (difference = first minus second; p-values are not adjusted for the number of comparisons):

| System | Versus | Only the first agrees | Only the second agrees | Difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| kirtis Ensemble (kirtis-full) | kirtis-full (standalone) | 207 | 16 | +0.90 | +0.76 to +1.06 | 2e-43 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble | 112 | 45 | +0.32 | +0.20 to +0.43 | 9e-8 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble (kirtis-v1) | 66 | 34 | +0.15 | +0.06 to +0.25 | 0.002 |
| kirtis Ensemble (kirtis-full) | kirtis Ensemble (kirtis-v2) | 45 | 32 | +0.06 | -0.02 to +0.14 | 0.171 |
| kirtis Ensemble (kirtis-v2) | kirtis-v2 (standalone) | 225 | 30 | +0.92 | +0.77 to +1.09 | 4e-38 |
| kirtis Ensemble (kirtis-v2) | kirtis Ensemble | 96 | 42 | +0.26 | +0.14 to +0.36 | 5e-6 |
| kirtis Ensemble (kirtis-v2) | kirtis Ensemble (kirtis-v1) | 47 | 28 | +0.09 | +0.01 to +0.17 | 0.037 |
| kirtis Ensemble (kirtis-v1) | kirtis-v1 (standalone) | 215 | 19 | +0.93 | +0.77 to +1.09 | 3e-43 |
| kirtis Ensemble (kirtis-v1) | kirtis Ensemble | 81 | 46 | +0.17 | +0.07 to +0.27 | 0.002 |
| kirtis Ensemble | Lexicon-Only | 892 | 270 | +2.94 | +2.60 to +3.24 | 5e-78 |
| kirtis Ensemble | LitLat-BERT ONNX | 2,389 | 267 | +10.02 | +9.55 to +10.52 | < 1e-300 |
| kirtis Ensemble | Banano-kirtis-v2 | 315 | 15 | +1.42 | +1.24 to +1.60 | 3e-74 |
| kirtis-full (standalone) | Banano-kirtis-v2 | 232 | 56 | +0.83 | +0.66 to +0.99 | 1e-26 |
| kirtis-full (standalone) | kirtis-v1 (standalone) | 78 | 41 | +0.17 | +0.07 to +0.29 | 0.001 |
| kirtis-full (standalone) | kirtis-v2 (standalone) | 67 | 50 | +0.08 | -0.03 to +0.19 | 0.139 |
| kirtis-v2 (standalone) | Banano-kirtis-v2 | 220 | 61 | +0.75 | +0.60 to +0.90 | 3e-22 |
| kirtis-v2 (standalone) | kirtis-v1 (standalone) | 53 | 33 | +0.09 | +0.01 to +0.18 | 0.040 |
| kirtis-v1 (standalone) | Banano-kirtis-v2 | 192 | 53 | +0.66 | +0.51 to +0.80 | 1e-19 |

Notes on this table:

- **Same ordering as Suite 3, larger gaps.** Each ensemble is ahead of its own backbone by about 0.9 pp (+0.90 to +0.93; +1.42 for the default ensemble over Banano-kirtis-v2), against about a third of a point on Suite 3.
- **`yra` again.** Banano-kirtis-v2 writes `ỹra` where the reference has `yrà` 122 times and leaves it bare 7 more: 129 of its 1,030 disagreements, or 0.61 pp. None of the fine-tuned models or ensembles has `yra` among its 25 most frequent disagreements, so that one word is enough to account for most of the fine-tunes' +0.66 to +0.83 pp over Banano-kirtis-v2.
- **Letter names.** The prompts spell letters out (`ã`, `ẽ`, `èm`, `èr`), and the standalone models leave most of them bare: 212–249 missing marks, against 110–131 for the ensembles. For the default ensemble the most frequent disagreements are `e` for `ẽ` (26), `em` for `èm` (14), `tiẽk` for `tíek` (13), `u` for `ù` (9) and `gė` for `gė̃` (8).
- **Homographs.** On the 1,285 lexicon homographs every other system agrees less often (81.1–85.5%) than the lexicon alone (88.56%). The reference tool and the lexicon share a source (see above), and the prompts give little context to choose by.
- **The models differ by little.** Between the three fine-tuned backbones the largest difference is +0.17 pp (`kirtis-full` over `kirtis-v1`, standalone); see [the full-data section](#kirtis-full-fine-tuning-on-all-the-data).
- **The intervals are probably too narrow**, for the same reason as in Suite 3: the prompts repeat vocabulary, and the bootstrap treats phrases as independent.

### `kirtis-v2`: adding isolated-word training data

[`Algimantas/kirtis-v2`](https://huggingface.co/Algimantas/kirtis-v2) repeats the `kirtis-v1` fine-tune with 12,000 extra examples of isolated words (143,684 word forms from [`Algimantas/kirtis-word-stress`](https://huggingface.co/datasets/Algimantas/kirtis-word-stress)) and chooses its checkpoint on the mean of sentence-dev accuracy and accuracy on a word dev set (lemmas held out of the word list). Both models were run on the same tokens in one pass ([report](benchmarks/results/2026-12-03-v1-v2-suites-2-3.json)); the difference column is `kirtis-v2` minus `kirtis-v1`.

| Measurement | `kirtis-v1` | `kirtis-v2` | Only v2 right / only v1 right | Difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| Suite 2 agreement, standalone | `79,909/80,222` (99.61%) | `79,909/80,222` (99.61%) | 19 / 19 | +0.00 | −0.02 to +0.02 | 1.000 |
| Suite 2 agreement, in the ensemble | `79,949/80,222` (99.66%) | `79,947/80,222` (99.66%) | 21 / 23 | −0.00 | −0.02 to +0.02 | 0.880 |
| Suite 3 accuracy, standalone | `41,521/42,793` (97.03%) | `41,555/42,793` (97.11%) | 136 / 102 | +0.08 | +0.01 to +0.15 | 0.032 |
| Suite 3 accuracy, in the ensemble | `41,656/42,793` (97.34%) | `41,679/42,793` (97.40%) | 117 / 94 | +0.05 | −0.02 to +0.12 | 0.130 |

- **No change on the corpus suite.** The two models disagree with the reference on the same number of tokens.
- **A small gain on hand-stressed text, standalone only.** 34 fewer errors out of 1,272; the p-value is not adjusted for the number of comparisons, and inside the ensemble the gain is not distinguishable from zero.
- **Where it moved.** On Suite 3 tokens absent from the lexicon, standalone accuracy is 86.42% for `kirtis-v2` against 85.77% for `kirtis-v1`; on lexicon homographs it is 92.05% against 92.38%. Isolated words cannot teach a choice that depends on context.
- **Word dev set.** Accuracy on words of lemmas held out of the word list rose from 90.18% (Banano-kirtis-v2) to 92.16% (`4,419/4,795`). These are not unseen words: 22.5% of the forms also occur in the training sentences (`training/word_dev_overlap.py`). On the 3,720 scored forms that do not, accuracy is 88.06% for Banano-kirtis-v2, 87.47% for `kirtis-v1` and 90.43% for `kirtis-v2`; on the 1,080 that do, 97.04%, 97.50% and 97.69%.
- **Not all the data.** This run used 35,986 of the 95,294 unique sentences below row 98,000 and 143,684 of the 306,197 labelled word forms.
- The curated suites give the same counts for both models ([report](benchmarks/results/2026-12-25-curated.json)).

### `kirtis-full`: fine-tuning on all the data

`kirtis-v2` used about a third of the sentences and half of the labelled word forms. `kirtis-full` repeats its recipe with all of them: 95,262 sentence examples (against 35,986) and all 306,197 word forms (against 143,684), with the same base model, seed and checkpoint rule. It is a local checkpoint and is not published. The three models were run on the same tokens in one pass ([report](benchmarks/results/2026-12-04-suites-2-3-7.json)); the difference column is `kirtis-full` minus the other model.

| Measurement | Compared with | `kirtis-full` | The other model | Only full right / only the other right | Difference (pp) | 95% CI (pp) | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Suite 2 agreement, standalone | `kirtis-v2` | `79,918/80,222` | `79,909/80,222` | 32 / 23 | +0.01 | −0.01 to +0.03 | 0.281 |
| Suite 2 agreement, standalone | `kirtis-v1` | `79,918/80,222` | `79,909/80,222` | 33 / 24 | +0.01 | −0.01 to +0.03 | 0.289 |
| Suite 2 agreement, in the ensemble | `kirtis-v2` | `79,934/80,222` | `79,947/80,222` | 23 / 36 | −0.02 | −0.04 to +0.00 | 0.117 |
| Suite 2 agreement, in the ensemble | `kirtis-v1` | `79,934/80,222` | `79,949/80,222` | 27 / 42 | −0.02 | −0.04 to +0.00 | 0.091 |
| Suite 3 accuracy, standalone | `kirtis-v2` | `41,534/42,793` | `41,555/42,793` | 124 / 145 | −0.05 | −0.12 to +0.02 | 0.223 |
| Suite 3 accuracy, standalone | `kirtis-v1` | `41,534/42,793` | `41,521/42,793` | 144 / 131 | +0.03 | −0.04 to +0.11 | 0.469 |
| Suite 3 accuracy, in the ensemble | `kirtis-v2` | `41,680/42,793` | `41,679/42,793` | 125 / 124 | +0.00 | −0.07 to +0.08 | 1.000 |
| Suite 3 accuracy, in the ensemble | `kirtis-v1` | `41,680/42,793` | `41,656/42,793` | 132 / 108 | +0.06 | −0.01 to +0.14 | 0.137 |
| Suite 7 agreement, standalone | `kirtis-v2` | `20,333/21,187` | `20,316/21,187` | 67 / 50 | +0.08 | −0.03 to +0.19 | 0.139 |
| Suite 7 agreement, standalone | `kirtis-v1` | `20,333/21,187` | `20,296/21,187` | 78 / 41 | +0.17 | +0.07 to +0.29 | 0.001 |
| Suite 7 agreement, in the ensemble | `kirtis-v2` | `20,524/21,187` | `20,511/21,187` | 45 / 32 | +0.06 | −0.02 to +0.14 | 0.171 |
| Suite 7 agreement, in the ensemble | `kirtis-v1` | `20,524/21,187` | `20,492/21,187` | 66 / 34 | +0.15 | +0.06 to +0.25 | 0.002 |

- **Not distinguishable from `kirtis-v2`.** All six intervals against `kirtis-v2` contain zero and the signs are mixed: 21 more errors on Suite 3 standalone, 17 fewer on Suite 7 standalone.
- **Ahead of `kirtis-v1` on Suite 7 only.** +0.17 pp standalone (37 fewer disagreements out of 891) and +0.15 pp in the ensemble. Both p-values stay below 0.05 after a Bonferroni correction for the 12 comparisons in this table. `kirtis-v2` is ahead of `kirtis-v1` there by about half as much (+0.09 pp, 95% CI +0.01 to +0.18, p = 0.040 unadjusted).
- **No gain on hand-stressed text.** On Suite 3, the only accuracy measurement, `kirtis-full` standalone is between the other two (1,259 errors against 1,272 for `kirtis-v1` and 1,238 for `kirtis-v2`). Its accuracy on tokens absent from the lexicon is 85.92% (85.77% for `kirtis-v1`, 86.42% for `kirtis-v2`) and on lexicon homographs 91.91% (92.38%, 92.05%).
- **Development sets.** At the saved checkpoint `kirtis-full` scores `17,194/17,220` (99.85%) on the sentence dev set and `4,432/4,795` (92.43%) on the word dev set, against `17,183/17,220` (99.79%) and `4,419/4,795` (92.16%) for `kirtis-v2`: 11 and 13 tokens, with no paired test run on them.
- **The run is incomplete.** Training stopped at step 5,600 of 7,550 when the disk filled during a save. The checkpoint measured here is the one saved at step 4,800, 64% of the planned schedule, with the learning rate still above its final value. One seed, one run.
- **What this shows.** About 2.6 times the sentences and 2.1 times the word forms did not produce a measurable gain over `kirtis-v2` on these three suites. It does not show what a completed run would do.

### Rerun with the override layer and the newer homograph rules

The tables for Suites 2, 3 and 7 above date from 2026-12-03 and 2026-12-04. Since then the engine gained the [reviewed override layer](src/kirtis/data/overrides.json) (36 entries, 399 forms), five homograph rules (*vienos*, *valdžios*, *naudos*, *tikras*, *baltų*) and corrected tones in two older rules (*gálvos*, *váišių*). The three suites were rerun on 2026-12-25 on the same tokens with the same four backbones ([report](benchmarks/results/2026-12-25-suites-2-3-7.json)). The earlier tables are left as they were; this section gives the difference.

| Suite | System | 2026-12-04 | 2026-12-25 | Change | 95% CI now | Whole sentences, before → now |
| --- | --- | --- | --- | --- | --- | --- |
| 2 (agreement) | Lexicon-Only | `78,058/80,222` (97.30%) | `78,057/80,222` (97.30%) | −1 | 97.19–97.41 | 5,406 → 5,406 (0) |
| 2 (agreement) | kirtis Ensemble | `79,882/80,222` (99.58%) | `79,895/80,222` (99.59%) | +13 | 99.55–99.63 | 6,814 → 6,825 (+11) |
| 2 (agreement) | kirtis Ensemble (kirtis-v1) | `79,949/80,222` (99.66%) | `79,941/80,222` (99.65%) | −8 | 99.61–99.69 | 6,872 → 6,864 (−8) |
| 2 (agreement) | kirtis Ensemble (kirtis-v2) | `79,947/80,222` (99.66%) | `79,938/80,222` (99.65%) | −9 | 99.60–99.68 | 6,869 → 6,860 (−9) |
| 2 (agreement) | kirtis Ensemble (kirtis-full) | `79,934/80,222` (99.64%) | `79,925/80,222` (99.63%) | −9 | 99.59–99.67 | 6,859 → 6,850 (−9) |
| 3 (accuracy) | Lexicon-Only | `39,111/42,793` (91.40%) | `39,122/42,793` (91.42%) | +11 | 91.15–91.68 | 1,649 → 1,652 (+3) |
| 3 (accuracy) | kirtis Ensemble | `41,642/42,793` (97.31%) | `41,659/42,793` (97.35%) | +17 | 97.19–97.50 | 2,739 → 2,750 (+11) |
| 3 (accuracy) | kirtis Ensemble (kirtis-v1) | `41,656/42,793` (97.34%) | `41,678/42,793` (97.39%) | +22 | 97.24–97.54 | 2,745 → 2,761 (+16) |
| 3 (accuracy) | kirtis Ensemble (kirtis-v2) | `41,679/42,793` (97.40%) | `41,697/42,793` (97.44%) | +18 | 97.28–97.58 | 2,759 → 2,774 (+15) |
| 3 (accuracy) | kirtis Ensemble (kirtis-full) | `41,680/42,793` (97.40%) | `41,699/42,793` (97.44%) | +19 | 97.29–97.59 | 2,759 → 2,774 (+15) |
| 7 (agreement) | Lexicon-Only | `19,835/21,187` (93.62%) | `19,841/21,187` (93.65%) | +6 | 93.31–93.97 | 3,951 → 3,955 (+4) |
| 7 (agreement) | kirtis Ensemble | `20,457/21,187` (96.55%) | `20,465/21,187` (96.59%) | +8 | 96.34–96.83 | 4,453 → 4,460 (+7) |
| 7 (agreement) | kirtis Ensemble (kirtis-v1) | `20,492/21,187` (96.72%) | `20,499/21,187` (96.75%) | +7 | 96.51–96.98 | 4,485 → 4,491 (+6) |
| 7 (agreement) | kirtis Ensemble (kirtis-v2) | `20,511/21,187` (96.81%) | `20,518/21,187` (96.84%) | +7 | 96.60–97.07 | 4,500 → 4,505 (+5) |
| 7 (agreement) | kirtis Ensemble (kirtis-full) | `20,524/21,187` (96.87%) | `20,529/21,187` (96.89%) | +5 | 96.65–97.12 | 4,507 → 4,511 (+4) |

The five single-model rows (LitLat-BERT, Banano-kirtis-v2 and the three fine-tuned models standalone) have the same token and sentence counts in both runs on all three suites, as they should: none of the changes touches them.

To see which change moved which tokens, the default and `kirtis-v2` ensembles were replayed with the override layer turned off, and then also with the homograph rules as they were on 2026-12-04. That last configuration reproduces the 2026-12-04 counts exactly. "Gained" is a token that became right (or came to agree); "lost" is the reverse.

| Suite | Ensemble | Homograph rules: gained / lost | Override layer: gained / lost | Net |
| --- | --- | --- | --- | --- |
| 2 (agreement) | kirtis Ensemble | 0 / 3 | 17 / 1 | +13 |
| 2 (agreement) | kirtis Ensemble (kirtis-v2) | 0 / 8 | 0 / 1 | −9 |
| 3 (accuracy) | kirtis Ensemble | 3 / 1 | 16 / 1 | +17 |
| 3 (accuracy) | kirtis Ensemble (kirtis-v2) | 3 / 1 | 16 / 0 | +18 |
| 7 (agreement) | kirtis Ensemble | 0 / 0 | 8 / 0 | +8 |
| 7 (agreement) | kirtis Ensemble (kirtis-v2) | 0 / 1 | 8 / 0 | +7 |

- **Every change is inside the intervals.** Each earlier figure lies within the new 95% interval of its row. The largest change is +22 tokens of 42,793 (0.05 pp) on Suite 3, where the intervals are about 0.3 pp wide. The totals do not show an accuracy gain; the list of tokens that moved is the result.
- **The Suite 2 losses are disagreements with a reference that looks wrong.** Of the 8 tokens the `kirtis-v2` ensemble lost to the homograph rules, 7 are *tam tikras* before a feminine accusative plural noun (*ribas*, *lėšas*, *lengvatas*, *direktyvas*, *institucijas*, *galimybes*, *struktūras*): the rule writes `tikràs`, the automatic reference has the masculine nominative `tìkras`. The eighth is *iš vienos pusės*, where the rule writes the genitive `vienõs` and the reference has the nominative plural `víenos`. The one token lost to the override layer is `džiaũkis`, where the reference has `džiáukis`. These were judged by reading each phrase, not by a second annotator. The default ensemble loses 3 tokens to the rules (2 *tikras*, 1 *vienos*).
- **The default ensemble's Suite 2 gain is one word.** All 17 tokens are `rùdenį` and `rùdeniui` (*ruduo*, 3b), which the default ensemble used to stress `rudẽnį`. The `kirtis-v2` ensemble already had them.
- **Suite 3.** The override layer accounts for 16 tokens in each ensemble: forms of *klierikas*, *nepaisyti* and nouns in *-ulys* (*virpulys*, *šviesulys*; *graudulys* with `kirtis-v2`), plus `rùdenį` in the default ensemble and `minčių̃` (5 tokens) with `kirtis-v2`. The default ensemble loses `snáudulį`: the book prints the 3a variant and the override uses 3b. The rules account for `gálvos` and `váišių` (the two corrected tones) and one *vienos* token each way.
- **Suite 7.** The 8 override tokens are forms of *sūris*, *ruduo*, *sovietai*, *nepaisyti*, *viešnagė*, *mintis* and *nuobodulys*. The one token lost to the rules (`kirtis-v2` ensemble) is *tam tikras pareigas*, the same case as in Suite 2. `Tróškulį` still disagrees: LIEPA has the 3b variant `Trõškulį`.
- **These words were chosen because the engine got them wrong.** The gains show that the layer and the rules apply in running text and break little around them: on Suite 3 the default ensemble loses 2 tokens (one of them an accepted variant) and the `kirtis-v2` ensemble 1. They say nothing about words that are not in the file.
- **Suite 3 is no longer untouched.** The override entries came from user reports, from a script that looks for inconsistent paradigms in the lexicon and from sampling noun endings; none was selected from this suite's errors. The homograph rules were contributed separately with their own example sentences. But both were added after the suite was first scored, and its most frequent errors are printed above. The 2026-12-03 table is the measurement made before any change.
- **Only two ensembles were replayed.** The ensembles with `kirtis-v1` and `kirtis-full` were not taken apart step by step; their totals move by similar amounts to those of `kirtis-v2`.

### Suites 1, 4, 5, 6: curated regression suites

Suite 1 is 204 tokens in 15 adversarial sentences with 13 minimal pairs; Suite 5 is 64 morphological contrast pairs (35 of them `hg_*` stress homographs) plus 50 complex tokens; Suite 4 checks invariants (idempotency, spelling preservation, legality, quote-wrapping, stray `U+0307`); Suite 6 is a 61-token hard subset plus watchlist checks. The samples are small, so the intervals are wide. These suites were rerun on 2026-12-25, after the override layer and the latest homograph rules were merged.

| System | Suite 1 tokens | 95% CI | Suite 1 sentences | Suite 1 pairs | Suite 5 pairs | 95% CI | Suite 5 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `189/204` | 88.2–95.5 | `7/15` | `0/13` | `4/64` | 2.5–15.0 | `49/50` |
| LitLat-BERT ONNX | `192/204` | 90.0–96.6 | `6/15` | `11/13` | `38/64` | 47.1–70.5 | `47/50` |
| Banano-kirtis-v2 | `203/204` | 97.3–99.9 | `14/15` | `11/13` | `54/64` | 73.6–91.3 | `49/50` |
| kirtis-v1 (standalone) | `201/204` | 95.8–99.5 | `13/15` | `11/13` | `54/64` | 73.6–91.3 | `49/50` |
| kirtis-v2 (standalone) | `201/204` | 95.8–99.5 | `13/15` | `11/13` | `54/64` | 73.6–91.3 | `49/50` |
| kirtis Ensemble | `204/204` | 98.2–100.0 | `15/15` | `13/13` | `61/64` | 87.1–98.4 | `49/50` |
| kirtis Ensemble (kirtis-v1) | `203/204` | 97.3–99.9 | `14/15` | `13/13` | `61/64` | 87.1–98.4 | `49/50` |
| kirtis Ensemble (kirtis-v2) | `203/204` | 97.3–99.9 | `14/15` | `13/13` | `61/64` | 87.1–98.4 | `49/50` |

- **kirtis Ensemble** — Suite 4 invariants: all pass; Suite 6 hard tokens `59/61` (95% CI 88.8–99.1), watchlist checks: pass; misses: `iškelta` → `iškeltà`, `šventajai` → `šveñtajai`

- **kirtis Ensemble (kirtis-v1)** — Suite 4 invariants: all pass; Suite 6 hard tokens `59/61` (95% CI 88.8–99.1), watchlist checks: pass; misses: `iškelta` → `iškeltà`, `šventajai` → `šveñtajai`

- **kirtis Ensemble (kirtis-v2)** — Suite 4 invariants: all pass; Suite 6 hard tokens `59/61` (95% CI 88.8–99.1), watchlist checks: pass; misses: `iškelta` → `iškeltà`, `šventajai` → `šveñtajai`

- **Suite 5 misses.** All three ensembles fail the same three pairs: `hg_mes`, `hg_jo` and `hg_seniai`. In each, the first sentence is right and the second gets the first sentence's reading: the tagger is certain of the common part of speech there (*mes* as a pronoun in *Jis tikrai mes rūkyti*). `hg_kelių` and `hg_keliais` failed until the [context step](#architecture) was added (59 of 64 before, [report](benchmarks/results/2026-12-25-curated.json)). Its cues were written with those two sentences known, so the two extra pairs are not evidence that it generalises.
- **Against the 2026-12-03 run.** That run scored Suite 5 on its first 29 pairs (ensembles `29/29`; Banano and the fine-tuned models alone `28/29`); the other 35 pairs were added later, so the two Suite 5 columns are not comparable. Suite 1 pairs for the single models went from 10 to 11 of 13 after an expected tone in the suite was corrected (*gálvos*). Suite 6 for the ensemble with `kirtis-v1` went from 58 to 59 of 61: *minčių̃* now comes from the override layer.

### Words outside the lexicon in lexicon-only mode

Without the neural models, a word that is not in the lexicon used to get its stress from a fixed guess (the second-to-last syllable). It now takes it from the longest known ending. The rules are learned from the 321,904 lexicon words with a single stress and stored in the lexicon file (`source: "ending_rule"`). The ensemble does not use them. Report: [`2026-12-31-ending-rules.json`](benchmarks/results/2026-12-31-ending-rules.json).

Lexicon words held out of learning the rules ([`training/eval_ending_rules.py`](training/eval_ending_rules.py)), stress position and accent both right:

| Held out by | Words | Guess | Ending rules | 95% CI |
| --- | --- | --- | --- | --- |
| Lemma | 31,070 | `7,810` (25.14%) | `23,539` (75.76%) | 75.28–76.23 |
| First five letters | 33,313 | `8,007` (24.04%) | `24,718` (74.2%) | 73.73–74.67 |

Lexicon-only mode on running text, same lexicon without and with the rules:

| Suite | Tokens, guess | Tokens, ending rules | 95% CI | Gained / lost | Words outside the lexicon | Whole sentences |
| --- | --- | --- | --- | --- | --- | --- |
| 3 (accuracy) | `39,152/42,793` (91.49%) | `40,689/42,793` (95.08%) | 94.87–95.28 | 1,782 / 245 | 31.98% → 69.87% of 4,056 | 1,667 → 2,226 of 3,619 |
| 7 (agreement) | `19,846/21,187` (93.67%) | `20,428/21,187` (96.42%) | 96.16–96.66 | 625 / 43 | 21.51% → 67.38% of 1,269 | 3,960 → 4,423 of 5,118 |

- The smallest number of words an ending needs (1) was chosen on separate held-out dev words, before Suites 3 and 7 were run.
- The held-out reference is the lexicon's own, mostly automatic, stress. A verb and its prefixed forms can fall on both sides of either split.
- About three in ten words outside the lexicon are still wrong, and some that the old guess got right are now wrong. Suite 2 was not rerun.
- The Lexicon-Only rows in the other tables predate the rules.

### What is not measured

- **Accuracy outside literary text.** Suite 3 is the only hand-verified measurement, and it covers poetry and prose stressed by one editor. There is no hand-verified figure for news, parliamentary speech, technical text or names, no second annotator, and only [partial credit](#strict-and-variant-aware-scores) for accepted stress variants.
- **Audio stress detection.** `kirtis verify` aligns words to audio and compares syllable prominence (RMS energy plus a voicing score with hand-set adjustments, over syllables cut by proportional duration rather than by phone alignment). It has never been scored against recordings with labelled stress, so its hit and false-alarm rates are unknown; treat its output as a prompt for a human listener.
- **Other text types**, and **run-to-run variation** of the fine-tunes (`kirtis-v1`, `kirtis-v2` and `kirtis-full` are one seed and one run each), so differences between them of a few hundredths of a point cannot be separated from seed noise.

### Known Open Challenges

- Definite long feminine dative/oblique adjective endings (`šventãjai` vs `šveñtajai`) when absent from neural vocabulary.
- Aspectual/infinitive homographs in tight infinitival clauses (`pradėjo bálti` vs `baltì`).
- Impersonal vs predicative neuter passive participles without overt agreement cues (`ìškelta` vs `iškélta`).
- Homographs with the same grammar and different lemmas (`kláusė` "asked" vs `klaũsė` "listened", `kẽlių` vs `kelių̃`): 20 spellings are chosen by a default and a few neighbouring words; other spellings of this kind are not covered, and a sentence without a listed cue gets the default.
- Surnames and other proper names, which dominate the remaining corpus disagreements and are often stressed inconsistently by the reference itself.

---

## Installation

Core phonology, syllabification, IPA, validation, SQLite morph lookup, and lexicon-mode engine require **zero third-party dependencies**:

```bash
pip install kirtis
```

Optional feature extras:

```bash
pip install "kirtis[neural]"   # Banano-kirtis-v2 (PyTorch) + LitLat-BERT (ONNX Runtime)
pip install "kirtis[audio]"    # Wav2Vec2 CTC forced alignment + acoustic stress prominence
pip install "kirtis[corpus]"   # Parquet / HuggingFace builder for lt_morph_lexicon.sqlite
pip install "kirtis[all]"      # Everything
```

---

## Python Quickstart

```python
from kirtis import KirtisEngine, syllabify, text_to_ipa, validate_kirtis

# Uses dual-neural + morph ensemble automatically when [neural] is installed,
# or falls back cleanly to pure-Python SQLite/phonology mode.
engine = KirtisEngine(mode="auto")

res = engine.accentuate("Trečias namo aukštas švietė šiltai, kai grįžome namo.")
print(res.text)
# -> Trẽčias nãmo aũkštas šviẽtė šiltaĩ, kaĩ grį̃žome namõ.

print(text_to_ipa(res.text))
# -> ˈtrʲɛː.t͡ʃʲas ˈnaː.moː ˈaʊkʃ.tas ˈʃʋʲiə.tʲeː ʃʲɪl.ˈtaɪ, ˈkaɪ ˈɡrʲiː.ʒoː.mʲɛ na.ˈmoː.

print(syllabify("pir̃kioje"))
# -> ['pir̃', 'kio', 'je']

print(validate_kirtis("pĺytų"))
# -> [ValidationIssue(word='pĺytų', code='illegal_stress_cell', message=...)]
```

### Choosing the Backbone and Fusion Constants

```python
from dataclasses import replace
from kirtis import KirtisEngine
from kirtis.engine import DEFAULT_PROFILE

# Fine-tuned backbone instead of Banano-kirtis-v2 (same fusion constants)
engine = KirtisEngine(banano_model="Algimantas/kirtis-v1")

# The 0.1.0 fusion constants, kept for comparison
legacy = KirtisEngine(fusion_profile="banano")

# Every fusion constant is plain data, so a variant can be measured before it is adopted
variant = KirtisEngine(fusion_profile=replace(DEFAULT_PROFILE, name="no-secondary", w_primary=1.0, w_secondary=0.0))
```

The CLI takes the same choices: `kirtis accent "..." --model Algimantas/kirtis-v1 --fusion-profile default`.

**`lexicon` profile (opt-in).** `fusion_profile="lexicon"` raises the lexicon bonus, at any model confidence, unless the lexicon entry records a different part of speech or, for verbs, a different or missing verb form. About 95,000 of the 328,000 entries have no known part of speech; they get the bonus without this check.

| Check | Backbone | `default` | `lexicon` | Fixed / broken | Net, 95% CI |
| --- | --- | --- | --- | --- | --- |
| Suite 3 | Banano-kirtis-v2 | `41,691/42,793` | `41,735/42,793` | 48 / 4 | +44 (+30 to +60) |
| Suite 3 | `kirtis-v2` | `41,725/42,793` | `41,774/42,793` | 60 / 11 | +49 (+32 to +66) |
| Suite 7 | Banano-kirtis-v2 | `20,468/21,187` | `20,515/21,187` | 50 / 3 | +47 (+33 to +62) |
| Suite 7 | `kirtis-v2` | `20,522/21,187` | `20,550/21,187` | 31 / 3 | +28 (+16 to +40) |
| Suite 2 | Banano-kirtis-v2 | `79,899/80,222` | `79,880/80,222` | 2 / 21 | −19 (−29 to −10) |
| Suite 5 minimal pairs | both | `61/64` | `60/64` | 0 / 1 | |

Run on 2026-12-29 with the overrides and homograph rules of that day, so `default` differs slightly from the tables above. Intervals are sentence bootstraps.

- Suites 1, 4 and 6 are unchanged. The lost Suite 5 pair is the verb *bálti*, which the tagger reads as the adjective *baltì*.
- **Suite 2 agreement drops.** Its reference is stressed automatically, and 11 of the 21 "broken" words are *vertus* in *kita vertus* and similar phrases, which the corpus marks *vértus* and the hand-stressed Suite 3 text marks *ver̃tus*. The other 10 include *panašiaĩ* for *panãšiai* and *grìgiškių* for *grigìškių*, and were not checked one by one.
- **Most of the gain comes from entries with no known part of speech.** Leaving them out cuts the net change to +16 on Suite 3 with either backbone, and to +12 and +6 on Suite 7.
- **None of these suites is an independent test.** The bonus was chosen on isolated words judged with VDU Kirčiuoklis, but the conditions were settled after seeing results on Suites 3, 5 and 7.
- `default` is unchanged: switching it would lose the *bálti* pair, lower Suite 2 agreement and make the ensemble figures above out of date.

### Generating Adversarial TTS Watchlists

```python
plan = engine.build_adversarial_audit(
    [
        "Senos kalbos garsai skambėjo prie Trakų pilies.",
        "Ilgos ir gražios kalbos tęsėsi iki vidurnakčio.",
    ],
    language="en",
)
print(plan.adversarial_guide)
```

### Matching Text Accents Against Spoken Audio

```python
from kirtis import verify_audio

report = verify_audio(
    "Rytas Žemaitijoje buvo tykus.",
    "recording.wav",
    align_mode="auto",  # uses words_json -> Wav2Vec2 CTC Viterbi -> voiced energy
)
print(report.passed, report.alignment_method, report.ctc_cer, report.summary)
```

---

## CLI Usage

```bash
# Accentuate text (plain or structured JSON)
kirtis accent "Senos kalbos garsai skambėjo tyliai."
kirtis predict "Trečias namo aukštas švietė šiltai." --lang en

# Phonology & IPA tools (zero ML dependencies)
kirtis syllabify Lietuva pir̃kioje džiaũgsmas
kirtis ipa "nãmas ir Lietuvà" --narrow
kirtis validate plỹtų pĺytų nãmàs

# Build the 328k morphological SQLite lexicon locally (caches under ~/.cache/kirtis)
kirtis corpus-build --download
# Add the word-ending stress rules to a lexicon built before they existed (a few seconds, no download)
kirtis corpus-rules
kirtis lookup namo
kirtis paradigm namas

# Verify spoken audio alignment & stress prominence + export interactive HTML player
kirtis verify --audio clip.wav --text "Trakų pilis stovi ant kalvos." --html report.html

# Persistent JSON-lines stdio IPC worker for cross-language integrations
kirtis serve --mode auto
```

---

## Development & Benchmarking

```bash
uv venv --python 3.12
uv pip install -e ".[all,dev]"

ruff check src tests benchmarks examples
mypy src
pytest -v

# Reproduce the README tables (every sentence of the evaluation tail; about 25 minutes on Apple MPS)
python benchmarks/runner.py --suites 1,2,4,5,6 --heldout-n 0 \
    --model Algimantas/kirtis-v1 --model-label kirtis-v1 --json-out report.json
python benchmarks/render_tables.py report.json

# Tune on two documents, confirm on the other three
python benchmarks/runner.py --suites 2 --heldout-n 0 --heldout-docs ste-001-doc1,ste-001-doc2
python benchmarks/runner.py --suites 2 --heldout-n 0 --heldout-docs ste-001-doc3,ste-002-doc1,ste-003-doc1

# Accuracy against hand-placed stress (Suite 3). Needs the gold extra for PDF text extraction;
# the first run downloads the reference PDF into ~/.cache/kirtis/gold (it is never committed)
uv pip install -e ".[gold]"
python benchmarks/runner.py --suites 3 --model Algimantas/kirtis-v1 --model-label kirtis-v1 --json-out gold.json
python benchmarks/render_tables.py gold.json

# Suite 3 reports the strict and the variant-aware score; the variants are in benchmarks/data/accent_variants.json

# Agreement with the stress of the LIEPA synthesis prompts (Suite 7); the first run fetches the text columns
# of meldynamics/liepa-tts (a few MB, no audio) into ~/.cache/kirtis/sources
python benchmarks/runner.py --suites 7 --model Algimantas/kirtis-v2 --model-label kirtis-v2

# Your own hand-accented text instead: one sentence per line (.txt, optional "# part: news" lines)
# or {"text": ..., "part": ...} rows (.jsonl)
python benchmarks/runner.py --suites 3 --gold-file my_gold.txt

# Quick smoke run (first 200 tail sentences, 300 evenly spaced gold sentences)
python benchmarks/runner.py --suites 1,2,3,4,5,6 --heldout-n 200 --gold-n 300

# Word-form inventory and word-level training data (written to ~/.cache/kirtis/wordlists, never committed).
# --download fetches the CLARIN-LT word-list archive (23.4 MB, CC BY 4.0)
python training/build_word_dataset.py --download

# Check a training setup without training: builds the datasets, scores the base model on a dev sample,
# takes two steps, saves nothing
python training/train_kirtis_v1.py --dry-run --select-on mean \
    --word-data ~/.cache/kirtis/wordlists/word_stress_train.jsonl \
    --word-dev ~/.cache/kirtis/wordlists/word_stress_dev.jsonl
```

`build_word_dataset.py` expands a Hunspell dictionary of Lithuanian into its inflected forms (lemma, part of speech and morphological tags for each), keeps the forms attested in a 1.3-billion-token corpus list or present in the lexicon, and attaches stress where the lexicon has exactly one pattern for a form. The labelled forms become isolated-word training examples, split by lemma so the dev file holds only words whose whole paradigm is unseen; `--word-data` mixes them into sentence fine-tuning and `--select-on word|mean` lets that dev set take part in checkpoint selection. The source list has no stress marks, so this adds vocabulary coverage and paradigm structure, not new stress labels.

Suite 3 is a test set, not a development set: do not tune fusion constants, rules or models on it. `--fusion-profile banano` re-runs the 0.1.0 fusion constants; the report records Wilson 95% intervals, per-document and per-token-class breakdowns, error kinds, and paired McNemar / sentence-bootstrap comparisons ([`src/kirtis/evalstats.py`](src/kirtis/evalstats.py)).

---

## Licenses & Acknowledgements

- Code: **MIT License** ([LICENSE](LICENSE)).
- Upstream models and corpora (`banano-kirtis-v2`, `litlat-bert-lithuanian-accentuator`, `meldynamics/lt-stressed-corpus`, Kaikki/Wiktextract, `svogunas/g2p-lt-lexicon`, `wav2vec2-large-xlsr-lithuanian`): see [DATA_LICENSES.md](DATA_LICENSES.md) for full attribution and license terms.
- The word-form inventory built by `training/build_word_dataset.py` derives from *Assessment Data of the Dictionary of Modern Lithuanian versus Joint Corpora* (Virginijus Dadurkevičius, CLARIN-LT, [hdl 20.500.11821/36](https://hdl.handle.net/20.500.11821/36), CC BY 4.0); it is fetched into the local cache, not redistributed.
- The Suite 3 reference text (*Kirčiuotų tekstų chrestomatija*, ed. Vidas Kavaliauskas, Lietuvos edukologijos universitetas, 2014) is all rights reserved and is not part of this repository; see [DATA_LICENSES.md](DATA_LICENSES.md).
