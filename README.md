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
  - These are agreement rates with an automatic reference on one genre that the neural backbones were largely trained on, not accuracy against human gold. [Benchmarks](#benchmarks) has the breakdowns and the caveats.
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
    P --> U{"Tier 0: User Lexicon?"}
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

---

## Benchmarks

Everything below is generated by [`benchmarks/runner.py`](benchmarks/runner.py) and [`benchmarks/render_tables.py`](benchmarks/render_tables.py); the raw report is [`benchmarks/results/2026-12-03-full-tail.json`](benchmarks/results/2026-12-03-full-tail.json). The `kirtis-v1` rows were produced from the local fine-tuning checkpoint. Intervals are Wilson 95% intervals; paired differences use a sentence-cluster bootstrap and an exact McNemar test ([`src/kirtis/evalstats.py`](src/kirtis/evalstats.py)).

### How to read these numbers

- **Agreement, not accuracy.** The stress marks in `meldynamics/lt-stressed-corpus` were produced automatically (mostly by the former VDU Kirtis service) and were not hand-verified. Every corpus figure here is the rate of agreement with that automatic layer. The LitLat model card reports the VDU tool itself at 95.8% token-exact on a hand-stressed chrestomathy, so a system that agrees with its output 99.6% of the time also reproduces its mistakes.
- **One genre.** Rows `>= 100,000` are five transcripts of Seimas (parliament) sittings. Nothing here measures fiction, news, poetry, dialect, or names outside that setting.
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

### Suites 1, 4, 5, 6: curated regression suites

Suite 1 is 204 tokens in 15 adversarial sentences with 13 minimal pairs; Suite 5 is 29 morphological contrast pairs plus 50 complex tokens; Suite 4 checks invariants (idempotency, spelling preservation, legality, quote-wrapping, stray `U+0307`); Suite 6 is a 61-token hard subset plus watchlist checks. The samples are small, so the intervals are wide.

| System | Suite 1 tokens | 95% CI | Suite 1 sentences | Suite 1 pairs | Suite 5 pairs | 95% CI | Suite 5 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lexicon-Only | `189/204` | 88.2–95.5 | `7/15` | `0/13` | `2/29` | 1.9–22.0 | `49/50` |
| LitLat-BERT ONNX | `192/204` | 90.0–96.6 | `6/15` | `10/13` | `11/29` | 22.7–56.0 | `47/50` |
| Banano-kirtis-v2 | `203/204` | 97.3–99.9 | `14/15` | `10/13` | `28/29` | 82.8–99.4 | `49/50` |
| kirtis-v1 (standalone) | `201/204` | 95.8–99.5 | `13/15` | `10/13` | `28/29` | 82.8–99.4 | `49/50` |
| kirtis Ensemble | `204/204` | 98.2–100.0 | `15/15` | `13/13` | `29/29` | 88.3–100.0 | `49/50` |
| kirtis Ensemble (kirtis-v1) | `203/204` | 97.3–99.9 | `14/15` | `13/13` | `29/29` | 88.3–100.0 | `49/50` |

- **kirtis Ensemble** — Suite 4 invariants: all pass; Suite 6 hard tokens `59/61` (95% CI 88.8–99.1), watchlist checks: pass; misses: `iškelta` → `iškeltà`, `šventajai` → `šveñtajai`

- **kirtis Ensemble (kirtis-v1)** — Suite 4 invariants: all pass; Suite 6 hard tokens `58/61` (95% CI 86.5–98.3), watchlist checks: pass; misses: `iškelta` → `iškeltà`, `minčių` → `mìnčių`, `šventajai` → `šveñtajai`

### What is not measured

- **Accuracy against hand-verified stress.** No human-gold set is used anywhere in this repository. Until one is, the corpus numbers cannot separate "wrong" from "disagrees with an automatic tool".
- **Audio stress detection.** `kirtis verify` aligns words to audio and compares syllable prominence (RMS energy plus a voicing score with hand-set adjustments, over syllables cut by proportional duration rather than by phone alignment). It has never been scored against recordings with labelled stress, so its hit and false-alarm rates are unknown; treat its output as a prompt for a human listener.
- **Other text types**, and **run-to-run variation** of the `kirtis-v1` fine-tune (one seed, one run).

### Known Open Challenges

- Definite long feminine dative/oblique adjective endings (`šventãjai` vs `šveñtajai`) when absent from neural vocabulary.
- Aspectual/infinitive homographs in tight infinitival clauses (`pradėjo bálti` vs `baltì`).
- Impersonal vs predicative neuter passive participles without overt agreement cues (`ìškelta` vs `iškélta`).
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

# Quick smoke run (first 200 tail sentences)
python benchmarks/runner.py --suites 1,2,4,5,6 --heldout-n 200
```

`--fusion-profile banano` re-runs the 0.1.0 fusion constants; the report records Wilson 95% intervals, per-document and per-token-class breakdowns, error kinds, and paired McNemar / sentence-bootstrap comparisons ([`src/kirtis/evalstats.py`](src/kirtis/evalstats.py)).

---

## Licenses & Acknowledgements

- Code: **MIT License** ([LICENSE](LICENSE)).
- Upstream models and corpora (`banano-kirtis-v2`, `litlat-bert-lithuanian-accentuator`, `meldynamics/lt-stressed-corpus`, Kaikki/Wiktextract, `svogunas/g2p-lt-lexicon`, `wav2vec2-large-xlsr-lithuanian`): see [DATA_LICENSES.md](DATA_LICENSES.md) for full attribution and license terms.
