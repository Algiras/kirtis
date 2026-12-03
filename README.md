# kirtis

**SOTA Lithuanian accentuation (*kirčiavimas*), phonology, morphology, G2P-IPA, and text-to-audio stress verification toolkit.**

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

Lithuanian is a free-stress, pitch-accent language (`\u0300` grave/short *kairinis*, `\u0301` acute *dešininis*, `\u0303` tilde *riestinis*) where thousands of word forms change stress position or tone across grammatical cases, numbers, parts of speech, and syntactic contexts (*kalbõs* vs *kal̃bos*, *nãmo* vs *namõ*, *iškeltà* vs *ìškelta*).

**`kirtis`** combines phonological legality constraints, morphology-aware SQLite paradigm disambiguation (327,997 word forms / 6,137 multi-stress homographs), and dual-neural log-linear ensemble fusion (`banano-kirtis-v2` + `litlat-bert`) into one modular library and CLI — while keeping the core Python package **zero-dependency**.

---

## Highlights

- **Pure-Python Phonology & VLKK Validation (`0` dependencies):**
  - Canonical NFC normalization & stray `U+0307` cleanup (`normalize_kirtis`, `strip_kirtis`).
  - Syllabification preserving diphthongs, affricates, palatalization, and mixed codas (`syllabify("pir̃kioje") -> ["pir̃", "kio", "je"]`).
  - Stress- & assimilation-aware G2P → IPA phonemizer (`word_to_ipa`, `text_to_ipa`, broad & narrow tone contours).
  - Phonological legality checker (`validate_kirtis`) catching impossible marks (e.g. acute/tilde on short vowels or non-nucleus consonants).
- **SOTA Dual-Neural + Morphological Ensemble (`99.57%` on zero-leakage held-out text; `100%` on curated minimal pairs):**
  - Validity-masked log-linear fusion over [`kristijonas/banano-kirtis-v2`](https://huggingface.co/kristijonas/banano-kirtis-v2) + [`alexbalandi/litlat-bert-lithuanian-accentuator`](https://huggingface.co/alexbalandi/litlat-bert-lithuanian-accentuator) + 804-tag morphological paradigm scoring + curated & 328k SQLite homograph priors + OOV passive-participle morphological rules.
- **328k Morphological & Homograph Lexicon Compiler (`kirtis corpus-build`):**
  - Reproducibly compiles `lt_morph_lexicon.sqlite` from [`meldynamics/lt-stressed-corpus`](https://huggingface.co/datasets/meldynamics/lt-stressed-corpus) (`0..99,999`, holding out `>= 100,000`), Kaikki/Wiktextract Lithuanian JSONL, and [`svogunas/g2p-lt-lexicon`](https://github.com/svogunas/g2p-lt-lexicon).
- **Adversarial TTS Stress QA & Text-to-Audio Verification (`kirtis verify`, `kirtis adversarial`):**
  - Selects phonologically legal contrastive stress traps (`TEISINGA kalbõs ≠ SPĄSTAI kal̃bos`) and plain-letter TTS vowel-doubling hints (`Kauukas`, `naamo`) per sentence.
  - Matches predicted text accents against audio recordings using `words.json`, vectorized NumPy Wav2Vec2 CTC Viterbi forced alignment (`m3hrdadfi/wav2vec2-large-xlsr-lithuanian`), or voiced-energy fallback, paired with syllable prominence checks and an interactive clickable HTML inspector.
- **Persistent JSON-lines IPC Daemon (`kirtis serve`):**
  - Zero-startup-latency stdio worker protocol for Node/TypeScript, Go, or Rust pipelines.

---

## Architecture

```mermaid
flowchart LR
    T["Input Lithuanian Text"] --> P["Phonology & Normalization<br/>(strip_kirtis, TOKEN_RE, valid_stress_cells)"]
    P --> U{"Tier 0: User Lexicon?"}
    U -- "match" --> OUT["Accented Tokens + Syllables + IPA"]
    U -- "pass" --> B["Banano-kirtis-v2<br/>(XLM-R Syllable/Accent Probs)"]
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

Measured with [`benchmarks/runner.py`](benchmarks/runner.py) using the compiled 327,997-word / 6,137-homograph SQLite lexicon (strictly holding out `meldynamics/lt-stressed-corpus` rows `>= 100,000`).

### Suite 1: Curated Adversarial & Minimal-Pair Homographs (204 tokens, 15 sentences, 13 minimal pairs)

| System | Token Exact | Stress Position | Whole Sentence | Minimal Pairs | Latency |
| --- | --- | --- | --- | --- | --- |
| Lexicon-Only (`328k SQLite`, 0 ML deps) | `188/204` (92.16%) | 95.59% | `7/15` (46.67%) | `0/13` (0.00%) | 48.7 ms |
| LitLat-BERT ONNX | `192/204` (94.12%) | 95.10% | `6/15` (40.00%) | `10/13` (76.92%) | 988.0 ms |
| Banano-kirtis-v2 | `203/204` (99.51%) | 99.51% | `14/15` (93.33%) | `10/13` (76.92%) | 1,213.9 ms |
| **`kirtis` Ensemble** | **`204/204` (100.00%)** | **100.00%** | **`15/15` (100.00%)** | **`13/13` (100.00%)** | 2,906.4 ms |

### Suite 2: Zero-Leakage Held-Out Evaluation (`meldynamics/lt-stressed-corpus`, rows >= 100,000; 200 sentences / 2,094 tokens)

| System | Token Exact | Stress Position | Whole Sentence | Notes |
| --- | --- | --- | --- | --- |
| Lexicon-Only (`328k SQLite`, 0 ML deps) | `2,043/2,094` (97.56%) | 97.71% | `161/200` (80.50%) | 264.3 ms total (no GPU/PyTorch) |
| LitLat-BERT ONNX | `1,898/2,094` (90.64%) | 92.12% | `81/200` (40.50%) | — |
| Banano-kirtis-v2 | `2,050/2,094` (97.90%) | 97.90% | `160/200` (80.00%) | — |
| **`kirtis` Ensemble** | **`2,085/2,094` (99.57%)** | **99.57%** | **`192/200` (96.00%)** | **+39 fixed vs Banano** (4 regressions) |

### Suite 4–6: Property Invariants, 25 Morph Minimal Pairs & TTS Adversarial Watchlist

- **Suite 4 (Metamorphic & Phonological Invariants):** Idempotency `PASS`, Spelling preservation `PASS`, VLKK Legality `PASS`, Quote/Dash wrapping invariance `0 mismatches`, Stray `U+0307` cleanup `PASS`.
- **Suite 5 (25 Morphological Contrast Pairs + 21 Complex Morphosyntax Tokens):**
  - `Banano-kirtis-v2`: `24/25` (96.0%) pairs · `21/21` (100.0%) complex
  - **`kirtis` Ensemble**: **`25/25` (100.00%)** pairs · **`21/21` (100.00%)** complex
- **Suite 6 (TTS Adversarial Torture Suite):** Trap legality `PASS`, Inline TTS tag stripping `PASS`, Per-sentence opposing homograph separation `PASS`, Hard linguistic subset `57/60` (95.0%).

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

# Reproduce benchmarks locally
python benchmarks/runner.py --suites 1,2,4,5,6 --heldout-n 200
```

---

## Licenses & Acknowledgements

- Code: **MIT License** ([LICENSE](LICENSE)).
- Upstream models and corpora (`banano-kirtis-v2`, `litlat-bert-lithuanian-accentuator`, `meldynamics/lt-stressed-corpus`, Kaikki/Wiktextract, `svogunas/g2p-lt-lexicon`, `wav2vec2-large-xlsr-lithuanian`): see [DATA_LICENSES.md](DATA_LICENSES.md) for full attribution and license terms.
