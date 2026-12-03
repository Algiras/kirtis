# Contributing to `kirtis`

Contributions that improve Lithuanian accentuation accuracy, phonological rigor, morphological coverage, G2P-IPA quality, or audio verification are warmly welcome!

## Development Setup

```bash
git clone https://github.com/Algiras/kirtis.git
cd kirtis
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Run checks before opening a PR:

```bash
ruff check src tests benchmarks examples
mypy src
pytest
```

## Core Design Principles

1. **Zero mandatory runtime dependencies:** Keep `kirtis.phonology`, `kirtis.morphology`, `kirtis.adversarial`, `kirtis.engine`, and `kirtis.cli` strictly pure-Python at import time. Lazy-load optional `[neural]`, `[audio]`, and `[corpus]` libraries.
2. **VLKK phonological legality:** Every stress mark emitted or tested must obey Lithuanian syllable-nucleus rules (`validate_kirtis(word) == []`). No tilde (`\u0303`) on bare short `a, e, i, u` nuclei; no circumflex/acute on non-nucleus consonants.
3. **Zero held-out leakage:** Benchmark Suite 2 evaluates on `meldynamics/lt-stressed-corpus` rows `>= 100,000`. Never ingest rows `>= 100,000` into `kirtis.corpus.builder`.
4. **Add adversarial cases:** If you discover a systematic accentuation failure or homograph trap, please add it to `benchmarks/data/curated_adversarial.json` or `tests/`.
