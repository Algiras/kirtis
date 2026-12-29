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
3. **Keep evaluation rows out of the lexicon:** Benchmark Suite 2 evaluates on `meldynamics/lt-stressed-corpus` rows `>= 100,000`. Never ingest rows `>= 100,000` into `kirtis.corpus.builder` or a training script. This is a row split, not a guarantee of independence: the upstream Banano model was trained on most of the corpus, and the reference stress marks are automatic.
4. **Report measurements, not superlatives:** Quote counts with 95% intervals from `benchmarks/runner.py` (and paired tests when comparing two systems). Tune fusion constants on documents `ste-001-doc1` and `ste-001-doc2` only, and confirm on the other three (`--heldout-docs`). Regenerate the README tables with `benchmarks/render_tables.py` rather than editing numbers by hand.
5. **Fix wrong dictionary words with a sourced override:** Add the word to `src/kirtis/data/overrides.json` when the lexicon or the models are wrong.
   - List every inflected form of the paradigm, the accent class, and at least one dictionary source (LKŽ, DŽ, VDU Kirčiuoklis, Wiktionary).
   - If two meanings differ only in stress and share their grammar, use the common one and name the other in `note`. If grammar can tell them apart, use `HOMOGRAPH_PARADIGMS` instead.
   - If neither meaning is clearly the common one (*klausė*: *kláusė* "asked", *klaũsė* "listened"), do not override it. List the spelling in `src/kirtis/data/lexical_homographs.json` with every reading, its lemma and a source for each. Set `default` to the reading most sentences have and `default_counts` to what you counted, reading the meaning from the text and not from the corpus's stress marks. Add `cues` (described in `src/kirtis/lexical.py`) for neighbouring words that mark the other reading, and read every sentence where a cue fires. Write them on corpus rows below 100,000, never on a benchmark suite. First check on those rows that the models get the word wrong: a default overrules a correct prediction too, so leave out spellings they already separate (*pečių* "of shoulders" / "stove").
   - Look up both lemmas of such a spelling in [LKŽ](https://ekalba.lt/lietuviu-kalbos-zodynas/). If it lists a variant headword whose form is the same as the other reading (*kelỹs* (4) beside *kẽlis* (2), so *kelių̃* also means "of knees"), add it as `also` on that reading, with the lemma, headword, accent class and source, and say in `note` what DŽ or BŽ gives. LKŽ records historical and dialect usage, so a form found only there is reported but is not a reason to change a default, an override or a benchmark answer.
   - Set `upos`, and look for other words that share a spelling with any listed form (*sūri* is also the adjective *sūrùs*). With the neural models the override is skipped when the tagger reports a different part of speech; lexicon mode has no tagger. Leave out forms that usually belong to the other word, and test a sentence for each collision.
   - `python training/find_stress_conflicts.py` lists nouns whose stem stress changes between cases, which are good candidates to review. `--lemma sūris` shows one noun and the other words that share its spellings (not a second meaning of the same noun, so check the dictionary for that). It needs the cache built by `training/build_word_dataset.py --download`. Look every candidate up in two sources before adding it. Either side of a conflict can be the wrong one, both can be accepted (*krautùvė* and *kráutuvė*), and the sources can disagree (*gaisriniñkas* in LKŽ, *gaĩsrininkas* in VDU Kirčiuoklis). Leave those out, unless kirtis prints a form that no source accepts (*jaudùlį*, where *jáudulį* and *jaũdulį* are both fine): then pick one variant and name the other in `note`. The script cannot see a noun that is wrong in every form, so also check nouns with the same ending: many in *-ulys* were stressed on *-ùl-*.
   - Do not take entries from Suite 3 errors: that text is for evaluation only.
   - Suite 2 agreement may drop when an override corrects the automatic reference. That is expected; say so in the PR.
6. **Add accepted stress variants with a source:** `benchmarks/data/accent_variants.json` lists words for which a standard dictionary gives two stress patterns. Only the variant-aware score of Suite 3 reads it, never the engine.
   - Use `status: "accepted"` only when [DŽ](https://ekalba.lt/dabartines-lietuviu-kalbos-zodynas/) or [BŽ](https://ekalba.lt/bendrines-lietuviu-kalbos-zodynas/) lists both. A form found only in LKŽ is `"attested"` and gets no credit. Give the headwords, their accent classes and the page.
   - Choose words by a rule that does not depend on which system it helps (all words that any system gets wrong, or a random sample of them), and record in `looked_up` also the words for which you found nothing.
   - In `forms`, put the interchangeable forms of one case or tense in one inner list. If the spelling is also another case, or another word, where the stress is fixed, add that form as a list of one, so that the variant is not credited there.
   - Look up single words. The ekalba.lt dictionaries are under copyright: cite the source and the date, and copy no definitions or examples.
   - A variant is not a reason to change a default, an override or a cue.
7. **Add adversarial cases:** If you discover a systematic accentuation failure or homograph trap, please add it to `benchmarks/data/curated_adversarial.json` or `tests/`.
