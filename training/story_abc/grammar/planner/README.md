# Frozen voice and contextual planner

The acoustic checkpoint is the previous grammar model from the parent directory. The correction fine-tune is excluded. hashes contains the SHA-256 values for the base archive and acoustic.pt. render.py sets the entire model to evaluation mode and freezes every parameter. No optimizer is created. All 34 regenerated story clips and the assembled WAV matched the earlier files byte for byte.

## Planner

Use kirtis.context_planner.planned_record with a plain sentence, one marked prediction per word, the matching Stanza token, UPOS and feature triples, and MorphLexicon. Pass explicit stress overrides in locked as zero-based indices. It returns a pronunciation record compatible with piper_phonemes plus the decisions for inspection. The planner uses morphology, modifier agreement, neighboring words, negation, direct address and restricted lexical rules. It requires a unique supported reading and at least three lexicon attestations to change an accent. This threshold is an experimental choice. POS and inflection automated labels can be wrong.

Run prepare.py from the private grammar experiment directory, with src on PYTHONPATH. It consumes the previous Kirtis v2 predictions, original normalized text, Stanza tags and controls. It has no dependency on Google or the evaluation labels. Recompute phone IDs and the frozen ABC and grammatical conditioning for changed sentences only. The new input uses exactly the same voice, decoding seeds, case order, batch membership and step counts. The story is synthesized in 32 steps, other prompts in 20. The local tests cover the planner independently of the model. The pipeline is opt-in. The previous checkpoint is not overwritten.

## Evaluation

Every original occurrence stays in the test, even when reanalysis collapses a previously predicted contrast. An occurrence is keyed by its sentence and zero-based word position. Distinguish the old input gate, the new output evaluated with the original input gate, and agreement with the revised plan. The 29 better-supported cases come from the earlier review of 59 disagreements. They informed the rules, so this is a development regression suite. The 10 curated story contrasts use previous independent targets. All acoustic verdicts are estimates. Native ratings are pending. Google Gemini Kore lt-LT clips are prior listening references only.

Open compare.html for the 94 forms and listen.html for the full story. The comparison page refers to the original audio in neighboring folders. The portable ZIP preserves these references. compare.py requires the original reports and fixed-report.jsonl, the second detector pass for changed clips with the old text prompts. Check scores.csv for story results, including the 32 lines after removing two repetitions of Labas rytas found in prior training text.
