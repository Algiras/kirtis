# LIEPA-3 audio screening strategy

Select two clean hours from one Lithuanian reader for a fixed-voice Piper trial. Measure whether EmbeddingGemma 2 improves the selection enough to justify running it on more of the corpus. Keep pronunciation evidence in a model-independent manifest so it can also train and evaluate other TTS systems.

## Approaches

Use the existing metadata and waveform checks as the baseline. This is cheap and reproducible, but a transcript and speaker ID cannot establish that the audio is clean. Add EmbeddingGemma 2 to rank eligible clips for recording quality, then run the same pronunciation checks in both arms. Embedding the entire corpus upfront would spend compute on rows we can route using metadata alone.

## Pilot sample

- Pin the LIEPA-3 mirror revision and sample about **800 clips** from at least four shards. Start with about 600 READ candidates from several verified speaker IDs and 200 PHON clips spanning available recording sources. The PHON sample checks pronunciation evidence separately from the READ ranking comparison. The first sampled READ shard had identifiers on all 2,000 rows. The sampled PHON shard had phonetic transcriptions on all 7,973 rows and blank speaker IDs.
- Reuse `training/liepa3_shards.py` and `training/liepa3_prepare.py`. Record shard, row, recording ID, file hash, segment span, transcript, duration and speaker ID when available. Exclude the existing held-out text groups. Detect repeated audio by recording identifier and span or exact decoded-audio hash. Group related segments and known speakers before splitting calibration and evaluation.
- Use a recording-stratified review sample of about 200 READ clips, including random eligible clips and an enriched sample of likely defects. Split review between calibration and a blind holdout. Track the sampling strata so the enriched set does not distort estimated defect prevalence. Expand review if there are too few examples to judge a defect class.

## Screening and pronunciation

1. **Metadata and signal baseline.** Filter READ by valid transcript, verified speaker ID, valid duration and decodable audio. Use cheap waveform checks for silence, clipping and usable speech length. Freeze the eligible set, splits, ranking rules and random seed.
2. **EmbeddingGemma 2 ranking.** Run the audio and text encoders locally or on one GPU. Start with audio-to-text similarity against several descriptions per condition, including clear single-speaker read speech, background music, heavy noise and overlapping speech. Cache scores or embeddings keyed by audio hash, model revision and preprocessing settings. Treat scores as ranking signals. Use reviewed calibration examples to tune thresholds, and route ambiguous clips to review. Reviewers label audio quality without seeing ranks, model scores or the sampling arm.
3. **Acoustic verification.** Apply the existing transcript alignment and stress checker to shortlisted clips in both arms with identical settings. Track transcript agreement, alignment confidence, stressed syllable and accent type separately. Compare against source phonetic labels where available and retain label provenance. A Kirtis prediction is weak supervision. Acoustic support is provisional until calibrated. Preserve disagreements and abstentions for review, and exclude unsupported targets from the stress-verified tier.

## Decision and handoff

Compare both rankings on the same held-out READ sample at a fixed review budget. Report usable speech minutes per reviewer hour, clean-clip acceptance precision, abstention rate and recall of acoustic defects by class. Also report automatically supported pronunciation minutes and coverage by stress position and accent type. Track processing time, GPU time and cost per usable hour. Use uncertainty intervals grouped by source recording. Keep missing listening scores visibly pending.

As a provisional scale-up threshold, require **at least 15% more usable minutes per reviewer hour**, with no drop in estimated clean-clip acceptance precision and no clear concentration of rejects in one accent type or recording source. If the result is inconclusive, expand review or keep the metadata baseline. Those thresholds are pilot choices and can be revisited before looking at holdout results.

On a positive result, rank additional READ shards until one verified speaker has two hours of usable audio. Pick a different verified reader if the first lacks sufficient clean coverage. Keep the two-hour training manifest, rejected and uncertain rows with reasons, and the evaluation split. Run equal-budget Piper jobs from the same checkpoint using audio from that reader. Compare equal-duration tranches selected by the baseline and EmbeddingGemma rankings, with the same pronunciation checks applied to both. This keeps speaker identity and audio volume fixed for the screening comparison. Measure held-out transcript error and stress contrast pass counts, and listen to matched renders. Keep human pronunciation and naturalness scores pending until reviewed.

Process one audio shard at a time with a bounded scratch cache and the existing Mac training guard. The pilot measures throughput and reviewer effort before any full-corpus embedding job.

[LIEPA-3 dataset](https://huggingface.co/datasets/meldynamics/liepa-3) · [EmbeddingGemma 2 developer guide](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/)
