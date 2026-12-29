# Lithuanian resources for text-to-speech

Use Kirtis to add lexical stress before synthesis or to build pronunciation labels for training. The manifest travels with the data. A TTS engine maps it to the phones and accent controls its voice was trained to accept.

## Start with the data

- [Review prompts](lt_prompts.json) contains 300 original utterances for accent annotation and listening tests. The groups cover names, contextual homographs, numbers, acronyms, loanwords, read prompts, and uncommon forms. Some items share controlled templates. Keep each group together when assigning splits.
- [Pronunciation schema](pronunciation.schema.json) defines the JSONL records. Offsets are zero-based, end-exclusive Unicode code-point offsets into the NFC unaccented `normalized_text`. `stress_syllable` and `stress_nucleus` are zero-based. `ipa` is the current Kirtis transcription and may require an inventory map. Use the separate accent field for Lithuanian accent categories, including when a voice uses a single IPA stress symbol.
- A token marked `unknown` has no usable stress label. `unstressed` is an explicit reviewed label. Raw numbers carry `not_applicable` until a text normalizer spells them out. `reference_draft` holds annotator prompts for selected homographs and requires independent review before scoring.

## Train or adapt an open TTS model

From the repository root:

```sh
pip install -e '.[corpus,neural]'
python examples/liepa_tts_manifest.py out/liepa.jsonl
```

The exporter reads only the needed Parquet metadata columns from a pinned LIEPA snapshot. Each output row joins on `audio.filename` to LIEPA's `filepath` and has its original `audio.source_split`. For training, fetch the corresponding audio from LIEPA, join on that locator, and use the manifest's top-level `split`. The top-level split groups repeated prompts across speakers. For voice-generalization experiments, hold out speakers as well and check for shared prompts between those speaker sets. The toolkit omits misaligned source rows and labels the included pronunciation annotations as weak.

For your own dataset, supply JSONL rows with `id`, `text`, and optionally `normalized_text`, `audio`, `speaker`, `group`, and `split`. A row with reviewed `accented_text` must include `label_source`. Optional `reviewed_tokens` is keyed by the string form of each normalized token's start offset. Values can set `stress_status` to `unstressed` or list context-accepted `alternatives` in stressed spelling.

```sh
python examples/tts_manifest.py my-recordings.jsonl out/my-training.jsonl --supplied-labels-only
python examples/tts_manifest.py my-text.jsonl out/my-predictions.jsonl --model Algimantas/kirtis-v2
```

For a trainable backend, import `kirtis.tts_input.phone_tokens(record)` to retain the Kirtis IPA modifiers and distinguish `<acute>`, `<circumflex>`, `<short>`, and `<syllable>`. The accent token appears immediately before its stressed syllable. `piper_phonemes(record)` encodes those four tokens as U+E100 through U+E103. Give each a distinct ID in a custom Piper phoneme map. Use the same map at training and inference, and expand numbers before encoding. The symbols require acoustic training.

Run `python examples/check_tts_inputs.py out/pairs.jsonl` to verify that the two arms produce different model inputs before synthesis. Add `--output out/model-input-pairs.jsonl` to export accent tokens and Piper encodings for both arms.

Choose the backend that can use the labels:

| Backend capability | Integration |
| --- | --- |
| Trainable from paired text/audio | Normalize text once and use accented spelling or map phonemes and accent tags into its input vocabulary. Keep voice and text splits independent for the evaluations you want to run. |
| Explicit phoneme or lexicon overrides | Map the token sequence to the engine's exact phoneme inventory and supported stress controls. Test acute, circumflex, and short stress on that voice. |
| Plain text | Send normalized Lithuanian text to a Lithuanian-capable voice and test whether it honors marked input. Support for Lithuanian sounds and prosody depends on the voice. |

A TTS checkpoint also needs Lithuanian speech recordings or a multilingual voice with suitable coverage. Kirtis provides the text side and links to training recordings. For additional coverage, [CLARIN-LT SING](https://hdl.handle.net/20.500.11821/98) provides 200 hours from 20 speakers with IPA tiers under its own NewGenLTU openRAIL-D license.

## Scale training with LIEPA-3

[LIEPA-3](https://hdl.handle.net/20.500.11821/101) provides about 10,000 hours of native speech under CC BY 4.0. The Hugging Face mirror supplies pinned Parquet shards for prompted reading (`read`), phonetic annotations (`phon`), spontaneous speech (`spon`), and dialect speech (`dial`).

```sh
python training/liepa3_shards.py inventory --output out/liepa3/shards.json
python training/liepa3_prepare.py read out/read-00000.parquet read/train-00000.parquet \
  out/liepa3/read-00000/manifest.jsonl --inventory out/liepa3/shards.json
python training/liepa3_prepare.py phon out/phon-00000.parquet phon/train-00000-of-00136.parquet \
  out/liepa3/phon-00000.jsonl --inventory out/liepa3/shards.json
```

Download the two example shards from the pinned URLs in the inventory. The preparation command verifies the shard checksum and supports exact-text exclusions with repeated `--exclude <manifest.jsonl>`. READ manifests contain resampled native audio, speaker IDs, and predicted Kirtis labels. PHON manifests contain stress decoded from the source phonetic tier, with unknown labels left unmarked. Keep the two label provenances when training.

Use READ speaker IDs in shared acoustic training. PHON supplies aligned supervision for the stress frontend and audio checker. For spontaneous clips, use audio and transcripts for alignment training, and identify individual speakers before adding clips to speaker-conditioned TTS. Retain the dialect label and original transcription for DIAL. Keep a single-speaker adaptation stage for the deployment voice. For a multi-shard run, assign stable speaker IDs globally, exclude the evaluation recording and text groups, and bound the local shard cache.

On Apple Silicon, put each training stage after `python training/mac_training_guard.py --scratch out/liepa3 --`. The guard serializes guarded jobs, lowers CPU priority, caps PyTorch Metal allocations, and checks memory pressure and disk usage. By default it requires a 14 GiB disk reserve and permits up to 4 GiB of additional disk use during one guarded job. Put resumable checkpoints on that filesystem.

With the local LIEPA-3 Piper pilot staged, compare ordinary batching with length bucketing on the same small sample:

```sh
python3 training/benchmark_mac_piper.py --output out/native-voice/mac-quick-test
```

The benchmark runs both arms serially under the Mac guard. It writes training throughput, audio padding, and matched held-out WAVs. It uses a temporary feature cache and saves no checkpoints. Use a fresh output directory and add `--bucket-first` to check the effect of run order.

The local Piper trainer also supports `--mac-alignment`. Piper's Cython search still runs on the CPU. The Mac path derives the valid lengths from the padding mask boundaries and copies both length vectors to the CPU together. To check path parity and time the alignment on Metal:

```sh
p=out/native-voice/piper
PYTHONPATH="$p/source/src:src:training" "$p/venv/bin/python" training/piper_mac_alignment.py
```

For a 64-update continuation from the local 650-update voice, choose a fresh output directory:

```sh
p=out/native-voice/piper
run=out/native-voice/mac-finetune-rerun
PYTHONPATH="$p/source/src:src:training" python3 training/mac_training_guard.py \
  --scratch "$run" --max-growth-gib 2.5 -- "$p/venv/bin/python" -u "$p/fit.py" \
  --device mps --batch 8 --steps 64 --train-limit 512 --dev-limit 24 \
  --checkpoint-every 1000 --init-ckpt "$p/expanded/voice.ckpt" \
  --vocab-manifest out/native-voice/eval/prompts-pairs-all.jsonl \
  --mac-alignment --length-bucketing --skip-before --output "$run"
```

## Listen to the same voice with two frontends

```sh
pip install piper-tts==1.9.0
hf download RobertasTa/lt_LT-reginute1-medium \
  --revision c07c92892aca8831b78a20fe4b8cdf7556c1a781 \
  --local-dir out/reginute --include '*.onnx' '*.json' '*.py' '*.tsv' SHA256SUMS
python examples/reginute_ab.py benchmarks/data/tts/lt_prompts.json out/reginute out/listening
```

The runner uses the stock Reginutė normalizer and voice. The Kirtis arm overlays contextual stress on the stock phonemes when the token and vowel-group mapping agree. File order is randomized and the key is stored outside the listener folder. Use `--ids` for a smaller pilot and `--lexicon-db` to name the exact Kirtis lexicon used. A third arm is available via `--reference` with independently reviewed `id`, `normalized_text`, `accented_text`, and `label_source` for every selected prompt.

Separate the text annotation phase from listening. Two native Lithuanian reviewers should independently label the prompts and reconcile accepted readings before the audio comparison. Give listeners only `listen/` plus the adjudicated reference. Rate each clip for stress position and accent type separately using `1` for all scorable targets correct or `0` for one or more errors, and give naturalness a score from 1 to 5. Leave a field blank when the evidence is unclear. Copy one ratings CSV per reviewer.

```sh
python examples/score_tts_listening.py out/listening/arm-key.json reviewer-a.csv reviewer-b.csv
```

## Licenses and attribution

The original prompt pool is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with attribution to Kirtis. The schema and Kirtis example scripts are MIT. LIEPA recordings, annotations, and the derived manifest use CC BY 4.0. Attribute Vilnius University and the LIEPA project for recordings and source resources, and MEL DYNAMICS for the structured dataset, stress annotation layers, and transcript repairs. The Reginutė adapter downloads upstream artifacts separately under their own licenses. See [data and model provenance](../../../DATA_LICENSES.md).

## Find recorded words and pronunciation variants

- [Open G2P lexicon](https://huggingface.co/datasets/svogunas/g2p-lt-lexicon) contains source phoneme sequences from LIEPA-3 and EMO under CC BY 4.0. Export them with `python examples/g2p_word_manifest.py out/words.jsonl`. Each source row and its SAMPA-style phonemes are preserved. Where Kirtis can decode a stress, the accented spelling is a candidate. The lexicon primarily provides a dominant pronunciation, so collect sentence examples for competing homographs.
- [Recorded Lithuanian place names](commons_place_names.json) links to 17 individual Wikimedia Commons files, including Kelmė, Pabradė, Šilutė, Varėna, Viekšniai, Vilnius, and Žagarė. The original files are attributed to Renata3 and listed under CC BY 2.5.
- [LIEPA-3](https://clarin-repo.lt/items/0a04648e-ba4e-4e6f-9161-a2d01e8e9fdb/full) includes about 500 hours with aligned word and phoneme tiers under CC BY 4.0. [EMO](https://hdl.handle.net/20.500.11821/100) has 300 hours from 89 speakers with word and phoneme annotations, also CC BY 4.0. Use the original TextGrids to locate and crop a word in context, keeping the phrase, speaker, and neighboring words when labeling pronunciation.
- [7G](https://hdl.handle.net/20.500.11821/58) includes an isolated-word list read by seven speakers. Its academic-use listing and CC BY-NC-SA 4.0 license make it a separate source for noncommercial evaluation.

[Lingua Libre word recordings](lingua_libre_words.json) adds 18 CC0 clips, including `alus`, `arklys`, `duona`, `kalba`, `vanduo`, and `vyras`.

## Use source pronunciations and screen stress contrasts

Resolve exact sentence occurrences first, then consult corpus and G2P word variants. This mode reports uncertainty when attestations disagree or the written word is a homograph Kirtis knows (its grammar-based list or `lexical_homographs.json`) and has no exact sentence match. A single word-level value is still a source candidate.

```sh
python examples/tts_manifest.py my-text.jsonl out/source-pronunciation.jsonl \
  --reference-corpus out/liepa.jsonl --pronunciation-lexicon out/words.jsonl
```

Build same-text pairs from only the chosen source split. A pair holds the source recording locator, the attested accent, and one controlled change to either lexical stress position or accent type. Multiple readings attested for the same source sentence exclude that sentence from pair construction. The source markers can be noisy, and the synthetic alternatives can be legitimate in another context. Treat every pair as a candidate.

```sh
python examples/tts_contrast.py build out/liepa.jsonl out/pairs.jsonl --split train --kind stress_position
python examples/tts_contrast.py render out/pairs.jsonl out/reginute out/pair-audio
```

The audio checker uses [ltstress](https://github.com/rzajanckauskas/lt-stress-detector) with a CTC aligner and a separate acoustic model. It compares both waveforms against the **same** expected source pronunciation. A supported pair has an acoustically matched reference and a detected mismatch in the intended dimension and at the intended occurrence. Alignment failures, unmapped targets, weak evidence, and contrasts the voice failed to realize are kept for review. The detector was trained on LIEPA and its pitch-accent judgments are less reliable on synthetic speech. Use a separate speaker and prompt set for calibration and human validation.

In a pilot of 24 pairs rendered with the Reginutė voice, the checker supported 3 of 12 stress-position contrasts and 0 of 12 accent-type contrasts. Five of the 24 had too little evidence or could not be aligned. This describes the voice and checker together, not TTS accuracy, and it is too small to rely on. Native listening scores are pending.

```sh
pip install 'torch==2.8.0' 'torchaudio==2.8.0' 'transformers==5.5.0' \
  'ltstress @ git+https://github.com/rzajanckauskas/lt-stress-detector@f6d32231bf2cceeeeaa04f9e200857769f167d96'
hf download renaldux/lt-stress-detector --revision dfedb271b052c2ba336d0ebbdb005d1ca0ac70a5 \
  --local-dir out/stress-detector
hf download sammy786/wav2vec2-xlsr-lithuanian --revision 184be031ec84ea1c93ef0d2394f879c22533f411 \
  --include '*.json' pytorch_model.bin --local-dir out/aligner
python examples/tts_contrast.py check --rendered out/pair-audio/rendered.jsonl out/screened.jsonl \
  --stress-model out/stress-detector --align-model out/aligner
```

For existing audio, pass `--recordings` with JSONL entries containing `id`, `audio_path`, and independently specified accented `text`. For TTS training, use human-confirmed audio and paired source text for supervised fine-tuning. Use screened pairs as pronunciation preference candidates when the base model supports that training objective. Keep synthetic alternates out of the supervised positives and keep development/test speakers and prompts outside training.
