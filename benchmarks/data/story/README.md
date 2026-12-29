# Kur dingo balsai?

Version 1 uses one original story in 34 utterances. Keep the line order, punctuation and duplicates. The text test uses five pairs from the adjacent curated_adversarial.json file in new contexts. Lines 1/2 contrast an adjective and a floor, 7/6 singular and plural sons, 13/32 a house and homeward motion, 14/15 possession and belief, 25/24 one language and multiple languages. Only those ten tokens have curated targets. Other marks in clock.predictions.jsonl are provisional Kirtis v2 predictions. Do not treat detector agreement with a prediction as independent evidence of correctness.

From the repo root, with the neural dependencies installed, run

    PYTHONPATH=src python benchmarks/data/story/check_model.py Algimantas/kirtis-v2
    python benchmarks/data/story/story_coverage.py

The second command accepts the private fullph/set.json as an optional argument and writes a local backlog.csv. It skips 32 dev clips and chooses the shortest available training sentence for each missing lowercase surface form. Do not publish the source contexts or use them as a held-out test. The inventory includes inflections and proper names. It is not a dictionary.

For audio regression, synthesize clock.txt once per line as s00.wav through s33.wav. Preserve failed takes. Use the same speaker and seed. Lines 8/9 test question versus exclamation. Lines 29/30 test a call and a slower response with identical punctuation. Score these by listening separately from lexical accent. Native review is pending. Keep this story out of training and reserve fresh stories for blind comparisons after tuning.
