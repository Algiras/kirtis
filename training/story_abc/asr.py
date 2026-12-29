import json

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import pipeline

p = pipeline(
    'automatic-speech-recognition',
    model='openai/whisper-large-v3-turbo',
    device=0,
    dtype=torch.float16,
)
a = [json.loads(line) for line in open('inputs.jsonl')]
out = {}
for j in range(0, len(a), 4):
    b = a[j : j + 4]
    xs = [resample_poly(sf.read(x['audio_path'], dtype='float32')[0], 2, 3) for x in b]
    pred = p(
        xs, batch_size=4, generate_kwargs={'language': 'lt', 'task': 'transcribe', 'num_beams': 5}
    )
    for x, s in zip(b, pred, strict=False):
        out[x['id']] = s['text']
json.dump(out, open('heard.json', 'w'), ensure_ascii=False)
