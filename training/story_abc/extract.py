import json

import numpy as np
import parselmouth as pm
import soundfile as sf

rows = json.load(open('../set.json'))
times = json.load(open('../times.json'))
out = {}
for i, (k, _t, _ids) in enumerate(rows):
    x, r = sf.read('../../../../../long/audio/' + k + '.flac')
    p = pm.Sound(x, r).to_pitch(0.01, 75, 440)
    f = p.selected_array['frequency']
    ok = f > 0
    if not ok.any():
        continue
    pitch = np.log(f[ok])
    pitch -= np.median(pitch)
    h = r // 100
    e = np.log(1e-5 + np.sqrt(np.mean(x[: len(x) // h * h].reshape(-1, h) ** 2, axis=1)))
    e -= np.percentile(e, 75)
    out[k] = [p.xs()[ok].tolist(), pitch.tolist(), e.tolist(), times[k]]
    if i % 250 == 0:
        print(i, flush=True)
json.dump(out, open('features.json', 'w'))
