import collections
import csv
import json
from pathlib import Path

import numpy as np
import parselmouth as pm
import soundfile as sf

out = csv.writer(open('contours.csv', 'w'))
out.writerow(
    ['model', 'line', 'word', 'accent', 'duration_ms', 'f0_20', 'f0_50', 'f0_80', 'rms_db']
)
for folder in ['.', 'new', 'google']:
    d = Path(folder)
    if not (d / 'words.csv').exists():
        continue
    rows = list(csv.DictReader(open(d / 'words.csv', encoding='utf-8-sig')))
    print(
        folder,
        collections.Counter(w['gate'] for w in rows),
        collections.Counter(w['contextual'] for w in rows),
    )
    edges = json.load(open(d / 'edges.json'))
    for i in range(34):
        k = f's{i:02}'
        x, r = sf.read(d / (k + '.wav'))
        p = pm.Sound(x, r).to_pitch(0.01, 75, 440)
        f = p.selected_array['frequency']
        ts = p.xs()
        words = [w for w in rows if int(w['line']) == i + 1]
        for w, a, b in zip(words, edges[k], edges[k][1:], strict=False):
            mask = (ts > a) & (ts < b) & (f > 0)
            freq = (
                list(
                    np.round(
                        np.interp(a + (b - a) * np.array([0.2, 0.5, 0.8]), ts[mask], f[mask]), 1
                    )
                )
                if mask.sum() > 2
                else [''] * 3
            )
            db = round(10 * np.log10(1e-10 + np.mean(x[int(r * a) : int(r * b)] ** 2)), 1)
            out.writerow([folder, i + 1, w['word'], w['target'], round((b - a) * 1000), *freq, db])
            if i in (7, 8):
                print(i + 1, freq, db)
