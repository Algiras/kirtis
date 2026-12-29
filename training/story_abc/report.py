import collections
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

lines = Path('clock.txt').read_text().splitlines()
clips = []
with open('comparison.csv', 'w', encoding='utf-8-sig') as out:
    w = csv.writer(out)
    w.writerow(
        [
            'model',
            'strict',
            'optional',
            'reject_context',
            'review',
            'curated',
            'joint_multi',
            'asr_exact',
            'duration',
            'missing',
        ]
    )
    for folder in ['.', 'new', 'google']:
        d = Path(folder)
        rows = list(csv.DictReader(open(d / 'words.csv', encoding='utf-8-sig')))
        assert len(rows) == 165
        c = collections.Counter(w['contextual'] for w in rows)
        hits = sum(w['gate'] == 'accept' and w['source'] == 'curated contrast' for w in rows)
        joint = sum(
            w['gate'] == 'accept' and w['prominence'] == 'match' and w['multisyllable'] == 'True'
            for w in rows
        )
        import re

        def words(s):
            return re.findall(r'\w+', s.lower())

        heard = json.load(open(d / 'heard.json'))
        exact = sum(words(t) == words(heard[f's{i:02}']) for i, t in enumerate(lines))
        missing = [i + 1 for i in range(34) if not heard[f's{i:02}'].strip()]
        w.writerow(
            [
                folder,
                c['accept'],
                c['optional_unstressed'],
                c['reject'],
                c['review'],
                hits,
                joint,
                exact,
                sf.info(d / 'clock.wav').duration,
                missing,
            ]
        )
        print(
            folder,
            [
                (w['target'], w['detected'])
                for w in rows
                if w['source'] == 'curated contrast' and w['gate'] != 'accept'
            ],
        )
for i in [7, 8, 13, 14, 28, 29]:
    for d in ['.', 'new', 'google']:
        x, r = sf.read(Path(d) / f's{i:02}.wav')
        assert r == 24000
        clips.extend([x, np.zeros(11520)])
    clips.append(np.zeros(14000))
sf.write('dialogue.wav', np.concatenate(clips), 24000)
