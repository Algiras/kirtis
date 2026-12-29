import collections
import csv
import json
import re
import sys

import torch

sys.path.insert(0, '..')
from controller import encode

from kirtis.phonology import strip_kirtis
from kirtis.tts import pronunciation_record
from kirtis.tts_input import piper_phonemes

marks = dict(map(json.loads, open('marks.jsonl')))
assert len(marks) == 2400
native = sum(torch.load('../native.pt', weights_only=True), [])
labels = json.load(open('../../../../../../long/labels.json'))
allrows = list(map(json.loads, open('extended.jsonl')))
mapping = json.load(open('../../../../../../voice-mapping.json'))
counts = collections.Counter()
with open('annotations.jsonl', 'w') as fo, open('review.csv', 'w', encoding='utf-8-sig') as file:
    w = csv.writer(file)
    w.writerow(
        ['source', 'clip', 'role', 'flags', 'seconds', 'f0_median', 'rms_db', 'text', 'path']
    )
    for i, row in enumerate(allrows):
        k = row['id']
        t = row['text']
        if row['group'] == 'SING':
            mark = marks[k]
            ids = row.pop('target')
            row['target'] = mark
            row['source'] = 'Kirtis v2 rerun, SING word times, estimated syllable boundaries'
            row['phone_ids'] = ids
            row['phones'] = labels.get(k, [None, None])[1]
            tokens = re.findall(r'\w+', t.lower())
            assert [strip_kirtis(x).lower() for x in mark] == tokens
            ms = iter(mark)
            accented = re.sub(r'\w+', lambda m, ms=ms: next(ms), t.lower())
            try:
                ph = piper_phonemes(pronunciation_record(t.lower(), accented, source='SING'))
                check = [1, 0, *(u for ch in ph for u in (mapping[ch], 0)), 2]
                if check != ids:
                    row['flags'].append('phone_disagreement')
            except (ValueError, KeyError):
                row['flags'].append('cannot_verify_phones')
            x, p, y = native[i]
            _, _, _, spans = encode(t, ids)
            assert len(y) == len(spans)
            syllables = []
            for (j, lo, h), v in zip(spans, y.tolist(), strict=False):
                a, b, _ = row['word_times'][j]
                syllables.append(
                    dict(
                        word_index=j,
                        start_s=round(a + (b - a) * lo, 4),
                        end_s=round(a + (b - a) * h, 4),
                        log_f0_relative=[round(z / 6, 4) for z in v[1:4]],
                        log_energy_relative=round(v[4], 4),
                        pause_s_capped=round(v[5] / 6, 4),
                        prominence_proxy=int(v[6]),
                    )
                )
            row['estimated_syllables'] = syllables
        if row['in_train_text'] and row['role'] != 'training':
            row['flags'].append('normalized_train_overlap')
        if row['role'] == 'evaluation':
            for word in row['target']:
                if word['gate'] != 'accept' and word['contextual'] != 'optional_unstressed':
                    row['flags'].append(word['reason'])
        flags = sorted(set(row['flags']))
        row['flags'] = flags
        counts.update(flags)
        w.writerow(
            [
                row['group'],
                k,
                row['role'],
                ','.join(flags),
                round(row['seconds'], 3),
                round(row['f0_hz_percentiles'][1], 1) if row['f0_hz_percentiles'] else '',
                round(row['rms_db'], 2),
                t,
                row['path'],
            ]
        )
        print(json.dumps(row, ensure_ascii=False), file=fo)
print(counts)
