import csv
import gzip
import json
import re
from pathlib import Path

import torch

from kirtis.morphology import MorphLexicon
from kirtis.phonology import normalize_kirtis as norm
from kirtis.tts import pronunciation_record
from kirtis.tts_input import piper_phonemes

# Runs the start of features.py, cut at a line of its source. Changing that line there needs a change here.
exec(open('features.py').read().split("rows = json.load")[0])
out = Path('correction')
mapping = json.load(open('../../../../../../../voice-mapping.json'))
plans = torch.load('plans.pt', weights_only=True)
for ri, sj, v in json.load(gzip.open('edits.gz')):
    plans[ri][sj, 11:74] = torch.tensor(v)
ids = json.load(open(out / 'indices.json'))
tests = json.load(open('test.json'))
lines = set()
changed = []
for r in csv.DictReader(open(out / 'review.csv', encoding='utf-8-sig')):
    i = int(r['line'])
    lines.add(i)
    if (
        i < 34
        or r['decision'] == 'review'
        or int(r['attestations']) < 3
        or norm(r['target']) == norm(r['kirtis'])
    ):
        continue
    t, p, ph, m = tests[i]
    k = int(r['idx'])
    w = r['kirtis']
    d = MorphLexicon().lookup(r['form'])
    v = next(x for x in d['variants'] if norm(x['form'].lower()) == norm(w))
    tags[t][k][1] = v['sigs'][0][0]  # noqa: F821
    tags[t][k][2] = '|'.join(a + '=' + b for a, b in v['sigs'][0][1].items())  # noqa: F821
    words = m.translate(str.maketrans('', '', ',.?!')).split()
    words[k] = w
    it = iter(words)
    mark = re.sub(r'\w+', lambda m, it=it: next(it), t)
    ph = piper_phonemes(pronunciation_record(t, mark, source='original'))
    p = [1, 0, *(u for ch in ph for u in (mapping[ch], 0)), 2]
    tests[i] = [t, p, ph, mark]
    pred = torch.from_numpy(plan(t, p))  # noqa: F821
    plans[2400 + i] = torch.cat([pred, context(t, p, {})], 1)  # noqa: F821
    changed.append([i, k, r['target'], w])
json.dump(changed, open(out / 'changes.json', 'w'), ensure_ascii=False)
print(len(lines), changed)
torch.save([plans[i] for i in ids] + plans[2400:], out / 'plans.pt')
json.dump(tests, open(out / 'test.json', 'w'))
json.dump(sorted(lines), open(out / 'lines.json', 'w'))
with open(out / 'probe.jsonl', 'w') as f:
    for i in sorted(lines):
        if i < 34:
            continue
        print(
            json.dumps(
                dict(
                    id=f'p{i}',
                    audio_path=f'p{i}.wav',
                    text=' '.join(tests[i][3].translate(str.maketrans('', '', ',.?!')).split()),
                )
            ),
            file=f,
        )
