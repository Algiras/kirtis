import collections
import csv
import json
import random
import tarfile
from pathlib import Path

from kirtis.morphology import MorphLexicon
from kirtis.phonology import normalize_kirtis as norm
from kirtis.phonology import strip_kirtis
from kirtis.tts import pronunciation_record

lex = MorphLexicon()
out = Path('correction')
reviews = list(csv.DictReader(open(out / 'review.csv', encoding='utf-8-sig')))
errors = [
    r for r in reviews if r['decision'] in ('google', 'neither') and int(r['attestations']) >= 3
]
forms = {norm(r['kirtis']) for r in errors}
tags = {t.lower(): ts for t, ts in map(json.loads, open('tags.jsonl'))}


def sig(m):
    w = strip_kirtis(m)
    d = lex.lookup(w) or {}
    v = next((v for v in d.get('variants', []) if norm(v['form'].lower()) == norm(m)), None)
    if not v or not v['sigs'] or v['count'] < 3:
        return None
    p, f, n = v['sigs'][0]
    token = pronunciation_record(w, m, source='native')['tokens'][0]
    return (
        p,
        f.get('Case'),
        f.get('Number'),
        len(token['syllables']),
        token['stress_syllable'],
        token['accent'],
    )


patterns = {sig(m) for m in forms}
patterns.discard(None)
rows = json.load(open('set.json'))
marks = dict(map(json.loads, open('../marks.jsonl')))
keep = json.load(open('keep.json'))
random.Random(37).shuffle(keep)
focus = {}
similar = {}
words = collections.Counter()
for i in keep:
    k, t, p = rows[i]
    ts = tags[t.lower()]
    for j, m in enumerate(marks[k]):
        if norm(m) in forms:
            focus.setdefault(i, []).append(j)
            words[m] += 1
        elif len(m) > 3 and sig(m) in patterns:
            similar.setdefault(i, []).append(j)
idx = list(focus) + [i for i in similar if i not in focus]
print(len(focus), len(idx), len(patterns), words, flush=True)
idx = idx[:160] + [i for i in keep if i not in idx[:160]][:96]
assert len(idx) == len(set(idx)) == 256
sub = list(range(32)) + idx
json.dump(sub, open(out / 'indices.json', 'w'))
json.dump(
    {str(z): focus.get(i, similar.get(i, [])) for z, i in enumerate(sub) if z >= 32},
    open(out / 'boost.json', 'w'),
)
json.dump([rows[i] for i in sub], open(out / 'set.json', 'w'))
json.dump(list(range(32, len(sub))), open(out / 'keep.json', 'w'))
times = json.load(open('../times.json'))
json.dump({rows[i][0]: times[rows[i][0]] for i in sub}, open(out / 'times.json', 'w'))
with open(out / 'native.jsonl', 'w') as f:
    for z, i in enumerate(sub):
        k = rows[i][0]
        if z >= 32:
            print(
                json.dumps(dict(id=str(z), audio_path=k + '.flac', text=' '.join(marks[k]))), file=f
            )
for j in range(0, len(sub), 48):
    with tarfile.open(out / f'seg{j:03}.tar', 'w') as f:
        for i in sub[j : j + 48]:
            k = rows[i][0]
            f.add('../../../../../../../long/audio/' + k + '.flac', k + '.flac')
