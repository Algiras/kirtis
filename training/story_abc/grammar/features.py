import json
import sys

import torch

from kirtis.audio.phrase import phrases

sys.path.insert(0, '../..')
# Runs the start of ../plans.py, cut at a line of its source. Changing that line there needs a change here.
exec(open('../plans.py').read().split('dev, tr = ')[0].replace("'abc.pt'", "'../../abc.pt'"))
exec('def plan(' + open('../plans.py').read().split('def plan(')[1].split('train = [')[0])
tags = {t.lower(): ts for t, ts in map(json.loads, open('tags.jsonl'))}
pos = 'NOUN VERB ADJ ADV PRON PROPN NUM DET ADP CCONJ SCONJ AUX PART INTJ'.split()
morph = 'Case=Nom Case=Gen Case=Dat Case=Acc Case=Ins Case=Loc Case=Voc Number=Sing Number=Plur Gender=Masc Gender=Fem Mood=Imp Mood=Ind VerbForm=Inf VerbForm=Part Person=1 Person=2 Person=3 Tense=Past Tense=Pres Tense=Fut'.split()


def context(t, p, c):
    q = tags[t.lower()]
    f = phrases(t, c.get('focus', []))
    assert len(q) == len(f)
    x, ph, _, spans = encode(t, p)  # noqa: F821
    features = []
    for i, lo, h in spans:
        a = f[i]
        u = next((k + 1 for k in range(i - 1, -1, -1) if f[k]['boundary']), 0)
        v = next(k for k in range(i, len(f)) if f[k]['boundary'])
        vec = [
            float(q[j][1] == w) if 0 <= j < len(q) else 0 for j in (i - 1, i, i + 1) for w in pos
        ]
        vec += [m in q[i][2].split('|') for m in morph]
        vec += [
            a['dependent'],
            a['assimilation'],
            a['question'] == 'polar',
            a['question'] == 'wh',
            t.endswith('!'),
            i == u,
            i == v,
            i == len(q) - 1,
            (i - u) / max(1, v - u),
            a['focus'],
            lo == 0,
            h == 1,
        ]
        features.append(vec)
    return torch.tensor(features, dtype=torch.float)


rows = json.load(open('set.json'))
test = json.load(open('test.json'))
native = torch.load('../plans.pt', weights_only=True)
controls = json.load(open('../controls.json'))
plans = []
for i, (t, p) in enumerate([(t, p) for k, t, p in rows] + [(t, p) for t, p, *_ in test]):
    c = controls.get(str(i - len(rows) + 1), {})
    pred = torch.from_numpy(plan(t, p, c=c))  # noqa: F821
    ctx = context(t, p, c)
    if 32 <= i < len(rows):
        y = native[i].clone()
        y[:, 2:9] = 0.5 * y[:, 2:9] + 0.5 * pred[:, 2:9]
    else:
        y = pred
    plans.append(torch.cat([y, ctx], 1))
torch.save(plans, 'plans.pt')
print(plans[0].shape, len(plans))
with open('probe.jsonl', 'w') as f:
    for i, (_t, _p, _ph, mark) in enumerate(test[34:], 34):
        print(
            json.dumps(
                dict(
                    id=f'p{i}',
                    audio_path=f'p{i}.wav',
                    text=' '.join(mark.translate(str.maketrans('', '', ',.?!')).split()),
                )
            ),
            file=f,
        )
