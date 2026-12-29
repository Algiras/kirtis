import json
import re

import torch

from kirtis.morphology import MorphLexicon
from kirtis.phonology import normalize_kirtis

lex = MorphLexicon()
tags = {t.lower(): ts for t, ts in map(json.loads, open('tags.jsonl'))}
pos = 'NOUN VERB ADJ ADV PRON PROPN NUM DET ADP CCONJ SCONJ AUX PART INTJ'.split()
morph = 'Case=Nom Case=Gen Case=Dat Case=Acc Case=Ins Case=Loc Case=Voc Number=Sing Number=Plur Gender=Masc Gender=Fem Mood=Imp Mood=Ind VerbForm=Inf VerbForm=Part Person=1 Person=2 Person=3 Tense=Past Tense=Pres Tense=Fut'.split()
rows = json.load(open('set.json'))
marks = dict(map(json.loads, open('../marks.jsonl')))
tests = json.load(open('test.json'))
plans = torch.load('plans.pt', weights_only=True)
edits = []
changes = []
for n, (t, words) in enumerate(
    [(t, marks[k]) for k, t, p in rows]
    + [(t, re.sub('[.,?!]', '', m).split()) for t, p, h, m in tests]
):
    q = [r.copy() for r in tags[t.lower()]]
    for i, ((plain, up, feats), word) in enumerate(zip(q, words, strict=True)):
        d = lex.lookup(plain)
        if not d or not d['is_homograph']:
            continue
        options = [
            s
            for v in d['variants']
            if normalize_kirtis(v['form'].lower()) == normalize_kirtis(word.lower())
            for s in v['sigs']
        ]
        if not options:
            continue
        if len({s[0] for s in options}) == 1:
            u = options[0][0]
            attrs = dict(x.split('=', 1) for x in feats.split('|') if '=' in x) if up == u else {}
            for key in ['Case', 'Number', 'Gender', 'VerbForm', 'Person', 'Tense', 'Mood']:
                vals = {s[1].get(key) for s in options}
                if len(vals) == 1 and None not in vals:
                    attrs[key] = next(iter(vals))
            q[i] = [plain, u, '|'.join(k + '=' + v for k, v in attrs.items())]
            if up != u or set(feats.split('|')) != set(q[i][2].split('|')):
                changes.append([n, i, word, up, feats, *q[i][1:]])
    plan = plans[n]
    ids = plan[:, 10].int().cumsum(0) - plan[:, 10].int()
    assert ids[-1] == len(q) - 1
    for j, idx in enumerate(ids.tolist()):
        v = [
            int(q[k][1] == w) if 0 <= k < len(q) else 0
            for k in (idx - 1, idx, idx + 1)
            for w in pos
        ] + [int(m in q[idx][2].split('|')) for m in morph]
        if plan[j, 11:74].tolist() != v:
            edits.append([n, j, v])
json.dump(edits, open('edits.json', 'w'))
json.dump(changes, open('changes.json', 'w'), ensure_ascii=False)
print(len(edits), len(changes))
