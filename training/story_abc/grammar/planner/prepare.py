import dataclasses
import gzip
import json
import re
from pathlib import Path

import torch

from kirtis.context_planner import plan_sentence
from kirtis.morphology import MorphLexicon
from kirtis.tts import pronunciation_record
from kirtis.tts_input import piper_phonemes

# Runs the start of features.py, cut at a line of its source. Changing that line there needs a change here.
exec(open('features.py').read().split("rows = json.load")[0])
lex = MorphLexicon()
out = Path('planner')
mapping = json.load(open('../../../../../../../voice-mapping.json'))
plans = torch.load('plans.pt', weights_only=True)
for ri, sj, v in json.load(gzip.open('edits.gz')):
    plans[ri][sj, 11:74] = torch.tensor(v)
tests = json.load(open('test.json'))
order = sorted(range(34, len(tests)), key=lambda i: float(plans[2400 + i][-1, 1]))
json.dump(order, open(out / 'order.json', 'w'))
changed = []
controls = json.load(open('../controls.json'))
for i, (t, p, ph, m) in enumerate(tests):
    forms = m.translate(str.maketrans('', '', ',.?!')).split()
    ds = plan_sentence(t, forms, tags[t], lex)  # noqa: F821
    if not any(d.original != d.marked for d in ds):
        continue
    for d in ds:
        if d.original == d.marked:
            continue
        changed.append(dict(line=i, **dataclasses.asdict(d)))
        tags[t][d.index][1:] = [d.pos, d.features]  # noqa: F821
    it = iter(ds)
    mark = re.sub(r'\w+', lambda m, it=it: next(it).marked, t)
    ph = piper_phonemes(pronunciation_record(t, mark, source='original'))
    p = [1, 0, *(u for ch in ph for u in (mapping[ch], 0)), 2]
    tests[i] = [t, p, ph, mark]
    c = controls.get(str(i + 1), {})
    pred = torch.from_numpy(plan(t, p, c=c))  # noqa: F821
    plans[2400 + i] = torch.cat([pred, context(t, p, c)], 1)  # noqa: F821
json.dump(changed, open(out / 'changes.json', 'w'), ensure_ascii=False)
print(len(changed), len(set(d['line'] for d in changed)))
torch.save(plans[2400:], out / 'plans.pt')
json.dump(tests, open(out / 'test.json', 'w'))
with open(out / 'all.jsonl', 'w') as f:
    for i, (_t, _p, _ph, m) in enumerate(tests):
        k = f's{i:02}' if i < 34 else f'p{i}'
        print(
            json.dumps(
                dict(
                    id=k,
                    audio_path=k + '.wav',
                    text=' '.join(m.translate(str.maketrans('', '', ',.?!')).split()),
                )
            ),
            file=f,
        )
