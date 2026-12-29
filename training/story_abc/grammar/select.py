import collections
import csv
import json
import re

from kirtis.phonology import normalize_kirtis, strip_kirtis
from kirtis.tts import pronunciation_record
from kirtis.tts_input import piper_phonemes

mapping = json.load(open('../../../../../../../voice-mapping.json'))
annotations = {r['id']: r for r in map(json.loads, open('../annotations.jsonl'))}


def norm(t):
    return ' '.join(re.findall(r'\w+', t.lower()))


groups = collections.defaultdict(list)
for r in csv.DictReader(open('../context.csv', encoding='utf-8-sig')):
    groups[r['form'], r['target']].append(r)
assert len(groups) == 191
cases = []
tests = json.load(open('../rain.json'))
train = json.load(open('set.json'))
base = {norm(t) for _, t, p in train[32:]}


def pref(r):
    return (
        not r['contextual_sense'],
        norm(r['sentence']) in base,
        r['source'] != 'current',
        len(r['sentence']),
    )


for (word, target), opts in groups.items():
    r = min(opts, key=pref)
    a = annotations[r['record']]
    t = r['sentence'].lower()
    if a['role'] == 'evaluation':
        i = int(r['record'][-2:])
        forms = [w['target'] for w in a['target']]
    else:
        forms = a['target'] if isinstance(a['target'], list) else a['target'].split()
        forms = [w.lower().strip('.,!?') for w in forms]
        it = iter(forms)
        marked = re.sub(r'\w+', lambda m, it=it: next(it), t)
        assert strip_kirtis(marked) == t, t
        ph = piper_phonemes(pronunciation_record(t, marked, source='original'))
        ids = [1, 0, *(u for ch in ph for u in (mapping[ch], 0)), 2]
        i = next((j for j, z in enumerate(tests) if t == z[0] and ids == z[1]), len(tests))
        if i == len(tests):
            tests.append([t, ids, ph, marked])
    j = int(r['word_index_zero_based'])
    assert normalize_kirtis(forms[j].lower()) == target
    cases.append(
        dict(
            form=word,
            target=target,
            record=r['record'],
            line=i,
            idx=j,
            context=t,
            source=r['provenance'],
            meaning=r['contextual_sense'],
            prior_overlap=norm(t) in base,
        )
    )
exclude = {norm(t) for t, *_ in tests}
keep = [i for i, (_, t, _) in enumerate(train) if i >= 32 and norm(t) not in exclude]
print(
    len(keep),
    len(tests),
    len(set(t for t, *_ in tests)),
    max(len(t) for t, *_ in tests),
    sum(r['prior_overlap'] for r in cases),
)
for name, obj in [('cases', cases), ('keep', keep), ('test', tests)]:
    json.dump(obj, open(name + '.json', 'w'), ensure_ascii=False)
