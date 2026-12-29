import collections
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from regression import check

from kirtis.audio.stress_gate import evaluate_take, expectations
from kirtis.phonology import normalize_kirtis, stress_of, strip_kirtis
from kirtis.phonology import normalize_kirtis as norm
from kirtis.tts import pronunciation_record


@lru_cache(None)
def location(s):
    if not s or stress_of(s) is None:
        return None
    return pronunciation_record(strip_kirtis(s), s, source='comparison')['tokens'][0][
        'stress_syllable'
    ]


def agreement(x, y):
    if x['status'] == 'review' or y['status'] == 'review':
        return 'uncertain'
    a, b = [normalize_kirtis(z['heard'].lower()) for z in [x, y]]
    if not a or not b:
        return 'uncertain'
    i, j = location(a), location(b)
    if i is None or j is None:
        return 'unmarked'
    if a == b:
        return 'same accent'
    if i == j:
        return 'different pitch accent'
    return 'different syllable'


def read(file):
    return {r['id']: r for r in map(json.loads, open(file))}


def lookup(k):
    return f's{k:02}' if k < 34 else f'p{k}'


def flatten(d):
    return {(w['line'], w['idx']): w for group in d.values() for w in group}


cases = json.load(open('cases.json'))
before = read('../allreport.jsonl')
after = read('allreport.jsonl')
fixed = read('fixed-report.jsonl')
google = {**read('../../../google/report.jsonl'), **read('../google/report.jsonl')}
assert len(before) == len(google) == len(after) == 205 and len(fixed) == 16
assert not any(r.get('error') for r in [*after.values(), *fixed.values()])
original = flatten(check(cases, before))
prior_labels = flatten(check(cases, {**after, **fixed}))
refs = flatten(check(cases, google))
changes = {(r['line'], r['index']): r for r in json.load(open('changes.json'))}
manual = {
    (int(r['line']), int(r['idx'])): r
    for r in csv.DictReader(open('../correction/checked.csv', encoding='utf-8-sig'))
    if r['strong'] == 'True'
}
assert len(manual) == 29
updated = [
    dict(c, target=changes.get((c['line'], c['idx']), {}).get('marked', c['target'])) for c in cases
]
# Keep original pairs even if two revised inputs now request the same accent.

same = {}
for k in after:
    x = Path(k + '.wav').read_bytes()
    y = Path('../' + k + '.wav').read_bytes()
    same[k] = hashlib.sha256(x).digest() == hashlib.sha256(y).digest()
print('identical', sum(v for k, v in same.items() if k.startswith('s')), sum(same.values()))
rows = []
for c in updated:
    i, j = c['line'], c['idx']
    key = i, j
    name = lookup(i)
    old = original[key]
    f = prior_labels[key]
    g = refs[key]
    raw = after[name]
    w = raw['words'][j]
    assert norm(w['word'].lower()) == norm(c['target'].lower()), (i, j, w, c)
    hit = evaluate_take(expectations(name, [z['word'] for z in raw['words']]), raw)['words'][j]
    new = dict(heard=hit['heard'] or '', status=hit['decision'])
    target = manual[key]['kirtis'] if key in manual else c['target']

    def match(r, target=target):
        if r['status'] == 'review':
            return 'review'
        return 'yes' if norm(r['heard'].lower()) == norm(target.lower()) else 'no'

    rows.append(
        dict(
            form=c['form'],
            line=i,
            index=j,
            previous_target=old['target'],
            planned=c['target'],
            assessment=target,
            reviewed=key in manual,
            reason=changes.get(key, {}).get('reason', 'preserved'),
            before=old['heard'],
            new=new['heard'],
            google=g['heard'],
            before_hit=match(old),
            new_hit=match(new),
            google_hit=match(g),
            old_gate=old['status'],
            old_label_gate=f['status'],
            new_gate=new['status'],
            prior_google=agreement(old, g),
            new_google=agreement(new, g),
            file=name + '.wav',
            identical=same[name],
            context=c['context'],
        )
    )
assert len(rows) == 191 and len({r['form'] for r in rows}) == 94
with open('readings.csv', 'w', encoding='utf-8-sig', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
for field in ['old_gate', 'old_label_gate', 'new_gate', 'prior_google', 'new_google']:
    print(field, collections.Counter(x[field] for x in rows))
for group in [
    rows,
    [x for x in rows if x['reviewed']],
    [x for x in rows if x['reason'] != 'preserved'],
    [
        x
        for x in rows
        if x['line'] < 34 and x['form'] in ['sūnus', 'mano', 'aukštas', 'kalbos', 'namo']
    ],
]:
    print(
        len(group),
        [sum(x[k] == 'yes' for x in group) for k in ['before_hit', 'new_hit', 'google_hit']],
    )
print(
    'all matched',
    sum(
        all(r['new_gate'] == 'accept' for r in rows if r['form'] == w)
        for w in set(r['form'] for r in rows)
    ),
)
print(
    'collapsed contrasts',
    [
        w
        for w in set(r['form'] for r in rows)
        if len(set(r['planned'] for r in rows if r['form'] == w)) == 1
    ],
)
clips = []
for r in rows:
    if r['reason'] == 'preserved':
        continue
    print(r['form'], r['before'], r['new'], r['assessment'], r['new_hit'])
    if r['form'] in ['aukštą', 'didelės', 'girdi', 'katės', 'vilniuje']:
        for path, rep in [('..', before), ('.', after), ('../google', google)]:
            x, s = sf.read(Path(path) / r['file'])
            assert s == 24000
            w = rep[lookup(r['line'])]['words'][r['index']]
            clips.extend(
                [x[max(0, int((w['t0'] - 0.4) * s)) : int((w['t1'] + 0.4) * s)], np.zeros(9600)]
            )
        clips.append(np.zeros(14000))
sf.write('contrast.wav', np.concatenate(clips), 24000)
