import collections
import csv
import html
import json
import re
from functools import lru_cache
from pathlib import Path

from regression import check

from kirtis.audio.stress_gate import evaluate_take, expectations
from kirtis.phonology import normalize_kirtis, stress_of, strip_kirtis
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


cases = json.load(open('cases.json'))
local = read('allreport.jsonl')
google = {**read('../../google/report.jsonl'), **read('google/report.jsonl')}
assert len(local) == len(google) == 205
ours = check(cases, local)
refs = check(cases, google)
records = []
for w in ours:
    for a, b in zip(ours[w], refs[w], strict=True):
        assert (a['idx'], a['line']) == (b['idx'], b['line'])
        records.append(
            dict(
                **a,
                google=b['heard'],
                google_status=b['status'],
                google_reason=b['reason'],
                agreement=agreement(a, b),
            )
        )


def table(rows, name):
    with open(name, 'w', encoding='utf-8-sig', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print(name, collections.Counter(r['agreement'] for r in rows))
    print('against targets', collections.Counter((r['status'], r['google_status']) for r in rows))


table(records, 'google-94.csv')
print(
    'all agree',
    sum(all(r['agreement'] == 'same accent' for r in records if r['form'] == w) for w in ours),
)
for r in records:
    if r['meaning']:
        print(r['target'], r['heard'], r['google'], r['agreement'])
story = []
for i in range(34):
    key = f's{i:02}'

    def hits(report, key=key):
        report = report[key]
        return evaluate_take(expectations(key, [w['word'] for w in report['words']]), report)[
            'words'
        ]

    for a, b in zip(hits(local), hits(google), strict=True):
        assert normalize_kirtis(a['expected'].lower()) == normalize_kirtis(b['expected'].lower())

        def fmt(v):
            return dict(heard=v['heard'] or '', status=v['decision'])

        story.append(
            dict(
                line=i + 1,
                index=a['index'],
                target=a['expected'],
                **fmt(a),
                google=b['heard'],
                google_status=b['decision'],
                agreement=agreement(fmt(a), fmt(b)),
            )
        )
table(story, 'google-story.csv')
head = Path('regression.html').read_text().split('<article')[0]
with open('compare.html', 'w') as f:
    print(head.replace('94 Lithuanian forms', '94 forms · Kirtis and Google'), file=f)
    for word in sorted(
        ours,
        key=lambda w: (all(r['agreement'] == 'same accent' for r in records if r['form'] == w), w),
    ):
        rs = [r for r in records if r['form'] == word]
        e = html.escape
        print(
            f'<article data-word="{e(word)}"><details><summary><b>{e(word)}</b> · {sum(r["agreement"] == "same accent" for r in rs)}/{len(rs)} agree</summary>',
            file=f,
        )
        for r in rs:
            t = r['context']
            m = list(re.finditer(r'\w+', t))[r['idx']]
            print(
                f"<p>{e(t[: m.start()])}<mark>{e(r['target'])}</mark>{e(t[m.end() :])}</p><small>{e(r['meaning'] or 'Provisional')} · {r['agreement']}</small>",
                file=f,
            )
            for label, key, prefix in [('Grammar', 'heard', ''), ('Google', 'google', 'google/')]:
                print(
                    f"<b>{label}</b> · {e(r[key])}<audio controls preload=none src='{prefix}{r['audio']}'></audio>",
                    file=f,
                )
        print('</details></article>', file=f)
