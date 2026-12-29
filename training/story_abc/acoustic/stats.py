import collections
import csv
import json
import re
from pathlib import Path

from kirtis.audio.metrics import levenshtein_distance


def norm(t):
    return ''.join(re.findall(r'\w+', t.lower()))


lines = Path('clock.txt').read_text().splitlines()
train = set(norm(t) for _, t, p in json.load(open('set.json'))[32:])
out = []
tables = {}
for name, d in [
    ('baseline', '..'),
    ('post', '../new'),
    ('acoustic', '.'),
    ('half', 'half'),
    ('google', '../google'),
]:
    if not Path(d, 'words.csv').exists():
        continue
    rows = list(csv.DictReader(open(Path(d, 'words.csv'), encoding='utf-8-sig')))
    tables[name] = rows
    heard = json.load(open(Path(d, 'heard.json')))
    for subset in ('all', 'unseen'):
        ix = [j for j, t in enumerate(lines) if subset == 'all' or norm(t) not in train]
        rs = [r for r in rows if int(r['line']) - 1 in ix]
        c = collections.Counter(w['contextual'] for w in rs)
        out.append(
            dict(
                model=name,
                subset=subset,
                lines=len(ix),
                words=len(rs),
                strict=c['accept'],
                optional=c['optional_unstressed'],
                reject=c['reject'],
                review=c['review'],
                curated=sum(
                    r['gate'] == 'accept' and r['source'] == 'curated contrast' for r in rs
                ),
                multi=sum(r['multisyllable'] == 'True' for r in rs),
                joint=sum(
                    r['multisyllable'] == 'True'
                    and r['gate'] == 'accept'
                    and r['prominence'] == 'match'
                    for r in rs
                ),
                edits=sum(
                    levenshtein_distance(norm(lines[j]), norm(heard[f's{j:02}'])) for j in ix
                ),
                chars=sum(len(norm(lines[j])) for j in ix),
            )
        )
with open('scores.csv', 'w') as f:
    w = csv.DictWriter(f, fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
with open('contrasts.csv', 'w', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['line', 'word', 'expected', 'source', *tables])
    for group in zip(*tables.values(), strict=True):
        a = group[0]
        assert all(r['target'] == a['target'] for r in group)
        w.writerow(
            [
                a['line'],
                a['word'],
                a['target'],
                a['source'],
                *[r['detected'] + ' / ' + r['reason'] for r in group],
            ]
        )
