import csv
import json
import re
from collections import defaultdict

from kirtis.phonology import normalize_kirtis, strip_kirtis

readings = defaultdict(set)
occ = []
roles = {
    (1, 'aukštas'): 'adjective, tall',
    (2, 'aukštas'): 'noun, floor',
    (7, 'sūnus'): 'nominative singular',
    (6, 'sūnus'): 'accusative plural',
    (13, 'namo'): 'genitive singular, house',
    (32, 'namo'): 'adverb, homeward',
    (14, 'mano'): 'possessive, my',
    (15, 'mano'): 'verb, thinks',
    (25, 'kalbos'): 'genitive singular',
    (24, 'kalbos'): 'nominative plural',
}
skip = []
for x in map(json.loads, open('annotations.jsonl')):
    if x['group'] in ('rain_variants', 'matched_variants'):
        forms = (
            [w['target'] if isinstance(w, dict) else w for w in x['target']]
            if isinstance(x['target'], list)
            else x['target'].split()
        )
    elif x['role'] == 'evaluation':
        forms = [w['target'] for w in x['target']]
    elif isinstance(x['target'], list):
        forms = x['target']
    else:
        forms = x['target'].split()
    ws = re.findall(r'\w+', x['text'].lower())
    if len(forms) != len(ws):
        skip.append(x['id'])
        continue
    for j, (plain, marked) in enumerate(zip(ws, forms, strict=False)):
        marked = normalize_kirtis(marked.strip(',.!?').lower())
        if strip_kirtis(marked) != plain:
            skip.append([x['id'], j])
            continue
        role = (
            roles.get((int(x['target'][j]['line']), plain), '') if x['role'] == 'evaluation' else ''
        )
        detected = x['target'][j]['detected'] if x['role'] == 'evaluation' else ''
        occ.append(
            [
                plain,
                marked,
                x['id'],
                j,
                x['group'],
                x['role'],
                role,
                'curated contrast' if role else 'provisional',
                detected,
                x['text'],
            ]
        )
        if marked != plain:
            readings[plain].add(marked)
with open('context.csv', 'w', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(
        [
            'form',
            'target',
            'record',
            'word_index_zero_based',
            'source',
            'split',
            'contextual_sense',
            'provenance',
            'heard',
            'sentence',
            'other_observed_predictions',
        ]
    )
    for row in sorted(occ):
        plain, mark = row[:2]
        if len(readings[plain]) > 1 or row[6]:
            w.writerow(row + [' / '.join(sorted(readings[plain] - {mark}))])
print(
    'multi',
    sum(len(r) > 1 for r in readings.values()),
    'occ',
    len(occ),
    'skipped',
    len(skip),
    skip[:4],
)
print({k: sorted(readings[k]) for k in ['mano', 'aukštas', 'kalbos', 'sūnus', 'namo']})
