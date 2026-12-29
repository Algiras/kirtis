import base64
import collections
import csv
import html
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from kirtis.audio.metrics import analyze_word_acoustic_stress
from kirtis.audio.phrase import contextual, phrases
from kirtis.audio.stress_gate import evaluate_take, expectations
from kirtis.phonology import strip_kirtis

scores = {r['id']: r for r in map(json.loads, open('report.jsonl'))}


def load(k):
    p = Path(k + '.wav')
    if not p.exists():
        p = Path('../prosody/audit') / p
    y, r = sf.read(p)
    assert r == 24000 and y.std() > 0.01 and np.isfinite(y).all()
    return y


lines = Path('clock.txt').read_text().splitlines()
gold = [json.loads(s)['text'].split() for s in open('inputs.jsonl')]
edges = json.load(open('edges.json'))
heard = json.load(open('heard.json'))
assert len(scores) == len(lines) == len(edges) == len(heard)
anchors = {
    (1, 'aukštas'),
    (2, 'aukštas'),
    (7, 'sūnus'),
    (6, 'sūnus'),
    (13, 'namo'),
    (32, 'namo'),
    (14, 'mano'),
    (15, 'mano'),
    (25, 'kalbos'),
    (24, 'kalbos'),
}
tone = {8: 'Question', 9: 'Discovery', 29: 'Calling', 30: 'Echo'}
parts = []
pos = 0
rows = []
page = []
snips = []
for i, line in enumerate(lines):
    k = f's{i:02}'
    y = load(k)
    ts = edges[k]
    plan = expectations(k, gold[i])
    v = evaluate_take(plan, scores[k])
    assert len(ts) == len(plan['targets']) + 1 == len(v['words']) + 1
    x = resample_poly(y, 2, 3)
    page.append(
        f'<section><button onclick="playAt({pos},{pos + len(y) / 24000})">▶ {i + 1}</button> <b>{line}</b> {tone.get(i + 1, "")}<p>'
    )
    ctx = contextual(
        v, phrases(line, json.load(open("controls.json")).get(str(i + 1), {}).get("focus", []))
    )
    for j, d in enumerate(v['words']):
        form = d['expected']
        plain = strip_kirtis(form).lower()
        a = analyze_word_acoustic_stress(x, 16000, plain, form, ts[j], ts[j + 1])['acoustic_status']
        multi = len(plan['targets'][j]['syllables']) > 1
        anchor = (i + 1, plain) in anchors
        rows.append(
            [
                i + 1,
                j + 1,
                plain,
                form,
                'curated contrast' if anchor else 'provisional',
                d['heard'],
                d['decision'],
                d['reason'],
                a,
                multi,
                round(pos + ts[j], 3),
                line,
                heard[k],
                ctx[j],
            ]
        )
        cls = 'bad' if d['decision'] != 'accept' else 'maybe' if multi and a != 'match' else 'ok'
        page.append(
            f"""<button class="{cls}" onclick="playAt({pos + ts[j] - 0.1},{pos + ts[j + 1] + 0.1});info.textContent=this.title" title="{form} · detected {d['heard']} · {d['reason']} · prominence {a} · {ctx[j]}">{'★' if anchor else ''}{form}</button>"""
        )
    page.append('</p><small>Whisper · ' + html.escape(heard[k]) + '</small></section>')
    pause = np.zeros(10800 if i + 1 not in (8, 29) else 15500)
    parts.extend([y, pause])
    pos += (len(y) + len(pause)) / 24000
    if i + 1 in tone:
        snips.extend([y, pause])
sf.write('clock.wav', np.concatenate(parts), 24000)
sf.write('tone.wav', np.concatenate(snips), 24000)
with open('words.csv', 'w', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(
        'line index word target source detected gate reason prominence multisyllable seconds context ASR contextual'.split()
    )
    w.writerows(rows)
for group in [rows, [r for r in rows if r[9]], [r for r in rows if r[4].startswith('curated')]]:
    print(
        len(group),
        collections.Counter(r[7] for r in group),
        sum(r[6] == 'accept' and r[8] == 'match' for r in group),
    )
print(pos, [(r[3], r[5], r[8]) for r in group])
print(
    [
        (i + 1, heard[f's{i:02}'])
        for i, story_line in enumerate(lines)
        if re.findall(r'\w+', story_line.lower()) != re.findall(r'\w+', heard[f's{i:02}'].lower())
    ]
)
Path('review.html').write_text(
    Path('template.html')
    .read_text()
    .replace('AUDIO64', base64.b64encode(Path('clock.wav').read_bytes()).decode())
    .replace('CARDS', ''.join(page))
)
