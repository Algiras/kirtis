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
from kirtis.phonology import normalize_kirtis as norm


def load(p):
    return {v['id']: v for v in map(json.loads, open(p))}


before = load('../allreport.jsonl')
google = {**load('../google/report.jsonl'), **load('../../../google/report.jsonl')}
new = load('report-all.jsonl')
assert len(new) == 89
rows = list(csv.DictReader(open('review.csv', encoding='utf-8-sig')))
changed = {(i, j) for i, j, *_ in json.load(open('changes.json'))}
e = html.escape
htmlfile = open('review59.html', 'w')
print(
    """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kirtis • Accent review</title>
<style>body{max-width:980px;margin:auto;padding:20px;background:#faf7ef;color:#162a33;font:17px/1.5 system-ui}h1{font:42px Georgia}article{border-top:1px solid #ccc;padding:14px 0}.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}audio{width:100%;height:38px}small{color:#58646b}input,select{padding:10px;margin:6px;border-radius:6px}mark{background:#ffdf92}b{color:#076859}</style>
<h1>59 accent disagreements</h1>
<p>Each recording plays the full sentence. The highlighted word is the occurrence under review. Dictionary evidence is contextual. Automatic readings are estimates. Weak entries have fewer than three attestations. Unresolved cases are excluded from the correction score.</p>
<input placeholder="Find a Lithuanian word" oninput="filterRows()" id=q><select id=kind onchange="filterRows()"><option value="">All cases</option><option>Fixed</option><option>Still off</option><option>Regressed</option><option>Retained</option><option>Review</option></select>
<script>function filterRows(){for(let a of document.querySelectorAll('article'))a.hidden=!a.dataset.word.includes(q.value.toLowerCase())||!a.dataset.kind.includes(kind.value)}document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()}),true)</script>""",
    file=htmlfile,
)
short = []
for n, r in enumerate(rows):
    i = int(r['line'])
    j = int(r['idx'])
    name = r['audio'][:-4]
    m = r['kirtis']
    t = r['context']
    strong = r['decision'] != 'review' and int(r['attestations']) >= 3
    hit = new[name]['words'][j]
    heard = norm(hit.get('best_form') or '')
    ok = heard == norm(m) and hit['verdict'] in ['match', 'mismatch']
    prior = r['decision'] == 'ours'
    result = ('Retained' if ok else 'Regressed') if prior else ('Fixed' if ok else 'Still off')
    if not strong or hit['verdict'] not in ['match', 'mismatch']:
        result = 'Review'
    r.update(
        new_detected=heard,
        new_verdict=hit['verdict'],
        strong=strong,
        input_changed=(i, j) in changed,
        outcome=result,
    )
    token = list(re.finditer(r'\w+', t))[j]
    assert token.group() == r['form']
    body = e(t[: token.start()]) + '<mark>' + e(token.group()) + '</mark>' + e(t[token.end() :])
    label = (
        'Unresolved' if r['decision'] == 'review' else 'Kirtis ' + m + ('' if strong else ' (weak)')
    )
    print(
        f"""<article data-word="{r['form']}" data-kind="{result}"><b>{n + 1} · {e(label)} · {result}</b>
 <p>{body}</p><small>{e(r['reason_context'])} · {'Revised input' if (i, j) in changed else 'Same input'}</small><div class=row>""",
        file=htmlfile,
    )
    for title, base, report in [
        ('Before', '..', before),
        ('Tuned', '.', new),
        ('Google', '../google', google),
    ]:
        w = report[name]['words'][j]
        file = Path(base, r['audio'])
        x, sr = sf.read(file)
        assert len(x) > 6000 and np.isfinite(x).all() and x.std() > 0.01
        if m != '-':
            r[title + '_prominence'] = analyze_word_acoustic_stress(
                resample_poly(x, 2, 3), 16000, r['form'], m, w['t0'], w['t1']
            )['acoustic_status']
        else:
            r[title + '_prominence'] = 'unresolved'
        if n in [3, 6, 7, 14, 55]:
            short.extend(
                [
                    x[max(0, int((w['t0'] - 0.42) * sr)) : int((w['t1'] + 0.42) * sr)],
                    np.zeros(11000),
                ]
            )
        print(
            f"<div>{title} · {e(w.get('best_form') or '?')}<audio controls preload=none src='data:audio/wav;base64,{base64.b64encode(file.read_bytes()).decode()}'></audio></div>",
            file=htmlfile,
        )
    print('</div></article>', file=htmlfile)
sf.write('focus.wav', np.concatenate(short), 24000)
with open('checked.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(collections.Counter((r['outcome'], r['input_changed']) for r in rows))
print([(r['form'], r['outcome']) for r in rows if r['outcome'] in ('Fixed', 'Regressed')])
