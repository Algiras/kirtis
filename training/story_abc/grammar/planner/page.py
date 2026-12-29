import csv
import html
import re
from pathlib import Path

rows = list(csv.DictReader(open('readings.csv', encoding='utf-8-sig')))
p = Path('compare.html').open('w')
e = html.escape
print(
    """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kirtis • 94 forms</title>
<style>body{max-width:980px;margin:auto;padding:20px;background:#faf7ef;color:#162a33;font:17px/1.5 system-ui}h1{font:42px Georgia}article{border-top:1px solid #ccc;padding:14px 0}.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}audio{width:100%;height:38px}small{color:#58646b}input,select{padding:10px;margin:6px;border-radius:6px}mark{background:#ffdf92}b{color:#076859}summary{cursor:pointer}</style>
<h1>94 forms in context</h1><p>191 target occurrences. Revised inputs appear first. The highlighted accent is the pronunciation requested by the planner. The three readings below it are automatic estimates. Google is a reference. Native listening review is pending.</p>
<input placeholder="Find a Lithuanian word" oninput="filterRows()" id=q><select id=kind onchange="filterRows()"><option value="">All forms</option><option>Revised</option><option>Unchanged</option></select>
<script>function filterRows(){for(let a of document.querySelectorAll('article'))a.hidden=!a.dataset.word.includes(q.value.toLowerCase())||!a.dataset.kind.includes(kind.value)}document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()}),true)</script>""",
    file=p,
)


def changed(w):
    return any(r['reason'] != 'preserved' for r in rows if r['form'] == w)


for word in sorted({r['form'] for r in rows}, key=lambda w: (not changed(w), w)):
    kind = 'Revised' if changed(word) else 'Unchanged'
    print(
        f"<article data-word='{e(word)}' data-kind='{kind}'><details><summary><b>{e(word)}</b> · {kind}</summary>",
        file=p,
    )
    for r in rows:
        if r['form'] != word:
            continue
        t = r['context']
        m = list(re.finditer(r'\w+', t))[int(r['index'])]
        print(
            f"<p>{e(t[: m.start()])}<mark>{e(r['planned'])}</mark>{e(t[m.end() :])}</p><small>Previous input {e(r['previous_target'])} · {e(r['reason'])} · {e(r['new_google'])} versus Google</small><div class=row>",
            file=p,
        )
        for label, col, path in [
            ('Previous', 'before', '../'),
            ('Planner', 'new', ''),
            ('Google', 'google', '../google/'),
        ]:
            src = path + r['file']
            assert Path(src).is_file()
            print(
                f"<div>{label} · {e(r[col])}<audio controls preload=none src='{src}'></audio></div>",
                file=p,
            )
        print('</div>', file=p)
    print('</details></article>', file=p)
