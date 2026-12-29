import base64
import csv
import html
from pathlib import Path

p = Path('listen.html').open('w')
print(
    '''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Kur dingo balsai? • Kirtis</title>
<style>body{max-width:980px;margin:auto;padding:20px;background:#faf7ef;color:#162a33;font:17px/1.5 system-ui}h1{font:42px Georgia}section{border-top:1px solid #ccc;padding:14px 0}.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}audio{width:100%;height:38px}small{color:#58646b}details{font-size:14px}summary{cursor:pointer}b{color:#076859}</style><h1>Kur dingo balsai?</h1>
<p>34 lines · Lithuanian • Compare one line at a time. Expand a recording for detector flags and Whisper's transcript. Only ★ marks a curated accent contrast. Other targets are provisional.</p>
<script>document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()}),true)</script>''',
    file=p,
)


def player(f):
    return (
        '<audio controls preload="none" src="data:audio/wav;base64,'
        + base64.b64encode(f.read_bytes()).decode()
        + '"></audio>'
    )


dirs = [Path(x) for x in ['../..', '..', '.', '../../google']]
data = [list(csv.DictReader((d / 'words.csv').open(encoding='utf-8-sig'))) for d in dirs]
for i, text in enumerate(['Full story'] + Path('clock.txt').read_text().splitlines()):
    print(f'<section><strong>{i or ""} {text}</strong><div class=row>', file=p)
    for d, name, rows in zip(
        dirs, ['Current', 'Acoustic ABC', 'Grammar + phrase', 'Google'], data, strict=False
    ):
        print(
            '<div><b>' + name + '</b>' + player(d / (f's{i - 1:02}.wav' if i else 'clock.wav')),
            file=p,
        )
        if i:
            words = [row for row in rows if int(row['line']) == i]
            flags = [
                ('★ ' if w['source'].startswith('curated') else '')
                + w['target']
                + ' → '
                + w['detected']
                + ' · '
                + w['contextual']
                + ' / '
                + w['reason']
                for w in words
                if w['gate'] != 'accept'
            ]
            print(
                f"<details><summary>{len(flags)} strict flags</summary>"
                + '<br>'.join(map(html.escape, flags))
                + '<p>Whisper · '
                + html.escape(words[0]['ASR'])
                + '</p></details>',
                file=p,
            )
        print('</div>', file=p)
    print('</div></section>', file=p)
