"""Score only the chosen occurrence, without accepting mismatched lexical accents."""

import collections
import csv
import html
import json
import re

from kirtis.audio.stress_gate import evaluate_take, expectations
from kirtis.phonology import normalize_kirtis, strip_kirtis


def check(cases, scores):
    groups = collections.defaultdict(list)
    for case in cases:
        key = case['form']
        i, j = case['line'], case['idx']
        name = f's{i:02}' if i < 34 else f'p{i}'
        report = scores[name]
        assert report['id'] == name
        result = dict(
            case, audio=name + '.wav', heard='', status='review', reason='missing', start='', end=''
        )
        if not report.get('error') and report.get('words'):
            words = report['words']
            target = case['target']
            assert normalize_kirtis(words[j]['word'].lower()) == normalize_kirtis(target)
            assert [strip_kirtis(w['word']).lower() for w in words] == re.findall(
                r'\w+', case['context'].lower()
            )
            forms = [w['word'] for w in words]
            forms[j] = target
            hit = evaluate_take(expectations(name, forms), report)['words'][j]
            result.update(
                heard=hit['heard'] or '',
                status=hit['decision'],
                reason=hit['reason'],
                start=words[j].get('t0'),
                end=words[j].get('t1'),
            )
        groups[key].append(result)
    assert len(groups) == 94 and sum(map(len, groups.values())) == 191
    assert all(len(set(r['target'] for r in g)) >= 2 for g in groups.values())
    return groups


def main():
    cases = json.load(open('cases.json'))
    scores = {r['id']: r for r in map(json.loads, open('allreport.jsonl'))}
    groups = check(cases, scores)
    records = [r for g in groups.values() for r in g]
    with open('readings.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for label, sub in [
        ('all', records),
        ('previously unseen', [r for r in records if not r['prior_overlap']]),
        ('curated', [r for r in records if r['meaning']]),
    ]:
        print(
            label,
            len(sub),
            collections.Counter(r['status'] for r in sub),
            collections.Counter(r['reason'] for r in sub),
        )

    def passed(group):
        return all(r['status'] == 'accept' for r in group)

    print('all readings matched', sum(map(passed, groups.values())))
    with open('regression.html', 'w') as f:
        print(
            """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kirtis • 94</title>
<style>body{font:17px/1.5 system-ui;background:#f7f6ef;color:#143337;max-width:880px;margin:auto;padding:16px}article{border-top:1px solid #aac3bc;padding:12px}summary{cursor:pointer}audio{display:block;width:100%;margin:12px auto}button,input{padding:10px;border:1px solid #899;border-radius:6px}mark{background:#ffdf92}small{display:block}.accept{color:#176348}.reject{color:#a23a20}</style>
<h1>94 Lithuanian forms</h1><p>191 readings. Each sentence tests a supplied pronunciation. Only the ten curated contrasts have independent targets. A mismatch can indicate a bad prediction or detector error. Earlier training exposure is flagged.</p>
<input placeholder="Find a word" oninput="for(let a of document.querySelectorAll('article'))a.hidden=!a.dataset.word.includes(this.value.toLowerCase())">
<script>document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()}),true)</script>""",
            file=f,
        )
        e = html.escape
        for word, group in sorted(groups.items(), key=lambda x: (passed(x[1]), x[0])):
            print(
                f'<article data-word="{e(word)}"><details><summary><b>{e(word)}</b> · {sum(r["status"] == "accept" for r in group)}/{len(group)} matched</summary>',
                file=f,
            )
            for r in group:
                t = r['context']
                m = list(re.finditer(r'\w+', t))[r['idx']]
                print(
                    f"""<p>{e(t[: m.start()])}<mark>{e(r['target'])}</mark>{e(t[m.end() :])}</p>
<small>{e(r['meaning'] or 'Provisional')} · {'Earlier training overlap' if r['prior_overlap'] else 'No SING training text match'}</small>
<span class="{r['status']}">Detected {e(r['heard'])} · {r['reason']}</span>
<audio controls preload="none" src="{r['audio']}"></audio>""",
                    file=f,
                )
            print('</details></article>', file=f)


if __name__ == '__main__':
    main()
