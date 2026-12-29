import hashlib
import json
import re
from pathlib import Path

import stanza
import torch

torch.set_num_threads(2)
meta = json.load(open('resources.json'))['lt']
for typ, n in [('pos', 'alksnis_nocharlm'), ('pretrain', 'fasttextwiki')]:
    assert hashlib.md5(Path('lt', typ, n + '.pt').read_bytes()).hexdigest() == meta[typ][n]['md5']
nlp = stanza.Pipeline(
    'lt',
    dir='.',
    processors='tokenize,pos',
    tokenize_pretokenized=True,
    use_gpu=False,
    download_method=None,
)
texts = list(
    dict.fromkeys(
        [r[1] for r in json.load(open('../set.json'))]
        + [x[0] for x in json.load(open('../rain.json'))]
        + [
            r['text']
            for r in map(json.loads, open('../annotations.jsonl'))
            if r['group'] == 'LIEPA3'
        ]
    )
)
with open('tags.jsonl', 'w') as f:
    for j in range(0, len(texts), 32):
        b = texts[j : j + 32]
        doc = nlp([re.findall(r'\w+|[^\s\w]', t.lower()) for t in b])
        for t, s in zip(b, doc.sentences, strict=True):
            tags = [
                [w.text, w.upos, w.feats or ''] for w in s.words if re.fullmatch(r'\w+', w.text)
            ]
            assert [v[0] for v in tags] == re.findall(r'\w+', t.lower())
            print(json.dumps([t, tags], ensure_ascii=False), file=f)
        f.flush()
