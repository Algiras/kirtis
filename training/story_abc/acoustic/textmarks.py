import json
import re

import torch

from kirtis.backends.banano import BananoBackend, decode_word, stress_distribution

torch.set_num_threads(2)
b = BananoBackend('Algimantas/kirtis-v2', device='cpu')
rows = [(k, re.findall(r'\w+|[^\s\w]', t.lower())) for k, t, _ in json.load(open('../../set.json'))]
out = open('marks.jsonl', 'w')
for start in range(0, len(rows), 8):
    batch = rows[start : start + 8]
    tok = b.tokenizer(
        [w for _, w in batch], is_split_into_words=True, padding=True, return_tensors='pt'
    )
    with torch.inference_mode():
        prob = b.model(**tok.to(b.device)).logits.float().softmax(-1).cpu().numpy()
    for i, (k, ws) in enumerate(batch):
        ids = tok.word_ids(i)
        marks = [
            decode_word(w, stress_distribution(w, prob[i, ids.index(j)]))[0]
            for j, w in enumerate(ws)
            if w.isalpha()
        ]
        print(json.dumps([k, marks], ensure_ascii=False), file=out)
    out.flush()
