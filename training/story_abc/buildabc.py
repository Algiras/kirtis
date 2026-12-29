import json

import torch
from controller import encode

data = json.load(open('features.json'))
rows = json.load(open('../set.json'))


def build(rows):
    out = []
    for k, t, p in rows:
        x, ph, y, spans = encode(t, p, data[k])
        score = 0.45 * y[:, 0] + 0.35 * y[:, 4] + 0.2 * y[:, 2]
        labels = torch.zeros_like(score)
        for i in set(s[0] for s in spans):
            ix = [j for j, s in enumerate(spans) if s[0] == i]
            if len(ix) > 1:
                labels[ix[int(score[ix].argmax())]] = 1.0
            else:
                labels[ix] = float(score[ix[0]] > -0.25)
        out.append((x, ph, torch.cat([y, labels[:, None]], 1)))
    return out


torch.save((build(rows[:32]), build(rows[32:])), 'native.pt')
