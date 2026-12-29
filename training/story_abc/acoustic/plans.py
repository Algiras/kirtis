import json

import numpy as np
import torch
from abcnet import Model
from controller import encode

torch.set_num_threads(2)
net = Model()
net.load_state_dict(torch.load('abc.pt', weights_only=True))
net.eval()
dev, tr = torch.load('native.pt', weights_only=True)
rows = json.load(open('../set.json'))
times = json.load(open('../times.json'))
controls = json.load(open('controls.json'))


def plan(t, p, native=None, key=None, c=None):
    c = c or {}
    x, ph, _, spans = encode(t, p, focus=c.get('focus', []))
    with torch.no_grad():
        pred = net(x[None], ph[None])[0].numpy()
    pred[:, 6] = 1 / (1 + np.exp(-pred[:, 6]))
    z = pred.copy() if native is None else native.numpy().copy()
    out = []
    cur = 0.10
    for (i, lo, h), v, u in zip(spans, z, x, strict=False):
        local = c.get('words', {}).get(str(i), {})
        if native is None:
            focus = float(i in c.get('focus', []))
            v[0] += np.log(local.get('duration', c.get('duration', 1))) + 0.10 * focus
            v[1:4] += (
                np.interp(
                    lo + (h - lo) * np.array([0.22, 0.5, 0.78]),
                    [0, 0.5, 1],
                    local.get('pitch', [0, 0, 0]),
                )
                + focus * 1.6
                + c.get('pitch', 0)
            ) * 0.34657
            v[4] += focus * 0.22 + c.get('db', 0) * 0.115
            v[6] = min(1, v[6] + 0.45 * focus)
            a = cur
            b = a + 0.19 * np.exp(v[0])
            cur = b
            if h == 1 and u[6] and not u[7]:
                cur += max(0.08, float(v[5]) / 6)
        else:
            s, e, _ = times[key][i]
            a = s + (e - s) * lo
            b = s + (e - s) * h
        out.append([a, b, *v, float(u[15:].sum()), float(h == 1)])
    return np.array(out, dtype=np.float32)


train = [
    plan(t, p, None if j < 32 else data[2], k)
    for j, ((k, t, p), data) in enumerate(zip(rows, dev + tr, strict=True))
]
story = [
    plan(t, p, c=controls.get(str(j + 1), {}))
    for j, (t, p, *_) in enumerate(json.load(open('rain.json')))
]
torch.save([torch.from_numpy(a) for a in train + story], 'acoustic/plans.pt')
print(len(train), len(story), sum(a[-1, 1] + 0.15 for a in story))
