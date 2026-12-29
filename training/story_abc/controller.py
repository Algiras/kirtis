import json

import numpy as np
import torch
from torch import nn

from kirtis.audio.phrase import phrases

torch.set_num_threads(2)
torch.manual_seed(115)


def encode(t, ids, native=None, focus=()):
    words = [[]]
    for v in ids:
        if v == 3:
            words.append([])
        elif v >= 14:
            words[-1].append(v)
    feats = phrases(t, focus)
    assert len(feats) == len(words)
    X = []
    P = []
    Y = []
    spans = []
    if native:
        tx, f, e, times = native
        tx = np.array(tx)
        f = np.array(f)
        e = np.array(e)
    for i, (w, feat) in enumerate(zip(words, feats, strict=False)):
        cuts = [j for j, v in enumerate(w) if 235 <= v <= 238] or [0]
        cuts[0] = 0
        cuts.append(len(w))
        mass = np.maximum(1, np.diff(cuts) - 1) ** 0.55
        bounds = np.r_[0, np.cumsum(mass) / sum(mass)]
        if native:
            start, end, _ = times[i]
            if end <= start:
                raise ValueError('alignment')
        for j, (lo, r) in enumerate(zip(bounds, bounds[1:], strict=False)):
            p = w[cuts[j] : cuts[j + 1]]
            P.append((p + [0] * 20)[:20])
            spans.append((i, lo, r))
            X.append(
                [
                    i / len(words),
                    j / len(mass),
                    len(p) / 8,
                    len(mass) / 5,
                    r == 1,
                    lo == 0,
                    feat['boundary'],
                    i == len(words) - 1,
                    feat['focus'],
                    feat['dependent'],
                    feat['group'] != i,
                    feat['assimilation'],
                    feat['question'] == 'polar',
                    feat['question'] == 'wh',
                    t.endswith('!'),
                    *[v in p for v in (236, 237, 238)],
                ]
            )
            if native:
                a = start + (end - start) * lo
                b = start + (end - start) * r
                sample = a + (b - a) * np.array([0.22, 0.5, 0.78])
                energy = e[int(a * 100) : max(int(a * 100) + 1, int(b * 100))]
                pause = max(0, times[i + 1][0] - end) if r == 1 and i + 1 < len(times) else 0
                Y.append(
                    [
                        np.log((b - a) / 0.19),
                        *np.clip(np.interp(sample, tx, f) * 6, -3, 3),
                        np.clip(np.median(energy) if len(energy) else 0, -3, 2),
                        min(3, pause * 6),
                    ]
                )
    return torch.Tensor(X), torch.LongTensor(P), torch.Tensor(Y), spans


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 24, padding_idx=0)
        self.local = nn.Conv1d(24, 32, 3, padding=1)
        self.seq = nn.GRU(50, 48, batch_first=True, bidirectional=True)
        self.out = nn.Linear(96, 6)

    def forward(self, x, p):
        h = self.local(self.emb(p.flatten(0, 1)).transpose(1, 2)).amax(-1).view(*x.shape[:2], 32)
        return self.out(self.seq(torch.cat((x, h), -1))[0])


if __name__ == '__main__':
    data = json.load(open('features.json'))
    rows = json.load(open('../set.json'))

    def build(rows):
        return [encode(t, p, data[k]) for k, t, p in rows if k in data]

    dev = build(rows[:32])
    train = build(rows[32:])
    m = Model()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)

    def loss(batch):
        x, p, y = [
            nn.utils.rnn.pad_sequence(z, batch_first=True)
            for z in list(zip(*batch, strict=False))[:3]
        ]
        return (m(x, p) - y).abs()[p.any(-1)].mean(0)

    print(
        len(train), len(dev), sum(len(b[0]) for b in train), sum(p.numel() for p in m.parameters())
    )
    best = 1e9
    for epoch in range(10):
        with torch.no_grad():
            v = loss(dev)
        print(epoch, v.tolist(), flush=True)
        if v.mean() < best:
            best = v.mean()
            torch.save(m.state_dict(), 'controller.pt')
        for batch in torch.randperm(len(train)).split(48):
            opt.zero_grad()
            loss([train[i] for i in batch]).mean().backward()
            opt.step()
