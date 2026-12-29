import torch
from abcnet import Model

dev, train = torch.load('native.pt', weights_only=True)
m = Model()
m.load_state_dict(torch.load('abc.pt', weights_only=True))
avg = torch.cat([b[2] for b in train]).median(0).values
with torch.no_grad():
    y = torch.cat([b[2] for b in dev])
    z = torch.cat([m(x[None], p[None])[0] for x, p, _ in dev])
    print(len(y), sum(p.numel() for p in m.parameters()))
    for pred in [avg.expand_as(y), z]:
        print((pred[:, :6] - y[:, :6]).abs().mean(0))
        print(((pred[:, 6] > 0) == (y[:, 6] > 0)).float().mean())
