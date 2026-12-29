import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 24, padding_idx=0)
        self.local = nn.Conv1d(24, 32, 3, padding=1)
        self.seq = nn.GRU(50, 48, batch_first=True, bidirectional=True)
        self.out = nn.Linear(96, 7)

    def forward(self, x, p):
        h = self.local(self.emb(p.flatten(0, 1)).transpose(1, 2)).amax(-1).view(*x.shape[:2], 32)
        return self.out(self.seq(torch.cat((x, h), -1))[0])


if __name__ == '__main__':
    torch.manual_seed(115)
    dev, train = torch.load("native.pt", weights_only=True)
    m = Model().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)

    def batch(rows):
        return [
            nn.utils.rnn.pad_sequence(z, batch_first=True).cuda() for z in zip(*rows, strict=False)
        ]

    def loss(b):
        x, p, y = b
        mask = p.any(-1)
        pred = m(x, p)[mask]
        y = y[mask]
        mae = (pred[:, :6] - y[:, :6]).abs().mean(0)
        return torch.cat(
            [mae, nn.functional.binary_cross_entropy_with_logits(pred[:, 6], y[:, 6]).view(1)]
        )

    train = batch(train)
    dev = batch(dev)
    print(sum(p.numel() for p in m.parameters()))
    for epoch in range(13):
        with torch.no_grad():
            print(epoch, loss(dev).tolist(), flush=True)
        if epoch == 12:
            break
        for ix in torch.randperm(len(train[0]), device='cuda').split(64):
            opt.zero_grad()
            loss([z[ix] for z in train]).mean().backward()
            opt.step()
    torch.save(m.cpu().state_dict(), 'abc.pt')
