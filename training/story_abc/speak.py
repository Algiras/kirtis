import json
import random
import re

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import _combine_text
from torch import nn

torch.set_num_threads(2)


def seed(i):
    random.seed(i)
    torch.manual_seed(i)
    np.random.seed(i)


seed(6062)
m = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map='cuda:0', dtype=torch.float32).eval()
rows = []
test = [(t.capitalize(), ids) for t, ids, *_ in json.load(open('rain.json'))]
assert not {t.lower() for t, _ in test} & {t.lower() for _, t, _ in rows}


def stress(ids):
    words = [[]]
    for i in ids:
        if i == 3:
            words.append([])
        elif i in (235, 236, 237, 238):
            words[-1].append(i)
    out = []
    for w in words:
        a = next((x for x in w if x != 235), 0)
        out.append(0 if not a else 1 + (a - 236) * 5 + min(4, w[: w.index(a)].count(235)))
    return out


ref = 'Vieną šiltą vasaros vakarą išėjome pasivaikščioti prie upės. Buvo tylu ir ramu.'
marks = {t: stress(i) for _, t, i in rows}
marks.update({t: stress(i) for t, i in test})
# Each target token references an ordered phone sequence and position in the word.
phonewords = {}
for t, ids in [(t, i) for _, t, i in rows] + test:
    words = [[]]
    for v in ids:
        if v == 3:
            words.append([])
        elif v not in (0, 1, 2, 4, 8, 9, 10, 11, 12, 13):
            words[-1].append(v)
    assert len(words) == len(re.findall(r'\w+', t)) and all(words), t
    phonewords[t] = words
bank = [([], 0.0)]
index = {}


def entry(seq, focus):
    key = (tuple(seq), round(focus, 3))
    if key not in index:
        index[key] = len(bank)
        bank.append((seq, focus))
    return index[key]


original = m._prepare_inference_inputs


def prepare(
    text,
    num_target_tokens,
    ref_text=None,
    ref_audio_tokens=None,
    lang=None,
    instruct=None,
    denoise=True,
):
    d = original(text, num_target_tokens, ref_text, ref_audio_tokens, lang, instruct, denoise)
    full = _combine_text(text, ref_text)
    wrapped = '<|text_start|>' + full + '<|text_end|>'
    enc = m.text_tokenizer(wrapped, return_offsets_mapping=True, add_special_tokens=False)
    tag = [0] * len(wrapped)
    ws = list(re.finditer(r'\w+', text))
    info = marks.get(text, [])
    if len(ws) == len(info):
        start = wrapped.rfind(text)
        assert start >= 0
        for w, a in zip(ws, info, strict=False):
            tag[start + w.start() : start + w.end()] = [a] * len(w.group())
    offset = int((~d['audio_mask']).sum()) - len(enc.input_ids)
    z = d['input_ids'][:, :, offset : offset + len(enc.input_ids)]
    assert z[0, 0].tolist() == enc.input_ids
    codes = []
    for a, b in enc.offset_mapping:
        code = 0
        if text in phonewords:
            overlap = [max(0, min(b, start + w.end()) - max(a, start + w.start())) for w in ws]
            if max(overlap) > 0:
                j = overlap.index(max(overlap))
                lo = start + ws[j].start()
                hi = start + ws[j].end()
                focus = ((max(lo, a) + min(hi, b)) / 2 - lo) / (hi - lo)
                code = entry(phonewords[text][j], focus)
        codes.append(16 * code + max(tag[a:b], default=0))
    z += torch.tensor(codes, device='cuda', dtype=torch.long) * 200000
    return d


m._prepare_inference_inputs = prepare
for text in phonewords:
    prepare(text, 1, lang='lt')
    prepare(text, 1, ref, lang='lt')
maxlen = max(len(seq) for seq, _ in bank)


def rebuild():
    global symbols, center
    symbols = torch.tensor([seq + [0] * (maxlen - len(seq)) for seq, _ in bank], device='cuda')
    center = torch.tensor([f for _, f in bank], device='cuda')


rebuild()


class Phone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 96, padding_idx=0)
        self.enc = nn.Sequential(
            nn.Conv1d(96, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1024, bias=False))
        nn.init.zeros_(self.proj[-1].weight)
        self.gain = 1.0
        self.anchor = nn.Linear(256, 1024, bias=False)
        nn.init.zeros_(self.anchor.weight)

    def forward(self, codes):
        u, inv = codes.unique(return_inverse=True)
        if u[-1] >= len(symbols):
            rebuild()
        seq = symbols[u]
        valid = seq.ne(0).float()
        h = self.enc(self.emb(seq).transpose(1, 2)).transpose(1, 2).float()
        position = (torch.arange(maxlen, device='cuda') + 0.5) / valid.sum(-1, keepdim=True).clamp(
            min=1
        )
        weight = valid * torch.exp(-16 * (position - center[u, None]).square())

        def pool(w):
            return (h * w[:, :, None]).sum(1) / w.sum(-1, keepdim=True).clamp(min=0.001)

        vec = self.proj(torch.cat((pool(valid), pool(weight)), 1))
        # First actual phone and the vowel neighborhood of the marked syllable.
        onset = valid * ((seq != 235) & (seq != 236) & (seq != 237) & (seq != 238))
        onset = onset * (onset.cumsum(1) == 1)
        stress = ((seq >= 236) & (seq <= 238)).float()
        after = torch.arange(maxlen, device='cuda')[None, :] - stress.argmax(1)[:, None]
        focus = valid * (after >= 0) * (after <= 4) * stress.any(1)[:, None]
        vec = vec + self.anchor(torch.cat((pool(onset) * (1 - center[u, None]), pool(focus)), 1))
        return self.gain * (vec * (u != 0)[:, None])[inv]


class Compact(nn.Module):
    def __init__(self, old):
        super().__init__()
        n, h = old.weight.shape
        keep = set(range(105000)) | set(range(145000, n))
        for text in list(marks) + [ref]:
            for s in (text, ' ' + text):
                keep.update(m.text_tokenizer(s).input_ids)
        keep = sorted(keep)
        self.ids = torch.full((n,), -1, device='cuda', dtype=torch.long)
        self.ids[keep] = torch.arange(len(keep), device='cuda')
        self.tbl = nn.Embedding.from_pretrained(old.weight.detach()[keep])
        self.accent = nn.Embedding(16, h, padding_idx=0, device='cuda')
        nn.init.zeros_(self.accent.weight)
        self.phone = Phone().cuda()

    def forward(self, x):
        return (
            self.tbl(self.ids[x % 200000])
            + self.accent(x // 200000 % 16)
            + self.phone(x // 3200000)
        )


m.set_input_embeddings(Compact(m.get_input_embeddings()))
count = sum(p.numel() for p in m.parameters())
print('size', count)
assert count < 800000000
m.load_state_dict(torch.load('deep.pt', map_location='cpu', weights_only=True), strict=False)
m.requires_grad_(False)
phone = m.get_input_embeddings().phone
phone.requires_grad_(True)
phone.load_state_dict(torch.load('full.pt', weights_only=True))
seed(307)
phone.gain = 1.0
for j in range(0, len(test), 4):
    texts = [t for t, _ in test[j : j + 4]]
    durations = [
        max(1.35, len(t) * 0.102) * ({7: 1.12, 8: 0.84, 28: 0.92, 29: 1.3}.get(j + i, 1))
        for i, t in enumerate(texts)
    ]
    xs = m.generate(
        text=texts, language='lt', ref_audio='fixed.wav', ref_text=ref, duration=durations
    )
    for i, x in enumerate(xs):
        assert np.isfinite(x).all() and abs(x).max() > 0.01
        sf.write(f's{j + i:02}.wav', x * 0.83 / abs(x).max(), 24000)
    print(j, texts, flush=True)
