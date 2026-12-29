import json
import os
import random
import re
import subprocess
import time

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
rows = json.load(open('set.json'))
test = [(t.capitalize(), ids) for t, ids, *_ in json.load(open('test.json'))]
keep = json.load(open('keep.json'))


def norm(t):
    return ' '.join(re.findall(r'\w+', t.lower()))


assert not {norm(t) for t, _ in test} & {norm(rows[i][1]) for i in keep}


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
phone.load_state_dict(torch.load('full.pt', weights_only=True))
plans = torch.load('plans.pt', weights_only=True)
assert len(plans) == len(rows) + len(test)


# Input is the target codec frame timeline. Reference and unconditional lanes stay untouched.
def timeline(plan, L, end=None):
    p = plan.numpy()
    u = (np.arange(L) + 0.5) / L * (end or p[-1, 1] + 0.14)
    k = np.searchsorted(p[:, 1], u).clip(0, len(p) - 1)
    a, b, d, f0, f1, f2, e, pause, prom, accent, last = p[k, :11].T
    r = (u - a) / np.maximum(0.001, b - a)
    on = (r >= 0) & (r <= 1)
    f = (
        f0
        + (f1 - f0) * np.clip((r - 0.22) / 0.28, 0, 1)
        + (f2 - f1) * np.clip((r - 0.5) / 0.28, 0, 1)
    )
    v = np.stack(
        [d, f, f1, f2 - f0, e, pause, prom - 0.5, accent, last, r - 0.5, np.sin(np.pi * r), on], 1
    )
    v = np.concatenate([v, p[k, 11:]], axis=1)
    v[~on] = 0
    v[~on, 11] = -1
    return torch.tensor(v.clip(-3, 3), device='cuda', dtype=torch.float32)


abc = nn.Sequential(
    nn.Linear(12, 128, bias=False), nn.SiLU(), nn.Linear(128, 1024, bias=False)
).cuda()
nn.init.zeros_(abc[-1].weight)
m.add_module('prosody_in', abc)
for layer in m.llm.layers[-3:]:
    for proj in (
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
    ):
        proj.requires_grad_(True)
m.audio_heads.requires_grad_(True)

gram = nn.Sequential(
    nn.Linear(75, 128, bias=False), nn.SiLU(), nn.Linear(128, 1024, bias=False)
).cuda()
nn.init.zeros_(gram[-1].weight)
m.add_module('phrase_in', gram)
init = torch.load('init.pt', weights_only=True, map_location='cpu')
assert not m.load_state_dict(init, strict=False).unexpected_keys
del init
reports = {int(r['id']): r for r in map(json.loads, open('native-report.jsonl'))}
boost = {
    int(i): [j for j in js if reports[int(i)]['words'][j]['verdict'] == 'match']
    for i, js in json.load(open('boost.json')).items()
    if not reports[int(i)].get('error')
}
assert len(reports) == 256
keep = [i for i in keep if i >= 192 or boost.get(i)]
print('training clips', len(keep), 'focus', [(i, boost[i]) for i in keep if i < 51])
params = {k: v for k, v in m.named_parameters() if v.requires_grad}
print(
    'training',
    sum(p.numel() for p in params.values()),
    'total',
    sum(p.numel() for p in m.parameters()),
)
original_embed = m._prepare_embed_inputs
current = None
enabled = True


def embed(input_ids, audio_mask):
    z = original_embed(input_ids, audio_mask)

    assert current.shape[:2] == z.shape[:2], (z.shape, current.shape)
    return z + (0.5 * abc(current[:, :, :12]) + (gram(current[:, :, 12:]) if enabled else 0)).to(
        z.dtype
    )


m._prepare_embed_inputs = embed


@torch.no_grad()
def cache():
    import glob
    import subprocess

    if os.path.exists('tokens.pt'):
        return torch.load('tokens.pt', weights_only=True)
    data = [None] * len(rows)
    hop = m.audio_tokenizer.config.hop_length
    done = set()
    while len(done) < 6:
        for name in sorted(glob.glob('seg*.tar')):
            if name in done or subprocess.call(
                ['tar', 'tf', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ):
                continue
            subprocess.run(['tar', 'xf', name], check=True)
            start = int(name[3:-4])
            for i in range(start, start + 48, 4):
                waves = []
                for key, _t, _ids in rows[i : i + 4]:
                    x, r = sf.read(key + '.flac', dtype='float32')
                    assert r == 24000
                    waves.append(torch.tensor(x[: len(x) // hop * hop]))
                batch = nn.utils.rnn.pad_sequence(waves, batch_first=True).cuda()[:, None]
                codes = m.audio_tokenizer.encode(batch).audio_codes
                for j, (x, c) in enumerate(zip(waves, codes, strict=False)):
                    data[i + j] = c[:, : len(x) // hop].clone()
            done.add(name)
            print('encoded', len(done) * 48, name, flush=True)
        if len(done) < 6:
            time.sleep(2)
    assert all(x is not None for x in data)
    torch.save(data, 'tokens.pt')
    return data


tokens = cache()
tracks = [
    timeline(
        plans[i], z.size(1), z.size(1) / m.audio_tokenizer.config.frame_rate if i >= 32 else None
    )
    for i, z in enumerate(tokens)
]
print('seconds', sum(z.size(1) for z in tokens) / m.audio_tokenizer.config.frame_rate)
pool = {sp: [i for i in keep if rows[i][0].startswith(sp)] for sp in ['LIN', 'DOL']}
times = json.load(open('times.json'))


def build(i):
    z = tokens[i]  # noqa: F821
    L = z.size(1)
    t = rows[i][1]
    j = random.choice(pool[rows[i][0][:3]])
    d = (
        prepare(t, L, rows[j][1], tokens[j], lang='lt')  # noqa: F821
        if i >= 32 and j != i and random.random() < 0.5
        else prepare(t, L, lang='lt')
    )
    x = d['input_ids'][0]
    y = torch.full_like(x, -100)
    masked = torch.rand_like(z.float()) < random.uniform(0.55, 1.0)
    x[:, -L:] = torch.where(masked, 1024, z)
    y[:, -L:] = torch.where(masked, z, -100)
    weights = torch.ones(x.shape[1], device='cuda')
    if i >= 32:
        hz = m.audio_tokenizer.config.frame_rate
        for wi, (a, b, w) in enumerate(times[rows[i][0]]):
            if wi in boost.get(i, []):
                weights[
                    x.size(1) - L + max(0, int(a * hz) - 1) : x.size(1)
                    - L
                    + min(L, int(b * hz) + 1)
                ] = 6 if i < 51 else 3
            if w.startswith(('b', 'm')):
                weights[
                    -L + max(0, int(a * hz) - 1) : x.size(1) - L + min(L, int((a + 0.15) * hz) + 1)
                ] = 3 if w != 'berniukas' else 6
    return x.T, d['audio_mask'][0], y.T, weights


def loss(idx):
    global current
    X, A, Y, W = zip(*(build(i) for i in idx), strict=False)

    def pad(x, v=0):
        return nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=v)

    x = pad(X).transpose(1, 2)
    a = pad(A)
    y = pad(Y, -100).transpose(1, 2)
    mask = (
        torch.arange(x.size(-1), device='cuda')[None, :]
        < torch.tensor([len(i) for i in X], device='cuda')[:, None]
    )
    current = torch.zeros(len(idx), x.size(-1), 87, device="cuda")
    for j, i in enumerate(idx):
        L = tokens[i].size(1)  # noqa: F821
        N = len(X[j])
        current[j, N - L : N] = tracks[i]  # noqa: F821
    with torch.autocast('cuda', dtype=torch.float16):
        out = m(
            input_ids=x,
            audio_mask=a,
            labels=None,
            attention_mask=mask[:, None, None, :].expand(-1, 1, x.size(-1), -1),
        )
        ce = nn.functional.cross_entropy(out.logits.permute(0, 3, 1, 2), y, reduction="none")
        w = pad(W)[:, None, :] * (y != -100)
        mean = (ce * w).sum((0, 2)) / w.sum((0, 2)).clamp(min=1)
        return (mean * torch.tensor(m.normalized_audio_codebook_weights, device='cuda')).sum()


@torch.no_grad()
def valid():
    seed(81)
    return np.mean([loss(range(i, i + 4)).item() for i in range(0, 32, 4)])


baseline = valid()
print('baseline', baseline)
opt = torch.optim.AdamW(
    [
        dict(params=gram.parameters(), lr=0.000075),
        dict(params=abc.parameters(), lr=0.00004),
        dict(
            params=[v for k, v in params.items() if not k.startswith(('prosody_in', 'phrase_in'))],
            lr=3e-6,
        ),
    ],
    weight_decay=0.01,
)
scale = torch.amp.GradScaler('cuda', init_scale=128)
best = 1e9
ids = keep + [i for i in keep if i < 51] * 3
random.Random(6062).shuffle(ids)
for n in range(0, len(ids), 4):
    seed(983 + n)
    opt.zero_grad()
    step_loss = loss(ids[n : n + 4])
    assert torch.isfinite(step_loss)
    scale.scale(step_loss).backward()
    scale.unscale_(opt)
    nn.utils.clip_grad_norm_(list(params.values()), 1.0)
    scale.step(opt)
    scale.update()
    if n % 128 == 0:
        print('step', n, step_loss.item(), time.time())
    if (n + 4) % 96 == 0 or n + 4 >= len(ids):
        v = valid()
        enabled = False
        off = valid()
        enabled = True
        print('dev', n + 4, v, 'disabled', off, 'delta', off - v)
        if v < best:
            best = v
            torch.save({k: p.detach().cpu() for k, p in params.items()}, 'acoustic.pt')
m.load_state_dict(torch.load('acoustic.pt', weights_only=True), strict=False)
print('restored', valid())


def conditioned(text, num_target_tokens, *args, **kwargs):
    global current
    d = prepare(text, num_target_tokens, *args, **kwargs)
    i = len(calls)
    assert text == texts[i], text
    n = d['input_ids'].size(-1)
    calls.append((n, timeline(plans[len(rows) + order[i]], num_target_tokens)))
    if len(calls) == len(texts):
        current = torch.zeros(len(calls) * 2, max(n for n, v in calls), 87, device='cuda')
        for b, (end, v) in enumerate(calls):
            current[b, end - len(v) : end] = v
    return d


m._prepare_inference_inputs = conditioned
del opt, tokens, tracks
torch.cuda.empty_cache()
seed(307)
phone.gain = 1.0
for j in range(0, 34, 4):
    order = list(range(j, min(34, j + 4)))
    texts = [t for t, _ in test[j : min(34, j + 4)]]
    calls = []
    durations = [max(1.2, float(plans[len(rows) + j + i][-1, 1]) + 0.14) for i in range(len(texts))]
    xs = m.generate(
        text=texts, language='lt', ref_audio='fixed.wav', ref_text=ref, duration=durations
    )
    assert len(calls) == len(xs) == len(texts)
    for i, x in enumerate(xs):
        assert np.isfinite(x).all() and abs(x).max() > 0.01
        sf.write(f's{j + i:02}.wav', x * 0.83 / abs(x).max(), 24000)
    print('render', j, texts, flush=True)

subprocess.run("tar cf sound.tar s??.wav", shell=True, check=True)
seed(1977)
todo = sorted(
    [i for i in json.load(open("lines.json")) if i >= 34],
    key=lambda i: float(plans[len(rows) + i][-1, 1]),
)
for j in range(0, len(todo), 8):
    order = todo[j : j + 8]
    calls = []
    texts = [test[i][0] for i in order]
    durations = [max(1.2, float(plans[len(rows) + i][-1, 1]) + 0.14) for i in order]
    xs = m.generate(
        text=texts,
        language='lt',
        ref_audio='fixed.wav',
        ref_text=ref,
        duration=durations,
        num_step=20,
    )
    assert len(xs) == len(calls) == len(order)
    for i, x in zip(order, xs, strict=False):
        assert np.isfinite(x).all() and abs(x).max() > 0.01
        sf.write(f'p{i}.wav', x * 0.83 / abs(x).max(), 24000)
    print('probe', j, len(xs), flush=True)
