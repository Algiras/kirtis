import json
import re
from typing import Any

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC


def _require_numpy():
    return np


def _viterbi_ctc_align(
    log_probs: Any, token_ids: list[int], blank_id: int = 0
) -> list[tuple[int, int]] | None:
    """Vectorized NumPy CTC Viterbi forced alignment returning `(start_frame, end_frame)` per token."""
    np = _require_numpy()
    T, _V = log_probs.shape
    L = len(token_ids)
    if L == 0 or T < L:
        return None
    S = 2 * L + 1
    states = np.asarray(
        [blank_id if s % 2 == 0 else token_ids[s // 2] for s in range(S)], dtype=np.int32
    )
    neg_inf = -1e30

    can_skip = np.zeros(S, dtype=bool)
    if S > 2:
        can_skip[2:] = (states[2:] != blank_id) & (states[2:] != states[:-2])

    state_lp = log_probs[:, states]
    dp = np.full(S, neg_inf, dtype=np.float64)
    bp = np.full((T, S), -1, dtype=np.int32)
    dp[0] = float(state_lp[0, 0])
    if S > 1:
        dp[1] = float(state_lp[0, 1])

    s_idx = np.arange(S, dtype=np.int32)
    prev_minus1 = np.empty(S, dtype=np.float64)
    prev_minus2 = np.empty(S, dtype=np.float64)
    cands = np.empty((3, S), dtype=np.float64)

    for t in range(1, T):
        prev_minus1[0] = neg_inf
        prev_minus1[1:] = dp[:-1]
        prev_minus2[:2] = neg_inf
        if S > 2:
            prev_minus2[2:] = np.where(can_skip[2:], dp[:-2], neg_inf)
        cands[0] = dp
        cands[1] = prev_minus1
        cands[2] = prev_minus2
        best_choice = np.argmax(cands, axis=0)
        best_val = np.take_along_axis(cands, best_choice[None, :], axis=0)[0]
        dp = best_val + state_lp[t]
        bp[t] = s_idx - best_choice.astype(np.int32)

    last_s = S - 1 if (S == 1 or dp[S - 1] >= dp[S - 2]) else S - 2
    if dp[last_s] <= neg_inf / 2:
        return None

    path = np.empty(T, dtype=np.int32)
    cur = last_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur = max(0, int(bp[t, cur]))

    spans: list[tuple[int, int]] = []
    for tok_i in range(L):
        frames = np.where(path == (2 * tok_i + 1))[0]
        if frames.size:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
        else:
            prev_end = spans[-1][1] if spans else 0
            spans.append((prev_end, min(T, prev_end + 1)))
    return spans


model = 'm3hrdadfi/wav2vec2-large-xlsr-lithuanian'
v = json.load(open(hf_hub_download(model, 'vocab.json')))
m = Wav2Vec2ForCTC.from_pretrained(model).cuda().eval()
print(v)
r = 24000
evidence = {}


def align(y, t):
    a = resample_poly(y, 2, 3)
    a = (a - a.mean()) / a.std()
    with torch.no_grad():
        lp = (
            m(torch.tensor(a, dtype=torch.float32, device='cuda')[None])
            .logits[0]
            .log_softmax(-1)
            .cpu()
            .numpy()
        )
    text = '|'.join(re.findall(r'\w+', t.lower()))
    seq = [v[c] if c in v else v[c.upper()] for c in text]
    if 'berniukas' in text:

        def cost(txt):
            ids = [v[c] if c in v else v[c.upper()] for c in txt]
            return torch.nn.functional.ctc_loss(
                torch.tensor(lp)[:, None],
                torch.tensor(ids),
                [len(lp)],
                [len(ids)],
                blank=m.config.pad_token_id,
                reduction='sum',
            ).item()

        evidence[name] = cost(text.replace('berniukas', 'merniukas')) - cost(text)
    spans = _viterbi_ctc_align(lp, seq, m.config.pad_token_id)
    edges = [
        (spans[j - 1][1] + spans[j + 1][0]) * 0.5 / len(lp) for j, c in enumerate(text) if c == '|'
    ]
    return np.array([0, *edges, 1]) * len(y) / r


out = {}
for line in open('inputs.jsonl'):
    a = json.loads(line)
    name = a['id']
    x, sr = sf.read(a['audio_path'])
    assert sr == 24000
    t = json.load(open('rain.json'))[int(name[1:])][0]
    samples = np.flatnonzero(abs(x) > abs(x).max() * 0.01)
    off = max(0, samples[0] - 960)
    y = x[off : samples[-1] + 960]
    out[name] = (align(y, t) + off / r).tolist()
json.dump(out, open('edges.json', 'w'))

json.dump(evidence, open('onsets.json', 'w'))
