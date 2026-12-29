import json
from pathlib import Path

import numpy as np
import parselmouth as pm
import soundfile as sf
import torch
from abcnet import Model
from controller import encode
from parselmouth.praat import call
from scipy.ndimage import gaussian_filter1d

from kirtis.audio.phrase import phrases

r = 24000
model = Model()
model.load_state_dict(torch.load('abc.pt', weights_only=True))
model.eval()


@torch.no_grad()
def direct(y, t, ids, edges, control):
    focus = control.get('focus', [])
    x, p, _, spans = encode(t, ids, focus=focus)
    pred = model(x[None], p[None])[0].numpy()
    snd = pm.Sound(y, r)
    f = snd.to_pitch(0.01, 75, 440)
    hz = f.selected_array['frequency']
    ok = hz > 0
    if not ok.any():
        raise ValueError(t)
    grid = np.arange(0.005, len(y) / r, 0.01)
    pitch = np.interp(grid, f.xs()[ok], np.log(hz[ok]))
    src = gaussian_filter1d(pitch - np.median(np.log(hz[ok])), 4)
    rate = np.ones_like(grid)
    gain = np.zeros_like(grid)
    shift = np.zeros_like(grid)
    chunks = phrases(t, focus)
    energy = np.log(1e-5 + np.sqrt(np.mean(y[: len(y) // 240 * 240].reshape(-1, 240) ** 2, axis=1)))
    energy -= np.percentile(energy, 75)
    pauses = []
    for (i, lo, h), z in zip(spans, pred, strict=False):
        a, b = np.interp([lo, h], [0, 1], edges[i : i + 2])
        sel = (grid >= a) & (grid < b)
        if not sel.any():
            continue
        strength = float(i in focus) + 0.32 * (float(torch.sigmoid(torch.tensor(z[6]))) - 0.5)
        local = control.get('words', {}).get(str(i), {})
        speed = local.get('duration', control.get('duration', 1))
        rate[sel] = np.clip(
            (0.19 * np.exp(z[0]) / max(0.02, b - a)) ** 0.26 * speed * (1 + 0.09 * strength),
            0.82,
            1.26,
        )
        curve = np.interp((grid[sel] - a) / (b - a), [0.22, 0.5, 0.78], z[1:4] / 6)
        tune = np.interp(
            (grid[sel] - edges[i]) / (edges[i + 1] - edges[i]),
            [0, 0.5, 1],
            local.get('pitch', [0, 0, 0]),
        )
        shift[sel] = np.clip(
            0.26 * (curve - src[sel]) * 12 / np.log(2)
            + strength * 1.3
            + control.get('pitch', 0)
            + tune,
            -4,
            4,
        )
        gain[sel] = (
            np.clip(0.14 * (z[4] - np.median(energy[: len(grid)][sel[: len(energy)]])), -0.12, 0.12)
            + 0.14 * strength
            + local.get('db', control.get('db', 0)) * 0.11513
        )
        if h == 1 and chunks[i]['boundary'] and i + 1 < len(chunks):
            pauses.append((b, local.get('pause', np.clip(z[5] / 6, 0, 0.24))))
    manip = call(
        pm.Sound(y * np.exp(np.interp(np.arange(len(y)) / r, grid, gaussian_filter1d(gain, 3))), r),
        'To Manipulation',
        0.01,
        75,
        440,
    )
    tier = call(manip, 'Extract pitch tier')
    shift = gaussian_filter1d(shift, 2)
    for j in range(1, call(tier, 'Get number of points') + 1):
        u = call(tier, 'Get time from index', j)
        call(
            tier, 'Multiply frequencies', u - 1e-6, u + 1e-6, 2 ** (np.interp(u, grid, shift) / 12)
        )
    call([tier, manip], 'Replace pitch tier')
    dur = call(manip, 'Extract duration tier')
    rate = gaussian_filter1d(rate, 3)
    for u, v in zip(grid[::2], rate[::2], strict=False):
        call(dur, 'Add point', u, v)
    call([dur, manip], 'Replace duration tier')
    out = call(manip, 'Get resynthesis (overlap-add)').values[0].copy()
    for b, pause in reversed(pauses):
        center = int(np.interp(b, grid, np.cumsum(rate) * 0.01) * r)
        ix = np.arange(max(240, center - 1440), min(center + 1440, len(out) - 240), 120)
        if not len(ix):
            continue
        j = min(ix, key=lambda i: np.mean(out[i - 120 : i + 120] ** 2))
        if np.std(out[j - 120 : j + 120]) < 0.015:
            out[j - 120 : j] *= np.linspace(1, 0, 120)
            out[j : j + 120] *= np.linspace(0, 1, 120)
            out = np.insert(out, j, np.zeros(int(r * pause * 0.45)))
    assert np.isfinite(out).all()
    return out / max(1, np.max(abs(out)) / 0.95)


if __name__ == '__main__':
    Path('new').mkdir(exist_ok=True)
    edges = json.load(open('edges.json'))
    controls = json.load(open('controls.json'))
    ab = []
    for i, (t, ids, *_) in enumerate(json.load(open('rain.json'))):
        k = f's{i:02}'
        y, s = sf.read(k + '.wav')
        assert s == r
        z = direct(y, t, ids, edges[k], controls.get(str(i + 1), {}))
        sf.write('new/' + k + '.wav', z, r)
        if i + 1 in [8, 9, 14, 15, 29, 30]:
            ab.extend([y, np.zeros(8500), z, np.zeros(16000)])
    sf.write('ab.wav', np.concatenate(ab), r)
