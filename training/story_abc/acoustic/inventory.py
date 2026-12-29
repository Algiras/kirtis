import collections
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import parselmouth as pm
import soundfile as sf

from kirtis.audio.phrase import phrases

root = Path(os.environ['ROOT'])
sing = root / 'out/native-voice/sing'
rh = sing / 'rhythm'
liepa = sing.parent / 'matched-lt'
story = Path('..')
rows = json.load(open('../../set.json'))
storytexts = Path('clock.txt').read_text().splitlines()


def key(t):
    return ' '.join(re.findall(r'\w+', t.lower()))


checks = set(map(key, storytexts))
train = {key(t) for _, t, _ in rows[32:]}
out = open('extended.jsonl', 'w')
seen = {}
counts = collections.Counter()


def add(group, id, path, text, role, targets, source, **kwargs):
    x, r = sf.read(path, dtype='float32')
    if x.ndim == 2:
        x = x.mean(1)
    sha = hashlib.sha256(str(r).encode() + x.tobytes()).hexdigest()
    p = pm.Sound(x, r).to_pitch(0.01, 75, 440)
    hz = p.selected_array['frequency']
    voiced = hz[hz > 0]
    v = 20 * np.log10(1e-8 + np.sqrt(np.mean(x * x)))
    flags = []
    if len(voiced) < 4:
        flags.append('weak_voicing')
    if abs(x).max() >= 0.9999:
        flags.append('peak_at_limit')
    if v < -38:
        flags.append('quiet')
    if sha in seen:
        flags.append('duplicate')
    if key(text) in checks and role != 'evaluation':
        flags.append('story_overlap')
    if not targets:
        flags.append('missing_target')
    hop = r // 50
    curve = np.log10(1e-8 + np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1)) * 10
    obj = dict(
        pitch_t0=float(p.xs()[0]),
        pitch_10ms_hz=np.round(hz, 1).tolist(),
        energy_20ms_db=np.rint(curve).astype(int).tolist(),
        group=group,
        id=id,
        path=os.path.relpath(path, root),
        role=role,
        text=text,
        target=targets,
        source=source,
        audio_sha256=sha,
        duplicate_of=seen.get(sha),
        seconds=len(x) / r,
        sr=r,
        rms_db=float(v),
        voiced_share=len(voiced) / max(1, len(hz)),
        f0_hz_percentiles=np.percentile(voiced, [10, 50, 90]).tolist() if len(voiced) else [],
        in_story=key(text) in checks,
        in_train_text=key(text) in train,
        flags=flags,
        review='native_review_pending',
        phrase=phrases(text),
        **kwargs,
    )
    seen.setdefault(sha, id)
    counts[group] += 1
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=out)


times = json.load(open('../../times.json'))
for j, (k, t, ids) in enumerate(rows):
    add(
        'SING',
        k,
        sing / 'long/audio' / (k + '.flac'),
        t,
        'dev' if j < 32 else 'training',
        ids,
        'Kirtis phone IDs',
        word_times=times[k],
    )
print(counts, flush=True)
for rec in map(json.loads, open(liepa / 'native.jsonl')):
    add(
        'LIEPA3',
        rec['id'],
        root / rec['audio'],
        rec['text'],
        'candidate',
        rec['accented'],
        'existing automatic labels',
        speaker=rec['speaker'],
        provenance=rec['source'],
        phones=rec['phonemes'],
    )
print(counts, flush=True)
a = json.load(open(liepa / 'example.json'))
add(
    'Gemini',
    'matched',
    liepa / 'gemini-3.8-flash-tts-lt-LT.wav',
    a['text'],
    'reference',
    a['accented'],
    'matched automatic label',
)
snow = json.load(open(sing / 'snow.json'))[:8]
for variant in ['', '-lt-LT']:
    add(
        'Gemini',
        'snow' + variant,
        rh / f'gemini-3.8-flash-tts{variant}.wav',
        ' '.join(z[0] for z in snow),
        'reference',
        ' '.join(z[-1] for z in snow),
        'Kirtis prediction',
    )
for style in ['gentle', 'urgent']:
    add(
        'Gemini',
        style,
        rh / f'tiny/narration/google-{style}.wav',
        snow[5][0],
        'reference',
        snow[5][-1],
        'Kirtis prediction',
    )
rainrows = list(csv.DictReader(open('../../words.csv', encoding='utf-8-sig')))
for k in sorted({w['take'] for w in rainrows}):
    if k.startswith('google'):
        continue
    add(
        'rain_variants',
        k,
        Path('../../' + k + '.wav'),
        json.load(open('../../rain.json'))[int(k[-1])][0],
        'diagnostic',
        [w for w in rainrows if w['take'] == k],
        'rain automatic checks',
    )
for k in ['native-paced', 'tiny']:
    add(
        'matched_variants',
        k,
        liepa / (k + '.wav'),
        a['text'],
        'diagnostic',
        a['accented'],
        'matched automatic label',
    )
for i, line in enumerate(json.load(open('../../gold.json'))):
    add(
        'Gemini',
        f'rain{i}',
        Path(f'../../google{i}.wav'),
        json.load(open('../../rain.json'))[i][0],
        'reference',
        line,
        'existing rain targets',
        checks=[w for w in rainrows if w['take'] == 'google' + str(i)],
    )
for d, group in [
    (story, 'current'),
    (story / 'new', 'post'),
    (story / 'google', 'Gemini'),
    (Path('.'), 'acoustic'),
    (Path('half'), 'half'),
]:
    if not (d / 'words.csv').exists():
        continue
    labels = list(csv.DictReader(open(d / 'words.csv', encoding='utf-8-sig')))
    for j, t in enumerate(storytexts):
        ws = [w for w in labels if int(w['line']) == j + 1]
        assert len(ws) == len(key(t).split())
        add(
            group,
            group + f'-s{j:02}',
            d / f's{j:02}.wav',
            t,
            'evaluation',
            ws,
            'per-word provenance',
        )
out.close()
print(counts)
