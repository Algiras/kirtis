import numpy as np
import soundfile as sf

parts = []
for i in [1, 2, 6, 7]:
    for d in ['../..', '.', '../../google']:
        x, r = sf.read(f'{d}/s{i - 1:02}.wav')
        assert r == 24000
        parts.extend([x, np.zeros(11520)])
    parts.append(np.zeros(14000))
sf.write('accents.wav', np.concatenate(parts), 24000)
