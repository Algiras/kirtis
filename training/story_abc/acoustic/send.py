import concurrent.futures
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

rows = json.load(open('../../set.json'))


def send(j):
    p = Path(f'seg{j:04}.tar')
    with tarfile.open(p, 'w') as f:
        for k, *_ in rows[j : j + 96]:
            f.add('../../../../../../long/audio/' + k + '.flac', k + '.flac')
    for _i in range(5):
        try:
            subprocess.run(
                ['colab', 'upload', '-s', 'lt-acabc', str(p), '/content/' + p.name],
                timeout=95,
                check=True,
            )
            print(hashlib.sha256(p.read_bytes()).hexdigest(), p, flush=True)
            p.unlink()
            return
        except Exception:
            time.sleep(4)
    raise RuntimeError(p)


with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(pool.map(send, range(0, len(rows), 96)))
