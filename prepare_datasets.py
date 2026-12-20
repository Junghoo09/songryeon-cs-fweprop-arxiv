"""Deterministic dataset staging for TinyShakespeare and Penn Treebank (char-PTB)."""
import hashlib
import urllib.request
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "data_arxiv"
OUT.mkdir(parents=True, exist_ok=True)

ts = urllib.request.urlopen(
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=20
).read()
a_ts = np.frombuffer(ts, dtype=np.uint8).copy()
n_ts = int(len(a_ts) * 0.9)
np.save(OUT / "lm_train.npy", a_ts[:n_ts])
np.save(OUT / "lm_val.npy", a_ts[n_ts:])

for split, fn, cap in [("train", "ptb.train.txt", 1115394), ("val", "ptb.valid.txt", 120000)]:
    raw = urllib.request.urlopen(
        f"https://raw.githubusercontent.com/wojzaremba/lstm/master/data/{fn}", timeout=20
    ).read().replace(b"\r\n", b"\n")
    arr = np.frombuffer(raw, dtype=np.uint8).copy()[:cap]
    np.save(OUT / f"ptb_{split}.npy", arr)

for f in ("lm_train.npy", "lm_val.npy", "ptb_train.npy", "ptb_val.npy"):
    p = OUT / f
    print(f, hashlib.sha256(p.read_bytes()).hexdigest())
