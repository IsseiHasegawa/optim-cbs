# X7: token fraction of the 1x horizon at the first reach of deep loss levels, B=16 vs B=256 (centre-LR runs).
from load import *
S = {16: 40846, 256: 2553}
for m, L in {"adamw": 4.0, "soap": 3.9, "muon": 3.9, "klsoap": 3.85}.items():
    out = {}
    for B in (16, 256):
        v = []
        for r in [r for r in RUNS if parse(r) == (m, B)]:
            t = next((s for s, l, *_ in load(r)[0] if l <= L), None)
            v.append(round(t / S[B], 3) if t else None)
        out[B] = v
    print(m, L, out)
