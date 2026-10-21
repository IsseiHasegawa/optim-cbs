# The 1x loss margins m_m as time factors near the 1x crossings at B=256: reach(target - m_m) / reach(target).
from load import *
mm = ST["values"]["m_m"]
T = ST["values"]["targets"]["256 bf16"]["0.25"]
for m in mm:
    for r in [r for r in RUNS if parse(r) == (m, 256)]:
        c = [(s, l) for s, l, *_ in load(r)[0] if s <= 2298]
        t0 = next(s for s, l in c if l <= T); t1 = next((s for s, l in c if l <= T - mm[m]), None)
        print(m, r.split("_s101_")[1], t0, t1, round(t1 / t0, 3) if t1 else None)
