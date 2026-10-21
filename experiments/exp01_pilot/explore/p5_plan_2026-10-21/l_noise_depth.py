# The two noise scales against depth at 1x B=256 (cross-job pairs: round-1 runs vs the round-2 centre run _c):
# relative reach-update spread |Sa - Sb| / min at loss levels, and loss differences at fixed updates.
from load import *
M = ("adamw", "soap", "muon", "klsoap")
T = ST["values"]["targets"]["256 bf16"]["0.25"]
cur = {r: [(s, l) for s, l, *_ in load(r)[0] if s <= 2298] for r in RUNS if parse(r)[1] == 256}
def t(r, L): return next((s for s, l in cur[r] if l <= L), None)
def Lat(r, u): return [l for s, l in cur[r] if s <= u][-1]
for m in M:
    rs = [r for r in cur if parse(r)[0] == m]; c = [r for r in rs if r.endswith("_c")][0]; others = [r for r in rs if r != c]
    print(m)
    for L in (T, 4.5, 4.2, 4.0, 3.95, 3.9, 3.85):
        v = [round(abs(t(o, L) - t(c, L)) / min(t(o, L), t(c, L)), 3) for o in others if t(o, L) and t(c, L)]
        print("   level", round(L, 3), "relative reach spread", v)
    for u in (300, 639, 1280, 2298):
        print("   update", u, "loss difference", [round(abs(Lat(o, u) - Lat(c, u)), 3) for o in others])
