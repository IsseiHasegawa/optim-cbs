# Model (ii) applied to all four methods at once (each method's own D and q), for each run set, to check H1 of the review.
from load import *
import math
SK1, UC, SK8, C5, C10 = 2298, 3375.68, 18381, 5110, 10220
pts8 = sorted({-(-k * 20423 // 200) for k in range(1, 201)})
M = ("adamw", "soap", "muon", "klsoap")
def L1(r, t): return [l for s, l, *_ in load(r)[0] if s <= t][-1]
def runset(tag):
    out = {}
    for m in M:
        rs = [r for r in RUNS if parse(r) == (m, 256)]
        pick = [r for r in rs if r.endswith(tag)] if tag else [r for r in rs if not r.endswith("_c") and not r.endswith("_r2")]
        out[m] = pick[0]
    return out
for tag in ("_c", "_r2", ""):
    rs = runset(tag)
    base = {m: L1(rs[m], SK1) for m in M}
    Dm = {m: L1(rs[m], SK1 // 2) - base[m] for m in M}
    qm = {m: Dm[m] / (L1(rs[m], 1148 // 2) - L1(rs[m], 1148)) for m in M}
    for qmode in ("obs", "1"):
        for anchor in ("end", "mid"):
            def L(m, t):
                q = qm[m] if qmode == "obs" else 1.0
                # D measured over [1149,2298]: 'end' treats it as the slope at 2298, 'mid' at the log-midpoint (1625)
                ref = SK1 if anchor == "end" else SK1 / math.sqrt(2)
                d_end = Dm[m] * (q ** math.log2(SK1 / ref)) if q != 1 else Dm[m]
                x = math.log2(t / SK1)
                return base[m] - (d_end * x if q == 1 else d_end * (q ** x - 1) / math.log(q))
            T = max(L(m, C5) for m in M); slow = max(M, key=lambda m: L(m, C5))
            first = {m: next((t for t in pts8 if t >= SK1 and L(m, t) <= T), None) for m in M}
            lowered = any(v is not None and v < UC for v in first.values())
            lmin = min(L(m, t) for m in M for t in pts8 if SK1 <= t < UC)
            Tl = (lmin - 1e-4) if lowered else T
            tm = {m: next((t for t in pts8 if L(m, t) <= Tl), None) for m in M}
            print(f"set{tag or '_r1'} q={qmode:3s} D@{anchor}: slowest@5110={slow} T={T:.3f} lowered={lowered} "
                  f"T_used={Tl:.3f}; reach of T_used: " + ", ".join(f"{m}={tm[m]}" for m in M)
                  + f" | time-margin 12513 ok={all(v is not None and v <= 12513 for v in tm.values())}")
