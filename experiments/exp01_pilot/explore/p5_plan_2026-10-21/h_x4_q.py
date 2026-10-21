from load import *
import math
exec(open("f_consistent.py").read().split("for tag in")[0])
print("per-run D(2298) and q (D(2298)/D(1148)):")
for m in M:
    for r in [r for r in RUNS if parse(r) == (m, 256)]:
        d1 = L1(r, 574) - L1(r, 1148); d2 = L1(r, 1149) - L1(r, 2298)
        print(f"  {m:7s} {r.split('_s101_')[1]:24s} D={d2:.3f} q={d2/d1:.2f}")
print("\nX4 under model (ii): lowered target vs target(0.5) = max_m L(10220)")
for tag in ("_c", "_r2", ""):
    rs = runset(tag)
    base = {m: L1(rs[m], SK1) for m in M}
    Dm = {m: L1(rs[m], SK1 // 2) - base[m] for m in M}
    qm = {m: Dm[m] / (L1(rs[m], 1148 // 2) - L1(rs[m], 1148)) for m in M}
    for qmode in ("obs", "1"):
        for anchor in ("end", "mid"):
            def L(m, t):
                q = qm[m] if qmode == "obs" else 1.0
                ref = SK1 if anchor == "end" else SK1 / math.sqrt(2)
                d_end = Dm[m] * (q ** math.log2(SK1 / ref)) if q != 1 else Dm[m]
                x = math.log2(t / SK1)
                return base[m] - (d_end * x if q == 1 else d_end * (q ** x - 1) / math.log(q))
            T = max(L(m, C5) for m in M); T50 = max(L(m, C10) for m in M)
            first = {m: next((t for t in pts8 if t >= SK1 and L(m, t) <= T), None) for m in M}
            lowered = any(v is not None and v < UC for v in first.values())
            if lowered:
                lmin = min(L(m, t) for m in M for t in pts8 if SK1 <= t < UC)
                print(f"  set{tag or '_r1'} q={qmode} D@{anchor}: lowered {lmin-1e-4:.3f} vs target(0.5) {T50:.3f} -> at or below: {lmin-1e-4 <= T50}")
