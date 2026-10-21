from load import *
import math
exec(open("f_consistent.py").read().split("for tag in")[0])
res = []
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
            T = max(L(m, C5) for m in M)
            first = {m: next((t for t in pts8 if t >= SK1 and L(m, t) <= T), None) for m in M}
            lowered = any(v is not None and v < UC for v in first.values())
            lmin = min(L(m, t) for m in M for t in pts8 if SK1 <= t < UC)
            Tl = (lmin - 1e-4) if lowered else T
            out = {}
            for mg in (0.094, 0.252):
                tm = {m: next((t for t in pts8 if t <= SK8 and L(m, t) <= Tl - mg), None) for m in M}
                out[mg] = all(v is not None for v in tm.values())
            res.append((tag or "_r1", qmode, anchor, lowered, out[0.094], out[0.252]))
            print(f"set{tag or '_r1'} q={qmode} D@{anchor} lowered={lowered}: refs pass m=0.094: {out[0.094]}, m=0.252: {out[0.252]}")
print("pass counts over 12 variants: 0.094 ->", sum(r[4] for r in res), "; 0.252 ->", sum(r[5] for r in res))
