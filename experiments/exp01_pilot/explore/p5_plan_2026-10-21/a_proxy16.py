# Proxy A/B: 1x B=16 centre runs (round-2 _c) as stand-ins for 8x B=256 refs, by fraction of the horizon.
from load import *
S16 = 40846; SK = S16 - round(0.1 * S16)
runs = {m: [r for r in RUNS if parse(r) == (m, 16) and r.endswith("_c")][0] for m in ("adamw", "soap", "muon", "klsoap")}
cur = {m: load(r)[0] for m, r in runs.items()}
def loss_at_k(m, k): return [p for p in cur[m] if p[2] <= k <= p[3]][0][1]
def first_reach(m, level):
    for s, l, *_ in cur[m]:
        if l <= level: return s
    return None
L25 = {m: loss_at_k(m, 50) for m in cur}; L15 = {m: loss_at_k(m, 30) for m in cur}; L50 = {m: loss_at_k(m, 100) for m in cur}
print("L15/L25/L50 per method (point k=30/50/100):", {m: (round(L15[m],3), round(L25[m],3), round(L50[m],3)) for m in cur})
print("loss at 90% (S-K):", {m: round([l for s,l,*_ in cur[m] if s <= SK][-1],3) for m in cur})
# (A) own L25 - margin
margins = [0.012, 0.069, 0.094, 0.252]
print("(A) own L25 - margin: first reach as % of horizon (S-K = 90%)")
for mg in margins:
    print("  ", mg, {m: (round(100*first_reach(m, L25[m]-mg)/S16,1) if first_reach(m, L25[m]-mg) else None) for m in cur})
# (B) 8x rules applied by fraction: target = max over methods of L25 (point), depth fraction u_c/S = 0.16529
uc = 0.16528829 * S16
T = max(L25.values()); setter = max(L25, key=L25.get)
early = {m: first_reach(m, T) for m in cur}
print(f"(B) target(0.25) = {T:.4f} set by {setter}; first reach % =", {m: round(100*early[m]/S16,1) for m in cur}, " u_c % = 16.53")
fail = any(early[m] < uc for m in cur)
if fail:
    lmin = min(l for m in cur for s,l,*_ in cur[m] if s < uc); Tl = lmin - 1e-4
    who = [m for m in cur for s,l,*_ in cur[m] if s < uc and l == lmin]
    print(f"    depth condition fails -> lowered target {Tl:.4f} (l_min by {who})")
else:
    Tl = T
for tgt_name, tgt in (("rule target", T), ("lowered", Tl)):
    print(f"  reach % of {tgt_name} {tgt:.4f} - margin (binding = slowest):")
    for mg in [0.0] + margins:
        rr = {m: first_reach(m, tgt - mg) for m in cur}
        print("    ", mg, {m: (round(100*v/S16,1) if v else "never") for m, v in rr.items()})
# (E) per-interval drop near 25% and 50%
for frac, k in (("25%", 50), ("50%", 100)):
    d = {}
    for m in cur:
        a = loss_at_k(m, k - 5); b = loss_at_k(m, k + 5); d[m] = round((a - b) / 10, 4)
    print(f"(E) mean drop per interval around {frac} (k +-5):", d)
