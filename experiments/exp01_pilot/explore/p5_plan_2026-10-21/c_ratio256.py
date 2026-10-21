# (C) 1x B=256 centre runs (round-2 _c and the round-1 runs): time ratio r(L) = t_slow(L) / t_fast(L) at equal loss,
# for loss levels reached by both before the 1x decay start (update 2298 = 8x B=256 updates are identical up to here).
from load import *
import math
SK = 2298
M = ("adamw", "soap", "muon", "klsoap")
cells = {m: [r for r in RUNS if parse(r) == (m, 256)] for m in M}
cur = {r: [(s, l) for s, l, *_ in load(r)[0] if s <= SK] for m in M for r in cells[m]}
def t_reach(r, level):
    for s, l in cur[r]:
        if l <= level: return s
    return None
# loss at 2298 per run and the lowest loss
for m in M:
    print(m, {r.split("_s101_")[1]: round(cur[r][-1][1], 4) for r in cells[m]}, "at step", cur[cells[m][0]][-1][0])
cen = {m: [r for r in cells[m] if r.endswith("_c")][0] for m in M}
print("\nr(L) = t_reach(AdamW centre) / t_reach(method centre), levels from 5.0 down to AdamW's loss at 2298:")
lv = [5.0, 4.6, 4.3, 4.1, 4.0, 3.95, 3.92, 3.90]
print("level   " + "  ".join(f"{m:>14s}" for m in M))
for L in lv:
    row = []
    for m in M:
        t = t_reach(cen[m], L); row.append(f"{str(t):>6s}")
    ta = t_reach(cen["adamw"], L)
    rat = [f"{(ta / t_reach(cen[m], L)):.2f}" if ta and t_reach(cen[m], L) else "-" for m in ("soap", "muon", "klsoap")]
    print(f"{L:5.2f}  t: " + " ".join(row) + "   r(adamw/soap,muon,klsoap) = " + ", ".join(rat))
# all runs (pairs) for robustness at the deepest common levels
print("\nall valid centre runs: reach steps at 4.0 / 3.95 / 3.92 / 3.90")
for m in M:
    for r in cells[m]:
        print(f"  {m:7s} {r.split('_s101_')[1]:24s}", [t_reach(r, L) for L in (4.0, 3.95, 3.92, 3.90)])
