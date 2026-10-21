from load import *
M = ("adamw", "soap", "muon", "klsoap")
cells = {m: [r for r in RUNS if parse(r) == (m, 256)] for m in M}
def L(r, t):  # last point loss at or before t
    return [l for s, l, *_ in load(r)[0] if s <= t][-1]
print("drop per doubling of updates at 1x B=256 (constant LR phase, before the decay start 2298): L(t/2) - L(t)")
for m in M:
    for r in cells[m]:
        print(f"  {m:7s} {r.split('_s101_')[1]:24s}", {t: round(L(r, t // 2) - L(r, t), 4) for t in (1148, 1600, 2298)})
