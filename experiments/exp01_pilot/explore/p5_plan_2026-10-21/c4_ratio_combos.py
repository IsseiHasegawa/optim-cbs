# Time ratio (slowest / fastest method) at equal loss over all combinations of one 1x B=256 centre-LR run per method.
from load import *
import itertools
M = ("adamw", "soap", "muon", "klsoap")
cur = {r: [(s, l) for s, l, *_ in load(r)[0] if s <= 2298] for r in RUNS if parse(r)[1] == 256}
def t(r, L): return next((s for s, l in cur[r] if l <= L), None)
for L in (4.0, 3.95, 3.92, 3.90, 3.88, 3.86, 3.84):
    by = {m: [t(r, L) for r in cur if parse(r)[0] == m] for m in M}
    rr = [max(c) / min(c) for c in itertools.product(*[by[m] for m in M]) if all(c)]
    print(L, "combinations with every run reaching:", len(rr), "of", 81,
          ("ratio %.2f-%.2f" % (min(rr), max(rr))) if rr else "-", {m: sum(1 for x in by[m] if x) for m in M})
