from load import *
SK = 2298
M = ("adamw", "soap", "muon", "klsoap")
cen = {m: [r for r in RUNS if parse(r) == (m, 256) and r.endswith("_c")][0] for m in M}
cur = {m: [(s, l) for s, l, *_ in load(cen[m])[0] if s <= SK] for m in M}
def t(m, L): return next((s for s, l in cur[m] if l <= L), None)
print("level  t_adamw t_soap t_muon t_klsoap | slowest/fastest  muon/fastest  adamw/fastest")
for L in (5.0, 4.6, 4.3, 4.1, 4.0, 3.95, 3.92, 3.90, 3.88, 3.86):
    ts = {m: t(m, L) for m in M}
    have = {m: v for m, v in ts.items() if v}
    if len(have) < 2: continue
    fast = min(have.values())
    print(f"{L:4.2f}  " + " ".join(f"{str(ts[m]):>6s}" for m in M) + f" | {max(have.values())/fast:5.2f}"
          + (f"  {ts['muon']/fast:5.2f}" if ts['muon'] else "    -") + (f"  {ts['adamw']/fast:5.2f}" if ts['adamw'] else "    -"))
