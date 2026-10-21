# Rough 8x B=256 projection from the per-doubling loss drop D(t) = L(t/2) - L(t) measured at the end of the 1x B=256
# constant-LR phase (centre runs _c, t = 2298), assuming D shrinks by a constant factor q per doubling (q = the factor
# observed between t = 1148 and 2298, or q = 1: no further shrink). Exploratory 【推測】.
import math
SK1, UC, SK8, C5, C10 = 2298, 3375.68, 18381, 5110, 10220
D = {"soap": (0.1260, 0.1260 / 0.1962), "klsoap": (0.1296, 0.1296 / 0.2213), "muon": (0.2607, 0.2607 / 0.4613),
     "adamw": (0.4690, 0.4690 / 0.9098)}
def drop(m, t0, t1, q):  # integral of D over log2 t from t0 to t1
    d0, _ = D[m]; x0, x1 = math.log2(t0 / SK1), math.log2(t1 / SK1)
    return d0 * (x1 - x0) if q == 1 else d0 * (q ** x1 - q ** x0) / math.log(q)
def t_reach(m, t0, amount, q):  # time after t0 at which the drop from t0 equals amount (inf if never)
    d0, _ = D[m]; x0 = math.log2(t0 / SK1)
    if q == 1: return SK1 * 2 ** (x0 + amount / d0)
    v = q ** x0 + amount * math.log(q) / d0
    return SK1 * 2 ** (math.log(v) / math.log(q)) if v > 0 else math.inf
for m in D:
    print(f"{m:7s} D(2298) = {D[m][0]:.3f}, observed q = {D[m][1]:.2f}")
for q_name in ("observed", "1.0"):
    print(f"\nq = {q_name}")
    for m in ("soap", "klsoap"):
        q = D[m][1] if q_name == "observed" else 1
        print(f"  fastest = {m}: drop u_c -> S-K = {drop(m, UC, SK8, q):.3f}")
        for mg in (0.094, 0.252):
            tf = t_reach(m, UC, mg, q)
            print(f"    lowered target - {mg}: fastest reaches at {tf:,.0f}; slowest at r x that = "
                  + ", ".join(f"r={r}: {r * tf:,.0f}" for r in (2.2, 2.7)) + f"  (S-K = {SK8:,})")
        # delta_8x: drop over one 8x point interval (102.1 updates) around 20-30% (t ~ 5100)
        t = 5106; d_t = D[m][0] * (q ** math.log2(t / SK1) if q != 1 else 1)
        print(f"    drop per 8x point interval at t ~ 5100: {d_t * 102.1 / (t * math.log(2)):.4f}")
print("\nratio thresholds: lowering needs slowest/fastest > 5110/3376 =", round(5110 / 3375.68, 2),
      "; V3 (slowest reaches lowered target by S-K) needs r < 18381/3370 =", round(18381 / 3370, 2),
      "; lowered target at or below target(0.5) iff r >= 10220/3370 =", round(10220 / 3370, 2),
      "; time margin (c) at B=256: reach by 18381/1.46897 =", round(18381 / 1.46897), "-> r x 3370 <= that iff r <=",
      round(18381 / 1.46897 / 3370, 2), "; B=4096: 1148/1.46897 =", round(1148 / 1.46897, 1))
