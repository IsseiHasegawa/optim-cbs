# (D) Extrapolate the 1x B=256 constant-LR curves (updates <= 2298, identical to 8x B=256 up to there) to 8x updates.
# Model L(t) = a + b t^-c, fitted on windows [t0, 2298]; exploratory (extrapolation x8 in updates) 【推測】.
from load import *
import numpy as np
from scipy.optimize import curve_fit
SK1 = 2298; S8 = 20423; SK8 = 18381; UC = 3375.68; C5 = 5110; C3 = 3066; C10 = 10220
M = ("adamw", "soap", "muon", "klsoap")
cen = {m: [r for r in RUNS if parse(r) == (m, 256) and r.endswith("_c")][0] for m in M}
def f(t, a, b, c): return a + b * t ** (-c)
pts8 = sorted({-(-k * S8 // 200) for k in range(1, 201)})  # 8x B=256 point positions (token_points, B*L cancels)
res = {}
for t0 in (300, 600, 1000):
    fits = {}
    for m in M:
        d = np.array([(s, l) for s, l, *_ in load(cen[m])[0] if t0 <= s <= SK1])
        try:
            p, _ = curve_fit(f, d[:, 0], d[:, 1], p0=(3.0, 30.0, 0.5), bounds=([0, 0, 0.01], [10, 1e6, 3]), maxfev=200000)
        except Exception as e:
            p = None
        fits[m] = p
    res[t0] = fits
    print(f"\nfit window [{t0}, {SK1}]: a, b, c per method:", {m: (None if p is None else tuple(round(x, 3) for x in p)) for m, p in fits.items()})
    L = {m: (lambda t, p=fits[m]: f(np.asarray(t, float), *p)) for m in M}
    print("  predicted 8x loss at ckpt3 (3066) / u_c / ckpt5 (5110) / ckpt10 (10220) / S-K (18381):")
    for m in M:
        print(f"   {m:7s}", [round(float(L[m](t)), 3) for t in (C3, UC, C5, C10, SK8)])
    T = max(float(L[m](C5)) for m in M); setter = max(M, key=lambda m: float(L[m](C5)))
    reach = {m: next((t for t in pts8 if float(L[m](t)) <= T), None) for m in M}
    lowered = any(reach[m] < UC for m in M)
    lmin = min(float(L[m](t)) for m in M for t in pts8 if t < UC)
    Tl = lmin - 1e-4 if lowered else T
    print(f"  target(0.25) = {T:.3f} ({setter}); first reach {reach}; lowered: {lowered} -> {Tl:.3f}")
    for name, tg in (("rule", T), ("lowered", Tl)):
        out = []
        for mg in (0.0, 0.012, 0.069, 0.094, 0.252):
            rr = {m: next((t for t in pts8 if t <= SK8 and float(L[m](t)) <= tg - mg), "none<=S-K") for m in M}
            out.append(f"m={mg}: " + ", ".join(f"{m}={rr[m]}" for m in M))
        print(f"   reach (8x B=256 ref, <= S-K) of {name} target - m:\n     " + "\n     ".join(out))
    drop = {m: round(float(L[m](C5) - L[m](SK8)), 3) for m in M}
    print("  predicted drop L(5110) - L(18381):", drop)
    dlt = {m: round(float(np.mean([L[m](pts8[k-1]) - L[m](pts8[k]) for k in range(40, 60)])), 5) for m in M}
    print("  predicted drop per 8x point interval at 20-30%:", dlt)
