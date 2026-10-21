# X6: loss drop over one 8x B=256 point interval (102.1 updates) at t = 3,400-9,000, from the per-doubling drop D of
# each method (centre runs) extended with its observed shrink factor q or without shrink (q = 1).
import math
D = {"soap": (0.1260, 0.642), "klsoap": (0.1296, 0.586), "muon": (0.2607, 0.565), "adamw": (0.4690, 0.516)}
for t in (3400, 6000, 9000):
    v = [d0 * (qq ** math.log2(t / 2298)) * 102.1 / (t * math.log(2)) for d0, q in D.values() for qq in (q, 1.0)]
    print(t, round(min(v), 4), round(max(v), 4))
print("thresholds on the 3,472 basis:", round(18381 / 3472, 2), round(10220 / 3472, 2),
      round(18381 / 1.4689655172413793 / 3472, 2))
