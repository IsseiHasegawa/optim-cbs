# Bcrit needed for a B to pass the time margin, under B S(B) = Sinf (B + Bcrit) (warmup ignored: a lower bound),
# given the token fraction a at which the B=256 reference run reaches the target.
f = 0.9 / 1.4689655172413793
for a in (0.17, 0.25, 0.255, 0.34, 0.375, 0.39, 0.52):
    R = f / a
    print(a, {B: max(0, round((B - R * 256) / (R - 1))) if R > 1 else None for B in (512, 1024, 2048, 4096)})
