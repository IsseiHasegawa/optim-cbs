"""Compare numeric values between the original results (results_original) and re-run results (results)."""
import json, sys
from pathlib import Path

SKIP = ("elapsed", "sha", "python", "numpy", "torch", "platform", "environment", "time", "mantissa")
REL, ABS = 1e-4, 1e-9  # differences below these are treated as floating-point noise
orig_dir, new_dir = Path("experiments/results_original"), Path("experiments/results")

def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if not any(s in k.lower() for s in SKIP):
                yield from leaves(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)

for name in sys.argv[1:]:
    o, n = orig_dir / name, new_dir / name
    a = dict(leaves(json.loads(o.read_text())))
    b = dict(leaves(json.loads(n.read_text())))
    common = a.keys() & b.keys()
    bad = [(k, a[k], b[k]) for k in common
           if abs(a[k] - b[k]) > ABS and abs(a[k] - b[k]) > REL * abs(a[k])]
    missing = len(a.keys() ^ b.keys())
    verdict = "MATCH" if not bad and missing == 0 else "CHECK"
    print(f"{name}: {verdict}  (values compared: {len(common)}, mismatches: {len(bad)}, keys in only one file: {missing})")
    for k, x, y in bad[:5]:
        print(f"    {k}: original {x:.6g} -> rerun {y:.6g}")
