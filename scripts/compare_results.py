"""Compare numeric values of the paper's original results with a re-run.

Run from the paper/ directory. Defaults match the repository layout:
  original  experiments/results            (from the shared Overleaf snapshot)
  re-run    experiments/results_rerun_mac  (Mac re-run, 2026-09-22)
The comparison rule is unchanged from the version used on 2026-09-22: keys whose name contains
any SKIP substring are ignored, and a value differs if it exceeds both ABS and REL * |original|.

Usage:  python ../scripts/compare_results.py [files ...] [--orig DIR] [--rerun DIR] [--show-skipped]
"""
import argparse
import json
import re
from pathlib import Path

SKIP = ("elapsed", "sha", "python", "numpy", "torch", "platform", "environment", "time", "mantissa")
REL, ABS = 1e-4, 1e-9  # differences below these are treated as floating-point noise
FILES = ["general_curvature.json", "hyperball_state_probe.json", "soap_joint_memory.json",
         "soap_main_default.json", "soap_epsilon_control.json", "soap_basis_frozen_control.json"]


def leaves(x, path="", skipped=None):
    if isinstance(x, dict):
        for k, v in x.items():
            if not any(s in k.lower() for s in SKIP):
                yield from leaves(v, f"{path}.{k}", skipped)
            elif skipped is not None:
                skipped.add(f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]", skipped)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", default=FILES)
    p.add_argument("--orig", default="experiments/results")
    p.add_argument("--rerun", default="experiments/results_rerun_mac")
    p.add_argument("--show-skipped", action="store_true", help="list the ignored keys (by name pattern)")
    args = p.parse_args()
    orig_dir, new_dir = Path(args.orig), Path(args.rerun)
    for name in args.files:
        skipped = set()
        a = dict(leaves(json.loads((orig_dir / name).read_text()), skipped=skipped))
        b = dict(leaves(json.loads((new_dir / name).read_text()), skipped=skipped))
        common = a.keys() & b.keys()
        bad = sorted((k, a[k], b[k]) for k in common
                     if abs(a[k] - b[k]) > ABS and abs(a[k] - b[k]) > REL * abs(a[k]))
        missing = len(a.keys() ^ b.keys())
        verdict = "MATCH" if not bad and missing == 0 else "CHECK"
        print(f"{name}: {verdict}  (values compared: {len(common)}, mismatches: {len(bad)}, "
              f"keys in only one file: {missing})")
        for k, x, y in bad[:5]:
            print(f"    {k}: original {x:.6g} -> rerun {y:.6g}")
        if args.show_skipped:
            # collapse list indices so that repeated structures are listed once
            names = sorted({re.sub(r"\[\d+\]", "[*]", s) for s in skipped})
            print(f"    skipped key patterns ({len(names)}): " + ", ".join(names))


if __name__ == "__main__":
    main()
