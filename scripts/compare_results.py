"""Compare numeric values of the paper's original results with a re-run.

Run from the paper/ directory. Defaults match the repository layout:
  original  experiments/results            (from the shared Overleaf snapshot)
  re-run    experiments/results_rerun_mac  (Mac re-run, 2026-09-22)
A value differs if |original - rerun| exceeds both ABS and REL * |original|. Keys that record timing,
hashes, versions or the machine are ignored (SKIP_EXACT / SKIP_PREFIX / SKIP_SUFFIX, matched on whole
key names). The rule used on 2026-09-22 matched substrings (LEGACY_SKIP) and so also ignored result keys
such as "B_times_one_minus_R" ("time") and "history_share" ("sha"); --legacy-skip reproduces it.

Usage:  python ../scripts/compare_results.py [files ...] [--orig DIR] [--rerun DIR] [--show-skipped] [--legacy-skip]
"""
import argparse
import json
import re
from pathlib import Path

LEGACY_SKIP = ("elapsed", "sha", "python", "numpy", "torch", "platform", "environment", "time", "mantissa")
SKIP_EXACT = {"environment", "python", "numpy", "torch", "platform", "time"}
SKIP_PREFIX = ("elapsed",)
SKIP_SUFFIX = ("sha256", "mantissa_bits")
REL, ABS = 1e-4, 1e-9  # differences below these are treated as floating-point noise
FILES = ["general_curvature.json", "hyperball_state_probe.json", "soap_joint_memory.json",
         "soap_main_default.json", "soap_epsilon_control.json", "soap_basis_frozen_control.json"]


def skip_key(k):
    k = k.lower()
    return k in SKIP_EXACT or k.startswith(SKIP_PREFIX) or k.endswith(SKIP_SUFFIX)


def legacy_skip_key(k):
    return any(s in k.lower() for s in LEGACY_SKIP)


def leaves(x, path="", skipped=None, skip=skip_key):
    if isinstance(x, dict):
        for k, v in x.items():
            if not skip(k):
                yield from leaves(v, f"{path}.{k}", skipped, skip)
            elif skipped is not None:
                skipped.add(f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]", skipped, skip)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", default=FILES)
    p.add_argument("--orig", default="experiments/results")
    p.add_argument("--rerun", default="experiments/results_rerun_mac")
    p.add_argument("--show-skipped", action="store_true", help="list the ignored keys (by name pattern)")
    p.add_argument("--legacy-skip", action="store_true", help="substring rule used on 2026-09-22")
    args = p.parse_args()
    orig_dir, new_dir = Path(args.orig), Path(args.rerun)
    skip = legacy_skip_key if args.legacy_skip else skip_key
    for name in args.files:
        skipped = set()
        a = dict(leaves(json.loads((orig_dir / name).read_text()), skipped=skipped, skip=skip))
        b = dict(leaves(json.loads((new_dir / name).read_text()), skipped=skipped, skip=skip))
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
