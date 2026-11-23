#!/usr/bin/env python3
"""Appendix A.3 of spec 11-4d-2a: compare judge's <case>/out/summary.json with the reference's
<case>/out_ref/summary.json on the made-up cases of make_judge_cases.py (index.json). Review AI (観点3).

    python -B compare_summaries.py --cases <cases folder> [--run-ref --scripts <repo>/scripts [--ref <folder>]]

--run-ref first runs the reference's run(case, case/fake_repo, the case's fake stage-2 SHA-256) on every case that has
no out_ref/ yet (it writes out_ref/ in the case; a stop leaves none). A compare case passes when every field of A.3
agrees; a stop case passes when neither out/ nor out_ref/ exists (both tools stopped). Exit 0 only if all pass.
"""
import argparse
import json
import math
import sys
from pathlib import Path

H = math.log(2) / 100_000
EXACT_CONFIG = ("role_kind", "state", "case", "outcome", "word", "n_undetermined", "n_missing_only")
GRID_CONFIG = ("D", "lo", "hi")
NEAR_CONFIG = ("ln_T_star", "ln_steps_star")


def near(a, b, tol, what, out):
    if (a is None) != (b is None):
        out.append(f"{what}: judge {a}, ref {b} (null on one side)")
    elif a is not None and not abs(a - b) <= tol:
        out.append(f"{what}: judge {a}, ref {b} (|diff| {abs(a - b):.3g} > {tol:.3g})")


def same(a, b, what, out):
    if a != b:
        out.append(f"{what}: judge {a!r}, ref {b!r}")


def compare(j, r):
    out = []
    same(j.get("schema"), r.get("schema"), "schema", out)
    same(j.get("manifest_sha256"), r.get("manifest_sha256"), "manifest_sha256", out)
    for k in ("sigma_hat", "sigma_hat_steps", "sigma_a"):
        near(j.get(k), r.get(k), 1e-9, k, out)
    same(sorted(j["fixed"]), sorted(r["fixed"]), "fixed units", out)
    for u in sorted(set(j["fixed"]) & set(r["fixed"])):
        for f in ("state", "class"):
            same(j["fixed"][u].get(f), r["fixed"][u].get(f), f"{u}.{f}", out)
        near(j["fixed"][u].get("ln_kstar"), r["fixed"][u].get("ln_kstar"), 1e-9, f"{u}.ln_kstar", out)
    same(sorted(j["configs"]), sorted(r["configs"]), "configurations", out)
    for k in sorted(set(j["configs"]) & set(r["configs"])):
        a, b = j["configs"][k], r["configs"][k]
        for f in EXACT_CONFIG:
            same(a.get(f), b.get(f), f"{k}.{f}", out)
        for f in GRID_CONFIG:
            near(a.get(f), b.get(f), H / 4 + 1e-9, f"{k}.{f}", out)
        for f in NEAR_CONFIG:
            near(a.get(f), b.get(f), 1e-9, f"{k}.{f}", out)
    same(j.get("main_conclusion"), r.get("main_conclusion"), "main_conclusion", out)
    ej, er = j["env_check"], r["env_check"]
    for f in ("n_pairs", "verdict"):
        same(ej.get(f), er.get(f), f"env_check.{f}", out)
    for f in ("mean_d", "lo", "hi"):
        near(ej.get(f), er.get(f), 1e-9, f"env_check.{f}", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--run-ref", action="store_true")
    ap.add_argument("--scripts")
    ap.add_argument("--ref")
    args = ap.parse_args(argv)
    cases = Path(args.cases)
    index = json.loads((cases / "index.json").read_text())
    if args.run_ref:
        sys.path.insert(0, str(Path(args.scripts).resolve()))
        sys.path.insert(0, str(Path(args.ref or Path(__file__).resolve().parent).resolve()))
        import track3_muonh_s3_judge_ref as R
        for c in index["cases"]:
            if (cases / c["name"] / "out_ref").exists():
                continue
            try:
                R.run(cases / c["name"], cases / c["name"] / "fake_repo", c["s2_plan_sha256"])
            except R.RefError as e:
                print(f"ref stopped on {c['name']}: {e}")
    bad = 0
    for c in index["cases"]:
        root = cases / c["name"]
        jo, ro = root / "out" / "summary.json", root / "out_ref" / "summary.json"
        if c["kind"] == "stop":
            problems = [f"{p.parent.name}/ exists" for p in (jo, ro) if p.parent.exists()]
        elif not jo.is_file() or not ro.is_file():
            problems = [f"missing {p.parent.name}/summary.json" for p in (jo, ro) if not p.is_file()]
        else:
            problems = compare(json.loads(jo.read_text()), json.loads(ro.read_text()))
        print(f"{'OK  ' if not problems else 'DIFF'} {c['name']}")
        for p in problems:
            print(f"     {p}")
        bad += bool(problems)
    print(f"{len(index['cases']) - bad} of {len(index['cases'])} cases agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
