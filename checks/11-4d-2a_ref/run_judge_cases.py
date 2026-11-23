#!/usr/bin/env python3
"""Spec 11-4d-2a appendix A.3, the judge side of README_ref.md sec. 2 step 4: run judge's run() on every made-up case
of make_judge_cases.py and write <case>/out/ (judge.json, table.md, draws.npz, summary.json) with judge's
write_outputs, as the judge command does after its guards (addendum B.1: the fake repository and the case's SHA-256).

    python -B checks/11-4d-2a_ref/run_judge_cases.py --cases <cases folder> [--scripts <repo>/scripts]

The cases are run in the order of <cases>/index.json. If any <case>/out/ exists, nothing is written. A case where
run() raises JudgeError is printed (name, kind, message) and left without out/; any other exception is an unexpected
stop, printed with its type. Exit 1 if there was an unexpected stop, else 0. scripts/track3_muonh_s3_judge.py is
only imported.
"""
import argparse
import json
import platform
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", required=True, help="the folder of make_judge_cases.py (with index.json)")
    ap.add_argument("--scripts", default=str(Path(__file__).resolve().parent.parent.parent / "scripts"),
                    help="the repository's scripts (default ../../scripts from this file)")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(args.scripts).resolve()))
    import track3_muonh_s3_judge as J

    cases = Path(args.cases)
    index = json.loads((cases / "index.json").read_text())
    there = [c["name"] for c in index["cases"] if (cases / c["name"] / "out").exists()]
    if there:
        print(f"out/ exists in {there}: nothing is written", file=sys.stderr)
        return 1
    head = J.git("rev-parse", "HEAD").strip()
    written, stopped, unexpected = [], [], []
    for c in index["cases"]:
        root = cases / c["name"]
        try:
            res = J.run(root, root / "fake_repo", c["s2_plan_sha256"])
        except J.JudgeError as e:
            stopped.append(c)
            print(f"JudgeError {c['name']} ({c['kind']}): {e}")
            continue
        except Exception as e:  # noqa: BLE001 - every other exception is reported and the next case is run
            unexpected.append(c)
            print(f"UNEXPECTED {c['name']} ({c['kind']}): {type(e).__name__}: {e}")
            continue
        res["environment"] = dict(numpy=J.np.__version__, python=platform.python_version(),
                                  platform=platform.platform(), machine=platform.machine(), head=head)
        J.write_outputs(root / "out", res)
        written.append(c)
        print(f"written  {c['name']} ({c['kind']}): {res['summary']['main_conclusion']}")

    def kinds(xs):
        return ", ".join(f"{k} {sum(x['kind'] == k for x in xs)}" for k in ("compare", "stop"))

    print(f"written {len(written)} ({kinds(written)}); JudgeError {len(stopped)} ({kinds(stopped)}); "
          f"unexpected stops {len(unexpected)} ({kinds(unexpected)})")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
