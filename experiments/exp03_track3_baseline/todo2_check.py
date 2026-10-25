"""exp03 TODO2: the condition to submit B_full (spec 10-2 sec. 9.5). Standard library only (login node).

    python experiments/exp03_track3_baseline/todo2_check.py --gate-full [--ledger-dir $PROJECT/ledger/runs]

The latest det job is the largest job id among the ledgers of the det checks (orig, new, e25) that are not marked
invalid (scripts/track3_sweep_ledger.py invalidate, spec 10-2 revision 2, R11). The condition holds
when both comparisons of that job, compare_orig_new.json and compare_new_e25.json in its working directory, say pass
(scripts/track3_probe_compare.py). Nothing else is judged here. Exit 0 if it holds, 1 (with the reason) if not.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import track3_sweep_ledger as SL  # noqa: E402

COMPARES = ("compare_orig_new.json", "compare_new_e25.json")


def gate_full(ledger_dir):
    """(holds, lines to print)."""
    recs = [r for r in SL.load_all(ledger_dir) if r["check"] in SL.STAGES["det"] and not SL.is_invalid(r)]
    if not recs:
        ignored = SL.invalid_jobs(ledger_dir, "det")
        return False, [f"not met: no det ledger in {ledger_dir}"
                       + (f" (invalid jobs ignored: {', '.join(ignored)})" if ignored else "")]
    job = max({r["job_id"] for r in recs}, key=int)
    work = Path(next(r for r in recs if r["job_id"] == job)["work_dir"]).parent
    lines = [f"latest det job {job}: {work}"]
    holds = True
    for name in COMPARES:
        path = work / name
        try:
            verdict = json.loads(path.read_text()).get("verdict")
        except (OSError, ValueError) as e:
            lines.append(f"  {name}: cannot be read ({type(e).__name__})")
            holds = False
            continue
        lines.append(f"  {name}: {verdict}")
        holds = holds and verdict == "pass"
    lines.append("met: B_full may be submitted" if holds else "not met: both comparisons must say pass")
    return holds, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate-full", action="store_true", required=True)
    ap.add_argument("--ledger-dir", default=os.path.join(os.environ.get("PROJECT", ""), "ledger", "runs"))
    args = ap.parse_args(argv)
    holds, lines = gate_full(args.ledger_dir)
    print("\n".join(lines))
    return 0 if holds else 1


if __name__ == "__main__":
    sys.exit(main())
