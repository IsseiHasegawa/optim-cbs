"""P3-C7 diagnostic of README "P3-C7: clarification before job 2 (P3C7-C1)" (decided 2026-10-22 03:02 EDT): the shared
point evaluations (388, 408), final_val_loss_full_fp32 and the pre-clip gradient norms of updates 376-408 of R4 (job 2)
against R3 (job 1), and the first differing gradient-norm update of R4 against R3 and against R1 (and, as an extra
record, of R3 against R1), for the four methods, with the rules of "Criteria" as p3c7_check.py implements them
(compare_points, compare_final, compare_norms; null and NaN included), on the SHA-256 checked copies that
p3c7_check.read_jobdata reads. Recorded per run (R3, R4): state, position in the job, host, GPU model, the ledger's
whole env dict, import_s and startup_s. Whether R4 and R3 are equal is read from these fields together with the runs'
states and p3c7_job2.json (P3C7-C1), not summarised here. Only functions of p3c7_check.py and p3c7_runs.py
(unchanged since 5aa8058) are used.

Run on the Mac from the repository root, after the copy of job 2 and p3c7_check.py 2:
  .venv/bin/python experiments/exp01_pilot/explore/p3c7_diag_2026-10-22/diag_r4_r3_runs.py <job 1 id> <job 2 id> \
      --commit <hash>
Writes experiments/exp01_pilot/results/p3c7_diag_r4_r3.json (never overwritten). It does not read W&B.
Exit 0: written. 3: not written (an argument error, an existing output, a copy error, an unreadable input).
"""
import argparse
import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))  # experiments/exp01_pilot

import p3c7_check as K  # noqa: E402
import p3c7_runs as R  # noqa: E402

NORM_KEYS = ("equal", "shared", "n_shared", "n_different", "first_difference", "note")


def record(d, r):
    led = d["copy"].json(f"ledger/{r['run_id']}.json") or {}
    tp = led.get("throughput") or {}
    return dict(run_id=r["run_id"], n=r["n"], state=r["state"], reasons=r["reasons"], host=led.get("host"),
                gpu_model=led.get("gpu_model"), env=led.get("env"), import_s=tp.get("import_s"),
                startup_s=tp.get("startup_s"))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job1_id")
    p.add_argument("job2_id")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded)")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    j1, j2 = R.check_id(args.job1_id, None), R.check_id(args.job2_id, None)
    out = K.REPO / K.RESULTS / "p3c7_diag_r4_r3.json"
    if out.exists():
        print(f"ERROR: {out} exists; never overwritten", file=sys.stderr)
        return 3
    in_dir = K.REPO / "logs" / "exp01_P3C7"
    d1 = K.read_jobdata(in_dir, 1, j1, None, str(K.REPO))
    d2 = K.read_jobdata(in_dir, 2, j2, j1, str(K.REPO))
    methods = {}
    for m in R.METHODS:
        r1, r3, r4 = d1["runs"][(m, "R1")], d1["runs"][(m, "R3")], d2["runs"][(m, "R4")]
        e = dict(points=K.compare_points(r4, r3), final=K.compare_final(r4, r3), grad_norms=K.compare_norms(r4, r3),
                 grad_norms_other={name: {k: v for k, v in K.compare_norms(x, y).items() if k in NORM_KEYS}
                                   for name, x, y in (("R4-R1", r4, r1), ("R3-R1 (extra record)", r3, r1))},
                 records=dict(R3=record(d1, r3), R4=record(d2, r4)))
        methods[m] = e
        print(f"{m}: R3 {e['records']['R3']['state']}, R4 {e['records']['R4']['state']}; R4-R3 points "
              f"{e['points']['equal']}, final {e['final']['equal']}, grad norms {e['grad_norms']['equal']} (first "
              f"{e['grad_norms'].get('first_difference')}); R4-R1 grad norms {e['grad_norms_other']['R4-R1']['equal']} "
              f"(first {e['grad_norms_other']['R4-R1'].get('first_difference')})")
    doc = dict(script=str(HERE.relative_to(HERE.parents[4])), readme="P3-C7: clarification before job 2 (P3C7-C1)",
               commit=args.commit, job1_id=j1, job2_id=j2, inputs={f"j{d['copy'].job_id}": dict(
                   dir=str(d["copy"].root.resolve()), sha256=d["copy"].inp.sha256, absent=sorted(d["copy"].absent))
                   for d in (d1, d2)},
               methods=methods)
    K.write_new(out, doc)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:
        traceback.print_exc()
        sys.exit(3)
