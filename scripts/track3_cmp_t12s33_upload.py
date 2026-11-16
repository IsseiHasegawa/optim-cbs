"""exp03 TODO12 stages 3-2 and 3-3 (spec 14-6 sec. 7): uploads one run to W&B with scripts/upload_track3_cmp_wandb.py
(one of the 27 files of revision 7 (7), not changed), whose main() is called with two things replaced for the call
only and put back afterwards:

  - its PROJECT: soap-cbs-t12s33 (stage 3-1 and the other streams keep soap-cbs; todo12.md revision 10 (7));
  - wandb.init: the run's display name is the handle t12s33-<label>[r<n>]-j<job id>-r<NNN> (the job name, the job id
    and the run's serial in the job, sec. 3), which holds no K; the id stays the run_id (a rerun of the same id
    resumes it), and the ledger's wandb_run_name stays the run_id (README).

    WANDB_DIR=$PROJECT/wandb python scripts/track3_cmp_t12s33_upload.py <ledger path> [--attach <file> ...]

The copy runs it after each run (todo12_s33_anvil_run.sh), so its output goes to the run's copy.out only. A run that
was not uploaded is uploaded again with this file after every 3-3 job has left the queue. Exit codes as the original
(0 uploaded, 1 failed and recorded in the ledger, 2 refused); 2 also if the ledger cannot be read.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402
import upload_track3_cmp_wandb as U  # noqa: E402

PROJECT = "soap-cbs-t12s33"


def handle(rec):
    """The run's handle (sec. 3): its job name, job id and serial; no K."""
    return f"{rec['job_name']}-j{rec['job_id']}-r{rec['t12s33']['run_serial']}"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ledger")
    ap.add_argument("--attach", action="append", default=[])
    args = ap.parse_args(argv)
    try:
        name = handle(L.read_ledger(args.ledger))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"{args.ledger}: the ledger cannot be read for the handle ({type(e).__name__}); not uploaded",
              file=sys.stderr)
        return 2
    wandb, saved_init = None, None
    try:
        import wandb
        saved_init = wandb.init

        def init(*a, **kw):
            kw["name"] = name
            return saved_init(*a, **kw)
        wandb.init = init
    except Exception:  # noqa: BLE001 - the original's own import fails the same way and records it in the ledger
        wandb = None
    saved_project = U.PROJECT
    U.PROJECT = PROJECT
    try:
        return U.main(argv)
    finally:
        U.PROJECT = saved_project
        if wandb is not None:
            wandb.init = saved_init


if __name__ == "__main__":
    sys.exit(main())
