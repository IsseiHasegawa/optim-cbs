"""Diagnostic for check 1-C (2026-09-29): what happens to a child of the batch shell at the Slurm time limit?

In job 47259563 (timeout_seg1.sbatch) Slurm stopped the job at its time limit, but train.py wrote no ledger
record and the job ended at the moment of the time-limit message, although KillWait is 400 s.
This script stands in for train.py (started the same way by checks/check1_slurm/diag_signal.sbatch).
It writes one line per second (time, pid, parent pid) to --log with flush + fsync, so every line written
before a SIGKILL is kept. When SIGTERM arrives it logs that and keeps running for --after-term seconds,
like a run that needs time to write its ledger record, then exits 0. Standard library only; no GPU work.
"""
import argparse
import os
import signal
import sys
import time
from datetime import datetime


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", required=True)
    p.add_argument("--after-term", type=float, default=120, help="seconds to keep running after SIGTERM")
    args = p.parse_args()
    f = open(args.log, "a")

    def log(msg):
        line = f"{datetime.now().isoformat(timespec='milliseconds')} pid={os.getpid()} ppid={os.getppid()} {msg}"
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
        print(line, flush=True)

    term_at = []

    def on_term(signum, frame):
        term_at.append(time.time())
        log("SIGTERM received")

    signal.signal(signal.SIGTERM, on_term)
    ppid0 = os.getppid()
    log(f"start (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')})")
    while True:
        time.sleep(1)
        ppid = os.getppid()
        log("tick" + ("" if ppid == ppid0 else f" (parent changed from {ppid0})"))
        if term_at and time.time() - term_at[0] >= args.after_term:
            log(f"exiting normally {args.after_term:g} s after SIGTERM")
            return 0


if __name__ == "__main__":
    sys.exit(main())
