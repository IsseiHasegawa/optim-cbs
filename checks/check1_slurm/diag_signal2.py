"""Second diagnostic for check 1-C (2026-09-29): does Python get SIGTERM at the Slurm time limit when bash stays alive?

First diagnostic (job 47260249, diag_signal.py, 1-s ticks): Python logged no SIGTERM; sacct showed the batch step
(bash) ended by signal 15. Likely explanation (not yet confirmed): bash dies on SIGTERM, the batch step ends,
and Slurm then kills the remaining processes (Python) at once, so KillWait (400 s) is never used.
Differences from diag_signal.py: ticks every --interval seconds (0.1 s), and handlers that log SIGTERM, SIGCONT,
SIGINT, SIGHUP, SIGUSR1 and SIGUSR2. Ticks go only to --log (flush + fsync, so lines written before a SIGKILL
are kept); events also go to stdout. After SIGTERM it keeps running for --after-term seconds, then exits 0.
Standard library only; no GPU work.
"""
import argparse
import os
import signal
import sys
import time
from datetime import datetime

SIGNALS = ("SIGTERM", "SIGCONT", "SIGINT", "SIGHUP", "SIGUSR1", "SIGUSR2")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", required=True)
    p.add_argument("--interval", type=float, default=0.1, help="seconds between ticks")
    p.add_argument("--after-term", type=float, default=120, help="seconds to keep running after SIGTERM")
    args = p.parse_args()
    f = open(args.log, "a")

    def log(msg, event=True):
        line = (f"{datetime.now().isoformat(timespec='milliseconds')} python pid={os.getpid()} "
                f"ppid={os.getppid()} {msg}")
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
        if event:
            print(line, flush=True)

    term_at = []

    def on_signal(signum, frame):
        name = signal.Signals(signum).name
        if signum == signal.SIGTERM and not term_at:
            term_at.append(time.time())
        log(f"{name} received")

    for name in SIGNALS:
        signal.signal(getattr(signal, name), on_signal)
    ppid0 = os.getppid()
    log(f"start (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}, interval {args.interval:g} s)")
    while True:
        time.sleep(args.interval)
        ppid = os.getppid()
        changed = ppid != ppid0
        log("tick" + (f" (parent changed from {ppid0})" if changed else ""), event=changed)
        if term_at and time.time() - term_at[0] >= args.after_term:
            log(f"exiting normally {args.after_term:g} s after SIGTERM")
            return 0


if __name__ == "__main__":
    sys.exit(main())
