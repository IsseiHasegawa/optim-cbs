"""exp07 TODO1 test 3 (todo/todo1.md revision 3): the entry that runs resume1's process and stops r on purpose.

    torchrun --standalone --nproc_per_node=1 todo1_resume_entry.py --stop-run <r's run_id> --marker <file> \
        --stop-after <step> --state-step <step> -- <train_exp07.py's arguments>

todo1_run.py's supervisor starts it with the values of todo1_items (stop after step 109 once step 108's resume state is
on the mirror); a person never does. It calls train_exp07.main with a hook (the request of 2026-12-22, sec. 3.2: the
entry is on the tool's side, train_exp07.py is not changed). train_exp07's hook gets no run_id, so the run in progress
is read from train_exp07's _logfile (the run folder's log.txt, set first thing in each run), which keeps u1 and u2,
run before r in the same process, from being stopped. At ("step", stop_after) of r, the hook waits until the local
mirror_log.jsonl has the row of resume/state.pt at state_step: with result ok it writes the marker (outside the run
folder) and sends SIGKILL to its own process, so neither end.json nor any later copy is written; with another result
it returns, and the mirror's error ends the run as tool_error. No row within WAIT_S seconds ends the run as tool_error.
"""
import argparse
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAIT_S = 3600
POLL_S = 0.5


def _train():
    """train_exp07 loaded by its path under a name of its own (the tests import exp04 modules by plain names)."""
    if "exp07_train" in sys.modules:
        return sys.modules["exp07_train"]
    spec = importlib.util.spec_from_file_location("exp07_train", HERE / "train_exp07.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp07_train"] = mod
    spec.loader.exec_module(mod)
    return mod


def state_row(log, step):
    """The row of resume/state.pt asked for at step, or None (rows are whole lines: the mirror thread writes each with
    one write)."""
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("file") == "resume/state.pt" and row.get("step") == step:
            return row
    return None


def make_hook(T, stop_run, marker, stop_after, state_step, wait_s=WAIT_S, kill=None):
    kill = kill or (lambda: os.kill(os.getpid(), signal.SIGKILL))

    def hook(event, step):
        if event != "step" or step != stop_after or T._logfile is None:
            return
        run_dir = Path(T._logfile).parent
        if run_dir.name != stop_run:
            return
        deadline = time.monotonic() + wait_s
        row = None
        while row is None:
            row = state_row(run_dir / "mirror_log.jsonl", state_step)
            if row is None:
                if time.monotonic() > deadline:
                    raise T.ToolError(f"{stop_run}: no copy of the resume state of step {state_step} within {wait_s} s;"
                                      " not stopped")
                time.sleep(POLL_S)
        if row.get("result") != "ok":
            return
        text = json.dumps(dict(run_id=stop_run, after_step=step, state_step=state_step, mirror_row=row,
                               pid=os.getpid(), at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               epoch=time.time())) + "\n"
        with open(marker, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        sys.stdout.flush()
        sys.stderr.flush()
        kill()
    return hook


def main(argv=None, **test_kwargs):
    """test_kwargs (seq_len, val_class_seqs, restore_check) go to train_exp07.main for the tests only."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--" not in argv:
        print("ERROR: the arguments of train_exp07.py follow --", file=sys.stderr)
        return 2
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stop-run", required=True)
    ap.add_argument("--marker", required=True)
    ap.add_argument("--stop-after", required=True, type=int)
    ap.add_argument("--state-step", required=True, type=int)
    args = ap.parse_args(argv[:cut])
    if Path(args.marker).exists():
        print(f"ERROR: {args.marker} exists", file=sys.stderr)
        return 2
    T = _train()
    hook = make_hook(T, args.stop_run, args.marker, args.stop_after, args.state_step)
    res = T.main(argv[cut + 1:], hook=hook, **test_kwargs)
    return getattr(res, "exit_code", 0) or 0


if __name__ == "__main__":
    sys.exit(main())
