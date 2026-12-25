"""exp07 TODO3 statecheck (todo/todo3.md "再開用の状態"): the entry that runs r's first process and stops r on purpose.

    torchrun --standalone --nproc_per_node=1 todo3_statecheck_entry.py --stop-run <r's run_id> --marker <file> \
        --stop-after <step> --state-step <step> --slot <a|b> -- <train_exp07.py's arguments>

todo3_run.py's supervisor starts it with the values of todo3_items (stop after step STATECHECK_KILL_AFTER = 50 once
the slot of step STATECHECK_AT[-1] = 45, slot a, is on the mirror); a person never does. Built as
todo1_resume_entry.py (the part 13 request of 2026-12-24, sec. 2.5): it calls train_exp07.main with a hook, and
train_exp07.py is not changed. The run in progress is read from train_exp07's _logfile (the run folder's log.txt).
At ("step", stop_after) of r, the hook waits until the local mirror_log.jsonl has the row of resume/state_<slot>.pt at
state_step with mode "inplace" (a slot's copy, part 12 (s)): with result ok it writes the marker (outside the run
folder), fsyncs it and sends SIGKILL to its own process, so neither end.json nor any later copy is written; with
another result it returns, and the mirror's error ends the run as tool_error. No row within WAIT_S seconds ends the
run as tool_error.

Imported from todo1_resume_entry.py: _train, WAIT_S and POLL_S. Copied from it and changed: state_row (the slot's
file and mode "inplace" instead of resume/state.pt), make_hook (the slot) and main (--slot).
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


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


E1 = _load("todo1_resume_entry", "exp07_todo1_resume_entry")
_train = E1._train
WAIT_S = E1.WAIT_S
POLL_S = E1.POLL_S
SLOTS = ("a", "b")


def state_row(log, step, slot):
    """The row of resume/state_<slot>.pt asked for at step and copied in place, or None (todo1_resume_entry.state_row
    with the slot's file and its mode)."""
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("file") == f"resume/state_{slot}.pt" and row.get("step") == step and row.get("mode") == "inplace":
            return row
    return None


def make_hook(T, stop_run, marker, stop_after, state_step, slot, wait_s=None, kill=None):
    """todo1_resume_entry.make_hook with the slot."""
    if slot not in SLOTS:
        raise ValueError(f"slot {slot!r} is not one of {SLOTS}")
    wait_s = WAIT_S if wait_s is None else wait_s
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
            row = state_row(run_dir / "mirror_log.jsonl", state_step, slot)
            if row is None:
                if time.monotonic() > deadline:
                    raise T.ToolError(f"{stop_run}: no copy of slot {slot} of step {state_step} within {wait_s} s;"
                                      " not stopped")
                time.sleep(POLL_S)
        if row.get("result") != "ok":
            return
        text = json.dumps(dict(run_id=stop_run, after_step=step, state_step=state_step, slot=slot, mirror_row=row,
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
    ap.add_argument("--slot", required=True, choices=SLOTS)
    args = ap.parse_args(argv[:cut])
    if Path(args.marker).exists():
        print(f"ERROR: {args.marker} exists", file=sys.stderr)
        return 2
    T = _train()
    hook = make_hook(T, args.stop_run, args.marker, args.stop_after, args.state_step, args.slot)
    res = T.main(argv[cut + 1:], hook=hook, **test_kwargs)
    return getattr(res, "exit_code", 0) or 0


if __name__ == "__main__":
    sys.exit(main())
