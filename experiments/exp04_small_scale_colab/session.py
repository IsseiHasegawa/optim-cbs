"""Session records of exp04 TODO1 on Colab (spec 17-1 sec. 6): the compute units left, the units bought, the trials
started and the environment, per Colab session. Standard library only.

    python -u session.py begin --units <left> --read-at <ISO 8601 time the units were read, no spaces>
    python -u session.py probe --file <env_probe JSON>
    python -u session.py units --units <left>
    python -u session.py purchase --units-added <units>
    python -u session.py end --units <left>
    python -u session.py end --units <left> --session <id> --from-other-runtime
    (each also takes --drive <dir>; default /content/drive/MyDrive/optim-cbs/exp04/todo1)

A session is <drive>/sessions/<session id>.json (the id is the UTC time of begin). begin makes this runtime's id
(/content/exp04_tmp/runtime_id, todo1.md revision 6) if there is none and refuses while any session is open. The
units left are typed by the user from Colab's page (there is no API). A trial's consumption is the reading just
before it minus the first `units` reading after its end, plus the units bought in between (todo1.md revision 5).
end --from-other-runtime closes a session whose runtime was lost; it refuses on the same machine (the boot id is the
old session's, or the runtime id file holds the old session's id; user's decision 2026-12-10).
"""
import argparse
import datetime
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def units_arg(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a finite number >= 0")
    return float(value)


def read_at_arg(text):
    if any(c.isspace() for c in text):
        raise argparse.ArgumentTypeError(f"{text!r} has a space (ISO 8601 without spaces, e.g. 2026-12-10T09:30-05:00)")
    try:
        datetime.datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO 8601 time") from None
    return text


def path_of(drive, sid):
    return Path(drive) / "sessions" / f"{sid}.json"


def open_sessions(drive):
    return [s for s in K.sessions(drive) if not s.get("closed")]


def current(drive):
    """The open session of this runtime; raises ToolError if there is none."""
    rid = K.runtime_id()
    mine = [s for s in open_sessions(drive) if rid is not None and s.get("runtime_id") == rid]
    if len(mine) != 1:
        raise K.ToolError(f"no open session of this runtime ({rid}); run session.py begin (open sessions: "
                          f"{[s['session_id'] for s in open_sessions(drive)]})")
    return mine[0]


def save(drive, sess):
    K.drive_write(path_of(drive, sess["session_id"]), K.plain_json_text(sess))


def reading(kind, units, **extra):
    return dict(kind=kind, units=units, at=K.iso(), epoch=time.time(), **extra)


def begin(drive, units, read_at):
    still = open_sessions(drive)
    if still:
        raise K.ToolError(f"sessions still open: {[s['session_id'] for s in still]}; close them first (session.py end, "
                          "or end --from-other-runtime for a lost runtime)")
    rid, made = K.ensure_runtime_id()
    sid, k = K.compact(), 1
    while path_of(drive, sid).exists():  # two begins in one second keep their own files
        k += 1
        sid = f"{K.compact()}_{k}"
    sess = dict(session_id=sid, runtime_id=rid, runtime_id_made=made, boot_id=K.boot_id(), test_mode=K.test_mode(),
                opened_at=K.iso(), opened_epoch=time.time(), read_at=read_at, units_at_start=units,
                readings=[reading("start", units, read_at=read_at)], purchases=[], probes=[], run_ids=[],
                closed=False)
    detach = K.tmp_dir() / "detach_check.json"
    if detach.exists():
        sess["detach_check"] = K.read_json(detach)  # notebook cell 2b, spec sec. 1.2
    K.drive_write(path_of(drive, sid), K.plain_json_text(sess), create=True)
    return sess


def add_probe(drive, file):
    sess = current(drive)
    probe = K.read_json(file)
    sess["probes"].append(dict(at=K.iso(), file=str(file), sha256=K.sha256_file(file), env_probe=probe))
    save(drive, sess)
    recorded = [f for f in probe.get("failures", []) if f["kind"] in ("gpu", "torch")]
    note = None
    if recorded and LED.r1_started(drive):
        path = LED.write_stop_and_ask(drive, "session_probe", "environment",
                                      [f["reason"] for f in recorded], probe)
        note = f"recorded {path} (todo1.md step 0 items 1 and 3 after r1 began): TODO1 has no verdict"
    return sess, probe.get("failures", []), note


def add_units(drive, units, **extra):
    sess = current(drive)
    sess["readings"].append(reading("units", units, **extra))
    save(drive, sess)
    return sess


def add_run_id(drive, run_id, units):
    """At a trial's start: the units reading just before it and its run id (never removed)."""
    sess = current(drive)
    r = reading("units", units, source=f"start {run_id}")
    sess["readings"].append(r)
    sess["run_ids"].append(run_id)
    save(drive, sess)
    return sess, r


def add_start_failed(drive, names):
    """Drive trial folders without ledger.json, found by a start: starts that failed before torchrun (start_failed,
    fix 1 of spec 17-1). Each is written once, into the open session of the start that finds it first, with the time
    and the files the folder holds. Returns (session or None, the names written now)."""
    known = {e["name"] for s in K.sessions(drive) for e in s.get("start_failed", [])}
    new = [n for n in names if n not in known]
    if not new:
        return None, []
    sess = current(drive)
    for n in new:
        entry = dict(name=n, found_at=K.iso(), files=K.folder_files(Path(drive) / n))
        sess.setdefault("start_failed", []).append(entry)
    save(drive, sess)
    return sess, new


def purchase(drive, added):
    sess = current(drive)
    sess["purchases"].append(dict(units_added=added, at=K.iso(), epoch=time.time()))
    save(drive, sess)
    return sess


def end(drive, units):
    sess = current(drive)
    sess["readings"].append(reading("end", units))
    sess.update(closed=True, closed_at=K.iso())
    save(drive, sess)
    return sess


def end_other(drive, units, sid):
    path = path_of(drive, sid)
    if not path.exists():
        raise K.ToolError(f"{path} does not exist")
    sess = K.read_json(path)
    if sess.get("closed"):
        raise K.ToolError(f"session {sid} is already closed")
    boot = K.boot_id()
    if boot is None:
        raise K.ToolError(f"{K.boot_id_file()} cannot be read, so this cannot be shown to be another machine")
    if boot == sess.get("boot_id"):
        raise K.ToolError(f"this machine's boot id is that of session {sid}: its runtime is not lost; use end")
    rid = K.runtime_id()
    if rid is not None and rid == sess.get("runtime_id"):
        raise K.ToolError(f"this runtime's id is that of session {sid}: its runtime is not lost; use end")
    # The units used after the old session's last reading, until it was lost, fall into this reading (spec sec. 6)
    sess["readings"].append(reading("end", units, from_other_runtime=True))
    sess.update(closed=True, closed_at=K.iso(),
                closed_from_other_runtime=dict(boot_id=boot, runtime_id_file=rid, at=K.iso()))
    save(drive, sess)
    return sess


# ----------------------------------------------------------------------------- units arithmetic (todo1.md revision 5)

def all_readings(sessions):
    return sorted((r for s in sessions for r in s.get("readings", [])), key=lambda r: r["epoch"])


def all_purchases(sessions):
    return sorted((p for s in sessions for p in s.get("purchases", [])), key=lambda p: p["epoch"])


def used_so_far(sessions):
    """Every session's (units at its start - its latest units) plus every unit bought."""
    total = Decimal(0)
    for s in sessions:
        rs = sorted(s.get("readings", []), key=lambda r: r["epoch"])
        if rs:
            total += dec(rs[0]["units"]) - dec(rs[-1]["units"])
    return total + sum((dec(p["units_added"]) for p in all_purchases(sessions)), Decimal(0))


def trial_consumption(sessions, rec):
    """(units, after reading, purchases between) of a closed trial: its units_before minus the first `units` reading
    after its end, plus the units bought in between. Raises ToolError without such a reading."""
    end_epoch = rec.get("end_epoch")
    if end_epoch is None:
        raise K.ToolError(f"{rec['run_id']} has no end time")
    after = [r for r in all_readings(sessions) if r["kind"] == "units" and r["epoch"] > end_epoch]
    if not after:
        raise K.ToolError(f"no `session.py units` reading after the end of {rec['run_id']} ({rec.get('end_time')}); "
                          "record the units left now, then run this again")
    a = after[0]
    bought = [p for p in all_purchases(sessions) if rec["units_before_epoch"] < p["epoch"] <= a["epoch"]]
    value = dec(rec["units_before"]) - dec(a["units"]) + sum((dec(p["units_added"]) for p in bought), Decimal(0))
    return value, a, bought


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("begin")
    b.add_argument("--units", required=True, type=units_arg)
    b.add_argument("--read-at", required=True, type=read_at_arg)
    p = sub.add_parser("probe")
    p.add_argument("--file", required=True)
    u = sub.add_parser("units")
    u.add_argument("--units", required=True, type=units_arg)
    q = sub.add_parser("purchase")
    q.add_argument("--units-added", required=True, type=units_arg)
    e = sub.add_parser("end")
    e.add_argument("--units", required=True, type=units_arg)
    e.add_argument("--session")
    e.add_argument("--from-other-runtime", action="store_true")
    for s in (b, p, u, q, e):
        s.add_argument("--drive")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else K.default_drive()
    try:
        K.require_drive()
        LED.repush_pending()
        if args.cmd == "begin":
            s = begin(drive, args.units, args.read_at)
            print(f"session {s['session_id']} opened; runtime id {s['runtime_id']} "
                  f"({'new' if s['runtime_id_made'] else 'kept'}), boot id {s['boot_id']}, units {args.units}")
        elif args.cmd == "probe":
            s, failures, note = add_probe(drive, args.file)
            print(f"session {s['session_id']}: env_probe {args.file} added")
            for f in failures:
                print(f"NOT MET ({f['kind']}): {f['reason']}", file=sys.stderr)
            if note:
                print(note, file=sys.stderr)
            return 1 if failures else 0
        elif args.cmd == "units":
            s = add_units(drive, args.units)
            print(f"session {s['session_id']}: units {args.units}")
        elif args.cmd == "purchase":
            s = purchase(drive, args.units_added)
            print(f"session {s['session_id']}: bought {args.units_added} units")
        elif args.from_other_runtime:
            if not args.session:
                raise K.ToolError("--from-other-runtime needs --session <id>")
            s = end_other(drive, args.units, args.session)
            print(f"session {s['session_id']} closed from another runtime; units {args.units}")
        else:
            if args.session:
                raise K.ToolError("--session is only for --from-other-runtime")
            s = end(drive, args.units)
            print(f"session {s['session_id']} closed; units {args.units}")
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
