"""exp03 TODO12 Q2 (todo/todo12.md revision 12, "Q2の事前登録"; spec 14-7 part 1 sec. 1, 2 and 4): the tool of Q2,
and the names and places that the probe driver (scripts/track3_cmp_q2_probe.py) shares with it.

    PROJECT=<dir> python scripts/track3_cmp_q2.py select
        (sec. 4-1) chooses the run of each of the 14 groups of 3-3 from the driver's records
        ($PROJECT/ledger/t12s33_plan/) and the ledgers ($PROJECT/ledger/runs_t12s33/) and writes
        $PROJECT/q2/select/<group>.json; one line per group, "<group> selected" or "<group> not yet"
    PROJECT=<dir> python scripts/track3_cmp_q2.py check-groups --ledger-dir <dir> --ckpt-dir <dir>
        (sec. 4-2) the four check groups q2chk_<method>, one save each (step 250 of stage 1's B6, job 50181561), the
        path of the ledger's save line read again under --ckpt-dir by its folder and file name, its SHA-256 checked
    PROJECT=<dir> python scripts/track3_cmp_q2.py status
        (sec. 4-3) one line per group: "<group>: selected yes|no, points measured <n> of <points>, stopped yes|no"

A group is the saves of one run: q2_<method>_<95|975|929>_s<seed> for 3-3 (seed 1 of the 12 conditions at 1x, slot F,
and seed 2 and 3 of MuonH's base beta, slots S2 and S3; the name holds the slot's seed, not the run's), q2chk_<method>
for the check job. No name holds a K or a path. Nothing printed holds a K, a step, a value or a path (sec. 5): a refusal
says what failed in words. The real clock is read in main() only. The standard library at import (the driver imports
this module); select reads the frozen plan module (numpy, the frozen ledger) when it is called.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parent.parent
SPEC = "14-7 part 1"
METHODS = ("muonw", "muon1", "muonh", "muon2")
BETAS = ("95", "975", "929")
BETA_VALUE = {"95": 0.95, "975": 0.975, "929": 0.929}
MU_OF = {"95": None, "975": 0.975, "929": 0.929}  # the ledger's mu (todo12.md 673: no CMP_MU for beta 0.95)
X1 = 524288  # 1x, the batch of every group of 3-3 (todo12.md 818-821: the saves are at 1x)
N_POINTS = 8
SWEEP_COMMON = "scripts/track3_sweep_common.py"  # the save's common_sha256 is this file's (Recorder.save)
# Sec. 4-1: the purposes of a slot's runs
SLOT_PURPOSES = {"F": ("first", "div_retry", "fail_retry", "stop_retry"),
                 "S": ("s32", "div_retry", "fail_retry", "stop_retry")}
# Sec. 4-2: stage 1's B6 (todo12.md "段階1", B6 and P1)
B6_JOB, B6_STEP, B6_SETTING = "50181561", 250, "rec"
B6_RUN_ID = "exp03-step6-muoncmp-s1_check_short-{method}_j" + B6_JOB


class ToolError(Exception):
    """A refusal; its text names no number but j and no path (sec. 5)."""


class Group(NamedTuple):
    name: str
    kind: str  # q2 (3-3) or q2chk (the check job)
    method: str
    beta: str  # 95, 975 or 929
    seed: int  # the slot's seed: 1 (slot F), 2 or 3 (3-2's S2, S3); 0 for a check group

    @property
    def slot(self):
        return "F" if self.seed == 1 else f"S{self.seed}"

    @property
    def point(self):
        return f"{self.method}_{self.beta}_{X1}"

    @property
    def n_points(self):
        return N_POINTS if self.kind == "q2" else 1

    @property
    def first_24(self):
        """Revision 12 item 15 (1): MuonH's three conditions, seed 1."""
        return self.kind == "q2" and self.method == "muonh" and self.seed == 1


GROUPS = tuple(Group(f"q2_{m}_{b}_s1", "q2", m, b, 1) for m in METHODS for b in BETAS) + tuple(
    Group(f"q2_muonh_95_s{s}", "q2", "muonh", "95", s) for s in (2, 3))
CHECK_GROUPS = tuple(Group(f"q2chk_{m}", "q2chk", m, "95", 0) for m in METHODS)
BY_NAME = {g.name: g for g in GROUPS + CHECK_GROUPS}


def places(project):
    """Sec. 2: the places under $PROJECT."""
    project = Path(project)
    q2 = project / "q2"
    return dict(select=q2 / "select", points=q2 / "points", logs=q2 / "logs", ledger=project / "ledger" / "runs_q2",
                plan=project / "ledger" / "t12s33_plan", runs=project / "ledger" / "runs_t12s33")


def project_dir(environ=None):
    p = (os.environ if environ is None else environ).get("PROJECT")
    if not p:
        raise ToolError("PROJECT is not set")
    return Path(p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path, data):
    """data as JSON in a file that must not exist (never overwritten)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(data, indent=1, allow_nan=False) + "\n")


# ----------------------------------------------------------------------------- the measurements of a group (sec. 2)

def points_dirs(points_root, group):
    """{n: path} of the group's measurement folders: <group> is n = 0, <group>_r<n> a measurement again."""
    out = {}
    root = Path(points_root)
    if root.is_dir():
        again = re.compile(re.escape(group) + r"_r(?P<n>[1-9][0-9]*)")
        for p in root.iterdir():
            m = again.fullmatch(p.name)
            if p.is_dir() and (p.name == group or m):
                out[int(m["n"]) if m else 0] = p
    return out


def new_points_dir(points_root, group):
    """The next measurement folder of the group, made here (mkdir without exist_ok: two jobs never share one)."""
    have = points_dirs(points_root, group)
    n = max(have) + 1 if have else 0
    path = Path(points_root) / (group if n == 0 else f"{group}_r{n}")
    path.mkdir(parents=True)
    return path


POINT_FILE = re.compile(r"j(?P<j>[1-9])\.json")


def measured(path):
    """The js with a point record in a measurement folder (ok and invalid alike)."""
    return sorted(int(m["j"]) for m in (POINT_FILE.fullmatch(p.name) for p in Path(path).iterdir()) if m)


# ----------------------------------------------------------------------------- select (sec. 4-1)

def records(plan_dir):
    """[(file name, line)] of the 3-3 driver's records (t12s33-<label>[r<n>]_j<job id>.jsonl), in name order."""
    out = []
    for p in sorted(Path(plan_dir).glob("t12s33-*_j*.jsonl")):
        if re.fullmatch(r"t12s33-[a-z0-9]+_j[0-9]+\.jsonl", p.name):
            out += [(p.name, json.loads(x)) for x in p.read_text().splitlines() if x.strip()]
    return out


def befores(group, plan_dir):
    """The record's lines before the runs of the group's slot at its point (sec. 4-1): slot F, purpose first and its
    div_retry, fail_retry and stop_retry; slot S2 or S3, purpose s32 and its runs again."""
    purposes = SLOT_PURPOSES["F" if group.slot == "F" else "S"]
    return [(name, x) for name, x in records(plan_dir)
            if x.get("kind") == "before" and x.get("point") == group.point and x.get("slot") == group.slot
            and x.get("purpose") in purposes]


def eight_saves(rec, planned):
    """The ledger's save lines are the 8 saves of the plan: steps ceil(K j / 8), a path and a SHA-256 each."""
    saves = rec.get("saves")
    if not isinstance(saves, list) or len(saves) != N_POINTS:
        return False
    steps = [s.get("step") if isinstance(s, dict) else None for s in saves]
    if steps != list(planned.get("saves") or ()) or len(set(steps)) != N_POINTS:
        return False
    return all(isinstance(s.get("path"), str) and isinstance(s.get("sha256"), str)
               and re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) for s in saves)


def choose(group, plan_dir, ledger_dir):
    """(planned, ledger, record file) of the run chosen for a group of 3-3, or None (sec. 4-1): of the runs of the
    group's slot whose ledger is in ledger_dir, those the frozen plan module's counted(rec, planned, ledger_dir,
    identity=True) counts, with status complete and the 8 save lines; the one whose ledger's end_time is the earliest
    (then the smaller run_id)."""
    import track3_cmp_t12s33_plan as PL  # numpy and the frozen ledger: only when choosing
    from track3_ledger import read_ledger
    ok = []
    for name, planned in befores(group, plan_dir):
        path = Path(ledger_dir) / f"{planned.get('run_id')}.json"
        if not path.is_file():
            continue
        rec = read_ledger(path)
        good, _ = PL.counted(rec, planned, ledger_dir, identity=True)
        end = PL.parse_time(rec.get("end_time"))
        if good and rec.get("status") == "complete" and eight_saves(rec, planned) and end is not None:
            ok.append((end, rec["run_id"], planned, rec, name))
    if not ok:
        return None
    ok.sort(key=lambda x: (x[0], x[1]))
    return ok[0][2], ok[0][3], ok[0][4]


def content(group, rec, when, points, extra):
    """The content of <group>.json (sec. 2): the run, K_run, per point j, s, the save's path and SHA-256, the method, the
    beta, the seed, the kind, when it was chosen, and the code_sha256 and common_sha256 the saves must hold (the ledger's
    SHA-256 of the copy that ran, code_file, and of track3_sweep_common.py)."""
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    want_code, want_common = code.get(rec.get("code_file")), code.get(SWEEP_COMMON)
    if not isinstance(want_code, str) or not isinstance(want_common, str):
        raise ToolError("the ledger has no SHA-256 of the copy or of track3_sweep_common.py")
    return dict(spec=SPEC, group=group.name, kind=group.kind, method=group.method, beta=group.beta,
                beta_value=BETA_VALUE[group.beta], mu=rec.get("mu"), seed_of_name=group.seed, seed=rec.get("seed"),
                setting=rec.get("setting"), batch_tokens=rec.get("batch_tokens"), lr_mult=rec.get("lr_mult", 1.0),
                run_id=rec.get("run_id"), job_id=rec.get("job_id"), K_run=rec.get("train_steps"), points=points,
                code_file=rec.get("code_file"), code_sha256=want_code, common_sha256=want_common, selected_at=when,
                **extra)


def select_one(group, pl, when):
    """(chosen, content) of one group of 3-3; chosen None if no run counts yet."""
    got = choose(group, pl["plan"], pl["runs"])
    if got is None:
        return None, None
    planned, rec, name = got
    points = [dict(j=j, s=s["step"], path=s["path"], sha256=s["sha256"], bytes=s.get("bytes"))
              for j, s in enumerate(rec["saves"], start=1)]
    extra = dict(slot=planned.get("slot"), purpose=planned.get("purpose"), serial=planned.get("serial"),
                 plan_file=name, ledger_sha256=sha256_file(Path(pl["runs"]) / f"{rec['run_id']}.json"))
    return rec["run_id"], content(group, rec, when, points, extra)


def select(project, when):
    """Sec. 4-1: the lines to print and the exit code. A group chosen before whose run is chosen again is left as it
    is; one whose run would be another (or none) stops select without rewriting its file (exit 1)."""
    pl = places(project)
    out = []
    for g in GROUPS:
        path = pl["select"] / f"{g.name}.json"
        rid, data = select_one(g, pl, when)
        if path.exists():
            old = json.loads(path.read_text())
            if rid is None or rid != old.get("run_id"):
                out.append(f"{g.name} stop: the run chosen now is not the one in its file; nothing is rewritten")
                return out, 1
            out.append(f"{g.name} selected")
        elif rid is None:
            out.append(f"{g.name} not yet")
        else:
            write_new(path, data)
            out.append(f"{g.name} selected")
    return out, 0


# ----------------------------------------------------------------------------- check-groups (sec. 4-2)

def check_one(method, ledger_dir, ckpt_dir, when):
    """The content of q2chk_<method>.json, or ToolError: the ledger of stage 1's short-<method> run, its one save at
    step 250 read again under ckpt_dir by its folder and file name, the SHA-256 of that file the ledger's."""
    group = BY_NAME[f"q2chk_{method}"]
    rid = B6_RUN_ID.format(method=method)
    path = Path(ledger_dir) / f"{rid}.json"
    if not path.is_file():
        raise ToolError("no ledger of the run")
    rec = json.loads(path.read_text())
    if rec.get("run_id") != rid or rec.get("cmp_method") != method or rec.get("setting") != B6_SETTING:
        raise ToolError("the ledger is not the one of the run")
    if rec.get("status") != "complete" or rec.get("invalid") is True:
        raise ToolError("the run is not complete, or it is marked invalid")
    saves = [s for s in rec.get("saves") or [] if isinstance(s, dict) and s.get("step") == B6_STEP]
    if len(saves) != 1 or not isinstance(saves[0].get("path"), str):
        raise ToolError("the ledger does not have exactly one save line of the step")
    old = Path(saves[0]["path"])
    if old.parent.name != rid:
        raise ToolError("the save is not in the run's folder")
    new = Path(ckpt_dir) / old.parent.name / old.name
    if not new.is_file():
        raise ToolError("the save is not under the folder given")
    if sha256_file(new) != saves[0].get("sha256"):
        raise ToolError("the hash of the save is not the ledger's")
    points = [dict(j=1, s=B6_STEP, path=str(new), sha256=saves[0]["sha256"], bytes=new.stat().st_size,
                   ledger_path=str(old))]
    extra = dict(slot=None, purpose="check", ledger_sha256=sha256_file(path))
    return content(group, rec, when, points, extra)


def check_groups(project, ledger_dir, ckpt_dir, when):
    out = []
    code = 0
    for m in METHODS:
        name = f"q2chk_{m}"
        path = places(project)["select"] / f"{name}.json"
        try:
            data = check_one(m, ledger_dir, ckpt_dir, when)
            if path.exists():
                old = json.loads(path.read_text())
                if [old.get("run_id"), old.get("points")] != [data["run_id"], data["points"]]:
                    raise ToolError("its file holds another run or save; nothing is rewritten")
            else:
                write_new(path, data)
            out.append(f"{name} selected")
        except (ToolError, OSError, ValueError) as e:
            out.append(f"{name} refused: {e if isinstance(e, ToolError) else type(e).__name__}")
            code = 1
    return out, code


# ----------------------------------------------------------------------------- status (sec. 4-3)

def ledger_of_points(ledger_dir, group, points_name):
    """The ledger of the job that measured into the folder points_name (each job makes its own folder), or None."""
    for p in sorted(Path(ledger_dir).glob(f"{group}_j*.json")):
        if re.fullmatch(re.escape(group) + r"_j[0-9]+\.json", p.name):
            try:
                rec = json.loads(p.read_text())
            except ValueError:
                continue
            if rec.get("points_dir") == points_name:
                return rec
    return None


def status(project):
    """Sec. 4-3, for the latest measurement folder of each group: points with a record (ok and invalid alike) and
    whether its job's ledger says it stopped."""
    pl = places(project)
    out = []
    for g in GROUPS + CHECK_GROUPS:
        selected = (pl["select"] / f"{g.name}.json").is_file()
        dirs = points_dirs(pl["points"], g.name)
        n, stopped = 0, False
        if dirs:
            last = dirs[max(dirs)]
            n = len(measured(last))
            rec = ledger_of_points(pl["ledger"], g.name, last.name)
            stopped = rec is not None and rec.get("status") == "stopped"
        out.append(f"{g.name}: selected {'yes' if selected else 'no'}, points measured {n} of {g.n_points}, "
                   f"stopped {'yes' if stopped else 'no'}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    cg = sub.add_parser("check-groups")
    cg.add_argument("--ledger-dir", required=True)
    cg.add_argument("--ckpt-dir", required=True)
    sub.add_parser("status")
    args = ap.parse_args(argv)
    when = datetime.datetime.now().astimezone().isoformat(timespec="seconds")  # the one reading of the clock
    try:
        project = project_dir()
        if args.cmd == "select":
            lines, code = select(project, when)
        elif args.cmd == "check-groups":
            lines, code = check_groups(project, args.ledger_dir, args.ckpt_dir, when)
        else:
            lines, code = status(project), 0
    except ToolError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - the text of other errors may hold a path or a number (sec. 5)
        print(f"ERROR: {type(e).__name__}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
