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
    PROJECT=<dir> python scripts/track3_cmp_q2.py check-report
        (spec 14-7 part 2a sec. 4) the report of the check job: reads only $PROJECT/q2/points/q2chk_<method>[_r<n>]/
        j1.json and $PROJECT/ledger/runs_q2/q2chk_<method>_j*.json (no other file or folder is opened, counted or
        named) and prints, per group, the ledger's status and stop and the point's invalid mark, non-finite numbers,
        null_forms, save keys, matrices, seconds, first call, GPU memory, block 0 and what it ran on; the four groups
        compared (the matrices, block 0, the largest time against the 25 GPU hours of part 1 sec. 6-3); muonh_up of
        q2chk_muonh recomputed without composite_R; the second measurement q2chk_muonh_r1; P6 (1)-(4). Exit 2 when one
        of the four groups has no ledger or no point record of its first measurement, else 0

Spec 14-7 part 2b (the production), each refused with exit 2 and one line on the standard error before anything is
written when its gate fails:
    PROJECT=<dir> python scripts/track3_cmp_q2.py select --final
        (sec. 2, Anvil) after PL.CUTOFF and with no 3-3 job in squeue: select on all 14 groups without stopping at the
        first that changed, then $PROJECT/q2/select/_final.json (the groups selected, their run and content SHA-256)
    PROJECT=<dir> python scripts/track3_cmp_q2.py stage-transfer
        (sec. 3, Anvil) the selected contents and _final.json copied to $PROJECT/q2_transfer/select/, the saves hard
        linked to $PROJECT/q2_transfer/checkpoints/<run_id>/, $PROJECT/q2_transfer/manifest.json; folders.txt and exit 1
        when a hard link is refused
    PROJECT=<dir> python scripts/track3_cmp_q2.py localize --from <dir> [--ckpt-dir <dir>]
        (sec. 4, DeltaAI) each selected content written to $PROJECT/q2/select/ with the paths of the saves read again
        under --ckpt-dir (checked by size and SHA-256) and the chain to _final.json in "localized"
    PROJECT=<dir> python scripts/track3_cmp_q2.py submit-plan <deltaai|anvil>
        (sec. 8-2, read only) by the rules alone, the groups to submit now ("submit <group> <skip>") and the state
        ("state settled|closed|open"), from _final.json, the contents, the measurements, the submit record and sacct
        (refused when it fails or takes more than a minute); before the deadline, a selected group that localize can
        still fix (no content, not localized, localized on anvil, chain) keeps the state open (revision 1)
    PROJECT=<dir> python scripts/track3_cmp_q2.py submit-log --submitted --cluster <c> --mode <check3|run> --group <g>
            --job-id <id> --commit <hash> --time-limit <hh:mm:ss> --skip <j|->
    PROJECT=<dir> python scripts/track3_cmp_q2.py submit-log --settle <deltaai|anvil>
        (sec. 8-4, 8-5) one line added to $PROJECT/q2/submit_log.jsonl: a submission, or once the state is settled or
        closed, that state with every group's measurements

A group is the saves of one run: q2_<method>_<95|975|929>_s<seed> for 3-3 (seed 1 of the 12 conditions at 1x, slot F,
and seed 2 and 3 of MuonH's base beta, slots S2 and S3; the name holds the slot's seed, not the run's), q2chk_<method>
for the check job. No name holds a K or a path. Nothing printed holds a K, a step, a value or a path (sec. 5): a refusal
says what failed in words. The real clock is read in main() only. The standard library at import (the driver imports
this module); select reads the frozen plan module (numpy, the frozen ledger) when it is called. check-report prints
the values of the check groups (stage 1's B6, not Q2's), no path.
"""
import argparse
import datetime
import errno
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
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


class Refused(ToolError):
    """Part 2b: a refusal at a command's gate, before anything is written (exit 2)."""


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


# ----------------------------------------------------------------------------- check-report (part 2a sec. 4)

CHECK_PREFIX = "q2chk_"
CHECK_MATRICES = 72  # part 1 sec. 3-2
CHECK_TORCH = "2.14.0+cu130"  # P6 (4) of the decisions' 5-2
REL_MATCH = 1e-9  # part 2a sec. 4-3: the recomputed muonh_up matches its record within this relative difference
POINTS_3_3 = len(GROUPS) * N_POINTS  # 112 (part 1 sec. 6-3)
HALVES_GPU_HOURS = 25.0  # part 1 sec. 6-3: at most this, the halves are measured at every point
SECONDS_KEYS = ("load", "forward_backward", "copy_accumulate", "decomposition", "estimate", "total")
SECOND = "q2chk_muonh_r1"  # part 2a sec. 4-4
ESTIMATES = ("whole", "first_half", "second_half")


def yes_no(flag):
    return "yes" if flag else "no"


def _get(rec, *keys):
    """rec[k1][k2]..., None where a level is missing or not a dict."""
    for k in keys:
        if not isinstance(rec, dict):
            return None
        rec = rec.get(k)
    return rec


def _fmt(v, spec):
    return "none" if not isinstance(v, (int, float)) or isinstance(v, bool) else format(v, spec)


def check_names(folder):
    """The names in folder that start with q2chk_; no other entry is opened, counted or shown (os.listdir reads the
    names only)."""
    try:
        return sorted(n for n in os.listdir(folder) if n.startswith(CHECK_PREFIX))
    except FileNotFoundError:
        return []


def check_records(pl, method, folder):
    """(ledger, point) of the measurement folder `folder` (q2chk_<method> or q2chk_<method>_r<n>): the ledger among
    q2chk_<method>_j<job id>.json whose points_dir is folder, and folder/j1.json; None where there is none."""
    led = ledger_of_points(pl["ledger"], f"{CHECK_PREFIX}{method}", folder) if pl["ledger"].is_dir() else None
    point = None
    if folder in check_names(pl["points"]):
        path = pl["points"] / folder / "j1.json"
        if path.is_file():
            point = json.loads(path.read_text())
    return led, point


def nonfinite(rec):
    """Whether a number of the point record is not finite: write_ledger writes each as null and names it in
    nonfinite_fields; a NaN or an Inf left in the file counts too."""
    def walk(v):
        if isinstance(v, float):
            return not math.isfinite(v)
        if isinstance(v, dict):
            return any(walk(x) for x in v.values())
        if isinstance(v, list):
            return any(walk(x) for x in v)
        return False
    return bool(rec.get("nonfinite_fields")) or walk(rec)


def recompute_up(mats, w_frob, kappa_w):
    """Sec. 4-3: muonh_up's N, D, n, m and B (sequences) again from the recorded per-matrix values and |W_l|_F, by a
    plain loop without track3_muonh_composite.composite_R: N = sum R_l nu_l, D = sum R_l (D0_l - sqrt(max(ip_A,l
    ip_B,l, 0)) wn_l), n = kappa_w N^2, m = D^2 (None unless D is finite and > 0), B = n / m (None when m is None,
    m <= 0 or a matrix is invalid)."""
    N = D = 0.0
    invalid = False
    for x, r in zip(mats, w_frob, strict=True):
        N += r * x["nu"]
        D += r * (x["D0"] - math.sqrt(max(x["ip_A"] * x["ip_B"], 0.0)) * x["wn"])
        invalid = invalid or bool(x["invalid"])
    n = kappa_w * N * N
    m = D * D if math.isfinite(D) and D > 0 else None
    b = n / m if m is not None and m > 0 and not invalid else None
    return dict(N=N, D=D, n=n, m=m, b_seq=b, invalid=invalid)


def rel_diff(a, b):
    """(the same, text) of a recomputed value a against the recorded b: both null are the same, one null is not;
    otherwise the relative difference |a - b| / |b|, the same when at most REL_MATCH."""
    a = a if a is None or math.isfinite(a) else None
    if a is None or b is None:
        return a is None and b is None, "null both" if a is None and b is None else "null in one"
    d = abs(a - b) / abs(b) if b != 0 else (0.0 if a == 0 else math.inf)
    return d <= REL_MATCH, f"{d:.1e}"


def up_lines(point):
    """Sec. 4-3: the lines of the recomputed muonh_up of each estimate of the point, and whether all match."""
    lines, ok_all = [], True
    est = point.get("estimates") if isinstance(point.get("estimates"), dict) else {}
    keys = [k for k in ESTIMATES if k in est]
    if not keys:
        return ["muonh_up: cannot be recomputed (the record has no estimates)"], False
    for key in keys:
        e, rec = est[key], _get(est, key, "muonh_up")
        try:
            got = recompute_up(e["matrices"], point["w_frob"], e["kappa_w"])
            if not isinstance(rec, dict):
                raise TypeError
        except (KeyError, TypeError, ValueError):
            lines.append(f"muonh_up {key}: cannot be recomputed (no per-matrix values, w_frob or muonh_up in the "
                         "record)")
            ok_all = False
            continue
        parts, ok = [], True
        for k, label in (("N", "N"), ("D", "D"), ("n", "n"), ("m", "m"), ("b_seq", "B")):
            same, text = rel_diff(got[k], rec.get(k))
            ok = ok and same
            parts.append(f"{label} {text}")
        null_ok = ((got["m"] is None) == (rec.get("m") is None)
                   and (got["b_seq"] is None) == (rec.get("b_seq") is None)
                   and (got["m"] is None) == (rec.get("note") is not None)
                   and got["invalid"] == bool(rec.get("invalid")))
        ok = ok and null_ok
        ok_all = ok_all and ok
        lines.append(f"muonh_up {key}: relative difference {', '.join(parts)}; the null rule as recorded "
                     f"{yes_no(null_ok)}; match {yes_no(ok)}")
    return lines, ok_all


def group_lines(name, led, point):
    """Sec. 4-1: the lines of one measurement of a check group, in the order of the spec's list."""
    out = []
    if led is None:
        out.append(f"{name}: ledger none")
    else:
        stop = led.get("stop")
        code = stop.get("code") if isinstance(stop, dict) else None
        out.append(f"{name}: ledger j{led.get('job_id')} status {led.get('status')}, stop {code or 'none'}")
    if point is None:
        out.append(f"{name}: point j1 none")
    else:
        nf = point.get("null_forms")
        forms = "not recorded" if nf is None else (", ".join(nf) if nf else "none")
        why = f" ({point.get('invalid_reason')})" if point.get("invalid") else ""
        out.append(f"{name}: point j1 invalid {yes_no(point.get('invalid'))}{why}, non-finite "
                   f"{yes_no(nonfinite(point))}, null_forms {forms}")
    names = _get(led, "matrix_names")
    out.append(f"{name}: save keys_as_recorder_save {yes_no(_get(point, 'save', 'keys_as_recorder_save') is True)}, "
               f"matrices {len(names) if isinstance(names, list) else 'none'}")
    if point is not None:
        sec = point.get("seconds") if isinstance(point.get("seconds"), dict) else {}
        out.append(f"{name}: seconds " + ", ".join(f"{k} {_fmt(sec.get(k), '.1f')}" for k in SECONDS_KEYS))
        mem = point.get("gpu_memory") if isinstance(point.get("gpu_memory"), dict) else {}
        out.append(f"{name}: first_call {yes_no(point.get('first_call'))}, gpu_memory max_allocated_mib "
                   f"{_fmt(mem.get('max_allocated_mib'), '.0f')}, max_reserved_mib "
                   f"{_fmt(mem.get('max_reserved_mib'), '.0f')}")
    out.append(f"{name}: block sha256 {_get(led, 'block', 'sha256') or 'none'}")
    src = point if point is not None else (led or {})
    out.append(f"{name}: gpu_name {src.get('gpu_name')}, cluster {src.get('cluster')}, torch_version "
               f"{src.get('torch_version')}, commit {src.get('commit')}")
    return out


def check_report(project):
    """Sec. 4: the lines and the exit code (2 when one of the 4 groups has no ledger or no point record of its first
    measurement, else 0 whatever the answers)."""
    pl = places(project)
    out = ["check-report (spec 14-7 part 2a sec. 4): the check groups q2chk_<method> only"]
    first, missing = {}, []
    for m in METHODS:
        name = f"{CHECK_PREFIX}{m}"
        led, point = first[m] = check_records(pl, m, name)
        out += group_lines(name, led, point)
        if led is None or point is None:
            missing.append(name)
    leds = [first[m][0] for m in METHODS]
    pts = [first[m][1] for m in METHODS]
    # 2. all four
    mats = [None if led is None else (led.get("matrix_names"), led.get("matrix_shapes")) for led in leds]
    same_mats = (all(x is not None and isinstance(x[0], list) for x in mats) and all(x == mats[0] for x in mats)
                 and len(mats[0][0]) == CHECK_MATRICES)
    out.append(f"all: the {CHECK_MATRICES} matrices' names and shapes the same in the 4 groups: {yes_no(same_mats)}")
    blocks = [_get(led, "block", "sha256") for led in leds]
    same_block = all(isinstance(b, str) for b in blocks) and len(set(blocks)) == 1
    out.append(f"all: block 0 sha256 the same in the 4 groups: {yes_no(same_block)}"
               + (f" {blocks[0]}" if same_block else ""))
    totals = [(_get(p, "seconds", "total"), f"{CHECK_PREFIX}{m}") for p, m in zip(pts, METHODS)]
    totals = [(t, n) for t, n in totals if isinstance(t, (int, float)) and not isinstance(t, bool)]
    if totals:
        t, where = max(totals)
        hours = t * POINTS_3_3 / 3600
        out.append(f"all: the largest seconds.total t {t:.1f} s ({where}, {len(totals)} of the 4 groups); "
                   f"t x {POINTS_3_3} / 3600 = {hours:.2f} GPU hours; at most {HALVES_GPU_HOURS:g}: "
                   f"{yes_no(hours <= HALVES_GPU_HOURS)} (yes: the halves at every point, MEASURE_HALVES True)")
    else:
        out.append("all: the largest seconds.total: no point record")
    # 3. muonh_up recomputed
    up_point = first["muonh"][1]
    if up_point is None:
        out.append("muonh_up (q2chk_muonh): no point record")
    else:
        lines, ok = up_lines(up_point)
        out += [f"{x} (q2chk_muonh)" for x in lines]
        out.append(f"muonh_up (q2chk_muonh): match {yes_no(ok)}")
    # 4. the second measurement
    led2, point2 = check_records(pl, "muonh", SECOND)
    if led2 is None and point2 is None:
        out.append(f"second ({SECOND}): none")
    else:
        out += [x.replace(f"{SECOND}:", f"second ({SECOND}):", 1) for x in group_lines(SECOND, led2, point2)]
        if point2 is not None and up_point is not None:
            diffs = []
            for label, keys in (("muonh_up B", ("muonh_up", "b_seq")), ("s1_d0 B", ("s1", "d0", "b_s1_seq")),
                                ("b_simple", ("simple", "b_simple_seq"))):
                a, b = _get(point2, "estimates", "whole", *keys), _get(up_point, "estimates", "whole", *keys)
                ok_num = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (a, b)) and b != 0
                diffs.append(f"{label} {format(abs(a - b) / abs(b), '.1e') if ok_num else 'null'}")
            out.append(f"second ({SECOND}): relative difference to the first (recorded only): {', '.join(diffs)}")
        out.append(f"second ({SECOND}): the same node as the first: not in the records (the driver records no node "
                   "name; see the node line of each job's output)")
    others = [n for n in check_names(pl["points"]) if n != SECOND
              and re.fullmatch(r"q2chk_(" + "|".join(METHODS) + r")_r[1-9][0-9]*", n)]
    if others:
        out.append(f"other measurement folders of the check groups (not read): {', '.join(others)}")
    # 5. P6 (1)-(4); (5) is a person's
    p1 = all(led is not None and led.get("status") == "complete" for led in leds) and all(
        p is not None and p.get("invalid") is False and not nonfinite(p) for p in pts)
    p2 = all(_get(p, "save", "keys_as_recorder_save") is True for p in pts) and same_mats
    p4 = all(x is not None and x.get("torch_version") == CHECK_TORCH for x in leds + pts)
    out.append(f"P6 (1) the 4 groups complete, their points not invalid, no non-finite number: {yes_no(p1)}")
    out.append(f"P6 (2) keys_as_recorder_save true in the 4 groups, the {CHECK_MATRICES} matrices' names and shapes "
               f"the same in the 4: {yes_no(p2)}")
    out.append(f"P6 (3) block 0 sha256 the same in the 4 groups: {yes_no(same_block)}")
    out.append(f"P6 (4) torch_version {CHECK_TORCH} (the 4 points and ledgers): {yes_no(p4)}")
    out.append("P6 (5) no number on the screen: for a person to see in the jobs' outputs")
    if missing:
        out.append(f"missing: {', '.join(missing)} (no ledger or no point record of the first measurement)")
        return out, 2
    return out, 0


# ============================================================================= part 2b (the production)

SPEC_2B = "14-7 part 2b"
FINAL_NAME = "_final.json"
TRANSFER = "q2_transfer"
SUBMIT_LOG = "submit_log.jsonl"
# Sec. 2-1: the places a replaced clock or queue must never point at (the cluster tables' PROJECT)
PRODUCTION = ("/anvil/projects/x-cis261753", "/work/hdd/bjyc/ihasegawa")
SQUEUE_COMMAND = 'squeue -h -u <user> -o "%i|%j|%k"'
NO_RUN = "no counted complete run"
CHANGED = "the run chosen now is not the one in its file"
NOT_WRITTEN = "not written: the final file exists"
STEP_FILE = re.compile(r"step[0-9]{6}\.pt")
# Sec. 8-2: the order of revision 12 item 15 (1, 2, 3) and the decisions' 5-2 P8
ORDER = ("q2_muonh_95_s1", "q2_muonh_975_s1", "q2_muonh_929_s1", "q2_muonh_95_s2", "q2_muonh_95_s3",
         "q2_muonw_95_s1", "q2_muonw_975_s1", "q2_muonw_929_s1", "q2_muon1_95_s1", "q2_muon1_975_s1",
         "q2_muon1_929_s1", "q2_muon2_95_s1", "q2_muon2_975_s1", "q2_muon2_929_s1")
DEADLINE = datetime.datetime(2026, 12, 1, 4, 59, tzinfo=datetime.timezone.utc)  # 11/30 23:59 EST (revision 12, 17)
T_POINT = 304.2  # the largest seconds of one point in the check job (part 1 sec. 6-3, the decisions' F12)
RUN_SECONDS = 8 * T_POINT
CAP_GPU_SECONDS = 30 * 3600  # revision 12 item 15
SACCT_START = "2026-11-19"
SACCT_FIELDS = "JobID,JobName,State,ElapsedRaw,AllocTRES"
SACCT_TIMEOUT = 60  # seconds (revision 1 item 5): a hung sacct refuses the plan, not hangs the script and its lock
RUNNING_STATES = ("PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "CONFIGURING", "COMPLETING")
BUDGET_NAMES = ("q2-check", "q2-check2", "q2-check3") + ORDER
NO_MORE = "no more measurements (spec 14-7 part 1 D8)"
WITHOUT = "jobs ended without measuring"
MAX_WITHOUT = 3  # a group's jobs that end without measuring: the first and two more (decisions 7-2 S4 (c))
FIXABLE = ("no content", "not localized", "localized on anvil")  # and "chain: <why>" (revision 1 item 1)
GROUP_NAME = re.compile(r"q2_(muonw|muon1|muonh|muon2)_(95|975|929)_s1|q2_muonh_95_s[23]")
CHECK3_GROUP = "q2chk_muonh"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def cutoff():
    import track3_cmp_t12s33_plan as PL  # numpy and the frozen ledger: only when a gate is read
    return PL.CUTOFF


def sha256_of(path):
    """The SHA-256 of a small file (a content, _final.json); sha256_file is kept for the saves."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        raise ToolError(f"{what} cannot be read")


def is_production(project):
    p = Path(project).resolve()
    return any(p == q or q in p.parents for q in (Path(x).resolve() for x in PRODUCTION))


def copy_exact(src, dst):
    """src's bytes to dst, created exclusively; an existing dst must hold the same bytes."""
    data = Path(src).read_bytes()
    dst = Path(dst)
    if dst.exists():
        if dst.read_bytes() != data:
            raise ToolError(f"{dst.name} exists with other bytes")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "xb") as f:
        f.write(data)


def write_new_text(path, text):
    """text in a file created exclusively; an existing file must hold the same text."""
    path = Path(path)
    if path.exists():
        if path.read_text() != text:
            raise ToolError(f"{path.name} exists with another content")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(text)


# ----------------------------------------------------------------------------- sec. 5: the chain to _final.json

def final_chain(group_name, content, select_dir):
    """Sec. 5: None if the content has no "localized"; else the SHA-256 of select_dir/_final.json when that file is the
    one the content was localized from (its SHA-256 is localized.final_sha256), is final, selects the group with the
    content's run and with localized.from_sha256 as the content's SHA-256; ToolError otherwise."""
    if "localized" not in content:
        return None
    loc = content["localized"]
    if not isinstance(loc, dict):
        raise ToolError("the content's localized is not a record")
    path = Path(select_dir) / FINAL_NAME
    if not path.is_file():
        raise ToolError("no final file")
    try:
        sha = sha256_of(path)
        final = json.loads(path.read_text())
    except (OSError, ValueError):
        raise ToolError("the final file cannot be read")
    if sha != loc.get("final_sha256"):
        raise ToolError("the final file is not the one the content was localized from")
    if not isinstance(final, dict) or final.get("final") is not True:
        raise ToolError("the final file is not final")
    entry = final.get("groups", {}).get(group_name) if isinstance(final.get("groups"), dict) else None
    if not isinstance(entry, dict) or entry.get("selected") is not True:
        raise ToolError("the final file does not select the group")
    if entry.get("run_id") != content.get("run_id"):
        raise ToolError("the final file selects another run")
    if entry.get("select_sha256") != loc.get("from_sha256"):
        raise ToolError("the final file's content hash is not the one the content was localized from")
    return sha


# ----------------------------------------------------------------------------- sec. 2: select --final

def gate_final(project, now, queue, substituted):
    """Sec. 2-1: after PL.CUTOFF, squeue read, no 3-3 job in it (14-8's rule); a replaced clock or queue never with a
    production place."""
    import track3_cmp_t12s33_fit as FIT  # 14-8's queue_has_t12s33 (numpy): only at this gate
    if substituted and is_production(project):
        raise Refused("a replaced clock or queue with a production place")
    if now is None or not now > cutoff():
        raise Refused("before the cutoff")
    if queue is None:
        raise Refused("squeue failed")
    got = FIT.queue_has_t12s33(queue)
    if got is None:
        raise Refused("squeue failed")
    if got:
        raise Refused("a 3-3 job is in the queue")


def select_final(project, when, now, queue, substituted=True):
    """Sec. 2-2: the lines and the exit code. Every group is looked at; a group whose file holds another run (or whose
    run is not chosen now) is not selected and its file is left as it is. When _final.json exists nothing is written:
    the groups found now must be its groups (exit 0) or the command is refused (exit 1)."""
    gate_final(project, now, queue, substituted)
    pl = places(project)
    final_path = pl["select"] / FINAL_NAME
    exists = final_path.exists()
    groups, out = {}, []
    for g in GROUPS:
        path = pl["select"] / f"{g.name}.json"
        rid, data = select_one(g, pl, when)
        if path.exists():
            old = read_json(path, f"the content of {g.name}")
            if rid is not None and rid == old.get("run_id"):
                entry = dict(selected=True, run_id=rid, select_sha256=sha256_of(path))
            else:
                entry = dict(selected=False, reason=CHANGED)
        elif rid is None:
            entry = dict(selected=False, reason=NO_RUN)
        elif exists:
            entry = dict(selected=False, reason=NOT_WRITTEN)
        else:
            write_new(path, data)
            entry = dict(selected=True, run_id=rid, select_sha256=sha256_of(path))
        groups[g.name] = entry
        out.append(f"{g.name} selected" if entry["selected"] else f"{g.name} not selected: {entry['reason']}")
    if exists:
        old = read_json(final_path, "the final file")
        if isinstance(old, dict) and old.get("groups") == groups:
            out.append("final: already written, the same")
            return out, 0
        out.append("final: refused: the final file exists with other groups")
        return out, 1
    n = sum(e["selected"] for e in groups.values())
    write_new(final_path, dict(spec=f"{SPEC_2B} sec. 2", final=True, written_at=when, now_utc=now.isoformat(),
                               cutoff_utc=cutoff().isoformat(), squeue=dict(command=SQUEUE_COMMAND, t12s33_jobs=0),
                               groups=groups, n_selected=n))
    out.append(f"final: written, {n} of {len(GROUPS)} selected")
    return out, 0


def read_final(select_dir, refuse):
    """_final.json of a select folder; refuse (Refused or ToolError) unless it is there and final."""
    path = Path(select_dir) / FINAL_NAME
    if not path.is_file():
        raise refuse("no final file")
    try:
        final = json.loads(path.read_text())
    except (OSError, ValueError):
        raise refuse("the final file cannot be read")
    if not isinstance(final, dict) or final.get("final") is not True or not isinstance(final.get("groups"), dict):
        raise refuse("the final file is not final")
    return path, final


def selected_names(final):
    return [g.name for g in GROUPS
            if isinstance(final["groups"].get(g.name), dict) and final["groups"][g.name].get("selected") is True]


# ----------------------------------------------------------------------------- sec. 3: stage-transfer

def stage_transfer(project):
    """Sec. 3 (Anvil): the lines and the exit code. Checked first (nothing made if one fails): _final.json final, each
    selected content's SHA-256 its select_sha256 and run its run_id, each save step<NNNNNN>.pt in its run's folder.
    Then the select/ copies (before the links, so that the fallback of a refused link has what localize reads), the
    hard links (an existing link must be the same file; the size the content's bytes when an integer), manifest.json.
    Running it again only checks what is there."""
    pl = places(project)
    root = Path(project) / TRANSFER
    final_path, final = read_final(pl["select"], Refused)
    names = selected_names(final)
    contents = {}
    for name in names:
        entry = final["groups"][name]
        path = pl["select"] / f"{name}.json"
        if not path.is_file() or sha256_of(path) != entry.get("select_sha256"):
            raise ToolError(f"{name}: its content's hash is not the final file's")
        c = read_json(path, f"the content of {name}")
        if c.get("run_id") != entry.get("run_id") or not isinstance(c.get("points"), list):
            raise ToolError(f"{name}: its content is not the final file's run")
        for p in c["points"]:
            src = Path(p["path"])
            if src.parent.name != c["run_id"] or not STEP_FILE.fullmatch(src.name):
                raise ToolError(f"{name} j{p.get('j')}: the save is not a step file in the folder of its run")
        contents[name] = (path, c)
    copy_exact(final_path, root / "select" / FINAL_NAME)
    for name, (path, _) in contents.items():
        copy_exact(path, root / "select" / path.name)
    total, n_files, groups = 0, 0, {}
    for name, (_, c) in contents.items():
        files = []
        for p in c["points"]:
            src = Path(p["path"])
            dst = root / "checkpoints" / c["run_id"] / src.name
            if not src.is_file():
                raise ToolError(f"{name} j{p.get('j')}: the save is missing")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError as e:
                    folders = []
                    for _, cc in contents.values():
                        for q in cc["points"]:
                            d = str(Path(q["path"]).parent)
                            if d not in folders:
                                folders.append(d)
                    try:
                        with open(root / "folders.txt", "x") as f:
                            f.write("".join(d + "\n" for d in folders))
                    except FileExistsError:
                        pass
                    return [f"stage-transfer: hard link refused ({errno.errorcode.get(e.errno, type(e).__name__)}); "
                            "folders.txt written"], 1
            elif not os.path.samefile(src, dst):
                raise ToolError(f"{name} j{p.get('j')}: the file in the transfer folder is not the save")
            size = dst.stat().st_size
            if type(p.get("bytes")) is int and size != p["bytes"]:
                raise ToolError(f"{name} j{p.get('j')}: the size of the save is not the content's")
            total += size
            n_files += 1
            files.append(dict(j=p.get("j"), name=src.name, bytes=p.get("bytes"), sha256=p.get("sha256")))
        groups[name] = dict(run_id=c["run_id"], select_sha256=final["groups"][name]["select_sha256"], files=files)
    manifest = dict(spec=f"{SPEC_2B} sec. 3", final_sha256=sha256_of(final_path), groups=groups, n_files=n_files,
                    linked=True)
    write_new_text(root / "manifest.json", json.dumps(manifest, indent=1, allow_nan=False) + "\n")
    out = [f"{g.name} staged" if g.name in contents else f"{g.name} not selected" for g in GROUPS]
    out.append(f"stage-transfer: {n_files} files, {total / 1e9:.1f} GB")
    return out, 0


# ----------------------------------------------------------------------------- sec. 4: localize

def localize_one(name, entry, src_dir, ckpt_dir, pl, when, final_sha):
    """Sec. 4 1-5 for one selected group: "already" or "localized", or ToolError."""
    dst = pl["select"] / f"{name}.json"
    src = src_dir / "select" / f"{name}.json"
    if not src.is_file():
        raise ToolError("no content in the transfer folder")
    from_sha = sha256_of(src)
    content = read_json(src, "the content in the transfer folder")
    try:
        points = [dict(p, path=str(ckpt_dir / content["run_id"] / Path(p["path"]).name), ledger_path=p["path"])
                  for p in content["points"]]
    except (KeyError, TypeError):
        raise ToolError("the content in the transfer folder is not a content")
    if dst.exists():
        old = read_json(dst, "its content")
        old_points = old.get("points") if isinstance(old.get("points"), list) else []
        loc = old.get("localized") if isinstance(old.get("localized"), dict) else {}
        same = (old.get("run_id") == content.get("run_id") and loc.get("from_sha256") == from_sha
                and [(q.get("path"), q.get("sha256")) if isinstance(q, dict) else None for q in old_points]
                == [(q["path"], q.get("sha256")) for q in points])
        if not same:
            raise ToolError("its content exists and differs")
        final_chain(name, old, pl["select"])
        return "already"
    if from_sha != entry.get("select_sha256"):
        raise ToolError("the content's hash is not the final file's")
    for p in points:
        f = Path(p["path"])
        if not f.is_file():
            raise ToolError(f"j{p.get('j')}: the save is missing")
        if type(p.get("bytes")) is int and f.stat().st_size != p["bytes"]:
            raise ToolError(f"j{p.get('j')}: the size of the save is not the content's")
        if sha256_file(f) != p.get("sha256"):
            raise ToolError(f"j{p.get('j')}: the hash of the save is not the content's")
    data = dict(content, points=points, localized=dict(from_sha256=from_sha, final_sha256=final_sha,
                                                       from_dir=str(src_dir), ckpt_dir=str(ckpt_dir), at=when))
    write_new(dst, data)
    final_chain(name, data, pl["select"])
    return "localized"


def localize(project, from_dir, ckpt_dir, when, now, machine):
    """Sec. 4 (DeltaAI): the lines and the exit code (1 if a group is refused). Refused (exit 2) before the cutoff,
    on another machine than aarch64, when <from>/select/_final.json is not final, or when $PROJECT/q2/select/_final.json
    exists with other bytes."""
    if now is None or not now > cutoff():
        raise Refused("before the cutoff")
    if machine != "aarch64":
        raise Refused("uname -m is not aarch64")
    src_dir = Path(from_dir).resolve()
    ckpt = Path(ckpt_dir).resolve() if ckpt_dir else src_dir / "checkpoints"
    final_path, final = read_final(src_dir / "select", Refused)
    pl = places(project)
    try:
        copy_exact(final_path, pl["select"] / FINAL_NAME)
    except ToolError:
        raise Refused("the final file here exists with other bytes")
    final_sha = sha256_of(final_path)
    out, code = [], 0
    for g in GROUPS:
        entry = final["groups"].get(g.name)
        if not isinstance(entry, dict) or entry.get("selected") is not True:
            out.append(f"{g.name} not selected")
            continue
        try:
            out.append(f"{g.name} {localize_one(g.name, entry, src_dir, ckpt, pl, when, final_sha)}")
        except ToolError as e:
            out.append(f"{g.name} refused: {e}")
            code = 1
        except (OSError, ValueError, KeyError, TypeError) as e:
            out.append(f"{g.name} refused: {type(e).__name__}")
            code = 1
    return out, code


# ----------------------------------------------------------------------------- sec. 8-3: the measurements of a group

def measurements_of(pl, name):
    """[(n, folder name, its job's ledger or None)] of the group's measurement folders in n order (no point record is
    opened)."""
    dirs = points_dirs(pl["points"], name)
    has = Path(pl["ledger"]).is_dir()
    return [(n, dirs[n].name, ledger_of_points(pl["ledger"], name, dirs[n].name) if has else None)
            for n in sorted(dirs)]


def _same_nan_j(a, b):
    """The j of two measurements that both stopped with nan at the same j (not null), else None."""
    if all(m["state"] == "stopped" and m["stop_code"] == "nan" for m in (a, b)):
        j = a["stop_j"]
        if type(j) is int and j == b["stop_j"]:
            return j
    return None


def measurement_sequence(group, measurements, submitted, ended, running_by_name=(), skips=None):
    """Sec. 8-3 (part 1 D8). measurements: [(n, folder, ledger or None)] in n order; submitted: the job ids of the
    group's submitted rows of the submit record, in order; ended(job id): True when the job ended, False when it is
    waiting or running, None when it is not known (taken as not ended); running_by_name: the ids of the jobs with the
    group's name that sacct lists as running; skips: {job id: the skip of its submitted row}, read for a measurement
    whose ledger has no skip_j yet (revision 1 item 2). Returns {ok, why, next, skip, measurements,
    jobs_without_measurement}."""
    submitted = [str(x) for x in submitted]
    skips = {str(k): v for k, v in (skips or {}).items()}

    def skip_of(m):
        # the driver writes skip_j only after its first checks: a job stopped (or still running) before them has
        # null, and the j it was submitted to skip is in its row of the submit record; None: neither has a j
        if m["skip_j"] is not None:
            return m["skip_j"]
        row = skips.get(m["job_id"])
        return [row] if type(row) is int else None

    meas = []
    for n, folder, led in measurements:
        if led is None:
            meas.append(dict(dir=folder, n=n, job_id=None, state="no-ledger", stop_code=None, stop_j=None, skip_j=None,
                             end_time=None))
            continue
        job = None if led.get("job_id") is None else str(led.get("job_id"))
        status = led.get("status")
        if status == "complete":
            state = "complete"
        elif status == "stopped":
            state = "stopped"
        elif status == "running":
            state = "ended-running" if ended(job) is True else "running"
        else:
            state = "unknown"
        stop = led.get("stop") if isinstance(led.get("stop"), dict) else {}
        meas.append(dict(dir=folder, n=n, job_id=job, state=state, stop_code=stop.get("code"), stop_j=stop.get("j"),
                         skip_j=led.get("skip_j"), end_time=led.get("end_time")))
    states = {j: ended(j) for j in submitted}
    measured_jobs = {m["job_id"] for m in meas}
    without = [j for j in submitted if j not in measured_jobs and states[j] is True]

    def result(ok, why, nxt, skip=None):
        return dict(ok=ok, why=why, next=nxt, skip=skip, measurements=meas, jobs_without_measurement=without)

    # the rules (out of them: ok false, next none)
    for m in meas:
        if m["state"] == "no-ledger":
            return result(False, "rule 1: a measurement folder has no ledger", "none")
        if m["state"] == "unknown":
            return result(False, "rule 1: a ledger has another status than complete, stopped or running", "none")
        if m["job_id"] not in submitted:
            return result(False, "rule 1: a measurement's job is not in the submit record", "none")
    for m in meas[:-1]:
        if m["state"] not in ("stopped", "ended-running"):
            return result(False, "rule 2: a measurement before the last did not stop or end running", "none")
    if len(meas) > 3:
        return result(False, "rule 3: a fourth measurement", "none")
    if any(skip_of(m) not in (None, []) for m in meas[:2]):
        return result(False, "rule 3: the first or the second measurement skipped a j", "none")
    if len(meas) == 3:
        j, third = _same_nan_j(meas[0], meas[1]), skip_of(meas[2])
        # a running third measurement with no j yet is waited for (next: wait below), not judged
        if j is None or (third is None and meas[2]["state"] != "running") or third not in (None, [j]):
            return result(False, "rule 3: the third measurement is not the one after two nan stops at the same j",
                          "none")
    # next
    if any(j not in submitted for j in running_by_name):
        return result(True, "a job not in the submit record", "wait")
    waiting = [j for j in submitted if states[j] is not True]
    if waiting:
        return result(True, "a submitted job is not in sacct" if any(states[j] is None for j in waiting)
                      else "a job is waiting or running", "wait")
    if not meas:
        if not submitted:
            return result(True, "not submitted yet", "submit")
        if len(without) < MAX_WITHOUT:
            return result(True, "the jobs ended without measuring: submitted again", "submit")
        return result(True, WITHOUT, "none")
    last = meas[-1]
    if last["state"] == "complete":
        return result(True, "complete", "none")
    if len(meas) == 1:
        nxt, skip, why = "again", None, "the first measurement stopped: measured again"
    elif len(meas) == 2 and _same_nan_j(meas[0], meas[1]) is not None:
        nxt, skip = "again", _same_nan_j(meas[0], meas[1])
        why = "two nan stops at the same j: measured again without it"
    else:
        nxt, skip, why = "none", None, NO_MORE
    after = submitted[submitted.index(last["job_id"]) + 1:]
    if nxt == "again" and len([j for j in after if j not in measured_jobs]) >= MAX_WITHOUT:
        return result(True, WITHOUT, "none")
    return result(True, why, nxt, skip)


# ----------------------------------------------------------------------------- sec. 8-2: submit-plan

def sacct_command():
    user = os.environ.get("USER") or getpass.getuser()
    return ["sacct", "-X", "-n", "-P", "-u", user, "-S", SACCT_START, "-o", SACCT_FIELDS]


def sacct_text():
    """The output of sacct_command(), or None if it fails or takes longer than SACCT_TIMEOUT."""
    try:
        res = subprocess.run(sacct_command(), capture_output=True, text=True, timeout=SACCT_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout if res.returncode == 0 else None


def gpus_of(tres):
    """The GPUs of AllocTRES: gres/gpu=<n>, else the first gres/gpu:<type>=<n> (never both added), else 1."""
    plain = typed = None
    for item in tres.split(",") if tres else []:
        key, _, value = item.partition("=")
        if key == "gres/gpu" or key.startswith("gres/gpu:"):
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError("a gres/gpu without a count")
            if key == "gres/gpu":
                plain = int(value) if plain is None else plain
            elif typed is None:
                typed = int(value)
    return plain if plain is not None else typed if typed is not None else 1


def sacct_rows(text):
    """[dict(job_id, name, state, running, elapsed, gpus)] of sacct's lines, or None if one cannot be read."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        f = line.split("|")
        if len(f) != 5 or not f[0].strip() or not f[2].split() or not re.fullmatch(r"[0-9]+", f[3].strip()):
            return None
        try:
            gpus = gpus_of(f[4].strip())
        except ValueError:
            return None
        state = f[2].split()[0]
        rows.append(dict(job_id=f[0].strip(), name=f[1].strip(), state=state, running=state in RUNNING_STATES,
                         elapsed=int(f[3]), gpus=gpus))
    return rows


def read_submit_log(path):
    if not Path(path).is_file():
        return []
    try:
        rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        raise Refused("the submit record cannot be read")
    if not all(isinstance(r, dict) for r in rows):
        raise Refused("the submit record cannot be read")
    return rows


def submit_log_path(project):
    return Path(project) / "q2" / SUBMIT_LOG


def plan(project, cluster, now, sacct):
    """Sec. 8-2: everything submit-plan and submit-log --settle decide, read only: {lines, submits [(group, skip)],
    state, already (the record's settled or closed row, or None), groups, gpu_hours}. Refused (exit 2) before the
    cutoff, without _final.json, when sacct failed or a line of it or of the submit record cannot be read."""
    if now is None or not now > cutoff():
        raise Refused("before the cutoff")
    pl = places(project)
    _, final = read_final(pl["select"], Refused)
    if sacct is None:
        raise Refused("sacct failed")
    rows = sacct_rows(sacct)
    if rows is None:
        raise Refused("a line of sacct cannot be read")
    log = read_submit_log(submit_log_path(project))
    budget = [r for r in rows if r["name"] in BUDGET_NAMES]
    over = sum(r["elapsed"] * r["gpus"] for r in budget if not r["running"])
    running = sum(max(r["elapsed"], RUN_SECONDS) * r["gpus"] for r in budget if r["running"])
    by_id = {r["job_id"]: r for r in rows}

    def ended(job):
        r = by_id.get(job)
        return None if r is None else not r["running"]

    already = next((r for r in log if r.get("outcome") in ("settled", "closed")), None)
    closed = now > DEADLINE
    groups, used, submits = {}, over + running, []
    for name in ORDER:
        entry = final["groups"].get(name) if isinstance(final["groups"].get(name), dict) else {}
        mine = [r for r in log if r.get("outcome") == "submitted" and r.get("group") == name]
        skips = {}
        for r in mine:
            skips.setdefault(str(r.get("job_id")), r.get("skip"))
        seq = measurement_sequence(
            name, measurements_of(pl, name), [r.get("job_id") for r in mine], ended,
            [r["job_id"] for r in rows if r["name"] == name and r["running"]], skips)
        nxt, skip, reason = "none", None, None
        path = pl["select"] / f"{name}.json"
        if entry.get("selected") is not True:
            reason = "not selected"
        elif not path.is_file():
            reason = "no content"
        else:
            try:
                fc = final_chain(name, read_json(path, "the content"), pl["select"])
            except ToolError as e:
                reason = f"chain: {e}"
            else:
                if cluster == "deltaai" and fc is None:
                    reason = "not localized"
                elif cluster == "anvil" and fc is not None:
                    reason = "localized on anvil"
                else:
                    nxt, skip, reason = seq["next"], seq["skip"], seq["why"]
        if nxt in ("submit", "again"):
            if already is not None:
                reason = f"not submitted: the submit record is {already['outcome']}"
            elif closed:
                reason = "not submitted: after the deadline"
            elif used + RUN_SECONDS > CAP_GPU_SECONDS:  # every run costs 8t: after the first cut, all are cut
                reason = "not submitted: GPU hours cap"
            else:
                used += RUN_SECONDS
                submits.append((name, skip))
        groups[name] = dict(selected=entry.get("selected") is True, ok=seq["ok"], why=seq["why"], next=nxt,
                            reason=reason, measurements=seq["measurements"],
                            jobs_without_measurement=seq["jobs_without_measurement"])
    any_running = any(r["running"] for r in budget)
    # revision 1 item 1: localize (again) can still fix these, so settling now would drop the group only because
    # of the order in which a person ran the steps
    fixable = any(g["selected"] and (g["reason"] in FIXABLE or g["reason"].startswith("chain: "))
                  for g in groups.values())
    if already is not None:
        state = already["outcome"]
    elif closed:
        state = "closed"
    elif submits or any_running or fixable or any(g["next"] == "wait" for g in groups.values()):
        state = "open"
    else:
        state = "settled"
    this = len(submits) * RUN_SECONDS
    lines = [f"q2 plan: GPU hours: over {over / 3600:.2f}, running {running / 3600:.2f}, this {this / 3600:.2f}, "
             f"cap {CAP_GPU_SECONDS // 3600}"]
    lines += [f"q2 plan: {name} {g['next']} {g['reason']}" for name, g in groups.items()]
    lines += [f"submit {name} {'-' if skip is None else skip}" for name, skip in submits]
    lines.append(f"state {state}")
    return dict(lines=lines, submits=submits, state=state, already=already, groups=groups,
                gpu_hours=dict(ended=over / 3600, running=running / 3600))


# ----------------------------------------------------------------------------- sec. 8-4, 8-5: submit-log

def submit_log_submitted(project, when, cluster, mode, group, job_id, commit, time_limit, skip):
    """Sec. 8-4: one submitted row added to the submit record."""
    if cluster not in ("deltaai", "anvil"):
        raise ToolError("the cluster is not deltaai or anvil")
    if mode == "check3":
        ok = group == CHECK3_GROUP and skip == "-"
    elif mode == "run":
        ok = GROUP_NAME.fullmatch(group or "") is not None and re.fullmatch(r"-|[1-8]", skip or "") is not None
    else:
        ok = False
    if not ok:
        raise ToolError("the mode, the group or the skip is not one of a submission")
    if not re.fullmatch(r"[0-9]+", job_id or "") or not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise ToolError("the job id or the commit is not of its form")
    if not re.fullmatch(r"[0-9]{2}:[0-9]{2}:[0-9]{2}", time_limit or ""):
        raise ToolError("the time limit is not hh:mm:ss")
    row = dict(at=when, cluster=cluster, mode=mode, group=group, job_id=job_id, commit=commit, time_limit=time_limit,
               skip=None if skip == "-" else int(skip), outcome="submitted")
    path = submit_log_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return [f"submit-log: {group} recorded as submitted"], 0


def git_head():
    try:
        r = subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        r = None
    head = r.stdout.strip() if r is not None and r.returncode == 0 else ""
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ToolError("git rev-parse HEAD fails")
    return head


def submit_log_settle(project, cluster, when, now, sacct, head=None):
    """Sec. 8-5: the state again as submit-plan reads it; one settled or closed row added only in that state (exit 0),
    none when the record has one already (exit 0) or the state is open (exit 1)."""
    if cluster not in ("deltaai", "anvil"):
        raise Refused("the cluster is not deltaai or anvil")
    got = plan(project, cluster, now, sacct)
    if got["already"] is not None:
        return [f"submit-log: already {got['already']['outcome']}; nothing written"], 0
    if got["state"] == "open":
        return ["submit-log: the state is open; nothing written"], 1
    row = dict(at=when, cluster=cluster, outcome=got["state"], commit=head or git_head(),
               groups={name: got["groups"][name] for name in ORDER}, gpu_hours=got["gpu_hours"])
    path = submit_log_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return [f"submit-log: {got['state']} written"], 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sel = sub.add_parser("select")
    sel.add_argument("--final", action="store_true")
    cg = sub.add_parser("check-groups")
    cg.add_argument("--ledger-dir", required=True)
    cg.add_argument("--ckpt-dir", required=True)
    sub.add_parser("status")
    sub.add_parser("check-report")
    sub.add_parser("stage-transfer")
    lo = sub.add_parser("localize")
    lo.add_argument("--from", dest="from_dir", required=True)
    lo.add_argument("--ckpt-dir")
    sp = sub.add_parser("submit-plan")
    sp.add_argument("cluster", choices=("deltaai", "anvil"))
    sl = sub.add_parser("submit-log")
    how = sl.add_mutually_exclusive_group(required=True)
    how.add_argument("--submitted", action="store_true")
    how.add_argument("--settle", choices=("deltaai", "anvil"))
    for opt in ("--cluster", "--mode", "--group", "--job-id", "--commit", "--time-limit", "--skip"):
        sl.add_argument(opt)
    args = ap.parse_args(argv)
    now = utc_now()  # the one reading of the clock
    when = now.astimezone().isoformat(timespec="seconds")
    label = {"select": "select --final" if args.cmd == "select" and args.final else None,
             "stage-transfer": "stage-transfer", "localize": "localize", "submit-plan": "q2 plan",
             "submit-log": "submit-log"}.get(args.cmd)
    try:
        project = project_dir()
        if args.cmd == "select" and args.final:
            import track3_cmp_t12s33_fit as FIT
            lines, code = select_final(project, when, now, FIT.squeue_text(), substituted=False)
        elif args.cmd == "select":
            lines, code = select(project, when)
        elif args.cmd == "check-groups":
            lines, code = check_groups(project, args.ledger_dir, args.ckpt_dir, when)
        elif args.cmd == "status":
            lines, code = status(project), 0
        elif args.cmd == "check-report":
            lines, code = check_report(project)
        elif args.cmd == "stage-transfer":
            lines, code = stage_transfer(project)
        elif args.cmd == "localize":
            lines, code = localize(project, args.from_dir, args.ckpt_dir, when, now, os.uname().machine)
        elif args.cmd == "submit-plan":
            lines, code = plan(project, args.cluster, now, sacct_text())["lines"], 0
        elif args.settle:
            if any(getattr(args, k) is not None for k in ("cluster", "mode", "group", "job_id", "commit",
                                                          "time_limit", "skip")):
                raise Refused("--settle takes only the cluster")
            lines, code = submit_log_settle(project, args.settle, when, now, sacct_text())
        else:
            lines, code = submit_log_submitted(project, when, args.cluster, args.mode, args.group, args.job_id,
                                               args.commit, args.time_limit, args.skip)
    except Refused as e:
        print(f"{label}: refused: {e}" if label else f"ERROR: {e}", file=sys.stderr)
        return 2
    except ToolError as e:
        print(f"{label}: refused: {e}" if label else f"ERROR: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - the text of other errors may hold a path or a number (sec. 5)
        print(f"{label}: error: {type(e).__name__}" if label else f"ERROR: {type(e).__name__}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
