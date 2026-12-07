"""exp03 TODO14 (Figure C), spec 16-4: the submission tool. It reads stage 3's T and A's plan (inputs), fixes the
stage by the first budget check (stage), lists the jobs that may go now (next), writes the job files of spec 16-3 and
calls sbatch (submit, only when started by experiments/exp03_track3_baseline/todo14_anvil_submit.sh), and tells by
its rule when every planned run is done (plan-status).

    inputs          --root R --ledger-dir L --canon C
    stage           --root R --ledger-dir L --data D --mybalance-file M --balance X [--plan2-su P]
    plan-status     --root R --ledger-dir L --data D
    next            --root R --ledger-dir L --data D
    settle          --root R --ledger-dir L --data D
    remove          --root R --ledger-dir L --data D
    release         --root R --ledger-dir L --run-id RID --finding F --note TEXT [--fix-commit C]
    submit          --root R --ledger-dir L --data D [--limit N] [--fix-note TEXT] [--dry-run]
    record-cancel   --root R --ledger-dir L --job-id J
    record-recover  --root R --ledger-dir L --job-id J
    record-orphan   --root R --ledger-dir L --unit U
    record-noledger --root R --ledger-dir L --job-id J --failure-class infrastructure|our_setting --note TEXT
    (every command also takes --now <YYYY-MM-DDTHH:MM:SSZ>, for the tests)

Exit codes: 0 done; 1 stopped by a rule (the records written before the stop are kept) or the answer was not yes;
2 refused (an input, the environment or a record of the wrong form; nothing written).

Shown and written is only what todo14.md sec. 10 lets be seen, with T, the multiplier, plan_path, plan_key, the stage
and the budget's terms (3-6). The plan files and s3_plan_ref.json of stage 3's counted adapt_up runs (not its
calibration runs, revision 2) are opened by inputs alone, to compare SHA-256s, keys and the plan value's string; theta,
the plans' SHA-256, ln_T_star, sigma_a and every loss are never shown or written. No closed file of
Figure C is opened. torch and the copies' track3_sweep_common are not imported.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_figc_common as F  # noqa: E402
import track3_figc_ledger as L  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_ledger as MS3  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

TOOL = Path(__file__).resolve()
REPO = F.REPO
WRAPPER = "experiments/exp03_track3_baseline/todo14_anvil_submit.sh"
JOB_SCRIPT = "experiments/exp03_track3_baseline/todo14_anvil_run.sbatch"
CANON_NAME = "out/summary.json"
INPUTS_SCHEMA, STAGE_SCHEMA, BIG_SCHEMA = "figc-inputs/1", "figc-stage/1", "figc-big/1"
NOT_RUN_SCHEMA, SUBMISSION_SCHEMA = "figc-not-run/1", "figc-submission/1"
# The spec names no schema for these two; each record file of R/inputs carries one so that a stray line is refused
REMOVED_SCHEMA, HOLD_SCHEMA = "figc-removed/1", "figc-hold/1"
ACCOUNT = "cis261753-ai"
LEVELS = ("0929", "0975")
MAIN, ADDED, SHIFT = (211, 307, 419), (503, 607, 701), (809, 907, 1009)
SHIFT_J = {809: 1, 907: 2, 1009: 3}
T_DEFAULT = 1_703_936_000  # todo14.md sec. 5 (S10): T when stage 3 did not identify T*
RESERVE_SU = 20
X1_KMAX, BIG4_MAX, BIG2_MAX = 18050, 4450, 9025
S_LOW = Fraction(123, 100) * 524288  # the range of S_A: [ceil(T / (1.23 x 524,288)), floor(T / 131,072)]
MAIN_PARTNERS = ("q", "x1", "big", "bbar", "ramp", "replay")
DROP_ORDER = ("q", "x1", "big", "ramp", "replay", "bbar")  # stage 4-1 .. 4-6 drop these one by one
PARTNER_ORDER = ("bbar", "replay", "ramp", "big", "x1", "q")  # E1
STAGES = ("0", "1", "2", "3", "4-1", "4-2", "4-3", "4-4", "4-5", "4-6")
HOLD_REASONS = ("short_check_mismatch", "mismatch", "steps_differ", "record_mismatch")
FINDINGS = ("genuine_divergence", "implementation_error", "infrastructure")
KINDS = ("listed", "submitted", "stopped", "cancelled", "recovered", "orphan", "no_ledger")
SQUEUE_FORMAT = "JobID:20,Name:100,State:20,TimeLimit:20,tres-alloc:300"
SACCT_FORMAT = "JobID,JobName%100,User,State,Elapsed,AllocTRES,Start,End"
RECOVER_FORMAT = "JobID,JobName%100,Comment%200,State"
# record-noledger's sacct (11-5, revision 1): sacct -X -P -n -j J --format=NOLEDGER_FORMAT
NOLEDGER_FORMAT = "JobID,JobName%100,State,ExitCode"
UTC_FORM = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
COMMIT = re.compile(r"[0-9a-f]{40}")
JOB_ID = re.compile(r"[0-9]+")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
EST = ZoneInfo("America/New_York")
NOW = None  # --now


class Refuse(Exception):
    """Exit 2: an input, the environment or a record of the wrong form; nothing is written."""


class Stop(Exception):
    """Exit 1: a rule stopped the command; what was written before stays."""


def say(text=""):
    print(text, flush=True)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def su(seconds):
    """GPU hours (SU on Anvil) of a number of GPU seconds, for the screen."""
    return f"{float(Fraction(seconds) / 3600):.2f}"


def hms(seconds):
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# ----------------------------------------------------------------------------- times, files, the answer

def utc_now():
    if NOW is not None:
        return NOW
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)


def utc_text(dt=None):
    return (dt or utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text):
    if not isinstance(text, str) or not UTC_FORM.fullmatch(text):
        raise Refuse(f"{text!r} is not a time of the form YYYY-MM-DDTHH:MM:SSZ")
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


def local_text(utc):
    """3-5: a UTC time of the records as the login node's local time, for sacct -S."""
    return parse_utc(utc).astimezone().strftime("%Y-%m-%dT%H:%M:%S")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    try:
        return F.sha256_file(path)
    except OSError:
        raise Refuse(f"{path} cannot be read") from None


def text_of(obj):
    """2: what every new file or line holds, through F.dumps_guarded (no key holding loss, no plan_sha256)."""
    return F.dumps_guarded(obj, indent=1) + "\n"


def write_text_new(path, text):
    """A new file only ("x"), synced."""
    with open(path, "x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def append_row(path, obj):
    """One JSON line added with O_APPEND and synced; nothing in the file is rewritten."""
    data = (F.dumps_guarded(obj) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def read_json(path, what):
    try:
        with open(path) as f:
            return json.load(f)
    except OSError:
        raise Refuse(f"{what} {path} cannot be read") from None
    except ValueError:
        raise Refuse(f"{what} {path} is not JSON") from None


def read_rows(path, schema):
    """The lines of an append-only record, each one JSON object of the schema; none if the file is not there."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        raise Refuse(f"{path} cannot be read") from None
    rows = []
    for i, line in enumerate(lines, 1):
        try:
            d = json.loads(line)
        except ValueError:
            raise Refuse(f"{path} line {i} is not JSON") from None
        if not isinstance(d, dict) or d.get("schema") != schema:
            raise Refuse(f"{path} line {i} is not a {schema} row")
        rows.append(d)
    return rows


def confirm(what):
    """3-4: the answer is one line of standard input; only "yes" (spaces around it aside) writes."""
    say(f"type yes to {what}; any other answer {'submits' if what == 'submit' else 'writes'} nothing")
    return sys.stdin.readline().strip() == "yes"


def head_commit():
    try:
        res = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        raise Refuse("git cannot be run") from None
    head = res.stdout.strip()
    if res.returncode != 0 or not COMMIT.fullmatch(head):
        raise Refuse("the HEAD of the repository cannot be read")
    return head


def tool_sha256():
    return sha256_file(TOOL)


# ----------------------------------------------------------------------------- 3-5: Slurm

def run_command(argv, what):
    try:
        res = subprocess.run(argv, capture_output=True, text=True)
    except OSError:
        raise Refuse(f"{what} cannot be run") from None
    if res.returncode != 0:
        last = res.stderr.strip().splitlines()[-1:] or [""]
        raise Refuse(f"{what} exited {res.returncode}: {last[0]}")
    return res.stdout


def slurm_seconds(text):
    """[D-]HH:MM:SS or MM:SS; any other form stops (3-5)."""
    m = re.fullmatch(r"(?:([0-9]+)-)?([0-9]+):([0-9]{2}):([0-9]{2})", text)
    if m:
        d, h, mi, s = (int(x) if x else 0 for x in m.groups())
        return ((d * 24 + h) * 60 + mi) * 60 + s
    m = re.fullmatch(r"([0-9]+):([0-9]{2})", text)
    if m:
        return int(m[1]) * 60 + int(m[2])
    raise Refuse(f"the Slurm time {text!r} is not [D-]HH:MM:SS or MM:SS")


def gpu_count(tres, allow_empty):
    """gres/gpu=N of a TRES list; an empty AllocTRES (a job that ended before it started) is 0 GPUs, any other list
    without gres/gpu= stops rather than being read as 0 (3-5)."""
    m = re.search(r"(?:^|,)gres/gpu=([0-9]+)(?:,|$)", tres)
    if m:
        return int(m[1])
    if allow_empty and tres == "":
        return 0
    raise Refuse(f"the TRES {tres!r} has no gres/gpu=")


def squeue():
    user = os.environ.get("USER")
    if not user:
        raise Refuse("USER is not set; squeue -u $USER cannot be asked")
    out = run_command(["squeue", "-h", "-u", user, "-O", SQUEUE_FORMAT], "squeue")
    rows = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        if len(line) < 161:
            raise Refuse(f"squeue gave a line of another form: {line.strip()!r}")
        jid, name, state = line[0:20].strip(), line[20:120].strip(), line[120:140].strip()
        limit, tres = line[140:160].strip(), line[160:].strip()
        if not JOB_ID.fullmatch(jid) or not name or not state:
            raise Refuse(f"squeue gave a line of another form: {line.strip()!r}")
        rows[jid] = dict(job_id=jid, name=name, state=state, limit_s=slurm_seconds(limit),
                         gpus=gpu_count(tres, False))
    return rows


def sacct_since(utc):
    """3-5's sacct of the account from a UTC time of the records (passed as the local time; both are shown)."""
    local = local_text(utc)
    say(f"sacct -S {local} (local time of {utc})")
    out = run_command(["sacct", "-X", "-P", "-n", "-a", "-A", ACCOUNT, "-S", local, f"--format={SACCT_FORMAT}"],
                      "sacct")
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        w = line.split("|")
        if len(w) != 8 or not JOB_ID.fullmatch(w[0]):
            raise Refuse(f"sacct gave a line of another form: {line!r}")
        rows.append(dict(job_id=w[0], name=w[1], user=w[2], state=w[3], elapsed_s=slurm_seconds(w[4]),
                         gpus=gpu_count(w[5], True), start=w[6], end=w[7]))
    return rows


def sacct_job(job_id, fmt):
    out = run_command(["sacct", "-X", "-P", "-n", "-j", job_id, f"--format={fmt}"], "sacct")
    n = fmt.count(",") + 1
    rows = [line.split("|") for line in out.splitlines() if line.strip()]
    rows = [w for w in rows if w[0] == job_id]
    if len(rows) != 1 or len(rows[0]) != n:
        raise Refuse(f"sacct -j {job_id} did not give one line of {n} fields")
    return rows[0]


# ----------------------------------------------------------------------------- 3-3: the planned runs

def unit_of(key):
    """The unit of a planned run with rerun 0 (spec 16-3 2-1's form); "big" stays big until it is decided (E9)."""
    cond, level, seed, k = key
    return f"{cond}-mu{level}-s{seed}" + (f"-k{k}" if k else "")


def key_of_run(run):
    cond = run["cond"]
    return ("big" if cond in ("big2", "big4") else cond, run["level"], run["seed"], run["start_shard"])


def stage_plan(stage, ks):
    """3-3: the keys (cond, level, seed, shift) of a stage, both levels. a_first plans A alone, as stage 4-6 (E6)."""
    keys = []
    for level in LEVELS:
        if stage in ("a_first", "4-6"):
            conds = ("adapt",)
        elif stage.startswith("4-"):
            drop = DROP_ORDER[:int(stage[2:])]
            conds = ("adapt",) + tuple(c for c in MAIN_PARTNERS if c not in drop)
        else:
            conds = ("adapt",) + MAIN_PARTNERS
        keys += [(c, level, s, 0) for s in MAIN for c in conds]
        if stage in ("0", "1", "2"):
            added = ("adapt", "bbar") + (("replay",) if stage in ("0", "1") else ())
            keys += [(c, level, s, 0) for s in ADDED for c in added]
        if stage == "0":
            keys += [(c, level, s, ks[level][s]["k"]) for s in SHIFT for c in ("adapt", "bbar", "replay")]
    return keys


def group_of(seed):
    return 0 if seed in MAIN else 1 if seed in ADDED else 2


def order_of(key):
    """E1: A by the seed's set, level, seed; the partners by cond (PARTNER_ORDER), level, seed."""
    cond, level, seed, _ = key
    if cond == "adapt":
        return (0, group_of(seed), LEVELS.index(level), seed)
    return (1, PARTNER_ORDER.index(cond), LEVELS.index(level), seed)


def shift_ks(inputs, data):
    """8-4: n_T of each level's T over the shards of --data (their headers only), and k_j = F.shift_k(j, n_T)."""
    if data is None:
        raise Refuse("--data is needed")
    files = sorted(Path(data).glob("fineweb_train_*.bin"))
    out = {}
    for level in LEVELS:
        T = inputs["levels"][level]["tokens"]
        try:
            n_T = F.shard_count(T, files)
        except (ValueError, SystemExit):
            raise Refuse(f"the shards of {data} do not give n_T for T of level {level}") from None
        out[level] = {s: dict(j=j, n_T=n_T, k=F.shift_k(j, n_T)) for s, j in SHIFT_J.items()}
    return out


def check_start_shard(T, k, data):
    """8-4: F.start_shard_check(T, k) with a temporary folder as the current folder, its data/fineweb10B a symlink to
    --data; the folder is removed after."""
    tmp = tempfile.mkdtemp(prefix="figc_shard_")
    old = os.getcwd()
    try:
        (Path(tmp) / "data").mkdir()
        os.symlink(os.path.abspath(data), Path(tmp) / "data" / "fineweb10B")
        os.chdir(tmp)
        F.start_shard_check(T, k)
    except ValueError as e:
        raise Stop(f"start shard {k} for T {T}: {e}") from None
    finally:
        os.chdir(old)
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------- 5-2, 9-1: the worst upper bounds

class Limits:
    """limit_s of spec 16-3 sec. 6 (L.times) for one T, over the range of S_A, kept once computed."""
    _of_T = {}

    def __new__(cls, T):
        if T not in cls._of_T:
            self = super().__new__(cls)
            self.T = T
            self.lo, self.hi = math.ceil(Fraction(T) / S_LOW), T // S3.B_MIN
            self._one, self._arr, self._max = {}, {}, {}
            cls._of_T[T] = self
        return cls._of_T[T]

    def one(self, cond, S, shift=0):
        """A job's limit_s; x1 counts only with S_A at most K_max (5-2)."""
        if cond == "x1" and S > X1_KMAX:
            return 0
        run = dict(cond=cond, tokens=self.T, steps=None if cond == "adapt" else S,
                   batch_tokens=F.STAGE2_BATCH.get(cond), start_shard=shift)
        N = L.short_check_rule(run)[0]
        key = (cond, run["steps"], N)
        if key not in self._one:
            self._one[key] = L.times(run, N)["limit_s"]
        return self._one[key]

    def adapt(self, shift=0):
        return self.one("adapt", None, shift)

    def array(self, cond, shift):
        key = (cond, shift != 0)
        if key not in self._arr:
            self._arr[key] = [self.one(cond, S, shift) for S in range(self.lo, self.hi + 1)]
        return self._arr[key]

    def gmax(self, conds, dom, shift=0, upper=None, above=None):
        """The largest sum of the conds' limits over S in dom (lo, hi), S <= upper and S > above; None if no S."""
        lo, hi = dom
        if upper is not None:
            hi = min(hi, upper)
        if above is not None:
            lo = max(lo, above + 1)
        if lo > hi:
            return None
        if not conds:
            return 0
        if lo == hi:
            return sum(self.one(c, lo, shift) for c in conds)
        if not (self.lo <= lo and hi <= self.hi):
            raise ValueError(f"S range {lo}..{hi} outside {self.lo}..{self.hi}")
        key = (tuple(conds), lo, hi, shift != 0)
        if key not in self._max:  # the budget asks the same ranges for every job of a list
            arrs = [self.array(c, shift) for c in conds]
            a, b = lo - self.lo, hi - self.lo + 1
            self._max[key] = max(sum(v) for v in zip(*(x[a:b] for x in arrs)))
        return self._max[key]


def resolved(conds, big):
    """The conds with big as the batch decided (big4, big2), or without it (none)."""
    out = [c for c in conds if c != "big"]
    if "big" in conds and big in ("big4", "big2"):
        out.append(big)
    return tuple(sorted(out))


def main_max(lim, conds_of, doms, big):
    """5-2: the main seeds' partners with a separate S_A per seed. With big planned and not yet decided, its batch is
    fixed by M2, the largest of the three S_A: each split (big4 M2 <= 4,450, big2 4,450 < M2 <= 9,025, none M2 > 9,025)
    takes its largest sum, and the largest of them counts."""
    if not any("big" in conds_of[s] for s in MAIN) or big is not None:
        return sum(lim.gmax(resolved(conds_of[s], big), doms[s]) or 0 for s in MAIN if conds_of[s])
    best = None
    for split, cap, above in (("big4", BIG4_MAX, None), ("big2", BIG2_MAX, BIG4_MAX), ("none", None, BIG2_MAX)):
        anys, ups = {}, {}
        for s in MAIN:
            conds = resolved(conds_of[s], split)
            anys[s] = lim.gmax(conds, doms[s], upper=cap)
            ups[s] = anys[s] if above is None else lim.gmax(conds, doms[s], upper=cap, above=above)
        if any(v is None for v in anys.values()):
            continue
        gains = [ups[s] - anys[s] for s in MAIN if ups[s] is not None]
        if gains:
            total = sum(anys.values()) + max(gains)
            best = total if best is None else max(best, total)
    return best or 0


def worst_sum(keys, dom_of, bigs, T_of):
    """The largest sum of limit_s of the keys (5-2; 9-1's runs not yet submitted): A's limit does not depend on
    S_A; dom_of(level, seed, shift) is a seed's S_A, a range or one value."""
    total = 0
    for level in LEVELS:
        lk = [k for k in keys if k[1] == level]
        if not lk:
            continue
        lim = Limits(T_of[level])
        total += sum(lim.adapt(k[3]) for k in lk if k[0] == "adapt")
        by_seed = {}
        for cond, _, seed, k in lk:
            if cond != "adapt":
                by_seed.setdefault((seed, k), set()).add(cond)
        conds_of = {s: by_seed.pop((s, 0), set()) for s in MAIN}
        total += main_max(lim, conds_of, {s: dom_of(level, s, 0) for s in MAIN}, bigs.get(level))
        for (seed, k), conds in by_seed.items():
            total += lim.gmax(tuple(sorted(conds)), dom_of(level, seed, k), shift=k) or 0
    return total


def key_worst(key, dom, big, T):
    """One planned run's largest limit_s over its S_A (big4 S <= 4,450, big2 S <= 9,025, x1 S <= 18,050)."""
    cond, level, seed, k = key
    lim = Limits(T)
    if cond == "adapt":
        return lim.adapt(k)
    if cond == "big":
        if big in ("big4", "big2"):
            return lim.gmax((big,), dom) or 0
        if big == "none":
            return 0
        vals = [lim.gmax(("big4",), dom, upper=BIG4_MAX), lim.gmax(("big2",), dom, upper=BIG2_MAX)]
        return max([v for v in vals if v is not None], default=0)
    if cond == "x1":
        return lim.gmax(("x1",), dom, upper=X1_KMAX) or 0
    return lim.gmax((cond,), dom, shift=k) or 0


# ----------------------------------------------------------------------------- the files of R/inputs

class Ctx:
    def __init__(self, a, inputs=True, stage=True):
        self.root = Path(os.path.abspath(a.root))
        self.dir = self.root / "inputs"
        self.ledger_dir = Path(os.path.abspath(a.ledger_dir))
        self.data = getattr(a, "data", None)
        self.inputs = self.stage = None
        if inputs:
            self.inputs, self.inputs_sha = load_inputs(self.dir / "figc_inputs.json")
            self.T = {lv: self.inputs["levels"][lv]["tokens"] for lv in LEVELS}
        if stage:
            self.stage, self.stage_sha = load_stage(self.dir / "figc_stage.json")

    @property
    def submissions(self):
        return self.dir / "figc_submissions.jsonl"


def load_inputs(path):
    if not path.exists():
        raise Refuse(f"{path} is not there (inputs writes it)")
    d = read_json(path, "figc_inputs.json")
    ok = isinstance(d, dict) and d.get("schema") == INPUTS_SCHEMA and isinstance(d.get("levels"), dict)
    if ok:
        for lv in LEVELS:
            e = d["levels"].get(lv)
            ok = ok and isinstance(e, dict) and _is_int(e.get("tokens")) and isinstance(e.get("mult"), str) and \
                isinstance(e.get("plan_path"), str) and e.get("plan_key") == F.ADAPT_PLAN_KEY
    if not ok or not UTC_FORM.fullmatch(str(d.get("made_utc"))):
        raise Refuse(f"{path} is not a {INPUTS_SCHEMA} file")
    return d, sha256_file(path)


def load_stage(path):
    if not path.exists():
        raise Refuse(f"{path} is not there (stage writes it)")
    d = read_json(path, "figc_stage.json")
    ok = isinstance(d, dict) and d.get("schema") == STAGE_SCHEMA and \
        d.get("stage") in STAGES + ("a_first",) and _is_int(d.get("reservation_s")) and \
        isinstance(d.get("B0"), str) and NUMBER.fullmatch(d["B0"]) is not None and \
        isinstance(d.get("plan2_su"), str) and NUMBER.fullmatch(d["plan2_su"]) is not None
    if not ok or not UTC_FORM.fullmatch(str(d.get("made_utc"))):
        raise Refuse(f"{path} is not a {STAGE_SCHEMA} file")
    return d, sha256_file(path)


# ----------------------------------------------------------------------------- 6: the state of the planned runs

class State:
    """What 6-1 reads: the attempts of each planned run (job file, record rows, ledger, squeue), the records of
    R/inputs and the holds."""

    def __init__(self, ctx, with_sacct=False):
        self.ctx = ctx
        self.T = ctx.T
        self.ks = shift_ks(ctx.inputs, ctx.data)
        self.keys = sorted(stage_plan(ctx.stage["stage"], self.ks), key=order_of)
        self.planned = set(self.keys)
        d = ctx.dir
        self.rows = read_rows(ctx.submissions, SUBMISSION_SCHEMA)
        for r in self.rows:
            if r.get("kind") not in KINDS:
                raise Refuse(f"{ctx.submissions}: a row of kind {r.get('kind')!r}")
        self.not_run = {}
        for r in read_rows(d / "figc_not_run.jsonl", NOT_RUN_SCHEMA):
            key = (r["cond"], r["level"], r["seed"], r["shift"])
            if key in self.not_run:
                raise Stop(f"figc_not_run.jsonl has two rows of {unit_of(key)}")
            self.not_run[key] = r
        self.removed = read_rows(d / "figc_removed.jsonl", REMOVED_SCHEMA)
        self.holds = {}
        for r in read_rows(d / "figc_holds.jsonl", HOLD_SCHEMA):
            if r["run_id"] in self.holds:
                raise Refuse(f"figc_holds.jsonl has two rows of {r['run_id']}")
            self.holds[r["run_id"]] = r
        self.big = {}
        for lv in LEVELS:
            p = d / f"figc_big_mu{lv}.json"
            if p.exists():
                obj = read_json(p, "big file")
                if not isinstance(obj, dict) or obj.get("schema") != BIG_SCHEMA or \
                        obj.get("result") not in ("big4", "big2", "none"):
                    raise Refuse(f"{p} is not a {BIG_SCHEMA} file")
                self.big[lv] = (obj, sha256_file(p))
        self.queue = squeue()
        self.sacct = sacct_since(ctx.stage["made_utc"]) if with_sacct else None
        self._attempts()
        self.held = self._held()

    def _attempts(self):
        by_unit, cancelled, no_ledger = {}, {}, {}
        for r in self.rows:
            if r["kind"] in ("submitted", "recovered"):
                if r["unit"] in by_unit:
                    raise Refuse(f"two submitted or recovered rows of {r['unit']}")
                by_unit[r["unit"]] = r
            elif r["kind"] == "cancelled":
                cancelled[r["job_id"]] = r
            elif r["kind"] == "no_ledger":
                no_ledger[r["job_id"]] = r
        self.by_unit = by_unit
        self.att = {}
        seen = set()
        for p in sorted((self.ctx.root / "jobs").glob("*.json")):
            d = read_json(p, "job file")
            if not isinstance(d, dict) or d.get("schema") != L.JOB_SCHEMA or d.get("unit") != p.stem or \
                    not isinstance(d.get("run"), dict) or not _is_int(d.get("rerun")):
                raise Refuse(f"{p} is not a job file of its unit")
            key = key_of_run(d["run"])
            if key not in self.planned:
                raise Refuse(f"{p} is the job file of a run outside the stage's plan")
            row = by_unit.get(d["unit"])
            if row is None:
                raise Refuse(f"{p} has no submitted or recovered row (record-recover if Slurm has its job, else "
                             "record-orphan)")
            if row.get("job_file") != str(p):
                raise Refuse(f"the row of {d['unit']} names {row.get('job_file')}, not {p}")
            jid = row["job_id"]
            seen.add(d["unit"])
            ledger_path = self.ctx.ledger_dir / f"{L.names(d['run'], d['rerun'], jid)['run_id']}.json"
            led = read_json(ledger_path, "ledger") if ledger_path.exists() else None
            if led is not None and not isinstance(led, dict):
                raise Refuse(f"{ledger_path} is not a ledger")
            self.att.setdefault(key, []).append(dict(
                path=str(p), data=d, run=d["run"], rerun=d["rerun"], unit=d["unit"], row=row, job_id=jid,
                run_id=L.names(d["run"], d["rerun"], jid)["run_id"], ledger=led, cancelled=cancelled.get(jid),
                no_ledger=no_ledger.get(jid), queue=self.queue.get(jid)))
        missing = sorted(set(by_unit) - seen)
        if missing:
            raise Refuse(f"submitted or recovered rows without their job file in jobs/: {', '.join(missing)}")
        for key, atts in self.att.items():
            atts.sort(key=lambda a: a["rerun"])
            if [a["rerun"] for a in atts] != list(range(len(atts))):
                raise Refuse(f"the reruns of {unit_of(key)} are {[a['rerun'] for a in atts]}, not 0, 1, 2, ...")
            for prev, a in zip(atts, atts[1:]):
                if a["data"].get("retry_of") != prev["run_id"]:
                    raise Refuse(f"{a['unit']}: retry_of is not {prev['run_id']}")

    def _held(self):
        """10-3: a cond whose run's latest attempt diverged or failed by one of the four reasons, not released."""
        held = {}
        for key, atts in self.att.items():
            a = atts[-1]
            led = a["ledger"]
            if not led:
                continue
            why = "diverged" if led.get("status") == "diverged" else \
                led.get("failure_reason") if led.get("failure_reason") in HOLD_REASONS else None
            if why and a["run_id"] not in self.holds:
                held.setdefault(key[0], []).append((a["run_id"], why))
        return held

    # -- one run

    def finished_attempt(self, a):
        led = a["ledger"]
        if not led or SL.is_invalid(led):
            return False
        if led.get("status") == "complete":
            return True
        rel = self.holds.get(a["run_id"])
        return led.get("status") == "diverged" and rel is not None and rel["finding"] == "genuine_divergence"

    @staticmethod
    def infra(atts):
        """10-2: the attempts marked infrastructure (ledger or no_ledger row) and not invalid."""
        out = []
        for a in atts:
            led = a["ledger"]
            if led is not None:
                if led.get("failure_class") == "infrastructure" and not SL.is_invalid(led):
                    out.append(a)
            elif a["no_ledger"] is not None and a["no_ledger"]["failure_class"] == "infrastructure":
                out.append(a)
        return out

    def a_complete(self, level, seed, k):
        """A's latest attempt if it is complete and not invalid."""
        atts = self.att.get(("adapt", level, seed, k), [])
        if atts and atts[-1]["ledger"] and atts[-1]["ledger"].get("status") == "complete" and \
                not SL.is_invalid(atts[-1]["ledger"]):
            return atts[-1]
        return None

    def classify(self, key):
        """6-2: (class, reason) of a planned run."""
        if key in self.not_run:
            return "not_run", None
        atts = self.att.get(key, [])
        if atts and self.finished_attempt(atts[-1]):
            return "finished", None
        if len(self.infra(atts)) >= 2:
            return "failed_final", None
        if not atts:
            return "waiting", self.new_wait(key) or "not_submitted"
        a = atts[-1]
        if a["queue"] is not None:
            return "waiting", "running" if a["queue"]["state"] == "RUNNING" else "queued"
        led = a["ledger"]
        if led is None:
            if a["no_ledger"] is None and a["cancelled"] is None:
                return "waiting", "no_ledger"
        elif not SL.is_invalid(led):
            st = led.get("status")
            if st == "running":  # the job is gone: run-finish --lost of spec 16-3, or a cancel
                return "waiting", "cancelled" if a["cancelled"] else "running"
            if st == "diverged":
                return "waiting", "diverged_unreleased" if a["run_id"] not in self.holds else "needs_mark"
            if st in ("failed", "stopped_cap") and led.get("failure_class") is None:
                return "waiting", "needs_mark"
            if st not in ("failed", "stopped_cap"):
                raise Refuse(f"{a['run_id']}: ledger status {st!r}")
        return "waiting", "hold" if key[0] in self.held else "rerun_ready"

    def new_wait(self, key):
        """Why a run with no attempt may not go yet (7), or None."""
        cond, level, seed, k = key
        reason = None
        if cond != "adapt":
            akey = ("adapt", level, seed, k)
            a_cls, _ = self.classify(akey)
            a = self.a_complete(level, seed, k)
            if a_cls == "failed_final" or (a_cls == "finished" and a is None):
                reason = "settle"  # a_failed_twice, a_diverged
            elif a is None:
                reason = "waiting_a"
            elif cond == "x1" and a["ledger"]["steps_done"] > X1_KMAX:
                reason = "settle"  # x1_over_kmax
            elif cond == "big":
                big = self.big.get(level)
                reason = "waiting_big" if big is None else "settle" if big[0]["result"] == "none" else None
        if reason is None and cond in self.held:
            reason = "hold"
        return reason

    def retry_reason(self, a):
        """10-2: (b) invalid and (c) cancelled without a ledger are our_setting; (a) the ledger's failure_class;
        (d) the no_ledger row's."""
        led = a["ledger"]
        if led is not None:
            return "our_setting" if SL.is_invalid(led) else led["failure_class"]
        if a["no_ledger"] is not None:
            return a["no_ledger"]["failure_class"]
        return "our_setting"

    def dom(self, level, seed, k):
        """A seed's S_A for 9-1: the ledger's when A is complete, else the range of 5-2."""
        a = self.a_complete(level, seed, k)
        if a is not None:
            S = a["ledger"]["steps_done"]
            return (S, S)
        lim = Limits(self.T[level])
        return (lim.lo, lim.hi)

    def big_results(self):
        return {lv: obj["result"] for lv, (obj, _) in self.big.items()}

    # -- what may go, what settle may write

    def job_list(self):
        """7: [(kind, key)] of the new runs and the reruns that may go now, in E1's order."""
        out = []
        for key in self.keys:
            cls, reason = self.classify(key)
            if cls == "waiting" and reason in ("not_submitted", "rerun_ready"):
                out.append(("new" if reason == "not_submitted" else "rerun", key))
        return out

    def big_decision(self, level):
        """6-3: the decision of big once the main seeds' A are each complete, diverged (released as genuine) or
        failed_final; None before."""
        seeds = {}
        for s in MAIN:
            akey = ("adapt", level, s, 0)
            cls, _ = self.classify(akey)
            a = self.a_complete(level, s, 0)
            atts = self.att.get(akey, [])
            if a is not None:
                seeds[str(s)] = dict(state="complete", run_id=a["run_id"], S_A=a["ledger"]["steps_done"])
            elif cls == "finished":
                seeds[str(s)] = dict(state="diverged", run_id=atts[-1]["run_id"], S_A=None)
            elif cls == "failed_final":
                seeds[str(s)] = dict(state="failed_final", run_id=atts[-1]["run_id"], S_A=None)
            else:
                return None
        done = [v["S_A"] for v in seeds.values() if v["state"] == "complete"]
        M2 = max(done) if done else None
        result = "none" if M2 is None or M2 > BIG2_MAX else "big4" if M2 <= BIG4_MAX else "big2"
        return dict(schema=BIG_SCHEMA, level=level, seeds=seeds, M2=M2, result=result, made_utc=utc_text())

    def settle_items(self):
        """6-6: the big decisions (level -> (object, text, sha)) and the not_run rows that may be written now."""
        decide = {}
        for lv in LEVELS:
            if lv not in self.big and any(k[0] == "big" and k[1] == lv for k in self.keys):
                d = self.big_decision(lv)
                if d is not None:
                    text = text_of(d)
                    decide[lv] = (d, text, sha256_bytes(text.encode("utf-8")))
        rows = []
        for key in self.keys:
            cond, lv, seed, k = key
            if key in self.not_run or cond == "adapt":
                continue
            cls, _ = self.classify(key)
            atts = self.att.get(key, [])
            why = None
            if cls == "failed_final":
                why = ("partner_failed_twice", dict(run_ids=[a["run_id"] for a in self.infra(atts)]))
            elif cls == "waiting" and not atts:
                akey = ("adapt", lv, seed, k)
                a_cls, _ = self.classify(akey)
                a_atts = self.att.get(akey, [])
                a = self.a_complete(lv, seed, k)
                if a_cls == "failed_final":
                    why = ("a_failed_twice", dict(run_ids=[x["run_id"] for x in self.infra(a_atts)]))
                elif a_cls == "finished" and a is None:
                    rid = a_atts[-1]["run_id"]
                    why = ("a_diverged", dict(a_run_id=rid, release_made_utc=self.holds[rid]["made_utc"]))
                elif a is not None and cond == "x1" and a["ledger"]["steps_done"] > X1_KMAX:
                    why = ("x1_over_kmax", dict(a_run_id=a["run_id"], S_A=a["ledger"]["steps_done"]))
                elif a is not None and cond == "big":
                    big = self.big[lv] if lv in self.big else (decide[lv][0], decide[lv][2]) if lv in decide \
                        else None
                    if big is not None and big[0]["result"] == "none":
                        why = ("big_none", dict(big_file_sha256=big[1]))
            if why:
                rows.append(dict(schema=NOT_RUN_SCHEMA, made_utc=utc_text(), cond=cond, level=lv, seed=seed, shift=k,
                                 unit=unit_of(key), reason=why[0], evidence=why[1]))
        return decide, rows


# ----------------------------------------------------------------------------- 8: the job file

def a_source(st, level, seed, k):
    """8-1: A's S_A: the one complete attempt that is not invalid, its steps_done the rows of its s3_steps.jsonl,
    its tokens today's T."""
    atts = st.att.get(("adapt", level, seed, k), [])
    comp = [a for a in atts if a["ledger"] and a["ledger"].get("status") == "complete" and
            not SL.is_invalid(a["ledger"])]
    if len(comp) != 1:
        raise Stop(f"A of mu{level} s{seed} has {len(comp)} complete attempts that are not invalid, not 1; ask")
    a = comp[0]
    led = a["ledger"]
    S_A = led.get("steps_done")
    if not _is_int(S_A) or S_A < 1:
        raise Stop(f"{a['run_id']}: steps_done is {S_A!r}")
    if led.get("tokens") != st.T[level]:
        raise Stop(f"{a['run_id']}: its tokens are not T of figc_inputs.json")
    path = Path(led["job_dir"]) / "run" / "sweep" / S3.STEPS_FILE
    try:
        raw = path.read_bytes()
    except OSError:
        raise Stop(f"{path} cannot be read") from None
    try:
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    except ValueError:
        raise Stop(f"{path} is not JSON lines") from None
    if len(rows) != S_A:
        raise Stop(f"{path} has {len(rows)} rows, steps_done of {a['run_id']} is {S_A}")
    return dict(run_id=a["run_id"], S_A=S_A, rows=rows, sha=sha256_bytes(raw))


def t0_text(m):
    return f"{m // 10**6}.{m % 10**6:06d}"


def simple_steps(m, T):
    """8-3's c(m): the steps the copy's simple rule takes to read T with t0 = t0_text(m) (B from 131,072, at each
    boundary S3.simple_next's doublings, B_actual = min(B, T - read)); after the last tau the rest is counted at
    once."""
    taus = S3.simple_schedule(t0_text(m), T)
    B, done, read, n = S3.B_MIN, (0, False), 0, 0
    while read < T:
        if done[0] == len(taus):
            return n - (-(T - read) // B)
        k, done = S3.simple_next(read, T, done, taus)
        B *= 2 ** k
        read += min(B, T - read)
        n += 1
    return n


def first_at_least(target, T, lo=0, hi=999_999):
    """The smallest m in lo..hi with c(m) >= target, or None."""
    if simple_steps(hi, T) < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if simple_steps(mid, T) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def solve_t0(T, S_A):
    """8-3: (t0 text, c*): c* the step count nearest S_A (the fewer on a tie; c(999,999) if every c is below), t0 the
    smallest m giving c*; checked: c(m) = c* and c(m - 1) < c*."""
    m1 = first_at_least(S_A, T)
    if m1 is None:
        c_star = simple_steps(999_999, T)
    else:
        up = simple_steps(m1, T)
        down = simple_steps(m1 - 1, T) if m1 > 0 else None
        c_star = down if down is not None and S_A - down <= up - S_A else up
    m = first_at_least(c_star, T)
    if simple_steps(m, T) != c_star or (m > 0 and simple_steps(m - 1, T) >= c_star):
        raise Stop("t0: c(m) decreases in m somewhere; the binary search does not hold")
    return t0_text(m), c_star


def build_job(st, item, head, list_id, fix_note, plan_dir=None):
    """8: the job file's object of a run that may go (kind new or rerun), with what the screen shows; nothing written.
    plan_dir: where ramp's plan file goes (R/plans, or DRY_RUN's temporary folder)."""
    kind, key = item
    cond, lv, seed, k = key
    ctx = st.ctx
    T, inp = st.T[lv], ctx.inputs["levels"][lv]
    atts = st.att.get(key, [])
    prev = atts[-1] if atts else None
    rerun = len(atts)
    real = st.big[lv][0]["result"] if cond == "big" else cond
    sub = dict(commit=head, made_utc=utc_text(), submit_tool_sha256=tool_sha256(), inputs_sha256=ctx.inputs_sha,
               stage_sha256=ctx.stage_sha, budget=None, list_id=list_id)
    run = dict(schema=F.RUN_SCHEMA, purpose="production", run_id=None, cond=real, level=lv, mult=inp["mult"],
               seed=seed, tokens=T, steps=None, batch_tokens=None, plan_path=None, plan_key=None, replay_points=None,
               start_shard=0, run_dir=None, check=None)
    plan_file, show = None, {}
    if k:
        info = st.ks[lv][seed]
        check_start_shard(T, k, ctx.data)
        sub.update(shift_j=info["j"], n_T=info["n_T"], k=k)
        show["k"] = k
    if cond == "adapt":
        run.update(plan_path=inp["plan_path"], plan_key=inp["plan_key"], start_shard=k)
    else:
        src = a_source(st, lv, seed, k)
        S_A = src["S_A"]
        run["steps"] = S_A
        sub.update(a_run_id=src["run_id"], a_s3_steps_sha256=src["sha"], S_A=S_A)
        show["S_A"] = S_A
        if real in F.STAGE2_BATCH:
            run["batch_tokens"] = F.STAGE2_BATCH[real]
        if real in ("bbar", "replay"):
            run["start_shard"] = k
            v = F.bbar_values(T, S_A)
            sub.update(b_lo=v["b_lo"], b_hi=v["b_hi"], n_hi=v["n_hi"], bbar_int=v["bbar_int"])
            show["bbar_int"] = v["bbar_int"]
        if real == "replay":
            try:
                points = F.replay_points(src["rows"])
                F.replay_check(points, T, S_A)
            except (ValueError, KeyError, TypeError) as e:
                raise Stop(f"the replay points of {src['run_id']}: {e}") from None
            run["replay_points"] = points
        if real == "ramp":
            path = Path(plan_dir or ctx.root / "plans") / f"ramp_mu{lv}_s{seed}.json"
            real_path = ctx.root / "plans" / f"ramp_mu{lv}_s{seed}.json"
            if prev is None:
                t0, c_star = solve_t0(T, S_A)
                plan_file = (path, {"t0": t0})
            else:  # 8-3: the same file, not solved again
                t0, c_star = prev["data"]["submission"]["t0"], prev["data"]["submission"]["c_star"]
                if read_json(real_path, "ramp plan") != {"t0": t0}:
                    raise Stop(f"{real_path} does not hold t0 {t0} of {prev['run_id']}")
                path = real_path
            run.update(plan_path=str(path), plan_key="t0")
            sub.update(t0=t0, c_star=c_star, c_star_minus_S_A=c_star - S_A)
            show["t0"] = t0
        if cond == "big":
            obj, sha = st.big[lv]
            sub.update(big_file_sha256=sha, big_result=obj["result"], big_m2=obj["M2"])
    retry_of = retry_reason = None
    notes = []
    if prev is not None:
        want = dict(prev["run"])
        got = dict(run)
        if cond == "ramp" and plan_dir is not None:  # DRY_RUN's plan file is in its temporary folder
            got["plan_path"] = want["plan_path"]
        if got != want:
            bad = sorted(f for f in set(want) | set(got) if want.get(f) != got.get(f))
            raise Stop(f"the rerun of {prev['unit']}: its run differs from the attempt before in {', '.join(bad)}")
        retry_of, retry_reason = prev["run_id"], st.retry_reason(prev)
        if retry_reason == "our_setting":
            sub.update(fix_note=fix_note, fix_commit=head)
            if prev["data"]["submission"].get("commit") == head:
                notes.append(f"the attempt before ran the same commit {head}")
    N, partner = L.short_check_rule(run)
    t = L.times(run, N)
    if prev is not None and prev["data"]["time"] != t:
        notes.append(f"time differs from the attempt before: before {prev['data']['time']}, now {t}")
    nm = L.names(run, rerun)
    job = dict(schema=L.JOB_SCHEMA, unit=nm["unit"], rerun=rerun, retry_of=retry_of, retry_reason=retry_reason,
               run=run, short_check=dict(steps=N, partner=partner), time=t, submission=sub)
    show["batch"] = L.batch_of(run)
    return dict(key=key, kind=kind, job=job, unit=nm["unit"], job_name=nm["job_name"], limit_s=t["limit_s"],
                plan_file=plan_file, show=show, notes=notes, retry_reason=retry_reason)


def job_line(i, spec):
    j, sh = spec["job"], spec["show"]
    cond, lv, seed, k = spec["key"]
    parts = [f"job {i}: {spec['unit']} job_name {spec['job_name']} cond {j['run']['cond']} mu {lv} seed {seed} "
             f"shift {k}"]
    if j["rerun"]:
        parts.append(f"rerun {j['rerun']} retry_reason {j['retry_reason']} retry_of {j['retry_of']}")
    parts.append(" ".join(f"{name} {sh[name]}" for name in ("batch", "S_A", "bbar_int", "t0", "k") if name in sh))
    parts.append(f"--time {hms(spec['limit_s'])} gpu_h {su(spec['limit_s'])}")
    return " ".join(parts)


# ----------------------------------------------------------------------------- 9: the budget

def budget(st, this):
    """9-1's two checks with the jobs `this` [(key, limit_s)] going now; st holds a fresh squeue and sacct."""
    in_q = set(st.queue)
    done = [r for r in st.sacct if r["job_id"] not in in_q]  # E5: a job in squeue counts by its TimeLimit
    figc = L.JOB_PREFIX
    used_all = sum(r["elapsed_s"] * r["gpus"] for r in done)
    used_figc = sum(r["elapsed_s"] * r["gpus"] for r in done if r["name"].startswith(figc))
    run_all = sum(r["limit_s"] * r["gpus"] for r in st.queue.values())
    run_figc = sum(r["limit_s"] * r["gpus"] for r in st.queue.values() if r["name"].startswith(figc))
    this_s = sum(s for _, s in this)
    this_keys = {k for k, _ in this}
    bigs = st.big_results()
    unsub = [k for k in st.keys if not st.att.get(k) and k not in st.not_run and k not in this_keys]
    unsub_s = worst_sum(unsub, st.dom, bigs, st.T)
    open_limits = []
    for key in st.keys:  # E11: the largest upper bound of a planned run not yet done
        cls, _ = st.classify(key)
        if cls in ("finished", "not_run", "failed_final"):
            continue
        if key in this_keys:
            open_limits.append(dict(this)[key])
        elif st.att.get(key):
            open_limits.append(st.att[key][-1]["data"]["time"]["limit_s"])
        else:
            open_limits.append(key_worst(key, st.dom(key[1], key[2], key[3]), bigs.get(key[1]), st.T[key[1]]))
    rerun_s = max(open_limits, default=0)
    R = st.ctx.stage["reservation_s"]
    B0 = Fraction(st.ctx.stage["B0"])
    plan2 = Fraction(st.ctx.stage["plan2_su"])
    t1 = used_figc + run_figc + this_s
    t2 = Fraction(used_all + run_all + this_s + unsub_s + rerun_s, 3600) + RESERVE_SU + plan2
    return dict(
        check1=dict(used_figc_s=used_figc, running_figc_s=run_figc, this_s=this_s, total_s=t1, R_s=R, ok=t1 <= R),
        check2=dict(used_all_s=used_all, running_all_s=run_all, this_s=this_s, unsubmitted_s=unsub_s,
                    rerun_s=rerun_s, reserve_su=RESERVE_SU, plan2_su=st.ctx.stage["plan2_su"],
                    total_su=f"{float(t2):.6f}", B0=st.ctx.stage["B0"], ok=t2 <= B0))


def budget_lines(b):
    c1, c2 = b["check1"], b["check2"]
    return [f"check 1 (R): used {su(c1['used_figc_s'])} + running/pending {su(c1['running_figc_s'])} + this "
            f"{su(c1['this_s'])} = {su(c1['total_s'])} <= R {su(c1['R_s'])}: {'pass' if c1['ok'] else 'FAIL'}",
            f"check 2 (B0): used {su(c2['used_all_s'])} + running/pending {su(c2['running_all_s'])} + this "
            f"{su(c2['this_s'])} + not submitted {su(c2['unsubmitted_s'])} + rerun {su(c2['rerun_s'])} + reserve "
            f"{c2['reserve_su']} + plan 2 {c2['plan2_su']} = {float(c2['total_su']):.2f} <= B0 {c2['B0']}: "
            f"{'pass' if c2['ok'] else 'FAIL'}"]


# ----------------------------------------------------------------------------- 4: inputs

def t_rule(state, ln):
    """4-2: T = 13,107,200 ceil(exp(ln_T_star) / 13,107,200 - 1e-9) when identified, at most T_MAX; else the default."""
    if state == "identified" and ln is not None:
        if isinstance(ln, bool) or not isinstance(ln, (int, float)) or not math.isfinite(ln):
            raise Refuse("ln_T_star is not a number")
        try:
            x = math.exp(ln)
        except OverflowError:
            return F.T_MAX, "cap"
        T = F.T_UNIT * math.ceil(x / F.T_UNIT - 1e-9)
        if T > F.T_MAX:
            return F.T_MAX, "cap"
        if T < F.T_UNIT:
            raise Refuse("T from ln_T_star is below 13,107,200")
        return T, "identified"
    return T_DEFAULT, "default"


def cmd_inputs(a):
    ctx = Ctx(a, inputs=False, stage=False)
    out = ctx.dir / "figc_inputs.json"
    if out.exists():
        raise Refuse(f"{out} exists; inputs writes it once")
    summ = ctx.dir / "s3_out_summary.json"
    try:
        canon = Path(a.canon).read_text().splitlines()
    except OSError:
        raise Refuse(f"--canon {a.canon} cannot be read") from None
    want = [w[0] for w in (line.split() for line in canon) if len(w) == 2 and w[1] == CANON_NAME]
    if len(want) != 1:
        raise Refuse(f"--canon has {len(want)} lines of {CANON_NAME}, not 1")
    got = sha256_file(summ)
    if got != want[0]:
        raise Refuse(f"{summ}: its SHA-256 {got} is not the record's {want[0]}")
    say(f"s3_out_summary.json sha256 {got} = the record's {CANON_NAME} ({a.canon})")
    d = read_json(summ, "s3_out_summary.json")
    levels = {}
    for lv in LEVELS:
        try:
            cfg = d["configs"][f"adapt_up_mu{lv}"]
            state, ln = cfg["state"], cfg["ln_T_star"]
        except (KeyError, TypeError):
            raise Refuse(f"s3_out_summary.json has no configs.adapt_up_mu{lv}.state and ln_T_star") from None
        T, rule = t_rule(state, ln)
        levels[lv] = dict(tokens=T, tokens_rule=rule)
    try:
        runs = [r for r in MS3.load_runs(ctx.ledger_dir) if r.get("role_name") == "adapt_up" and not SL.is_invalid(r)]
    except (MS3.LedgerError, ValueError, OSError) as e:
        raise Refuse(f"stage 3's ledgers cannot be read ({type(e).__name__})") from None
    compared, excluded, problems = [], [], []
    for lv in LEVELS:
        rs = [r for r in runs if r.get("level") == lv]
        if not rs:
            raise Stop(f"no adapt_up run of stage 3 at level {lv} without the invalid mark")
        counted, calib = [], []
        for r in rs:
            cal = r.get("calibration_run")
            if cal is None:
                counted.append(r)
            elif isinstance(cal, dict) and isinstance(cal.get("path"), str) and isinstance(cal.get("sha256"), str):
                calib.append(r)
            else:
                raise Stop(f"level {lv}: an adapt_up run has a calibration_run that is neither null nor a dict with "
                           "path and sha256")
        if not counted:
            raise Stop(f"level {lv}: every adapt_up run is a calibration run; no run is counted")
        keys = {(r.get("plan_key"), r.get("lr_mult")) for r in counted}
        if len(keys) != 1:
            raise Stop(f"level {lv}: the counted adapt_up runs differ in plan_key or lr_mult")
        plan_key, mult = keys.pop()
        if plan_key != F.ADAPT_PLAN_KEY or mult != MS3.MULT_OF[lv]:
            raise Stop(f"level {lv}: plan_key or lr_mult is not {F.ADAPT_PLAN_KEY} and {MS3.MULT_OF[lv]}")
        for r in counted:
            if not _is_int(r.get("plan_version")):
                raise Stop(f"level {lv}: a counted adapt_up run has a plan_version that is not an integer")
            if not isinstance(r.get("plan_path"), str) or not os.path.isabs(r["plan_path"]):
                raise Stop(f"level {lv}: a counted adapt_up run has a plan_path that is not an absolute path")
        version = max(r["plan_version"] for r in counted)
        a_paths = {r["plan_path"] for r in counted if r["plan_version"] == version}
        if len(a_paths) != 1:
            raise Stop(f"level {lv}: the counted runs of plan version {version} differ in plan_path")
        a_path = a_paths.pop()
        for r in calib:
            if not _is_int(r.get("plan_version")) or r["plan_version"] >= version:
                raise Stop(f"level {lv}: a calibration run's plan_version is not an integer below A's version "
                           f"{version}")
        # 4: each plan file of a counted run once; the calibration runs' files and s3_plan_ref.json are not opened.
        # The SHA-256 and the value stay in memory for the comparisons only.
        sha_of, value_of = {}, {}
        for path in sorted({r["plan_path"] for r in counted}):
            try:
                with open(path, "rb") as f:
                    raw = f.read()
                plan = json.loads(raw)
            except (OSError, ValueError):
                raise Stop(f"level {lv}: a plan file of a counted run cannot be read as JSON") from None
            if not isinstance(plan, dict) or plan_key not in plan:
                raise Stop(f"level {lv}: a plan file of a counted run has no key {plan_key}")
            if not isinstance(plan[plan_key], str):
                raise Stop(f"level {lv}: the value of {plan_key} in a plan file of a counted run is not a string")
            sha_of[path], value_of[path] = sha256_bytes(raw), plan[plan_key]
        same = 0
        for r in counted:
            try:
                with open(Path(r["sweep_out"]) / S3.PLAN_REF_FILE) as f:
                    ref = json.load(f)
            except (OSError, ValueError, KeyError, TypeError):
                ref = None
            if isinstance(ref, dict) and ref.get("plan_sha256") == sha_of[r["plan_path"]] and \
                    ref.get("plan_path") == r["plan_path"] and ref.get("plan_key") == plan_key:
                same += 1
        # the exact string: "0.5" and "0.50" differ
        values = "same" if len({value_of[r["plan_path"]] for r in counted}) == 1 else "differ"
        say(f"level {lv}: adapt_up runs {len(rs)}, calibration runs left out {len(calib)}, runs counted "
            f"{len(counted)}; the plan file and s3_plan_ref.json of the counted runs: {same} same, "
            f"{len(counted) - same} differ; plan files opened {len(sha_of)}; plan values {values}; A's version "
            f"{version}")
        if same != len(counted):
            problems.append(f"level {lv}: a counted run's plan file is not the one its s3_plan_ref.json records")
        if values != "same":
            problems.append(f"level {lv}: the counted runs' {plan_key} values differ")
        levels[lv].update(mult=mult, plan_path=a_path, plan_key=plan_key, plan_version=version,
                          n_runs_compared=len(counted), n_calibration_runs_excluded=len(calib),
                          n_plan_files=len(sha_of))
        compared += sorted(r["run_id"] for r in counted)
        excluded += [r["run_id"] for r in calib]
    if problems:
        raise Stop("; ".join(problems) + "; ask")
    for lv in LEVELS:
        e = levels[lv]
        say(f"level {lv}: T {e['tokens']} ({e['tokens_rule']}) mult {e['mult']} plan_path {e['plan_path']} plan_key "
            f"{e['plan_key']} A's version {e['plan_version']} runs counted {e['n_runs_compared']} calibration runs "
            f"left out {e['n_calibration_runs_excluded']}: pass")
    obj = dict(schema=INPUTS_SCHEMA, made_utc=utc_text(), tool_commit=head_commit(), tool_sha256=tool_sha256(),
               levels=levels, s3_out_summary_sha256=got, canon_file=str(a.canon), canon_sha256=sha256_file(a.canon),
               runs_compared=compared, calibration_runs_excluded=sorted(excluded))
    if not confirm(f"write {out}"):
        return 1
    write_text_new(out, text_of(obj))
    say(f"wrote {out} sha256 {sha256_file(out)}")
    return 0


# ----------------------------------------------------------------------------- 5: stage

def mybalance_su(path):
    """1, spec 11-4c 7-7: the one line whose first word is the account: 6 words, the second AI, the third to sixth
    numbers; its SU Balance (the sixth)."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        raise Refuse(f"--mybalance-file {path} cannot be read") from None
    rows = [line.split() for line in lines if line.split()[:1] == [ACCOUNT]]
    if len(rows) != 1:
        raise Refuse(f"{path} has {len(rows)} lines of {ACCOUNT}, not 1")
    w = rows[0]
    if len(w) != 6 or w[1] != "AI" or not all(NUMBER.fullmatch(x) for x in w[2:]):
        raise Refuse(f"{path}: the line of {ACCOUNT} is not '{ACCOUNT} AI <4 numbers>'")
    return w[5]


def stage_rerun(keys, T_of):
    """5-2: the largest limit_s of one job among the stage's runs over the ranges allowed."""
    return max(key_worst(k, (Limits(T_of[k[1]]).lo, Limits(T_of[k[1]]).hi), None, T_of[k[1]]) for k in keys)


def cmd_stage(a):
    ctx = Ctx(a, inputs=True, stage=False)
    out = ctx.dir / "figc_stage.json"
    if out.exists():
        raise Refuse(f"{out} exists; stage is decided once")
    if not NUMBER.fullmatch(a.balance) or not NUMBER.fullmatch(a.plan2_su):
        raise Refuse("--balance and --plan2-su must be numbers")
    queue = squeue()
    sac = sacct_since(ctx.inputs["made_utc"])
    figc = sorted({r["job_id"] for r in queue.values() if r["name"].startswith(L.JOB_PREFIX)} |
                  {r["job_id"] for r in sac if r["name"].startswith(L.JOB_PREFIX)})
    if figc:
        raise Refuse(f"Figure C jobs exist already ({', '.join(figc)}); stage is decided before the first one")
    bal = mybalance_su(a.mybalance_file)
    X = Fraction(a.balance)
    if Fraction(bal) != X:
        raise Refuse(f"--balance {a.balance} is not the SU Balance {bal} of {a.mybalance_file}")
    plan2 = Fraction(a.plan2_su)
    ks = shift_ks(ctx.inputs, a.data)
    used = sum(r["elapsed_s"] * r["gpus"] for r in sac if r["name"].startswith(L.JOB_PREFIX))
    running = sum(r["limit_s"] * r["gpus"] for r in queue.values())
    users = sorted({r["user"] for r in sac})
    rng = {lv: (Limits(ctx.T[lv]).lo, Limits(ctx.T[lv]).hi) for lv in LEVELS}
    terms, chosen = [], None
    for stage in STAGES + ("a_first",):
        keys = stage_plan(stage, ks)
        plan_s = worst_sum(keys, lambda lv, s, k: rng[lv], {}, ctx.T)
        rerun_s = stage_rerun(keys, ctx.T)
        total = Fraction(used + running + plan_s + rerun_s, 3600) + RESERVE_SU + plan2
        ok = total <= X
        row = dict(stage=stage, runs=len(keys), plan_s=plan_s, rerun_s=rerun_s, used_s=used, running_s=running,
                   reserve_su=RESERVE_SU, plan2_su=a.plan2_su, total_su=f"{float(total):.6f}", ok=ok)
        if stage != "a_first":
            terms.append(row)
            say(f"stage {stage} ({len(keys)} runs): plan {su(plan_s)} + rerun {su(rerun_s)} + used {su(used)} + "
                f"running/pending {su(running)} + reserve {RESERVE_SU} + plan 2 {a.plan2_su} = {float(total):.2f} <= "
                f"{a.balance}: {'pass' if ok else 'fail'}")
        if chosen is None and (ok or stage == "a_first"):
            chosen = (stage, keys, plan_s, rerun_s)
    stage, keys, plan_s, rerun_s = chosen
    R = plan_s + rerun_s
    bigs = {}
    worst = {unit_of(k): key_worst(k, rng[k[1]], bigs.get(k[1]), ctx.T[k[1]]) for k in keys}
    say(f"stage: {stage} ({len(keys)} runs); reservation R {su(R)} SU (plan {su(plan_s)} + rerun {su(rerun_s)}); "
        f"B0 {a.balance}")
    say(f"sacct users seen: {' '.join(users) if users else '<none>'}")
    obj = dict(schema=STAGE_SCHEMA, made_utc=utc_text(), tool_commit=head_commit(), tool_sha256=tool_sha256(),
               stage=stage, units=[unit_of(k) for k in sorted(keys, key=order_of)], worst_limit_s=worst, terms=terms,
               balance=a.balance, mybalance_file=os.path.abspath(a.mybalance_file),
               mybalance_sha256=sha256_file(a.mybalance_file),
               inputs_sha256=ctx.inputs_sha, reservation_s=R, B0=a.balance, used_s=used, running_s=running,
               plan2_su=a.plan2_su, sacct_users=users)
    if not confirm(f"write {out}"):
        return 1
    write_text_new(out, text_of(obj))
    say(f"wrote {out} sha256 {sha256_file(out)}")
    return 0


# ----------------------------------------------------------------------------- 6-5, 6-6, 7: plan-status, settle, next

def cmd_plan_status(a):
    st = State(Ctx(a))
    counts = dict(finished=0, not_run=0, failed_final=0, waiting=0)
    for key in st.keys:
        cls, reason = st.classify(key)
        counts[cls] += 1
        atts = st.att.get(key, [])
        last = atts[-1] if atts else None
        led = last["ledger"] if last else None
        if key[0] == "adapt":
            S = led.get("steps_done") if led else None
        else:
            S = last["run"]["steps"] if last else None
        say(f"run {unit_of(key)} class {cls} reason {reason or '-'} run_id {last['run_id'] if last else '-'} job "
            f"{last['job_id'] if last else '-'} state {led.get('status') if led else '-'} S_A "
            f"{S if S is not None else '-'}")
    say("summary " + " ".join(f"{k} {v}" for k, v in counts.items()))
    if counts["waiting"] == 0:
        say("ALL PLANNED RUNS ARE DONE")
    else:
        say(f"NOT DONE: {counts['waiting']}")
    return 0


def settle_lines(decide, rows):
    out = []
    for lv, (d, _, sha) in decide.items():
        S = " ".join(f"s{s} {v['state']}{'' if v['S_A'] is None else ' S_A ' + str(v['S_A'])}"
                     for s, v in d["seeds"].items())
        out.append(f"settle: figc_big_mu{lv}.json result {d['result']} M2 {d['M2']} ({S}) sha256 {sha}")
    for r in rows:
        out.append(f"settle: not_run {r['unit']} reason {r['reason']} " +
                   " ".join(f"{k} {v}" for k, v in r["evidence"].items()))
    return out


def cmd_next(a):
    st = State(Ctx(a))
    items = st.job_list()
    for i, (kind, key) in enumerate(items, 1):
        atts = st.att.get(key, [])
        cond = st.big[key[1]][0]["result"] if key[0] == "big" else key[0]
        extra = f" rerun {len(atts)} retry_reason {st.retry_reason(atts[-1])}" if atts else ""
        say(f"next {i}: {item_unit(st, (kind, key))} cond {cond} mu {key[1]} seed {key[2]} shift {key[3]}{extra}")
    say(f"next: {len(items)} jobs may go")
    decide, rows = st.settle_items()
    for line in settle_lines(decide, rows):
        say(line)
    in_list = {k for _, k in items}
    for key in st.keys:
        cls, reason = st.classify(key)
        if cls == "waiting" and key not in in_list:
            say(f"wait: {unit_of(key)} {reason}")
    for cond, why in sorted(st.held.items()):
        say(f"hold: {cond} by " + ", ".join(f"{rid} ({r})" for rid, r in why))
    return 0


def cmd_settle(a):
    ctx = Ctx(a)
    st = State(ctx)
    decide, rows = st.settle_items()
    if not decide and not rows:
        say("settle: nothing to decide")
        return 0
    for line in settle_lines(decide, rows):
        say(line)
    if not confirm("write these"):
        return 1
    for lv, (d, text, sha) in decide.items():
        write_text_new(ctx.dir / f"figc_big_mu{lv}.json", text)
        say(f"wrote figc_big_mu{lv}.json sha256 {sha}")
    for r in rows:
        append_row(ctx.dir / "figc_not_run.jsonl", r)
    say(f"wrote {len(rows)} rows to figc_not_run.jsonl")
    return 0


# ----------------------------------------------------------------------------- 9-3: remove

def blocks(ks):
    """9-3's order of the blocks removed, each [keys] of both levels."""
    out = [("shift", [(c, lv, s, ks[lv][s]["k"]) for c in ("adapt", "bbar", "replay") for lv in LEVELS for s in SHIFT]),
           ("added_replay", [("replay", lv, s, 0) for lv in LEVELS for s in ADDED]),
           ("added_adapt_bbar", [(c, lv, s, 0) for c in ("adapt", "bbar") for lv in LEVELS for s in ADDED])]
    out += [(f"main_{c}", [(c, lv, s, 0) for lv in LEVELS for s in MAIN]) for c in DROP_ORDER]
    return out


def first_check(st, head):
    """Check 2 with the first job of next's list, or None if the list is empty."""
    items = st.job_list()
    if not items:
        return None, None
    spec = build_job(st, items[0], head, None, "")
    return spec, budget(st, [(spec["key"], spec["limit_s"])])


def cmd_remove(a):
    ctx = Ctx(a)
    st = State(ctx, with_sacct=True)
    head = head_commit()
    spec, b = first_check(st, head)
    if spec is None or b["check2"]["ok"]:
        say("remove: check 2 passes for the next job; nothing to remove")
        return 0
    removed, plan = set(), []
    for name, keys in blocks(st.ks):
        take = [k for k in keys if k in st.planned and not st.att.get(k) and k not in st.not_run and k not in removed]
        if not take:
            continue
        plan.append((name, take, b["check2"]))
        removed |= set(take)
        for k in take:
            st.not_run[k] = dict(reason="removed_budget")
        spec, b = first_check(st, head)
        if spec is None or b["check2"]["ok"]:
            break
    else:
        for name, take, _ in plan:
            say(f"remove: {name}: {' '.join(unit_of(k) for k in take)}")
        raise Stop("removing every block allowed still does not pass check 2; ask")
    made = utc_text()
    for name, take, c2 in plan:
        say(f"remove: {name}: {' '.join(unit_of(k) for k in take)}")
    say(f"remove: with these removed, the next job ({spec['unit'] if spec else 'none'}) passes check 2")
    if not confirm("write these"):
        return 1
    for name, take, c2 in plan:
        append_row(ctx.dir / "figc_removed.jsonl", dict(schema=REMOVED_SCHEMA, made_utc=made, block=name,
                                                        keys=[list(k) for k in take], check2=c2))
        for k in take:
            append_row(ctx.dir / "figc_not_run.jsonl", dict(
                schema=NOT_RUN_SCHEMA, made_utc=made, cond=k[0], level=k[1], seed=k[2], shift=k[3], unit=unit_of(k),
                reason="removed_budget", evidence=dict(removed_made_utc=made, block=name)))
    say(f"wrote {len(plan)} rows to figc_removed.jsonl and {len(removed)} to figc_not_run.jsonl")
    return 0


# ----------------------------------------------------------------------------- 10-4: release

def cmd_release(a):
    root = Path(os.path.abspath(a.root))
    path = Path(os.path.abspath(a.ledger_dir)) / f"{a.run_id}.json"
    if not L.RUN_ID.fullmatch(a.run_id) or not path.exists():
        raise Refuse(f"{a.run_id} is not a Figure C run with a ledger")
    led = read_json(path, "ledger")
    holds = read_rows(root / "inputs" / "figc_holds.jsonl", HOLD_SCHEMA)
    if any(r["run_id"] == a.run_id for r in holds):
        raise Refuse(f"{a.run_id} is released already")
    why = "diverged" if led.get("status") == "diverged" else \
        led.get("failure_reason") if led.get("failure_reason") in HOLD_REASONS else None
    if why is None:
        raise Refuse(f"{a.run_id} holds no cond (not diverged, failure_reason not one of the four)")
    allowed = ("genuine_divergence", "implementation_error") if why == "diverged" else \
        ("implementation_error", "infrastructure")
    if a.finding not in allowed:
        raise Refuse(f"{a.run_id} ({why}) may be released as {' or '.join(allowed)} only")
    if a.finding == "infrastructure" and led.get("failure_class") != "infrastructure":
        raise Refuse(f"{a.run_id}: infrastructure needs run-mark --failure-class infrastructure first")
    if a.finding == "implementation_error" and not (a.fix_commit and COMMIT.fullmatch(a.fix_commit)):
        raise Refuse("implementation_error needs --fix-commit (40 lower-case hexadecimal digits)")
    if a.fix_commit is not None and not COMMIT.fullmatch(a.fix_commit):
        raise Refuse("--fix-commit must be 40 lower-case hexadecimal digits")
    if not a.note.strip():
        raise Refuse("--note must say what was found")
    row = dict(schema=HOLD_SCHEMA, made_utc=utc_text(), run_id=a.run_id, cond=led.get("cond"), reason=why,
               finding=a.finding, note=a.note, fix_commit=a.fix_commit)
    say(f"release: {a.run_id} cond {row['cond']} reason {why} finding {a.finding} fix_commit {a.fix_commit or '-'}")
    if not confirm("write this"):
        return 1
    append_row(root / "inputs" / "figc_holds.jsonl", row)
    say("wrote 1 row to figc_holds.jsonl")
    return 0


# ----------------------------------------------------------------------------- 11: submit and its records

def common(kind, head, list_id=None):
    now = utc_now()
    return dict(schema=SUBMISSION_SCHEMA, kind=kind, time_utc=utc_text(now),
                time_est=now.astimezone(EST).isoformat(timespec="seconds"), head=head,
                submit_tool_sha256=tool_sha256(), list_id=list_id)


def sbatch_argv(spec, path, sha, head):
    return ["sbatch", "--parsable", f"--job-name={spec['job_name']}", f"--time={hms(spec['limit_s'])}",
            f"--comment={head} figc {spec['unit']}",
            f"--export=ALL,FIGC_JOB_FILE={path},FIGC_JOB_SHA256={sha},SUBMIT_COMMIT={head}", JOB_SCRIPT]


def submit_refusals(st):
    """11-1 (the wrapper and the files aside): Slurm's Figure C jobs without a row; job files without a row are
    refused when the state is read."""
    known = {r["job_id"] for r in st.rows if r["kind"] in ("submitted", "recovered")}
    slurm = {r["job_id"] for r in st.queue.values() if r["name"].startswith(L.JOB_PREFIX)}
    slurm |= {r["job_id"] for r in st.sacct if r["name"].startswith(L.JOB_PREFIX)}
    stray = sorted(slurm - known)
    if stray:
        raise Refuse(f"Figure C jobs in Slurm without a submitted or recovered row: {', '.join(stray)} "
                     f"(record-recover)")


def item_unit(st, item):
    """The unit a job of next's list gets (big as decided, -r<n> for a rerun), without building it."""
    _, key = item
    n = len(st.att.get(key, []))
    cond = st.big[key[1]][0]["result"] if key[0] == "big" else key[0]
    return unit_of((cond,) + key[1:]) + (f"-r{n}" if n else "")


def listed_items(st, limit):
    items = st.job_list()
    return items[:limit] if limit is not None else items, items[limit:] if limit is not None else []


def same_list(x, y):
    strip = [(s["unit"], s["job"]["run"], s["job"]["retry_of"], s["job"]["retry_reason"]) for s in x]
    return strip == [(s["unit"], s["job"]["run"], s["job"]["retry_of"], s["job"]["retry_reason"]) for s in y]


def cmd_submit(a):
    want = sha256_file(REPO / WRAPPER)
    if os.environ.get("FIGC_SUBMIT_WRAPPER_SHA256") != want:
        raise Refuse(f"submit runs only from {WRAPPER} (FIGC_SUBMIT_WRAPPER_SHA256 is not its SHA-256)")
    if a.limit is not None and a.limit < 1:
        raise Refuse("--limit must be at least 1")
    ctx = Ctx(a)
    st = State(ctx, with_sacct=True)
    submit_refusals(st)
    head = head_commit()
    list_id = f"list-{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    items, cut = listed_items(st, a.limit)
    shown = [build_job(st, it, head, list_id, a.fix_note) for it in items]
    if any(s["retry_reason"] == "our_setting" for s in shown) and not (a.fix_note and a.fix_note.strip()):
        raise Refuse("a rerun for our_setting is listed; --fix-note must say what was fixed")
    say(f"submit: HEAD {head} stage {ctx.stage['stage']} R {su(ctx.stage['reservation_s'])} SU B0 {ctx.stage['B0']}")
    for i, spec in enumerate(shown, 1):
        say(job_line(i, spec))
        for note in spec["notes"]:
            say(f"  note: {note}")
    if not shown:
        say("submit: no job may go now")
    b = budget(st, [(s["key"], s["limit_s"]) for s in shown])
    say("budget with the whole list:")
    for line in budget_lines(b):
        say("  " + line)
    limited = [dict(unit=item_unit(st, it), reason="limit") for it in cut]
    in_list = {key for _, key in items + cut}
    not_listed = []
    for key in st.keys:
        if key not in in_list:
            cls, reason = st.classify(key)
            not_listed.append(dict(unit=unit_of(key), reason=reason or cls))
    for r in limited + not_listed:
        say(f"not listed: {r['unit']} {r['reason']}")
    decide, rows = st.settle_items()
    for line in settle_lines(decide, rows):
        say(line)
    if a.dry_run:
        users = sorted({r["user"] for r in st.sacct})
        say(f"DRY_RUN: sacct users seen: {' '.join(users) if users else '<none>'}")
        return dry_run(st, shown, head)
    if not shown:
        return 0
    answer = confirm("submit")
    append_row(ctx.submissions, dict(common("listed", head, list_id), units=[s["unit"] for s in shown],
                                     limited=limited, not_listed=not_listed, answer="yes" if answer else "no"))
    if not answer:
        return 1
    st = State(ctx, with_sacct=True)
    again, _ = listed_items(st, a.limit)
    if again != items or not same_list(shown, [build_job(st, it, head, list_id, a.fix_note) for it in again]):
        append_row(ctx.submissions, dict(common("stopped", head, list_id), unit=None, reason="changed",
                                         detail="the list changed after the answer",
                                         not_submitted=[s["unit"] for s in shown]))
        say("submit: stopped: the list changed after the answer; nothing was submitted")
        return 1
    for i, spec in enumerate(shown):
        rest = [s["unit"] for s in shown[i:]]
        if i:
            st = State(ctx, with_sacct=True)
        b = budget(st, [(spec["key"], spec["limit_s"])])
        for line in budget_lines(b):
            say(f"{spec['unit']}: {line}")
        for check, reason in (("check1", "budget_r"), ("check2", "budget_b0")):
            if not b[check]["ok"]:
                return stopped(ctx, head, list_id, spec, reason, b[check], rest)
        job = spec["job"]
        job["submission"]["budget"] = b
        if spec["plan_file"] is not None:
            p, content = spec["plan_file"]
            p.parent.mkdir(exist_ok=True)
            plan_text = text_of(content)
            try:
                write_text_new(p, plan_text)
            except FileExistsError:  # left by an attempt that job-check or sbatch stopped (8-3, revision 1)
                why = plan_file_differs(p, plan_text)
                if why is not None:
                    return stopped(ctx, head, list_id, spec, "job_check", why, rest)
                say(f"{spec['unit']}: {p} exists and holds t0 {content['t0']}; used as it is, not written again")
        jobs = ctx.root / "jobs"
        jobs.mkdir(exist_ok=True)
        path = jobs / f"{spec['unit']}.json"
        text = text_of(job)
        try:
            write_text_new(path, text)
        except FileExistsError:
            return stopped(ctx, head, list_id, spec, "job_check", f"{path} exists", rest)
        sha = sha256_bytes(text.encode("utf-8"))
        code = L.main(["job-check", "--job-file", str(path), "--sha256", sha, "--commit", head, "--job-name",
                       spec["job_name"], "--limit-s", str(spec["limit_s"])])
        if code != 0:
            return stopped(ctx, head, list_id, spec, "job_check", f"job-check exited {code}", rest)
        argv = sbatch_argv(spec, path, sha, head)
        try:
            res = subprocess.run(argv, cwd=REPO, capture_output=True, text=True)
        except OSError as e:
            return stopped(ctx, head, list_id, spec, "sbatch_failed", f"sbatch cannot be run ({type(e).__name__})",
                           rest)
        jid = res.stdout.strip().split(";")[0]
        if res.returncode != 0 or not JOB_ID.fullmatch(jid):
            tail = res.stderr.splitlines()[-10:]
            return stopped(ctx, head, list_id, spec, "sbatch_failed", dict(exit=res.returncode, stderr=tail), rest)
        sub = job["submission"]
        append_row(ctx.submissions, dict(
            common("submitted", head, list_id), unit=spec["unit"], job_name=spec["job_name"], job_id=jid,
            job_file=str(path), job_file_sha256=sha, rerun=job["rerun"], retry_of=job["retry_of"],
            retry_reason=job["retry_reason"], fix_note=sub.get("fix_note"), fix_commit=sub.get("fix_commit"),
            time_limit=hms(spec["limit_s"]), limit_s=spec["limit_s"], budget=b, sbatch_args=argv[1:]))
        say(f"submitted {spec['unit']} job {jid}")
    return 0


def plan_file_differs(path, text):
    """8-3 (revision 1): None if the plan file at path holds exactly text (the bytes this tool writes for the t0
    solved now), else what differs."""
    found = path.read_bytes()
    if found == text.encode("utf-8"):
        return None
    shown = found[:200].decode("utf-8", errors="replace")
    return f"{path} exists and holds {shown!r}, not {text!r} (the t0 solved now)"


def stopped(ctx, head, list_id, spec, reason, detail, rest):
    append_row(ctx.submissions, dict(common("stopped", head, list_id), unit=spec["unit"], reason=reason,
                                     detail=detail, not_submitted=rest))
    say(f"submit: stopped at {spec['unit']}: {reason}; not submitted: {' '.join(rest)}")
    return 1


def dry_run(st, specs, head):
    """11-6: the job files (with ramp's plan file) in a temporary folder through job-check, the job script's DRY_RUN
    for the first, the sbatch commands; nothing of R written. The folder is removed at the end."""
    if not specs:
        say("DRY_RUN: no job to check")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="figc_submit_dry_"))
    try:
        (tmp / "jobs").mkdir()
        (tmp / "plans").mkdir()
        made = []
        for spec in specs:
            spec = build_job(st, (spec["kind"], spec["key"]), head, spec["job"]["submission"]["list_id"],
                             spec["job"]["submission"].get("fix_note"), plan_dir=tmp / "plans")
            spec["job"]["submission"]["budget"] = budget(st, [(spec["key"], spec["limit_s"])])
            if spec["plan_file"] is not None:
                p, content = spec["plan_file"]
                plan_text = text_of(content)
                real = st.ctx.root / "plans" / p.name
                if real.exists():  # what submit would do with it (8-3, revision 1)
                    why = plan_file_differs(real, plan_text)
                    if why is not None:
                        say(f"DRY_RUN: {spec['unit']}: {why}; submit would stop here")
                        return 1
                    say(f"DRY_RUN: {spec['unit']}: {real} exists and holds t0 {content['t0']}; submit would use it "
                        "as it is")
                write_text_new(p, plan_text)
            path = tmp / "jobs" / f"{spec['unit']}.json"
            text = text_of(spec["job"])
            write_text_new(path, text)
            sha = sha256_bytes(text.encode("utf-8"))
            code = L.main(["job-check", "--job-file", str(path), "--sha256", sha, "--commit", head, "--job-name",
                           spec["job_name"], "--limit-s", str(spec["limit_s"])])
            if code != 0:
                say(f"DRY_RUN: job-check of {spec['unit']} exited {code}")
                return 1
            made.append((spec, path, sha))
        spec, path, sha = made[0]
        say(f"DRY_RUN: the job script's DRY_RUN with {path}:")
        env = dict(os.environ, DRY_RUN="1", FIGC_JOB_FILE=str(path), FIGC_JOB_SHA256=sha, SUBMIT_COMMIT=head,
                   SLURM_SUBMIT_DIR=str(REPO))
        sys.stdout.flush()
        res = subprocess.run(["bash", JOB_SCRIPT], cwd=REPO, env=env)
        sys.stdout.flush()
        say(f"DRY_RUN: the job script exited {res.returncode}")
        for spec, path, sha in made:
            say("DRY_RUN: " + shlex.join(sbatch_argv(spec, path, sha, head)))
        say("DRY_RUN: the job files above are in a temporary folder; nothing was written to the records, jobs/ or "
            "plans/, and nothing was submitted")
        return 0 if res.returncode == 0 else 1
    finally:
        shutil.rmtree(tmp)


def record_rows(ctx):
    rows = read_rows(ctx.submissions, SUBMISSION_SCHEMA)
    for r in rows:
        if r.get("kind") not in KINDS:
            raise Refuse(f"{ctx.submissions}: a row of kind {r.get('kind')!r}")
    return rows


def submitted_row(rows, job_id):
    got = [r for r in rows if r["kind"] in ("submitted", "recovered") and r["job_id"] == job_id]
    if len(got) != 1:
        raise Refuse(f"job {job_id} has {len(got)} submitted or recovered rows, not 1")
    return got[0]


def cmd_record_cancel(a):
    ctx = Ctx(a, inputs=False)
    rows = record_rows(ctx)
    r = submitted_row(rows, a.job_id)
    if any(x["kind"] == "cancelled" and x["job_id"] == a.job_id for x in rows):
        raise Refuse(f"job {a.job_id} has a cancelled row already")
    if a.job_id in squeue():
        raise Refuse(f"job {a.job_id} is in squeue")
    got = [x for x in sacct_since(ctx.stage["made_utc"]) if x["job_id"] == a.job_id]
    if len(got) != 1:
        raise Refuse(f"sacct has {len(got)} lines of job {a.job_id}")
    row = dict(common("cancelled", head_commit()), job_id=a.job_id, unit=r["unit"], state=got[0]["state"],
               start=got[0]["start"])
    say(f"record-cancel: job {a.job_id} {r['unit']} state {row['state']} start {row['start']}")
    if not confirm("write this"):
        return 1
    append_row(ctx.submissions, row)
    return 0


def cmd_record_noledger(a):
    ctx = Ctx(a, inputs=False)
    rows = record_rows(ctx)
    r = submitted_row(rows, a.job_id)
    if any(x["kind"] == "no_ledger" and x["job_id"] == a.job_id for x in rows):
        raise Refuse(f"job {a.job_id} has a no_ledger row already")
    if a.job_id in squeue():
        raise Refuse(f"job {a.job_id} is in squeue")
    job = read_json(r["job_file"], "job file")
    rid = L.names(job["run"], job["rerun"], a.job_id)["run_id"]
    if (Path(os.path.abspath(a.ledger_dir)) / f"{rid}.json").exists():
        raise Refuse(f"{rid} has a ledger; mark it with run-mark of spec 16-3")
    if not a.note.strip():
        raise Refuse("--note must say what happened")
    w = sacct_job(a.job_id, NOLEDGER_FORMAT)
    row = dict(common("no_ledger", head_commit()), job_id=a.job_id, unit=r["unit"], state=w[2], exit_code=w[3],
               failure_class=a.failure_class, note=a.note)
    say(f"record-noledger: job {a.job_id} {r['unit']} state {w[2]} exit_code {w[3]} failure_class "
        f"{a.failure_class}")
    if not confirm("write this"):
        return 1
    append_row(ctx.submissions, row)
    return 0


def cmd_record_recover(a):
    ctx = Ctx(a, inputs=False)
    rows = record_rows(ctx)
    if any(x["kind"] in ("submitted", "recovered") and x["job_id"] == a.job_id for x in rows):
        raise Refuse(f"job {a.job_id} has a row already")
    in_slurm = a.job_id in squeue() or any(x["job_id"] == a.job_id for x in sacct_since(ctx.stage["made_utc"]))
    if not in_slurm:
        raise Refuse(f"job {a.job_id} is not in Slurm")
    w = sacct_job(a.job_id, RECOVER_FORMAT)
    m = re.fullmatch(r"([0-9a-f]{40}) figc (\S+)", w[2])
    if not m or w[1] != L.JOB_PREFIX + m[2]:
        raise Refuse(f"job {a.job_id}: its Comment and name do not give a unit")
    unit = m[2]
    path = ctx.root / "jobs" / f"{unit}.json"
    if not path.exists():
        raise Refuse(f"{path} is not there")
    sha = sha256_file(path)
    job = read_json(path, "job file")
    sub = job.get("submission") or {}
    row = dict(common("recovered", head_commit()), unit=unit, job_name=w[1], job_id=a.job_id, job_file=str(path),
               job_file_sha256=sha, rerun=job.get("rerun"), retry_of=job.get("retry_of"),
               retry_reason=job.get("retry_reason"), fix_note=sub.get("fix_note"), fix_commit=sub.get("fix_commit"),
               time_limit=hms(job["time"]["limit_s"]), limit_s=job["time"]["limit_s"], budget=None, sbatch_args=None,
               comment_head=m[1], slurm_state=w[3])
    say(f"record-recover: job {a.job_id} {unit} {path} sha256 {sha} state {w[3]}")
    if not confirm("write this"):
        return 1
    append_row(ctx.submissions, row)
    return 0


def cmd_record_orphan(a):
    ctx = Ctx(a, inputs=False)
    rows = record_rows(ctx)
    path = ctx.root / "jobs" / f"{a.unit}.json"
    if not path.exists():
        raise Refuse(f"{path} is not there")
    if any(x["kind"] in ("submitted", "recovered") and x["unit"] == a.unit for x in rows):
        raise Refuse(f"{a.unit} has a submitted or recovered row")
    name = L.JOB_PREFIX + a.unit
    if any(r["name"] == name for r in squeue().values()) or \
            any(r["name"] == name for r in sacct_since(ctx.stage["made_utc"])):
        raise Refuse(f"a job named {name} is in Slurm (record-recover)")
    sha = sha256_file(path)
    to = ctx.root / "jobs_unused" / f"{a.unit}_{utc_now().strftime('%Y%m%dT%H%M%SZ')}.json"
    say(f"record-orphan: move {path} (sha256 {sha}) to {to}")
    if not confirm("move it and write the row"):
        return 1
    to.parent.mkdir(exist_ok=True)
    if to.exists():
        raise Stop(f"{to} exists")
    os.rename(path, to)
    append_row(ctx.submissions, dict(common("orphan", head_commit()), unit=a.unit, moved_from=str(path),
                                     moved_to=str(to), job_file_sha256=sha))
    return 0


# ----------------------------------------------------------------------------- the command line

class Once(argparse.Action):
    """3-2 (revision 1): a path the wrapper gives may not be given again, so the user's arguments after the wrapper's
    cannot replace it."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "given twice")
        setattr(namespace, self.dest, values)


def parser():
    # allow_abbrev=False everywhere (3-2, revision 1): --ro must not be read as --root
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter,
                                allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, data=False):
        s = sub.add_parser(name, allow_abbrev=False)
        s.add_argument("--root", required=True, action=Once)
        s.add_argument("--ledger-dir", required=True, action=Once)
        s.add_argument("--now")
        if data:
            s.add_argument("--data", required=True, action=Once)
        return s

    add("inputs").add_argument("--canon", required=True, action=Once)
    s = add("stage", True)
    s.add_argument("--mybalance-file", required=True)
    s.add_argument("--balance", required=True)
    s.add_argument("--plan2-su", default="0")
    for name in ("plan-status", "next", "settle", "remove"):
        add(name, True)
    s = add("release")
    s.add_argument("--run-id", required=True)
    s.add_argument("--finding", required=True, choices=FINDINGS)
    s.add_argument("--note", required=True)
    s.add_argument("--fix-commit")
    s = add("submit", True)
    s.add_argument("--limit", type=int)
    s.add_argument("--fix-note")
    s.add_argument("--dry-run", action="store_true")
    for name in ("record-cancel", "record-recover", "record-noledger"):
        add(name).add_argument("--job-id", required=True)
    add("record-orphan").add_argument("--unit", required=True)
    s = sub.choices["record-noledger"]
    s.add_argument("--failure-class", required=True, choices=L.FAILURE_CLASSES)
    s.add_argument("--note", required=True)
    return p


COMMANDS = {"inputs": cmd_inputs, "stage": cmd_stage, "plan-status": cmd_plan_status, "next": cmd_next,
            "settle": cmd_settle, "remove": cmd_remove, "release": cmd_release, "submit": cmd_submit,
            "record-cancel": cmd_record_cancel, "record-recover": cmd_record_recover,
            "record-orphan": cmd_record_orphan, "record-noledger": cmd_record_noledger}


def main(argv=None):
    global NOW
    try:
        a = parser().parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        NOW = parse_utc(a.now) if a.now else None
        if getattr(a, "job_id", None) is not None and not JOB_ID.fullmatch(a.job_id):
            raise Refuse("--job-id must be digits")
        return COMMANDS[a.cmd](a)
    except Refuse as e:
        print(f"figc_submit: refused: {e}", file=sys.stderr, flush=True)
        return 2
    except Stop as e:
        print(f"figc_submit: stopped: {e}", file=sys.stderr, flush=True)
        return 1
    except (F.LossKeyError, F.ClosedKeyError) as e:
        print(f"figc_submit: stopped: {type(e).__name__}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
