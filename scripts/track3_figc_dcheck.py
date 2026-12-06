"""exp03 TODO14 (Figure C), spec 16-2 sec. 5: the tool of the DeltaAI check job (todo14_deltaai_check.sbatch). It
makes the sub-runs' run files, prints a sub-run's status, and gives the verdict of checks 1 to 6 (sec. 2, 5-3).

    python scripts/track3_figc_dcheck.py make-runs --job-dir <dir> --set main|rerun_a --seed <n> --part first|second
        --data <dir>
        first: the run folders (with data/fineweb10B, or for shift_rot_plain the folder of 3-5) and the run files
        <job dir>/runs/<name>.json of phases 1 and 3, then <job dir>/subruns.json. second (3-6): from a_full's open
        files only, the run files of phase 2, added to subruns.json. Every run file is checked by the launcher's
        load_run or the plain launcher's check before anything is added. Exit 0 made (second with no changed step
        too), 2 stopped by a check, 3 second with a_full not ended as planned (phase 2 not made).
    python scripts/track3_figc_dcheck.py list --job-dir <dir> --phase 1|2|3
        One line per sub-run of the phase, in order: <name> <tool> <run file> <run folder> (the job script reads it).
    python scripts/track3_figc_dcheck.py status --run-dir <dir>
        One line: status <status> exit <code> of figc_launch.json or figc_plain.json (status none if neither).
    python scripts/track3_figc_dcheck.py verify --job-dir <dir> --out <json> --closed-out <json> --job-id <id>
        --job-name <name> --commit <hash> --gpu <name> --versions <json> [--tree-changed <note>]
        The verdict of 5-3: one line per check (pass, fail or unconfirmed, counts and the kinds of reasons), --out
        (dcheck.json, may be opened) and --closed-out (dcheck_closed.json, mode 600, closed: check 2's relative
        differences at step 250). Exit 0 all pass, 1 a check failed, 2 none failed and one is unconfirmed or a
        sub-run did not run, or the tree changed (every check unconfirmed).

No loss value, theta or estimate goes to the screen, an open file or the text of an exception (todo14.md sec. 10):
the only closed files read are the two metrics.jsonl of check 6 (3), compared for equality only (5-1).
"""
import argparse
import datetime
import fnmatch
import json
import os
import re
import socket
import sys
from fractions import Fraction
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import track3_figc_common as F  # noqa: E402
import track3_figc_plain as P  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_sweep_common as sweep  # noqa: E402

SUBRUNS_SCHEMA = "figc-dcheck-subruns/1"
OUT_SCHEMA = "figc-dcheck/1"
CLOSED_OUT_SCHEMA = "figc-dcheck-closed/1"
ROT_SCHEMA = "figc-dcheck-rot/1"
SUBRUNS_FILE, RUNS_DIR, ROT_MAP = "subruns.json", "runs", "rot_map.json"
LAUNCH_FILE, LR_FILE, EVALS_FILE, SAVES_DIR = "figc_launch.json", "figc_lr.jsonl", "figc_evals.json", "figc_saves"
PLAN_REL = "experiments/exp03_track3_baseline/todo14_dcheck_plan.json"
PLAN_BYTES = b'{"theta_muonh_up": "0.001", "t0": "0.1"}\n'  # 3-4, made-up values (D3, D7 4)
T_CHK = 301_465_600  # 13,107,200 x 23 (R1-S3)
LEVEL, MULT = "0929", "1000"
SETS = {"main": 0, "rerun_a": 1}
LAUNCH, PLAIN = "track3_figc_launch.py", "track3_figc_plain.py"
EVAL_TOKENS = 65_536_000
SHIFT_K = 25  # E5
AFTER_CHANGE = 50  # s4 = min(changed step + 50, S_A - 1)
TRAIN_GLOB = "fineweb_train_*.bin"
N_TRAIN = 103
JOB_DIR_RE = re.compile(r"_j([0-9]+)$")
DET_STEP = 250  # check 2: recorded only (R1-M2, as track3_muonh_s3_check.DET_STEP)
LR_DELTA_MAX = 2e-6  # E10
EPS_SPAN = 2 * 2 ** 24  # times eps_eff: below it in sqrt(v hat) eps can change the AdamW step (D4 3)
GROUP_EQUAL = ("betas", "eps", "weight_decay", "mu", "cooldown_frac")
STEP_FIELDS = ("step", "read", "B_sched", "B_actual")
EVAL_FIELDS = ("step", "tokens", "val_loss")
SHIFT_EVAL_STEPS = (0, 500)
CODE_FILES = ("track3_figc_dcheck.py", "track3_figc_plain.py", "track3_figc_launch.py", "track3_figc_common.py",
              "track3_sweep37_adapt.py", "track3_sweep37_tuned.py", "track3_muonh_s3.py", "track3_sweep_common.py",
              "track3_sweep37_cbs.py", "track3_muonh_hparams.py", "track3_muonh_composite.py")


def _l(name, phase, checks, cond, tokens, steps, stop_at=None, save_at=(), patches_off=(), start_shard=0):
    return dict(name=name, tool=LAUNCH, phase=phase, checks=list(checks), cond=cond, tokens=tokens, steps=steps,
                stop_at=stop_at, state_hash=stop_at is not None, save_at=list(save_at),
                patches_off=list(patches_off), start_shard=start_shard)


def _p(name, phase, checks, partner=None, stop_at=None, save_at=(), rotated=False, fixed=None):
    return dict(name=name, tool=PLAIN, phase=phase, checks=list(checks), partner=partner, stop_at=stop_at,
                state_hash=stop_at is not None, save_at=list(save_at), rotated=rotated, fixed=fixed)


# 3-2: the table of the main set; phase 2 (3-6) is made after a_full
MAIN_FIRST = [
    _l("a_300", 1, (1, 3, 6), "adapt", T_CHK, None, 300, [300]),
    _p("a_300_plain", 1, (1, 6), "a_300", 300, [300]),
    _l("ramp_300", 1, (1, 3), "ramp", T_CHK, 664, 300, [300]),
    _p("ramp_300_plain", 1, (1,), "ramp_300", 300, [300]),
    _l("q_300", 1, (1, 3), "q", 52_428_800, 400, 300, [300]),
    _p("q_300_plain", 1, (1,), "q_300", 300, [300]),
    _l("bbar_n0", 1, (3, 5), "bbar", T_CHK, 1150, 300),
    _l("bbar_n0_off", 1, (3, 5), "bbar", T_CHK, 1150, 300, patches_off=["lr"]),
    _l("x1_300", 1, (1, 3), "x1", 209_715_200, 400, 300, [300]),
    _p("x1_300_plain", 1, (1,), "x1_300", 300, [300]),
    _l("shift_k", 1, (3, 6), "adapt", T_CHK, None, 800, [800], start_shard=SHIFT_K),
    _p("shift_rot_plain", 1, (6,), "shift_k", 800, [800], rotated=True),
    _l("a_full", 1, (1, 3, 4, 5), "adapt", T_CHK, None),
    _l("big2_s2", 3, (1, 2, 3), "big2", 314_572_800, 300, save_at=[1, 250, 299]),
    _p("big2_s2_plain", 3, (1,), "big2_s2", save_at=[299]),
    _p("big2_s3", 3, (2,), save_at=[1, 250], fixed=(1_048_576, 314_572_800)),
    _l("big4_s2", 3, (1, 2, 3), "big4", 629_145_600, 300, save_at=[1, 250, 299]),
    _p("big4_s2_plain", 3, (1,), "big4_s2", save_at=[299]),
    _p("big4_s3", 3, (2,), save_at=[1, 250], fixed=(2_097_152, 629_145_600)),
]
SECOND = {"main": ("a_after", "replay_tied", "bbar_full", "replay_full"), "rerun_a": ("a_after", "replay_tied")}
CHECKS = {"main": (1, 2, 3, 4, 5, 6), "rerun_a": (1, 3, 4)}
PAIRS_1 = (("a_300", "a_300_plain", 300), ("ramp_300", "ramp_300_plain", 300), ("q_300", "q_300_plain", 300),
           ("x1_300", "x1_300_plain", 300), ("big2_s2", "big2_s2_plain", 299), ("big4_s2", "big4_s2_plain", 299))
PAIRS_2 = (("big2", Fraction(1, 2), "big2_s2", "big2_s3"), ("big4", Fraction(1, 4), "big4_s2", "big4_s3"))


def first_table(set_):
    if set_ == "main":
        return MAIN_FIRST
    return [_l("a_full", 1, (1, 3, 4), "adapt", T_CHK, None)]  # R1-S3 3, 4: the rerun of A only


def second_table(set_, S_A, change, s4, points):
    rows = []
    if change is not None:
        uses = (3, 4) if set_ == "main" else (1, 3, 4)  # rerun_a: check 1 is the eval steps of its runs (3-6)
        rows += [_l("a_after", 2, uses, "adapt", T_CHK, None, s4),
                 _l("replay_tied", 2, uses, "replay", T_CHK, S_A, s4, patches_off=["lr"])]
    if set_ == "main":
        rows += [_l("bbar_full", 2, (3, 5), "bbar", T_CHK, S_A), _l("replay_full", 2, (3, 5), "replay", T_CHK, S_A)]
    for r in rows:
        if r["cond"] == "replay":
            r["replay_points"] = points
    return rows


class Stop(Exception):
    """A check of make-runs failed: exit 2. The text names what, never a value of a closed file."""


class NotPlanned(Exception):
    """make-runs --part second: a_full did not end as planned (exit 3)."""


class Missing(Exception):
    """verify: a record missing or not of its form; the check is unconfirmed."""


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path, what=None):
    try:
        with open(path) as f:
            return json.loads(f.read())
    except (OSError, ValueError):
        raise Missing(f"{what or Path(path).name} missing or not JSON") from None


def read_jsonl(path, what=None):
    try:
        with open(path) as f:
            return [json.loads(x) for x in f.read().splitlines() if x.strip()]
    except (OSError, ValueError):
        raise Missing(f"{what or Path(path).name} missing or not JSON lines") from None


def json_text(v):
    return json.dumps(v, sort_keys=True, default=repr)


def write_new(path, text, mode=None):
    """A new file only; with mode, made with that mode whatever the umask."""
    if mode is None:
        with open(path, "x") as f:
            f.write(text)
        return
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), mode)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def replace_file(path, text):
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- make-runs: the run folders (3-1, 3-5)

def make_run_dir(job_dir, name, data, rotated):
    run_dir = Path(job_dir) / name
    run_dir.mkdir()
    if rotated:
        make_rotated(run_dir, data, SHIFT_K)
    else:
        (run_dir / "data").mkdir()
        os.symlink(data, run_dir / "data" / "fineweb10B")
    return run_dir


def rotated_links(names, k):
    """3-5: {link name: the name it points to}. The training shards in name order F[0..102]: F[i] -> F[(i + k) mod 95]
    for i < 95, F[i] itself from 95 on (the probe's reserved shards); every other entry -> itself."""
    train = sorted(n for n in names if fnmatch.fnmatch(n, TRAIN_GLOB))
    if len(train) != N_TRAIN:
        raise Stop(f"the data folder has {len(train)} training shards, {N_TRAIN} expected (3-5)")
    links = {n: n for n in names}
    for i, n in enumerate(train):
        links[n] = train[(i + k) % F.FIRST_RESERVED] if i < F.FIRST_RESERVED else n
    return links


def make_rotated(run_dir, data, k):
    names = sorted(os.listdir(data))
    links = rotated_links(names, k)
    folder = run_dir / "data" / "fineweb10B"
    folder.mkdir(parents=True)
    for n in names:
        os.symlink(Path(data) / links[n], folder / n)
    write_new(run_dir / ROT_MAP, F.dumps_guarded(dict(schema=ROT_SCHEMA, data=str(data), k=k, links=links),
                                                 indent=1) + "\n")


# ----------------------------------------------------------------------------- make-runs: the run files

def launch_run_file(spec, job_dir, job_id, seed, plan_path):
    cond = spec["cond"]
    run_dir = Path(job_dir) / spec["name"]
    return dict(schema=F.RUN_SCHEMA, purpose="check", run_id=f"{spec['name']}_j{job_id}", cond=cond, level=LEVEL,
                mult=MULT, seed=seed, tokens=spec["tokens"], steps=spec["steps"],
                batch_tokens=F.STAGE2_BATCH.get(cond), plan_path=plan_path if cond in ("adapt", "ramp") else None,
                plan_key=F.ADAPT_PLAN_KEY if cond == "adapt" else "t0" if cond == "ramp" else None,
                replay_points=spec.get("replay_points"), start_shard=spec["start_shard"], run_dir=str(run_dir),
                check=dict(stop_at=spec["stop_at"], state_hash=spec["state_hash"], save_at=spec["save_at"],
                           patches_off=spec["patches_off"], deterministic=True))


def path_env(run_dir):
    return {key: str(Path(run_dir) / P.PATH_DIRS[key]) for key in P.PATH_KEYS}


def fixed_env(B, T, run_dir):
    """3-2's note: the stage-3 copy in mode fixed at B for check 2 (T = 300 B)."""
    env = dict(MUONH_S3_MODE="fixed", MUONH_S3_LEVEL=LEVEL, MUONH_S3_MULT=MULT, MUONH_S3_TOKENS=str(T),
               MUONH_S3_B=str(B), MUONH_S3_PROBE="off", SWEEP_RECORD="1")
    env.update(path_env(run_dir))
    return env


def plain_run_file(spec, job_dir, seed, partner):
    """partner: the launcher's Run whose copy_env this plain run takes, the three paths its own (R1-S5 2)."""
    run_dir = Path(job_dir) / spec["name"]
    if spec["fixed"] is not None:
        stage, env, made_from = 3, fixed_env(*spec["fixed"], run_dir), None
    else:
        env = dict(F.copy_env(partner))
        env.update(path_env(run_dir))
        stage, made_from = partner.stage, dict(run_file=partner.path, sha256=partner.sha256)
    return dict(schema=P.PLAIN_SCHEMA, stage=stage, env=env, seed=seed, run_dir=str(run_dir),
                stop_at=spec["stop_at"], state_hash=spec["state_hash"], save_at=spec["save_at"], deterministic=True,
                made_from=made_from)


def write_run_file(job_dir, name, d):
    path = Path(job_dir) / RUNS_DIR / f"{name}.json"
    write_new(path, F.dumps_guarded(d, indent=1) + "\n")
    return path


def checked(spec, path):
    """The run file through the launcher's load_run or the plain launcher's check: (the Run or Plain, SHA-256)."""
    try:
        got = F.load_run(path) if spec["tool"] == LAUNCH else P.load_plain(path)
    except (F.RunFileError, P.PlainFileError) as e:
        raise Stop(f"the run file of {spec['name']} is refused: {e}") from None
    return got


def entry(spec, order, path, got):
    return dict(name=spec["name"], tool=spec["tool"], phase=spec["phase"], order=order, run_file=str(path),
                run_file_sha256=got.sha256, run_dir=str(Path(got.run_dir)), checks=spec["checks"])


def plan_path_checked():
    path = F.REPO / PLAN_REL
    try:
        raw = path.read_bytes()
    except OSError:
        raise Stop(f"{PLAN_REL} cannot be read") from None
    if raw != PLAN_BYTES:
        raise Stop(f"{PLAN_REL} is not the one line of 3-4")
    return str(path)


def job_id_of(job_dir):
    m = JOB_DIR_RE.search(Path(job_dir).name)
    if m is None:
        raise Stop("the job folder's name does not end in _j<job id>")
    return m[1]


def make_first(job_dir, set_, seed, data):
    job_dir = Path(job_dir)
    if not job_dir.is_dir():
        raise Stop(f"{job_dir} is not a folder")
    for name in (SUBRUNS_FILE, RUNS_DIR):
        if os.path.lexists(job_dir / name):
            raise Stop(f"{job_dir / name} exists")
    if not Path(data).is_dir():
        raise Stop(f"{data} is not a folder")
    job_id = job_id_of(job_dir)
    plan_path = plan_path_checked()
    (job_dir / RUNS_DIR).mkdir()
    made, entries = {}, []
    for spec in first_table(set_):
        run_dir = make_run_dir(job_dir, spec["name"], data, spec.get("rotated", False))
        if spec["tool"] == LAUNCH:
            d = launch_run_file(spec, job_dir, job_id, seed, plan_path)
        else:
            d = plain_run_file(spec, job_dir, seed, made.get(spec["partner"]))
        path = write_run_file(job_dir, spec["name"], d)
        got = checked(spec, path)
        made[spec["name"]] = got
        entries.append(entry(spec, sum(e["phase"] == spec["phase"] for e in entries) + 1, path, got))
        assert Path(got.run_dir) == run_dir
    record = dict(schema=SUBRUNS_SCHEMA, set=set_, seed=seed, job_dir=str(job_dir), job_id=job_id, data=str(data),
                  plan_path=plan_path, subruns=entries, second=None)
    write_new(job_dir / SUBRUNS_FILE, F.dumps_guarded(record, indent=1) + "\n")
    for e in entries:
        print(f"subrun phase {e['phase']} {e['order']:2d} {e['name']} {e['tool']} checks "
              f"{','.join(map(str, e['checks']))} run file {e['run_file']} sha256 {e['run_file_sha256']}")
    print(f"subrun phase 2 made after a_full by make-runs --part second: {' '.join(SECOND[set_])} (3-6)")
    return 0


# ----------------------------------------------------------------------------- make-runs --part second (3-6)

def steps_rows(run_dir, what):
    """step, read, B_sched and B_actual of each row of a run's s3_steps.jsonl (nothing else of it is kept)."""
    rows = read_jsonl(Path(run_dir) / "sweep" / S3.STEPS_FILE, f"{what} {S3.STEPS_FILE}")
    try:
        return [{k: r[k] for k in STEP_FIELDS} for r in rows]
    except (KeyError, TypeError):
        raise Missing(f"{what} {S3.STEPS_FILE}: a row without {', '.join(STEP_FIELDS)}") from None


def a_full_values(run_dir, T):
    """3-6 from a_full's open files only: dict(S_A, change_step, s4, points, cause, rows). NotPlanned if a_full did not
    end as planned, Stop if its batch_change_steps disagree with its rows."""
    try:
        rec = read_json(Path(run_dir) / LAUNCH_FILE, f"a_full {LAUNCH_FILE}")
    except Missing:
        raise NotPlanned("a_full has no figc_launch.json (not run)") from None
    if rec.get("status") != "finished":
        raise NotPlanned(f"a_full status {rec.get('status')}")
    try:
        rows = steps_rows(run_dir, "a_full")
        summary = S3.open_fields(read_json(Path(run_dir) / "sweep" / S3.SUMMARY_FILE, f"a_full {S3.SUMMARY_FILE}"))
    except Missing as e:
        raise NotPlanned(str(e)) from None
    if not rows or [r["step"] for r in rows] != list(range(len(rows))):
        raise NotPlanned(f"a_full {S3.STEPS_FILE} is not one row per step from 0")
    if rows[-1]["read"] + rows[-1]["B_actual"] != T:
        raise NotPlanned(f"a_full: the last row's read + B_actual is not {T}")
    S_A = len(rows)
    change = next((b["step"] for a, b in zip(rows, rows[1:]) if b["B_sched"] != a["B_sched"]), None)
    listed = summary.get("batch_change_steps")
    if not isinstance(listed, list) or (listed[0] if listed else None) != change:
        raise Stop("a_full: the first step whose B_sched changed is not the first of batch_change_steps in "
                   f"{S3.SUMMARY_FILE}")
    cause = {k: summary.get(k) for k in ("probe_status", "n_usable", "n_batch_changes")}
    return dict(S_A=S_A, change_step=change, s4=None if change is None else min(change + AFTER_CHANGE, S_A - 1),
                points=F.replay_points(rows), cause=cause, rows=rows)


def make_second(job_dir, set_, seed, data):
    job_dir = Path(job_dir)
    record = read_subruns(job_dir)
    if (record["set"], record["seed"]) != (set_, seed):
        raise Stop(f"subruns.json is of set {record['set']} seed {record['seed']}")
    if str(data) != record["data"]:
        raise Stop("--data is not the data folder of --part first")
    if record["second"] is not None or any(e["phase"] == 2 for e in record["subruns"]):
        raise Stop("phase 2 is made already")
    a_full = next((e for e in record["subruns"] if e["name"] == "a_full"), None)
    if a_full is None:
        raise Stop("subruns.json has no a_full")
    v = a_full_values(a_full["run_dir"], T_CHK)
    specs = second_table(set_, v["S_A"], v["change_step"], v["s4"], v["points"])
    new = []
    for spec in specs:
        run_dir = make_run_dir(job_dir, spec["name"], data, False)
        path = write_run_file(job_dir, spec["name"], launch_run_file(spec, job_dir, record["job_id"], seed,
                                                                      record["plan_path"]))
        got = checked(spec, path)
        assert Path(got.run_dir) == run_dir
        new.append(entry(spec, len(new) + 1, path, got))
    record["subruns"] += new
    record["second"] = {k: v[k] for k in ("S_A", "change_step", "s4", "points", "cause")}
    record["second"]["made"] = [e["name"] for e in new]
    replace_file(job_dir / SUBRUNS_FILE, F.dumps_guarded(record, indent=1) + "\n")
    change = "none" if v["change_step"] is None else v["change_step"]
    s4 = "none" if v["s4"] is None else v["s4"]
    print(f"a_full: S_A {v['S_A']}, changed step {change}, s4 {s4}, points {v['points']}")
    print(f"made {' '.join(e['name'] for e in new) or 'nothing'}")
    return 0


def read_subruns(job_dir):
    try:
        record = read_json(Path(job_dir) / SUBRUNS_FILE)
    except Missing as e:
        raise Stop(str(e)) from None
    if record.get("schema") != SUBRUNS_SCHEMA:
        raise Stop(f"{SUBRUNS_FILE} is not of schema {SUBRUNS_SCHEMA}")
    return record


def cmd_make_runs(a):
    if a.set not in SETS or SETS[a.set] != a.seed:
        raise Stop(f"set {a.set} runs with seed {SETS.get(a.set)}, not {a.seed}")
    data = os.path.abspath(a.data)
    if a.part == "first":
        return make_first(a.job_dir, a.set, a.seed, data)
    try:
        return make_second(a.job_dir, a.set, a.seed, data)
    except NotPlanned as e:
        print(f"phase 2 is not made: {e}")
        return 3


def cmd_list(a):
    record = read_subruns(a.job_dir)
    for e in sorted((e for e in record["subruns"] if e["phase"] == a.phase), key=lambda e: e["order"]):
        print(f"{e['name']} {e['tool']} {e['run_file']} {e['run_dir']}")
    return 0


def record_of(run_dir):
    """figc_launch.json or figc_plain.json of a run folder, None if neither is there."""
    for name in (LAUNCH_FILE, P.PLAIN_FILE):
        path = Path(run_dir) / name
        if path.exists():
            return read_json(path)
    return None


def cmd_status(a):
    try:
        rec = record_of(a.run_dir)
    except Missing:
        rec = dict(status="unreadable", exit_code=None)
    if rec is None:
        print("status none")
    else:
        code = rec.get("exit_code")
        print(f"status {rec.get('status')} exit {'none' if code is None else code}")
    return 0


# ----------------------------------------------------------------------------- verify: the parts (5-2)

class Check:
    """One check's verdict: fail if a reason of failure, else unconfirmed if a reason of that, else pass."""

    def __init__(self):
        self.fails, self.unconfirmed, self.counts = [], [], {}

    def fail(self, why):
        if why not in self.fails:
            self.fails.append(why)

    def unconfirm(self, why):
        if why not in self.unconfirmed:
            self.unconfirmed.append(why)

    def add(self, key, n):
        self.counts[key] = self.counts.get(key, 0) + n

    def take(self, other):
        for w in other.fails:
            self.fail(w)
        for w in other.unconfirmed:
            self.unconfirm(w)

    @property
    def verdict(self):
        return "fail" if self.fails else "unconfirmed" if self.unconfirmed else "pass"

    def as_dict(self):
        return dict(verdict=self.verdict, counts=self.counts, reasons=self.fails + self.unconfirmed)


class Sub:
    def __init__(self, e):
        self.name, self.tool, self.phase = e["name"], e["tool"], e["phase"]
        self.run_file, self.run_file_sha256, self.dir = e["run_file"], e["run_file_sha256"], Path(e["run_dir"])
        self.checks = tuple(e.get("checks") or ())
        self._rec, self._run = False, None

    @property
    def rec(self):
        """The sub-run's record, None if it has none, {"status": "unreadable"} if it cannot be read."""
        if self._rec is False:
            path = self.dir / (LAUNCH_FILE if self.tool == LAUNCH else P.PLAIN_FILE)
            try:
                self._rec = read_json(path) if path.exists() else None
            except Missing:
                self._rec = dict(status="unreadable")
        return self._rec

    @property
    def run(self):
        if self._run is None:
            self._run = read_json(self.run_file, f"the run file of {self.name}")
        return self._run

    @property
    def stop_at(self):
        return self.run["check"]["stop_at"] if self.tool == LAUNCH else self.run["stop_at"]

    def classify(self):
        """3-3: ("ok" | "fail" | "unconfirmed", the reason)."""
        rec = self.rec
        if rec is None:
            return "unconfirmed", f"subrun {self.name} not run"
        status = rec.get("status")
        if status == "unreadable":  # neither an ending of 3-3 nor a run: what it did is not known
            return "unconfirmed", f"subrun {self.name} record unreadable"
        try:
            stop = self.stop_at
        except (Missing, KeyError, TypeError):
            return "unconfirmed", f"subrun {self.name} run file unreadable"
        if (stop is None and status == "finished") or (stop is not None and status == "stopped_at"
                                                        and rec.get("stop_step") == stop):
            return "ok", None
        if status == "running":  # the process ended without its end record: the SIGTERM at the time limit
            return "unconfirmed", f"subrun {self.name} time limit"
        return "fail", f"subrun {self.name} {status}"

    def save(self, step):
        import torch
        path = self.dir / SAVES_DIR / f"step{step:06d}.pt"
        if not path.is_file():
            raise Missing(f"{self.name}: no save at step {step}")
        return torch.load(path, map_location="cpu", weights_only=True)


def need(check, subs, *names):
    """Every named sub-run ended as planned (3-3); the others' reasons go to check."""
    ok = True
    for n in names:
        sub = subs.get(n)
        kind, why = ("unconfirmed", f"subrun {n} not run") if sub is None else sub.classify()
        if kind == "fail":
            check.fail(why)
        elif kind == "unconfirmed":
            check.unconfirm(why)
        ok = ok and kind == "ok"
    return ok


def same_tensor(a, b):
    import torch
    return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape \
        and torch.equal(a, b)


def compare_saves(a, b):
    """5-2 (C4): (tensors compared, unequal, reason kinds)."""
    import torch
    why, n, bad = [], 0, 0
    if a.get("step") != b.get("step"):
        why.append("save step")
    ma, mb = a["model"], b["model"]
    if list(ma) != list(mb):
        why.append("model keys")
    else:
        for k in ma:
            n += 1
            bad += not same_tensor(ma[k], mb[k])
    oa, ob = a["optimizers"], b["optimizers"]
    if len(oa) != len(ob):
        why.append("optimizer count")
        oa = ob = []
    for x, y in zip(oa, ob):
        sx, sy = x["state"], y["state"]
        if set(sx) != set(sy) or any(set(sx[i]) != set(sy[i]) for i in sx):
            why.append("optimizer state keys")
            continue
        for i in sx:
            for key, v in sx[i].items():
                w = sy[i][key]
                if torch.is_tensor(v) or torch.is_tensor(w):
                    n += 1
                    bad += not same_tensor(v, w)
                elif json_text(v) != json_text(w):
                    why.append("optimizer state value")
        if json_text(x["param_groups"]) != json_text(y["param_groups"]):
            why.append("param_groups")
    if bad:
        why.append("save tensors")
    return n, bad, why


def same_hash(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and all(
        a.get(k) is not None and a.get(k) == b.get(k) for k in ("model", "optimizers", "all"))


def env_same(lrec, prec):
    """R1-S5 2: the plain run's env is the launcher's copy_env but for the three paths; seed and determinism equal."""
    strip = lambda e: {k: v for k, v in (e or {}).items() if k not in P.PATH_KEYS}  # noqa: E731
    return strip(lrec.get("copy_env")) == strip(prec.get("env")) and lrec.get("seed") == prec.get("seed") \
        and lrec.get("deterministic") is True and prec.get("deterministic") is True


def want_eval_steps(sub):
    """5-2: the eval steps of a launcher run that ended as planned."""
    run = sub.run
    stop = run["check"]["stop_at"]
    if run["cond"] in F.STAGE2_BATCH:
        B, K = run["batch_tokens"], run["steps"]
        steps = sorted(set(sweep.eval_steps(B, K, EVAL_TOKENS)) | set(range(0, K, F.EVAL_EVERY)))
        return [s for s in steps if stop is None or s <= stop]
    rows = steps_rows(sub.dir, sub.name)
    last = len(rows) if stop is None else stop
    if len(rows) < last or last < 1 or [r["step"] for r in rows[:last]] != list(range(last)):
        raise Missing(f"{sub.name}: {S3.STEPS_FILE} is not one row per step up to the end")
    reads = [r["read"] for r in rows[:last]] + [rows[last - 1]["read"] + rows[last - 1]["B_actual"]]
    points = S3.TokenPoints(run["tokens"], EVAL_TOKENS, True)
    out = []
    for s, read in enumerate(reads):
        due = points.due(read)  # asked once per boundary, in order, as the copy asks
        if due or s % F.EVAL_EVERY == 0:
            out.append(s)
    return out


def guarded(check, fn, *args):
    """fn(check, *args); a record missing makes the check unconfirmed, any other error too (its type only)."""
    try:
        fn(check, *args)
    except Missing as e:
        check.unconfirm(str(e))
    except Exception as e:  # noqa: BLE001 - the verdict says unconfirmed; the type only, never the text
        check.unconfirm(f"verify error {type(e).__name__}")


# ----------------------------------------------------------------------------- verify: the checks (5-3)

def check_pair(c, subs, lname, pname, step):
    if not need(c, subs, lname, pname):
        return
    l, p = subs[lname], subs[pname]
    if not env_same(l.rec, p.rec):
        c.fail(f"{lname} env")
    if l.stop_at is not None and not same_hash(l.rec.get("state_sha256"), p.rec.get("state_sha256")):
        c.fail(f"{lname} state hash")
    n, bad, why = compare_saves(l.save(step), p.save(step))
    c.add("tensors", n)
    c.add("unequal", bad)
    for w in why:
        c.fail(f"{lname} {w}")


def check_evals(c, subs):
    """The eval steps of every launcher run of the set that ended as planned (the others are in their own checks)."""
    for sub in subs.values():
        if sub.tool != LAUNCH or sub.classify()[0] != "ok":
            continue
        got = read_json(sub.dir / EVALS_FILE, f"{sub.name} {EVALS_FILE}").get("eval_steps")
        c.add("eval_runs", 1)
        if got != want_eval_steps(sub):
            c.fail(f"{sub.name} eval steps")


def check_1(set_, subs, pairs):
    c = Check()
    if set_ == "main":
        for lname, pname, step in PAIRS_1:
            one = Check()
            guarded(one, check_pair, subs, lname, pname, step)
            pairs[lname] = one
            c.take(one)
            for k, v in one.counts.items():
                c.add(k, v)
            c.add("pairs", 1)
    guarded(c, check_evals, subs)
    return c


def scaled_counts(x, y, f):
    """(elements, unequal outside the subnormal range, subnormal, unequal there): y against x f (D4 1)."""
    import torch
    if not (torch.is_tensor(x) and torch.is_tensor(y)) or x.dtype != y.dtype or x.shape != y.shape:
        n = x.numel() if torch.is_tensor(x) else 1
        return n, n, 0, 0
    want = x * f  # a power of 2: exact unless the exact product is below the normal range
    differ = want != y
    exact = x.to(torch.float64) * f
    sub = (exact != 0) & (exact.abs() < torch.finfo(x.dtype).tiny)
    return want.numel(), int((differ & ~sub).sum()), int(sub.sum()), int((differ & sub).sum())


def eps_span_counts(pa, pb, exp_avg_sq, beta2, eps, f):
    """D4 3 for one AdamW parameter after step 1: (elements, unequal, unequal outside the span), the span being
    sqrt(v hat) < 2 2^24 eps_eff on stage 2's side, v hat = exp_avg_sq / (1 - beta2) in float64 and eps_eff =
    eps max(1, 1/c): outside it eps cannot change the rounded AdamW step between the two copies."""
    import torch
    span = EPS_SPAN * eps * max(1.0, float(1 / Fraction(f)))
    vhat = exp_avg_sq.to(torch.float64) / (1 - beta2)
    differ = pa != pb
    return pa.numel(), int(differ.sum()), int((differ & ~(vhat.sqrt() < span)).sum())


def opt_pair(save):
    opts = save["optimizers"]
    if len(opts) != 2 or not all("exp_avg" in s for s in opts[0]["state"].values()) \
            or not all("momentum" in s for s in opts[1]["state"].values()) or len(opts[1]["param_groups"]) != 1:
        raise Missing("the optimizers are not AdamW then MuonH")
    return opts


def adamw_keys(model_sd, groups):
    """[[model key per parameter] per AdamW group]: embed.weight, proj.weight and the vectors in model order (the copy's
    groups; the rotary buffers are not parameters), as track3_muonh_s3_check.adamw_keys."""
    params = [k for k in model_sd if ".rotary." not in k]
    keys = [["embed.weight"], ["proj.weight"], [k for k in params if model_sd[k].ndim < 2]]
    if [len(g["params"]) for g in groups] != [len(k) for k in keys]:
        raise Missing("the AdamW groups are not the copy's three")
    return keys


def check_2_one(c, key, f, s2, s3, closed):
    import torch
    a, b = s2.save(1), s3.save(1)
    (aa, am), (ba, bm) = opt_pair(a), opt_pair(b)
    c_float = float(f)
    # 1. the moments
    n = unequal = subn = subn_unequal = 0
    if set(aa["state"]) != set(ba["state"]) or set(am["state"]) != set(bm["state"]):
        raise Missing(f"{key}: the optimizer states have other indices")
    for i, s in aa["state"].items():
        for k, mul in (("exp_avg", c_float), ("exp_avg_sq", c_float * c_float)):
            r = scaled_counts(s[k], ba["state"][i][k], mul)
            n, unequal, subn, subn_unequal = n + r[0], unequal + r[1], subn + r[2], subn_unequal + r[3]
    for i, s in am["state"].items():
        r = scaled_counts(s["momentum"], bm["state"][i]["momentum"], c_float)
        n, unequal, subn, subn_unequal = n + r[0], unequal + r[1], subn + r[2], subn_unequal + r[3]
    c.add(f"{key}_moment_elements", n)
    c.add(f"{key}_moment_unequal", unequal)
    c.add(f"{key}_moment_subnormal", subn)
    c.add(f"{key}_moment_subnormal_unequal", subn_unequal)
    if unequal:
        c.fail(f"{key} moment scale")
    # 2. MuonH's matrices
    ma, mb = a["model"], b["model"]
    if list(ma) != list(mb):
        raise Missing(f"{key}: the models have other keys")
    mats = [k for k in ma if k.startswith("blocks.") and ma[k].ndim == 2]
    bad = sum(not same_tensor(ma[k], mb[k]) for k in mats)
    c.add(f"{key}_matrices", len(mats))
    c.add(f"{key}_matrices_unequal", bad)
    if bad or not mats:
        c.fail(f"{key} matrix parameter")
    # 3. AdamW's parameters within eps's span on stage 2's side
    elems = differ_n = outside = 0
    for g, names in zip(aa["param_groups"], adamw_keys(ma, aa["param_groups"])):
        for idx, k in zip(g["params"], names):
            pa, pb, v = ma[k], mb[k], aa["state"][idx]["exp_avg_sq"]
            if v.shape != pa.shape or pb.shape != pa.shape:
                raise Missing(f"{key}: an AdamW state is not its parameter's shape")
            r = eps_span_counts(pa, pb, v, float(g["betas"][1]), float(g["eps"]), f)
            elems, differ_n, outside = elems + r[0], differ_n + r[1], outside + r[2]
    c.add(f"{key}_adamw_elements", elems)
    c.add(f"{key}_adamw_unequal", differ_n)
    c.add(f"{key}_adamw_outside_eps_span", outside)
    c.counts[f"{key}_adamw_unequal_fraction"] = differ_n / elems if elems else None
    if outside:
        c.fail(f"{key} adamw parameter outside the eps span")
    # 4. param_groups and the steps
    for oa, ob in ((aa, ba), (am, bm)):
        if len(oa["param_groups"]) != len(ob["param_groups"]):
            c.fail(f"{key} param_groups")
            continue
        for ga, gb in zip(oa["param_groups"], ob["param_groups"]):
            for k in GROUP_EQUAL:
                if json_text(ga.get(k)) != json_text(gb.get(k)):
                    c.fail(f"{key} param_groups {k}")
    for ga, gb in zip(aa["param_groups"], ba["param_groups"]):
        if ga.get("lr") != gb.get("lr") or ga.get("initial_lr") != gb.get("initial_lr"):
            c.fail(f"{key} adamw lr")
    ga, gb = am["param_groups"][0], bm["param_groups"][0]
    for k in ("lr", "initial_lr"):
        la, lb = float(ga[k]), float(gb[k])
        delta = abs(lb - la) / abs(la) if la else float("inf")
        c.counts[f"{key}_muonh_{k}_delta"] = delta
        if f == Fraction(1, 4) and lb != la:
            c.fail(f"{key} muonh {k}")
        if f == Fraction(1, 2) and not 0 < delta < LR_DELTA_MAX:
            c.fail(f"{key} muonh {k} delta")
    for name, oa, ob in (("adamw", aa, ba), ("muonh", am, bm)):
        for i, s in oa["state"].items():
            if ("step" in s) != ("step" in ob["state"][i]):
                c.fail(f"{key} {name} state step")
            elif "step" in s and not (same_tensor(s["step"], ob["state"][i]["step"])
                                      or (not torch.is_tensor(s["step"]) and s["step"] == ob["state"][i]["step"])):
                c.fail(f"{key} {name} state step")
    # 5. recorded only: step 250 (E11); the relative differences go to the closed file
    try:
        a2, b2 = s2.save(DET_STEP), s3.save(DET_STEP)
    except Missing:
        c.counts[f"{key}_step{DET_STEP}_unequal"] = None
        return
    unequal_250, rel = {}, {}
    for k, x in a2["model"].items():
        y = b2["model"].get(k)
        if not torch.is_tensor(y) or y.shape != x.shape:
            unequal_250[k] = None
            continue
        d = (y.to(torch.float64) - x.to(torch.float64)).abs()
        unequal_250[k] = int((x != y).sum())
        rel[k] = float((d / x.to(torch.float64).abs().clamp(min=1e-300)).max()) if x.numel() else 0.0
    c.counts[f"{key}_step{DET_STEP}_unequal"] = unequal_250
    closed[key] = dict(step=DET_STEP, rel_max=rel)


def check_2(subs, closed):
    c = Check()
    for key, f, n2, n3 in PAIRS_2:
        if need(c, subs, n2, n3):
            guarded(c, check_2_one, key, f, subs[n2], subs[n3], closed)
    return c


def check_3(set_, seed, subs):
    c = Check()
    guarded(c, check_3_body, set_, seed, subs)
    return c


def check_3_body(c, set_, seed, subs):
    seen = {}
    for sub in subs.values():
        rec = sub.rec if sub.tool == LAUNCH else None
        if rec is None or rec.get("seed") != seed or rec.get("init_weights_sha256") is None:
            continue
        stage = 3 if rec["run"]["cond"] in F.STAGE3_CONDS else 2
        seen.setdefault(rec["init_weights_sha256"], []).append(stage)
    stages = [s for v in seen.values() for s in v]
    c.counts.update(runs=len(stages), stage2=stages.count(2), stage3=stages.count(3), values=len(seen))
    if len(seen) > 1:
        c.fail("init_weights_sha256 differs")
    if not stages:
        c.unconfirm("no run with the initial weights' hash")
    elif set_ == "main":
        for s in (2, 3):
            if s not in stages:
                c.unconfirm(f"no stage {s} run")


def cause_text(cause):
    ps = cause.get("probe_status") or {}
    return ("no batch change: probe_status " + " ".join(f"{k} {ps.get(k)}" for k in ("ok", "invalid", "no_estimate",
                                                                                     "error"))
            + f", n_usable {cause.get('n_usable')}, n_batch_changes {cause.get('n_batch_changes')}")


def check_4_body(c, subs, values):
    if not need(c, subs, "a_full"):
        return
    try:
        v = a_full_values(subs["a_full"].dir, T_CHK)
    except (NotPlanned, Stop) as e:
        c.fail(f"a_full records: {e}")
        return
    values.update({k: v[k] for k in ("S_A", "change_step", "s4", "points", "cause")})
    c.counts.update(S_A=v["S_A"], change_step=v["change_step"], s4=v["s4"])
    if v["change_step"] is None:
        c.unconfirm(cause_text(v["cause"]))
        return
    if not need(c, subs, "a_after", "replay_tied"):
        return
    a, r = subs["a_after"], subs["replay_tied"]
    if a.stop_at != v["s4"] or r.stop_at != v["s4"]:
        c.fail("the stop step is not s4")
        return
    rows = steps_rows(a.dir, "a_after")
    c.add("rows", v["s4"])
    if rows[:v["s4"]] != v["rows"][:v["s4"]] or len(rows) < v["s4"]:
        c.fail("a_after batches")
    if not same_hash(a.rec.get("state_sha256"), r.rec.get("state_sha256")):
        c.fail("state hash")


def check_4(subs, values):
    c = Check()
    guarded(c, check_4_body, subs, values)
    return c


def lr_rows(sub):
    path = sub.dir / LR_FILE
    return read_jsonl(path, f"{sub.name} {LR_FILE}") if path.exists() else None


def check_5_body(c, subs):
    if need(c, subs, "bbar_n0", "bbar_n0_off"):
        on, off = subs["bbar_n0"], subs["bbar_n0_off"]
        if not same_hash(on.rec.get("state_sha256"), off.rec.get("state_sha256")):
            c.fail("bbar_n0 state hash")
        rows = lr_rows(on)
        if rows is None or [r.get("step") for r in rows] != list(range(on.stop_at)):
            c.fail("bbar_n0 lr rows")
        if lr_rows(off) is not None:
            c.fail("bbar_n0_off has lr rows")
        c.add("n0_lr_rows", len(rows or []))
    if need(c, subs, "bbar_full", "replay_full"):
        b, r = subs["bbar_full"], subs["replay_full"]
        S = b.run["steps"]
        rb, rr = lr_rows(b), lr_rows(r)
        if r.run["steps"] != S:
            c.fail("bbar_full and replay_full have other steps")
        for name, rows in (("bbar_full", rb), ("replay_full", rr)):
            if rows is None or [x.get("step") for x in rows] != list(range(S)):
                c.fail(f"{name} lr rows")
        if rb is not None and rr is not None:
            unequal = sum(json_text(x) != json_text(y) for x, y in zip(rb, rr)) + abs(len(rb) - len(rr))
            c.add("full_lr_rows", min(len(rb), len(rr)))
            c.add("full_lr_rows_unequal", unequal)
            if unequal:
                c.fail("lr rows differ")
        if b.rec.get("bbar") is None or json_text(b.rec.get("bbar")) != json_text(r.rec.get("bbar")):
            c.fail("bbar values")


def check_5(subs):
    c = Check()
    guarded(c, check_5_body, subs)
    return c


def rot_problems(run_dir):
    """3-5 and 5-3 check 6 (2): rot_map.json by the rule, and every link's realpath."""
    m = read_json(Path(run_dir) / ROT_MAP)
    links, data = m.get("links"), m.get("data")
    if m.get("schema") != ROT_SCHEMA or m.get("k") != SHIFT_K or not isinstance(links, dict) or not data:
        return ["rot_map form"]
    try:
        want = rotated_links(sorted(links), SHIFT_K)
    except Stop:
        return ["rot_map shards"]
    why = []
    if links != want:
        why.append("rot_map rule")
    folder = Path(run_dir) / "data" / "fineweb10B"
    if sorted(os.listdir(folder)) != sorted(links):
        why.append("rot folder entries")
    elif any(os.path.realpath(folder / n) != os.path.realpath(Path(data) / t) for n, t in links.items()):
        why.append("rot link")
    return why


def eval_rows(sub):
    """Check 6 (3): the eval rows' step, tokens and val_loss of a closed metrics.jsonl, compared and never shown."""
    rows = read_jsonl(sub.dir / "sweep" / "metrics.jsonl", f"{sub.name} metrics.jsonl")
    return [{k: r.get(k) for k in EVAL_FIELDS} for r in rows if r.get("kind") == "eval"]


def check_6_body(c, subs, pairs):
    a300 = pairs.get("a_300")
    if a300 is None:
        c.unconfirm("a_300 pair not compared")
    elif a300.verdict == "fail":
        c.fail("a_300 pair (shift 0)")
    elif a300.verdict == "unconfirmed":
        c.unconfirm("a_300 pair (shift 0)")
    if not need(c, subs, "shift_k", "shift_rot_plain"):
        return
    k, p = subs["shift_k"], subs["shift_rot_plain"]
    if not env_same(k.rec, p.rec):
        c.fail("shift env")
    if not same_hash(k.rec.get("state_sha256"), p.rec.get("state_sha256")):
        c.fail("shift state hash")
    n, bad, why = compare_saves(k.save(k.stop_at), p.save(p.stop_at))
    c.add("tensors", n)
    c.add("unequal", bad)
    for w in why:
        c.fail(f"shift {w}")
    if k.rec.get("start_shard") != SHIFT_K or not F._is_int(k.rec.get("n_T")):
        c.fail("shift_k start_shard or n_T")
    for w in rot_problems(p.dir):
        c.fail(w)
    ek, ep = eval_rows(k), eval_rows(p)
    for s in SHIFT_EVAL_STEPS:
        a, b = [r for r in ek if r["step"] == s], [r for r in ep if r["step"] == s]
        c.add("eval_rows", 1)
        if len(a) != 1 or len(b) != 1:
            c.fail(f"eval row at step {s} missing")
        elif json_text(a[0]) != json_text(b[0]):
            c.fail(f"eval row at step {s} differs")


def check_6(subs, pairs):
    c = Check()
    guarded(c, check_6_body, subs, pairs)
    return c


def summary_code(checks, subs):
    verdicts = [c.verdict for c in checks.values()]
    if "fail" in verdicts:
        return 1
    if "unconfirmed" in verdicts or any(s.classify()[0] != "ok" for s in subs.values()):
        return 2
    return 0


def verify(job_dir, tree_changed=None):
    """(dcheck.json's body without the job's fields, the closed record, exit code)."""
    record = read_subruns(job_dir)
    set_, seed = record["set"], record["seed"]
    subs = {e["name"]: Sub(e) for e in record["subruns"]}
    pairs, values, closed = {}, {}, {}
    checks = {}
    for n in CHECKS[set_]:
        if n == 1:
            checks[n] = check_1(set_, subs, pairs)
        elif n == 2:
            checks[n] = check_2(subs, closed)
        elif n == 3:
            checks[n] = check_3(set_, seed, subs)
        elif n == 4:
            checks[n] = check_4(subs, values)
        elif n == 5:
            checks[n] = check_5(subs)
        else:
            checks[n] = check_6(subs, pairs)
        # 3-3 for every sub-run the table gives this check, also those the check's own parts do not compare
        need(checks[n], subs, *(s.name for s in subs.values() if n in s.checks))
    if tree_changed is not None:
        for c in checks.values():
            c.fails, c.unconfirmed = [], ["tree changed"]
    code = summary_code(checks, subs)
    rows = []
    for s in subs.values():
        rec = s.rec or {}
        rows.append(dict(name=s.name, tool=s.tool, phase=s.phase, run_file_sha256=s.run_file_sha256,
                         status=rec.get("status"), exit_code=rec.get("exit_code"),
                         start_time=rec.get("start_time"), end_time=rec.get("end_time")))
    body = dict(set=set_, seed=seed, subruns=rows, a_full=values or None,
                checks={str(n): c.as_dict() for n, c in checks.items()},
                verdict={0: "pass", 1: "fail", 2: "unconfirmed"}[code], exit_code=code)
    return body, closed, code


def cmd_verify(a):
    for path in (a.out, a.closed_out):
        if os.path.lexists(path):
            raise Stop(f"{path} exists; it is not overwritten")
    try:
        versions = json.loads(a.versions)
    except ValueError:
        raise Stop("--versions is not JSON") from None
    start = now_text()
    body, closed, code = verify(a.job_dir, a.tree_changed)
    out = dict(schema=OUT_SCHEMA, job_id=a.job_id, job_name=a.job_name, commit=a.commit,
               hostname=socket.gethostname(), gpu=a.gpu, versions=versions, start_time=start, end_time=now_text(),
               tree_changed=a.tree_changed, code_sha256={n: F.sha256_file(SCRIPTS / n) for n in CODE_FILES}, **body)
    write_new(a.out, F.dumps_guarded(out, indent=1) + "\n")
    write_new(a.closed_out, F.dumps_closed(dict(schema=CLOSED_OUT_SCHEMA, job_id=a.job_id, check_2=closed),
                                           indent=1) + "\n", mode=0o600)
    print(f"dcheck job {a.job_id} {a.job_name} set {body['set']} commit {a.commit}")
    for n, c in body["checks"].items():
        counts = " ".join(f"{k} {v}" for k, v in c["counts"].items() if not isinstance(v, (dict, list)))
        reasons = f" reasons: {'; '.join(c['reasons'])}" if c["reasons"] else ""
        print(f"check {n} {c['verdict']} {counts}{reasons}".rstrip())
    print(f"dcheck verdict {body['verdict']} exit {code} ({a.out})")
    return code


# ----------------------------------------------------------------------------- the command line

def parser():
    p = argparse.ArgumentParser(prog="track3_figc_dcheck.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-runs")
    m.add_argument("--job-dir", required=True)
    m.add_argument("--set", required=True, choices=tuple(SETS))
    m.add_argument("--seed", required=True, type=int)
    m.add_argument("--part", required=True, choices=("first", "second"))
    m.add_argument("--data", required=True)
    li = sub.add_parser("list")
    li.add_argument("--job-dir", required=True)
    li.add_argument("--phase", required=True, type=int, choices=(1, 2, 3))
    st = sub.add_parser("status")
    st.add_argument("--run-dir", required=True)
    v = sub.add_parser("verify")
    for name in ("--job-dir", "--out", "--closed-out", "--job-id", "--job-name", "--commit", "--gpu", "--versions"):
        v.add_argument(name, required=True)
    v.add_argument("--tree-changed", default=None)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return dict(**{"make-runs": cmd_make_runs, "list": cmd_list, "status": cmd_status,
                       "verify": cmd_verify})[a.cmd](a)
    except Stop as e:
        print(f"figc_dcheck: stopped: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
