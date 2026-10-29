"""Ledger records of exp03 stream M stage 2 (spec 11-3b sec. 4, 5 and 8, todo/todo9.md "段階2：推定量の検証").
Standard library only, so that the login node can read them too. scripts/track3_muonh_ledger.py (stage 0),
track3_sweep_ledger.py and track3_ledger.py are imported, not changed, and their constants are only read: stage 0's B,
K, roles and glob are fixed there, so stage 2's ledgers are written and read here only (as the time job's).

One job runs one run (TODO8's way). One run = one ledger, $PROJECT/ledger/runs/<run_id>.json, run_id
    exp03-step5-muonh-s2_lr_mu<level>_x<mult>_B<batch tokens>_K<steps>_j<jobid>      role lr: the 1x LR runs, a rerun
    exp03-step5-muonh-s2_<sweep|repro>_mu<level>_B<batch tokens>_K<steps>_j<jobid>   the K rule's runs, A7's runs
(level 0929, 0950 or 0975; mult 0500, 0707, 1000, 1414 or 2000, the settings of track3_muonh_hparams.STAGE2); the job
is exp03-todo9-s2-<role>-mu<level>[-x<mult>]-B<batch tokens>-K<steps> (the multiplier for lr only; the rerun of run 1
is exp03-todo9-s2-rerun1) and its run directory $PROJECT/runs/exp03/<job name>_j<jobid>/<role>/. Neither the run_id
nor the glob matches stage 0's (track3_muonh_ledger.RUN_ID, load_all) or the time job's.
Sec. 4, the runs (start refuses any other):
    lr     1x, K 3250, setting s2_mu<level>_x<mult>, 8 saves; the base level (0950) x 1/sqrt2, x sqrt2 (decision 31's
           x1/2, x2) with the probe and the training record (MUONH_PROBE=grid, MUONH_TRAIN_CBS=grid), the other levels
           x 1/sqrt2, x1, x sqrt2 (x1/2, x2) with the NS record only (MUONH_NS=grid); x1 of the base level is run 1
    lr     --rerun-of <run_id>: the rerun of a base-level LR run (decisions 14-4, 43-9): its setting and records, no
           saves (run 1's rerun: setting dang)
    sweep  --plan <json>: a run of the K rule from the plan's submit list (scripts/track3_muonh_s2_plan.py), its
           setting from there, every MUONH_* off, no saves
    repro  --plan <json>: a run of A7 from the plan's submit list, the same K and setting as the run it repeats
Every run: SWEEP_RECORD=1, MUONH_CBS_DETERMINISM=keep, the normal mode, an eval every 65,536,000 tokens.
Routes (as stage 0's and the time job's of the same name):
    run-id     --role --level [--mult] --batch --K --job-id
    job-name   --role --level [--mult] --batch --K [--rerun-of <run_id>]
    cap-h      --role --level --batch --K [--rerun-of <run_id>]: ceil((1.3 T + 900) / 3600) h (sec. 8)
    env        --role --level [--mult] --batch --K [--plan <json>] [--rerun-of <run_id>]: the run's settings as K=V
               lines, the ones the job exports (start checks the same)
    precheck   --role --level [--mult] --batch --K [--rerun-of] [--retry-of <job>]: the code's SHA-256 (CODE_FILES_S2)
               equals that of every stage-2 ledger that is not invalid; no complete and no running run of the same role,
               level, multiplier, batch and K (a rerun is counted apart); a failed or stopped one makes --retry-of
               required, naming the latest; a run whose val loss was NaN or Inf (diverged) is not retried
    start      ... --env K=V ...: the protocol 13.2 fields and those of sec. 5; refused if the precheck fails, the
               settings are not sec. 4's, or (sweep, repro) the run is not in the plan's submit list or the plan's
               SHA-256 is not --plan-sha256
    finish     --run-id <id> --torchrun-exit <code> [--stopped-cap] [--stopped] | --not-started: complete, failed or
               stopped from the Track 3 log (finish_path), hparams_match and diverged (a NaN or Inf val loss)
    record     --run-id <id> [--check-exit ...] [--blind-exit ...] [--tree-clean-at-end ...]: each written once
    close      --run-id <id>: <run dir>/closed.tgz of the closed files of SWEEP_OUT and its SHA-256 (as stage 0)
    latest     --role --level [--mult] --batch --K [--rerun-of]: the latest ledger of that run that is not invalid
    invalidate <run_id> --reason <text>; add-note --run-id <id> --text <text>
    status     [--stage s2]: run_id, status, job, level, multiplier, batch, K, the exit codes, elapsed, wandb_deferred
               and diverged of each stage-2 run; never a val loss (decision 46-6: before commit 3 people see this only)
    upload-deferred [--dry-run]: after git fetch origin, only if origin/main's todo9.md has commit 3's heading line, the
               ledgers with wandb_deferred true go to W&B (upload_track3_muonh_wandb.py, the run's s2_check.json
               attached); wandb_deferred false and the time after each upload
Routes that the job and the submit use besides (spec 11-3b sec. 8 names what they check, not the route):
    marks      [--no-fetch]: git fetch origin, then origin/main's hash and whether its todo9.md has the headings of
               commit 2 and commit 3 (decisions 28, 44); the working tree's todo9.md is never read
    plan-read  --plan <json> [--lr-level <level>] [--rerun <run_id>]: the checks of the submit's plan (the ledgers and
               origin/main are those the plan was made from; sweep runs or batches other than 1x only after commit 2),
               then its submit list with the W&B deferral; --lr-level prints that level's LR state, --rerun checks a
               rerun (the base level's selected LR run with more than 2 invalid probe points at an LR multiplier of at
               least 0.1)
    job-info   --job-id <job>: the run of a stage-2 job, for the submit's retry (its plan and wandb_deferred are the
               retry's, revision 1 item 1)

No ledger field holds an estimate, a squared gradient norm or the text of a reason (decision 12): every write refuses a
record with a key of track3_muonh_ledger.CLOSED_KEYS at any depth (its write), and the W&B upload checks the same.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import (  # noqa: E402
    LedgerError, check_required, now_text, parse_versions, read_ledger, sha256_file,
)

REPO = SL.REPO
EXPERIMENT, TODO, STAGE = "exp03", "todo9", "s2"
GROUP = "exp03-step5-muonh-s2"
ROLES = ("lr", "sweep", "repro")
JOB_PREFIX = "exp03-todo9-s2-"
RERUN1_JOB = "exp03-todo9-s2-rerun1"
B1, K1 = 524288, 3250  # the 1x LR runs (sec. 4)
LEVELS, MULTS = HP.LEVELS, HP.MULTS
BASE_LEVEL, BASE_MULT = HP.BASE_LEVEL, HP.BASE_MULT
LR_MULTS = ("0707", "1000", "1414")  # decision 14-2
OUTER = {"0707": "0500", "1414": "2000"}  # decision 31: the one step outside an edge
INSIDE = (131072, 262144, 524288, 1048576, 2097152)  # 1/4x-4x (decision 29-1)
OUTSIDE = (65536, 4194304, 8388608)  # 1/8x, 8x, 16x (decisions 43-15, 45)
BATCHES = tuple(sorted(INSIDE + OUTSIDE))
# Run 1 of stage 0 is the base level's x1 at 1x (decisions 17-3, 42-6); its ledger is read, never written
RUN1 = "exp03-step5-muonh-s0_dang_B524288_K3250_j49993242"
RUN_ID_LR = re.compile(rf"^{GROUP}_lr_mu(?P<level>0929|0950|0975)_x(?P<mult>0500|0707|1000|1414|2000)"
                       r"_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)$")
RUN_ID_KR = re.compile(rf"^{GROUP}_(?P<role>sweep|repro)_mu(?P<level>0929|0950|0975)"
                       r"_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_j(?P<job>[0-9]+)$")
JOB_NAME = re.compile(r"^exp03-todo9-s2-(?P<role>lr|sweep|repro)-mu(?P<level>[0-9]{4})(?:-x(?P<mult>[0-9]{4}))?"
                      r"-B(?P<batch>[0-9]+)-K(?P<steps>[0-9]+)$")
# Sec. 5: compared by the precheck (CODE_FILES_S2) and recorded only (RECORDED_FILES_S2)
CODE_FILES_S2 = (ML.COPY, "scripts/track3_sweep_common.py", ML.TABLE_FILE, ML.CBS_FILE, "scripts/track3_cbs_probe.py",
                 "scripts/track3_cbs_estimators.py", ML.ORIG, "scripts/track3_muonh_blind_check.py",
                 "scripts/track3_muonh_s2_check.py", "scripts/track3_muonh_check.py")  # revision 1 item 5: s2_check's
RECORDED_FILES_S2 = ("scripts/track3_muonh_s2_ledger.py", "scripts/track3_muonh_s2_plan.py",
                     "scripts/upload_track3_muonh_wandb.py", "experiments/exp03_track3_baseline/todo9_s2_run.sbatch",
                     "experiments/exp03_track3_baseline/todo9_s2_submit.sh")
# Sec. 5: run 1 counts if these are the stage-2 ledgers' (the table is not compared: it changed in 11-3a and 11-3b)
RUN1_SAME = (ML.COPY, "scripts/track3_sweep_common.py", ML.CBS_FILE, "scripts/track3_cbs_probe.py",
             "scripts/track3_cbs_estimators.py", ML.ORIG)
PATH_KEYS = ("SWEEP_SAVE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
RESULT_FIELDS = ("check_exit", "check_path", "blind_exit", "blind_path", "blind_gate_ok", "tree_clean_at_end")
RETRYABLE = ("failed", "stopped")
NOT_STARTED = ("USR1 (300 s before the time limit) came after the ledger's start and before the copy was started; the "
               "copy was not run (spec 11-3b sec. 8, as spec 11-3a revision 1 item 2)")
# Decisions 28 and 44: the headings that commit 2 and commit 3 add at the end of todo9.md, at the start of a line
TODO9 = "experiments/exp03_track3_baseline/todo/todo9.md"
COMMIT2, COMMIT3 = "### 段階2 commit 2：", "### 段階2 commit 3："
REMOTE, BRANCH = "origin", "main"

# Sec. 8 (decisions 34, 46-5): T in seconds of one job, cap ceil((1.3 T + 900) / 3600) h, SU twice the cap (H100).
# t(B): the time job's table (todo9.md time job's result: job 50010779, time_table.json SHA-256 90207c4a...2bcc),
# outside 1/4x-4x the log-log extrapolation from the two neighbours [extrapolated]
T_STEP = {131072: Fraction("0.297"), 262144: Fraction("0.561"), 524288: Fraction("1.096"),
          1048576: Fraction("2.159"), 2097152: Fraction("4.274")}
T_STEP[65536] = T_STEP[131072] ** 2 / T_STEP[262144]
T_STEP[4194304] = T_STEP[2097152] ** 2 / T_STEP[1048576]
T_STEP[8388608] = T_STEP[4194304] ** 2 / T_STEP[2097152]
EVAL_START_S = 410  # rec37's seconds outside its clock (evals and the start), in proportion to K x B / REF_TOKENS
RECORD_BASE_S = 25 * (Fraction("57.5") + Fraction("20.4"))  # the base level's lr: 25 probes and training records
RECORD_OTHER_S = 25 * 10  # the other levels' lr: 25 NS records
SAVE_S = 8 * 4  # 8 saves
STAGE_LIMIT_SU = 300  # decision 46-5; run 1's rerun counts in stage 0's 20 SU (decision 17-3)
SAVE_BYTES = 1_500_000_000  # decision 16-6: the job needs more than 8 x 1.5 GB free
SAVE_JOB_BYTES = 12_000_000_000  # decision 43-13: the submit needs more than 12 GB per job with saves


# ----------------------------------------------------------------------------- names, caps, settings

def check_level(level):
    if level not in LEVELS:
        raise LedgerError(f"unknown level {level!r} (only {', '.join(LEVELS)})")


def check_mult(mult):
    if mult not in MULTS:
        raise LedgerError(f"unknown multiplier {mult!r} (only {', '.join(MULTS)})")


def check_run(role, level, mult, batch, steps):
    """The parts of a run's name; mult is the lr runs' only."""
    if role not in ROLES:
        raise LedgerError(f"unknown role {role!r} (only {', '.join(ROLES)})")
    check_level(level)
    if role == "lr":
        check_mult(mult)
    elif mult is not None:
        check_mult(mult)
    if batch not in BATCHES:
        raise LedgerError(f"batch tokens {batch!r} are not a batch of stage 2 ({', '.join(map(str, BATCHES))})")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise LedgerError(f"K must be a positive integer, not {steps!r}")


def run_id(role, level, mult, batch, steps, job):
    check_run(role, level, mult, batch, steps)
    job = str(job)
    if not re.fullmatch(r"[0-9]+|<jobid>", job):
        raise LedgerError(f"the job id must be digits, not {job!r}")
    lr = f"_x{mult}" if role == "lr" else ""
    rid = f"{GROUP}_{role}_mu{level}{lr}_B{batch}_K{steps}_j{job}"
    if len(rid) > ML.MAX_ID:
        raise LedgerError(f"run_id {rid} has {len(rid)} characters, at most {ML.MAX_ID}")
    return rid


def parse_run_id(rid):
    """dict(role, level, mult (lr only, else None), batch, K, job) of a stage-2 run_id, or None."""
    m = RUN_ID_LR.match(rid)
    if m:
        return dict(role="lr", level=m["level"], mult=m["mult"], batch=int(m["batch"]), K=int(m["steps"]),
                    job=m["job"])
    m = RUN_ID_KR.match(rid)
    if m:
        return dict(role=m["role"], level=m["level"], mult=None, batch=int(m["batch"]), K=int(m["steps"]),
                    job=m["job"])
    return None


def job_name(role, level, mult, batch, steps, rerun_of=None):
    check_run(role, level, mult, batch, steps)
    if rerun_of == RUN1:
        return RERUN1_JOB
    lr = f"-x{mult}" if role == "lr" else ""
    return f"{JOB_PREFIX}{role}-mu{level}{lr}-B{batch}-K{steps}"


def run_seconds(role, level, batch, steps, rerun=False):
    """T of sec. 8: K t(B) + 410 K B / 1,703,936,000 + the records of an lr run + 8 x 4 s with saves."""
    check_run(role, level, BASE_MULT, batch, steps)
    t = steps * T_STEP[batch] + EVAL_START_S * Fraction(steps * batch, HP.REF_TOKENS)
    if role == "lr":
        t += RECORD_BASE_S if level == BASE_LEVEL else RECORD_OTHER_S
        if not rerun:
            t += SAVE_S
    return t


def cap_hours(role, level, batch, steps, rerun=False):
    """ceil((1.3 T + 900) / 3600), in fractions so that a whole hour is not rounded the wrong way."""
    x = (Fraction(13, 10) * run_seconds(role, level, batch, steps, rerun) + 900) / 3600
    return -(-x.numerator // x.denominator)


def setting_for(level, mult, batch):
    """The setting of a level, multiplier and batch (sec. 3, 4): the base level's x1 is dang and dang_interp inside
    1/4x-4x and s2_mu0950_x1000 outside; any other is s2_mu<level>_x<mult>."""
    check_level(level)
    check_mult(mult)
    if (level, mult) == (BASE_LEVEL, BASE_MULT):
        if batch in HP.INTERP["dang_interp"]:
            setting = "dang_interp"
        elif batch in HP.TABLE["dang"]:
            setting = "dang"
        else:
            setting = f"s2_mu{level}_x{mult}"
    else:
        setting = f"s2_mu{level}_x{mult}"
    try:
        HP.hparams(setting, batch)
    except SystemExit as e:
        raise LedgerError(str(e)) from None
    return setting


def method_of(setting):
    if setting == "dang":
        return "muonh_dang_tuned"
    if setting == "dang_interp":
        return "muonh_dang_interp"
    return "muonh_s2"


def read_plan(path):
    try:
        plan = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise LedgerError(f"the plan {path} cannot be read ({type(e).__name__}: {e})") from None
    if not isinstance(plan, dict) or not isinstance(plan.get("submit"), list):
        raise LedgerError(f"{path} is not an output of track3_muonh_s2_plan.py (no submit list)")
    return plan


def plan_entry(plan_path, role, level, batch, steps):
    """The entry of the plan's submit list for this run; LedgerError if there is none."""
    plan = read_plan(plan_path)
    found = [e for e in plan["submit"] if (e.get("role"), e.get("level"), e.get("batch_tokens"),
                                           e.get("train_steps")) == (role, level, batch, steps)]
    if len(found) != 1:
        raise LedgerError(f"the plan {plan_path} has {len(found)} entries of {role} level {level} B {batch} K {steps} "
                          "in its submit list (1 expected)")
    return found[0]


def original_of(ledger_dir, rerun_of):
    """(ledger, setting, mult) of the run a rerun repeats: run 1, or a base-level LR run of stage 2 (not a rerun)."""
    if rerun_of == RUN1:
        rec = read_ledger(ML.ledger_path(ledger_dir, RUN1))
        return rec, "dang", BASE_MULT
    p = parse_run_id(rerun_of or "")
    if p is None or p["role"] != "lr" or (p["level"], p["batch"], p["K"]) != (BASE_LEVEL, B1, K1):
        raise LedgerError(f"{rerun_of} is neither run 1 nor a base-level LR run of stage 2; only those are rerun "
                          "(decisions 14-4, 43-9)")
    rec = read_ledger(ledger_path(ledger_dir, rerun_of))
    if rec.get("rerun_of"):
        raise LedgerError(f"{rerun_of} is a rerun itself")
    return rec, rec["setting"], p["mult"]


def run_spec(ledger_dir, role, level, mult, batch, steps, plan=None, rerun_of=None):
    """dict(setting, mult, records, saves, rerun_of, repro_of, entry) of a run of sec. 4; LedgerError if it is none.
    records: probe (MUONH_PROBE=grid, MUONH_TRAIN_CBS=grid), ns (MUONH_NS=grid) or none."""
    check_run(role, level, mult, batch, steps)
    out = dict(rerun_of=None, repro_of=None, entry=None)
    if role == "lr":
        if plan:
            raise LedgerError("an lr run takes no --plan")
        if (batch, steps) != (B1, K1):
            raise LedgerError(f"an lr run is B {B1}, K {K1} (sec. 4), not B {batch}, K {steps}")
        if rerun_of:
            rec, setting, of_mult = original_of(ledger_dir, rerun_of)
            if level != BASE_LEVEL or mult != of_mult:
                raise LedgerError(f"the rerun of {rerun_of} is level {BASE_LEVEL} x{of_mult}, not {level} x{mult}")
            return dict(out, setting=setting, mult=mult, records="probe", saves=(), rerun_of=rerun_of)
        if (level, mult) == (BASE_LEVEL, BASE_MULT):
            raise LedgerError(f"the base level's x1 at 1x is run 1 ({RUN1}); it is not run again (decision 46-8)")
        return dict(out, setting=setting_for(level, mult, batch), mult=mult,
                    records="probe" if level == BASE_LEVEL else "ns", saves=tuple(HP.save_steps(K1)))
    if rerun_of:
        raise LedgerError("only an lr run is a rerun")
    if not plan:
        raise LedgerError(f"a {role} run needs --plan (the output of track3_muonh_s2_plan.py)")
    e = plan_entry(plan, role, level, batch, steps)
    of_mult = e.get("mult")
    check_mult(of_mult)
    if mult is not None and mult != of_mult:
        raise LedgerError(f"the plan's entry has the multiplier {of_mult}, not {mult}")
    setting = setting_for(level, of_mult, batch)
    if e.get("setting") != setting:
        raise LedgerError(f"the plan's entry has the setting {e.get('setting')!r}; level {level} x{of_mult} at B "
                          f"{batch} is {setting} (sec. 3)")
    if role == "repro" and not parse_run_id(e.get("repro_of") or "") and e.get("repro_of") != RUN1:
        raise LedgerError(f"the plan's repro entry names no run it repeats ({e.get('repro_of')!r})")
    return dict(out, setting=setting, mult=of_mult, records="none", saves=(), entry=e,
                repro_of=e.get("repro_of") if role == "repro" else None)


def expected_env(spec, batch, steps):
    """The settings the job exports for the run (paths apart)."""
    env = {"SWEEP_BATCH_TOKENS": str(batch), "SWEEP_TRAIN_STEPS": str(steps), "SWEEP_RECORD": "1",
           "MUONH_SETTING": spec["setting"]}
    modes = dict(probe=("grid", "grid", "off"), ns=("off", "off", "grid"), none=("off", "off", "off"))
    env.update(zip(("MUONH_PROBE", "MUONH_TRAIN_CBS", "MUONH_NS"), modes[spec["records"]]))
    env["MUONH_CBS_DETERMINISM"] = "keep"
    if spec["saves"]:
        env["SWEEP_SAVE_STEPS"] = ",".join(map(str, spec["saves"]))
    return env


def check_env(spec, batch, steps, env, work_dir, rid, project=None):
    settings = {k: v for k, v in env.items() if k not in PATH_KEYS}
    want = expected_env(spec, batch, steps)
    if settings != want:
        raise LedgerError(f"{rid} runs with {want}, not {settings}")
    for k, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"), ("TRITON_CACHE_DIR", "triton_cache")):
        if env.get(k) != str(Path(work_dir) / name):
            raise LedgerError(f"{k} is {env.get(k)!r}, {str(Path(work_dir) / name)!r} expected")
    save_dir = env.get("SWEEP_SAVE_DIR")
    if spec["saves"]:
        if not save_dir or Path(save_dir).name != rid or Path(save_dir).parent.name != "checkpoints" or (
                project is not None and Path(save_dir).parent != Path(project) / "checkpoints"):
            raise LedgerError(f"{rid} saves to $PROJECT/checkpoints/{rid}, not {save_dir!r}")
    elif save_dir is not None:
        raise LedgerError(f"{rid} saves nothing, so SWEEP_SAVE_DIR is not given")


def code_files():
    return {rel: sha256_file(REPO / rel) for rel in CODE_FILES_S2}


def recorded_files():
    return {rel: sha256_file(REPO / rel) for rel in RECORDED_FILES_S2}


def code_digest():
    h = hashlib.sha256()
    for rel in CODE_FILES_S2:
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- origin/main (decisions 28, 44)

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def origin_marks(repo=None, fetch=True):
    """dict(origin_main, commit2, commit3) from origin/main's todo9.md after git fetch origin; LedgerError if fetch or
    show fails. The working tree's todo9.md is never read. repo: this repository unless given."""
    repo = REPO if repo is None else repo
    if fetch:
        r = git(repo, "fetch", REMOTE)
        if r.returncode:
            raise LedgerError(f"git fetch {REMOTE} failed: {r.stderr.strip()}")
    head = git(repo, "rev-parse", f"{REMOTE}/{BRANCH}")
    text = git(repo, "show", f"{REMOTE}/{BRANCH}:{TODO9}")
    if head.returncode or text.returncode:
        raise LedgerError(f"{REMOTE}/{BRANCH}:{TODO9} cannot be read: {(head.stderr or text.stderr).strip()}")
    lines = text.stdout.splitlines()
    return dict(origin_main=head.stdout.strip(), commit2=any(x.startswith(COMMIT2) for x in lines),
                commit3=any(x.startswith(COMMIT3) for x in lines))


# ----------------------------------------------------------------------------- reading the ledgers

def load_all(ledger_dir):
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{GROUP}_*.json")):
        rec = read_ledger(path)
        if (rec.get("experiment"), rec.get("todo"), rec.get("stage")) == (EXPERIMENT, TODO, STAGE) and \
                rec.get("role_name") in ROLES:
            out.append(rec)
    return out


def valid(ledger_dir):
    return [r for r in load_all(ledger_dir) if not SL.is_invalid(r)]


def ledger_path(ledger_dir, rid):
    if parse_run_id(rid) is None:
        raise LedgerError(f"{rid} is not a stage-2 run_id")
    return Path(ledger_dir) / f"{rid}.json"


def key_of(rec):
    """(role, level, mult, batch, K, rerun): the same run (sec. 5); a rerun is counted apart."""
    return (rec["role_name"], rec["level_name"], rec["lr_mult"]["name"], rec["batch_tokens"], rec["train_steps"],
            bool(rec.get("rerun_of")))


def same_run(recs, role, level, mult, batch, steps, rerun):
    return [r for r in recs if key_of(r) == (role, level, mult, batch, steps, bool(rerun))]


def inputs_digest(ledger_dir):
    """{file name: SHA-256} of every stage-2 ledger and run 1's, and their digest: a plan is used only while these are
    the same (sec. 8)."""
    files = sorted(Path(ledger_dir).glob(f"{GROUP}_*.json"))
    run1 = Path(ledger_dir) / f"{RUN1}.json"
    if run1.exists():
        files.append(run1)
    names = {p.name: sha256_file(p) for p in files}
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(f"{name} {names[name]}\n".encode())
    return dict(digest=h.hexdigest(), files=names)


# ----------------------------------------------------------------------------- precheck

def precheck(ledger_dir, role, level, mult, batch, steps, rerun_of=None, retry_of=None):
    """Sec. 5 before a job makes anything; returns the lines to print. mult is the run's (for sweep and repro, the
    plan's)."""
    check_run(role, level, mult, batch, steps)
    retry_of = str(retry_of) if retry_of else None
    if retry_of is not None and not re.fullmatch(r"[0-9]+", retry_of):
        raise LedgerError(f"--retry-of must be a job id, not {retry_of!r}")
    recs = valid(ledger_dir)
    now = code_files()
    differ = [r["run_id"] for r in recs if r.get("code_sha256") != now]
    if differ:
        first = next(r for r in recs if r.get("code_sha256") != now)
        files = sorted(k for k in now if (first.get("code_sha256") or {}).get(k) != now[k])
        raise LedgerError(f"the code differs from stage-2 ledgers {differ} (first: {files})")
    lines = [f"code sha256 = every stage-2 ledger that is not invalid ({len(recs)})"]
    what = f"{role} level {level} x{mult} B {batch} K {steps}{' (rerun)' if rerun_of else ''}"
    mine = same_run(recs, role, level, mult, batch, steps, rerun_of)
    done = sorted((r["job_id"] for r in mine if r["status"] == "complete"), key=int)
    if done:
        raise LedgerError(f"{what} is complete in job {', '.join(done)}")
    running = [r["run_id"] for r in mine if r["status"] == "running"]
    if running:
        raise LedgerError(f"{what} is running: {running} (a job in the queue, or one to finish with --stopped)")
    open_ = sorted((r for r in mine if r["status"] in RETRYABLE), key=lambda r: int(r["job_id"]))
    if open_:
        last = open_[-1]
        if last.get("diverged"):
            raise LedgerError(f"{what}: {last['run_id']} diverged (a NaN or Inf val loss); it is not retried and the "
                              "batch is not run further (decision 46-9)")
        if retry_of != last["job_id"]:
            raise LedgerError(f"{what} has failed or stopped ledgers in job "
                              f"{', '.join(r['job_id'] for r in open_)} (not invalid): a new run retries the latest, "
                              f"todo9_s2_submit.sh retry {last['job_id']} (--retry-of), not {retry_of}")
        lines.append(f"retry of job {retry_of} ({last['run_id']} {last['status']})")
    elif retry_of is not None:
        raise LedgerError(f"no failed or stopped {what} in job {retry_of}: nothing to retry")
    else:
        lines.append(f"no complete, running, failed or stopped {what}")
    return lines


# ----------------------------------------------------------------------------- start

def gpu_extra(clock_query, tried):
    """gpu_extra_fields: whether the clock record has the fields added to spec 11-3a's four (sec. 8)."""
    base = "timestamp,clocks.sm,temperature.gpu,power.draw".split(",")
    fields = (clock_query or "").split(",")
    if fields[:4] != base:
        raise LedgerError(f"the clock query {clock_query!r} does not start with {','.join(base)}")
    return dict(added=len(fields) > 4, clock_query=clock_query, extra_fields=fields[4:], tried=list(tried or []))


def start_record(ledger_dir, role, level, mult, batch, steps, job_id, commit, gpu_model, cap_h, manifest, versions,
                 pip_freeze, work_dir, host, env=None, plan=None, plan_sha256=None, rerun_of=None, retry_of=None,
                 defer_wandb=False, gpu_clock_query=None, gpu_tried=None, gpu_memory_total=None,
                 gpu_driver=None, project=None, cublas=None, inductor_cache=None, triton_cache=None):
    """The ledger of one run at its start; LedgerError, nothing written, if a setting or a check fails."""
    spec = run_spec(ledger_dir, role, level, mult, batch, steps, plan, rerun_of)
    mult = spec["mult"]
    rerun = bool(rerun_of)
    if cap_h != cap_hours(role, level, batch, steps, rerun):
        raise LedgerError(f"the time limit of this run is {cap_hours(role, level, batch, steps, rerun)} h (sec. 8), "
                          f"not {cap_h}")
    rid = run_id(role, level, mult, batch, steps, job_id)
    work_dir = Path(work_dir)
    name = job_name(role, level, mult, batch, steps, rerun_of)
    if work_dir.name != role or work_dir.parent.name != f"{name}_j{job_id}":
        raise LedgerError(f"the run directory is <runs>/{name}_j{job_id}/{role}, not {work_dir}")
    env = dict(env or {})
    check_env(spec, batch, steps, env, work_dir, rid, project)
    if cublas is not None:
        raise LedgerError(f"CUBLAS_WORKSPACE_CONFIG is {cublas!r}; stage 2 runs in the normal mode, unset")
    if plan:
        got = sha256_file(plan)
        if got != plan_sha256:
            raise LedgerError(f"the plan {plan} has SHA-256 {got}, not {plan_sha256} (the one submitted)")
    if role == "lr" and defer_wandb:
        raise LedgerError("an lr run at 1x is sent to W&B at its end (sec. 8: only sweep, repro and the batches other "
                          "than 1x are deferred)")
    if spec["entry"] is not None and bool(spec["entry"].get("wandb_deferred")) != bool(defer_wandb):
        raise LedgerError(f"the plan defers W&B: {spec['entry'].get('wandb_deferred')}; the job: {bool(defer_wandb)}")
    rerun_reason = None
    if rerun:  # decisions 14-4, 43-9: the reason is counted here from the original's blind_check output
        of, _, _ = original_of(ledger_dir, rerun_of)
        bad, n = invalid_probe_points(of.get("blind_path"))
        if bad <= 2:
            raise LedgerError(f"{rerun_of}: {bad} of {n} probe points at an LR multiplier of at least 0.1 are invalid, "
                              "not more than 2; it is not rerun (decisions 14-4, 43-9)")
        rerun_reason = (f"{bad} of {n} probe points of {rerun_of} at an LR multiplier of at least 0.1 are invalid "
                        "(more than 2; decisions 14-4, 43-9)")
    retry_of = str(retry_of) if retry_of else None
    lines = precheck(ledger_dir, role, level, mult, batch, steps, rerun_of, retry_of)
    retry_run = None
    if retry_of:
        earlier = [r for r in same_run(load_all(ledger_dir), role, level, mult, batch, steps, rerun)
                   if r["job_id"] == retry_of]
        retry_run = earlier[0]["run_id"] if earlier else None
    setting = spec["setting"]
    row = HP.hparams(setting, batch)
    digest = code_digest()
    manifest_sha = sha256_file(manifest)
    saves = list(spec["saves"])
    rec = dict(
        run_id=rid, protocol_revision=commit, role=f"step5_muonh_s2_{role}", method=method_of(setting),
        horizon_ot=f"sweep_K{steps}", global_sequences=batch // 1024, tokens_per_update=batch,
        seed_role="repro" if role == "repro" else "dev", seed="torch_default", model_parameters=ML.MODEL_PARAMETERS,
        planned_tokens=steps * batch, gpu_model=gpu_model, gpu_count=1,
        estimated_gpu_hours=round(float(run_seconds(role, level, batch, steps, rerun)) / 3600, 3),
        hard_gpu_hour_cap=cap_h, data_manifest_hash=manifest_sha, optimizer_config_hash=digest,
        lr_schedule_hash=digest, experiment=EXPERIMENT, todo=TODO, stage=STAGE, wandb_group=GROUP, role_name=role,
        mode="prod", job_name=name, level=LEVELS[level], level_name=level,
        lr_mult=dict(name=mult, value=MULTS[mult]), setting=setting, hparams_row=row._asdict(),
        muonh_config=ML.muonh_config(env), sweep_config=ML.sweep_config(env), env=env, cublas_workspace_config=None,
        batch_tokens=batch, train_steps=steps, save_steps=saves or None, save_dir=env.get("SWEEP_SAVE_DIR"), saves=None,
        plan_path=str(plan) if plan else None, plan_sha256=plan_sha256 if plan else None,
        repro_of=spec["repro_of"], rerun_of=rerun_of or None, rerun_reason=rerun_reason,
        code_file=ML.COPY, code_sha256=code_files(), recorded_sha256=recorded_files(),
        manifest_sha256=manifest_sha, data_manifest_path=str(manifest),
        reserved_shards=ML.reserved_shards(work_dir / "data" / "fineweb10B"),
        job_id=str(job_id), retry_of=retry_run, retry_of_job=retry_of, precheck_lines=lines,
        status="running", status_note=None, status_detail=None, diverged=None, host=host, hostname=host, cap_h=cap_h,
        gpu_memory_total=gpu_memory_total, gpu_driver=gpu_driver, gpu_extra_fields=gpu_extra(gpu_clock_query,
                                                                                               gpu_tried),
        software=versions, pip_freeze_path=str(pip_freeze), pip_freeze_sha256=sha256_file(pip_freeze),
        work_dir=str(work_dir), sweep_out=str(work_dir / "sweep"),
        console_path=str(work_dir / "console.txt"), stderr_path=str(work_dir / "stderr.txt"),
        # null: stage 0's probe_out is the observation code's output; a value would send finish_path to probe_status
        probe_out=None, probe_steps=None, probe_stop_step=None,
        torchinductor_cache_dir=inductor_cache, triton_cache_dir=triton_cache,
        start_time=now_text(), start_epoch=time.time(), end_time=None, elapsed_s=None,
        track3_log_path=None, track3_log_sha256=None, code_in_log_matches=None, torchrun_exit_code=None,
        stopped_cap=None, stopped_by_hand=None, final_step=None, final_val_loss=None, final_val_loss_full=None,
        final_train_time_s=None, n_val_points=None, trials_in_log=None, consumed_tokens=None,
        consumed_tokens_lower_bound=None, discarded_tokens=None, hparams=None, hparams_match=None,
        gpu_memory_used_max_mib=None, gpu_memory_samples=None, gpu_memory_note=None,
        **{k: None for k in RESULT_FIELDS},
        closed_sha256=None, closed_path=None, closed_members=None,
        wandb_run_name=rid, wandb_status="not_attempted", wandb_url=None, wandb_deferred=bool(defer_wandb),
        wandb_deferred_sent_at=None,
    )
    check_required(rec)
    return rec


def start(ledger_dir, rec):
    """As track3_muonh_ledger.start (its write refuses the closed fields), for a stage-2 run_id only."""
    ledger_path(ledger_dir, rec["run_id"])
    return ML.start(ledger_dir, rec)


# ----------------------------------------------------------------------------- finish

def hparams_values(rec):
    """hparams.json of the copy and whether its setting, batch and row are the run's."""
    used = ML.read_json(Path(rec["sweep_out"]) / "hparams.json") if rec.get("sweep_out") else None
    if not isinstance(used, dict):
        rec.update(hparams=None, hparams_match=None)
        return
    keep = ("setting", "batch_tokens", "row", "groups", "table_sha256", "cbs_sha256", "muonh_config")
    rec["hparams"] = {k: used.get(k) for k in keep}
    rec["hparams_match"] = (used.get("setting") == rec["setting"] and used.get("batch_tokens") == rec["batch_tokens"]
                            and used.get("row") == rec["hparams_row"])


def finish(ledger_dir, rid, torchrun_exit=None, stopped_cap=False, by_hand=False, not_started=False):
    """complete, failed or stopped from the Track 3 log (finish_path of track3_sweep_ledger, the statuses mapped as
    stage 0's); diverged is true when the log has a NaN or Inf val loss (decision 46-9). not_started: the job stopped
    before it started the copy, so there is no Track 3 log; the run is stopped, status_detail not_started. Returns
    (run_id, status)."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] != "running":
        raise LedgerError(f"{rid} has status {rec['status']}, not running; it is not changed")
    if not_started:
        if torchrun_exit is not None or stopped_cap or by_hand:
            raise LedgerError("--not-started takes no --torchrun-exit, --stopped-cap or --stopped")
        started = [p for p in (Path(rec["console_path"]), Path(rec["work_dir"]) / "logs") if p.exists()]
        if started:
            raise LedgerError(f"{rid}: {[str(p) for p in started]} exist, so the copy was started; finish it with "
                              "--torchrun-exit")
    elif torchrun_exit is None and not by_hand:
        raise LedgerError("--torchrun-exit is required (it may be left out only with --stopped or --not-started)")

    def more(rec):
        if not_started:
            rec.update(status="stopped", status_detail="not_started", status_note=NOT_STARTED, stopped_by_hand=False,
                       stopped_cap=True)
        else:
            ML.map_status(rec, by_hand)
            rec["stopped_cap"] = bool(stopped_cap)
        rec["diverged"] = rec["status_detail"] == "diverged"
        summary = ML.read_json(Path(rec["sweep_out"]) / "summary.json") or {}
        plan = summary.get("shard_plan") or {}
        rec.update(final_val_loss_full=summary.get("final_val_loss"), discarded_tokens=plan.get("discarded_tokens"))
        hparams_values(rec)
        rec["consumed_tokens"], rec["consumed_tokens_lower_bound"] = ML.consumed_tokens(rec)
        bad = ML.closed_keys(rec)
        if bad:
            raise LedgerError(f"{rec['run_id']}: closed fields {bad} (decision 12); nothing is written")

    SL.finish_path(path, torchrun_exit, stopped_cap or by_hand or not_started, more=more)
    return rid, read_ledger(path)["status"]


# ----------------------------------------------------------------------------- after finish

def record(ledger_dir, rid, **fields):
    """The results after finish, each written once; blind_path without blind_gate_ok reads it from that output."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    given = {k: v for k, v in fields.items() if v is not None}
    unknown = sorted(set(given) - set(RESULT_FIELDS))
    if unknown:
        raise LedgerError(f"record takes {RESULT_FIELDS}, not {unknown}")
    if "blind_path" in given and "blind_gate_ok" not in given:
        out = ML.read_json(given["blind_path"])
        given["blind_gate_ok"] = isinstance(out, dict) and out.get("gate_ok") is True
    if "blind_gate_ok" in given and not isinstance(given["blind_gate_ok"], bool):
        raise LedgerError(f"blind_gate_ok must be true or false, not {given['blind_gate_ok']!r}")
    done = sorted(k for k in given if rec.get(k) is not None)
    if done:
        raise LedgerError(f"{rid}: {done} are written already; nothing is changed")
    rec.update(given)
    ML.write(path, rec)
    return {k: rec[k] for k in given}


def close(ledger_dir, rid):
    """<run dir>/closed.tgz of the closed files of SWEEP_OUT (the files are kept) and its SHA-256 in closed_sha256,
    as track3_muonh_ledger.close."""
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    if rec.get("closed_sha256"):
        raise LedgerError(f"{rid} is closed already ({rec['closed_path']})")
    sweep = Path(rec["sweep_out"])
    files = [sweep / n for n in ML.CLOSED_FILES if (sweep / n).is_file()]
    if not files:
        raise LedgerError(f"none of {ML.CLOSED_FILES} is in {sweep}")
    out = Path(rec["work_dir"]) / "closed.tgz"
    with tarfile.open(out, "x:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"{sweep.name}/{f.name}")
    rec.update(closed_path=str(out), closed_sha256=sha256_file(out),
               closed_members=[dict(name=f"{sweep.name}/{f.name}", bytes=f.stat().st_size, sha256=sha256_file(f))
                               for f in files])
    ML.write(path, rec)
    return dict(closed_path=rec["closed_path"], closed_sha256=rec["closed_sha256"])


def latest(ledger_dir, role, level, mult, batch, steps, rerun=False):
    """The latest ledger (largest job id) of the run that is not invalid, or None."""
    recs = same_run(valid(ledger_dir), role, level, mult, batch, steps, rerun)
    return max(recs, key=lambda r: int(r["job_id"])) if recs else None


def add_note(ledger_dir, rid, text):
    if not text or not text.strip():
        raise LedgerError("--text must say what is noted")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is still running; finish it first")
    rec["status_note"] = text if not rec.get("status_note") else f"{rec['status_note']}; {text}"
    ML.write(path, rec)
    return rec["status_note"]


def invalidate(ledger_dir, rid, reason):
    """Mark one ledger invalid (nothing else changes, no file is removed), then tag its W&B run invalid. A ledger
    still running is refused: finish --stopped first."""
    if not reason or not reason.strip():
        raise LedgerError("--reason must say why the run cannot be used")
    path = ledger_path(ledger_dir, rid)
    rec = read_ledger(path)
    if rec["status"] == "running":
        raise LedgerError(f"{rid} is running; close it first: finish --run-id {rid} --stopped")
    if "invalid" in rec:
        raise LedgerError(f"{rid} is marked already; nothing is written")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise LedgerError(f"{tmp} exists; nothing is written")
    rec.update(invalid=True, invalid_reason=reason, invalidated_at=now_text())
    # as track3_muonh_ledger.invalidate: the record as read plus three keys
    with open(tmp, "x") as f:
        f.write(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"invalid: {path}")
    return path, SL.add_wandb_tag([rid])


STATUS_COLUMNS = ("run_id", "status", "job", "level", "mult", "batch", "K", "torchrun_exit", "check_exit", "elapsed_s",
                  "wandb_deferred", "diverged")


def status_rows(ledger_dir):
    """Decision 46-6: the only view of the runs before commit 3; these fields and no other (no val loss, no note)."""
    out = []
    for r in sorted(load_all(ledger_dir), key=lambda r: (int(r["job_id"]), r["run_id"])):
        elapsed = r.get("elapsed_s")
        out.append(dict(
            run_id=r["run_id"], status=r["status"] + (" (invalid)" if SL.is_invalid(r) else ""), job=r["job_id"],
            level=r["level_name"], mult=r["lr_mult"]["name"], batch=r["batch_tokens"], K=r["train_steps"],
            torchrun_exit=r.get("torchrun_exit_code"), check_exit=r.get("check_exit"),
            elapsed_s=None if elapsed is None else int(round(elapsed)), wandb_deferred=r.get("wandb_deferred"),
            diverged=r.get("diverged")))
    return out


def upload_deferred(ledger_dir, repo=None, fetch=True, dry_run=False, upload=None):
    """Sec. 5: after commit 3 only, the deferred ledgers to W&B; returns the lines to print."""
    marks = origin_marks(repo, fetch)
    if not marks["commit3"]:
        return [f"{REMOTE}/{BRANCH} {marks['origin_main'][:12]}: todo9.md has no line starting with {COMMIT3!r}; "
                "nothing is sent (decision 46-6)"]
    lines = [f"{REMOTE}/{BRANCH} {marks['origin_main'][:12]}: commit 3 is there"]
    todo = [r for r in load_all(ledger_dir) if r.get("wandb_deferred")]
    if not todo:
        return lines + ["no ledger with wandb_deferred true"]
    if upload is None:
        import upload_track3_muonh_wandb as UP
        upload = UP.upload
    for r in sorted(todo, key=lambda r: int(r["job_id"])):
        path = ledger_path(ledger_dir, r["run_id"])
        attach = [r["check_path"]] if r.get("check_path") and Path(r["check_path"]).exists() else []
        if r["status"] == "running":
            lines.append(f"{r['run_id']}: running; not sent")
            continue
        if dry_run:
            lines.append(f"DRY_RUN: would send {r['run_id']} (attach {attach or 'nothing'})")
            continue
        code = upload(path, attach)
        if code != 0:
            lines.append(f"{r['run_id']}: upload exit {code}; wandb_deferred stays true")
            continue
        rec = read_ledger(path)  # the uploader wrote wandb_status and wandb_url
        rec.update(wandb_deferred=False, wandb_deferred_sent_at=now_text())
        ML.write(path, rec)
        lines.append(f"{r['run_id']}: sent")
    return lines


# ----------------------------------------------------------------------------- the submit's checks of a plan

def plan_check(plan_path, ledger_dir, repo=None):
    """(plan, marks, entries) after the checks of sec. 8: the stage-2 ledgers (and run 1's) are those the plan was made
    from, origin/main is the plan's (the submit fetched it), and sweep runs or batches other than 1x come only after
    commit 2. Each entry gains defer: W&B is deferred for sweep, repro and every batch other than 1x until commit 3."""
    plan = read_plan(plan_path)
    now = inputs_digest(ledger_dir)
    if (plan.get("inputs") or {}).get("digest") != now["digest"]:
        was = (plan.get("inputs") or {}).get("files") or {}
        changed = sorted(set(was) ^ set(now["files"]) | {k for k in was if now["files"].get(k) not in (None, was[k])})
        raise LedgerError(f"the stage-2 ledgers changed after the plan was made ({', '.join(changed) or 'digest'}); "
                          "make the plan again (track3_muonh_s2_plan.py)")
    marks = origin_marks(repo, fetch=False)
    if plan.get("origin_main") != marks["origin_main"]:
        raise LedgerError(f"the plan was made at {REMOTE}/{BRANCH} {plan.get('origin_main')}, it is "
                          f"{marks['origin_main']} now; make the plan again")
    entries = []
    for e in plan["submit"]:
        late = e.get("role") in ("sweep", "repro") or e.get("batch_tokens") != B1
        if late and not marks["commit2"]:
            raise LedgerError(f"{REMOTE}/{BRANCH}:{TODO9} has no line starting with {COMMIT2!r}; sweep runs and "
                              "batches other than 1x are submitted only after commit 2 (decisions 28, 44)")
        entries.append(dict(e, defer=bool(late and not marks["commit3"])))
    return plan, marks, entries


def invalid_probe_points(blind_path):
    """(invalid, n) of the probe points at an LR multiplier of at least 0.1 in a blind_check output (statuses only)."""
    out = ML.read_json(blind_path) if blind_path else None
    if not isinstance(out, dict) or not isinstance(out.get("points"), list):
        raise LedgerError(f"the blind_check output {blind_path} cannot be read")
    pts = [p for p in out["points"] if p.get("kind") == "cbs_probe" and p.get("lr_at_least_floor") is True]
    return sum(p.get("status") == "invalid" for p in pts), len(pts)


def rerun_check(plan, ledger_dir, rid):
    """Decisions 14-4, 43-9: (mult, lines) if rid is the base level's selected LR run and more than 2 of its probe
    points at an LR multiplier of at least 0.1 are invalid; LedgerError otherwise."""
    lr = next((x["lr"] for x in plan.get("levels") or [] if x.get("level") == BASE_LEVEL), None)
    if not lr or lr.get("state") not in ("selected", "edge_flag"):
        raise LedgerError(f"the plan has no selected LR for level {BASE_LEVEL} ({(lr or {}).get('state')})")
    if lr.get("selected_run_id") != rid:
        raise LedgerError(f"{rid} is not the selected LR run of level {BASE_LEVEL} ({lr.get('selected_run_id')})")
    rec, _, mult = original_of(ledger_dir, rid)
    if not rec.get("blind_path"):
        raise LedgerError(f"{rid} has no blind_check output in its ledger")
    bad, n = invalid_probe_points(rec["blind_path"])
    if bad <= 2:
        raise LedgerError(f"{rid}: {bad} of its {n} probe points at an LR multiplier of at least 0.1 are invalid, not "
                          "more than 2; no rerun (decisions 14-4, 43-9)")
    return mult, [f"rerun of {rid}: {bad} of {n} probe points at an LR multiplier of at least 0.1 are invalid (> 2)"]


def job_info(ledger_dir, job):
    recs = [r for r in load_all(ledger_dir) if r["job_id"] == str(job)]
    if len(recs) != 1:
        raise LedgerError(f"{len(recs)} stage-2 ledgers of job {job} (1 expected)")
    return recs[0]


# ----------------------------------------------------------------------------- command line

def run_args(p, job=False, plan=False, mult=True):
    p.add_argument("--role", required=True)
    p.add_argument("--level", required=True)
    if mult:
        p.add_argument("--mult", default="")
    p.add_argument("--batch", required=True, type=int)
    p.add_argument("--K", required=True, type=int)
    p.add_argument("--rerun-of", default="")
    if job:
        p.add_argument("--job-id", required=True)
    if plan:
        p.add_argument("--plan", default="")
    p.add_argument("--ledger-dir", default="")


def run_mult(args):
    """The multiplier of the run: --mult when given (lr, or the job's after env), else the plan's (sweep, repro)."""
    if args.mult or args.role == "lr" or not getattr(args, "plan", ""):
        return args.mult or None
    return plan_entry(args.plan, args.role, args.level, args.batch, args.K).get("mult")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run_args(sub.add_parser("run-id"), job=True)
    run_args(sub.add_parser("job-name"))
    run_args(sub.add_parser("cap-h"), mult=False)
    run_args(sub.add_parser("env"), plan=True)
    p = sub.add_parser("precheck")
    run_args(p, plan=True)
    p.add_argument("--retry-of", default="")
    st = sub.add_parser("start")
    run_args(st, plan=True)
    for name in ("--job-id", "--work-dir", "--commit", "--gpu-model", "--manifest", "--versions", "--pip-freeze",
                 "--host", "--gpu-clock-query"):
        st.add_argument(name, required=True)
    st.add_argument("--cap-h", required=True, type=int)
    for name in ("--plan-sha256", "--retry-of", "--gpu-memory", "--gpu-driver", "--project",
                 "--inductor-cache-dir", "--triton-cache-dir", "--gpu-tried"):
        st.add_argument(name, default="")
    st.add_argument("--defer-wandb", default="")
    st.add_argument("--env", action="append", default=[])
    fi = sub.add_parser("finish")
    fi.add_argument("--run-id", required=True)
    fi.add_argument("--ledger-dir", required=True)
    fi.add_argument("--torchrun-exit", default="")
    fi.add_argument("--stopped-cap", action="store_true")
    fi.add_argument("--stopped", action="store_true")
    fi.add_argument("--not-started", action="store_true")
    re_ = sub.add_parser("record")
    re_.add_argument("--run-id", required=True)
    re_.add_argument("--ledger-dir", required=True)
    for name in ("--check-exit", "--check-path", "--blind-exit", "--blind-path", "--tree-clean-at-end"):
        re_.add_argument(name, default="")
    for name in ("close", "add-note"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--ledger-dir", required=True)
        if name == "add-note":
            p.add_argument("--text", required=True)
    run_args(sub.add_parser("latest"))
    inv = sub.add_parser("invalidate")
    inv.add_argument("run_id")
    inv.add_argument("--reason", required=True)
    inv.add_argument("--ledger-dir", required=True)
    p = sub.add_parser("status")
    p.add_argument("--stage", default="s2", choices=("s2",))
    p.add_argument("--ledger-dir", required=True)
    p = sub.add_parser("upload-deferred")
    p.add_argument("--ledger-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("marks")
    p.add_argument("--no-fetch", action="store_true")
    p = sub.add_parser("plan-read")
    p.add_argument("--plan", required=True)
    p.add_argument("--ledger-dir", required=True)
    p.add_argument("--lr-level", default="")
    p.add_argument("--rerun", default="")
    p = sub.add_parser("job-info")
    p.add_argument("--job-id", required=True)
    p.add_argument("--ledger-dir", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run-id":
            print(run_id(args.role, args.level, args.mult or None, args.batch, args.K, args.job_id))
        elif args.cmd == "job-name":
            print(job_name(args.role, args.level, args.mult or None, args.batch, args.K, args.rerun_of or None))
        elif args.cmd == "cap-h":
            print(cap_hours(args.role, args.level, args.batch, args.K, bool(args.rerun_of)))
        elif args.cmd == "env":
            spec = run_spec(args.ledger_dir, args.role, args.level, args.mult or None, args.batch, args.K,
                            args.plan or None, args.rerun_of or None)
            print(f"MULT={spec['mult']}")
            for k, v in expected_env(spec, args.batch, args.K).items():
                print(f"{k}={v}")
        elif args.cmd == "precheck":
            print("\n".join(precheck(args.ledger_dir, args.role, args.level, run_mult(args), args.batch, args.K,
                                     args.rerun_of or None, args.retry_of or None)))
        elif args.cmd == "start":
            import os
            rec = start_record(args.ledger_dir, args.role, args.level, args.mult or None, args.batch, args.K,
                               args.job_id, args.commit, args.gpu_model, args.cap_h, args.manifest,
                               parse_versions(args.versions), args.pip_freeze, args.work_dir, args.host,
                               env=ML.parse_env(args.env), plan=args.plan or None,
                               plan_sha256=args.plan_sha256 or None, rerun_of=args.rerun_of or None,
                               retry_of=args.retry_of or None,
                               defer_wandb=args.defer_wandb == "1", gpu_clock_query=args.gpu_clock_query,
                               gpu_tried=[x for x in args.gpu_tried.split(",") if x],
                               gpu_memory_total=args.gpu_memory or None, gpu_driver=args.gpu_driver or None,
                               project=args.project or None, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                               inductor_cache=args.inductor_cache_dir or None,
                               triton_cache=args.triton_cache_dir or None)
            print(f"ledger {start(args.ledger_dir, rec)}")
            for line in rec["precheck_lines"]:
                print(f"  {line}")
        elif args.cmd == "finish":
            rid, status = finish(args.ledger_dir, args.run_id, ML.optional_int(args.torchrun_exit), args.stopped_cap,
                                 args.stopped, args.not_started)
            print(f"run {rid} {status}")
        elif args.cmd == "record":
            got = record(args.ledger_dir, args.run_id, check_exit=ML.optional_int(args.check_exit),
                         check_path=args.check_path or None, blind_exit=ML.optional_int(args.blind_exit),
                         blind_path=args.blind_path or None, tree_clean_at_end=ML.yes_no(args.tree_clean_at_end))
            print(f"recorded {args.run_id}: {json.dumps(got, sort_keys=True)}")
        elif args.cmd == "close":
            got = close(args.ledger_dir, args.run_id)
            print(f"closed {args.run_id}: {got['closed_path']} sha256 {got['closed_sha256']}")
        elif args.cmd == "latest":
            rec = latest(args.ledger_dir, args.role, args.level, args.mult or None, args.batch, args.K,
                         bool(args.rerun_of))
            if rec is None:
                print("no ledger of that run that is not invalid")
                return 2
            print(f"{rec['job_id']} {rec['run_id']} {rec['status']}")
        elif args.cmd == "add-note":
            print(f"status_note: {add_note(args.ledger_dir, args.run_id, args.text)}")
        elif args.cmd == "invalidate":
            _, warnings = invalidate(args.ledger_dir, args.run_id, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        elif args.cmd == "status":
            rows = status_rows(args.ledger_dir)
            print(" ".join(STATUS_COLUMNS))
            for r in rows:
                print(" ".join("-" if r[k] is None else str(r[k]).replace(" ", "_") for k in STATUS_COLUMNS))
            print(f"{len(rows)} stage-2 ledgers (no val loss is shown: decision 46-6)")
        elif args.cmd == "upload-deferred":
            print("\n".join(upload_deferred(args.ledger_dir, dry_run=args.dry_run)))
        elif args.cmd == "marks":
            m = origin_marks(fetch=not args.no_fetch)
            print(f"origin_main {m['origin_main']} commit2 {'yes' if m['commit2'] else 'no'} "
                  f"commit3 {'yes' if m['commit3'] else 'no'}")
        elif args.cmd == "plan-read":
            plan, marks, entries = plan_check(args.plan, args.ledger_dir)
            print(f"plan {sha256_file(args.plan)} origin_main {marks['origin_main']} "
                  f"commit2 {'yes' if marks['commit2'] else 'no'} commit3 {'yes' if marks['commit3'] else 'no'}")
            if args.lr_level:
                check_level(args.lr_level)
                lr = next((x["lr"] for x in plan.get("levels") or [] if x.get("level") == args.lr_level), {})
                print(f"lr {args.lr_level} {lr.get('state') or '-'} {lr.get('selected') or '-'} "
                      f"{lr.get('outer') or '-'}")
            if args.rerun:
                mult, lines = rerun_check(plan, args.ledger_dir, args.rerun)
                print(f"rerun {args.rerun} {mult}")
                for line in lines:
                    print(f"  {line}")
            for e in entries:
                print(" ".join(map(str, ("submit", e["role"], e["level"], e["mult"], e["batch_tokens"],
                                         e["train_steps"], e["setting"], e["cap_h"], int(e["defer"])))))
        elif args.cmd == "job-info":
            r = job_info(args.ledger_dir, args.job_id)
            print(" ".join(str(x) if x not in (None, "") else "-" for x in (
                r["run_id"], r["role_name"], r["level_name"], r["lr_mult"]["name"], r["batch_tokens"],
                r["train_steps"], r["status"], "invalid" if SL.is_invalid(r) else "valid",
                "diverged" if r.get("diverged") else "-", r.get("rerun_of"), r.get("plan_path"), r.get("plan_sha256"),
                "1" if r.get("wandb_deferred") else "-")))
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
