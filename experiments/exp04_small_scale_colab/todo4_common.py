"""Shared parts of the exp04 TODO4 tools on Colab (todo/todo4.md, revision 1). Standard library only.

TODO4 runs train_small37_sweep.py (#37 with 8 layers and width 384, the settings moved from #37's by the batch rule
of todo4.md "batchごとの設定", an explicit seed, a val every 65,536,000 tokens and at the last step). This module holds
the fixed values of todo4.md, the runs (batch, K, seed) and their names, the time estimate and the cap of a run, the
record of a trial, its end status (TODO3's, diverged included), and the Drive views. Which run comes next is decided by
todo4_plan.py, never by a person.

TODO2's and TODO3's readers (todo2_common.py, todo3_common.py) and the generic parts of exp04_common.py and
todo1_ledger.py are used as they are; none of them is changed.

Tests only: with EXP04_TEST=1, EXP04_T4_<name> replaces an operational interval of this module (EXP04_T_<name> does the
same for exp04_common.py); EXP04_T4_CAP_S replaces every run's cap. Records made then carry test_mode: true. STALE_S is
never replaced.
"""
import dataclasses
import json
import math
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402  (its generic parts only; it also puts scripts/ on sys.path)
import todo2_common as T2  # noqa: E402  (the readers of the exp04 lines and of the console)
import todo3_common as T3  # noqa: E402  (the GPU rule, diverged, the val texts)
import track3_log  # noqa: E402

CODE_REL = "experiments/exp04_small_scale_colab/train_small37_sweep.py"
NUM_LAYERS, MODEL_DIM = 8, 384
SEQ = 1024
REF_BATCH = 524288                # #37's batch: kappa = 1
VAL_EVERY_TOKENS = 65_536_000     # todo4.md "固定する条件", revision 1 item 6
VAL_MB_SEQ = 64                   # the val's microbatch, also when the training's is 32 (revision 1 item 6)
STEP = 25                         # K is a multiple of 25 (todo4.md "Kの決め方")
K_MAX_TOKENS = 1_200_000_000      # K_max(b): 1.2e9 tokens / b, cut down to a multiple of 25

# todo4.md "Kの決め方", "当てはめ", "実測の折れ目", "batchを足す規則", "seedを足す規則", "σを測る1本"
TARGET_TEXT = "3.89389"
TARGET = Decimal(TARGET_TEXT)
SIGMA = 0.0013
Z = 1.96
MARGIN, MARGIN2 = Decimal("0.005"), Decimal("0.010")
MAIN = (65536, 131072, 262144, 524288)
EXTRA_LOW, EXTRA_HIGH = 32768, 1048576
BATCHES = (EXTRA_LOW,) + MAIN + (EXTRA_HIGH,)
K_SECOND = 675                    # batch 524,288's first new run
BETA1_RANGE = (0.03, 1.0)         # |beta_1|, both ends allowed
MAX_NEW = 4
KNEE_RATIO = 0.6
LR_FLOOR = 0.1                    # revision 1 item 5: points of MuonH's LR multiplier below it are left out
SEED_RULE, SEED_REP = 1, 2
SIGMA_KEY = (REF_BATCH, 763, SEED_REP)

# The base run (TODO3, todo3.md "結果"): its Drive record must say exactly this, or nothing is planned
BASE_RUN_ID = "exp04-todo3-base_a1"
BASE_K = 763
BASE_SCHEDULE = 400031744
BASE_L_TEXT = "3.88389"

# Names (CLAUDE.md sec. 5, TODO4): run_id = exp04-todo4-b<batch>_k<K>_s<seed>_a<attempt>, also the W&B id and name
GROUP = "exp04-todo4"
EXPERIMENT = "exp04"
METHOD = "muonh37_l8_d384_sqrtkappa"
ROLES = ("sweep", "sigma", "seedrep")
RUN_ID = re.compile(r"^exp04-todo4-b(?P<batch>[1-9][0-9]*)_k(?P<K>[1-9][0-9]*)_s(?P<seed>[1-9][0-9]*)"
                    r"_a(?P<attempt>[1-9][0-9]*)$")

# End states: TODO3's. Any of STOP_BATCH stops the later runs of its batch (todo4.md "止める規則とやり直し");
# interrupted is run again with the next attempt number.
STOP_BATCH = T3.STOP_ALL
STATUSES = ("running", "complete", "interrupted") + STOP_BATCH

# Intervals in seconds (TODO3's); the cap is per run (cap_s)
SMI_S = 5
HEARTBEAT_S = 60
DRIVE_SYNC_S = 60
START_WAIT_S = 120
POLL_S = 2
WATCH_S = 30
STALE_S = 600         # a heartbeat older than this, seen from another runtime: interrupted (never replaced)
CAP_MIN_S = 3600      # todo4.md: the cap is the larger of twice the estimate and 1 h
TEST_TIMES = ("SMI_S", "HEARTBEAT_S", "DRIVE_SYNC_S", "START_WAIT_S", "POLL_S", "WATCH_S")

# The time estimate of a run, from TODO2's measured values (todo2.md "結果", A100-SXM4-40GB): the compile (90.1 s and
# 85.5 s, rounded up to 90 s), one step (988.3 ms at 524,288, 168.0 ms at 65,536; a line through both, in the batch),
# the first val (31.3 s, its compile included) and the median of the others (6.7 s)
COMPILE_S = 90.0
STEP_MS = ((524288, 988.3), (65536, 168.0))
VAL_FIRST_S, VAL_NEXT_S = 31.3, 6.7

INIT_LINE = re.compile(r"^todo4_init: seed:(\S+) params_sha256:([0-9a-f]{64})$")
HPARAMS_LINE = re.compile(r"^todo4_hparams: (\{.*\})$")


def tv(name):
    """An operational interval of this module, replaced by EXP04_T4_<name> in test mode only."""
    value = globals()[name]
    if name in TEST_TIMES and K.test_mode() and f"EXP04_T4_{name}" in os.environ:
        return float(os.environ[f"EXP04_T4_{name}"])
    return value


# ----------------------------------------------------------------------------- the settings of a batch

def kappa(batch):
    return Fraction(batch, REF_BATCH)


def batch_hparams(batch):
    """todo4.md "batchごとの設定", computed as train_small37_sweep.py's batch_hparams(batch, "todo4") computes them
    (the tests compare the two): MuonH lr 0.018 sqrt(kappa), the AdamW lrs #37's x sqrt(kappa), beta2 0.95^kappa."""
    k = batch / REF_BATCH
    root = math.sqrt(k)
    return dict(muon_lr=0.018 * root, adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root,
                adam_lr_scalar=0.0195 * root, adam_beta1=0.8, adam_beta2=0.95 ** k)


def expected_hparams_line(run):
    """The todo4_hparams line's JSON as train_small37_sweep.py prints it for this run."""
    hp = batch_hparams(run.batch)
    return dict(batch_rule="todo4", kappa=str(kappa(run.batch)), microbatch=run.microbatch, val_microbatch=VAL_MB_SEQ,
                val_every_tokens=VAL_EVERY_TOKENS, seed=run.seed,
                adamw=[dict(lr=hp[k], betas=[hp["adam_beta1"], hp["adam_beta2"]], eps=1e-10, weight_decay=0.001,
                            cooldown_frac=0.85) for k in ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")],
                muonh=[dict(lr=hp["muon_lr"], mu=0.95, cooldown_frac=1.0)])


def k_max(batch):
    n = K_MAX_TOKENS // batch
    return n - n % STEP


def step_ms(batch):
    (b1, t1), (b2, t2) = STEP_MS
    return t2 + (batch - b2) * (t1 - t2) / (b1 - b2)


# ----------------------------------------------------------------------------- a run

@dataclasses.dataclass(frozen=True)
class Run:
    """One run of TODO4: its batch (tokens), its length K (steps) and its seed. The role follows from them: seed 1 is
    a run of the K rule (sweep), 524,288 at K = 763 with seed 2 the run that measures sigma, any other seed 2 run a
    run of the seed rule (seedrep)."""
    batch: int
    K: int
    seed: int

    @property
    def key(self):
        return (self.batch, self.K, self.seed)

    @property
    def name(self):
        return f"b{self.batch}_k{self.K}_s{self.seed}"

    @property
    def role(self):
        if self.seed == SEED_RULE:
            return "sweep"
        return "sigma" if self.key == SIGMA_KEY else "seedrep"

    @property
    def microbatch(self):
        """todo4.md "固定する条件": 64 sequences, 32 for batch 32,768 only."""
        return 32 if self.batch == EXTRA_LOW else 64

    @property
    def schedule_tokens(self):
        return self.K * self.batch

    @property
    def train_steps(self):
        return self.K

    @property
    def end_step(self):
        return self.K

    @property
    def end_tokens(self):
        return self.K * self.batch

    def val_steps(self):
        """Step 0, the first step at which the tokens trained reach each multiple of 65,536,000, and step K
        (revision 1 item 6)."""
        out = {0, self.K}
        m = 1
        while True:
            s = -(-m * VAL_EVERY_TOKENS // self.batch)
            if s >= self.K:
                break
            out.add(s)
            m += 1
        return sorted(out)

    def train_args(self):
        return ["--num-layers", str(NUM_LAYERS), "--model-dim", str(MODEL_DIM), "--batch-size", str(self.batch),
                "--schedule-tokens", str(self.schedule_tokens), "--val-every-tokens", str(VAL_EVERY_TOKENS),
                "--microbatch", str(self.microbatch), "--batch-rule", "todo4", "--seed", str(self.seed)]

    def estimate_s(self):
        """The time from the process start to the end of the last val (todo2.md's form, TODO2's values)."""
        return COMPILE_S + self.K * step_ms(self.batch) / 1000 + VAL_FIRST_S + (len(self.val_steps()) - 1) * VAL_NEXT_S

    def cap_s(self):
        """todo4.md "止める規則とやり直し": the larger of twice the estimate and 1 h (EXP04_T4_CAP_S in tests)."""
        if K.test_mode() and "EXP04_T4_CAP_S" in os.environ:
            return float(os.environ["EXP04_T4_CAP_S"])
        return max(2 * self.estimate_s(), CAP_MIN_S)

    def problems(self):
        """The rules train_small37_sweep.py's parse_args applies and todo4.md's, checked before anything starts."""
        out = []
        if self.batch not in BATCHES:
            out.append(f"batch {self.batch} is not one of todo4.md's {BATCHES}")
        if self.seed not in (SEED_RULE, SEED_REP):
            out.append(f"seed {self.seed} is not 1 or 2")
        if not (STEP <= self.K <= k_max(self.batch) and self.K % STEP == 0) and self.key != SIGMA_KEY:
            out.append(f"K {self.K} is not a multiple of {STEP} in {STEP}..{k_max(self.batch)}")
        if self.batch % (self.microbatch * SEQ):
            out.append(f"batch {self.batch} is not a multiple of {self.microbatch} x {SEQ} tokens")
        return out


def run_id(run, attempt):
    return f"{GROUP}-{run.name}_a{int(attempt)}"


def parse_run_id(rid):
    """(Run, attempt) of a TODO4 run id, or None."""
    m = RUN_ID.match(rid or "")
    if m is None:
        return None
    return Run(int(m["batch"]), int(m["K"]), int(m["seed"])), int(m["attempt"])


# ----------------------------------------------------------------------------- paths and Drive views

def default_drive():
    return K.mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo4"


def todo3_drive():
    return T3.default_drive()


def plan_dir(drive):
    return Path(drive) / "plan"


def check_dir(drive):
    return Path(drive) / "check"


def current_file():
    return K.tmp_dir() / "todo4_current_run_id"


def code_path():
    return K.REPO / CODE_REL


def drive_trials(drive):
    """{run_id: record, or None for a folder without ledger.json (a start that failed before torchrun)}."""
    out = {}
    drive = Path(drive)
    if drive.is_dir():
        for d in sorted(drive.iterdir()):
            if d.is_dir() and parse_run_id(d.name) is not None:
                led = d / "ledger.json"
                out[d.name] = K.read_json(led) if led.exists() else None
    return out


def trials_by_run(drive):
    """{Run: [(attempt, run_id, record or None)] in attempt order}."""
    out = {}
    for rid, rec in drive_trials(drive).items():
        run, attempt = parse_run_id(rid)
        out.setdefault(run, []).append((attempt, rid, rec))
    return {k: sorted(v, key=lambda x: x[0]) for k, v in sorted(out.items(), key=lambda kv: kv[0].key)}


def base_point(todo3_folder):
    """The base run (todo4.md "Kの決め方" 1) from its TODO3 record on Drive: (point, record). It must say batch
    524,288, K 763, complete, final val loss 3.88389 and target 3.89389; anything else stops the plan."""
    path = Path(todo3_folder) / BASE_RUN_ID / "ledger.json"
    if not path.exists():
        raise K.ToolError(f"{path} does not exist: the base run's record is needed (todo4.md)")
    rec = K.read_json(path)
    want = dict(run_id=BASE_RUN_ID, status="complete", batch_size=REF_BATCH, train_steps=BASE_K,
                schedule_tokens=BASE_SCHEDULE, final_step=BASE_K, final_val_loss_text=BASE_L_TEXT,
                target_val_loss=TARGET_TEXT)
    wrong = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    if rec.get("test_mode") and not K.test_mode():
        wrong["test_mode"] = True
    if wrong:
        raise K.ToolError(f"the base run's record {path} differs from todo4.md's: {wrong} (expected {want}); "
                          "nothing is planned (stop and ask)")
    point = dict(batch=REF_BATCH, K=BASE_K, seed=None, role="base", run_id=BASE_RUN_ID, L_text=BASE_L_TEXT,
                 new=False)
    return point, rec


# ----------------------------------------------------------------------------- the log

def log_lines(data):
    return T2.complete_lines(data)


def init_line(data):
    """(seed text, params SHA-256) of the todo4_init line, or None."""
    for text in log_lines(data):
        m = INIT_LINE.match(text)
        if m:
            return dict(seed=m[1], params_sha256=m[2])
    return None


def hparams_line(data):
    for text in log_lines(data):
        m = HPARAMS_LINE.match(text)
        if m:
            try:
                return json.loads(m[1])
            except ValueError:
                return None
    return None


def model_parameters():
    return T2.model_parameters(NUM_LAYERS, MODEL_DIM)


def settings_hash(run):
    return K.sha256_bytes(json.dumps(expected_hparams_line(run), sort_keys=True).encode())


# ----------------------------------------------------------------------------- the record

def new_record(*, run, attempt, retry_of, failed_starts, commit, probe, manifest_sha, work_dir, drive_dir, run_env,
               command, plan_ref, test_mode):
    rid = run_id(run, attempt)
    code_sha = K.sha256_file(code_path())
    now = K.utc_now()
    est, cap = run.estimate_s(), run.cap_s()
    rec = dict(
        # the 19 required fields (protocol sec. 13.2, as exp03 and exp04 TODO1 to TODO3)
        run_id=rid, protocol_revision=commit, role=run.role, method=METHOD,
        horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch // SEQ,
        tokens_per_update=run.batch, seed_role="rule" if run.seed == SEED_RULE else "replicate", seed=run.seed,
        model_parameters=model_parameters(), planned_tokens=run.end_tokens,
        gpu_model=probe.get("gpu_name"), gpu_count=1, estimated_gpu_hours=round(est / 3600, 4),
        hard_gpu_hour_cap=round(cap / 3600, 4), data_manifest_hash=manifest_sha,
        optimizer_config_hash=settings_hash(run), lr_schedule_hash=code_sha, experiment=EXPERIMENT,
        # the run
        name=run.name, batch_size=run.batch, K=run.K, train_steps=run.K, end_step=run.K, stop_step=None,
        schedule_tokens=run.schedule_tokens, microbatch=run.microbatch, val_every_tokens=VAL_EVERY_TOKENS,
        val_steps_planned=run.val_steps(), kappa=str(kappa(run.batch)), hparams=batch_hparams(run.batch),
        num_layers=NUM_LAYERS, model_dim=MODEL_DIM, attempt=attempt, retry_of=retry_of,
        failed_starts_before=list(failed_starts), plan=plan_ref, train_args=run.train_args(),
        code_file=CODE_REL, code_sha256=code_sha, command=list(command), estimate_s=round(est, 1), cap_s=cap,
        # where it runs
        runtime_id=K.runtime_id(), boot_id=K.boot_id(), test_mode=test_mode, env_probe=probe,
        gpu_name=probe.get("gpu_name"), gpu_memory_total_mib=probe.get("gpu_memory_total_mib"),
        software={k: probe.get(k) for k in K.VERSION_KEYS}, pip_freeze_sha256=probe.get("pip_freeze_sha256"),
        torchrun=probe.get("torchrun"), env=K.env_record(run_env),
        start_time=K.iso(now), start_epoch=now.timestamp(), work_dir=str(work_dir), drive_dir=str(drive_dir),
        smi_interval_s=tv("SMI_S"),
        heartbeats=[], stop_requests_accepted=[], stop_requests_ignored=[],
        status="running", status_note=None, drive_pending=False,
        wandb_run_id=rid, wandb_run_name=rid, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    LED.check_required(rec)
    return rec


def status_of(*, run, cap_s, tool_error, stop_kind, exit_code, logs, code_matches, oom, diverged, init, hparams_ok):
    """(status, note): the first rule that holds (todo3_common.status_of's, with the run's own cap, and the init and
    settings lines that a TODO4 run must print)."""
    if tool_error:
        return "tool_error", tool_error
    if stop_kind == "user":
        return "stopped_by_user", "a stop request was accepted while training ran"
    if stop_kind == "cap":
        return "stopped_cap", f"training still ran {cap_s:g} s after torchrun started"
    for path, log, _ in logs:
        for trial in (log.trials if log else []):
            bad = [p for p in trial.points if not math.isfinite(p.val_loss)]
            if bad:
                return "nonfinite", f"val_loss {bad[0].val_loss} at step {bad[0].step} in {Path(path).name}"
    if stop_kind == "nonfinite":
        return "nonfinite", "the supervisor saw a non-finite val loss"
    if diverged is not None:
        return "diverged", (f"val_loss {diverged['val_loss']} at step {diverged['step']}, {diverged['rise']} above "
                            f"{diverged['previous_val_loss']} at step {diverged['previous_step']}")
    if stop_kind == "diverged":
        return "diverged", "the supervisor saw a val loss 0.1 or more above the val before it"
    problems = []
    if exit_code != 0:
        problems.append(f"torchrun exit {exit_code}")
    if len(logs) != 1:
        problems.append(f"{len(logs)} Track 3 logs, 1 expected")
    else:
        _, log, err = logs[0]
        if log is None:
            problems.append(f"the log cannot be read: {err}")
        elif len(log.trials) != 1:
            problems.append(f"{len(log.trials)} trials in the log, 1 expected")
        else:
            t = log.trials[0]
            if any(p.total != run.train_steps for p in t.points):
                problems.append(f"a val line of another total than {run.train_steps}")
            if t.malformed:
                problems.append(f"malformed val_loss lines {[n for n, _ in t.malformed]}")
            if [p.step for p in t.points] != run.val_steps():
                problems.append(f"val steps {[p.step for p in t.points]}, {run.val_steps()} expected")
    if code_matches is not True:
        problems.append(f"code_in_log_matches is {code_matches}")
    if init is None or init["seed"] != str(run.seed):
        problems.append(f"the todo4_init line is {init}, seed {run.seed} expected")
    if hparams_ok is not True:
        problems.append("the todo4_hparams line differs from todo4.md's settings of this batch")
    if not problems:
        return "complete", None
    if exit_code != 0 and oom:
        return "oom", f"{'; '.join(problems)}; torchrun.out: {oom[0]}"
    return "exception", "; ".join(problems)


def timing_complete(timing, points, run):
    if timing is None:
        return False
    steps = [p.step for p in points]
    marks = {s for s in (1, 50) if s <= run.K}  # the training prints the end of steps 1 and 50
    return (timing["process_start"] is not None and marks <= set(timing["step_end"])
            and [v["step"] for v in timing["vals"]] == steps == run.val_steps() and not timing["malformed"])


def finish_fields(work, rec, *, exit_code, tool_error, stop_kind):
    """The end of a trial from its work dir: the status and what the log, the console and nvidia-smi hold."""
    work = Path(work)
    run = parse_run_id(rec["run_id"])[0]
    paths = LED.log_files(work)
    logs, header = [], None
    for p in paths:
        log, err, line = LED.read_trial_log(p)
        logs.append((p, log, err))
        header = header or line
    code = code_path().read_bytes()
    matches = None
    if len(logs) == 1 and logs[0][1] is not None:
        matches = logs[0][1].code == code + b"\n"
    data = paths[0].read_bytes() if len(paths) == 1 else None
    init = init_line(data) if data is not None else None
    hp = hparams_line(data) if data is not None else None
    hparams_ok = hp == expected_hparams_line(run) if hp is not None else None
    oom = LED.oom_lines(work)
    texts = T3.val_texts(work)
    jump = T3.diverged_in(work)
    status, note = status_of(run=run, cap_s=rec["cap_s"], tool_error=tool_error, stop_kind=stop_kind,
                             exit_code=exit_code, logs=logs, code_matches=matches, oom=oom, diverged=jump, init=init,
                             hparams_ok=hparams_ok)
    points = []
    if len(logs) == 1 and logs[0][1] is not None and logs[0][1].trials:
        points = logs[0][1].trials[0].points
    timing = T2.read_timing(data) if data is not None else None
    train = T2.train_lines(work / "torchrun.out")
    rows, bad = LED.smi_rows(work / "gpu_memory.csv")
    last = points[-1] if points else None
    torch_max = max((v["max_memory_allocated"] for v in (timing or {}).get("vals", [])), default=None)
    # the final val loss as the log prints it (5 decimals), of a complete trial only; reached in decimal arithmetic
    final = [x for x in texts if x[0] == run.end_step and x[1] == run.train_steps]
    final_text = final[-1][2] if status == "complete" and final else None
    d = T3.finite_decimal(final_text) if final_text is not None else None
    start = rec.get("torchrun_start_epoch")
    return dict(
        status=status, status_note=note, end_time=K.iso(), end_epoch=K.utc_now().timestamp(),
        torchrun_exit_code=exit_code, track3_logs=[p.name for p in paths],
        track3_log_sha256=K.sha256_file(paths[0]) if len(paths) == 1 else None,
        code_in_log_matches=matches, running_pytorch=header, exp04_args=(timing or {}).get("args"),
        init_line=init, params_sha256=(init or {}).get("params_sha256"), hparams_logged=hp, hparams_match=hparams_ok,
        val_points=[[p.step, p.val_loss, p.train_time] for p in points], diverged=jump,
        final_val_loss_text=final_text, reached_target=None if d is None else d <= TARGET,
        final_step=last.step if last else None, tokens_trained=last.step * run.batch if last else None,
        last_train_step=train[-1][0] if train else None, timing=timing,
        timing_complete=timing_complete(timing, points, run) if status == "complete" else None,
        elapsed_s=None if start is None else round(K.utc_now().timestamp() - start, 1),
        torch_max_memory_allocated_bytes=torch_max, gpu_memory_used_max_mib=max((u for _, u in rows), default=None),
        gpu_memory_samples=len(rows), gpu_memory_bad_lines=bad, oom_lines=oom, worker_reports=LED.worker_reports(work),
    )
