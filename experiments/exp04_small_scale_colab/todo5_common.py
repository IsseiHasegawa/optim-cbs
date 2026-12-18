"""Shared parts of the exp04 TODO5 tools on Colab (todo/todo5.md). Standard library only.

TODO5 runs train_small37_mulr.py: TODO4's train_small37_sweep.py with MuonH's momentum mu (0.95 or 0), MuonH's LR at
batch 524,288 (LR_ref, moved to the batch by sqrt(kappa)) and the rule of the auxiliary AdamW's LRs (sqrt, TODO4's; ref,
#37's at every batch) as arguments. This module holds the fixed values of todo5.md, the runs (mu, LR_ref, batch, aux
rule, K, seed) and their names, the settings a run must print, the time estimate and the cap, the record of a trial,
its end status (TODO4's), and the Drive views. Which run comes next is decided by a plan (todo5_lr.py for stage 1),
never by a person.

The run id (CLAUDE.md sec. 5, TODO5): exp04-todo5-mu<mu x 1000, 4 digits>_lr<LR_ref>_b<batch>[_auxref]_k<K>_s<seed>
_a<attempt>. LR_ref has 4 significant digits, trailing zeros kept, with p for the decimal point (0.018 -> 0p01800);
_auxref marks the aux rule ref. A value has one spelling only: parse_run_id refuses any other.

The earlier tools (todo4_common.py and those it imports) are used as they are; none of them is changed.

Tests only: with EXP04_TEST=1, EXP04_T5_<name> replaces an operational interval of this module (EXP04_T_<name> does the
same for exp04_common.py); EXP04_T5_CAP_S replaces every run's cap. Records made then carry test_mode: true. STALE_S is
never replaced.
"""
import dataclasses
import json
import math
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402  (its generic parts only; it also puts scripts/ on sys.path)
import todo2_common as T2  # noqa: E402  (the readers of the exp04 lines and of the console)
import todo3_common as T3  # noqa: E402  (the GPU rule, diverged, the val texts)
import todo4_common as C4  # noqa: E402  (TODO4's fixed values, the val rule and the time estimate)

CODE_REL = "experiments/exp04_small_scale_colab/train_small37_mulr.py"
NUM_LAYERS, MODEL_DIM, SEQ = C4.NUM_LAYERS, C4.MODEL_DIM, C4.SEQ
REF_BATCH = C4.REF_BATCH                # LR_ref is MuonH's LR at this batch (kappa = 1)
VAL_EVERY_TOKENS = C4.VAL_EVERY_TOKENS
VAL_MB_SEQ = C4.VAL_MB_SEQ
STEP = C4.STEP
TARGET_TEXT = C4.TARGET_TEXT            # 3.89389, todo5.md "固定する条件"

# todo5.md "変える条件": the two momenta, as mu x 1000
MU_WITH, MU_WITHOUT = 950, 0
MUS = (MU_WITH, MU_WITHOUT)
LR_SIG = 4                              # LR_ref's significant digits (todo5.md "段階1の細かい規則")
LR_MAX = Decimal(1000)                  # an LR_ref of 1000 or more has no p in its 4-digit spelling
BATCHES = (65536, 131072, 262144, 524288, 1048576, 2097152)
AUX_RULES = ("sqrt", "ref")
SEEDS = (1, 2)
# K_max(b): 1.2e9 tokens / b for beta 0.95, 1.6e9 for beta 0 (todo5.md "Kの決め方"), cut down to a multiple of 25
K_MAX_TOKENS = {MU_WITH: 1_200_000_000, MU_WITHOUT: 1_600_000_000}

# Stage 1, the LR search (todo5.md "学習率の決め方" 1): batch 524,288, K = 763, seed 2, aux rule sqrt
SCAN_BATCH, SCAN_K, SCAN_SEED, SCAN_AUX = REF_BATCH, 763, 2, "sqrt"
ROLE_SCAN = "lrscan"
WANDB_ID_MAX = 64

# The TODO4 run that is beta 0.95's 1x point (LR_ref 0.018): its Drive record must say exactly this, or nothing is
# planned. TODO4's folder is only read.
TODO4_REF_ID = "exp04-todo4-b524288_k763_s2_a1"
TODO4_REF_L_TEXT = "3.88474"

# Names (CLAUDE.md sec. 5, TODO5)
GROUP = "exp04-todo5"
EXPERIMENT = "exp04"
METHOD = "muonh37_l8_d384_mulr"
RUN_ID = re.compile(r"^exp04-todo5-mu(?P<mu>[0-9]{4})_lr(?P<lr>[0-9]+p[0-9]+)_b(?P<batch>[1-9][0-9]*)"
                    r"(?P<aux>_auxref)?_k(?P<K>[1-9][0-9]*)_s(?P<seed>[1-9][0-9]*)_a(?P<attempt>[1-9][0-9]*)$")

# End states: TODO4's. In stage 1, diverged and nonfinite mean "this LR cannot be chosen" (todo5.md "段階1の細かい規則");
# every other one stops the plan (stop and ask); interrupted is run again with the next attempt number.
NOT_CHOSEN = ("diverged", "nonfinite")
STOP_ASK = tuple(s for s in T3.STOP_ALL if s not in NOT_CHOSEN)
STATUSES = ("running", "complete", "interrupted") + T3.STOP_ALL

# Intervals in seconds (TODO4's); the cap is per run (cap_s)
SMI_S = 5
HEARTBEAT_S = 60
DRIVE_SYNC_S = 60
START_WAIT_S = 120
POLL_S = 2
WATCH_S = 30
STALE_S = 600         # a heartbeat older than this, seen from another runtime: interrupted (never replaced)
CAP_MIN_S = 3600      # todo4.md: the cap is the larger of twice the estimate and 1 h (todo5.md: TODO4's rules)
TEST_TIMES = ("SMI_S", "HEARTBEAT_S", "DRIVE_SYNC_S", "START_WAIT_S", "POLL_S", "WATCH_S")

INIT_LINE = re.compile(r"^todo5_init: seed:(\S+) params_sha256:([0-9a-f]{64})$")
HPARAMS_LINE = re.compile(r"^todo5_hparams: (\{.*\})$")


def tv(name):
    """An operational interval of this module, replaced by EXP04_T5_<name> in test mode only."""
    value = globals()[name]
    if name in TEST_TIMES and K.test_mode() and f"EXP04_T5_{name}" in os.environ:
        return float(os.environ[f"EXP04_T5_{name}"])
    return value


# ----------------------------------------------------------------------------- LR_ref and mu as text

def lr4(x):
    """x (a Decimal, an int or a float) to 4 significant digits, rounded half up (the user's answer of 2026-12-18 on
    todo5.md "段階1の細かい規則"); a float is read by its shortest decimal spelling (repr)."""
    if isinstance(x, float):
        x = Decimal(repr(x))
    d = Decimal(x)
    if not d.is_finite() or d <= 0:
        raise K.ToolError(f"an LR must be a positive number, not {x!r}")
    exp = d.adjusted() - (LR_SIG - 1)
    r = d.quantize(Decimal(1).scaleb(exp), rounding=ROUND_HALF_UP)
    if r.adjusted() != d.adjusted():  # 0.099995 -> 0.10000: one digit too many after the carry
        r = r.quantize(Decimal(1).scaleb(exp + 1), rounding=ROUND_HALF_UP)
    return r


def lr_text(x):
    """The one spelling of an LR_ref: 4 significant digits, trailing zeros kept, no exponent (0.018 -> "0.01800")."""
    r = lr4(x)
    if r >= LR_MAX:
        raise K.ToolError(f"LR_ref {r} is 1000 or more: it has no spelling in the run id")
    return format(r, "f")


def lr_times(lr, factor):
    """LR_ref x factor, rounded to 4 significant digits (factor a Decimal, an int or the text of a number)."""
    with localcontext() as ctx:
        ctx.prec = 50
        return lr4(Decimal(lr) * Decimal(factor))


def sqrt2():
    with localcontext() as ctx:
        ctx.prec = 50
        return Decimal(2).sqrt()


def mu_text(mu1000):
    """mu as the training reads it: "0.950" for 950, "0.000" for 0."""
    return format(Decimal(int(mu1000)).scaleb(-3), "f")


def mu_value(mu1000):
    return int(mu1000) / 1000


# ----------------------------------------------------------------------------- the settings of a run

def kappa(batch):
    return Fraction(batch, REF_BATCH)


def batch_hparams(batch, lr_ref, aux):
    """todo4.md "batchごとの設定" with MuonH's LR from LR_ref and the aux rule (todo5.md "学習率の決め方" 6, 7 (b)),
    computed as train_small37_mulr.py's batch_hparams(batch, "todo4", float(LR_ref), aux) computes them (the tests
    compare the two): MuonH lr LR_ref sqrt(kappa); the AdamW lrs #37's x sqrt(kappa) (sqrt) or #37's (ref); beta2
    0.95^kappa under both."""
    k = batch / REF_BATCH
    root = math.sqrt(k)
    hp = dict(muon_lr=float(lr_ref) * root, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195,
              adam_beta1=0.8, adam_beta2=0.95 ** k)
    if aux == "sqrt":
        hp.update(adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root, adam_lr_scalar=0.0195 * root)
    return hp


def k_max(mu1000, batch):
    n = K_MAX_TOKENS[mu1000] // batch
    return n - n % STEP


# ----------------------------------------------------------------------------- a run

@dataclasses.dataclass(frozen=True)
class Run:
    """One run of TODO5: MuonH's momentum (mu x 1000), LR_ref (its one text spelling), the batch (tokens), the aux
    rule, the length K (steps) and the seed. Stage 1's runs (role lrscan) are those at batch 524,288, K = 763, seed 2
    and aux rule sqrt; the later stages' roles are fixed when they are requested."""
    mu1000: int
    lr: str
    batch: int
    K: int
    seed: int
    aux: str = "sqrt"

    @property
    def key(self):
        return (self.mu1000, self.lr, self.batch, self.aux, self.K, self.seed)

    @property
    def lr_dec(self):
        return Decimal(self.lr)

    @property
    def mu(self):
        return mu_value(self.mu1000)

    @property
    def name(self):
        aux = "_auxref" if self.aux == "ref" else ""
        return f"mu{self.mu1000:04d}_lr{self.lr.replace('.', 'p')}_b{self.batch}{aux}_k{self.K}_s{self.seed}"

    @property
    def role(self):
        if (self.batch, self.K, self.seed, self.aux) == (SCAN_BATCH, SCAN_K, SCAN_SEED, SCAN_AUX):
            return ROLE_SCAN
        return None

    @property
    def microbatch(self):
        return 64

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

    def _todo4(self):
        return C4.Run(self.batch, self.K, self.seed)

    def val_steps(self):
        """Step 0, the first step at which the tokens trained reach each multiple of 65,536,000, and step K (TODO4's
        rule)."""
        return self._todo4().val_steps()

    def hparams(self):
        return batch_hparams(self.batch, self.lr_dec, self.aux)

    def train_args(self):
        return ["--num-layers", str(NUM_LAYERS), "--model-dim", str(MODEL_DIM), "--batch-size", str(self.batch),
                "--schedule-tokens", str(self.schedule_tokens), "--val-every-tokens", str(VAL_EVERY_TOKENS),
                "--microbatch", str(self.microbatch), "--batch-rule", "todo4", "--seed", str(self.seed),
                "--muon-mu", mu_text(self.mu1000), "--muon-lr-ref", self.lr, "--aux-lr-rule", self.aux]

    def estimate_s(self):
        """TODO4's estimate (the same model and speed; mu does not change the time of a step)."""
        return self._todo4().estimate_s()

    def cap_s(self):
        """The larger of twice the estimate and 1 h (EXP04_T5_CAP_S in tests)."""
        if K.test_mode() and "EXP04_T5_CAP_S" in os.environ:
            return float(os.environ["EXP04_T5_CAP_S"])
        return max(2 * self.estimate_s(), CAP_MIN_S)

    def problems(self):
        """The rules train_small37_mulr.py's parse_args applies and todo5.md's, checked before anything starts."""
        out = []
        if self.mu1000 not in MUS:
            out.append(f"mu {mu_text(self.mu1000)} is not one of todo5.md's 0.95 and 0")
        try:
            if lr_text(self.lr) != self.lr:
                out.append(f"LR_ref {self.lr!r} is not spelled with 4 significant digits ({lr_text(self.lr)})")
        except (K.ToolError, InvalidOperation, ValueError) as e:
            out.append(f"LR_ref {self.lr!r}: {e}")
        if self.batch not in BATCHES:
            out.append(f"batch {self.batch} is not one of todo5.md's {BATCHES}")
        if self.aux not in AUX_RULES:
            out.append(f"aux rule {self.aux!r} is not one of {AUX_RULES}")
        if self.seed not in SEEDS:
            out.append(f"seed {self.seed} is not 1 or 2")
        kmax = k_max(self.mu1000, self.batch) if self.mu1000 in MUS and self.batch in BATCHES else None
        if self.role != ROLE_SCAN and not (kmax and STEP <= self.K <= kmax and self.K % STEP == 0):
            out.append(f"K {self.K} is not a multiple of {STEP} in {STEP}..{kmax}")
        if self.batch % (self.microbatch * SEQ):
            out.append(f"batch {self.batch} is not a multiple of {self.microbatch} x {SEQ} tokens")
        # W&B's id holds 64 characters; attempts up to 99 must fit
        if not out and len(run_id(self, 99)) > WANDB_ID_MAX:
            out.append(f"the run id {run_id(self, 99)} is longer than {WANDB_ID_MAX} characters")
        return out


def scan_run(mu1000, lr):
    """Stage 1's run at this mu and LR_ref (batch 524,288, K = 763, seed 2, aux rule sqrt)."""
    return Run(int(mu1000), lr_text(lr), SCAN_BATCH, SCAN_K, SCAN_SEED, SCAN_AUX)


def run_id(run, attempt):
    return f"{GROUP}-{run.name}_a{int(attempt)}"


def parse_run_id(rid):
    """(Run, attempt) of a TODO5 run id, or None; None also for a value spelled another way than its one spelling."""
    m = RUN_ID.match(rid or "")
    if m is None:
        return None
    text = m["lr"].replace("p", ".")
    try:
        if lr_text(text) != text:
            return None
    except (K.ToolError, InvalidOperation, ValueError):
        return None
    run = Run(int(m["mu"]), text, int(m["batch"]), int(m["K"]), int(m["seed"]), "ref" if m["aux"] else "sqrt")
    return run, int(m["attempt"])


def expected_hparams_line(run):
    """The todo5_hparams line's JSON as train_small37_mulr.py prints it for this run."""
    hp = run.hparams()
    return dict(batch_rule="todo4", kappa=str(kappa(run.batch)), microbatch=run.microbatch, val_microbatch=VAL_MB_SEQ,
                val_every_tokens=VAL_EVERY_TOKENS, seed=run.seed, muon_lr_ref=float(run.lr), aux_lr_rule=run.aux,
                cbs_steps=[],
                adamw=[dict(lr=hp[k], betas=[hp["adam_beta1"], hp["adam_beta2"]], eps=1e-10, weight_decay=0.001,
                            cooldown_frac=0.85) for k in ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")],
                muonh=[dict(lr=hp["muon_lr"], mu=run.mu, cooldown_frac=1.0)])


def settings_hash(run):
    return K.sha256_bytes(json.dumps(expected_hparams_line(run), sort_keys=True).encode())


# ----------------------------------------------------------------------------- paths and Drive views

def default_drive():
    return K.mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo5"


def todo4_drive():
    return C4.default_drive()


def plan_dir(drive):
    return Path(drive) / "plan"


def check_dir(drive):
    return Path(drive) / "check"


def current_file():
    return K.tmp_dir() / "todo5_current_run_id"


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
    return {k: sorted(v, key=lambda x: x[0]) for k, v in sorted(out.items(), key=lambda kv: kv[0].name)}


def todo4_ref(todo4_folder):
    """Beta 0.95's 1x point (todo5.md "学習率の決め方" 1) from its TODO4 record on Drive: (point, record). It must say
    batch 524,288, K 763, seed 2, complete, final val loss 3.88474, MuonH lr 0.018 and mu 0.95 as logged, and the
    settings TODO4 expected; anything else stops the plan. Nothing is written to TODO4's folder."""
    path = Path(todo4_folder) / TODO4_REF_ID / "ledger.json"
    if not path.exists():
        raise K.ToolError(f"{path} does not exist: TODO4's run at LR 0.018 is beta 0.95's 1x point (todo5.md); "
                          "nothing is planned (stop and ask)")
    rec = K.read_json(path)
    want = dict(run_id=TODO4_REF_ID, status="complete", batch_size=SCAN_BATCH, K=SCAN_K, train_steps=SCAN_K,
                final_step=SCAN_K, seed=SCAN_SEED, final_val_loss_text=TODO4_REF_L_TEXT, hparams_match=True)
    wrong = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    muonh = ((rec.get("hparams_logged") or {}).get("muonh") or [{}])[0]
    if (muonh.get("lr"), muonh.get("mu")) != (0.018, 0.95):
        wrong["hparams_logged.muonh"] = muonh
    if (rec.get("hparams") or {}).get("muon_lr") != 0.018:
        wrong["hparams.muon_lr"] = (rec.get("hparams") or {}).get("muon_lr")
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("params_sha256"))):
        wrong["params_sha256"] = rec.get("params_sha256")
    if rec.get("test_mode") and not K.test_mode():
        wrong["test_mode"] = True
    if wrong:
        raise K.ToolError(f"TODO4's record {path} differs from todo5.md's: {wrong} (expected {want}, MuonH lr 0.018 "
                          "and mu 0.95 as logged, and an initial parameters' SHA-256); nothing is planned (stop and "
                          "ask)")
    point = dict(run_id=TODO4_REF_ID, mu1000=MU_WITH, lr=lr_text("0.018"), L_text=TODO4_REF_L_TEXT, state="complete",
                 status="complete", params_sha256=rec["params_sha256"], gpu_name=rec.get("gpu_name"),
                 elapsed_s=rec.get("elapsed_s"), source="todo4")
    return point, rec


# ----------------------------------------------------------------------------- the log

def log_lines(data):
    return T2.complete_lines(data)


def init_line(data):
    """(seed text, params SHA-256) of the todo5_init line, or None."""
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


# ----------------------------------------------------------------------------- the record

def new_record(*, run, attempt, retry_of, failed_starts, commit, probe, manifest_sha, work_dir, drive_dir, run_env,
               command, plan_ref, test_mode):
    rid = run_id(run, attempt)
    code_sha = K.sha256_file(code_path())
    now = K.utc_now()
    est, cap = run.estimate_s(), run.cap_s()
    rec = dict(
        # the 19 required fields (protocol sec. 13.2, as exp03 and exp04 TODO1 to TODO4)
        run_id=rid, protocol_revision=commit, role=run.role, method=METHOD,
        horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch // SEQ,
        tokens_per_update=run.batch, seed_role=run.role, seed=run.seed,
        model_parameters=model_parameters(), planned_tokens=run.end_tokens,
        gpu_model=probe.get("gpu_name"), gpu_count=1, estimated_gpu_hours=round(est / 3600, 4),
        hard_gpu_hour_cap=round(cap / 3600, 4), data_manifest_hash=manifest_sha,
        optimizer_config_hash=settings_hash(run), lr_schedule_hash=code_sha, experiment=EXPERIMENT,
        # the run
        name=run.name, mu=run.mu, mu_text=mu_text(run.mu1000), lr_ref=run.lr, aux_lr_rule=run.aux,
        batch_size=run.batch, K=run.K, train_steps=run.K, end_step=run.K, stop_step=None,
        schedule_tokens=run.schedule_tokens, microbatch=run.microbatch, val_every_tokens=VAL_EVERY_TOKENS,
        val_steps_planned=run.val_steps(), kappa=str(kappa(run.batch)), hparams=run.hparams(),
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
    """(status, note): the first rule that holds (todo4_common.status_of's, with the todo5 lines)."""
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
        problems.append(f"the todo5_init line is {init}, seed {run.seed} expected")
    if hparams_ok is not True:
        problems.append("the todo5_hparams line differs from the settings of this run (mu, LR_ref, aux rule, batch)")
    if not problems:
        return "complete", None
    if exit_code != 0 and oom:
        return "oom", f"{'; '.join(problems)}; torchrun.out: {oom[0]}"
    return "exception", "; ".join(problems)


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
        final_val_loss_text=final_text, reached_target=None if d is None else d <= C4.TARGET,
        final_step=last.step if last else None, tokens_trained=last.step * run.batch if last else None,
        last_train_step=train[-1][0] if train else None, timing=timing,
        timing_complete=C4.timing_complete(timing, points, run) if status == "complete" else None,
        elapsed_s=None if start is None else round(K.utc_now().timestamp() - start, 1),
        torch_max_memory_allocated_bytes=torch_max, gpu_memory_used_max_mib=max((u for _, u in rows), default=None),
        gpu_memory_samples=len(rows), gpu_memory_bad_lines=bad, oom_lines=oom, worker_reports=LED.worker_reports(work),
    )
