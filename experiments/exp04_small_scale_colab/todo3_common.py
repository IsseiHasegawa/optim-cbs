"""Shared parts of the exp04 TODO3 tools on Colab (todo/todo3.md revisions 1 and 2). Standard library only.

TODO3 runs train_small37_cbs.py (#37 with 8 layers and width 384, and stream M's record of the training's
microbatches at chosen steps). This module holds the table of runs, the names, the intervals of the supervisor, the
GPU rule (revision 2: the four A100s, SXM4 or PCIe, 40GB or 80GB), the record of a trial, its end status (todo2.md
revision 1's, and diverged), the rule of diverged, and the readers of the estimate records. The table has one row per
run and a later step adds rows to it: a row names its batch, its schedule, its stop step (None: the end of the
schedule), its estimate steps and the run that must be complete before it.

TODO2's readers of the exp04 lines and of the console (todo2_common.py) and the generic parts of exp04_common.py and
todo1_ledger.py are used as they are; none of them is changed.

Tests only: with EXP04_TEST=1, EXP04_T3_<name> replaces an operational interval of this module (EXP04_T_<name> does the
same for exp04_common.py); records made then carry test_mode: true. STALE_S is never replaced.
"""
import dataclasses
import json
import math
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402  (its generic parts only; it also puts scripts/ on sys.path)
import todo2_common as T2  # noqa: E402  (the readers of the exp04 lines and of the console)
import track3_log  # noqa: E402

CODE_REL = "experiments/exp04_small_scale_colab/train_small37_cbs.py"
CBS_REL = "experiments/exp04_small_scale_colab/exp04_cbs.py"
VOCAB, MB_TOKENS = T2.VOCAB, T2.MB_TOKENS
VAL_EVERY = T2.VAL_EVERY  # #37's val interval in steps (train_small37_cbs.py's args.val_every)
# The estimate records, written by exp04_cbs.py in the work dir (the training's --cbs-out)
CBS_TRAIN, CBS_EVENTS, CBS_SUMMARY = "cbs_train.jsonl", "cbs_events.jsonl", "cbs_summary.json"
CBS_FILES = (CBS_TRAIN, CBS_EVENTS, CBS_SUMMARY)


@dataclasses.dataclass(frozen=True)
class Run:
    """One row of the table: the arguments of train_small37_cbs.py and the run that must be complete before this one.
    stop_step None runs to the end of the schedule; cbs_steps () runs without the estimate record."""
    name: str
    num_layers: int
    model_dim: int
    batch_size: int
    schedule_tokens: int
    stop_step: int = None
    cbs_steps: tuple = ()
    after: str = None

    @property
    def train_steps(self):
        return self.schedule_tokens // self.batch_size

    @property
    def end_step(self):
        """The last val step: the stop step, or the end of the schedule."""
        return self.train_steps if self.stop_step is None else self.stop_step

    @property
    def end_tokens(self):
        return self.end_step * self.batch_size

    def val_steps(self):
        """The steps of the val lines of a run that reaches its end step (#37's: every VAL_EVERY and the last)."""
        return sorted(set(range(0, self.end_step + 1, VAL_EVERY)) | {self.end_step})

    def train_args(self, cbs_out=None):
        out = ["--num-layers", str(self.num_layers), "--model-dim", str(self.model_dim),
               "--batch-size", str(self.batch_size), "--schedule-tokens", str(self.schedule_tokens)]
        if self.stop_step is not None:
            out += ["--stop-step", str(self.stop_step)]
        if self.cbs_steps:
            if cbs_out is None:
                raise K.ToolError(f"{self.name}: the estimate record needs its folder")
            out += ["--cbs-steps", ",".join(str(s) for s in self.cbs_steps), "--cbs-out", str(cbs_out)]
        return out

    def problems(self):
        """The rules train_small37_cbs.py's parse_args applies, checked before anything is started."""
        out = []
        if min(self.num_layers, self.model_dim, self.batch_size, self.schedule_tokens) <= 0:
            out.append("every size must be positive")
        elif self.batch_size % MB_TOKENS:
            out.append(f"batch {self.batch_size} is not a multiple of {MB_TOKENS}")
        elif self.schedule_tokens % self.batch_size:
            out.append(f"schedule {self.schedule_tokens} is not a multiple of the batch {self.batch_size}")
        elif self.stop_step is not None and not (0 < self.stop_step <= self.train_steps
                                                 and self.stop_step % VAL_EVERY == 0):
            out.append(f"stop step {self.stop_step} is not a positive multiple of {VAL_EVERY} at most "
                       f"{self.train_steps}")
        else:
            steps = list(self.cbs_steps)
            if steps != sorted(set(steps)) or any(not isinstance(s, int) for s in steps):
                out.append(f"estimate steps {steps} are not ascending integers without repeats")
            elif steps and not 1 <= steps[0] <= steps[-1] <= self.end_step - 1:
                out.append(f"estimate steps {steps} are not in 1..{self.end_step - 1}")
        if not re.fullmatch(r"[a-z0-9]+", self.name):
            out.append(f"name {self.name!r} is not lowercase letters and digits")
        return out


def todo3_points(train_steps, n=8):
    """todo3.md "推定する点": floor(j K / n) for j = 1 .. n - 1, and the last step that trains, K - 1."""
    return tuple(j * train_steps // n for j in range(1, n)) + (train_steps - 1,)


# todo3.md "固定する条件" and "推定値の記録": 763 steps of 524,288 tokens (schedule 400,031,744), no stop step, the
# estimates at the eight points
RUNS = (
    Run("base", num_layers=8, model_dim=384, batch_size=524288, schedule_tokens=400031744,
        cbs_steps=(95, 190, 286, 381, 476, 572, 667, 762)),
)
BY_NAME = {r.name: r for r in RUNS}

# Names (todo3.md "記録"; the user's answer of 2026-12-12: job_type and the ledger role base): run_id = run name +
# _a<attempt>; it is also the W&B id and name
GROUP = "exp04-todo3"
EXPERIMENT = "exp04"
ROLE = "base"
RUN_ID = re.compile(r"^exp04-todo3-(?P<name>[a-z0-9]+)_a(?P<attempt>[1-9][0-9]*)$")

# End states: todo2.md revision 1's, and diverged (todo3.md "止める規則とやり直し"). Any of STOP_ALL keeps every
# later TODO3 run from starting.
STOP_ALL = T2.STOP_ALL + ("diverged",)
STATUSES = ("running", "complete", "interrupted") + STOP_ALL

# diverged: at a val of step 125 or later, the val loss is at least 0.1 above the val just before it. The values are
# compared as the log prints them (5 decimals), in decimal, so 0.1 exactly counts.
DIVERGE_FROM_STEP = 125
DIVERGE_RISE = Decimal("0.1")

# The target val loss (todo3.md "目標val lossの決め方"): the val loss at the last step + 0.01, 5 decimals
TARGET_MARGIN = Decimal("0.01")
TARGET_PLACES = Decimal("0.00001")

# Intervals in seconds (todo2.md revision 1's)
SMI_S = 5
HEARTBEAT_S = 60
DRIVE_SYNC_S = 60
CAP_S = 3600          # still training 1 h after torchrun started -> stopped_cap
START_WAIT_S = 120
POLL_S = 2
WATCH_S = 30
STALE_S = 600         # a heartbeat older than this, seen from another runtime: interrupted (never replaced)
TEST_TIMES = ("SMI_S", "HEARTBEAT_S", "DRIVE_SYNC_S", "CAP_S", "START_WAIT_S", "POLL_S", "WATCH_S")
HARD_GPU_HOUR_CAP = CAP_S / 3600
ESTIMATED_GPU_HOURS = 0.3  # todo3.md "費用": about 15 min of training, the estimates and the compile [guess]

# The GPUs TODO3 runs on, the four A100s, by the exact name nvidia-smi gives and their memory.total in MiB (todo3.md
# revision 2, 2026-12-13): Colab decides which one when A100 is chosen. env_probe --expect-a100 is TODO1's and TODO2's
# and stays as it is (the A100-SXM4-40GB only), so TODO3 sets its findings of kind gpu aside and applies this rule
# instead; its other findings stay. The two PCIe names and their memory.total under Colab's driver were not seen on
# Colab [unverified]: a GPU that nvidia-smi names or measures otherwise is refused.
GPUS = (("NVIDIA A100-SXM4-40GB", 40960), ("NVIDIA A100-SXM4-80GB", 81920), ("NVIDIA A100-PCIE-40GB", 40960),
        ("NVIDIA A100 80GB PCIe", 81920))

# The lines exp04_cbs.py adds to the log (and to the console)
CBS_CONFIG = re.compile(r"^muonh_cbs: config (\{.*\})$")


def tv(name):
    """An operational interval of this module, replaced by EXP04_T3_<name> in test mode only."""
    value = globals()[name]
    if name in TEST_TIMES and K.test_mode() and f"EXP04_T3_{name}" in os.environ:
        return float(os.environ[f"EXP04_T3_{name}"])
    return value


# ----------------------------------------------------------------------------- names, paths, Drive views

def run_id(name, attempt):
    if name not in BY_NAME:
        raise K.ToolError(f"unknown run {name!r} (one of {', '.join(BY_NAME)})")
    return f"{GROUP}-{name}_a{int(attempt)}"


def parse_run_id(rid):
    """(name, attempt) of a TODO3 run id of the table, or None."""
    m = RUN_ID.match(rid or "")
    if m is None or m["name"] not in BY_NAME:
        return None
    return m["name"], int(m["attempt"])


def default_drive():
    return K.mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo3"


def todo2_drive():
    return K.mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo2"


def current_file():
    return K.tmp_dir() / "todo3_current_run_id"


def code_path():
    return K.REPO / CODE_REL


def method(run):
    return f"muonh37_l{run.num_layers}_d{run.model_dim}"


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


def trials_by_name(drive):
    out = {name: [] for name in BY_NAME}
    for rid, rec in drive_trials(drive).items():
        name, attempt = parse_run_id(rid)
        out[name].append((attempt, rid, rec))
    return {k: sorted(v) for k, v in out.items()}


def model_parameters(num_layers, model_dim):
    return T2.model_parameters(num_layers, model_dim)


# ----------------------------------------------------------------------------- the GPU and the software

def gpu_accepted(name, mib):
    """Whether a GPU's name and memory.total (an int, as env_probe reads it) are one of GPUS."""
    return type(mib) is int and (name, mib) in GPUS


def gpu_text(name, mib):
    return f"{name} ({mib:,} MiB)" if type(mib) is int else f"{name} ({mib} MiB)"


def probe_problems(probe, code):
    """(problems, set_aside) of env_probe --expect-a100's record and exit code, read by todo3.md revision 2.
    set_aside: the reasons env_probe gave under kind gpu (its rule accepts the A100-SXM4-40GB only). problems: the GPU
    against GPUS, every other finding of env_probe as "<kind>: <reason>", and an exit code other than the one its
    findings give (1 with findings, 0 without)."""
    found = probe.get("failures") or []
    aside = [f.get("reason") for f in found if f.get("kind") == "gpu"]
    problems = []
    name, mib = probe.get("gpu_name"), probe.get("gpu_memory_total_mib")
    if not gpu_accepted(name, mib):
        problems.append(f"gpu: GPU {name!r}, memory.total {mib} MiB; one of "
                        + ", ".join(gpu_text(n, m) for n, m in GPUS) + " expected (todo3.md revision 2)"
                        + (f" ({probe['gpu_error']})" if probe.get("gpu_error") else ""))
    problems += [f"{f.get('kind')}: {f.get('reason')}" for f in found if f.get("kind") != "gpu"]
    if code != (1 if found else 0):
        problems.append(f"env_probe exit {code}")
    return problems, aside


def probe_detail(probe, aside):
    """The start check's line: the GPU, the software, and env_probe's GPU findings that were set aside."""
    out = (f"{gpu_text(probe.get('gpu_name'), probe.get('gpu_memory_total_mib'))}, torch {probe.get('torch')}, "
           f"CUDA {probe.get('cuda')}, driver {probe.get('gpu_driver')}")
    if aside:
        out += "; env_probe's A100-SXM4-40GB-only GPU findings set aside (todo3.md revision 2): " + "; ".join(aside)
    return out


# ----------------------------------------------------------------------------- the val lines and diverged

def val_texts_of(data):
    """[(step, total, val loss as printed)] of the complete val lines in the bytes of a log."""
    out = []
    for text in T2.complete_lines(data):
        m = track3_log.VAL_LINE.match(text)
        if m:
            out.append((int(m[1]), int(m[2]), m[3]))
    return out


def val_texts(folder):
    """val_texts_of the logs in folder/logs, in their order."""
    out = []
    for path in LED.log_files(folder):
        try:
            out += val_texts_of(path.read_bytes())
        except OSError:
            continue
    return out


def finite_decimal(text):
    try:
        d = Decimal(text)
    except (InvalidOperation, TypeError):
        return None
    return d if d.is_finite() else None


def diverged_in(folder):
    """diverged_point of each log in folder/logs on its own (a second log starts again at step 0), the first found."""
    for path in LED.log_files(folder):
        try:
            jump = diverged_point(val_texts_of(path.read_bytes()))
        except OSError:
            continue
        if jump is not None:
            return jump
    return None


def diverged_point(texts):
    """The first val of step DIVERGE_FROM_STEP or later whose val loss is at least DIVERGE_RISE above the val just
    before it, or None. texts: [(step, total, text)] in log order. A non-finite value is the nonfinite rule's."""
    for (s0, _, v0), (s1, _, v1) in zip(texts, texts[1:]):
        a, b = finite_decimal(v0), finite_decimal(v1)
        if s1 >= DIVERGE_FROM_STEP and a is not None and b is not None and b - a >= DIVERGE_RISE:
            return dict(step=s1, val_loss=v1, previous_step=s0, previous_val_loss=v0, rise=str(b - a))
    return None


def target_val_loss(text):
    """(the target as text with 5 decimals, as a float) from the last val loss as printed, or (None, None)."""
    d = finite_decimal(text)
    if d is None:
        return None, None
    t = (d + TARGET_MARGIN).quantize(TARGET_PLACES)
    return str(t), float(t)


# ----------------------------------------------------------------------------- the estimate records

def read_jsonl(path):
    """(rows, lines that cannot be read) of a JSON-lines file; a line still being written is not read."""
    rows, bad = [], []
    try:
        data = LED.complete_part(Path(path).read_bytes())
    except OSError:
        return rows, ["missing"]
    for n, raw in enumerate(data.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
        except ValueError as e:
            bad.append(f"line {n}: {e}")
    return rows, bad


def cbs_config(data):
    """The config line exp04_cbs.py prints into the log, or None."""
    for text in T2.complete_lines(data):
        m = CBS_CONFIG.match(text)
        if m:
            try:
                return json.loads(m[1])
            except ValueError:
                return None
    return None


def point_valid(row):
    """todo3.md revision 1 "合格基準": valid unless the status is invalid, with the MuonH estimates in the row.
    no_estimate (Algorithm 1 did not update, e.g. LR multiplier below 0.1) is valid."""
    if row is None:
        return False, "no record"
    if row.get("status") == "invalid":
        return False, f"invalid: {row.get('reason')}"
    if not isinstance((row.get("estimates") or {}).get("muonh"), dict):
        return False, f"no MuonH estimates (status {row.get('status')})"
    return True, None


def cbs_points(folder, steps):
    """The estimate record of each planned step: [dict(step, m, status, valid, why, seconds)], the rows of steps that
    were not planned, and the lines that cannot be read."""
    rows, bad = read_jsonl(Path(folder) / CBS_TRAIN)
    by_step = {}
    extra = []
    for r in rows:
        s = r.get("step")
        if s in steps and s not in by_step:
            by_step[s] = r
        else:
            extra.append(s)
    out = []
    for m, s in enumerate(steps, 1):
        r = by_step.get(s)
        ok, why = point_valid(r)
        sec = (r or {}).get("seconds")
        out.append(dict(step=s, m=m, status=(r or {}).get("status"), valid=ok, why=why,
                        seconds=sec.get("total") if isinstance(sec, dict) else None))
    return out, extra, bad


# ----------------------------------------------------------------------------- the record

def new_record(*, run, attempt, retry_of, failed_starts, commit, probe, manifest_sha, work_dir, drive_dir, run_env,
               command, test_mode):
    rid = run_id(run.name, attempt)
    code_sha = K.sha256_file(code_path())
    now = K.utc_now()
    rec = dict(
        # the 19 required fields (protocol sec. 13.2, as exp03 and exp04 TODO1, TODO2)
        run_id=rid, protocol_revision=commit, role=ROLE, method=method(run),
        horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch_size // 1024,
        tokens_per_update=run.batch_size, seed_role="none", seed="torch_default",
        model_parameters=model_parameters(run.num_layers, run.model_dim), planned_tokens=run.end_tokens,
        gpu_model=probe.get("gpu_name"), gpu_count=1, estimated_gpu_hours=ESTIMATED_GPU_HOURS,
        hard_gpu_hour_cap=HARD_GPU_HOUR_CAP, data_manifest_hash=manifest_sha, optimizer_config_hash=code_sha,
        lr_schedule_hash=code_sha, experiment=EXPERIMENT,
        # the run
        name=run.name, attempt=attempt, retry_of=retry_of, failed_starts_before=list(failed_starts),
        run_row=dataclasses.asdict(run), train_args=run.train_args(cbs_out=work_dir), num_layers=run.num_layers,
        model_dim=run.model_dim, batch_size=run.batch_size, schedule_tokens=run.schedule_tokens,
        train_steps=run.train_steps, stop_step=run.stop_step, end_step=run.end_step, cbs_steps=list(run.cbs_steps),
        code_file=CODE_REL, code_sha256=code_sha, cbs_file=CBS_REL, cbs_sha256=K.sha256_file(K.REPO / CBS_REL),
        command=list(command),
        # where it runs
        runtime_id=K.runtime_id(), boot_id=K.boot_id(), test_mode=test_mode, env_probe=probe,
        gpu_name=probe.get("gpu_name"), gpu_memory_total_mib=probe.get("gpu_memory_total_mib"),
        software={k: probe.get(k) for k in K.VERSION_KEYS}, pip_freeze_sha256=probe.get("pip_freeze_sha256"),
        torchrun=probe.get("torchrun"), env=K.env_record(run_env),
        start_time=K.iso(now), start_epoch=now.timestamp(), work_dir=str(work_dir), drive_dir=str(drive_dir),
        smi_interval_s=tv("SMI_S"), cap_s=tv("CAP_S"),
        heartbeats=[], stop_requests_accepted=[], stop_requests_ignored=[],
        status="running", status_note=None, drive_pending=False,
        wandb_run_id=rid, wandb_run_name=rid, wandb_group=GROUP, wandb_status="not_attempted", wandb_url=None,
    )
    LED.check_required(rec)
    return rec


def status_of(*, run, tool_error, stop_kind, exit_code, logs, code_matches, oom, diverged):
    """(status, note): the first rule that holds (todo2.md revision 1, todo3.md). logs: [(path, Log or None, error)];
    diverged: diverged_point() of the log, or None."""
    if tool_error:
        return "tool_error", tool_error
    if stop_kind == "user":
        return "stopped_by_user", "a stop request was accepted while training ran"
    if stop_kind == "cap":
        return "stopped_cap", f"training still ran {tv('CAP_S'):g} s after torchrun started"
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
            last = t.last()
            if last is None or last.step != run.end_step:
                problems.append(f"the last val line is at step {last.step if last else None}, "
                                f"{run.end_step} expected")
    if code_matches is not True:
        problems.append(f"code_in_log_matches is {code_matches}")
    if not problems:
        return "complete", None
    if exit_code != 0 and oom:
        return "oom", f"{'; '.join(problems)}; torchrun.out: {oom[0]}"
    return "exception", "; ".join(problems)


def timing_complete(timing, points, run):
    """Every exp04 timing record the measured values need, for a run that reached its end step."""
    if timing is None:
        return False
    steps = [p.step for p in points]
    val_steps = [v["step"] for v in timing["vals"]]
    return (timing["process_start"] is not None and {1, 50} <= set(timing["step_end"])
            and val_steps == steps and steps == run.val_steps() and not timing["malformed"])


def finish_fields(work, rec, *, exit_code, tool_error, stop_kind):
    """The end of a trial from its work dir: the status and what the log, the console, nvidia-smi and the estimate
    records hold."""
    work = Path(work)
    run = BY_NAME[rec["name"]]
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
    oom = LED.oom_lines(work)
    texts = val_texts(work)
    jump = diverged_in(work)
    status, note = status_of(run=run, tool_error=tool_error, stop_kind=stop_kind, exit_code=exit_code, logs=logs,
                             code_matches=matches, oom=oom, diverged=jump)
    points = []
    if len(logs) == 1 and logs[0][1] is not None and logs[0][1].trials:
        points = logs[0][1].trials[0].points
    data = paths[0].read_bytes() if len(paths) == 1 else None
    timing = T2.read_timing(data) if data is not None else None
    train = T2.train_lines(work / "torchrun.out")
    rows, bad = LED.smi_rows(work / "gpu_memory.csv")
    last = points[-1] if points else None
    torch_max = max((v["max_memory_allocated"] for v in (timing or {}).get("vals", [])), default=None)
    cbs, extra, cbs_bad = cbs_points(work, run.cbs_steps) if run.cbs_steps else ([], [], [])
    # todo3.md "目標val lossの決め方": from a complete trial only, the last val as the log prints it
    final = [x for x in texts if x[0] == run.end_step and x[1] == run.train_steps]
    final_text = final[-1][2] if status == "complete" and final else None
    target_text, _ = target_val_loss(final_text) if final_text is not None else (None, None)
    return dict(
        status=status, status_note=note, end_time=K.iso(), end_epoch=K.utc_now().timestamp(),
        torchrun_exit_code=exit_code, track3_logs=[p.name for p in paths],
        track3_log_sha256=K.sha256_file(paths[0]) if len(paths) == 1 else None,
        code_in_log_matches=matches, running_pytorch=header, exp04_args=(timing or {}).get("args"),
        val_points=[[p.step, p.val_loss, p.train_time] for p in points], diverged=jump,
        final_val_loss_text=final_text, target_val_loss=target_text,
        final_step=last.step if last else None, tokens_trained=last.step * run.batch_size if last else None,
        last_train_step=train[-1][0] if train else None, timing=timing,
        timing_complete=timing_complete(timing, points, run) if status == "complete" else None,
        torch_max_memory_allocated_bytes=torch_max, gpu_memory_used_max_mib=max((u for _, u in rows), default=None),
        gpu_memory_samples=len(rows), gpu_memory_bad_lines=bad, oom_lines=oom, worker_reports=LED.worker_reports(work),
        cbs_config=cbs_config(data) if data is not None else None, cbs_points=cbs,
        cbs_points_valid=sum(p["valid"] for p in cbs), cbs_rows_not_planned=extra, cbs_bad_lines=cbs_bad,
        cbs_files={n: (work / n).exists() for n in CBS_FILES},
    )
