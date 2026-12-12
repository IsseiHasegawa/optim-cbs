"""Shared parts of the exp04 TODO2 tools on Colab (todo/todo2.md, revision 1). Standard library only.

TODO2 runs train_small37.py (#37 with 8 layers and width 384) for a short time at two batches and measures its speed.
This module holds the table of runs (one row per run: a later step adds rows or makes a table of its own), the names,
the intervals of the supervisor, the record of a trial, its end status, and the readers of the lines train_small37.py
adds to its log (exp04_args, exp04_timing) and of the per-step console lines. The generic parts (environments without
secrets, Drive writes, stopping a process tree, the Track 3 log reader, closing a record on Drive) come from
exp04_common.py and todo1_ledger.py, which TODO2 uses as they are and never changes.

Tests only: with EXP04_TEST=1, EXP04_T2_<name> replaces an operational interval of this module (EXP04_T_<name> does
the same for exp04_common.py); records made then carry test_mode: true. STALE_S is never replaced.
"""
import dataclasses
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402  (its generic parts only; it also puts scripts/ on sys.path)
import track3_log  # noqa: E402

CODE_REL = "experiments/exp04_small_scale_colab/train_small37.py"
VOCAB = 50304
HEAD_DIM = 128
MB_TOKENS = 64 * 1024  # #37's microbatch: 64 sequences of 1,024 tokens
VAL_EVERY = 125        # #37's val interval in steps


@dataclasses.dataclass(frozen=True)
class Run:
    """One row of the table: the arguments of train_small37.py and the run that must be complete before this one."""
    name: str
    num_layers: int
    model_dim: int
    batch_size: int
    schedule_tokens: int
    stop_step: int
    after: str = None

    @property
    def train_steps(self):
        return self.schedule_tokens // self.batch_size

    @property
    def stop_tokens(self):
        return self.stop_step * self.batch_size

    def train_args(self):
        return ["--num-layers", str(self.num_layers), "--model-dim", str(self.model_dim),
                "--batch-size", str(self.batch_size), "--schedule-tokens", str(self.schedule_tokens),
                "--stop-step", str(self.stop_step)]

    def problems(self):
        """The rules train_small37.py's parse_args applies, checked before anything is started."""
        out = []
        if min(self.num_layers, self.model_dim, self.batch_size, self.schedule_tokens) <= 0:
            out.append("every size must be positive")
        elif self.batch_size % MB_TOKENS:
            out.append(f"batch {self.batch_size} is not a multiple of {MB_TOKENS}")
        elif self.schedule_tokens % self.batch_size:
            out.append(f"schedule {self.schedule_tokens} is not a multiple of the batch {self.batch_size}")
        elif not (0 < self.stop_step <= self.train_steps and self.stop_step % VAL_EVERY == 0):
            out.append(f"stop step {self.stop_step} is not a positive multiple of {VAL_EVERY} at most "
                       f"{self.train_steps}")
        if not re.fullmatch(r"[a-z0-9]+", self.name):
            out.append(f"name {self.name!r} is not lowercase letters and digits")
        return out


# todo2.md "固定する条件" and "手順", exactly (the user's answer of 2026-12-12). b65k starts only after b524k is
# complete (revision 1).
RUNS = (
    Run("b524k", num_layers=8, model_dim=384, batch_size=524288, schedule_tokens=367001600, stop_step=250),
    Run("b65k", num_layers=8, model_dim=384, batch_size=65536, schedule_tokens=367001600, stop_step=2000,
        after="b524k"),
)
BY_NAME = {r.name: r for r in RUNS}

# Names (todo2.md "記録", revision 1): run_id = run name + _a<attempt>; it is also the W&B id and name
GROUP = "exp04-todo2"
EXPERIMENT = "exp04"
ROLE = "timing"
RUN_ID = re.compile(r"^exp04-todo2-(?P<name>[a-z0-9]+)_a(?P<attempt>[1-9][0-9]*)$")

# End states (todo2.md revision 1). Any of STOP_ALL keeps every later TODO2 run from starting.
STOP_ALL = ("oom", "nonfinite", "exception", "tool_error", "stopped_by_user", "stopped_cap")
STATUSES = ("running", "complete", "interrupted") + STOP_ALL

# Intervals in seconds
SMI_S = 5             # nvidia-smi memory.used samples ("数秒ごと")
HEARTBEAT_S = 60
DRIVE_SYNC_S = 60
CAP_S = 3600          # todo2.md revision 1: still training 1 h after torchrun started -> stopped_cap
START_WAIT_S = 120
POLL_S = 2
WATCH_S = 30
STALE_S = 600         # a heartbeat older than this, seen from another runtime: interrupted (never replaced)
TEST_TIMES = ("SMI_S", "HEARTBEAT_S", "DRIVE_SYNC_S", "CAP_S", "START_WAIT_S", "POLL_S", "WATCH_S")
HARD_GPU_HOUR_CAP = CAP_S / 3600
ESTIMATED_GPU_HOURS = 0.17  # todo2.md revision 1: about 10 min per run [guess]

# The lines train_small37.py adds to its log (and to the console)
ARGS_LINE = re.compile(r"^exp04_args: num_layers:(\d+) model_dim:(\d+) batch_size:(\d+) schedule_tokens:(\d+) "
                       r"train_steps:(\d+) stop_step:(\S+)$")
PROCESS_START = re.compile(r"^exp04_timing: process_start at:(\S+)$")
STEP_END = re.compile(r"^exp04_timing: step_end step:(\d+) at:(\S+) train_time:(\S+)$")
VAL_TIME = re.compile(r"^exp04_timing: val step:(\d+) clock_stop:(\S+) start:(\S+) end:(\S+) "
                      r"max_memory_allocated:(\d+)$")
# #37's per-step console line (log=False: only in torchrun.out)
TRAIN_LINE = re.compile(r"^step:(\d+)/(\d+) train_time:(\S+)s step_avg:(\S+)ms$")


def tv(name):
    """An operational interval of this module, replaced by EXP04_T2_<name> in test mode only."""
    value = globals()[name]
    if name in TEST_TIMES and K.test_mode() and f"EXP04_T2_{name}" in os.environ:
        return float(os.environ[f"EXP04_T2_{name}"])
    return value


# ----------------------------------------------------------------------------- names, paths, Drive views

def run_id(name, attempt):
    if name not in BY_NAME:
        raise K.ToolError(f"unknown run {name!r} (one of {', '.join(BY_NAME)})")
    return f"{GROUP}-{name}_a{int(attempt)}"


def parse_run_id(rid):
    """(name, attempt) of a TODO2 run id of the table, or None."""
    m = RUN_ID.match(rid or "")
    if m is None or m["name"] not in BY_NAME:
        return None
    return m["name"], int(m["attempt"])


def default_drive():
    return K.mount_point() / "MyDrive" / "optim-cbs" / "exp04" / "todo2"


def current_file():
    return K.tmp_dir() / "todo2_current_run_id"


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


def model_parameters(num_layers, model_dim, vocab=VOCAB):
    """The parameters of #37's GPT: embedding and head apart (head with bias), every Linear with a bias, two RMSNorm
    gains per block and two outside; head_dim 128."""
    d = model_dim
    h = (d // HEAD_DIM) * HEAD_DIM
    block = 3 * (d * h + h) + (h * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 2 * d
    return vocab * d + (d * vocab + vocab) + 2 * d + num_layers * block


# ----------------------------------------------------------------------------- reading the log and the console

def complete_lines(data):
    """The text lines of bytes up to the last newline (a line still being written is not read)."""
    return [raw.decode("utf-8", errors="replace").rstrip("\r") for raw in LED.complete_part(data).splitlines()]


def read_timing(data):
    """The exp04 lines of a log: args, process_start, step_end {step: (at, train_time)}, vals [dict], and the exp04
    lines of another form (malformed)."""
    out = dict(args=None, process_start=None, step_end={}, vals=[], malformed=[])
    for n, text in enumerate(complete_lines(data), 1):
        if not text.startswith("exp04_"):
            continue
        m = ARGS_LINE.match(text)
        if m:
            stop = None if m[6] == "None" else int(m[6])
            out["args"] = dict(num_layers=int(m[1]), model_dim=int(m[2]), batch_size=int(m[3]),
                               schedule_tokens=int(m[4]), train_steps=int(m[5]), stop_step=stop)
            continue
        try:
            m = PROCESS_START.match(text)
            if m:
                out["process_start"] = float(m[1])
                continue
            m = STEP_END.match(text)
            if m:
                out["step_end"][int(m[1])] = dict(at=float(m[2]), train_time=float(m[3]))
                continue
            m = VAL_TIME.match(text)
            if m:
                out["vals"].append(dict(step=int(m[1]), clock_stop=float(m[2]), start=float(m[3]), end=float(m[4]),
                                        max_memory_allocated=int(m[5])))
                continue
        except ValueError:
            pass
        out["malformed"].append([n, text])
    return out


def train_lines(path):
    """[(step, total, train_time)] of #37's per-step console lines in torchrun.out (not synced with the GPU)."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return []
    out = []
    for text in complete_lines(data):
        m = TRAIN_LINE.match(text)
        if m:
            try:
                out.append((int(m[1]), int(m[2]), float(m[3])))
            except ValueError:
                continue
    return out


def val_points(folder):
    """[(step, total, val_loss)] of the complete val lines of the logs in folder/logs (nan and inf are read)."""
    out = []
    for path in LED.log_files(folder):
        try:
            data = path.read_bytes()
        except OSError:
            continue
        for text in complete_lines(data):
            m = track3_log.VAL_LINE.match(text)
            if m:
                try:
                    out.append((int(m[1]), int(m[2]), float(m[3])))
                except ValueError:
                    continue
    return out


def nonfinite_points(points):
    return [p for p in points if not math.isfinite(p[2])]


# ----------------------------------------------------------------------------- the record

def new_record(*, run, attempt, retry_of, failed_starts, commit, probe, manifest_sha, work_dir, drive_dir, run_env,
               command, test_mode):
    rid = run_id(run.name, attempt)
    code_sha = K.sha256_file(code_path())
    now = K.utc_now()
    rec = dict(
        # the 19 required fields (protocol sec. 13.2, as exp03 and exp04 TODO1)
        run_id=rid, protocol_revision=commit, role=ROLE, method=method(run),
        horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch_size // 1024,
        tokens_per_update=run.batch_size, seed_role="none", seed="torch_default",
        model_parameters=model_parameters(run.num_layers, run.model_dim), planned_tokens=run.stop_tokens,
        gpu_model=probe.get("gpu_name"), gpu_count=1, estimated_gpu_hours=ESTIMATED_GPU_HOURS,
        hard_gpu_hour_cap=HARD_GPU_HOUR_CAP, data_manifest_hash=manifest_sha, optimizer_config_hash=code_sha,
        lr_schedule_hash=code_sha, experiment=EXPERIMENT,
        # the run
        name=run.name, attempt=attempt, retry_of=retry_of, failed_starts_before=list(failed_starts),
        run_row=dataclasses.asdict(run), train_args=run.train_args(), num_layers=run.num_layers,
        model_dim=run.model_dim, batch_size=run.batch_size, schedule_tokens=run.schedule_tokens,
        train_steps=run.train_steps, stop_step=run.stop_step, code_file=CODE_REL, code_sha256=code_sha,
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


def status_of(*, run, tool_error, stop_kind, exit_code, logs, code_matches, oom):
    """(status, note): the first rule that holds (todo2.md revision 1). logs: [(path, Log or None, error)]."""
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
            if last is None or last.step != run.stop_step:
                problems.append(f"the last val line is at step {last.step if last else None}, "
                                f"{run.stop_step} expected")
    if code_matches is not True:
        problems.append(f"code_in_log_matches is {code_matches}")
    if not problems:
        return "complete", None
    if exit_code != 0 and oom:
        return "oom", f"{'; '.join(problems)}; torchrun.out: {oom[0]}"
    return "exception", "; ".join(problems)


def timing_complete(timing, points, run):
    """Every exp04 timing record the measured values need, for a run that reached its stop step."""
    if timing is None:
        return False
    steps = [p.step for p in points]
    val_steps = [v["step"] for v in timing["vals"]]
    return (timing["process_start"] is not None and {1, 50} <= set(timing["step_end"])
            and val_steps == steps and steps == list(range(0, run.stop_step + 1, VAL_EVERY))
            and not timing["malformed"])


def finish_fields(work, rec, *, exit_code, tool_error, stop_kind):
    """The end of a trial from its work dir: the status and what the log, the console and nvidia-smi hold."""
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
    status, note = status_of(run=run, tool_error=tool_error, stop_kind=stop_kind, exit_code=exit_code, logs=logs,
                             code_matches=matches, oom=oom)
    points = []
    if len(logs) == 1 and logs[0][1] is not None and logs[0][1].trials:
        points = logs[0][1].trials[0].points
    timing = read_timing(paths[0].read_bytes()) if len(paths) == 1 else None
    train = train_lines(work / "torchrun.out")
    rows, bad = LED.smi_rows(work / "gpu_memory.csv")
    last = points[-1] if points else None
    torch_max = max((v["max_memory_allocated"] for v in (timing or {}).get("vals", [])), default=None)
    return dict(
        status=status, status_note=note, end_time=K.iso(), end_epoch=K.utc_now().timestamp(),
        torchrun_exit_code=exit_code, track3_logs=[p.name for p in paths],
        track3_log_sha256=K.sha256_file(paths[0]) if len(paths) == 1 else None,
        code_in_log_matches=matches, running_pytorch=header, exp04_args=(timing or {}).get("args"),
        val_points=[[p.step, p.val_loss, p.train_time] for p in points],
        final_step=last.step if last else None, tokens_trained=last.step * run.batch_size if last else None,
        last_train_step=train[-1][0] if train else None, timing=timing,
        timing_complete=timing_complete(timing, points, run) if status == "complete" else None,
        torch_max_memory_allocated_bytes=torch_max, gpu_memory_used_max_mib=max((u for _, u in rows), default=None),
        gpu_memory_samples=len(rows), gpu_memory_bad_lines=bad, oom_lines=oom, worker_reports=LED.worker_reports(work),
    )
