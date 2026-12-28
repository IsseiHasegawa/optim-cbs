"""exp07 TODO6 (Figure C): the training path with a variable batch (todo/todo6.md "固定する条件" and "再開の仕様"; design
v3.1 sec. 3.5 and 3.6; the part 19a request of 2026-12-27, sec. 2).

    python -u todo6_train.py run --spec <json> --out-dir <local folder> --mirror-dir <Drive runs/>
        --process-log <Drive processes/<process>.jsonl> --state-every-minutes M [--resume-from-slots <Drive
        <run_id>/resume>] [--deterministic] [--no-compile] [--state-at-steps S1,S2,...] [--die-at <event>:<step>]
    python -u todo6_train.py select --spec <json> --out-dir <dir> --slots <Drive <run_id>/resume>

run trains one Figure C run (format exp07-todo6-run-1, validate_spec). train_run is a copy of
train_exp07.train_one_run with only these differences (sec. 2.3 to 2.9): the batch starts at B0 and changes only at a
decision point (the coarse grid points T_4j, j >= 1, of the tokens consumed); each step's LRs and the auxiliary AdamW's
settings are train_exp07.batch_hparams(B, LR_ref(B), aux_mult); the gradients are multiplied by B0 / B before the
optimizers' steps (not at B = B0); at a switch the AdamW exp_avg_sq is multiplied by (1 - beta2_new^t) / (1 -
beta2_old^t) and the betas are the new ones; the val and checkpoint grids are those of the cumulative tokens; the
analysis checkpoints are written at the decision points of the adaptive and fixed arms only, with the momentum times
B / B0; the adaptive arm's estimate comes from a child process (todo6_estimate.py serve), started at the run's start;
the decisions go to decisions.jsonl and into the resume state (part figc); the run ends at the target, at the token
cap (the last step is the last one whose next batch fits under token_cap), at a non-finite loss or when the estimate
failed twice. The model, the data stream, batch_hparams, build_optimizers, MuonH, EWACopies, Mirror, blank_slots and the
other parts are train_exp07's, imported and not copied.

The screen shows the status, the run's name and attempt, a line per decision point ("decision j=<j>: done" with the
elapsed time), the slot a resume chose and the end's status and stop reason: no loss, step, token, batch, LR,
estimate, decision or scale (those are in the run folder's records). The process records (--process-log) are
process_start, alive (every ALIVE_S), resume_mismatch and process_end, with no value either.

select checks the slots as run --resume-from-slots would (sec. 2.7, steps 1 to 3), changes nothing and prints one JSON
line: the result (chosen, no_usable_slot or resume_mismatch), the chosen slot and each slot's reason kind. Exit codes:
0, 7 and 8.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
FB = _load("todo5_figb", "exp07_todo5_figb")
RU = _load("todo6_rules", "exp07_todo6_rules")

SPEC_FORMAT = "exp07-todo6-run-1"
STATE_FORMAT = "exp07-todo6-state-1"
STATE_PARTS = T.STATE_PARTS + ("figc",)
ROW_FILES = T.RESUME_ROW_FILES + ("decisions.jsonl",)
ARMS = ("adapt", "ramp", "fixed")
SPEC_KEYS = ("format", "run_id", "name", "arm", "seed", "attempt", "B0", "batch_step", "B_cap", "token_cap", "lr_fit",
             "aux_mult", "c3", "c_r", "mu", "polar", "microbatch_seqs", "data_dir", "reserved_files", "ewa_taus",
             "ewa_radius", "warmup_steps", "val_subset_m", "val_microbatch_seqs", "target_loss", "fine_margin",
             "stop_versions", "probe", "test")
PROBE_KEYS = ("probe_seqs", "reserved_dir", "reserved_json", "probe_mbs")
TEST_KEYS = ("lr_ref_constant", "stop_after_decision", "fake_estimates")
B_CAP_MAX = 1_048_576  # figb_estimate.settings_of: 8 blocks of the batch must fit in the probe's 8,192 sequences
DECISION_ROW_KEYS = ("j", "step", "tokens", "arm", "batch_before", "batch_after", "x", "m", "marks", "kept_nonfinite",
                     "near_border", "values", "diagnostics", "estimate", "estimate_seconds", "steps_since_switch",
                     "ckpt", "settings_after", "written_at")
FIGC_KEYS = ("batch", "tokens", "intervals", "decisions", "last_switch_step", "next_grid", "val_done")
MOMENTUM_UNIT = ("the gradient of the sum of the batch's token losses: the momentum kept in units of B0 tokens during"
                 " training, times batch_tokens / B0")
RULE_ENDS = ("complete", "nonfinite", "estimate_failed")  # sec. 2.9: exit code 0
EXIT_SPEC = 2
EXIT_NO_SLOT = 7
EXIT_MISMATCH = 8
EXIT_DIE = 9
DIE_EVENTS = ("after_state", "after_ckpt", "after_decision")
ESTIMATE_TIMEOUT_S = 1800.0  # sec. 2.5: one row's answer within 30 minutes (a test makes it small)
READY_TIMEOUT_S = 1800.0  # the child's preparation; a child that is not ready by then is a tool error
STOP_WAIT_S = 10.0  # sec. 2.8: terminate, then kill after 10 s
ALIVE_S = 300.0  # sec. 2.9: an alive row every 5 minutes

_state_clock = time.monotonic  # the wall clock of --state-every-minutes, which a test replaces
_process_t0 = None


class SpecError(ValueError):
    """A spec that is not valid; the text names keys only (no value)."""


class SlotProblem(Exception):
    """A slot that cannot be resumed; kind is the reason's kind (no step, no value)."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


class ResumeMismatch(Exception):
    """Sec. 2.7, step 2: a usable slot whose state's decisions are not decisions.jsonl's rows up to its step."""


TOOL_ERRORS = (T.ToolError, C.ToolError)


def jsonable(x):
    return FE.jsonable(x)


def canon(obj):
    """The comparison form of a decision row (sort_keys JSON)."""
    return json.dumps(obj, sort_keys=True)


# ----------------------------------------------------------------------------- the spec (sec. 2.2)

def validate_spec(obj, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    """Every key of SPEC_KEYS and no other, checked as strictly as train_exp07.validate_run. Returns a new dict with
    the numbers of the optimizer's settings as floats. SpecError names the key only."""
    if not isinstance(obj, dict):
        raise SpecError("the spec is not a JSON object")
    missing = [k for k in SPEC_KEYS if k not in obj]
    if missing:
        raise SpecError(f"the spec lacks {missing}")
    unknown = sorted(set(obj) - set(SPEC_KEYS))
    if unknown:
        raise SpecError(f"the spec has unknown keys {unknown}")
    s = dict(obj)

    def bad(key, why):
        raise SpecError(f"spec key {key}: {why}")
    if s["format"] != SPEC_FORMAT:
        bad("format", f"is not {SPEC_FORMAT}")
    if not (isinstance(s["run_id"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", s["run_id"])):
        bad("run_id", "must be letters, digits, '.', '_' or '-'")
    if s["arm"] not in ARMS:
        bad("arm", f"is not one of {list(ARMS)}")
    for key in ("seed", "attempt", "microbatch_seqs"):
        if not (T._is_int(s[key]) and s[key] >= 1):
            bad(key, "is not an integer >= 1")
    if s["name"] != f"l3_{s['arm']}_s{s['seed']}":
        bad("name", "is not l3_<arm>_s<seed>")
    for key in ("B0", "batch_step", "B_cap"):
        if not (T._is_int(s[key]) and s[key] >= 1 and s[key] % seq_len == 0):
            bad(key, "is not a positive multiple of the sequence length")
        if (s[key] // seq_len) % s["microbatch_seqs"]:
            bad(key, "is not whole training microbatches")
    if s["B0"] != RU.B0:
        bad("B0", "is not todo6_rules.B0")
    if s["batch_step"] != RU.STEP_BATCH:
        bad("batch_step", "is not todo6_rules.STEP_BATCH")
    if s["B0"] > s["B_cap"]:
        bad("B_cap", "is below B0")
    if s["B_cap"] % s["batch_step"]:
        bad("B_cap", "is not a multiple of batch_step")
    if s["B_cap"] > B_CAP_MAX:
        bad("B_cap", "is above 1,048,576 (figb_estimate.settings_of)")
    if not (T._is_int(s["token_cap"]) and s["token_cap"] > 0):
        bad("token_cap", "is not a positive integer")
    fit = s["lr_fit"]
    if not (isinstance(fit, dict) and sorted(fit) == ["alpha", "gamma"] and all(T._is_number(fit[k]) for k in fit)):
        bad("lr_fit", "is not {alpha, gamma} of finite numbers")
    s["lr_fit"] = {k: float(fit[k]) for k in ("alpha", "gamma")}
    if not (T._is_number(s["aux_mult"]) and s["aux_mult"] > 0):
        bad("aux_mult", "is not a positive number")
    for key, arm in (("c3", "adapt"), ("c_r", "ramp")):
        if s["arm"] == arm:
            if not (T._is_number(s[key]) and s[key] > 0):
                bad(key, f"is not a positive number (arm {arm})")
            s[key] = float(s[key])
        elif s[key] is not None:
            bad(key, f"is not null (arm is not {arm})")
    if not (T._is_number(s["mu"]) and 0 <= s["mu"] < 1):
        bad("mu", "is not in [0, 1)")
    if s["polar"] not in ("ns5", "svd"):
        bad("polar", "is not ns5 or svd")
    for key in ("data_dir", "reserved_files"):
        if not (isinstance(s[key], str) and s[key]):
            bad(key, "is not a path")
    taus = s["ewa_taus"]
    if not (isinstance(taus, list) and taus and all(T._is_number(t) and 0 < t < 1 for t in taus)
            and len({float(t) for t in taus}) == len(taus)):
        bad("ewa_taus", "is not a non-empty list of distinct numbers in (0, 1)")
    s["ewa_taus"] = [float(t) for t in taus]
    if s["ewa_radius"] not in (["keep"], ["restore"], ["keep", "restore"]):
        bad("ewa_radius", 'is not ["keep"], ["restore"] or ["keep", "restore"]')
    if not (T._is_int(s["warmup_steps"]) and s["warmup_steps"] >= 0):
        bad("warmup_steps", "is not an integer >= 0")
    if not (T._is_int(s["val_subset_m"]) and s["val_subset_m"] in (1, 2, 4, 8)):
        bad("val_subset_m", "is not 1, 2, 4 or 8")
    if not (T._is_int(s["val_microbatch_seqs"]) and s["val_microbatch_seqs"] >= 1
            and val_class_seqs % s["val_microbatch_seqs"] == 0):
        bad("val_microbatch_seqs", "is not a positive integer dividing the val class's sequences")
    if not T._is_number(s["target_loss"]):
        bad("target_loss", "is not a finite number")
    if not (T._is_number(s["fine_margin"]) and s["fine_margin"] >= 0):
        bad("fine_margin", "is not a number >= 0")
    versions = T.version_names(s["ewa_taus"], s["ewa_radius"])
    sv = s["stop_versions"]
    if not (isinstance(sv, list) and sv and all(v in versions for v in sv) and len(set(sv)) == len(sv)):
        bad("stop_versions", "is not a list of distinct versions of ewa_taus and ewa_radius")
    p = s["probe"]
    if not (isinstance(p, dict) and sorted(p) == sorted(PROBE_KEYS)):
        bad("probe", f"is not {{{', '.join(PROBE_KEYS)}}}")
    if not all(isinstance(p[k], str) and p[k] for k in PROBE_KEYS[:3]):
        bad("probe", "has a path that is not a non-empty string")
    if not (T._is_int(p["probe_mbs"]) and p["probe_mbs"] in FE.MBS_CHOICES):
        bad("probe", "probe_mbs is not one of figb_estimate.MBS_CHOICES")
    s["probe"] = dict(p)
    s["test"] = _check_test(s["test"], s["arm"])
    for key in ("mu", "aux_mult", "target_loss", "fine_margin"):
        s[key] = float(s[key])
    return s


def _check_test(t, arm):
    """Sec. 2.10: null, or the keys only the GPU tests use."""
    if t is None:
        return None
    if not (isinstance(t, dict) and t and set(t) <= set(TEST_KEYS)):
        raise SpecError(f"spec key test: is not null or a non-empty dict of {list(TEST_KEYS)}")
    t = dict(t)
    if "lr_ref_constant" in t:
        if not (T._is_number(t["lr_ref_constant"]) and t["lr_ref_constant"] > 0):
            raise SpecError("spec key test: lr_ref_constant is not a positive number")
        t["lr_ref_constant"] = float(t["lr_ref_constant"])
    if "stop_after_decision" in t and not (T._is_int(t["stop_after_decision"]) and t["stop_after_decision"] >= 1):
        raise SpecError("spec key test: stop_after_decision is not an integer >= 1")
    if "fake_estimates" in t:
        fe = t["fake_estimates"]
        if arm != "adapt":
            raise SpecError("spec key test: fake_estimates is for the adaptive arm only")
        if not (isinstance(fe, dict) and fe and all(re.fullmatch(r"[1-9][0-9]*", k) for k in fe)
                and all(T._is_number(v) for v in fe.values())):
            raise SpecError("spec key test: fake_estimates is not {j: number}")
        t["fake_estimates"] = {k: float(v) for k, v in fe.items()}
    return t


def read_spec(path, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS):
    raw = Path(path).read_bytes()
    try:
        obj = json.loads(raw)
    except ValueError:
        raise SpecError(f"{Path(path).name} is not JSON")
    return validate_spec(obj, seq_len, val_class_seqs), hashlib.sha256(raw).hexdigest()


def settings_sha256(spec):
    """train_exp07.run_settings_sha256's form: the checked spec's sort_keys JSON."""
    return T.run_settings_sha256(spec)


def lr_ref(spec, B):
    """Sec. 2.3: LR_ref(B) of the fit, or the test's constant (t1)."""
    t = spec["test"] or {}
    if "lr_ref_constant" in t:
        return t["lr_ref_constant"]
    return RU.lr_ref_of(B, spec["lr_fit"])


def hparams(spec, B):
    """Sec. 2.3: train_exp07.batch_hparams(B, LR_ref(B), aux_mult)."""
    return T.batch_hparams(B, lr_ref(spec, B), spec["aux_mult"])


def check_data(spec, seq_len, val_class_seqs):
    """train_exp07.precheck's data checks for one run: check_data and the val file's length."""
    T.check_data(spec["data_dir"], spec["reserved_files"])
    val_files = sorted(Path(spec["data_dir"]).glob(T.VAL_PATTERN))
    if not val_files:
        raise SpecError(f"no {T.VAL_PATTERN} in the data folder")
    need = T.VAL_CLASSES * val_class_seqs * seq_len + 2
    if T._shard_num_tokens(val_files[0]) < need:
        raise SpecError("the first val file is too short for the val")


# ----------------------------------------------------------------------------- the grid of cumulative tokens (sec. 2.4)

def next_k(tokens):
    """The smallest k >= 0 with T_k > tokens."""
    k = 0
    while T.grid_tokens(k) <= tokens:
        k += 1
    return k


def crossed_ks(tokens_before, tokens_after):
    """The k >= 0 with tokens_before < T_k <= tokens_after: the grid points that the step from tokens_before to
    tokens_after reaches (the smallest step s with tokens(s) >= T_k)."""
    k, out = next_k(tokens_before), []
    while T.grid_tokens(k) <= tokens_after:
        out.append(k)
        k += 1
    return out


def next_grid(tokens):
    """figc's next grid indices after tokens: fine k, coarse k (a multiple of 4) and decision j (>= 1)."""
    f = next_k(tokens)
    c = -(-f // 4) * 4
    return dict(fine=f, coarse=c, decision=max(1, c // 4))


def grid_steps_of(intervals_batch, max_steps, every):
    """The steps of the grid points (k a multiple of every) for one batch, as train_exp07.grid_steps (for the tests)."""
    out, tok = [], 0
    for s in range(1, max_steps + 1):
        before, tok = tok, tok + intervals_batch
        if any(k % every == 0 for k in crossed_ks(before, tok)):
            out.append(s)
    return out


# ----------------------------------------------------------------------------- the process records (sec. 2.9)

class ProcessLog:
    """--process-log: process_start, alive rows from a thread of its own (every ALIVE_S), the body's rows and
    process_end, each by exp07_common.append_checked (the whole file written again), one writer at a time."""

    def __init__(self, path, process):
        self.path, self.process = Path(path), process
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

    def row(self, kind, **fields):
        with self.lock:
            C.append_checked(self.path, dict(kind=kind, process=self.process, at=C.iso(), **fields))

    def start(self, role, argv, code_sha256, run_id=None, spec_sha256=None):
        self.row("process_start", role=role, runtime_id=C.runtime_id(), boot_id=C.boot_id(), pid=os.getpid(),
                 gpu_name=gpu_name(), argv=list(argv), code_sha256=code_sha256, run_id=run_id,
                 spec_sha256=spec_sha256)
        self.thread = threading.Thread(target=self._alive, name="todo6-alive", daemon=True)
        self.thread.start()

    def _alive(self):
        while not self.stop_event.wait(ALIVE_S):
            try:
                self.row("alive")
            except Exception:  # noqa: BLE001 - an alive row that cannot be written is left out; the end row says more
                pass

    def end(self, exit_code, ended_by, error=None):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.row("process_end", exit_code=exit_code, ended_by=ended_by, error=error)


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def error_of(e):
    """process_end's error: the exception's type and where it was raised (no text, which may carry a value)."""
    return dict(type=type(e).__name__, where=FE.exception_where(e))


def process_name(role):
    return f"{C.compact()}_{role}_{os.getpid()}"


def code_sha256():
    return {"todo6_train.py": T.sha256_file(Path(__file__)), "train_exp07.py": T.sha256_file(HERE / "train_exp07.py")}


# ----------------------------------------------------------------------------- the estimator child (sec. 2.5, 2.8)

def estimator_command_args(spec, process_log):
    """The arguments of todo6_estimate.py serve for the spec's probe."""
    p = spec["probe"]
    return ["serve", "--probe-seqs", p["probe_seqs"], "--reserved-dir", p["reserved_dir"], "--reserved-json",
            p["reserved_json"], "--probe-mbs", str(p["probe_mbs"]), "--process-log", str(process_log)]


def estimator_command(spec, process_log, compile_on):
    """The child's command line (sec. 3); a test replaces this function with one of small keywords."""
    cmd = [sys.executable, "-u", str(HERE / "todo6_estimate.py")] + estimator_command_args(spec, process_log)
    return cmd + ([] if compile_on else ["--no-compile"])


class EstimatorEnded(Exception):
    """The child ended, timed out or answered failed after ready: an estimate failure (retried once)."""

    def __init__(self, status, answer=None):
        super().__init__(status)
        self.status, self.answer = status, answer or {}


class Estimator:
    """One child process of todo6_estimate.py serve: rows in on its stdin, answers out on its stdout, one JSON line
    each; its stderr goes to a file of the run folder's estimator/ folder (not to the screen)."""

    def __init__(self, spec, process_log_dir, err_dir, compile_on):
        self.spec, self.log_dir, self.err_dir, self.compile_on = spec, Path(process_log_dir), Path(err_dir), compile_on
        self.proc = self.name = self.err = None
        self.ready = False
        self.lines = queue.Queue()

    def start(self):
        """The child's name is <compact UTC>_estimate_<this process's pid> (the parent passes its log's path before
        the child exists); a name used already waits for the next second."""
        name = f"{C.compact()}_estimate_{os.getpid()}"
        while (self.log_dir / f"{name}.jsonl").exists() or (self.err_dir / f"{name}.stderr.txt").exists():
            time.sleep(0.2)
            name = f"{C.compact()}_estimate_{os.getpid()}"
        self.name = name
        self.err_dir.mkdir(parents=True, exist_ok=True)
        self.err = open(self.err_dir / f"{name}.stderr.txt", "ab")
        cmd = estimator_command(self.spec, self.log_dir / f"{name}.jsonl", self.compile_on)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True,
                                     bufsize=1)
        self.ready = False
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.lines), name="todo6-estimator", daemon=True).start()

    @staticmethod
    def _read(proc, lines):
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def _next(self, timeout):
        """The child's next answer line as a dict; None when it ended; TimeoutError after timeout seconds."""
        try:
            line = self.lines.get(timeout=max(timeout, 0.0))
        except queue.Empty:
            raise TimeoutError
        if line is None:
            return None
        try:
            obj = json.loads(line)
        except ValueError:
            raise T.ToolError("the estimator wrote a line that is not JSON on its stdout")
        if not isinstance(obj, dict) or "kind" not in obj:
            raise T.ToolError("the estimator wrote a line without kind on its stdout")
        return obj

    def wait_ready(self):
        """Sec. 2.5: a child that ends before ready (or is not ready within READY_TIMEOUT_S) is a tool error."""
        if self.ready:
            return
        try:
            obj = self._next(READY_TIMEOUT_S)
        except TimeoutError:
            self.stop()
            raise T.ToolError("the estimator was not ready in time")
        if obj is None:
            self.stop()
            raise T.ToolError("the estimator ended before it was ready")
        if obj["kind"] != "ready":
            self.stop()
            raise T.ToolError("the estimator's first line is not ready")
        self.ready = True

    def ask(self, row):
        """One row: the answer dict (status estimated, skipped_done, nonfinite_weights or refused) with the seconds
        from the request to the answer; EstimatorEnded for failed, ended and timeout."""
        self.wait_ready()
        t0 = time.perf_counter()
        try:
            self.proc.stdin.write(json.dumps(row) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise EstimatorEnded("ended", dict(seconds=time.perf_counter() - t0))
        try:
            obj = self._next(ESTIMATE_TIMEOUT_S)
        except TimeoutError:
            raise EstimatorEnded("timeout", dict(seconds=time.perf_counter() - t0))
        seconds = time.perf_counter() - t0
        if obj is None:
            raise EstimatorEnded("ended", dict(seconds=seconds))
        if obj["kind"] != "answer":
            raise T.ToolError("the estimator's line is not an answer")
        obj = dict(obj, request_seconds=seconds)
        if obj.get("status") == "failed":
            raise EstimatorEnded("failed", obj)
        if obj.get("status") not in ("estimated", "skipped_done", "nonfinite_weights", "refused"):
            raise T.ToolError("the estimator's answer has an unknown status")
        return obj

    def stop(self):
        """Sec. 2.8: stdin closed (a child waiting for a row ends by itself and writes its process_end), then
        terminate if it has not ended in STOP_WAIT_S, and kill if it has not ended STOP_WAIT_S later."""
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001 - a closed pipe is fine here
            pass
        try:
            self.proc.wait(STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.err is not None:
            self.err.close()
        self.proc = None
        self.ready = False


def nonfinite_values():
    """Sec. 2.5: point_values' keys with every token null (no value)."""
    names = list(FB.VALUE_PATHS) + [f"main_A_{s}_nokappa" for s in FE.SIDES]
    return {k: {"token": None} for k in names}


def fake_values(token):
    """Sec. 2.10: main_A_U's token is the test's value, every other version's token null."""
    v = nonfinite_values()
    v["main_A_U"] = {"token": token}
    return v


def estimate_files(prefix):
    """The files <prefix>.sha256.json names, each checked against its SHA-256 ({name: sha256})."""
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    if not sha_file.is_file():
        raise T.ToolError(f"{sha_file.name} is not there")
    shas = json.loads(sha_file.read_text())
    for name, sha in shas.items():
        if not (prefix.parent / name).is_file() or T.sha256_file(prefix.parent / name) != sha:
            raise T.ToolError(f"{sha_file.name}: {name} is not there with its SHA-256")
    return dict(shas, **{sha_file.name: T.sha256_file(sha_file)})


# ----------------------------------------------------------------------------- resume (sec. 2.7)

def load_resume_state(path):
    """train_exp07.load_resume_state with the figc part and format exp07-todo6-state-1: each part checked against its
    SHA-256 in the state's table. SlotProblem: unreadable, not_a_state, parts_sha256."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - any reading error is the same reason kind
        raise SlotProblem("unreadable")
    if not (isinstance(state, dict) and set(state) == set(STATE_PARTS) | {"sha256"}
            and isinstance(state["meta"], dict) and state["meta"].get("format") == STATE_FORMAT
            and isinstance(state["figc"], dict) and set(state["figc"]) == set(FIGC_KEYS)):
        raise SlotProblem("not_a_state")
    if any(T.part_sha256(state[part]) != state["sha256"].get(part) for part in STATE_PARTS):
        raise SlotProblem("parts_sha256")
    return state


_PRE_RESUME_DIR = re.compile(r"pre_resume(\d+)")


def resume_numbers(run_dir):
    """train_exp07._resume_numbers and the k of estimates/pre_resume<k>/."""
    run_dir = Path(run_dir)
    ks = T._resume_numbers(run_dir)
    est = run_dir / "estimates"
    if est.is_dir():
        ks += [int(m.group(1)) for d in est.iterdir() if d.is_dir() and (m := _PRE_RESUME_DIR.fullmatch(d.name))]
    return ks


def rows_of(path):
    try:
        return T.read_jsonl(path)
    except ValueError:
        raise SlotProblem("rows_unreadable")


_EST_STEP = re.compile(r"step(\d+)\..+")


def set_aside(run_dir, step, n, rewrite):
    """train_exp07._set_aside with decisions.jsonl among the row files and estimates/step<step>.* after the state's step
    moved to estimates/pre_resume<n>/ (the dumps are left out: Figure C writes none). Nothing is deleted; every row and
    target is checked before anything moves (ToolError)."""
    run_dir = Path(run_dir)
    moves, kept = [], {}
    for name in ROW_FILES:
        f = run_dir / name
        if not f.exists():
            continue
        moves.append((f, run_dir / f"{name}.pre_resume{n}"))
        if rewrite:
            kept[name] = []
            for i, line in enumerate(f.read_text().splitlines(keepends=True), start=1):
                if not line.strip():
                    continue
                try:
                    row_step = json.loads(line)["step"]
                except (ValueError, KeyError, TypeError):
                    raise T.ToolError(f"a line of {name} is not a row with a step")
                if row_step <= step:
                    kept[name].append(line if line.endswith("\n") else line + "\n")
    ckpt = run_dir / "ckpt"
    later = sorted(f for f in ckpt.glob("step*.pt") if int(f.stem[len("step"):]) > step) if ckpt.is_dir() else []
    moves += [(f, ckpt / f"pre_resume{n}" / f.name) for f in later]
    est = run_dir / "estimates"
    if est.is_dir():
        for f in sorted(est.iterdir()):
            if f.is_file() and (m := _EST_STEP.fullmatch(f.name)) and int(m.group(1)) > step:
                moves.append((f, est / f"pre_resume{n}" / f.name))
    if (run_dir / "end.json").exists():
        moves.append((run_dir / "end.json", run_dir / f"end.pre_resume{n}.json"))
    for _, target in moves:
        if target.exists() or (target.parent.exists() and not target.parent.is_dir()):
            raise T.ToolError(f"{target.name} cannot be made: something is there already")
    for source, target in moves:
        target.parent.mkdir(exist_ok=True)
        os.replace(source, target)
    for name, lines in kept.items():
        (run_dir / name).write_text("".join(lines))
    return [str(t.relative_to(run_dir)) for _, t in moves]


def check_records(folder, state):
    """train_exp07.check_records for Figure C: config.json, the training loss of every step from 1 to the state's step,
    and, when figc says the state's step had its val, that val row (val_rows_needed is not used: the grid is not a fixed
    batch's). SlotProblem: config_missing, train_loss_rows_missing, val_row_missing."""
    folder = Path(folder)
    step = state["meta"]["step"]
    if not (folder / "config.json").is_file():
        raise SlotProblem("config_missing")
    losses = {r.get("step") for r in rows_of(folder / "train_loss.jsonl")}
    if set(range(1, step + 1)) - losses:
        raise SlotProblem("train_loss_rows_missing")
    if state["figc"]["val_done"]:
        rows = [r for r in rows_of(folder / "val.jsonl") if r.get("step") == step]
        if not any("extra" not in r.get("kinds", []) for r in rows):
            raise SlotProblem("val_row_missing")


def check_state_is_the_runs(state, spec):
    meta = state["meta"]
    if meta.get("run_id") != spec["run_id"] or meta.get("settings_sha256") != settings_sha256(spec):
        raise SlotProblem("other_run")


def decisions_match(folder, state):
    """Sec. 2.7, step 2: decisions.jsonl's rows up to the state's step are the state's decisions (sort_keys JSON)."""
    step = state["meta"]["step"]
    try:
        rows = [r for r in T.read_jsonl(Path(folder) / "decisions.jsonl") if r.get("step", math.inf) <= step]
    except (ValueError, AttributeError):
        return False
    return [canon(r) for r in rows] == [canon(r) for r in state["figc"]["decisions"]]


def records_folder(spec, out_dir, slots_dir):
    local = Path(out_dir) / spec["run_id"]
    return local if local.is_dir() else Path(slots_dir).parent


def select_slot(spec, out_dir, slots_dir):
    """train_exp07.select_slot for Figure C (sec. 2.7, steps 1 to 3): every slot of slots_dir checked without changing a
    folder (the state and its SHA-256, the run's, check_records), then the decisions of every usable slot against
    decisions.jsonl. Returns (result, chosen slot or None, the per-slot results, {chosen: state}); result is chosen,
    no_usable_slot or resume_mismatch. Nothing is printed. ValueError when slots_dir's parent is not the run's."""
    slots_dir = Path(os.path.abspath(slots_dir))
    if slots_dir.parent.name != spec["run_id"]:
        raise ValueError("--slots: its parent folder is not the spec's run_id")
    records = records_folder(spec, out_dir, slots_dir)
    results, states = [], {}
    for slot in T.SLOTS:
        res = dict(slot=slot, usable=False, reason=None, decisions=None)
        path = slots_dir / f"state_{slot}.pt"
        try:
            if not path.is_file():
                raise SlotProblem("missing")
            if path.stat().st_size == len(T.SLOT_BLANK) and path.read_bytes() == T.SLOT_BLANK:
                raise SlotProblem("blank")
            state = load_resume_state(path)
            check_state_is_the_runs(state, spec)
            check_records(records, state)
            res["usable"] = True
            states[slot] = state
        except SlotProblem as e:
            res["reason"] = e.kind
        except OSError:
            res["reason"] = "unreadable"
        results.append(res)
    usable = [r for r in results if r["usable"]]
    for r in usable:
        r["decisions"] = "match" if decisions_match(records, states[r["slot"]]) else "mismatch"
    if any(r["decisions"] == "mismatch" for r in usable):
        return "resume_mismatch", None, results, {}
    if not usable:
        return "no_usable_slot", None, results, {}
    chosen = max(usable, key=lambda r: states[r["slot"]]["meta"]["step"])["slot"]  # a on a tie (first of equals)
    return "chosen", chosen, results, {chosen: states[chosen]}


def prepare_resume(spec, out_dir, state_path, mirror_dir, process, state):
    """train_exp07.prepare_resume for Figure C: the records brought to the local run folder (from the state's run
    folder when there is no local one) and checked, the rows, checkpoints and estimates after the state's step set
    aside on the mirror's side and then on the local side (one n for both, resume_numbers counting estimates/
    pre_resume<k>), and config.resume<n>.json written. state is select_slot's (checked already)."""
    state_path = Path(state_path)
    meta = state["meta"]
    step = meta["step"]
    local = Path(out_dir) / spec["run_id"]
    source = state_path.parent.parent
    mirror = Path(mirror_dir) / spec["run_id"] if mirror_dir is not None else None
    n = 1 + max([0] + [k for d in (local, source, mirror) if d is not None for k in resume_numbers(d)])
    if local.is_dir():
        records_from = dict(kind="local", path=str(local.resolve()))
    else:
        kind = "mirror" if mirror is not None and source.resolve() == mirror.resolve() else "state_folder"
        records_from = dict(kind=kind, path=str(source.resolve()))
        try:
            local.mkdir(parents=True)
            for f in sorted(source.iterdir()):
                if f.is_file() and f.suffix not in (".pt", ".tmp"):
                    shutil.copyfile(f, local / f.name)
        except OSError as e:
            raise T.ToolError(f"the records could not be copied to the local run folder: {type(e).__name__}")
    try:
        check_records(local, state)
    except SlotProblem as e:
        raise T.ToolError(f"the local records: {e.kind}")
    if (local / f"config.resume{n}.json").exists():
        raise T.ToolError(f"config.resume{n}.json exists already")
    aside = {}
    if mirror is not None and mirror.is_dir() and mirror.resolve() != local.resolve():
        try:
            aside["mirror"] = set_aside(mirror, step, n, rewrite=False)
        except Exception as e:
            raise T.ToolError(f"the mirror's records could not be set aside: {type(e).__name__}")
    try:
        aside["local"] = set_aside(local, step, n, rewrite=True)
    except Exception as e:
        raise T.ToolError(f"the local records could not be set aside: {type(e).__name__}")
    record = dict(n=n, step=step, tokens=meta["tokens"], time=T._utc_now(), state=str(state_path.resolve()),
                  state_sha256=state["sha256"], records_from=records_from, set_aside=aside, process=process)
    config = json.loads((local / "config.json").read_text())
    (local / f"config.resume{n}.json").write_text(json.dumps(dict(config, resume=record), indent=1) + "\n")
    return record


# ----------------------------------------------------------------------------- the training loop (sec. 2.1 to 2.7)

def intervals_add(intervals, step, B):
    """Step `step` (from 1) was trained at batch B."""
    if intervals and intervals[-1]["batch"] == B and intervals[-1]["to_step"] == step - 1:
        intervals[-1]["to_step"] = step
    else:
        intervals.append(dict(from_step=step, to_step=step, batch=B))


def apply_batch(optimizers, hp, B_old_beta2):
    """Sec. 2.3: the settings of a new batch: the AdamW exp_avg_sq times (1 - beta2_new^t) / (1 - beta2_old^t), t the
    state's step before the next one, then the betas; MuonH's lr and initial_lr, the AdamW groups' lr and initial_lr.
    Returns the factor and t (every parameter has the same t)."""
    adamw, muonh = optimizers
    new = hp["adam_beta2"]
    ts = set()
    factor = None
    with torch.no_grad():
        for group in adamw.param_groups:
            for p in group["params"]:
                st = adamw.state[p]
                if not st:
                    continue
                t = float(st["step"])
                ts.add(t)
                factor = (1 - new ** t) / (1 - B_old_beta2 ** t)
                st["exp_avg_sq"].mul_(factor)
    if len(ts) > 1:
        raise T.ToolError("the AdamW parameters do not have one step count")
    for group, lr in zip(adamw.param_groups, (hp["adam_lr_embed"], hp["adam_lr_head"], hp["adam_lr_scalar"]),
                         strict=True):
        group["betas"] = (hp["adam_beta1"], new)
        group["lr"] = group["initial_lr"] = lr
    for group in muonh.param_groups:
        group["lr"] = group["initial_lr"] = hp["muon_lr"]
    return factor, (ts.pop() if ts else None)


def train_run(model, spec, out_dir, ctx, *, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS, hook=None,
              resume=None):
    """A copy of train_exp07.train_one_run with sec. 2.3 to 2.7's differences only (see the module's docstring): the
    batch B (from B0, changed by the decisions), the cumulative tokens, the grid of tokens, the gradient scale B0 / B,
    the switch, the decision points (val, checkpoint, estimate, decision, then the state's judgement), the stops at the
    target, at the token cap and after a failed estimate, and the resume state's figc part. Removed: max_steps, the
    fixed grids, ckpt_grid, extra_val, common_step, timing, dump_step, fine_from_start, the torchrun parts and every
    console line (the log keeps them). ctx: device, compile, code_sha256, env, process, cpu_model, spare,
    restore_check, mirror_dir, state_every_minutes, state_at_steps, die_at, screen. hook(event, step) for the tests.
    Returns the end record with the run folder."""
    device = ctx["device"]
    B0 = spec["B0"]
    train_mbs = spec["microbatch_seqs"]
    run_dir = Path(out_dir) / spec["run_id"]
    if resume is None:
        run_dir.mkdir()
    t_start = time.time()
    t_run0 = time.perf_counter()
    optimizers, initialized, ewa, mirror, est = None, False, None, None, None
    settings_sha = settings_sha256(spec)
    test = spec["test"] or {}
    arm = spec["arm"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training_time = 0
    first_step_s = first_step_since_process_start_s = None

    def mw(rel):
        if mirror is not None:
            mirror.wait_for(rel)

    def log(s):
        """train_exp07.print0 without the console: the run's log.txt only."""
        mw("log.txt")
        with open(run_dir / "log.txt", "a") as f:
            print(s, file=f)

    pending = []
    versions = T.version_names(spec["ewa_taus"], spec["ewa_radius"])
    version_of = {f"ewa{t!r}:{r}": (t, r) for t in spec["ewa_taus"] for r in spec["ewa_radius"]}
    stop_versions = list(spec["stop_versions"])
    target, margin = spec["target_loss"], spec["fine_margin"]
    token_cap, B_cap = spec["token_cap"], spec["B_cap"]
    # sec. 2.3: the batch, the cumulative tokens and the batch intervals; sec. 2.5: the decisions
    B = B0
    tokens = 0
    intervals, decisions = [], []
    last_switch_step = 0
    switches = 0
    estimate_seconds_total = 0.0
    estimate_attempts_failed = None

    def flush():
        """train_exp07's flush with each pending step's own batch and settings: rows of step, tokens (cumulative),
        batch, train_loss (the sum over the step's batch), lr_mult, matrix_lr and adam_beta2. Returns the first written
        step whose loss is not finite, or None."""
        bad = None
        if pending:
            sums = torch.stack([x[1] for x in pending]).cpu().tolist()
            mw("train_loss.jsonl")
            with open(run_dir / "train_loss.jsonl", "a") as f:
                for (k, _, eta, tok, b, mlr, b2), s in zip(pending, sums):
                    loss = s / b
                    if bad is None and not math.isfinite(loss):
                        bad = k
                    f.write(json.dumps(dict(step=k, tokens=tok, batch=b, train_loss=loss, lr_mult=eta, matrix_lr=mlr,
                                            adam_beta2=b2)) + "\n")
            pending.clear()
        return bad

    status, error, steps_done, stop_reason = None, None, 0, None
    fine_after = None
    hp = None
    try:
        if ctx["mirror_dir"] is not None:
            mirror = T.Mirror(run_dir, Path(ctx["mirror_dir"]) / spec["run_id"])
        log(f"todo6_train {ctx['code_sha256']}")
        log(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
            f" on {ctx['env']['gpu'] or device}")

        fp32 = T.check_float32_precision()
        order = T.data_order(T.check_data(spec["data_dir"], spec["reserved_files"]), spec["seed"])
        files = [Path(spec["data_dir"]) / name for name in order]
        file_tokens = [T._shard_num_tokens(f) for f in files]
        hp0 = hparams(spec, B0)
        val_tokens = T.VAL_CLASSES * val_class_seqs * seq_len
        val_inputs, val_targets = next(T.distributed_data_generator(T.VAL_PATTERN, val_tokens, seq_len,
                                                                    folder=spec["data_dir"], device=device))
        val_inputs = val_inputs.view(val_class_seqs, T.VAL_CLASSES, seq_len).transpose(0, 1).contiguous()
        val_targets = val_targets.view(val_class_seqs, T.VAL_CLASSES, seq_len).transpose(0, 1).contiguous()

        model.zero_grad(set_to_none=True)
        init_sha = cpu_init_sha = None
        if resume is None:
            init_sha, cpu_init_sha = T.init_from_cpu(model, ctx["cpu_model"], spec["seed"])
            initialized = True
        optimizers = T.build_optimizers(model, hp0, mu=spec["mu"], polar=spec["polar"], fused=device.type == "cuda",
                                        compile_update=ctx["compile"])
        muonh_ids = {id(p) for p in optimizers[1].param_groups[0]["params"]}
        muonh_named = [(name, p) for name, p in model.named_parameters() if id(p) in muonh_ids]
        params = [p for _, p in model.named_parameters()]
        is_muonh = [id(p) in muonh_ids for p in params]
        start_step = 0
        hp = hp0
        if resume is not None:  # sec. 2.7: the run as its resume state has it
            state = resume.pop("state")
            figc = state["figc"]
            if not (state["meta"]["data_position"] == state["meta"]["tokens"] == figc["tokens"]):
                raise T.ToolError("the resume state's data position is not its cumulative tokens")
            if figc["next_grid"] != next_grid(figc["tokens"]):
                raise T.ToolError("the resume state's next grid indices are not its tokens'")
            with torch.no_grad():
                for name, p in model.named_parameters():
                    p.copy_(state["params"][name])
            initialized = True
            optimizers[0].load_state_dict(state["optim_adamw"])
            optimizers[1].load_state_dict(state["optim_muonh"])
            if state["ewa"] is not None:
                ewa = T.EWACopies(params, spec["ewa_taus"], is_muonh)
                with torch.no_grad():
                    for tau in ewa.taus:
                        for c, saved in zip(ewa.copies[tau], state["ewa"][repr(tau)], strict=True):
                            c.copy_(saved)
            torch.set_rng_state(state["rng"]["cpu"])
            if torch.cuda.is_available() and state["rng"]["cuda"]:
                torch.cuda.set_rng_state_all(state["rng"]["cuda"])
            start_step = state["meta"]["step"]
            steps_done = start_step
            fine_after = state["stop"]["fine_after"]
            B, tokens = figc["batch"], figc["tokens"]
            intervals = [dict(x) for x in figc["intervals"]]
            decisions = [json.loads(json.dumps(d)) for d in figc["decisions"]]
            last_switch_step = figc["last_switch_step"]
            switches = sum(1 for d in decisions if d["batch_after"] != d["batch_before"])
            estimate_seconds_total = math.fsum(d["estimate_seconds"] for d in decisions)
            hp = hparams(spec, B)
            g = optimizers[0].param_groups
            if (optimizers[1].param_groups[0]["lr"] != hp["muon_lr"] or tuple(g[0]["betas"]) != (hp["adam_beta1"],
                                                                                                   hp["adam_beta2"])
                    or [x["lr"] for x in g] != [hp["adam_lr_embed"], hp["adam_lr_head"], hp["adam_lr_scalar"]]):
                raise T.ToolError("the resume state's optimizer settings are not those of its batch")

        train_loader = T.TokenStream(files, B, seq_len, device, start=tokens)
        stream_tokens = sum(file_tokens)
        W = spec["warmup_steps"]
        config = dict(
            spec=spec, process=ctx["process"],
            model=dict(num_layers=T.NUM_LAYERS, model_dim=T.MODEL_DIM, vocab_size=T.VOCAB_SIZE, seq_len=seq_len,
                       n_params=sum(p.numel() for p in model.parameters())),
            batch_hparams=hp0, lr_fit=spec["lr_fit"], lr_ref_B0=lr_ref(spec, B0),
            warmup_steps=W,
            optimizer_groups=dict(
                adamw=[dict(lr=g["initial_lr"], betas=list(g["betas"]), eps=g["eps"], weight_decay=g["weight_decay"],
                            fused=g["fused"], n_params=len(g["params"])) for g in optimizers[0].param_groups],
                muonh=[dict(lr=g["initial_lr"], mu=g["mu"], polar=g["polar"], n_params=len(g["params"]))
                       for g in optimizers[1].param_groups]),
            data=dict(order=order, tokens=file_tokens, stream_tokens=stream_tokens,
                      reserved_files=str(spec["reserved_files"]),
                      reserved_files_sha256=hashlib.sha256(Path(spec["reserved_files"]).read_bytes()).hexdigest()),
            val=dict(tokens=val_tokens, classes=T.VAL_CLASSES, class_seqs=val_class_seqs,
                     microbatch_seqs=spec["val_microbatch_seqs"], subset_m=spec["val_subset_m"],
                     pattern=T.VAL_PATTERN, grid_t0=T.GRID_T0, restore_check=ctx["restore_check"]),
            ewa=dict(taus=spec["ewa_taus"], radius=spec["ewa_radius"], start_step=W, dtype="float32",
                     versions=versions),
            stop=dict(target_loss=target, fine_margin=margin, stop_versions=stop_versions, token_cap=token_cap),
            train_log_every=T.TRAIN_LOG_EVERY, init_params_sha256=init_sha, cpu_init_params_sha256=cpu_init_sha,
            settings_sha256=settings_sha,
            deterministic=dict(enabled=torch.are_deterministic_algorithms_enabled(),
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
            float32=fp32, env=ctx["env"], code=ctx["code_sha256"], code_record=T.code_record(),
            started_at=T._utc_now())
        if resume is None:
            mw("config.json")
            (run_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n")
            log(f"todo6_run: {spec['run_id']} init_params_sha256:{init_sha}")
            if init_sha != cpu_init_sha:
                raise T.ToolError("the initial parameters' SHA-256 differs from the CPU model's")
        else:
            log(f"todo6_resume: {spec['run_id']} from step {start_step} (n {resume['record']['n']}, slot"
                f" {resume['record'].get('slot')})")
            if mirror is not None:
                mirror.submit_records(start_step)
        config_sha = T.sha256_file(run_dir / "config.json")
        # sec. 2.8: the adaptive arm's child, at the run's start (a resume too); its preparation runs beside training
        if arm == "adapt" and "fake_estimates" not in test:
            est = Estimator(spec, ctx["process_log_dir"], run_dir / "estimator", ctx["compile"])
            est.start()

        spare = ctx["spare"]
        restore_checked = [False]

        def class_sums(classes):
            """train_exp07's class_sums, unchanged."""
            vm = spec["val_microbatch_seqs"]
            sums = {}
            with torch.no_grad():
                for r in classes:
                    total = torch.zeros((), dtype=torch.float64, device=device)
                    for j in range(0, val_class_seqs, vm):
                        total += model(val_inputs[r, j:j + vm], val_targets[r, j:j + vm]).double()
                    sums[r] = total
            return {r: t.item() for r, t in sums.items()}

        def measure(step, subset_m, names):
            """train_exp07's measure with the row's tokens the cumulative tokens."""
            classes = [r for r in range(T.VAL_CLASSES) if r % subset_m == 0]
            n_tokens = len(classes) * val_class_seqs * seq_len
            model.eval()
            T._sync(device)
            t_val = time.perf_counter()
            row = dict(step=step, tokens=tokens, kinds=None, subset_m=subset_m, versions={})
            for name in names:
                if name != "raw" and ewa is None:
                    row["versions"][name] = None
                    continue
                t_version = time.perf_counter()
                if name != "raw":
                    check = ctx["restore_check"] == "always" or not restore_checked[0]
                    before = T.params_sha256(model) if check else None
                    with torch.no_grad():
                        for sp, p in zip(spare, params, strict=True):
                            sp.copy_(p)
                    ewa.load(params, *version_of[name], spare)
                sums = class_sums(classes)
                if name != "raw":
                    with torch.no_grad():
                        for sp, p in zip(spare, params, strict=True):
                            p.copy_(sp)
                    if check:
                        after = T.params_sha256(model)
                        if after != before:
                            raise T.ToolError(f"the raw weights after the val of {name} are not the ones before it")
                        restore_checked[0] = True
                T._sync(device)
                row["versions"][name] = dict(class_sums=[sums.get(r) for r in range(T.VAL_CLASSES)],
                                             loss=sum(sums[r] for r in classes) / n_tokens,
                                             seconds=time.perf_counter() - t_version)
            row["seconds"] = time.perf_counter() - t_val
            model.train()
            return row

        def write_row(row):
            """train_exp07's write_row, unchanged."""
            mw("val.jsonl")
            with open(run_dir / "val.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            bad = [v for v, x in row["versions"].items() if x is not None and not math.isfinite(x["loss"])]
            if bad:
                raise T.NonFinite(f"val loss of {bad} is not finite")

        def write_ckpt(step):
            """train_exp07's write_ckpt with sec. 2.4's changes: the momentum times B / B0 (not at B = B0); meta's
            tokens the cumulative tokens, batch_tokens the batch up to step, kappa that batch's, grad_scale,
            momentum_scale and momentum_unit added. Returns the file's relative path and SHA-256."""
            t = time.perf_counter()
            rel = f"ckpt/{T.ckpt_name(step)}"
            path = run_dir / rel
            path.parent.mkdir(exist_ok=True)
            mw(rel)
            obj = dict(params={name: p.detach().cpu() for name, p in model.named_parameters()})
            if spec["mu"] > 0:
                mom = {name: (optimizers[1].state[p]["momentum"].detach().cpu() if optimizers[1].state[p]
                              else torch.zeros_like(p, device="cpu")) for name, p in muonh_named}
                if B != B0:
                    mom = {name: m * (B / B0) for name, m in mom.items()}
                obj["momentum"] = mom
            aux = optimizers[0].param_groups
            obj["meta"] = dict(
                run_id=spec["run_id"], step=step, tokens=tokens, batch_tokens=B, seed=spec["seed"],
                polar=spec["polar"], mu=spec["mu"], matrix_lr=optimizers[1].param_groups[0]["lr"],
                aux_lr=dict(embed=aux[0]["lr"], head=aux[1]["lr"], scalar=aux[2]["lr"]),
                lr_mult=T.lr_multiplier(step - 1, W) if step > 0 else None, kappa=hp["kappa"],
                grad_scale=B0 / B, momentum_scale=B / B0, momentum_unit=MOMENTUM_UNIT,
                config_sha256=config_sha, code_sha256=ctx["code_sha256"])
            tmp = path.with_name(path.name + ".tmp")
            torch.save(obj, tmp)
            os.replace(tmp, path)
            sha = T.sha256_file(path)
            row = dict(step=step, tokens=tokens, file=rel, size=path.stat().st_size, sha256=sha,
                       seconds=time.perf_counter() - t)
            mw("ckpt_index.jsonl")
            with open(run_dir / "ckpt_index.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if mirror is not None:
                mirror.submit(rel, step)
                mirror.submit_records(step)
            return rel, sha

        def write_state(step, slot, trigger):
            """train_exp07's write_state (the slot form only) with format exp07-todo6-state-1, the cumulative tokens,
            data_position the stream's (the cumulative tokens) and the figc part."""
            t = time.perf_counter()
            rel = T.slot_rel(slot)
            path = run_dir / rel
            path.parent.mkdir(exist_ok=True)
            mw(rel)
            state = dict(
                meta=dict(format=STATE_FORMAT, run_id=spec["run_id"], step=step, tokens=tokens,
                          settings_sha256=settings_sha, data_position=train_loader.position, written_at=T._utc_now()),
                params={name: p.detach().cpu() for name, p in model.named_parameters()},
                ewa=None if ewa is None else {repr(tau): [c.cpu() for c in ewa.copies[tau]] for tau in ewa.taus},
                optim_adamw=T._to_cpu(optimizers[0].state_dict()), optim_muonh=T._to_cpu(optimizers[1].state_dict()),
                rng=dict(cpu=torch.get_rng_state(),
                         cuda=list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else []),
                stop=dict(fine_after=fine_after, training_time=training_time, last_val_step=last_val_step),
                figc=dict(batch=B, tokens=tokens, intervals=[dict(x) for x in intervals],
                          decisions=[json.loads(json.dumps(d)) for d in decisions],
                          last_switch_step=last_switch_step, next_grid=next_grid(tokens), val_done=val_step == step))
            state["sha256"] = {part: T.part_sha256(state[part]) for part in STATE_PARTS}
            tmp = path.with_name(path.name + ".tmp")
            torch.save(state, tmp)
            os.replace(tmp, path)
            seconds = time.perf_counter() - t
            log(f"resume_state: step {step} slot {slot} trigger {trigger} bytes {path.stat().st_size}")
            row = dict(step=step, tokens=tokens, file=rel, bytes=path.stat().st_size, seconds=seconds,
                       sha256=T.sha256_file(path), parts_sha256=state["sha256"], slot=slot, trigger=trigger)
            del state
            mw("state_index.jsonl")
            with open(run_dir / "state_index.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if mirror is not None:
                mirror.submit("state_index.jsonl", step)
                mirror.submit(rel, step, inplace=True)

        def write_slot_state(step, slot, trigger):
            """train_exp07's write_slot_state, unchanged."""
            bad = flush()
            if bad is not None:
                raise T.NonFinite(f"training loss at step {bad} is not finite")
            if mirror is not None:
                mirror.submit_records(step)
            write_state(step, slot, trigger)

        def die(event, step):
            """--die-at (t3): the process ends here as a cut VM would end it, with no process_end and no end.json;
            the copies asked for are waited for first and the estimator child is stopped, so the point is the same in
            every run."""
            if ctx["die_at"] == (event, step):
                if mirror is not None:
                    mirror.drain()
                if est is not None:
                    est.stop()
                os._exit(EXIT_DIE)

        def estimate(j, step, ckpt_rel, ckpt_sha):
            """Sec. 2.5, item 3: (values, estimate record, seconds); values None when the estimate failed twice."""
            nonlocal est
            if "fake_estimates" in test:
                if str(j) not in test["fake_estimates"]:
                    raise T.ToolError("the test's fake_estimates lacks a decision point")
                return fake_values(test["fake_estimates"][str(j)]), dict(
                    fake=True, prefix=None, files=None, ckpt=ckpt_rel, ckpt_sha256=ckpt_sha, attempts=[]), 0.0
            prefix_rel = f"estimates/step{step:07d}"
            prefix = run_dir / prefix_rel
            row = dict(run_id=spec["run_id"], step=step, tokens=tokens, role="figC_decision", kinds=["decision"],
                       ckpt=str(run_dir / ckpt_rel), ckpt_sha256=ckpt_sha, out_prefix=str(prefix),
                       val_jsonl=str(run_dir / "val.jsonl"))
            attempts, seconds = [], 0.0
            for attempt in (1, 2):
                if est is None:
                    est = Estimator(spec, ctx["process_log_dir"], run_dir / "estimator", ctx["compile"])
                    est.start()
                try:
                    ans = est.ask(row)
                except EstimatorEnded as e:
                    seconds += e.answer.get("request_seconds", e.answer.get("seconds", 0.0))
                    attempts.append(dict(process=est.name, status=e.status, seconds=e.answer.get("request_seconds",
                                                                                                e.answer.get("seconds")),
                                         gpu_memory=e.answer.get("gpu_memory"),
                                         exception_type=e.answer.get("exception_type")))
                    est.stop()
                    est = None
                    continue
                seconds += ans["request_seconds"]
                attempts.append(dict(process=est.name, status=ans["status"], seconds=ans["request_seconds"],
                                     gpu_memory=ans.get("gpu_memory"), exception_type=None))
                st = ans["status"]
                if st == "refused":
                    raise T.ToolError("the estimator refused the row (checkpoint SHA-256 or meta)")
                if st == "skipped_done" and attempt == 1:
                    raise T.ToolError("the estimator found the row's files at the first attempt")
                files = estimate_files(prefix)
                if mirror is not None:
                    for name in sorted(files):
                        mirror.submit(f"estimates/{name}", step)
                rec = dict(fake=False, prefix=prefix_rel, files=files, ckpt=ckpt_rel, ckpt_sha256=ckpt_sha,
                           attempts=attempts)
                if st == "nonfinite_weights":
                    return nonfinite_values(), rec, seconds
                doc = json.loads(prefix.with_name(prefix.name + ".json").read_text())
                return FB.point_values(doc["composites"]), rec, seconds
            return None, dict(fake=False, prefix=prefix_rel, files=None, ckpt=ckpt_rel, ckpt_sha256=ckpt_sha,
                              attempts=attempts), seconds

        # start the clock
        training_time = 0
        last_val_step = 0
        val_step = None  # the step whose val row this process (or the state) wrote last
        if resume is not None:
            training_time, last_val_step = state["stop"]["training_time"], state["stop"]["last_val_step"]
            val_step = start_step if state["figc"]["val_done"] else None
            del state
        state_minutes, state_steps = ctx.get("state_every_minutes"), set(ctx.get("state_at_steps") or ())
        states_on = state_minutes is not None or bool(state_steps)
        resumed_slot = None if resume is None else resume["record"].get("slot")
        next_slot = "a" if resumed_slot is None else T._other_slot(resumed_slot)
        state_ref = None
        tokens_before = None  # the cumulative tokens before the step that led to `step`
        t0 = time.perf_counter()
        step = start_step
        while True:
            if mirror is not None and mirror.error is not None:
                raise T.ToolError("mirror: a copy failed")
            if step == W and ewa is None:
                ewa = T.EWACopies(params, spec["ewa_taus"], is_muonh)

            # --------------- VALIDATION SECTION -----------------
            ks = crossed_ks(tokens_before, tokens) if tokens_before is not None else []
            j = RU.decision_crossed(tokens_before, tokens) if tokens_before is not None else None
            kinds = {"initial"} if step == 0 else set()
            if any(k % 4 == 0 for k in ks):
                kinds.add("coarse")
            if ks and fine_after is not None and step > fine_after:
                kinds.add("fine")
            last = tokens + B > token_cap  # sec. 2.6: the next batch would pass the cap
            clock_stopped = False
            cap_after_decision = False
            if resume is not None and step == start_step:
                # sec. 2.7, item 5: the state's step had its val, checkpoint, estimate and decision; a state written
                # after a decision that raised the batch past the cap (sec. 2.6) ends the run here
                if last:
                    stop_reason = "token_cap"
            elif kinds or last:
                time_since_last_val = time.perf_counter() - t0
                last_val_step = step
                training_time += time_since_last_val
                clock_stopped = True
                row = measure(step, spec["val_subset_m"], versions)
                row["train_time_s"] = training_time
                losses = {v: x["loss"] for v, x in row["versions"].items() if x is not None}
                if any(losses.get(v, math.inf) < target for v in stop_versions):
                    stop_reason = "target_reached"
                elif last:
                    stop_reason = "token_cap"
                decide = j is not None and stop_reason is None
                ckpt_here = decide and arm in ("adapt", "fixed")
                if stop_reason is not None:
                    kinds.add("final")
                if ckpt_here:
                    kinds.add("ckpt")
                row["kinds"] = [k for k in T.VAL_KINDS if k in kinds]
                log(f"step:{step} val_loss:{losses['raw']:.5f} train_time:{training_time:.3f}s")
                write_row(row)
                val_step = step
                if fine_after is None and any(loss <= target + margin for loss in losses.values()):
                    fine_after = step
                ckpt_rel = ckpt_sha = None
                if ckpt_here:  # sec. 2.5, item 2
                    bad = flush()
                    if bad is not None:
                        raise T.NonFinite(f"training loss at step {bad} is not finite")
                    ckpt_rel, ckpt_sha = write_ckpt(step)
                    if hook is not None:
                        hook("ckpt", step)
                    die("after_ckpt", step)
                    if arm == "fixed" and test.get("stop_after_decision") == j:
                        stop_reason = "test_stop"
                if decide and arm != "fixed":  # sec. 2.5, items 3 and 4
                    t_dec = time.perf_counter()
                    if arm == "adapt":
                        values, est_rec, est_s = estimate(j, step, ckpt_rel, ckpt_sha)
                        if values is None:
                            estimate_attempts_failed = est_rec
                            raise _EstimateFailed()
                        nb = RU.next_batch_adaptive(B, values["main_A_U"]["token"], spec["c3"], B_cap)
                        diag = RU.decision_diagnostics(values)
                        x_values = jsonable(values)
                    else:
                        est_rec, est_s, diag, x_values = None, 0.0, None, None
                        nb = dict(RU.next_batch_ramp(B, tokens, spec["c_r"], B_cap), m=None, kept_nonfinite=False,
                                  near_border=False, marks=[])
                    B_new = nb["batch"]
                    settings_after = None
                    if B_new != B:  # sec. 2.3: the switch, here, before the state's judgement
                        hp_new = hparams(spec, B_new)
                        factor, t_adam = apply_batch(optimizers, hp_new, hp["adam_beta2"])
                        settings_after = dict(muon_lr=hp_new["muon_lr"], adam_lr_embed=hp_new["adam_lr_embed"],
                                              adam_lr_head=hp_new["adam_lr_head"],
                                              adam_lr_scalar=hp_new["adam_lr_scalar"],
                                              adam_beta2=hp_new["adam_beta2"], grad_scale=B0 / B_new,
                                              exp_avg_sq_factor=factor, exp_avg_sq_t=t_adam)
                    dec = dict(j=j, step=step, tokens=tokens, arm=arm, batch_before=B, batch_after=B_new, x=nb["x"],
                               m=nb["m"], marks=list(nb["marks"]), kept_nonfinite=nb["kept_nonfinite"],
                               near_border=nb["near_border"], values=x_values, diagnostics=diag, estimate=est_rec,
                               estimate_seconds=est_s, steps_since_switch=step - last_switch_step,
                               ckpt=None if ckpt_rel is None else dict(file=ckpt_rel, sha256=ckpt_sha),
                               settings_after=settings_after, written_at=T._utc_now())
                    dec = json.loads(json.dumps(jsonable(dec)))
                    mw("decisions.jsonl")
                    with open(run_dir / "decisions.jsonl", "a") as f:
                        f.write(json.dumps(dec) + "\n")
                    if mirror is not None:
                        mirror.submit("decisions.jsonl", step)
                    decisions.append(dec)
                    estimate_seconds_total += est_s
                    if B_new != B:
                        B, hp = B_new, hp_new
                        train_loader.batch_size = B
                        last_switch_step = step
                        switches += 1
                    ctx["screen"](f"decision j={j}: done ({time.perf_counter() - t_run0:.1f} s since the run's start;"
                                  f" this decision {time.perf_counter() - t_dec:.1f} s)")
                    if hook is not None:
                        hook("decision", step)
                    die("after_decision", step)
                    if test.get("stop_after_decision") == j:
                        stop_reason = "test_stop"
                    elif tokens + B > token_cap:
                        cap_after_decision = True  # sec. 2.6: after the state's judgement
            # sec. 2.5, item 5: the state's judgement (train_exp07's, unchanged)
            if states_on and stop_reason is None:
                if step == start_step:
                    state_ref = _state_clock()
                else:
                    trigger = []
                    if state_minutes is not None and _state_clock() - state_ref >= 60 * state_minutes:
                        trigger.append("minutes")
                    if step in state_steps:
                        trigger.append("steps")
                    if trigger:
                        if not clock_stopped:
                            training_time += time.perf_counter() - t0
                            last_val_step = step
                            clock_stopped = True
                        write_slot_state(step, next_slot, trigger[0] if len(trigger) == 1 else trigger)
                        state_ref = _state_clock()
                        next_slot = T._other_slot(next_slot)
                        if hook is not None:
                            hook("state", step)
                        die("after_state", step)
            if cap_after_decision:
                stop_reason = "token_cap"
            if clock_stopped:
                t0 = time.perf_counter()

            if stop_reason is not None:
                break

            # --------------- TRAINING SECTION -----------------
            inputs, targets = train_loader.next_batch()
            assert len(inputs) % train_mbs == 0
            train_loss = torch.zeros((), dtype=torch.float64, device=device)
            for i in range(len(inputs) // train_mbs):
                loss = model(inputs[i*train_mbs:(i+1)*train_mbs], targets[i*train_mbs:(i+1)*train_mbs])
                loss.backward()
                train_loss += loss.detach()
            for name, p in model.named_parameters():
                assert p.grad is not None, name
            if B != B0:  # sec. 2.3: the gradient of the sum over B tokens in units of B0 tokens
                torch._foreach_mul_([p.grad for p in params], B0 / B)
            eta = T.set_hparams(optimizers, step, W)
            for opt in optimizers:
                opt.step()
            if ewa is not None:
                ewa.update(params)
            model.zero_grad(set_to_none=True)
            steps_done = step + 1
            if first_step_s is None:
                T._sync(device)
                now = time.perf_counter()
                first_step_s = now - t_run0
                if _process_t0 is not None:
                    first_step_since_process_start_s = now - _process_t0
            tokens_before, tokens = tokens, tokens + B
            intervals_add(intervals, step + 1, B)
            pending.append((step + 1, train_loss, eta, tokens, B, optimizers[1].param_groups[0]["lr"],
                            optimizers[0].param_groups[0]["betas"][1]))
            if len(pending) >= T.TRAIN_LOG_EVERY:
                bad = flush()
                if bad is not None:
                    raise T.NonFinite(f"training loss at step {bad} is not finite")
            if hook is not None:
                hook("step", steps_done)
            step += 1
        status = "complete"
    except _EstimateFailed:
        status, error = "estimate_failed", "the estimate failed twice at a decision point"
    except T.DataExhausted as e:
        status, error = "data_exhausted", str(e)
    except T.NonFinite as e:
        status, error = "nonfinite", str(e)
    except TOOL_ERRORS as e:
        status, error = "tool_error", "".join(traceback.format_exception(e))
    except torch.cuda.OutOfMemoryError as e:
        status, error = "oom", "".join(traceback.format_exception(e))
    except KeyboardInterrupt as e:
        status, error = "stopped_by_user", "".join(traceback.format_exception(e))
    except BaseException as e:
        status, error = "exception", "".join(traceback.format_exception(e))
    finally:
        if est is not None:
            try:
                est.stop()
            except Exception:  # noqa: BLE001 - the run's end is written whatever the child does
                pass
        flush_error = bad = None
        try:
            bad = flush()
        except Exception as e:
            flush_error = repr(e)
        if bad is not None and status == "complete":
            status, error = "nonfinite", f"training loss at step {bad} is not finite"
        end = dict(run_id=spec["run_id"], status=status, stop_reason=stop_reason if status == "complete" else None,
                   steps=steps_done, tokens=tokens, error=error)
        if bad is not None:
            end["nonfinite_train_loss_step"] = bad
        if flush_error is not None:
            end["flush_error"] = flush_error
        end["fine_after_step"] = fine_after
        try:
            end["S"] = T.crossing_steps(T.read_jsonl(run_dir / "val.jsonl"), target, stop_versions)
        except Exception as e:
            end["S_error"] = repr(e)
        end["final_params_sha256"] = None
        if initialized:
            try:
                end["final_params_sha256"] = T.params_sha256(model)
            except Exception as e:
                end["final_params_error"] = repr(e)
        if resume is not None:
            end["resume"] = dict(n=resume["record"]["n"], step=resume["record"]["step"])
        end.update(final_batch=B, decisions=len(decisions), estimate_seconds_total=estimate_seconds_total,
                   switches=switches)
        if estimate_attempts_failed is not None:
            end["estimate_failed"] = estimate_attempts_failed
        end["train_time_s"] = float(training_time)
        end["first_step_s"] = first_step_s
        end["first_step_since_process_start_s"] = first_step_since_process_start_s
        end["max_memory_allocated"] = end["max_memory_reserved"] = None
        if device.type == "cuda":
            try:
                end["max_memory_allocated"] = int(torch.cuda.max_memory_allocated(device))
                end["max_memory_reserved"] = int(torch.cuda.max_memory_reserved(device))
            except Exception as e:
                end["memory_error"] = repr(e)
        if mirror is not None:
            mirror.drain()
            if mirror.error is not None:
                end["mirror_error"] = mirror.error
                if status == "complete":
                    status, end["stop_reason"], end["error"] = "tool_error", None, f"mirror: {mirror.error}"
                    end["status"] = status
        end.update(ended_at=T._utc_now(), wall_s=time.time() - t_start)
        mw("end.json")
        (run_dir / "end.json").write_text(json.dumps(end, indent=1) + "\n")
        log(f"todo6_end: {json.dumps(dict((k, v) for k, v in end.items() if k != 'error'))}")
        if mirror is not None:
            if mirror.error is None:
                mirror.submit_records(steps_done)
            mirror.drain()
            mirror.close()
            if mirror.error is not None and "mirror_error" not in end:
                end["mirror_error"] = mirror.error
                if status == "complete":
                    status, end["stop_reason"], end["error"] = "tool_error", None, f"mirror: {mirror.error}"
                    end["status"] = status
                (run_dir / "end.json").write_text(json.dumps(end, indent=1) + "\n")
                log(f"todo6_end_mirror_error: end.json rewritten; status {status}")
        if status == "complete":
            try:
                blank = T.blank_slots(run_dir, None if ctx["mirror_dir"] is None
                                      else Path(ctx["mirror_dir"]) / spec["run_id"], steps_done)
            except Exception as e:
                blank = dict(error=repr(e))
            if blank is not None:
                log(f"todo6_slot_blank: {json.dumps(blank)}")
    return dict(end, run_dir=run_dir)


class _EstimateFailed(Exception):
    """Sec. 2.5, item 3: the second attempt failed too."""


# ----------------------------------------------------------------------------- the command line (sec. 2.9)

def _die_at(text):
    m = re.fullmatch(r"(after_state|after_ckpt|after_decision):([0-9]+)", text)
    if m is None:
        raise argparse.ArgumentTypeError("is not <after_state|after_ckpt|after_decision>:<step>")
    return m.group(1), int(m.group(2))


def build_parser():
    ap = argparse.ArgumentParser(description="exp07 TODO6: Figure C's training path with a variable batch.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--mirror-dir", required=True)
    r.add_argument("--process-log", required=True)
    r.add_argument("--state-every-minutes", required=True, type=T._positive_minutes)
    r.add_argument("--resume-from-slots", default=None)
    r.add_argument("--deterministic", action="store_true")
    r.add_argument("--no-compile", action="store_true")
    r.add_argument("--state-at-steps", type=T._step_list, default=None)
    r.add_argument("--die-at", type=_die_at, default=None)
    s = sub.add_parser("select")
    s.add_argument("--spec", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--slots", required=True)
    return ap


def screen(s):
    print(s, flush=True)


def main(argv=None, *, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS, restore_check="first", hook=None):
    """The command line. seq_len, val_class_seqs, restore_check and hook are the tests' way to small sizes (the
    command line cannot set them)."""
    global _process_t0
    _process_t0 = time.perf_counter()
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_SPEC
    try:
        if args.cmd == "select":
            return select_command(args, seq_len=seq_len, val_class_seqs=val_class_seqs)
        return run_command(args, argv, seq_len=seq_len, val_class_seqs=val_class_seqs, restore_check=restore_check,
                           hook=hook)
    finally:
        _process_t0 = None


def select_command(args, *, seq_len, val_class_seqs):
    try:
        spec, _ = read_spec(args.spec, seq_len, val_class_seqs)
        result, chosen, slots, states = select_slot(spec, args.out_dir, args.slots)
    except (SpecError, ValueError, OSError) as e:
        screen(f"todo6_train select: stopped ({type(e).__name__}: {e})" if isinstance(e, SpecError) else
               f"todo6_train select: stopped ({type(e).__name__})")
        return EXIT_SPEC
    del states
    screen(json.dumps(dict(result=result, chosen=chosen, slots=slots)))
    return {"chosen": 0, "no_usable_slot": EXIT_NO_SLOT, "resume_mismatch": EXIT_MISMATCH}[result]


def run_command(args, argv, *, seq_len, val_class_seqs, restore_check, hook):
    if args.deterministic:  # before any CUDA use (train_exp07._main's settings)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    try:
        spec, spec_sha = read_spec(args.spec, seq_len, val_class_seqs)
        check_data(spec, seq_len, val_class_seqs)
        T.check_float32_precision()
        if "LOCAL_RANK" in os.environ:
            raise SpecError("todo6_train.py does not run under torchrun")
        resuming = args.resume_from_slots is not None
        if (Path(args.out_dir) / spec["run_id"]).exists() and not resuming:
            raise SpecError("the run folder exists already")
    except (SpecError, ValueError, OSError, RuntimeError) as e:
        screen(f"todo6_train run: stopped ({type(e).__name__}: {e})" if isinstance(e, SpecError) else
               f"todo6_train run: stopped ({type(e).__name__})")
        return EXIT_SPEC
    process = process_name("train")
    plog = ProcessLog(args.process_log, process)
    codes = code_sha256()
    plog.start("train", argv, codes, run_id=spec["run_id"], spec_sha256=spec_sha)
    code, ended_by, err = EXIT_SPEC, "exception", None
    try:
        code, ended_by = _run_body(args, spec, spec_sha, plog, process, codes, seq_len=seq_len,
                                   val_class_seqs=val_class_seqs, restore_check=restore_check, hook=hook)
    except BaseException as e:  # noqa: BLE001 - every exit after process_start has its process_end
        err = error_of(e)
        if isinstance(e, KeyboardInterrupt):
            code, ended_by = T.EXIT_CODES["stopped_by_user"], "stopped_by_user"
        elif isinstance(e, TOOL_ERRORS):
            code, ended_by = T.EXIT_CODES["tool_error"], "tool_error"
        else:
            code, ended_by = T.EXIT_CODES["exception"], "exception"
        screen(f"todo6_train run: stopped ({type(e).__name__})")
    plog.end(code, ended_by, err)
    return code


def _run_body(args, spec, spec_sha, plog, process, codes, *, seq_len, val_class_seqs, restore_check, hook):
    """Everything after process_start: (exit code, ended_by)."""
    device = T.setup_device()
    screen(f"todo6_train run: start {spec['name']} attempt {spec['attempt']}")
    proc = dict(name=process, argv=list(sys.argv), spec=str(Path(args.spec).resolve()), spec_sha256=spec_sha,
                out_dir=str(Path(args.out_dir).resolve()), compile=not args.no_compile, mirror_dir=args.mirror_dir,
                resume_from_slots=args.resume_from_slots, deterministic=args.deterministic,
                state_every_minutes=args.state_every_minutes, state_at_steps=args.state_at_steps,
                die_at=None if args.die_at is None else list(args.die_at))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    resume = None
    if args.resume_from_slots is not None:
        result, chosen, slots, states = select_slot(spec, args.out_dir, args.resume_from_slots)
        if result == "resume_mismatch":
            plog.row("resume_mismatch", slots=[s["slot"] for s in slots if s["decisions"] == "mismatch"])
            screen("todo6_train run: resume_mismatch (nothing changed)")
            return EXIT_MISMATCH, "resume_mismatch"
        if result == "no_usable_slot":
            screen("todo6_train run: no_usable_slot (nothing changed)")
            return EXIT_NO_SLOT, "no_usable_slot"
        state = states.pop(chosen)
        record = prepare_resume(spec, args.out_dir, Path(os.path.abspath(args.resume_from_slots)) /
                                f"state_{chosen}.pt", args.mirror_dir, proc, state)
        record.update(slot=chosen, slots=slots)
        resume = dict(state=state, record=record)
        del state, states
        screen(f"todo6_train run: resume from slot {chosen}")
    ctx = dict(device=device, compile=not args.no_compile, code_sha256=codes, env=T.env_record(device),
               process=proc, restore_check=restore_check, mirror_dir=args.mirror_dir,
               state_every_minutes=args.state_every_minutes, state_at_steps=args.state_at_steps, die_at=args.die_at,
               process_log_dir=Path(args.process_log).parent, screen=screen)
    model = T.build_model(device, not args.no_compile)
    ctx["cpu_model"] = T.GPT(vocab_size=T.VOCAB_SIZE, num_layers=T.NUM_LAYERS, model_dim=T.MODEL_DIM)
    ctx["spare"] = [torch.empty_like(p) for p in model.parameters()]
    end = train_run(model, spec, args.out_dir, ctx, seq_len=seq_len, val_class_seqs=val_class_seqs, hook=hook,
                    resume=resume)
    status = end["status"]
    mem = end.get("max_memory_allocated")
    screen(f"todo6_train run: end {spec['name']} attempt {spec['attempt']}: status {status}, stop_reason"
           f" {end['stop_reason']}" + ("" if mem is None else f", max_gpu_memory_allocated_bytes {mem}"))
    return (0 if status in RULE_ENDS else T.EXIT_CODES[status]), status


if __name__ == "__main__":
    sys.exit(main())
