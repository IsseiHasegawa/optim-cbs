"""Shared parts of the Track 3 batch-sweep codes (spec 10-2 sec. 4; exp03 step 4 from TODO2 on).

scripts/track3_sweep36.py (and the later copies of other records) import this module for: the settings, read from
SWEEP_* environment variables (the code takes no arguments); the eval and record steps; the shard plan, checked before
training; the save steps; and the Recorder, which writes <SWEEP_OUT>/metrics.jsonl and summary.json and the saves
<SWEEP_SAVE_DIR>/step%06d.pt.

    SWEEP_BATCH_TOKENS   batch tokens, a positive multiple of 65,536 (required)
    SWEEP_TRAIN_STEPS    K, the number of updates (required)
    SWEEP_EVAL_TOKENS    eval interval in tokens (65,536,000)
    SWEEP_RECORD_TOKENS  interval of the gradient, update and train-loss records in tokens (13,107,200)
    SWEEP_RECORD         1 or 0: the gradient, update and train-loss records on or off (1)
    SWEEP_OUT            output directory, must not exist (<cwd>/sweep)
    SWEEP_SAVE_STEPS     steps to save, comma-separated, ascending, each in 1..K (none: nothing is saved)
    SWEEP_SAVE_DIR       directory of the saves, must not exist; required with SWEEP_SAVE_STEPS, refused without it

The Recorder only reads: it does not change the model's forward, does not call muon_update, changes no backend setting
and uses no random number. Its sums and copies are new tensors; the parameters, gradients and optimizer states are not
written. A save only reads the model's and the optimizers' state_dict(). Nothing here loads a save (spec 10-2
revision 1: resuming and branching are a later TODO's).
"""
import atexit
import datetime
import hashlib
import json
import math
import os
import re
import socket
import struct
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import torch
import torch.distributed as dist

BASE_BATCH_TOKENS = 524288  # #36 line 249; b = batch tokens / this
MB_TOKENS = 64 * 1024  # mbs (64 sequences, #36 line 250) x seq_len 1024: the first microbatch's tokens
DEFAULT_EVAL_TOKENS = 65_536_000
DEFAULT_RECORD_TOKENS = 13_107_200
KNOWN = ("SWEEP_BATCH_TOKENS", "SWEEP_TRAIN_STEPS", "SWEEP_EVAL_TOKENS", "SWEEP_RECORD_TOKENS", "SWEEP_RECORD",
         "SWEEP_OUT", "SWEEP_SAVE_STEPS", "SWEEP_SAVE_DIR")
MAGIC, VERSION = 20240520, 1  # _load_data_shard of #36, lines 29-30
HEADER_BYTES = 256 * 4


@dataclass(frozen=True)
class Config:
    batch_tokens: int
    train_steps: int
    eval_tokens: int
    record_tokens: int
    record: bool
    out: str
    save_steps: tuple = ()
    save_dir: str | None = None


def _positive(env, name, default=None):
    text = env.get(name)
    if text is None:
        if default is None:
            raise SystemExit(f"sweep: {name} is required")
        return default
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise SystemExit(f"sweep: {name} must be a positive integer, not {text!r}")
    return int(text)


def load_config(env=None, argv=None):
    """The settings from the SWEEP_* variables; SystemExit (before anything is built) if one is wrong."""
    env = os.environ if env is None else env
    argv = sys.argv if argv is None else argv
    # #36 line 257 reads num_trials from sys.argv[-1]; with no argument it stays 1
    if len(argv) != 1:
        raise SystemExit(f"sweep: the code takes no arguments (the settings are SWEEP_* variables), got {argv[1:]}")
    unknown = sorted(k for k in env if k.startswith("SWEEP_") and k not in KNOWN)
    if unknown:
        raise SystemExit(f"sweep: unknown variables {unknown} (known: {', '.join(KNOWN)})")
    batch = _positive(env, "SWEEP_BATCH_TOKENS")
    if batch % MB_TOKENS:
        raise SystemExit(f"sweep: SWEEP_BATCH_TOKENS {batch} is not a multiple of {MB_TOKENS}")
    steps = _positive(env, "SWEEP_TRAIN_STEPS")
    eval_tokens = _positive(env, "SWEEP_EVAL_TOKENS", DEFAULT_EVAL_TOKENS)
    record_tokens = _positive(env, "SWEEP_RECORD_TOKENS", DEFAULT_RECORD_TOKENS)
    record = env.get("SWEEP_RECORD", "1")
    if record not in ("0", "1"):
        raise SystemExit(f"sweep: SWEEP_RECORD must be 0 or 1, not {record!r}")
    out = env.get("SWEEP_OUT", str(Path.cwd() / "sweep"))
    if not out:
        raise SystemExit("sweep: SWEEP_OUT is empty")
    if os.path.lexists(out):
        raise SystemExit(f"sweep: SWEEP_OUT {out} exists; it is not reused")
    save, save_dir = _save_settings(env, steps)
    return Config(batch, steps, eval_tokens, record_tokens, record == "1", out, save, save_dir)


def _save_settings(env, K):
    text, save_dir = env.get("SWEEP_SAVE_STEPS"), env.get("SWEEP_SAVE_DIR")
    if text is None:
        if save_dir is not None:
            raise SystemExit("sweep: SWEEP_SAVE_DIR is given without SWEEP_SAVE_STEPS")
        return (), None
    if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", text):
        raise SystemExit(f"sweep: SWEEP_SAVE_STEPS must be comma-separated positive integers, not {text!r}")
    steps = [int(x) for x in text.split(",")]
    if len(set(steps)) != len(steps):
        raise SystemExit(f"sweep: SWEEP_SAVE_STEPS has duplicates: {text}")
    if steps != sorted(steps):
        raise SystemExit(f"sweep: SWEEP_SAVE_STEPS is not ascending: {text}")
    if steps[-1] > K:
        raise SystemExit(f"sweep: SWEEP_SAVE_STEPS has {steps[-1]}, more than SWEEP_TRAIN_STEPS {K}")
    if not save_dir:
        raise SystemExit("sweep: SWEEP_SAVE_DIR is required with SWEEP_SAVE_STEPS")
    if os.path.lexists(save_dir):
        raise SystemExit(f"sweep: SWEEP_SAVE_DIR {save_dir} exists; it is not reused")
    return tuple(steps), save_dir


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def backend_settings():
    def get(f):
        try:
            return f()
        except Exception as e:
            return f"unavailable: {type(e).__name__}"
    return dict(
        cuda_matmul_allow_tf32=get(lambda: torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=get(lambda: torch.backends.cudnn.allow_tf32),
        float32_matmul_precision=get(torch.get_float32_matmul_precision),
        deterministic_algorithms=get(torch.are_deterministic_algorithms_enabled),
        cudnn_benchmark=get(lambda: torch.backends.cudnn.benchmark),
        cudnn_deterministic=get(lambda: torch.backends.cudnn.deterministic),
        CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def code_files():
    """The path and SHA-256 of the code that runs (sys.argv[0]) and of this file."""
    return {"code_file": os.path.abspath(sys.argv[0]), "code_sha256": sha256_file(sys.argv[0]),
            "common_file": os.path.abspath(__file__), "common_sha256": sha256_file(__file__)}


def config_line(cfg):
    """One log line: the settings, both codes' SHA-256, the torch version and the backend settings."""
    return "sweep_config: " + json.dumps(dict(config=asdict(cfg), **code_files(), torch=torch.__version__,
                                              backend=backend_settings()), sort_keys=True)


def _positive_ints(*values):
    for v in values:
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"positive integers expected, not {v!r}")


def ceil_div(a, b):
    """Integer ceil(a / b) for positive integers (no floating point, so a large m gives no rounding error)."""
    _positive_ints(a, b)
    return -(-a // b)


def _token_steps(B, K, interval):
    """The steps ceil_div(m x interval, B) < K for m = 1, 2, ...: where the consumed tokens first reach each multiple."""
    _positive_ints(B, K, interval)
    out, m = set(), 1
    while True:
        s = ceil_div(m * interval, B)
        if s >= K:
            return out
        out.add(s)
        m += 1


def eval_steps(B, K, I):
    """{0} + {ceil_div(m x I, B) < K} + {K}, ascending, no duplicates (spec 10-2 sec. 4.2)."""
    return sorted({0, K} | _token_steps(B, K, I))


def record_steps(B, K, I):
    """{0} + {ceil_div(m x I, B) < K}, ascending; K is not included (no update is made at step K)."""
    return sorted({0} | _token_steps(B, K, I))


def save_steps_equal(K, n):
    """ceil_div(K x j, n) for j = 1 .. n: K cut into n equal parts, the last at K (spec 10-2 revision 1, R1)."""
    _positive_ints(K, n)
    return [ceil_div(K * j, n) for j in range(1, n + 1)]


def save_steps(cfg, K):
    """The set of steps to save (empty if SWEEP_SAVE_STEPS is not given)."""
    if any(not 1 <= s <= K for s in cfg.save_steps):
        raise ValueError(f"save steps {cfg.save_steps} are not all in 1..{K}")
    return set(cfg.save_steps)


def _header_tokens(path):
    with open(path, "rb") as f:
        head = f.read(HEADER_BYTES)
    if len(head) < HEADER_BYTES:
        raise SystemExit(f"sweep: {path} has {len(head)} header bytes, {HEADER_BYTES} expected")
    magic, version, tokens = struct.unpack("<3i", head[:12])
    if magic != MAGIC or version != VERSION:
        raise SystemExit(f"sweep: {path}: magic {magic}, version {version} ({MAGIC}, {VERSION} expected)")
    return tokens


def shard_plan(pattern, B, K):
    """The shards that K batches of B tokens use, counted from the headers alone by the rule of #36's
    distributed_data_generator (lines 40-51: the files in name order; when pos + B + 1 >= len(tokens) the rest of the
    shard is dropped and the next is loaded). SystemExit before training if the shards run out. No torch, no CUDA."""
    files = sorted(Path.cwd().glob(pattern))  # #36 line 40
    entries = [(str(p), _header_tokens(p)) for p in files]

    def short(done, used):
        last = entries[-1][1] if entries else 0
        per = (last - 2) // B if last >= B + 2 else 0
        need = f"about {used + -(-(K - done) // per)}" if per else "an unknown number of"
        raise SystemExit(f"sweep: {len(entries)} shards match {pattern} and give {done} of the {K} batches of {B} "
                         f"tokens; {need} shards are needed (at {per} batches per shard, the size of the last one)")

    if not entries:
        short(0, 0)
    shards = []
    it = iter(entries)
    name, n = next(it)
    pos, batches = 0, 0
    for k in range(K):
        if pos + B + 1 >= n:
            shards.append(dict(file=name, tokens=n, batches=batches, discarded=n - pos))
            nxt = next(it, None)
            if nxt is None:
                short(k, len(shards))
            name, n = nxt
            pos, batches = 0, 0
            if n < B + 1:  # #36 takes a short buffer here and fails on it
                raise SystemExit(f"sweep: {name} has {n} tokens, fewer than one batch of {B} + 1")
        pos += B
        batches += 1
    shards.append(dict(file=name, tokens=n, batches=batches, discarded=None))  # still in use after step K - 1
    return dict(pattern=pattern, batch_tokens=B, train_steps=K, shards_available=len(entries),
                shards_used=len(shards), shards=shards,
                discarded_tokens=sum(s["discarded"] for s in shards if s["discarded"] is not None),
                consumed_tokens=K * B)


def data_position(plan, step):
    """Where #36's loader stands after `step` batches, from the shard plan: the shard (index in name order, file) whose
    tokens the last batch came from and the position pos after it. The next batch starts at pos, unless
    pos + B + 1 >= the shard's tokens: then the loader drops the rest and loads the next shard (line 46)."""
    if not isinstance(step, int) or not 0 <= step <= plan["train_steps"]:
        raise ValueError(f"step {step!r} is not in 0..{plan['train_steps']}")
    done = 0
    for i, s in enumerate(plan["shards"]):
        if step <= done + s["batches"]:
            return dict(shard=i, file=s["file"], pos=(step - done) * plan["batch_tokens"])
        done += s["batches"]
    raise ValueError(f"the shard plan has {done} batches, fewer than step {step}")


def group_names(optimizers):
    """[[name of each param_group] per optimizer]: <class>_g<group>, e.g. adamw_g0 and muon_g0 in #36; the optimizer's
    index is added if two optimizers share a class."""
    names = [[f"{type(o).__name__.lower()}_g{g}" for g in range(len(o.param_groups))] for o in optimizers]
    flat = [n for row in names for n in row]
    if len(set(flat)) != len(flat):
        names = [[f"{type(o).__name__.lower()}{i}_g{g}" for g in range(len(o.param_groups))]
                 for i, o in enumerate(optimizers)]
    return names


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class Recorder:
    """Writes <cfg.out>/metrics.jsonl (one JSON object per line) and, at finish (or at exit if finish is not reached),
    summary.json. Rank 0 only."""

    def __init__(self, cfg, optimizers, batch_size, train_steps, plan, eval_steps, record_steps, print0):
        self.cfg, self.optimizers, self.B, self.K = cfg, optimizers, batch_size, train_steps
        self.plan, self.eval_steps, self.record_steps, self.print0 = plan, list(eval_steps), list(record_steps), print0
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.names = group_names(optimizers)
        self.groups = [(name, g) for row, o in zip(self.names, optimizers) for name, g in zip(row, o.param_groups)]
        self.files = code_files()
        self.start_time = now_text()
        self.evals = []
        self.saves = []
        self.finished = False
        self._first = self._first_loss = self._loss = self._batch = self._copies = None
        self.metrics = None
        if self.rank == 0:
            self.out = Path(cfg.out)
            self.out.mkdir(parents=True)
            self.metrics = open(self.out / "metrics.jsonl", "x")
            if cfg.save_steps:
                self.save_dir = Path(cfg.save_dir)
                self.save_dir.mkdir(parents=True)
            atexit.register(self._at_exit)

    def _write(self, row):
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()  # the observation run stops the process part way

    def _sqsum(self):
        """{group name: sum of p.grad^2 in fp32} as 0-dim tensors (no synchronization here)."""
        return {name: sum(p.grad.detach().float().square().sum() for p in g["params"]) for name, g in self.groups}

    def eval(self, step, val_loss, training_time):
        if self.rank != 0:
            return
        v = float(val_loss)
        self.evals.append((step, v))
        self._write(dict(kind="eval", step=step, tokens=step * self.B, val_loss=v, train_time_s=float(training_time)))

    def lr(self, step):
        if self.rank != 0:
            return
        self._write(dict(kind="lr", step=step, lr=[[g["lr"] for g in o.param_groups] for o in self.optimizers]))

    def microbatch(self, i, loss):
        """After microbatch i's backward: at i = 0 the gradient is the first microbatch's alone (summed over its
        65,536 tokens); the loss of every microbatch is added out of place."""
        if self.rank != 0 or not self.cfg.record:
            return
        loss = loss.detach()
        if i == 0:
            self._first, self._first_loss, self._loss = self._sqsum(), loss, loss
        else:
            self._loss = self._loss + loss

    def full_batch(self, step):
        """After the all_reduce, before the optimizers' step: the batch's summed gradient and a copy of the weights."""
        if self.rank != 0 or not self.cfg.record:
            return
        self._batch = self._sqsum()
        self._copies = [[p.detach().clone() for p in g["params"]] for _, g in self.groups]

    def after_step(self, step):
        if self.rank != 0 or not self.cfg.record:
            return
        update = {}
        for (name, g), copies in zip(self.groups, self._copies):
            sq = sum((p.detach().float() - c.float()).square().sum() for p, c in zip(g["params"], copies))
            update[name] = math.sqrt(float(sq))
        # The sums of the summed gradients are written as they are; dividing by the tokens is left to the analysis.
        self._write(dict(kind="grad", step=step, tokens=step * self.B, batch_tokens=self.B, first_mb_tokens=MB_TOKENS,
                         first_mb_sqsum={k: float(v) for k, v in self._first.items()},
                         batch_sqsum={k: float(v) for k, v in self._batch.items()}, update_norm=update,
                         train_loss_first_mb=float(self._first_loss) / MB_TOKENS,
                         train_loss_batch=float(self._loss) / self.B))
        self._first = self._first_loss = self._loss = self._batch = self._copies = None

    def save(self, step, model):
        """The state after `step` updates (after the eval of step `step`, before its training) to
        <SWEEP_SAVE_DIR>/step%06d.pt, written to a temporary file and renamed, so that the name only ever holds a
        whole save. Only reads: state_dict() gives the tensors themselves and torch.save copies them out."""
        if self.rank != 0:
            return
        t = time.perf_counter()
        path = self.save_dir / f"step{step:06d}.pt"
        if os.path.lexists(path):
            raise SystemExit(f"sweep: {path} exists; it is not replaced")
        payload = dict(step=step, model=model.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
                       data_position=data_position(self.plan, step), config=asdict(self.cfg), batch_tokens=self.B,
                       train_steps=self.K, code_sha256=self.files["code_sha256"],
                       common_sha256=self.files["common_sha256"], torch=str(torch.__version__), saved_at=now_text())
        tmp = path.with_name(f".{path.name}.tmp")
        made = False
        try:
            with open(tmp, "xb") as f:
                made = True
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())  # a node failure after the rename must not leave a short file under the name
            os.replace(tmp, path)
        except BaseException:
            if made:
                tmp.unlink(missing_ok=True)
            raise
        row = dict(kind="save", step=step, path=str(path.resolve()), bytes=path.stat().st_size,
                   sha256=sha256_file(path))
        row["seconds"] = time.perf_counter() - t
        self.saves.append(row)
        self._write(row)

    def summary(self, finished):
        final = [v for s, v in self.evals if s == self.K]
        return dict(
            finished=finished, config=asdict(self.cfg), b=str(Fraction(self.B, BASE_BATCH_TOKENS)),
            batch_tokens=self.B, train_steps=self.K, eval_steps=self.eval_steps, record_steps=self.record_steps,
            group_names=self.names, shard_plan=self.plan, final_val_loss=final[0] if final else None,
            last_eval_step=self.evals[-1][0] if self.evals else None, n_eval_points=len(self.evals),
            val_loss_all_finite=all(math.isfinite(v) for _, v in self.evals), save_steps=list(self.cfg.save_steps),
            saves=self.saves, **self.files,
            backend=backend_settings(), torch=torch.__version__, hostname=socket.gethostname(),
            start_time=self.start_time, end_time=now_text())

    def _write_summary(self, finished):
        with open(self.out / "summary.json", "w") as f:
            f.write(json.dumps(self.summary(finished), indent=1) + "\n")
        self.metrics.close()

    def finish(self):
        if self.rank != 0:
            return
        self._write_summary(True)
        self.finished = True
        atexit.unregister(self._at_exit)
        self.print0(f"sweep: wrote {self.out}", console=True, log=False)

    def _at_exit(self):
        if self.finished:
            return
        try:
            self._write_summary(False)
        except Exception as e:  # nothing may hide the run's own exit status
            print(f"sweep: summary.json not written at exit: {type(e).__name__}: {e}", file=sys.stderr)
