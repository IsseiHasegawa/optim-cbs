"""exp03 TODO12 (spec 14-1 sec. 4, todo/todo12.md): the parts that both training copies of the comparison share,
scripts/track3_cmp_w.py (MuonW and muon1) and scripts/track3_cmp_h.py (MuonH and muon2), in the same form (decision S2).

    CMP_METHOD         pair w: muonw or muon1; pair h: muonh or muon2 (required)
    CMP_SETTING        rec or dang: the rows of scripts/track3_cmp_hparams.py (required)
    CMP_SEED           an integer >= 0, given to torch.manual_seed just before the initial weights are drawn (required)
    CMP_MU             a number in [0, 1): the matrices' momentum instead of the table's (optional)
    CMP_LR_MULT        a positive number that multiplies the matrices' lr, not the auxiliary ones (1)
    CMP_RECORD_MATRIX  1 or 0: the record of the 72 matrices on or off (1)
    CMP_RESTORE        1 or 0: muon1 or muon2 with the removed part put back, for test B4 (0)

The SWEEP_* variables are track3_sweep_common's and are not read here. A wrong setting stops with SystemExit before
anything is built.

The reserved shards (decision S4, proposal P4): the last 8 of the 103 train shards in name order, 83 probe blocks, as
in stream M; reserved() checks that the training's shard plan stays below them, and guard_train_files() lets the
training's loader refuse them. The functions are those of the shared track3_cbs_probe (imported, not changed).

The record of the 72 matrices (decision S8): MatrixRecorder writes, for every update t, the Frobenius norm |W_t| of
each matrix of model.blocks before the update and the angle phi_t between W_t and W_{t+1}, in float64, to
<SWEEP_OUT>/matrix_geometry.f64 (described by matrix_geometry.json). It only reads the parameters, draws no random
number, and with the record off it does nothing at all.

Imports: torch, the standard library and track3_cbs_probe; the training code is not imported (the model is passed in).
"""
import atexit
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist

import track3_cbs_probe as P

# ----------------------------------------------------------------------------- constants (sec. 4.2)

TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"  # the training loader's pattern (#36 line 339, #37 line 392)
EXPECTED_TRAIN_SHARDS = 103
RESERVED_SHARDS = 8
EXPECTED_BLOCKS = 83  # 11 in each of the seven 100,000,000-token shards, 6 in the 55,324,043-token one (as stream M)
N_MATRICES = 72  # 12 blocks x (attn.q, attn.k, attn.v, attn.proj, mlp.fc, mlp.proj)
PAIRS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}  # as track3_cmp_hparams.PAIRS (the tests check both)
SETTINGS = ("rec", "dang")
RESTORABLE = ("muon1", "muon2")
KNOWN = ("CMP_METHOD", "CMP_SETTING", "CMP_SEED", "CMP_MU", "CMP_LR_MULT", "CMP_RECORD_MATRIX", "CMP_RESTORE")
MAX_SEED = 2**64 - 1  # the largest seed torch.manual_seed takes (as scripts/track3_probe.py)
TABLE_FILE = Path(__file__).resolve().with_name("track3_cmp_hparams.py")
DATA_FILE, META_FILE = "matrix_geometry.f64", "matrix_geometry.json"
CHUNK_ROWS = 512  # rows of one GPU buffer of the record; a full one is followed by a new one, nothing is synchronized
FORMULA = ("norm = sqrt(sum W_t^2); dot = sum W_t W_{t+1}; r = dot / norm; T = W_{t+1} - (dot / norm^2) W_t; "
           "phi = atan2(|T|, r); every element and sum in float64")
FORMULA_SOURCE = ("the formula of Xiao et al.'s stable_weight_step_angle (github.com/mangocrazz/"
                  "hyperball-may-not-be-a-free-lunch, commit 80b4741, experiments/alignment/train.py), written again "
                  "here in float64 (spec 14-1 sec. 4.4); their function is not called")


def _fail(text):
    raise SystemExit(f"cmp: {text}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_files():
    """The path and SHA-256 of this file and of the settings table."""
    return dict(common_file=str(Path(__file__).resolve()), common_sha256=sha256_file(__file__),
                table_file=str(TABLE_FILE), table_sha256=sha256_file(TABLE_FILE))


# ----------------------------------------------------------------------------- settings (sec. 4.1)

class CmpConfig(NamedTuple):
    pair: str
    method: str
    setting: str
    seed: int
    mu: float | None
    lr_mult: float
    record_matrix: bool
    restore: bool
    variables: dict  # every CMP_* variable as it was given


_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")


def _number(env, name):
    text = env[name]
    if not _NUMBER.fullmatch(text):
        _fail(f"{name} must be a number, not {text!r}")
    v = float(text)
    if not math.isfinite(v):
        _fail(f"{name} must be finite, not {text!r}")
    return v


def _flag(env, name, default):
    text = env.get(name, default)
    if text not in ("0", "1"):
        _fail(f"{name} must be 0 or 1, not {text!r}")
    return text == "1"


def load_config(pair, env=None):
    """The CMP_* settings of a copy of pair w or h; SystemExit (before anything is built) if one is wrong."""
    env = os.environ if env is None else env
    if pair not in PAIRS:
        raise ValueError(f"pair {pair!r} is not one of {', '.join(PAIRS)}")
    unknown = sorted(k for k in env if k.startswith("CMP_") and k not in KNOWN)
    if unknown:
        _fail(f"unknown variables {unknown} (known: {', '.join(KNOWN)})")
    method = env.get("CMP_METHOD")
    if method not in PAIRS[pair]:
        _fail(f"CMP_METHOD must be one of {', '.join(PAIRS[pair])} in this copy (pair {pair}), not {method!r}")
    setting = env.get("CMP_SETTING")
    if setting not in SETTINGS:
        _fail(f"CMP_SETTING must be one of {', '.join(SETTINGS)}, not {setting!r}")
    seed = env.get("CMP_SEED")
    if seed is None:
        _fail("CMP_SEED is required (an integer >= 0)")
    if not re.fullmatch(r"0|[1-9][0-9]*", seed) or int(seed) > MAX_SEED:
        _fail(f"CMP_SEED must be an integer from 0 to {MAX_SEED} without leading zeros, not {seed!r}")
    mu = None
    if "CMP_MU" in env:
        mu = _number(env, "CMP_MU")
        if not 0 <= mu < 1:
            _fail(f"CMP_MU must be in [0, 1), not {env['CMP_MU']!r}")
    lr_mult = 1.0
    if "CMP_LR_MULT" in env:
        lr_mult = _number(env, "CMP_LR_MULT")
        if not lr_mult > 0:
            _fail(f"CMP_LR_MULT must be positive, not {env['CMP_LR_MULT']!r}")
    record = _flag(env, "CMP_RECORD_MATRIX", "1")
    restore = _flag(env, "CMP_RESTORE", "0")
    if restore and method not in RESTORABLE:
        _fail(f"CMP_RESTORE=1 is only for {', '.join(RESTORABLE)}, not {method}")
    variables = {k: env[k] for k in sorted(env) if k.startswith("CMP_")}
    return CmpConfig(pair, method, setting, int(seed), mu, lr_mult, record, restore, variables)


def config_line(cfg):
    """One log line: the settings, this file's and the table's SHA-256 and the reserved shards' numbers. It never holds
    the text val_loss, so scripts/track3_log.py does not take it for a malformed val line."""
    line = "cmp_config: " + json.dumps(dict(config=cfg._asdict(), **code_files(), reserved_shards=RESERVED_SHARDS,
                                            expected_train_shards=EXPECTED_TRAIN_SHARDS), sort_keys=True)
    if "val_loss" in line:
        raise ValueError(f"the cmp_config line would hold the text val_loss: {line}")
    return line


# ----------------------------------------------------------------------------- the reserved shards (sec. 4.2)

_reserved = None  # [(index in name order, path)] of the reserved shards, set by reserved()


def reserved(plan, *, seqs=P.PROBE_SEQS, seq_len=P.SEQ, expected_blocks=EXPECTED_BLOCKS):
    """{shards, first_index, n_blocks, ...} of the reserved shards, after checking that exactly EXPECTED_TRAIN_SHARDS
    train shards are there (in the training loader's order), that the training's shard plan stays below the first
    reserved shard and that the probe blocks number expected_blocks; SystemExit otherwise. From now on
    guard_train_files refuses these shards. seqs, seq_len and expected_blocks are changed by the tests only."""
    global _reserved
    if plan.get("pattern") != TRAIN_PATTERN:
        _fail(f"the shard plan is of {plan.get('pattern')!r}, not {TRAIN_PATTERN!r}")
    files = sorted(Path.cwd().glob(TRAIN_PATTERN))
    if len(files) != EXPECTED_TRAIN_SHARDS:
        _fail(f"{len(files)} shards match {TRAIN_PATTERN}, {EXPECTED_TRAIN_SHARDS} expected (the reserved shards and "
              "the blocks would move)")
    try:
        shards = P.reserved_shards(files, n=RESERVED_SHARDS)
        P.check_no_overlap(plan["shards_used"], shards[0][0])
        blocks = P.probe_blocks(shards, seqs=seqs, seq_len=seq_len)
        tokens = [P.header_tokens(path) for _, path in shards]
    except ValueError as e:
        _fail(str(e))
    if len(blocks) != expected_blocks:
        _fail(f"the reserved shards give {len(blocks)} blocks, {expected_blocks} expected (their headers say "
              f"{tokens} tokens)")
    _reserved = shards
    return dict(shards=[dict(index=i, file=str(path), tokens=n) for (i, path), n in zip(shards, tokens)],
                first_index=shards[0][0], n_blocks=len(blocks), seqs=seqs, seq_len=seq_len,
                train_shards=len(files), shards_used=plan["shards_used"])


def guard_train_files(files):
    """files one at a time, for the training copy's data loader: before a reserved shard is handed out,
    P.assert_not_reserved raises, so the loader fails when it would actually open one. RuntimeError at once if
    reserved() has not been called."""
    if _reserved is None:
        raise RuntimeError("cmp: guard_train_files is used before reserved(); the reserved shards are not known")
    shards = _reserved

    def each():
        for path in files:
            P.assert_not_reserved(path, shards)
            yield path
    return each()


# ----------------------------------------------------------------------------- seed and initial weights (sec. 4.3)

def seed(n):
    """Decision S7: once, just before the loop that draws the initial weights."""
    torch.manual_seed(n)


def init_hash(model):
    """SHA-256 of every parameter in model.named_parameters() order: its name, dtype, shape and the bytes of its value
    on the CPU. The training copies call it on rank 0 only."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        data = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(f"{name}\0{t.dtype}\0{tuple(t.shape)}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


# ----------------------------------------------------------------------------- the 72 matrices (sec. 4.4)

class MatrixRecorder:
    """The norm and the angle of every matrix of model.blocks at every update (decision S8). before_step() just before
    the optimizers' step copies the matrices W_t; after_step(step) just after it computes |W_t| and phi_t from the copy
    and W_{t+1}, all in float64 on the matrices' device, and keeps the values there (no synchronization, no .item());
    flush() writes them out, called while the training clock is stopped. Rank 0 only; with the record off every method
    returns at once."""

    def __init__(self, model, out, enabled, train_steps, n_expected=N_MATRICES):
        named = [(f"blocks.{n}", p) for n, p in model.blocks.named_parameters() if p.ndim == 2]
        if len(named) != n_expected:
            _fail(f"model.blocks has {len(named)} matrices, {n_expected} expected")
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.shapes = [list(p.shape) for p in self.params]
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.enabled = bool(enabled)
        self.active = self.enabled and self.rank == 0
        self.out = Path(out)
        self.train_steps = train_steps
        self.n = len(self.params)
        self.values_per_row = 1 + 2 * self.n
        self.rows = 0  # rows written to the file
        self.first_step = self.last_step = None
        self.finished = False
        self.flushes = 0
        self.flush_seconds = 0.0
        self.event_ms = dict(before_step=0.0, after_step=0.0)
        self.timed_calls = dict(before_step=0, after_step=0)
        self._snap = self._a = self._b = self._sums = None
        self._chunks, self._chunk, self._fill, self._pending = [], None, 0, 0
        self._events = []
        self._cuda = bool(self.params) and self.params[0].is_cuda
        if self.active:
            atexit.register(self._at_exit)

    # the timing of the record itself, read at flush only
    def _start(self):
        if not self._cuda:
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _end(self, start, kind):
        if start is None:
            return
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self._events.append((kind, start, e))

    def _read_events(self):
        if not self._events:
            return
        self._events[-1][2].synchronize()
        for kind, s, e in self._events:
            self.event_ms[kind] += s.elapsed_time(e)
            self.timed_calls[kind] += 1
        self._events = []

    def before_step(self):
        if not self.active:
            return
        with torch.no_grad():
            if self._snap is None:  # the work area of W_t, made once
                self._snap = [torch.empty(p.shape, dtype=torch.float32, device=p.device) for p in self.params]
            start = self._start()
            for s, p in zip(self._snap, self.params):
                s.copy_(p)
            self._end(start, "before_step")

    def _row(self):
        if self._chunk is None or self._fill == CHUNK_ROWS:
            self._chunk = torch.empty((CHUNK_ROWS, self.values_per_row), dtype=torch.float64,
                                      device=self.params[0].device)
            self._chunks.append(self._chunk)
            self._fill = 0
        row = self._chunk[self._fill]
        self._fill += 1
        self._pending += 1
        return row

    def after_step(self, step):
        if not self.active:
            return
        if self._snap is None:
            raise RuntimeError("cmp: MatrixRecorder.after_step without before_step")
        with torch.no_grad():
            start = self._start()
            if self._a is None:  # float64 work areas, made once and used for every matrix in turn
                size = max(p.numel() for p in self.params)
                self._a = torch.empty(size, dtype=torch.float64, device=self.params[0].device)
                self._b = torch.empty_like(self._a)
                self._sums = torch.empty((3, self.n), dtype=torch.float64, device=self.params[0].device)
            n2, dot, t2 = self._sums[0], self._sums[1], self._sums[2]
            for j, (s, p) in enumerate(zip(self._snap, self.params)):
                a = self._a[:s.numel()]
                b = self._b[:s.numel()]
                a.copy_(s.reshape(-1))
                b.copy_(p.detach().reshape(-1))
                n2[j] = torch.dot(a, a)
                dot[j] = torch.dot(a, b)
                b.addcmul_(a, dot[j] / n2[j], value=-1.0)  # T = W_{t+1} - (dot / |W_t|^2) W_t, in place
                t2[j] = torch.dot(b, b)
            norm = n2.sqrt()
            angle = torch.atan2(t2.sqrt(), dot / norm)
            # |W_t| = 0: the angle is not defined (pair w's attn.proj and mlp.proj at step 0); NaN, never a stop
            angle = torch.where(n2 > 0, angle, torch.full_like(angle, math.nan))
            row = self._row()
            row[0] = step
            row[1:1 + self.n].copy_(norm)
            row[1 + self.n:].copy_(angle)
            self._end(start, "after_step")

    def flush(self):
        """Append the rows kept so far to <out>/matrix_geometry.f64 and rewrite matrix_geometry.json."""
        if not self.active:
            return
        t = time.perf_counter()
        with torch.no_grad():
            with open(self.out / DATA_FILE, "ab") as f:
                if self._pending:
                    rows = torch.cat(self._chunks)[:self._pending].cpu()
                    f.write(rows.numpy().astype("<f8", copy=False).tobytes())
                    if self.first_step is None:
                        self.first_step = int(rows[0, 0])
                    self.last_step = int(rows[-1, 0])
                    self.rows += self._pending
                    self._chunks, self._chunk, self._fill, self._pending = [], None, 0, 0
            self._read_events()
        self.flushes += 1
        self.flush_seconds += time.perf_counter() - t
        self._write_meta()

    def meta(self):
        seconds = {k: v / 1000 for k, v in self.event_ms.items()}
        return dict(
            file=DATA_FILE, dtype="<f8 (little-endian float64)", values_per_row=self.values_per_row, rows=self.rows,
            layout=(f"one row per update t: [t, |W_t| of the {self.n} matrices in names order, phi_t of the {self.n} "
                    "matrices in names order]"),
            columns=["step"] + [f"norm {n}" for n in self.names] + [f"angle {n}" for n in self.names],
            names=self.names, shapes=self.shapes,
            units=dict(step="update index t from 0: W_t is the matrix before update t, W_{t+1} after it",
                       norm="Frobenius norm |W_t|, in the units of the weights", angle="rad"),
            nan=("an angle is NaN where |W_t| = 0, since the formula is not defined there (pair w: attn.proj and "
                 "mlp.proj at step 0, whose initial weights are 0); a NaN anywhere else is a real non-finite value"),
            formula=FORMULA, formula_source=FORMULA_SOURCE,
            record_seconds=dict(total=sum(seconds.values()) if self._cuda else None,
                                before_step=seconds["before_step"] if self._cuda else None,
                                after_step=seconds["after_step"] if self._cuda else None,
                                calls_timed=self.timed_calls,
                                how="CUDA events around before_step and after_step, read at flush" if self._cuda
                                else "not timed (not on CUDA)"),
            flushes=self.flushes, flush_seconds=self.flush_seconds,
            flush_note="flush runs while the training clock is stopped; its seconds are not in the training time",
            first_step=self.first_step, last_step=self.last_step, train_steps=self.train_steps,
            enabled=self.enabled, rank=self.rank, finished=self.finished, common_sha256=sha256_file(__file__))

    def _write_meta(self):
        path = self.out / META_FILE
        tmp = path.with_name(f".{path.name}.tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(self.meta(), indent=1, allow_nan=False) + "\n")
        os.replace(tmp, path)

    def finish(self):
        if not self.active:
            return
        self.finished = True
        self.flush()
        atexit.unregister(self._at_exit)

    def _at_exit(self):
        try:
            self.flush()
        except Exception as e:  # nothing may hide the run's own exit status
            print(f"cmp: matrix_geometry not flushed at exit: {type(e).__name__}: {e}", file=sys.stderr)


# ----------------------------------------------------------------------------- hparams.json (sec. 4.5)

def hparams_extra(cfg, hp, hp_src, init_sha, res, mrec, model):
    """What the copies add to hparams.json and the tuned_hparams line, under one key. params, every parameter's name,
    shape and dtype in model.named_parameters() order, lets the analysis name the entries of the probe's saves (which
    hold no names)."""
    return dict(pair=cfg.pair, method=cfg.method, setting=cfg.setting, seed=cfg.seed, variables=dict(cfg.variables),
                config=cfg._asdict(), resolved=hp._asdict(), resolve_source=hp_src, init_sha256=init_sha,
                files=code_files(), reserved=res,
                record_matrix=dict(enabled=mrec.enabled, active=mrec.active, file=DATA_FILE, meta=META_FILE,
                                   names=list(mrec.names)),
                params=[[n, list(p.shape), str(p.dtype)] for n, p in model.named_parameters()])
