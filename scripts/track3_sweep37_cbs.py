"""exp03 stream M: the in-training estimates of the MuonH copy scripts/track3_sweep37_tuned.py (spec 11-1 sec. 6).

The copy calls Hooks at fixed places of its loop. At the points the MUONH_* variables choose, they run 13-2's probe of
8,192 sequences (track3_cbs_probe), 13-2's record of the training's own microbatches with 13-1's Newton-Schulz input
record inside it, or the Newton-Schulz input record alone (track3_cbs_estimators). reserved() and guard_train_files()
keep the training's data loader off the shards reserved for the probe.

    MUONH_SETTING          the setting of scripts/track3_muonh_hparams.py: dang or rec37 (required)
    MUONH_PROBE            off (default), grid or steps: the probe
    MUONH_TRAIN_CBS        off (default), grid or steps: the record of the training's microbatches (with the NS record)
    MUONH_NS               off (default), grid or steps: the NS record alone; refused unless MUONH_TRAIN_CBS is off
    MUONH_CBS_STEPS        the steps of the modes set to steps: comma-separated, ascending, each in 1..K-1; required
                           when a mode is steps, refused otherwise
    MUONH_CBS_DETERMINISM  keep (default) or off_during_cbs: in deterministic mode, turn it off while the probe, the
                           record of the microbatches and the NS record compute, then restore it (warn_only included)

Points: grid takes the steps s in 1..K-1 whose batch crosses a multiple j of 65,536,000 tokens (m = j, block j - 1),
which are the eval steps without 0 and K; steps takes MUONH_CBS_STEPS (m = 1, 2, ... in order). The probe runs at the
start of step s, after the eval and the save and before the microbatches, when every p.grad is None; the other two
records run after the all_reduce and before opt.step(), since muon_update overwrites p.grad.

Records, in <SWEEP_OUT>: cbs_probe.jsonl, cbs_train.jsonl and cbs_ns.jsonl hold the estimates (they are written
nowhere else); cbs_events.jsonl holds the radius |W_l|_F of the 72 matrices, each point's status, block, deterministic
settings and seconds, and the training batch's SHA-256; cbs_summary.json is written at the end (or at exit). The log and
the console get the status, the point, the block and the seconds only.

Nothing here changes the training: p.grad, the parameters and the optimizer state are only read (the state through
opt.state.get, which adds no entry), no random numbers are drawn, and an exception during training is recorded, never
raised. A wrong setting stops with SystemExit before training. Imports: torch, the standard library, track3_cbs_probe,
track3_cbs_estimators and track3_sweep_common; the training code is not imported (the model, the optimizers, the shard
loader and the Newton-Schulz function are passed in).
"""
import atexit
import contextlib
import hashlib
import json
import os
import re
import socket
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist

import track3_cbs_estimators as E
import track3_cbs_probe as P
import track3_sweep_common as sweep

# Decided 2026-10-28 11:25 EDT: the last 8 shards in name order, 95-102 = fineweb_train_000096.bin .. 000103.bin. The
# blocks are counted from the first reserved shard, so this number and the shard count must never change in stream M.
RESERVED_SHARDS = 8
EXPECTED_TRAIN_SHARDS = 103  # decided 2026-10-28 12:10 EDT
EXPECTED_BLOCKS = 83  # 11 in each of the seven 100,000,000-token shards, 6 in the 55,324,043-token one (sec. 1.3)
TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"  # the training loader's pattern (#37 line 356)
N_MATRICES = 72  # 12 blocks x (attn.q, attn.k, attn.v, attn.proj, mlp.fc, mlp.proj)
MODES = ("off", "grid", "steps")
DETERMINISM = ("keep", "off_during_cbs")
KNOWN = ("MUONH_SETTING", "MUONH_PROBE", "MUONH_TRAIN_CBS", "MUONH_NS", "MUONH_CBS_STEPS", "MUONH_CBS_DETERMINISM")
PROBE_FILE, TRAIN_FILE, NS_FILE = P.PROBE_FILE, P.TRAIN_FILE, "cbs_ns"
EVENTS_FILE, SUMMARY_FILE = "cbs_events.jsonl", "cbs_summary.json"
TABLE_FILE = Path(__file__).resolve().with_name("track3_muonh_hparams.py")


# ----------------------------------------------------------------------------- settings (sec. 6.1)

class Config(NamedTuple):
    setting: str
    probe: str
    train_cbs: str
    ns: str
    cbs_steps: tuple
    determinism: str


def load_config(env=None):
    """The settings from the MUONH_* variables; SystemExit (before anything is built) if one is wrong. The SWEEP_*
    variables are track3_sweep_common's and are not read here."""
    env = os.environ if env is None else env
    unknown = sorted(k for k in env if k.startswith("MUONH_") and k not in KNOWN)
    if unknown:
        raise SystemExit(f"muonh: unknown variables {unknown} (known: {', '.join(KNOWN)})")
    setting = env.get("MUONH_SETTING")
    if not setting:
        raise SystemExit("muonh: MUONH_SETTING is required (a setting of scripts/track3_muonh_hparams.py)")
    modes = {}
    for var, key in (("MUONH_PROBE", "probe"), ("MUONH_TRAIN_CBS", "train_cbs"), ("MUONH_NS", "ns")):
        modes[key] = env.get(var, "off")
        if modes[key] not in MODES:
            raise SystemExit(f"muonh: {var} must be one of {', '.join(MODES)}, not {modes[key]!r}")
    if modes["train_cbs"] != "off" and modes["ns"] != "off":
        # record_train already makes the NS record at its points; both would record the same point twice
        raise SystemExit("muonh: MUONH_NS must be off when MUONH_TRAIN_CBS is not (its record holds the NS record)")
    text = env.get("MUONH_CBS_STEPS")
    if "steps" in modes.values():
        if text is None:
            raise SystemExit("muonh: MUONH_CBS_STEPS is required when a mode is steps")
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", text):
            raise SystemExit(f"muonh: MUONH_CBS_STEPS must be comma-separated positive integers, not {text!r}")
        steps = [int(x) for x in text.split(",")]
        if len(set(steps)) != len(steps):
            raise SystemExit(f"muonh: MUONH_CBS_STEPS has duplicates: {text}")
        if steps != sorted(steps):
            raise SystemExit(f"muonh: MUONH_CBS_STEPS is not ascending: {text}")
        steps = tuple(steps)
    elif text is not None:
        raise SystemExit("muonh: MUONH_CBS_STEPS is given but no mode is steps")
    else:
        steps = ()
    det = env.get("MUONH_CBS_DETERMINISM", "keep")
    if det not in DETERMINISM:
        raise SystemExit(f"muonh: MUONH_CBS_DETERMINISM must be one of {', '.join(DETERMINISM)}, not {det!r}")
    return Config(setting, modes["probe"], modes["train_cbs"], modes["ns"], steps, det)


def code_files():
    return dict(cbs_file=str(Path(__file__).resolve()), cbs_sha256=sweep.sha256_file(__file__),
                table_file=str(TABLE_FILE), table_sha256=sweep.sha256_file(TABLE_FILE))


def config_line(ccfg):
    """One log line: the settings, this file's and the table's SHA-256 and the number of reserved shards."""
    return "muonh_config: " + json.dumps(dict(config=ccfg._asdict(), **code_files(), reserved_shards=RESERVED_SHARDS,
                                              expected_train_shards=EXPECTED_TRAIN_SHARDS), sort_keys=True)


# ----------------------------------------------------------------------------- the reserved shards (sec. 6.2)

_reserved = None  # [(index in name order, path)] of the reserved shards, set by reserved()


def reserved(plan, *, seqs=P.PROBE_SEQS, seq_len=E.SEQ, expected_blocks=EXPECTED_BLOCKS):
    """The reserved shards and the probe's blocks, after checking that exactly EXPECTED_TRAIN_SHARDS train shards are
    there (in the training loader's order), that the training's shard plan stays below the first reserved shard and
    that the blocks number expected_blocks; SystemExit otherwise. From now on guard_train_files refuses these shards.
    seqs and seq_len (the block size) are changed by the tests only."""
    global _reserved
    if plan.get("pattern") != TRAIN_PATTERN:
        raise SystemExit(f"muonh: the shard plan is of {plan.get('pattern')!r}, not {TRAIN_PATTERN!r}")
    files = sorted(Path.cwd().glob(TRAIN_PATTERN))
    if len(files) != EXPECTED_TRAIN_SHARDS:
        raise SystemExit(f"muonh: {len(files)} shards match {TRAIN_PATTERN}, {EXPECTED_TRAIN_SHARDS} expected (the "
                         "reserved shards and the blocks would move)")
    try:
        shards = P.reserved_shards(files, n=RESERVED_SHARDS)
        P.check_no_overlap(plan["shards_used"], shards[0][0])
        blocks = P.probe_blocks(shards, seqs=seqs, seq_len=seq_len)
        tokens = [P.header_tokens(path) for _, path in shards]
    except ValueError as e:
        raise SystemExit(f"muonh: {e}")
    if len(blocks) != expected_blocks:
        raise SystemExit(f"muonh: the reserved shards give {len(blocks)} blocks, {expected_blocks} expected (their "
                         f"headers say {tokens} tokens)")
    _reserved = shards
    return dict(shards=[dict(index=i, file=str(path), tokens=n) for (i, path), n in zip(shards, tokens)],
                first_index=shards[0][0], blocks=blocks, seqs=seqs, seq_len=seq_len)


def guard_train_files(files):
    """files one at a time, for the training copy's data loader: before a reserved shard is handed out,
    assert_not_reserved raises, so the loader fails when it would actually open one. RuntimeError if reserved() has
    not been called."""
    if _reserved is None:
        raise RuntimeError("muonh: guard_train_files is used before reserved(); the reserved shards are not known")
    for path in files:
        P.assert_not_reserved(path, _reserved)
        yield path


# ----------------------------------------------------------------------------- the points (sec. 6.3)

def lr_mult(step, train_steps, cooldown_frac):
    """The eta of set_hparams (#37 lines 341-348) for a group with this cooldown_frac: the same operations in the same
    order, so initial_lr * eta equals the group's lr after set_hparams(step)."""
    progress = step / train_steps
    if progress < 1 - cooldown_frac:
        return 1.0
    return (1 - progress) / cooldown_frac


def grid_points(B, K, interval=P.EVAL_INTERVAL_TOKENS):
    """{s: j} for the steps s in 1..K-1 whose batch ((s - 1) B, s B] holds the multiple j of interval."""
    out = {}
    for s in range(1, K):
        j = P.estimate_due((s - 1) * B, s * B, interval)
        if j is not None:
            out[s] = j
    return out


def plan_points(ccfg, B, K, eval_steps):
    """{"probe" | "train" | "ns": {step: m}} for the modes that are not off; SystemExit if a step of MUONH_CBS_STEPS is
    outside 1..K-1 or the grid is not the eval steps without 0 and K."""
    modes = dict(probe=ccfg.probe, train=ccfg.train_cbs, ns=ccfg.ns)
    grid = None
    if "grid" in modes.values():
        try:
            grid = grid_points(B, K)
        except ValueError as e:
            raise SystemExit(f"muonh: {e}")
        want = sorted(set(eval_steps) - {0, K})
        if sorted(grid) != want:
            raise SystemExit(f"muonh: the grid has {len(grid)} points, not the {len(want)} eval steps without 0 and K "
                             f"(the grid needs SWEEP_EVAL_TOKENS = {P.EVAL_INTERVAL_TOKENS})")
    if "steps" in modes.values():
        bad = [s for s in ccfg.cbs_steps if not 1 <= s <= K - 1]
        if bad:
            raise SystemExit(f"muonh: MUONH_CBS_STEPS {bad} are not in 1..{K - 1}")
    out = {}
    for kind, mode in modes.items():
        if mode == "grid":
            out[kind] = dict(grid)
        elif mode == "steps":
            out[kind] = {s: m for m, s in enumerate(ccfg.cbs_steps, 1)}
    return out


def det_state():
    return dict(enabled=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


@contextlib.contextmanager
def cbs_determinism(mode, row):
    """MUONH_CBS_DETERMINISM around one estimate. off_during_cbs in deterministic mode: off inside, restored after
    (warn_only included), also on an exception. Otherwise nothing changes. row["determinism"] gets the settings
    before, during and after."""
    before = det_state()
    switch = mode == "off_during_cbs" and before["enabled"]
    if switch:
        torch.use_deterministic_algorithms(False)
    row["determinism"] = dict(mode=mode, before=before, during=det_state())
    try:
        yield
    finally:
        if switch:
            torch.use_deterministic_algorithms(True, warn_only=before["warn_only"])
        row["determinism"]["after"] = det_state()


def _rank_world():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _error(e):
    return f"{type(e).__name__}: {e}"


def _median(values):
    return statistics.median(values) if values else None


# ----------------------------------------------------------------------------- the hooks (sec. 6.4)

class Hooks:
    """Built once after the optimizers and the Recorder (SystemExit on a wrong setting, before training); then, per
    step s: before_step(s) at the start, begin_microbatches(s, ...) before the microbatch loop, after_microbatch(i)
    after each backward, before_opt_step(s) after the all_reduce; finish() after the loop. Rank 0 writes; the
    estimates need world size 1. seq_len, probe_seqs, probe_mb_seq and train_mb_seq are changed by the tests only."""

    def __init__(self, ccfg, model, optimizers, batch_size, train_steps, eval_steps, plan, res, *, out, print0,
                 load_shard, ns_fn, seq_len=E.SEQ, probe_seqs=P.PROBE_SEQS, probe_mb_seq=P.PROBE_MB_SEQ,
                 train_mb_seq=E.MBS):
        self.ccfg, self.model, self.B, self.K = ccfg, model, batch_size, train_steps
        self.plan, self.res, self.print0, self.load_shard, self.ns_fn = plan, res, print0, load_shard, ns_fn
        self.seq_len, self.probe_seqs = seq_len, probe_seqs
        self.probe_mb_seq, self.train_mb_seq = probe_mb_seq, train_mb_seq
        self.rank, world = _rank_world()
        if any(m != "off" for m in (ccfg.probe, ccfg.train_cbs, ccfg.ns)) and world != 1:
            raise SystemExit(f"muonh: the estimates need world size 1, not {world}")
        named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        if len(named) != N_MATRICES:
            raise SystemExit(f"muonh: the model has {len(named)} matrices in its blocks, {N_MATRICES} expected")
        muonh = [o for o in optimizers if type(o).__name__ == "MuonH"]
        if len(muonh) != 1 or len(muonh[0].param_groups) != 1:
            raise SystemExit("muonh: one MuonH optimizer with one param group expected")
        self.opt, group = muonh[0], muonh[0].param_groups[0]
        if len(group["params"]) != N_MATRICES or set(group["params"]) != {p for _, p in named}:
            raise SystemExit("muonh: MuonH's params are not the 72 matrices of the blocks")
        self.names, self.params = [n for n, _ in named], [p for _, p in named]
        self.mu, self.cooldown_frac = group["mu"], group["cooldown_frac"]
        self.points = plan_points(ccfg, batch_size, train_steps, eval_steps)
        if ccfg.probe != "off":
            if (res["seqs"], res["seq_len"]) != (probe_seqs, seq_len):
                raise SystemExit(f"muonh: the blocks are of {res['seqs']} x {res['seq_len']} tokens, the probe reads "
                                 f"{probe_seqs} x {seq_len}")
            top = max(self.points["probe"].values(), default=0)
            if top > len(res["blocks"]):
                raise SystemExit(f"muonh: the probe's last point needs block {top - 1}, there are {len(res['blocks'])}")
        self.tracker_probe = E.Alg1Tracker(P.PROBE_KEYS)
        self.tracker_train = E.Alg1Tracker(P.PROBE_KEYS)
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        self.done = {PROBE_FILE: [], TRAIN_FILE: [], NS_FILE: []}  # per point: status, total seconds, first_call
        self.errors = []
        self.w_first = self.w_last = None
        self.finished = False
        self.start_time = sweep.now_text()
        if self.rank != 0:
            return
        self.out = Path(out)
        self.events = open(self.out / EVENTS_FILE, "x")
        self.recorders = {}
        for name, mode in ((PROBE_FILE, ccfg.probe), (TRAIN_FILE, ccfg.train_cbs), (NS_FILE, ccfg.ns)):
            if mode != "off":
                self.recorders[name] = P.ProbeRecorder(self.out, name)
        atexit.register(self._at_exit)
        self.w_first = self.w_last = self._norms()
        self._event(dict(kind="radius", step=0, when="before step 0", names=self.names,
                         shapes=[list(p.shape) for p in self.params], w_frob=self.w_first))
        counts = ", ".join(f"{kind} {len(self.points.get(kind, {}))}" for kind in ("probe", "train", "ns"))
        self._say(f"points: {counts}; reserved shards {res['first_index']}..{res['shards'][-1]['index']}, "
                  f"{len(res['blocks'])} blocks")

    # ------------------------------------------------------------------ small parts

    def lr_mult(self, step):
        return lr_mult(step, self.K, self.cooldown_frac)

    def _norms(self):
        """|W_l|_F of the 72 matrices in float64 (read only)."""
        with torch.no_grad():
            return torch.stack([p.detach().to(torch.float64).norm() for p in self.params]).tolist()

    def _norms_safe(self, row):
        try:
            row["w_frob"] = self.w_last = self._norms()
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row["w_frob"], row["w_frob_error"] = None, _error(e)

    def _event(self, row):
        try:
            self.events.write(json.dumps(row) + "\n")
            self.events.flush()
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"{row.get('kind')} step {row.get('step')}: cbs_events not written: {_error(e)}")

    def _say(self, text):
        """Status, point, block and seconds only: the estimates never go to the log or the console."""
        try:
            self.print0(f"muonh_cbs: {text}", console=True)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"print: {_error(e)}")

    def _done(self, name, row):
        sec = row.get("seconds")
        total = sec.get("total") if isinstance(sec, dict) else None
        self.done[name].append(dict(step=row.get("step"), status=row.get("status"), seconds=total,
                                    first_call=row.get("first_call")))

    def _write(self, name, row):
        try:
            self.recorders[name].write(row)
        except Exception as e:  # noqa: BLE001
            row["write_error"] = _error(e)
        return row

    def _ns_sources(self):
        """(p.grad, momentum) of each matrix before opt.step(). The state is read with opt.state.get: opt.state is a
        defaultdict, so opt.state[p] would add an empty entry. Before the first step MuonH has no momentum yet and
        starts from zeros, as MuonH.step does."""
        out = []
        for p in self.params:
            state = self.opt.state.get(p)
            momentum = state.get("momentum") if state else None
            out.append((p.grad, momentum if momentum is not None else torch.zeros_like(p)))
        return out

    # ------------------------------------------------------------------ the hooks

    def before_step(self, step):
        """The probe of point m, at the start of step s (every p.grad None)."""
        if self.rank != 0 or step not in self.points.get("probe", {}):
            return
        t0 = time.perf_counter()
        m = self.points["probe"][step]
        row = dict(kind="probe_step", step=step, m=m, block=m - 1)
        try:
            data = P.probe_data(self.load_shard, self.res["blocks"], m, seqs=self.probe_seqs, seq_len=self.seq_len)
            with cbs_determinism(self.ccfg.determinism, row):
                out = self.recorders[PROBE_FILE].record_probe(
                    self.model, self.params, self.names, self.tracker_probe, data, step=step, tokens=step * self.B,
                    m=m, lr_mult=self.lr_mult(step), weights=self.params, beta=self.mu, K=step + 1,
                    mb_seq=self.probe_mb_seq, k=1)
            self._done(PROBE_FILE, out)
            row.update(status=out["status"], first_call=out.get("first_call"))
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row.update(status="error", error=_error(e))
        self._norms_safe(row)
        row["seconds"] = time.perf_counter() - t0
        self._event(row)
        self._say(f"probe step {step} m {m} block {m - 1} {row['status']} {row['seconds']:.3f}s")

    def begin_microbatches(self, step, n_mb, inputs, targets):
        """At a point of the record of the training's microbatches: the collector, and the training batch's SHA-256
        (inputs and the last target, the B + 1 tokens of buf, as uint16 little-endian bytes: read_block's rule) with
        the loader's position."""
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        if self.rank != 0 or step not in self.points.get("train", {}):
            return
        t0 = time.perf_counter()
        row = dict(kind="train_batch", step=step, m=self.points["train"][step])
        try:
            self.collector = P.collector_v2(self.params, n_mb, k=1, mb_seq=self.train_mb_seq, names=self.names)
        except Exception as e:  # noqa: BLE001 - the point is recorded as invalid in before_opt_step
            self.collector_error = f"collector: {_error(e)}"
            row["collector_error"] = self.collector_error
        try:
            buf = torch.cat([inputs.detach().reshape(-1).to(torch.int64),
                             targets.detach().reshape(-1)[-1:].to(torch.int64)])
            raw = buf.cpu().numpy().astype("<u2").tobytes()
            row.update(sha256=hashlib.sha256(raw).hexdigest(), tokens=buf.numel(),
                       data_position=sweep.data_position(self.plan, step))
        except Exception as e:  # noqa: BLE001
            row["error"] = _error(e)
        row["seconds"] = time.perf_counter() - t0
        self._event(row)

    def after_microbatch(self, i):
        """At a point: synchronize first, so the rest of the backward is not counted in the collector's seconds (the
        synchronization's seconds go to the point's cbs_events row), then the collector."""
        c = self.collector
        if c is None:
            return
        t0 = time.perf_counter()
        try:
            if self.params[0].is_cuda:
                torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"synchronize, microbatch {i}: {_error(e)}")
        self.sync_seconds += time.perf_counter() - t0
        c.after_microbatch(i)

    def before_opt_step(self, step):
        """After the all_reduce, before opt.step(): the record of the training's microbatches (record_train, with the NS
        record) or the NS record alone."""
        kind = next((k for k in ("train", "ns") if step in self.points.get(k, {})), None)
        if self.rank != 0 or kind is None:
            self.collector = None
            return
        t0 = time.perf_counter()
        m = self.points[kind][step]
        row = dict(kind="train_step", step=step, m=m, record=TRAIN_FILE if kind == "train" else NS_FILE)
        try:
            sources = self._ns_sources()
            lr = self.lr_mult(step)
            with cbs_determinism(self.ccfg.determinism, row):
                if kind == "train":
                    out = self._record_train(step, lr, sources)
                else:
                    out = self._record_ns(step, lr, sources)
            row["status"] = out["status"]
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row.update(status="error", error=_error(e))
        finally:
            self.collector = None
        row["sync_seconds"] = self.sync_seconds
        self._norms_safe(row)
        row["seconds"] = time.perf_counter() - t0
        self._event(row)
        self._say(f"{row['record']} step {step} m {m} {row['status']} {row['seconds']:.3f}s")

    def _record_train(self, step, lr, sources):
        if self.collector is not None:
            out = self.recorders[TRAIN_FILE].record_train(
                self.collector, self.tracker_train, step=step, tokens=step * self.B, lr_mult=lr, weights=self.params,
                beta=self.mu, K=step + 1, ns_sources=sources, ns_fn=self.ns_fn)
        else:  # collector_v2 itself failed
            reason = self.collector_error or "collector: not built"
            out = dict(kind="cbs_train", step=step, tokens=step * self.B, lr_mult=lr, beta=self.mu, K=step + 1,
                       status="invalid", reason=reason,
                       alg1=self.tracker_train.update(None, lr, invalid=reason), seconds=dict(total=0.0))
            self._write(TRAIN_FILE, out)
        self._done(TRAIN_FILE, out)
        return out

    def _record_ns(self, step, lr, sources):
        """One line of cbs_ns.jsonl: 13-1's ns_stats_all of the 72 matrices."""
        t_start = time.perf_counter()
        timer = E.Timer()
        row = dict(kind="cbs_ns", step=step, tokens=step * self.B, lr_mult=lr, beta=self.mu, K=step + 1)
        try:
            ns = E.ns_stats_all(sources, self.mu, self.ns_fn, timer)
            row.update(status="ok", reason=None, ns=[dict(name=n, **x) for n, x in zip(self.names, ns)])
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row.update(status="invalid", reason=f"ns: {_error(e)}")
        row["seconds"] = dict(ns=timer.seconds.get("ns", 0.0), total=time.perf_counter() - t_start)
        self._write(NS_FILE, row)
        self._done(NS_FILE, row)
        return row

    # ------------------------------------------------------------------ the end

    def summary(self, finished):
        probe = self.done[PROBE_FILE]
        rel = None
        if self.w_first is not None and self.w_last is not None:
            rel = max(abs(b - a) / a for a, b in zip(self.w_first, self.w_last))
        return dict(
            finished=finished, config=self.ccfg._asdict(), **code_files(), batch_tokens=self.B, train_steps=self.K,
            reserved=dict(shards=self.res["shards"], first_index=self.res["first_index"],
                          n_blocks=len(self.res["blocks"]), seqs=self.res["seqs"], seq_len=self.res["seq_len"]),
            points={kind: [[s, m] for s, m in sorted(pts.items())] for kind, pts in self.points.items()},
            counts={name: dict(Counter(r["status"] for r in rows)) for name, rows in self.done.items()},
            probe_seconds_median=_median([r["seconds"] for r in probe if r["first_call"] is False]),
            probe_seconds_first=probe[0]["seconds"] if probe else None,
            train_seconds_median=_median([r["seconds"] for r in self.done[TRAIN_FILE] if r["seconds"] is not None]),
            ns_seconds_median=_median([r["seconds"] for r in self.done[NS_FILE] if r["seconds"] is not None]),
            w_frob_rel_diff_max=rel, errors=self.errors, torch=torch.__version__, hostname=socket.gethostname(),
            start_time=self.start_time, end_time=sweep.now_text())

    def _write_summary(self, finished):
        for f in [self.events] + [r.file for r in self.recorders.values()]:
            f.close()
        with open(self.out / SUMMARY_FILE, "w") as f:
            f.write(json.dumps(self.summary(finished), indent=1) + "\n")

    def finish(self):
        if self.rank != 0 or self.finished:
            return
        self._write_summary(True)
        self.finished = True
        atexit.unregister(self._at_exit)
        self.print0(f"muonh_cbs: wrote {self.out}", console=True, log=False)

    def _at_exit(self):
        if self.finished:
            return
        try:
            self._write_summary(False)
        except Exception as e:  # nothing may hide the run's own exit status
            print(f"muonh_cbs: {SUMMARY_FILE} not written at exit: {_error(e)}", file=sys.stderr)
