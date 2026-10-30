"""exp03 stream K: the in-training records of the KL-SOAP-H copy scripts/track3_sweep19_tuned.py (spec 12-1 sec. 6).

The copy calls Hooks at fixed places of its loop. At the points the KLSOAPH_* variables choose, they run 13-2's probe
of 8,192 sequences (track3_cbs_probe) or 13-1's record of the training's own microbatches (track3_cbs_estimators), both
with 13-1's KL-SOAP-H estimates (KLSums, klsoap_estimates); at those points and at the save steps below K, UNORM keeps
the p_norm and u_norm that the copy's scale_invariant_update_ computes, and the composite of stream K decision 8
(track3_klsoap_composite) is made from them. At SWEEP_SAVE_STEPS, save() writes the smallest set (stream K decision 5),
the whole state (track3_sweep_common's Recorder.save) or both. reserved() and guard_train_files() keep the training's
data loader off the shards reserved for the probe.

    KLSOAPH_SETTING          the setting of scripts/track3_klsoap_hparams.py: dang, dang_interp or rec19 (required)
    KLSOAPH_PROBE            off (default), grid or steps: the probe
    KLSOAPH_TRAIN_CBS        off (default), grid or steps: the record of the training's microbatches
    KLSOAPH_CBS_STEPS        the steps of the modes set to steps: comma-separated, ascending, each in 1..K-1; required
                             when a mode is steps, refused otherwise
    KLSOAPH_CBS_DETERMINISM  keep (default) or off_during_cbs: in deterministic mode, turn it off while the probe and
                             the record of the microbatches compute, then restore it (warn_only included)
    KLSOAPH_SAVE             min (default), full or both: what each step of SWEEP_SAVE_STEPS writes; refused without
                             SWEEP_SAVE_STEPS

Points: grid takes the steps s in 1..K-1 whose batch crosses a multiple j of 65,536,000 tokens (m = j, block j - 1),
which are the eval steps without 0 and K; steps takes KLSOAPH_CBS_STEPS (m = 1, 2, ... in order). The probe runs at the
start of step s, after the eval and the save and before the microbatches, when every p.grad is None and the state is
that of s opt.step() calls; the record of the microbatches reads the state before the microbatch loop and estimates
after the all_reduce, before opt.step(). c_l is fixed only inside step s's opt.step(), so the composite is made after
it.

Records, in <SWEEP_OUT>: cbs_probe.jsonl, cbs_train.jsonl (the per-matrix values, the unweighted composite and the
radial terms), cbs_unorm.jsonl (p_norm, u_norm, c_l) and cbs_composite.jsonl (decision 8's composite, its variants,
descriptions and Algorithm 1) are closed (stream K decision 7, revisions R1 and R2) and are written nowhere else;
cbs_events.jsonl holds the radius |W_l|_F of the 72 matrices, each point's status, block, deterministic settings,
seconds and GPU memory, the training batch's SHA-256 and the smallest saves; cbs_summary.json is written at the end (or
at exit, or at SIGTERM with terminated "SIGTERM": spec 12-2 sec. 11). The log and the console get the status, the
point, the block and the seconds only. A composite point shows
only open_status (done, invalid or error) and no seconds in the log, the console and cbs_events.jsonl, and is counted
by open_status in cbs_summary.json (spec 12-1 revision 2 (a) and 8).

Nothing here changes the training: p.grad, the parameters and the optimizer state are only read (the state through
opt.state.get, which adds no entry), no random numbers are drawn, and an exception during training is recorded, never
raised; a wrong setting stops with SystemExit before training, and a save stops as Recorder.save does. Imports: torch,
the standard library, track3_cbs_probe, track3_cbs_estimators, track3_sweep_common and track3_klsoap_composite; the
training code is not imported (the model, the optimizers and the shard loader are passed in).
"""
import atexit
import contextlib
import hashlib
import json
import math
import os
import re
import signal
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
import track3_klsoap_composite as KC
import track3_sweep_common as sweep

# The values of stream M (stream K decision 4-1, rule 8 between the streams): the last 8 shards in name order, 95-102 =
# fineweb_train_000096.bin .. 000103.bin. The blocks are counted from the first reserved shard, so these three numbers
# never change in stream K.
RESERVED_SHARDS = 8
EXPECTED_TRAIN_SHARDS = 103
EXPECTED_BLOCKS = 83  # 11 in each of the seven 100,000,000-token shards, 6 in the 55,324,043-token one
TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"  # the training loader's pattern (#19 line 431)
N_MATRICES = 72  # 12 blocks x (attn.q, attn.k, attn.v, attn.proj, mlp.fc, mlp.proj)
N_KLSOAPH = 4  # #19 lines 396-399: qkv, mlp.fc, attn.proj, mlp.proj
MODES = ("off", "grid", "steps")
DETERMINISM = ("keep", "off_during_cbs")
SAVES = ("min", "full", "both")
KNOWN = ("KLSOAPH_SETTING", "KLSOAPH_PROBE", "KLSOAPH_TRAIN_CBS", "KLSOAPH_CBS_STEPS", "KLSOAPH_CBS_DETERMINISM",
         "KLSOAPH_SAVE")
PROBE_FILE, TRAIN_FILE, UNORM_FILE, COMPOSITE_FILE = "cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite"
EVENTS_FILE, SUMMARY_FILE = "cbs_events.jsonl", "cbs_summary.json"
TABLE_FILE = Path(__file__).resolve().with_name("track3_klsoap_hparams.py")
EMPTY_STATE = "optimizer state empty (first step)"


# ----------------------------------------------------------------------------- settings (sec. 6.1)

class Config(NamedTuple):
    setting: str
    probe: str
    train_cbs: str
    cbs_steps: tuple
    determinism: str
    save: str


def load_config(env=None):
    """The settings from the KLSOAPH_* variables; SystemExit (before anything is built) if one is wrong. The SWEEP_*
    variables are track3_sweep_common's; only whether SWEEP_SAVE_STEPS is given is read here."""
    env = os.environ if env is None else env
    unknown = sorted(k for k in env if k.startswith("KLSOAPH_") and k not in KNOWN)
    if unknown:
        raise SystemExit(f"klsoaph: unknown variables {unknown} (known: {', '.join(KNOWN)})")
    setting = env.get("KLSOAPH_SETTING")
    if not setting:
        raise SystemExit("klsoaph: KLSOAPH_SETTING is required (a setting of scripts/track3_klsoap_hparams.py)")
    modes = {}
    for var, key in (("KLSOAPH_PROBE", "probe"), ("KLSOAPH_TRAIN_CBS", "train_cbs")):
        modes[key] = env.get(var, "off")
        if modes[key] not in MODES:
            raise SystemExit(f"klsoaph: {var} must be one of {', '.join(MODES)}, not {modes[key]!r}")
    text = env.get("KLSOAPH_CBS_STEPS")
    if "steps" in modes.values():
        if text is None:
            raise SystemExit("klsoaph: KLSOAPH_CBS_STEPS is required when a mode is steps")
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", text):
            raise SystemExit(f"klsoaph: KLSOAPH_CBS_STEPS must be comma-separated positive integers, not {text!r}")
        steps = [int(x) for x in text.split(",")]
        if len(set(steps)) != len(steps):
            raise SystemExit(f"klsoaph: KLSOAPH_CBS_STEPS has duplicates: {text}")
        if steps != sorted(steps):
            raise SystemExit(f"klsoaph: KLSOAPH_CBS_STEPS is not ascending: {text}")
        steps = tuple(steps)
    elif text is not None:
        raise SystemExit("klsoaph: KLSOAPH_CBS_STEPS is given but no mode is steps")
    else:
        steps = ()
    det = env.get("KLSOAPH_CBS_DETERMINISM", "keep")
    if det not in DETERMINISM:
        raise SystemExit(f"klsoaph: KLSOAPH_CBS_DETERMINISM must be one of {', '.join(DETERMINISM)}, not {det!r}")
    save = env.get("KLSOAPH_SAVE")
    if save is None:
        save = "min"
    else:
        if save not in SAVES:
            raise SystemExit(f"klsoaph: KLSOAPH_SAVE must be one of {', '.join(SAVES)}, not {save!r}")
        if env.get("SWEEP_SAVE_STEPS") is None:
            raise SystemExit("klsoaph: KLSOAPH_SAVE is given but SWEEP_SAVE_STEPS is not (nothing would be saved)")
    return Config(setting, modes["probe"], modes["train_cbs"], steps, det, save)


def code_files():
    return dict(cbs_file=str(Path(__file__).resolve()), cbs_sha256=sweep.sha256_file(__file__),
                table_file=str(TABLE_FILE), table_sha256=sweep.sha256_file(TABLE_FILE),
                composite_file=str(Path(KC.__file__).resolve()), composite_sha256=sweep.sha256_file(KC.__file__))


def run_files():
    """code_files() with the copy that runs (sys.argv[0]) and track3_sweep_common, as Recorder records them. Hooks
    reads them once when it is built, and the smallest saves and cbs_summary.json carry those values, so that a file
    changed during the run does not change them (spec 12-1 revision 2 (d))."""
    common = sweep.code_files()
    return dict(copy_file=common["code_file"], copy_sha256=common["code_sha256"], common_file=common["common_file"],
                common_sha256=common["common_sha256"], **code_files())


def config_line(kcfg):
    """One log line: the settings, this file's, the table's and the composite's SHA-256 and the number of reserved
    shards."""
    return "klsoaph_config: " + json.dumps(dict(config=kcfg._asdict(), **code_files(), reserved_shards=RESERVED_SHARDS,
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
        raise SystemExit(f"klsoaph: the shard plan is of {plan.get('pattern')!r}, not {TRAIN_PATTERN!r}")
    files = sorted(Path.cwd().glob(TRAIN_PATTERN))
    if len(files) != EXPECTED_TRAIN_SHARDS:
        raise SystemExit(f"klsoaph: {len(files)} shards match {TRAIN_PATTERN}, {EXPECTED_TRAIN_SHARDS} expected (the "
                         "reserved shards and the blocks would move)")
    try:
        shards = P.reserved_shards(files, n=RESERVED_SHARDS)
        P.check_no_overlap(plan["shards_used"], shards[0][0])
        blocks = P.probe_blocks(shards, seqs=seqs, seq_len=seq_len)
        tokens = [P.header_tokens(path) for _, path in shards]
    except ValueError as e:
        raise SystemExit(f"klsoaph: {e}")
    if len(blocks) != expected_blocks:
        raise SystemExit(f"klsoaph: the reserved shards give {len(blocks)} blocks, {expected_blocks} expected (their "
                         f"headers say {tokens} tokens)")
    _reserved = shards
    return dict(shards=[dict(index=i, file=str(path), tokens=n) for (i, path), n in zip(shards, tokens)],
                first_index=shards[0][0], blocks=blocks, seqs=seqs, seq_len=seq_len)


def guard_train_files(files):
    """files one at a time, for the training copy's data loader: before a reserved shard is handed out,
    assert_not_reserved raises, so the loader fails when it would actually open one. RuntimeError if reserved() has
    not been called."""
    if _reserved is None:
        raise RuntimeError("klsoaph: guard_train_files is used before reserved(); the reserved shards are not known")
    for path in files:
        P.assert_not_reserved(path, _reserved)
        yield path


# ----------------------------------------------------------------------------- the points (sec. 6.3)

def lr_mult(step, train_steps, cooldown_frac):
    """The eta of set_hparams (#19 lines 414-424) for a group with this cooldown_frac: the same operations in the same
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


def plan_points(kcfg, B, K, eval_steps):
    """{"probe" | "train": {step: m}} for the modes that are not off; SystemExit if a step of KLSOAPH_CBS_STEPS is
    outside 1..K-1 or the grid is not the eval steps without 0 and K."""
    modes = dict(probe=kcfg.probe, train=kcfg.train_cbs)
    grid = None
    if "grid" in modes.values():
        try:
            grid = grid_points(B, K)
        except ValueError as e:
            raise SystemExit(f"klsoaph: {e}")
        want = sorted(set(eval_steps) - {0, K})
        if sorted(grid) != want:
            raise SystemExit(f"klsoaph: the grid has {len(grid)} points, not the {len(want)} eval steps without 0 and "
                             f"K (the grid needs SWEEP_EVAL_TOKENS = {P.EVAL_INTERVAL_TOKENS})")
    if "steps" in modes.values():
        bad = [s for s in kcfg.cbs_steps if not 1 <= s <= K - 1]
        if bad:
            raise SystemExit(f"klsoaph: KLSOAPH_CBS_STEPS {bad} are not in 1..{K - 1}")
    out = {}
    for kind, mode in modes.items():
        if mode == "grid":
            out[kind] = dict(grid)
        elif mode == "steps":
            out[kind] = {s: m for m, s in enumerate(kcfg.cbs_steps, 1)}
    return out


def unorm_points(points, save_steps, K):
    """The steps whose opt.step() gives c_l (sec. 6.6): the probe's and the microbatch record's points and the save
    steps below K (step K makes no update)."""
    return sorted(set(points.get("probe", {})) | set(points.get("train", {})) | {s for s in save_steps if s < K})


def det_state():
    return dict(enabled=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


@contextlib.contextmanager
def cbs_determinism(mode, row):
    """KLSOAPH_CBS_DETERMINISM around one estimate. off_during_cbs in deterministic mode: off inside, restored after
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


def _gpu_memory():
    """torch.cuda.memory_allocated() and max_memory_allocated() (never reset), or None without CUDA."""
    if not torch.cuda.is_available():
        return None
    return dict(allocated=torch.cuda.memory_allocated(), max_allocated=torch.cuda.max_memory_allocated())


def open_status(status):
    """A composite point's status in the log, the console, cbs_events.jsonl and cbs_summary.json's counts (spec 12-1
    revision 2 (a)): ok and no_estimate both become done, since at an LR multiplier of 0.1 or more no_estimate means
    that the main signal term sum c_l^2 (sig - num/B) is <= 0 (decision 70's "no bound"). invalid and error stay.
    cbs_composite.jsonl keeps the detailed status."""
    return "done" if status in ("ok", "no_estimate") else status


class _Jsonl:
    """One JSON object per line; created exclusively, so a record is never overwritten."""

    def __init__(self, path):
        self.path = Path(path)
        self.file = open(self.path, "x")

    def write(self, row):
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


# ----------------------------------------------------------------------------- u_norm (sec. 6.6)

class UNorm:
    """The p_norm and u_norm of scale_invariant_update_ in one armed step (stream K decision 8, revision 3: the update's
    own norm, not one computed again from the state after opt.step(), whose refresh moves exp_avg to the new basis).
    The copy calls add() from scale_invariant_update_ for every matrix of every step; unarmed it only reads one
    attribute. Armed, it keeps references to the two 0-dim tensors (no .item(), no copy, no synchronization: they are
    new tensors of that call, never written later); collect() turns them into float64 numbers after opt.step()."""

    def __init__(self):
        self.armed = False
        self.step = None
        self._index, self._names, self._got, self._problems = {}, [], [], []

    def add(self, param, p_norm, u_norm):
        if not self.armed:
            return
        try:
            l = self._index.get(id(param))
            if l is None:
                self._problems.append(f"a parameter of shape {tuple(param.shape)} is not one of the matrices")
            elif self._got[l] is not None:
                self._problems.append(f"{self._names[l]} recorded twice")
            else:
                self._got[l] = (p_norm, u_norm)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            self._problems.append(f"add: {_error(e)}")

    def arm(self, step, params, names):
        self._index = {id(p): l for l, p in enumerate(params)}
        self._names = list(names)
        self._got = [None] * len(params)
        self._problems = []
        self.step = step
        self.armed = True

    def collect(self):
        """([(name, p_norm, u_norm)] as floats in the order of arm's params, [problems]); disarms."""
        self.armed = False
        problems = list(self._problems)
        missing = [n for n, x in zip(self._names, self._got) if x is None]
        if missing:
            problems.append(f"{len(missing)} of {len(self._names)} matrices not recorded (the first {missing[0]})")
        got = [(n, float(x[0].to(torch.float64)), float(x[1].to(torch.float64)))
               for n, x in zip(self._names, self._got) if x is not None]
        self._got = []
        return got, problems


UNORM = UNorm()


# ----------------------------------------------------------------------------- the hooks (sec. 6.4)

class Hooks:
    """Built once after the optimizers, the Recorder and hparams.json (SystemExit on a wrong setting, before training);
    then, per step s: save(s, rec) at a save step, before_step(s) at the start, begin_microbatches(s, ...) before the
    microbatch loop, after_microbatch(i) after each backward, before_opt_step(s) after the all_reduce, after_opt_step(s)
    after the optimizers' step; finish() after the loop. Rank 0 writes; the estimates and u_norm need world size 1.
    seq_len, probe_seqs, probe_mb_seq and train_mb_seq are changed by the tests only."""

    def __init__(self, kcfg, model, optimizers, batch_size, train_steps, eval_steps, save_steps, plan, res, *, out,
                 save_dir, print0, load_shard, seq_len=E.SEQ, probe_seqs=P.PROBE_SEQS, probe_mb_seq=P.PROBE_MB_SEQ,
                 train_mb_seq=E.MBS):
        self.kcfg, self.model, self.B, self.K = kcfg, model, batch_size, train_steps
        self.plan, self.res, self.print0, self.load_shard = plan, res, print0, load_shard
        self.save_dir = None if save_dir is None else Path(save_dir)
        self.seq_len, self.probe_seqs = seq_len, probe_seqs
        self.probe_mb_seq, self.train_mb_seq = probe_mb_seq, train_mb_seq
        self.rank, world = _rank_world()
        self.points = plan_points(kcfg, batch_size, train_steps, eval_steps)
        self.save_steps = sorted(save_steps)
        self.unorm_points = unorm_points(self.points, save_steps, train_steps)
        self._unorm_set = set(self.unorm_points)
        if (kcfg.probe != "off" or kcfg.train_cbs != "off" or self.unorm_points) and world != 1:
            raise SystemExit(f"klsoaph: the estimates and u_norm need world size 1, not {world}")
        named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        if len(named) != N_MATRICES:
            raise SystemExit(f"klsoaph: the model has {len(named)} matrices in its blocks, {N_MATRICES} expected")
        kl = [o for o in optimizers if type(o).__name__ == "KLSOAPH"]
        if len(kl) != N_KLSOAPH or any(len(o.param_groups) != 1 for o in kl):
            raise SystemExit(f"klsoaph: {N_KLSOAPH} KLSOAPH optimizers with one param group each expected")
        self.where = {}  # parameter -> (its KLSOAPH, its group)
        for o in kl:
            for p in o.param_groups[0]["params"]:
                self.where[p] = (o, o.param_groups[0])
        if (sum(len(o.param_groups[0]["params"]) for o in kl) != N_MATRICES
                or set(self.where) != {p for _, p in named}):
            raise SystemExit("klsoaph: the KLSOAPH optimizers' params are not the 72 matrices of the blocks")
        self.names, self.params = [n for n, _ in named], [p for _, p in named]
        cooldowns = {self.where[p][1]["cooldown_frac"] for p in self.params}
        if len(cooldowns) != 1:
            raise SystemExit(f"klsoaph: the KLSOAPH groups have different cooldown_frac {sorted(cooldowns)}")
        self.cooldown_frac = cooldowns.pop()
        if kcfg.probe != "off":
            if (res["seqs"], res["seq_len"]) != (probe_seqs, seq_len):
                raise SystemExit(f"klsoaph: the blocks are of {res['seqs']} x {res['seq_len']} tokens, the probe reads "
                                 f"{probe_seqs} x {seq_len}")
            top = max(self.points["probe"].values(), default=0)
            if top > len(res["blocks"]):
                raise SystemExit(f"klsoaph: the probe's last point needs block {top - 1}, there are "
                                 f"{len(res['blocks'])}")
        if kcfg.train_cbs != "off":
            per = seq_len * train_mb_seq
            if batch_size % per or batch_size // per < 2:
                # 13-1's GroupCollector raises outside its try below 2 groups (track3_cbs_estimators.py lines 248-251)
                raise SystemExit(f"klsoaph: the record of the microbatches needs at least 2 microbatches of {per} "
                                 f"tokens, the batch has {batch_size} tokens")
        self.tracker = dict(probe=E.Alg1Tracker(E.KLSOAP_KEYS), train=E.Alg1Tracker(E.KLSOAP_KEYS))
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        self.pending = {}  # source -> the estimate of this step's point, for the composite after opt.step()
        self.pending_train_row = None
        self.done = {name: [] for name in (PROBE_FILE, TRAIN_FILE, UNORM_FILE, COMPOSITE_FILE)}
        self.saves, self.errors = [], []
        self.gpu_max = None
        self.w_first = self.w_last = None
        self.hparams_used = self.code = None
        self._seen = set()  # the probe's microbatch shapes run in this process (the first compiles again)
        self.finished = self.terminated = False
        self.start_time = sweep.now_text()
        if self.rank != 0:
            return
        self.code = run_files()
        self.out = Path(out)
        used = self.out / "hparams.json"
        if used.exists():  # the copy writes it before the hooks; the smallest saves take the table's row from it
            self.hparams_used = json.loads(used.read_text())
        self.events = _Jsonl(self.out / EVENTS_FILE)
        self.files = {}
        for name, on in ((PROBE_FILE, kcfg.probe != "off"), (TRAIN_FILE, kcfg.train_cbs != "off"),
                         (UNORM_FILE, bool(self.unorm_points)),
                         (COMPOSITE_FILE, kcfg.probe != "off" or kcfg.train_cbs != "off")):
            if on:
                self.files[name] = _Jsonl(self.out / f"{name}.jsonl")
        atexit.register(self._at_exit)
        self._install_sigterm()
        self.w_first = self.w_last = self._norms()
        self._event(dict(kind="radius", step=0, when="before step 0", names=self.names,
                         shapes=[list(p.shape) for p in self.params], w_frob=self.w_first))
        counts = ", ".join(f"{kind} {len(self.points.get(kind, {}))}" for kind in ("probe", "train"))
        self._say(f"points: {counts}, unorm {len(self.unorm_points)}; reserved shards {res['first_index']}.."
                  f"{res['shards'][-1]['index']}, {len(res['blocks'])} blocks")

    # ------------------------------------------------------------------ small parts

    def lr_mult(self, step):
        return lr_mult(step, self.K, self.cooldown_frac)

    def _state_copies(self):
        """klsoap_state_copy of each matrix, read with opt.state.get: opt.state is a defaultdict, so opt.state[p] would
        add an empty entry. None while a state is empty (step 0)."""
        out = []
        for p in self.params:
            opt, group = self.where[p]
            out.append(E.klsoap_state_copy(opt.state.get(p, {}), group))
        return out

    def _norms(self):
        """|W_l|_F of the 72 matrices in float64 (read only)."""
        with torch.no_grad():
            return torch.stack([p.detach().to(torch.float64).norm() for p in self.params]).tolist()

    def _norms_safe(self, row):
        try:
            row["w_frob"] = self.w_last = self._norms()
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row["w_frob"], row["w_frob_error"] = None, _error(e)

    def _gpu(self, row, key, after=False):
        """row[key] = _gpu_memory() (after: also kept for the maximum); an exception is recorded, never raised."""
        try:
            mem = _gpu_memory()
            if after and mem is not None:
                self.gpu_max = max(self.gpu_max or 0, mem["max_allocated"])
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            mem = None
            self.errors.append(f"{row.get('kind')} step {row.get('step')}: {key}: {_error(e)}")
        row[key] = mem

    def _event(self, row):
        try:
            self.events.write(row)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"{row.get('kind')} step {row.get('step')}: cbs_events not written: {_error(e)}")

    def _say(self, text):
        """Status, point, block and seconds only: the estimates never go to the log or the console."""
        try:
            self.print0(f"klsoaph_cbs: {text}", console=True)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"print: {_error(e)}")

    def _write(self, name, row):
        try:
            self.files[name].write(row)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"{name} step {row.get('step')}: not written: {_error(e)}")

    def _done(self, name, row, status=None):
        sec = row.get("seconds")
        total = sec.get("total") if isinstance(sec, dict) else sec
        self.done[name].append(dict(step=row.get("step"), status=row.get("status") if status is None else status,
                                    seconds=total, first_call=row.get("first_call")))

    @staticmethod
    def _estimate_fields(row, est, radial):
        if est is not None:
            row["estimates"] = {k: v for k, v in est.items() if k != "matrices"}
            row["matrices"] = est["matrices"]
        if radial is not None:
            row["radial"] = radial

    # ------------------------------------------------------------------ the probe (at the start of step s)

    def before_step(self, step):
        """The probe of point m, at the start of step s (every p.grad None)."""
        if self.rank != 0 or step not in self.points.get("probe", {}):
            return
        t0 = time.perf_counter()
        m = self.points["probe"][step]
        ev = dict(kind="probe_step", step=step, m=m, block=m - 1)
        self._gpu(ev, "gpu_memory_before")
        try:
            row = self._probe(step, m, ev)
            ev.update(status=row["status"], first_call=row["first_call"])
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            ev.update(status="error", error=_error(e))
            self.pending["probe"] = dict(step=step, est=None, invalid=f"probe: {_error(e)}")
        self._gpu(ev, "gpu_memory_after", after=True)
        self._norms_safe(ev)
        ev["seconds"] = time.perf_counter() - t0
        self._event(ev)
        self._say(f"probe step {step} m {m} block {m - 1} {ev['status']} {ev['seconds']:.3f}s")

    def _probe(self, step, m, ev):
        """One line of cbs_probe.jsonl: R = probe_seqs / probe_mb_seq groups of b = probe_mb_seq sequences (k = 1)
        into 13-1's KLSums with the state now, klsoap_estimates (its unweighted composite included) and the radial
        terms. Invalid, with the reason, on an empty state, a wrong block or an exception."""
        t_start = time.perf_counter()
        timer = E.Timer()
        R, b = self.probe_seqs // self.probe_mb_seq, self.probe_mb_seq
        row = dict(kind="cbs_probe", step=step, tokens=step * self.B, m=m, block=None, R=R, b=b, mb_seq=b, k=1,
                   B_probe_seq=self.probe_seqs, B_probe_tokens=self.probe_seqs * self.seq_len,
                   lr_mult=self.lr_mult(step), beta1=None, K=None, state_step=None)
        est = radial = first_call = None
        data = P.probe_data(self.load_shard, self.res["blocks"], m, seqs=self.probe_seqs, seq_len=self.seq_len)
        row["block"] = data.get("block")
        invalid = data.get("error")
        try:
            if invalid is None and data["block"]["index"] != m - 1:
                invalid = f"block {data['block']['index']} given for point m = {m} (block m - 1 expected)"
            if invalid is None:
                with cbs_determinism(self.kcfg.determinism, ev):
                    states = self._state_copies()
                    if any(st is None for st in states):
                        invalid = EMPTY_STATE
                    else:
                        row.update(beta1=states[0]["beta1"], state_step=states[0]["step"], K=states[0]["step"] + 1)
                        sums = E.KLSums(states, R, b)
                        shape = (b, self.seq_len)
                        first_call = shape not in self._seen
                        grads = P.probe_grads(self.model, self.params, data["inputs"], data["targets"], b,
                                              names=self.names, timer=timer)
                        try:
                            P.feed(sums, grads, k=1, mb_seq=b, timer=timer)
                        finally:
                            grads.close()
                            if "forward_backward" in timer.seconds:  # this shape is compiled now
                                self._seen.add(shape)
                        t1 = time.perf_counter()
                        est = E.klsoap_estimates(sums, states, names=self.names)
                        radial = KC.radial_terms(sums, states, self.params)
                        timer.add("estimate", time.perf_counter() - t1)
                        invalid = est["invalid_reason"]
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"probe: {_error(e)}"
        row.update(status="invalid" if invalid else "ok", reason=invalid)
        self._estimate_fields(row, est, radial)
        sec = timer.seconds
        row["seconds"] = dict(data=data.get("seconds"), forward_backward=sec.get("forward_backward", 0.0),
                              copy_accumulate=sec.get("copy_accumulate", 0.0), estimate=sec.get("estimate", 0.0),
                              total=time.perf_counter() - t_start)
        row["first_call"] = first_call
        self._write(PROBE_FILE, row)
        self._done(PROBE_FILE, row)
        self.pending["probe"] = dict(step=step, est=est, invalid=invalid, R=R, b=b)
        return row

    # ------------------------------------------------------------------ the training's microbatches

    def begin_microbatches(self, step, n_mb, inputs, targets):
        """At a point of the record of the training's microbatches: the state copies (before opt.step(), unchanged
        during the step), the collector, and the training batch's SHA-256 (inputs and the last target, the B + 1 tokens
        of buf, as uint16 little-endian bytes: read_block's rule) with the loader's position."""
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        if self.rank != 0 or step not in self.points.get("train", {}):
            return
        t0 = time.perf_counter()
        row = dict(kind="train_batch", step=step, m=self.points["train"][step])
        try:
            states = self._state_copies()
            self.collector = E.GroupCollector(self.params, n_mb, k=1, mb_seq=self.train_mb_seq, names=self.names,
                                              method="klsoap_h", klsoap_states=states, jackknife=False)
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
        """After the all_reduce, before opt.step(): the estimates of the training's microbatches and their radial terms
        (the weights have not moved yet), kept for after_opt_step; then, at a u_norm point, UNORM is armed."""
        if self.rank != 0:
            self.collector = None
            return
        if step in self.points.get("train", {}):
            t0 = time.perf_counter()
            m = self.points["train"][step]
            ev = dict(kind="train_step", step=step, m=m)
            self._gpu(ev, "gpu_memory_before")
            try:
                with cbs_determinism(self.kcfg.determinism, ev):
                    row = self._train_estimate(step)
                ev["status"] = row["status"]
            except Exception as e:  # noqa: BLE001 - recorded, never stops the training
                ev.update(status="error", error=_error(e))
                self.pending["train"] = dict(step=step, est=None, invalid=f"estimate: {_error(e)}")
            finally:
                self.collector = None
            ev["sync_seconds"] = self.sync_seconds
            self._gpu(ev, "gpu_memory_after", after=True)
            self._norms_safe(ev)
            ev["seconds"] = time.perf_counter() - t0
            self._event(ev)
            self._say(f"train step {step} m {m} {ev['status']} {ev['seconds']:.3f}s")
        else:
            self.collector = None
        if step in self._unorm_set:
            UNORM.arm(step, self.params, self.names)

    def _train_estimate(self, step):
        """The line of cbs_train.jsonl (written in after_opt_step): klsoap_estimates of the collector's KLSums with the
        state copies read before the microbatches, and the radial terms."""
        t_start = time.perf_counter()
        c = self.collector
        row = dict(kind="cbs_train", step=step, tokens=step * self.B, B_seq=None, B_tokens=None, R=None, b=None,
                   mb_seq=self.train_mb_seq, k=1, lr_mult=self.lr_mult(step), beta1=None, K=None, state_step=None)
        est = radial = None
        t_est = 0.0
        if c is None:
            invalid = self.collector_error or "collector: not built"
        else:
            row.update(B_seq=c.B, B_tokens=c.B * E.SEQ, R=c.R, b=c.b)
            try:
                invalid = c.check_complete()
                if invalid is None and c.empty_state:
                    invalid = EMPTY_STATE
                if invalid is None:
                    states = c.klsoap_states
                    row.update(beta1=states[0]["beta1"], state_step=states[0]["step"], K=states[0]["step"] + 1)
                    t1 = time.perf_counter()
                    est = E.klsoap_estimates(c.sums, states, names=self.names)
                    radial = KC.radial_terms(c.sums, states, self.params)
                    t_est = time.perf_counter() - t1
                    invalid = est["invalid_reason"]
            except Exception as e:  # noqa: BLE001 - recorded, never stops the training
                invalid = f"estimate: {_error(e)}"
        row.update(status="invalid" if invalid else "ok", reason=invalid)
        self._estimate_fields(row, est, radial)
        collect = c.seconds if c is not None else 0.0
        row["seconds"] = dict(collect=collect, estimate=t_est, total=collect + time.perf_counter() - t_start)
        self.pending_train_row = row
        self.pending["train"] = dict(step=step, est=est, invalid=invalid, R=row["R"], b=row["b"])
        self._done(TRAIN_FILE, row)
        return row

    # ------------------------------------------------------------------ after the optimizers' step

    def after_opt_step(self, step):
        """u_norm of this step's opt.step() (cbs_unorm), the line of cbs_train kept by before_opt_step, and the
        composite of each point of this step (cbs_composite) with its Algorithm 1 update."""
        if self.rank != 0:
            return
        unorm = self._record_unorm(step) if step in self._unorm_set else None
        if self.pending_train_row is not None:
            self._write(TRAIN_FILE, self.pending_train_row)
            self.pending_train_row = None
        for source in ("probe", "train"):
            pend = self.pending.pop(source, None)
            if pend is not None:
                self._record_composite(step, source, pend, unorm)

    def _record_unorm(self, step):
        t0 = time.perf_counter()
        row = dict(kind="unorm", step=step)
        try:
            armed_at = UNORM.step if UNORM.armed else None
            got, problems = UNORM.collect()
            if armed_at != step:
                problems.insert(0, f"UNORM armed at step {armed_at}, not {step}")
            if not problems:
                p, u = [x[1] for x in got], [x[2] for x in got]
                if not all(math.isfinite(v) for v in p + u):
                    problems.append("p_norm or u_norm not finite")
                row["matrices"] = [dict(name=n, p_norm=pn, u_norm=un, c=c)
                                   for (n, pn, un), c in zip(got, KC.c_values(p, u))]
            invalid = "; ".join(problems) if problems else None
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"unorm: {_error(e)}"
        row.update(status="invalid" if invalid else "ok", reason=invalid, seconds=time.perf_counter() - t0)
        self._write(UNORM_FILE, row)
        self._done(UNORM_FILE, row)
        self._event(dict(kind="unorm_step", step=step, status=row["status"], seconds=row["seconds"]))
        return row

    def _record_composite(self, step, source, pend, unorm):
        """One line of cbs_composite.jsonl: decision 8's composite (main c_l^2, described R_l / |U_l|_F^2 and
        unweighted), the spread of c_l and the source's Algorithm 1 update with the main klsoap_K1 and klsoap_PP.
        Its status is ok, no_estimate, invalid (also an exception of the composite) or error (an exception of the
        Algorithm 1 update, alg1 None); the open outputs get open_status and no seconds (revision 2 (a) and 8)."""
        t0 = time.perf_counter()
        lr = self.lr_mult(step)
        row = dict(kind="composite", source=source, step=step, tokens=step * self.B, lr_mult=lr)
        invalid, terms = pend["invalid"], None
        try:
            if invalid is None and pend["step"] != step:
                invalid = f"the point's estimate is of step {pend['step']}"
            if invalid is None and pend["est"] is None:
                invalid = "no estimate"
            if invalid is None and (unorm is None or unorm["status"] != "ok"):
                invalid = "unorm: " + ("not recorded" if unorm is None else unorm["reason"])
            if invalid is None:
                mats = pend["est"]["matrices"]
                p = [x["p_norm"] for x in unorm["matrices"]]
                u = [x["u_norm"] for x in unorm["matrices"]]
                c = [x["c"] for x in unorm["matrices"]]
                R, b = pend["R"], pend["b"]
                main = KC.weighted_composite(mats, KC.weights_c2(c), R, b)
                row["main"] = main
                row["variants"] = dict(r_over_u2=KC.weighted_composite(mats, KC.weights_r_over_u2(p, u), R, b),
                                       unweighted=KC.weighted_composite(mats, [1.0] * len(mats), R, b))
                row["description"] = KC.describe_weights(self.names, c)
                invalid = main["invalid_reason"]
                if invalid is None:
                    terms = E.alg1_terms("klsoap_h", main)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"composite: {_error(e)}"
        alg1 = error = None
        try:
            alg1 = self.tracker[source].update(terms, lr, invalid=invalid)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            error = f"alg1: {_error(e)}"
            self.errors.append(f"composite {source} step {step}: {error}")
        if error is not None:
            status = "error"
        elif invalid:
            status = "invalid"
        else:
            status = "no_estimate" if all(a["status"] == "no_estimate" for a in alg1.values()) else "ok"
        row.update(status=status, reason=invalid, alg1=alg1, seconds=time.perf_counter() - t0)
        if error is not None:
            row["error"] = error
        shown = open_status(status)
        self._write(COMPOSITE_FILE, row)
        self._done(COMPOSITE_FILE, row, status=shown)
        # No seconds here: the composite runs a few microseconds longer when its signal term is <= 0 (revision 2-8).
        self._event(dict(kind="composite_step", step=step, source=source, status=shown))
        self._say(f"composite {source} step {step} {shown}")

    # ------------------------------------------------------------------ saves (sec. 6.7)

    def save(self, step, rec):
        """At a step of SWEEP_SAVE_STEPS (after the eval, before the training of that step): KLSOAPH_SAVE full writes
        Recorder.save's whole state, min the smallest set, both full then min. Stops as Recorder.save does."""
        if self.rank != 0:
            return
        if self.kcfg.save in ("full", "both"):
            rec.save(step, self.model)
            r = rec.saves[-1]
            self.saves.append(dict(step=step, type="full", path=r["path"], bytes=r["bytes"], sha256=r["sha256"],
                                   seconds=r["seconds"]))
        if self.kcfg.save in ("min", "both"):
            self._save_min(step)

    def _save_min(self, step):
        """<SWEEP_SAVE_DIR>/step%06d_min.pt: every weight, and per matrix its name, Q (left, right), exp_avg_sq, the
        state's step and the group's eps and beta1 (klsoap_state_copy's form), written to a temporary file and renamed
        (Recorder.save's way), so that the name only ever holds a whole save. Only reads: the tensors themselves go to
        torch.save, which copies them out."""
        t = time.perf_counter()
        if self.save_dir is None:
            raise SystemExit("klsoaph: a save without SWEEP_SAVE_DIR")
        path = self.save_dir / f"step{step:06d}_min.pt"
        if os.path.lexists(path):
            raise SystemExit(f"klsoaph: {path} exists; it is not replaced")
        mats = []
        for name, p in zip(self.names, self.params):
            opt, group = self.where[p]
            st = opt.state.get(p)
            mats.append(dict(name=name, Q=list(st["Q"]) if st else None, exp_avg_sq=st["exp_avg_sq"] if st else None,
                             step=int(st["step"]) if st else None, eps=float(group["eps"]),
                             beta1=float(group["beta1"])))
        used = self.hparams_used or {}
        payload = dict(kind="klsoaph_min", step=step, model=self.model.state_dict(), matrices=mats,
                       data_position=sweep.data_position(self.plan, step), batch_tokens=self.B, train_steps=self.K,
                       setting=self.kcfg.setting, row=used.get("row"),
                       **{k: v for k, v in self.code.items() if k.endswith("_sha256")},
                       torch=str(torch.__version__), saved_at=sweep.now_text())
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
        row = dict(kind="save_min", step=step, path=str(path.resolve()), bytes=path.stat().st_size,
                   sha256=sweep.sha256_file(path))
        row["seconds"] = time.perf_counter() - t
        self._event(row)
        self.saves.append(dict(step=step, type="min", path=row["path"], bytes=row["bytes"], sha256=row["sha256"],
                               seconds=row["seconds"]))
        self._say(f"save_min step {step} {row['seconds']:.3f}s")

    # ------------------------------------------------------------------ the end

    def summary(self, finished):
        """No estimate, p_norm, u_norm or c_l: points, statuses (the composite's as open_status), seconds, memory, the
        radius, the saves and the code's SHA-256 read when the hooks were built."""
        probe = self.done[PROBE_FILE]
        rel = None
        if self.w_first is not None and self.w_last is not None:
            rel = max(abs(b - a) / a for a, b in zip(self.w_first, self.w_last))
        return dict(
            finished=finished, config=self.kcfg._asdict(), **self.code, batch_tokens=self.B, train_steps=self.K,
            reserved=dict(shards=self.res["shards"], first_index=self.res["first_index"],
                          n_blocks=len(self.res["blocks"]), seqs=self.res["seqs"], seq_len=self.res["seq_len"]),
            points={kind: [[s, m] for s, m in sorted(pts.items())] for kind, pts in self.points.items()},
            unorm_points=self.unorm_points, save_steps=self.save_steps,
            counts={name: dict(Counter(r["status"] for r in rows)) for name, rows in self.done.items()},
            probe_seconds_median=_median([r["seconds"] for r in probe if r["first_call"] is False]),
            probe_seconds_first=probe[0]["seconds"] if probe else None,
            train_seconds_median=_median([r["seconds"] for r in self.done[TRAIN_FILE] if r["seconds"] is not None]),
            gpu_memory_max=self.gpu_max, w_frob_rel_diff_max=rel, saves=self.saves, errors=self.errors,
            torch=torch.__version__, hostname=socket.gethostname(), start_time=self.start_time,
            end_time=sweep.now_text())

    def _write_summary(self, finished):
        for f in [self.events] + list(self.files.values()):
            f.close()
        self._replace_summary(self.summary(finished))

    def finish(self):
        if self.rank != 0 or self.finished:
            return
        self._write_summary(True)
        self.finished = True
        atexit.unregister(self._at_exit)
        self._restore_sigterm()
        self.print0(f"klsoaph_cbs: wrote {self.out}", console=True, log=False)

    def _at_exit(self):
        if self.finished or self.terminated:
            return
        try:
            self._write_summary(False)
        except Exception as e:  # nothing may hide the run's own exit status
            print(f"klsoaph_cbs: {SUMMARY_FILE} not written at exit: {_error(e)}", file=sys.stderr)

    # ------------------------------------------------------------------ the time limit (spec 12-2 sec. 11, K-e)

    def _install_sigterm(self):
        """The job sends SIGTERM 300 s before its time limit, and the default action ends the process without atexit:
        this handler writes cbs_summary.json first. The previous handler (SIG_DFL for None) and this pid are kept, so
        that the process then ends as it would have."""
        self._term_pid, self._term_seen, self._term_prev = os.getpid(), False, None
        try:
            prev = signal.getsignal(signal.SIGTERM)
            self._term_prev = signal.SIG_DFL if prev is None else prev
            signal.signal(signal.SIGTERM, self._on_sigterm)
        except Exception as e:  # noqa: BLE001 - not the main thread, for one: recorded, never stops the training
            self._term_prev = None
            self.errors.append(f"SIGTERM handler not installed: {_error(e)}")

    def _replace_summary(self, summary):
        """cbs_summary.json whole or not at all: written to a temporary file, then put in place by os.replace, so that
        a second SIGTERM in the middle of a write never leaves half a summary (spec 12-2 revision 2, should 4)."""
        tmp = self.out / f".{SUMMARY_FILE}.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(summary, indent=1) + "\n")
        os.replace(tmp, self.out / SUMMARY_FILE)

    def _on_sigterm(self, signum, frame):
        """(0) a forked child (another pid), (1) a second call and a call after finish() (its summary is written) write
        nothing; (2) otherwise cbs_summary.json with finished false and terminated SIGTERM (summary(): no estimate, no
        CUDA call), the records only flushed, never closed (the signal may have come inside one of their writes), and
        atexit marked not to write it again; (3) always, the previous handler back and SIGTERM sent again."""
        try:
            if os.getpid() == self._term_pid and not self._term_seen and not self.finished:
                self._term_seen = True
                for f in [self.events] + list(self.files.values()):
                    try:
                        f.file.flush()
                    except Exception:  # noqa: BLE001 - a reentrant call inside the buffer it interrupted
                        pass
                try:
                    self._replace_summary(dict(self.summary(False), terminated="SIGTERM"))
                    self.terminated = True
                except Exception as e:  # noqa: BLE001 - the signal is sent again in any case
                    print(f"klsoaph_cbs: {SUMMARY_FILE} not written at SIGTERM: {_error(e)}", file=sys.stderr)
        finally:
            signal.signal(signal.SIGTERM, self._term_prev)
            os.kill(os.getpid(), signal.SIGTERM)

    def _restore_sigterm(self):
        """After the final summary there is nothing left for the handler: the previous one goes back, if this handler
        is still the one installed in this process."""
        try:
            if self._term_prev is not None and os.getpid() == self._term_pid and \
                    signal.getsignal(signal.SIGTERM) == self._on_sigterm:
                signal.signal(signal.SIGTERM, self._term_prev)
        except Exception:  # noqa: BLE001 - the summary is written; nothing may stop the end of the run
            pass
