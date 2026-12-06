"""exp03 TODO14 (Figure C), spec 16-1 sec. 4 and 5: the formulas of Figure C and the check of a run file. The
launcher scripts/track3_figc_launch.py uses them, and so will the submission tool of spec 16-4.

    4-1  Constant b-bar with two values: b(k), read_bbar(k) and the SHA-256 of the sequence (R2-C4)
    4-2  bbar_int: T / S_A as a fraction, rounded to the nearest integer, a tie to the even side (B1)
    4-3  the four LRs and the betas that b-bar and the replay are given at step k (A6, B1)
    4-4  the replay's points from A's s3_steps.jsonl rows, and their check by the copy's forced rule (A5)
    4-5  the shards T tokens use from a given first shard, and the shift k_j (A4, R2-S4)
    4-6  the SHA-256 of the initial weights and of the state (A3, B4)
    4-7  the copy's environment (B5)
    4-8  no key holding "loss" in what the launcher writes (B6), and no plan_sha256 in a file that may be opened
         (revision 2)
    5    load_run: the rules of the run file (sec. 3)

Importing this module does not import torch (track3_muonh_s3 and track3_muonh_hparams import the standard library
only); the functions of 4-6 import it when they are called.
"""
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RUN_SCHEMA = "figc-run/1"
LAUNCH_SCHEMA = "figc-launch/1"
PURPOSES = ("production", "check")
STAGE3_CONDS = ("adapt", "ramp", "bbar", "replay")
STAGE2_BATCH = {"q": 131072, "x1": 524288, "big2": 1048576, "big4": 2097152}
CONDS = STAGE3_CONDS + tuple(STAGE2_BATCH)
COPIES = {3: "scripts/track3_sweep37_adapt.py", 2: "scripts/track3_sweep37_tuned.py"}  # from the repository root
# Written out rather than read from track3_muonh_s3, whose values the reduced-size tests replace
UNIT = 65536  # S3.MB_TOKENS
B_LO_MIN, B_HI_MAX = 131072, 2097152  # S3.B_MIN, S3.B_MAX
T_UNIT, T_MAX = 13_107_200, 5_439_488_000  # S3.T_UNIT, S3.T_MAX
SHARD_B = 2097152  # shard_bound's B_max in the copy (S3.B_MAX)
FIRST_RESERVED = 95  # track3_sweep37_cbs: 103 training shards, the last 8 reserved for the probe
EVAL_EVERY = 125
ADAPT_PLAN_KEY = "theta_muonh_up"
SEED_LIMIT = 2 ** 63
CUBLAS = ":4096:8"
AUX_GROUPS = ("embed", "head", "scalar")  # the AdamW groups in the copy's order
RUN_DIR_NAMES = ("sweep", "figc_launch.json", "figc_closed.json", "figc_lr.jsonl", "figc_evals.json", "figc_saves")
CLOSED_SCHEMA = "figc-closed/1"
# Revision 2: the plan holds theta as a short decimal string, so its SHA-256 could give theta away by trying
# candidates; like stage 3 (decision 108) it goes only to the closed figc_closed.json
CLOSED_KEYS = ("plan_sha256",)
RUN_FIELDS = ("schema", "purpose", "run_id", "cond", "level", "mult", "seed", "tokens", "steps", "batch_tokens",
              "plan_path", "plan_key", "replay_points", "start_shard", "run_dir", "check")
CHECK_FIELDS = ("stop_at", "state_hash", "save_at", "patches_off", "deterministic")
PATCHES_OFF = ("eval", "lr")


class RunFileError(ValueError):
    """A rule of sec. 3 broken: the text names the field and the rule only."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


# ----------------------------------------------------------------------------- 4-1, 4-2: Constant b-bar

@dataclass(frozen=True)
class Bbar:
    T: int
    S: int  # S_A
    n_hi: int
    b_lo: int
    b_hi: int


def bbar(T, S_A):
    """N = T / 65,536, b_lo = 65,536 floor(N / S_A), n_hi = N mod S_A, b_hi = b_lo + 65,536."""
    if not (_is_int(T) and _is_int(S_A) and T > 0 and S_A > 0) or T % UNIT:
        raise ValueError(f"T must be a positive multiple of {UNIT} and S_A a positive integer")
    N = T // UNIT
    b_lo = UNIT * (N // S_A)
    return Bbar(T, S_A, N % S_A, b_lo, b_lo + UNIT)


def bbar_batch(b, k):
    """b(k), k = 0 .. S_A - 1: b_hi where floor((k + 1) n_hi / S_A) - floor(k n_hi / S_A) is 1, else b_lo."""
    if not (_is_int(k) and 0 <= k < b.S):
        raise ValueError(f"step {k!r} is not in 0..{b.S - 1}")
    return b.b_hi if (k + 1) * b.n_hi // b.S - k * b.n_hi // b.S == 1 else b.b_lo


def bbar_read(b, k):
    """read_bbar(k), the tokens read before step k, k = 0 .. S_A: k b_lo + 65,536 floor(k n_hi / S_A)."""
    if not (_is_int(k) and 0 <= k <= b.S):
        raise ValueError(f"step {k!r} is not in 0..{b.S}")
    return k * b.b_lo + UNIT * (k * b.n_hi // b.S)


def bbar_batches(b):
    return [bbar_batch(b, k) for k in range(b.S)]


def bbar_sha256(b):
    """The SHA-256 of "<b(0)>,<b(1)>,...,<b(S_A - 1)>" in UTF-8."""
    return hashlib.sha256(",".join(str(x) for x in bbar_batches(b)).encode("utf-8")).hexdigest()


def bbar_int(T, S_A):
    """T / S_A rounded to the nearest integer, a tie to the even side (B1)."""
    return round(Fraction(T, S_A))


def bbar_values(T, S_A):
    """What the run file check returns and figc_launch.json records for bbar and replay."""
    b = bbar(T, S_A)
    return dict(b_lo=b.b_lo, b_hi=b.b_hi, n_hi=b.n_hi, bbar_int=bbar_int(T, S_A), seq_sha256=bbar_sha256(b))


# ----------------------------------------------------------------------------- 4-3: the LRs and betas of bbar and replay

def lr_betas(k, T, S_A, mult, cooldown_fracs):
    """({embed, head, scalar, matrix: lr}, (beta1, beta2)) at step k. cooldown_fracs: the cooldown_frac of the groups in
    the copy's order (embed, head, scalar of AdamW, then MuonH's). The eta of each group is the copy's set_hparams
    (adapt lines 359-368) with progress = read_bbar(k) / T and the same operations in the same order; the bases are
    S3.aux_lrs and S3.matrix_lr at bbar_int, the betas S3.betas(bbar_int)."""
    b_int = bbar_int(T, S_A)
    progress = bbar_read(bbar(T, S_A), k) / T
    bases = S3.aux_lrs(b_int) + (S3.matrix_lr(b_int, S3.MULTS[mult]),)
    if len(cooldown_fracs) != len(bases):
        raise ValueError(f"{len(cooldown_fracs)} cooldown fractions, {len(bases)} groups")
    lrs = []
    for lr, cf in zip(bases, cooldown_fracs):
        if progress < 1 - cf:
            eta = 1.0
        else:
            eta = (1 - progress) / cf
        lrs.append(lr * eta)
    return dict(zip(AUX_GROUPS + ("matrix",), lrs)), S3.betas(b_int)


# ----------------------------------------------------------------------------- 4-4: the replay's points

def replay_points(rows):
    """The points "<read>:<B_sched>,..." of A's s3_steps.jsonl rows (step, read, B_sched): step 0 and every step whose
    B_sched differs from the step before."""
    out, prev = [], None
    for i, r in enumerate(rows):
        if r["step"] != i:
            raise ValueError("the rows are not the steps 0, 1, 2, ... in order")
        if prev is None or r["B_sched"] != prev:
            out.append(f"{r['read']}:{r['B_sched']}")
        prev = r["B_sched"]
    if not out:
        raise ValueError("no rows")
    return ",".join(out)


@dataclass(frozen=True)
class Replay:
    points: str
    steps: int
    b_actual: tuple  # B_actual of the steps 0 .. S_A - 1
    read: tuple  # replay_read(k), k = 0 .. S_A: the tokens read before step k


def replay_check(points, T, S_A):
    """The points read by the rule of S3._forced, then stepped as the copy does (at a boundary the batch becomes the B
    of every point whose tokens are at most read; B_actual = min(B_sched, T - read)); ValueError unless that takes
    exactly S_A steps to read T."""
    if not (_is_int(T) and _is_int(S_A) and S_A > 0):
        raise ValueError("T and S_A must be integers, S_A positive")
    try:
        pts = S3._forced(points, T)
    except SystemExit:
        raise ValueError("not of the MUONH_S3_FORCED form (S3._forced's rule)") from None
    read, nxt, B = 0, 0, None
    actual, reads = [], [0]
    while read < T:
        if len(actual) == S_A:
            raise ValueError("the points need more than S_A steps")
        while nxt < len(pts) and pts[nxt][0] <= read:
            B = pts[nxt][1]
            nxt += 1
        a = min(B, T - read)
        actual.append(a)
        read += a
        reads.append(read)
    if len(actual) != S_A or read != T:
        raise ValueError("the points need fewer than S_A steps")
    return Replay(points, S_A, tuple(actual), tuple(reads))


# ----------------------------------------------------------------------------- 4-5: the first shard of the training

def shard_count(T, files):
    """How many shards from the head of files T tokens reach, a shard counted as its header's tokens - 2,097,152 - 1
    (the rule of S3.shard_bound); ValueError if files do not hold T."""
    total = 0
    for used, path in enumerate(files, 1):
        total += S3.header_tokens(path) - SHARD_B - 1
        if total >= T:
            return used
    raise ValueError(f"{len(files)} shards do not hold {T} tokens")


def shift_k(j, n_T):
    """k_j = j floor((95 - n_T) / 3), j = 1, 2, 3 (todo14.md sec. 6)."""
    if j not in (1, 2, 3) or isinstance(j, bool):
        raise ValueError(f"j must be 1, 2 or 3, not {j!r}")
    return j * ((FIRST_RESERVED - n_T) // 3)


def start_shard_check(T, k):
    """n_T(k), the shards T uses from shard k of the training shards in the current directory; ValueError unless
    k + n_T(k) <= 95."""
    files = sorted(Path.cwd().glob(S3.TRAIN_PATTERN))
    try:
        n = shard_count(T, files[k:])
    except SystemExit:  # S3.header_tokens on a bad header
        raise ValueError("start_shard: a training shard's header cannot be read") from None
    except ValueError:
        raise ValueError("start_shard: the shards from start_shard do not hold tokens") from None
    if k + n > FIRST_RESERVED:
        raise ValueError(f"start_shard: start_shard + n_T is more than {FIRST_RESERVED}")
    return n


# ----------------------------------------------------------------------------- 4-6: the hashes

def tensor_bytes(name, t):
    """One tensor's part: its name, str(dtype), str(tuple(shape)) and its elements' bytes, joined by b"\\x00"."""
    import torch

    data = t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return b"\x00".join([name.encode("utf-8"), str(t.dtype).encode("utf-8"), str(tuple(t.shape)).encode("utf-8"),
                         data])


def tensors_sha256(named):
    """The SHA-256 of (name, tensor) pairs in the order given."""
    h = hashlib.sha256()
    for name, t in named:
        h.update(tensor_bytes(name, t))
    return h.hexdigest()


def params_sha256(model):
    """The initial weights' SHA-256: every parameter in the order of model.named_parameters()."""
    return tensors_sha256(model.named_parameters())


def state_sha256(model, optimizers):
    """{model, optimizers: [one per optimizer], all}: model.state_dict() in its order, then per optimizer its
    param_groups as json.dumps(sort_keys=True, default=repr) and its state by index then key (a tensor as above under
    the name "<index>.<key>", any other value as json.dumps); "all" is all of them in that order."""
    import torch

    h_all, h_model = hashlib.sha256(), hashlib.sha256()
    for name, t in model.state_dict().items():
        part = tensor_bytes(name, t)
        h_all.update(part)
        h_model.update(part)
    per_opt = []
    for opt in optimizers:
        sd = opt.state_dict()
        h = hashlib.sha256()
        parts = [json.dumps(sd["param_groups"], sort_keys=True, default=repr).encode("utf-8")]
        for i in sorted(sd["state"]):
            for key in sorted(sd["state"][i]):
                v = sd["state"][i][key]
                parts.append(tensor_bytes(f"{i}.{key}", v) if torch.is_tensor(v)
                             else json.dumps(v, default=repr).encode("utf-8"))
        for part in parts:
            h.update(part)
            h_all.update(part)
        per_opt.append(h.hexdigest())
    return dict(model=h_model.hexdigest(), optimizers=per_opt, all=h_all.hexdigest())


# ----------------------------------------------------------------------------- 4-7: the copy's environment

def setting_s2(level, mult):
    return f"s2_mu{level}_x{mult}"


def copy_env(run):
    """The variables the copy is given, as stage 3's Anvil runs had them (track3_muonh_s3_ledger run_env and
    path_env), by the table of sec. 2; no determinism, save, trace or normalize variable."""
    if run.stage == 3:
        env = {"MUONH_S3_LEVEL": run.level, "MUONH_S3_MULT": run.mult, "MUONH_S3_TOKENS": str(run.tokens),
               "SWEEP_RECORD": "1"}
        if run.cond == "adapt":
            env.update(MUONH_S3_MODE="adapt", MUONH_S3_ESTIMATOR="muonh_up", MUONH_S3_PROBE="on",
                       MUONH_S3_PLAN=run.plan_path, MUONH_S3_PLAN_KEY=run.plan_key)
        elif run.cond == "ramp":
            env.update(MUONH_S3_MODE="simple", MUONH_S3_PLAN=run.plan_path, MUONH_S3_PLAN_KEY=run.plan_key)
        elif run.cond == "bbar":
            env.update(MUONH_S3_MODE="forced",
                       MUONH_S3_FORCED=f"0:{bbar_batch(bbar(run.tokens, run.steps), 0)}")
        else:
            env.update(MUONH_S3_MODE="forced", MUONH_S3_FORCED=run.replay_points)
    else:
        env = {"SWEEP_BATCH_TOKENS": str(run.batch_tokens), "SWEEP_TRAIN_STEPS": str(run.steps), "SWEEP_RECORD": "1",
               "MUONH_SETTING": setting_s2(run.level, run.mult), "MUONH_PROBE": "off", "MUONH_TRAIN_CBS": "off",
               "MUONH_NS": "off", "MUONH_CBS_DETERMINISM": "keep"}
    run_dir = Path(run.run_dir)
    env.update(SWEEP_OUT=str(run_dir / "sweep"), TORCHINDUCTOR_CACHE_DIR=str(run_dir / "inductor_cache"),
               TRITON_CACHE_DIR=str(run_dir / "triton_cache"))
    return env


# ----------------------------------------------------------------------------- 4-8: no loss in the launcher's files

class LossKeyError(RuntimeError):
    """A dict the launcher was about to write has a key holding "loss": an error of the implementation."""


class ClosedKeyError(RuntimeError):
    """A dict for a file that may be opened has a key of CLOSED_KEYS (revision 2): an error of the implementation."""


def _keys(obj, hit, where):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{where}.{k}"
            if hit(k):
                out.append(here)
            out.extend(_keys(v, hit, here))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_keys(v, hit, f"{where}[{i}]"))
    return out


def loss_keys(obj, where="$"):
    """The paths of the keys (nested ones too) that hold "loss" in any case."""
    return _keys(obj, lambda k: "loss" in str(k).lower(), where)


def closed_keys(obj, where="$"):
    """The paths of the keys (nested ones too) of CLOSED_KEYS."""
    return _keys(obj, lambda k: k in CLOSED_KEYS, where)


def dumps_closed(obj, **kw):
    """json.dumps for figc_closed.json, after checking that no key holds "loss"; LossKeyError otherwise."""
    bad = loss_keys(obj)
    if bad:
        raise LossKeyError(f"a key holding 'loss' was about to be written: {bad}")
    return json.dumps(obj, **kw)


def dumps_guarded(obj, **kw):
    """json.dumps for a file that may be opened (figc_launch.json, figc_lr.jsonl, figc_evals.json): no key holding
    "loss" (LossKeyError) and no key of CLOSED_KEYS (ClosedKeyError); nothing is returned otherwise."""
    bad = closed_keys(obj)
    if bad:
        raise ClosedKeyError(f"a key of the closed file was about to be written to a file that may be opened: {bad}")
    return dumps_closed(obj, **kw)


# ----------------------------------------------------------------------------- 5: the run file

@dataclass(frozen=True)
class Run:
    """A run file that passed sec. 3, with the values computed from it."""
    path: str
    sha256: str
    data: dict  # the run file's object as read
    purpose: str
    run_id: str | None
    cond: str
    level: str
    mult: str
    seed: int
    tokens: int
    steps: int | None
    batch_tokens: int | None
    plan_path: str | None
    plan_key: str | None
    replay_points: str | None
    start_shard: int
    run_dir: str
    check: dict | None
    stage: int
    copy: str  # the copy's path from the repository root
    bbar_info: dict | None  # bbar, replay: b_lo, b_hi, n_hi, bbar_int, seq_sha256
    replay: Replay | None

    @property
    def deterministic(self):
        return bool(self.check and self.check["deterministic"])

    @property
    def patches_off(self):
        return frozenset(self.check["patches_off"]) if self.check else frozenset()

    @property
    def stop_at(self):
        return self.check["stop_at"] if self.check else None

    @property
    def save_at(self):
        return tuple(self.check["save_at"]) if self.check else ()


def _need(ok, field, rule):
    if not ok:
        raise RunFileError(f"{field}: {rule}")


def _check_check(c, cond, steps):
    _need(isinstance(c, dict), "check", "must be an object with purpose check")
    missing, extra = sorted(set(CHECK_FIELDS) - set(c)), sorted(set(c) - set(CHECK_FIELDS))
    _need(not missing, "check", f"fields missing: {', '.join(missing)}")
    _need(not extra, "check", f"unknown fields: {', '.join(extra)}")
    stop = c["stop_at"]
    _need(stop is None or (_is_int(stop) and stop >= 1), "check.stop_at", "must be null or an integer of at least 1")
    _need(stop is None or steps is None or stop < steps, "check.stop_at", "must be below steps")
    _need(isinstance(c["state_hash"], bool), "check.state_hash", "must be true or false")
    _need(not c["state_hash"] or stop is not None, "check.state_hash", "true needs check.stop_at")
    save = c["save_at"]
    _need(isinstance(save, list) and all(_is_int(s) for s in save), "check.save_at", "must be a list of integers")
    _need(all(a < b for a, b in zip(save, save[1:])), "check.save_at", "must be ascending without duplicates")
    _need(all(s >= 1 for s in save), "check.save_at", "must be at least 1")
    _need(stop is None or all(s <= stop for s in save), "check.save_at", "must be at most check.stop_at")
    _need(steps is None or all(s < steps for s in save), "check.save_at", "must be below steps")
    off = c["patches_off"]
    _need(isinstance(off, list) and all(isinstance(x, str) for x in off), "check.patches_off",
          "must be a list of strings")
    _need(set(off) <= set(PATCHES_OFF) and len(set(off)) == len(off), "check.patches_off",
          f"must be a subset of {', '.join(PATCHES_OFF)} without duplicates")
    _need("lr" not in off or cond in ("bbar", "replay"), "check.patches_off", "lr is for bbar and replay only")
    _need(isinstance(c["deterministic"], bool), "check.deterministic", "must be true or false")


def load_run(path):
    """The run file at path checked by every rule of sec. 3: a Run with its SHA-256 (of the bytes read), the b-bar
    values (bbar, replay) and the replay's check (4-4). RunFileError names the field and the rule."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        raise RunFileError("run file: cannot be read") from None
    sha = hashlib.sha256(raw).hexdigest()
    try:
        d = json.loads(raw)
    except ValueError:
        raise RunFileError("run file: not JSON") from None
    _need(isinstance(d, dict), "run file", "must be one JSON object")
    missing, extra = sorted(set(RUN_FIELDS) - set(d)), sorted(set(d) - set(RUN_FIELDS))
    _need(not missing, "run file", f"fields missing: {', '.join(missing)}")
    _need(not extra, "run file", f"unknown fields: {', '.join(extra)}")

    _need(d["schema"] == RUN_SCHEMA and isinstance(d["schema"], str), "schema", f"must be {RUN_SCHEMA!r}")
    _need(isinstance(d["purpose"], str) and d["purpose"] in PURPOSES, "purpose", "must be production or check")
    _need(d["run_id"] is None or isinstance(d["run_id"], str), "run_id", "must be a string or null")
    cond = d["cond"]
    _need(isinstance(cond, str) and cond in CONDS, "cond", f"must be one of {', '.join(CONDS)}")
    stage = 3 if cond in STAGE3_CONDS else 2
    _need(isinstance(d["level"], str) and d["level"] in S3.LEVELS, "level", "must be a key of S3.LEVELS")
    _need(isinstance(d["mult"], str) and d["mult"] in S3.MULTS, "mult", "must be a key of S3.MULTS")
    seed = d["seed"]
    _need(_is_int(seed) and 0 <= seed < SEED_LIMIT, "seed", "must be an integer from 0 to 2^63 - 1")
    T = d["tokens"]
    _need(_is_int(T) and T > 0 and T % T_UNIT == 0 and T <= T_MAX, "tokens",
          f"must be a positive multiple of {T_UNIT} up to {T_MAX}")
    steps = d["steps"]
    if cond == "adapt":
        _need(steps is None, "steps", "must be null with cond adapt")
    else:
        _need(_is_int(steps) and steps >= 1, "steps", "must be an integer of at least 1")
    B = d["batch_tokens"]
    if stage == 2:
        _need(_is_int(B) and B == STAGE2_BATCH[cond], "batch_tokens", "must be the batch of the cond (sec. 2)")
        # revision 1: else the copy's hparams() stops it after the start; s2_mu0950_x1000 (Dang et al.'s own setting)
        # has no row inside 1/4x-4x
        _need(B in HP.STAGE2.get(setting_s2(d["level"], d["mult"]), {}), "level, mult",
              "s2_mu<level>_x<mult> must have a row for the batch of the cond in track3_muonh_hparams.STAGE2")
    else:
        _need(B is None, "batch_tokens", "must be null with a stage-3 cond")
    plan_path, plan_key = d["plan_path"], d["plan_key"]
    if cond in ("adapt", "ramp"):
        _need(isinstance(plan_path, str) and os.path.isabs(plan_path), "plan_path", "must be an absolute path")
        if cond == "adapt":
            _need(plan_key == ADAPT_PLAN_KEY, "plan_key", f"must be {ADAPT_PLAN_KEY!r} with cond adapt")
        else:
            _need(isinstance(plan_key, str) and plan_key != "", "plan_key", "must be a non-empty string")
    else:
        _need(plan_path is None, "plan_path", "must be null outside adapt and ramp")
        _need(plan_key is None, "plan_key", "must be null outside adapt and ramp")
    points = d["replay_points"]
    replay = None
    if cond == "replay":
        _need(isinstance(points, str), "replay_points", "must be a string with cond replay")
        try:
            replay = replay_check(points, T, steps)
        except ValueError as e:
            raise RunFileError(f"replay_points: {e}") from None
    else:
        _need(points is None, "replay_points", "must be null outside replay")
    k = d["start_shard"]
    _need(_is_int(k) and k >= 0, "start_shard", "must be an integer of at least 0")
    _need(k == 0 or cond in ("adapt", "bbar", "replay"), "start_shard", "must be 0 outside adapt, bbar and replay")
    check = d["check"]
    if d["purpose"] == "check":
        _check_check(check, cond, steps)
    else:
        _need(check is None, "check", "must be null with purpose production")
    values = None
    if cond in ("bbar", "replay"):
        values = bbar_values(T, steps)
        if cond == "bbar":
            _need(values["b_lo"] >= B_LO_MIN, "steps", f"b_lo of tokens / steps must be at least {B_LO_MIN}")
            # revision 1: with n_hi 0 every batch is b_lo, which S3._forced would refuse above B_HI_MAX
            top = values["b_hi"] if values["n_hi"] > 0 else values["b_lo"]
            _need(top <= B_HI_MAX, "steps", f"b_hi of tokens / steps (b_lo when n_hi is 0) must be at most {B_HI_MAX}")
    run_dir = d["run_dir"]
    _need(isinstance(run_dir, str) and os.path.isabs(run_dir), "run_dir", "must be an absolute path")
    _need(os.path.isdir(run_dir), "run_dir", "must be an existing folder")
    _need(not any(os.path.lexists(os.path.join(run_dir, n)) for n in RUN_DIR_NAMES), "run_dir",
          f"must hold none of {', '.join(RUN_DIR_NAMES)}")
    return Run(path=str(path.resolve()), sha256=sha, data=d, purpose=d["purpose"], run_id=d["run_id"], cond=cond,
               level=d["level"], mult=d["mult"], seed=seed, tokens=T, steps=steps, batch_tokens=B,
               plan_path=plan_path, plan_key=plan_key, replay_points=points, start_shard=k, run_dir=run_dir,
               check=check, stage=stage, copy=COPIES[stage], bbar_info=values, replay=replay)
