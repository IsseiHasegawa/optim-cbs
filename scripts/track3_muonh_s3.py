"""exp03 stream M stage 3 (spec 11-4a sec. 5.2, todo9.md stage 2 commits 2 and 3, decisions 89-108): the values,
schedules, data loader, probe driver and records of the stage-3 copy scripts/track3_sweep37_adapt.py, where the batch B
changes during training.

    MUONH_S3_MODE          adapt (Algorithm 1), simple (doubling at fixed fractions), fixed or forced (the check job)
    MUONH_S3_LEVEL         0929, 0950 or 0975: MuonH's mu (track3_muonh_hparams.LEVELS), the same at every B
    MUONH_S3_MULT          0500, 0707, 1000, 1414 or 2000: the multiplier of the matrix LR (track3_muonh_hparams.MULTS)
    MUONH_S3_TOKENS        T, a multiple of 13,107,200, at most 5,439,488,000 (decision 51)
    MUONH_S3_ESTIMATOR     adapt: muonh_up (R_l weights, decision 69) or s1_d0 (decision 55)
    MUONH_S3_PLAN          adapt, simple: the plan JSON; MUONH_S3_PLAN_KEY names its field, a decimal string: theta
                           (adapt) or t0 (simple). Theta is never an environment variable (the job's env goes to the
                           ledger and W&B, decisions 94, 96) and is held only by ProbeDriver (a private attribute)
    MUONH_S3_B             fixed: B, a multiple of 65,536 from 131,072 to 2,097,152; T a multiple of B
    MUONH_S3_FORCED        forced: <tokens>:<B>,..., tokens ascending from 0
    MUONH_S3_PROBE         on or off: on for adapt, off for simple and forced, either for fixed (off by default)
    MUONH_S3_NORMALIZE     on (default) or off (forced only): the gradient times B_1x / B_actual (decision 92)
    MUONH_S3_TRACE         0 (default) or 1 (forced only): per step the train loss, each group's update norm and lr in
                           s3_steps.jsonl, each tensor's squared gradient before and after the normalization in the
                           closed s3_trace.jsonl (decision 107)
    MUONH_CBS_DETERMINISM  keep or off_during_cbs, as stage 2's; SWEEP_OUT, SWEEP_RECORD, SWEEP_SAVE_STEPS (fixed only)
                           and SWEEP_SAVE_DIR as stage 2's
Any other MUONH_* or SWEEP_* variable, an argument or a world size other than 1 stops with SystemExit before training.

Rules (spec 11-4a sec. 3): matrix LR mult x 0.018 sqrt(B_sched / B_1x), aux LR lr_1x min(1, sqrt(B_sched / B_1x));
betas of Dang et al.'s rows at their B (dang at 1/4x, 1x, 2x, 4x; dang_interp at 1/2x, which is decision 15's
interpolation, not a value of Dang et al.), between the rows 1 - beta interpolated linearly in ln B, below 1/4x (only
the last step) the 1/4x row; eps, weight decay and cooldowns of the 1x row. The 1/2x row of track3_muonh_hparams holds
the digits shown, so the closed form here differs from it slightly at 1/2x (0.0127279 there, 0.01272792... here; embed
0.424264 and 0.42426407..., head 0.00441942 and 0.004419417..., scalar 0.0141421 and 0.01414213...), negligible beside
stage 2's fixed-batch curve. The probe: point k at the first step boundary with read >= k I (I = 131,072,000) and
read < T, block 2k - 1 (m = 2k); the batch after it B_k+1 = max(B(n_k / (theta^2 m_k)), B_k), from that boundary's step
on, only at points with 20 read > 3 T and 10 (T - read) >= T. The doublings of simple at tau_i = ceil((t0 + i d) T).

The parts that use torch (TokenLoader, AdaptRecorder, ProbeDriver) are made on first use (__getattr__), so that this
module and the ledger, which reads OPEN_KEYS_S3, import with the standard library only.
"""
import json
import math
import os
import re
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402

IMPORTED = time.perf_counter()  # the start of the copy's process, near enough: the copy imports this at its top
B1 = 524288
MB_TOKENS = 65536  # 64 sequences of 1,024 tokens, the copy's microbatch
B_MIN, B_MAX = 131072, 2097152  # decision 54: start at 1/4x, at most 4x
I_PROBE = 131_072_000  # decision 58
EVAL_TOKENS = 65_536_000
RECORD_TOKENS = 13_107_200  # decision 90: as the K rule's runs of stage 2
T_UNIT, T_MAX = 13_107_200, 5_439_488_000  # decision 51
D_SIMPLE = Fraction(192, 1000)  # decision 64
DOUBLINGS = 4
BIAS_FLAG = 1.01  # decision 98: flagged above 1.01 or below 1 / 1.01
DN_REL = 0.05  # sec. 10 E
DN_MIN = 50
DN_FIRST = 10
# The time job's t(B) in seconds (todo9.md, job 50010779, time_table.json SHA-256 90207c4a...2bcc)
T_STEP = {131072: 0.297, 262144: 0.561, 524288: 1.096, 1048576: 2.159, 2097152: 4.274}
TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"
MODES = ("adapt", "simple", "fixed", "forced")
ESTIMATORS = ("muonh_up", "s1_d0")
EMA_BETAS = (0.5, 0.9)  # decision 54: the B of these EMAs are recorded only
LEVELS, MULTS = HP.LEVELS, HP.MULTS
ROW_1X = HP.hparams("dang", B1)
ROWS = {131072: HP.hparams("dang", 131072), 262144: HP.hparams("dang_interp", 262144), B1: ROW_1X,
        1048576: HP.hparams("dang", 1048576), 2097152: HP.hparams("dang", 2097152)}
BETA_NOTE = ("1/2x (262144) is dang_interp, decision 15's interpolation of the 1/4x and 1x rows, not a value of Dang "
             "et al.; between the rows 1 - beta is interpolated linearly in ln B")
KNOWN_S3 = ("MUONH_S3_MODE", "MUONH_S3_LEVEL", "MUONH_S3_MULT", "MUONH_S3_ESTIMATOR", "MUONH_S3_TOKENS", "MUONH_S3_B",
            "MUONH_S3_FORCED", "MUONH_S3_PROBE", "MUONH_S3_NORMALIZE", "MUONH_S3_TRACE", "MUONH_S3_PLAN",
            "MUONH_S3_PLAN_KEY")
KNOWN_MUONH = KNOWN_S3 + ("MUONH_CBS_DETERMINISM",)
KNOWN_SWEEP = ("SWEEP_OUT", "SWEEP_RECORD", "SWEEP_SAVE_STEPS", "SWEEP_SAVE_DIR")
DECIMAL = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?")
MAGIC, VERSION, HEADER_BYTES = 20240520, 1, 256 * 4
# Sec. 6: the files under SWEEP_OUT
STEPS_FILE, ALG1_FILE, TRACE_FILE = "s3_steps.jsonl", "s3_alg1.jsonl", "s3_trace.jsonl"
SUMMARY_FILE, PLAN_REF_FILE, EVENTS_FILE = "s3_summary.json", "s3_plan_ref.json", "cbs_events.jsonl"
CLOSED_FILES_S3 = ("cbs_probe.jsonl", ALG1_FILE, "metrics.jsonl", TRACE_FILE, PLAN_REF_FILE, "s3_check_closed.json")

# Sec. 6: the fields the ledger and W&B may take from hparams.json, summary.json, s3_summary.json (and the check job's
# det_run_meta.json, decision 112), by name; no other field passes. Theta, the points' n and m and the plan's SHA-256
# are in none of these files.
OPEN_KEYS_S3 = tuple(sorted({
    # hparams.json
    "mode", "level", "level_beta", "mult", "mult_value", "tokens", "estimator", "plan_path", "plan_key", "t0",
    "batch_tokens", "forced", "probe", "normalize", "trace", "determinism", "start_batch", "row_1x", "beta_rows",
    "beta_note", "groups", "files",
    # summary.json
    "finished", "tokens_planned", "train_steps", "n_eval_points", "val_loss_all_finite", "final_val_loss",
    "last_eval_tokens", "shards", "shards_used", "group_names", "saves", "code_file", "code_sha256", "common_file",
    "common_sha256", "backend", "torch", "hostname", "start_time", "end_time",
    # s3_summary.json
    "n_probes", "probe_status", "n_usable", "n_batch_changes", "batch_change_steps", "radius_ok", "bias_flag",
    "bias_ratio_max", "bias_ratio_min", "probe_seconds_median", "probe_seconds_first", "eval_seconds_total",
    "eval_seconds_first", "n_evals", "start_seconds", "first_step_seconds", "dn", "dn_flag", "n_errors",
    # det_run_meta.json
    "target", "target_sha256", "seed", "deterministic", "cublas_workspace_config",
}))


# ----------------------------------------------------------------------------- the values (sec. 5.2)

def matrix_lr(B_sched, mult):
    return ROW_1X.muon_lr * mult * math.sqrt(B_sched / B1)


def aux_lrs(B_sched):
    """(embed, head, scalar) of the 1x row times min(1, sqrt(B_sched / B_1x))."""
    f = min(1.0, math.sqrt(B_sched / B1))
    return ROW_1X.adam_lr_embed * f, ROW_1X.adam_lr_head * f, ROW_1X.adam_lr_scalar * f


def betas(B):
    """(beta1, beta2) at B tokens: a row's own values at its B, between two rows 1 - beta linear in ln B, below 1/4x
    the 1/4x row (sec. 10 D: only the last step)."""
    if not isinstance(B, int) or isinstance(B, bool) or not 0 < B <= B_MAX:
        raise ValueError(f"B must be an integer in 1..{B_MAX}, not {B!r}")
    if B in ROWS:
        return ROWS[B].adam_beta1, ROWS[B].adam_beta2
    if B < B_MIN:
        return betas(B_MIN)
    lo, hi = max(b for b in ROWS if b < B), min(b for b in ROWS if b > B)
    f = (math.log(B) - math.log(lo)) / (math.log(hi) - math.log(lo))
    out = []
    for a, b in zip(betas(lo), betas(hi)):
        la, lb = math.log(1 - a), math.log(1 - b)
        out.append(1 - math.exp(la + (lb - la) * f))
    return tuple(out)


def eta_at(read, T, cooldown_frac):
    """The eta of the copy's set_hparams at read tokens: #37's expression with read / T for step / K."""
    progress = read / T
    if progress < 1 - cooldown_frac:
        return 1.0
    return (1 - progress) / cooldown_frac


def next_batch(n, m, theta, B_k):
    """min(4x, max(B_k, B(n / (theta^2 m)))), B(x) the multiple of 65,536 tokens at or above x sequences; B_k when n or
    m is not finite or m is None or not positive."""
    if not (finite(n) and finite(m) and m > 0):
        return B_k
    den = theta ** 2 * m
    x = n / den / 64 if den > 0 else math.inf
    if not math.isfinite(x):  # a positive n over a vanishing m (or theta^2 m below the smallest float): the cap
        return B_MAX
    return min(B_MAX, max(B_k, MB_TOKENS * math.ceil(x)))


def eligible(read, T):
    """Decisions 52, 53 in integers: after 15% of T and while the matrix LR multiplier is at least 0.1."""
    return 20 * read > 3 * T and 10 * (T - read) >= T


def simple_schedule(t0_text, T):
    """[tau_0 .. tau_3] in tokens: ceil((t0 + i 0.192) T), t0 the plan's decimal string, exact fractions."""
    t0 = Fraction(t0_text)
    return [math.ceil((t0 + i * D_SIMPLE) * T) for i in range(DOUBLINGS)]


def simple_next(read, T, done, taus):
    """At a step boundary with read tokens consumed: (the doublings now, done after); done is (the taus passed so far,
    stopped). A tau is met at the first boundary with read >= tau; there the batch doubles if 10 (T - read) >= T,
    otherwise it never doubles again. At read 0 every tau <= 0 is met (the doublings made from the start)."""
    i, stopped = done
    n = 0
    while i < len(taus) and read >= taus[i]:
        if not stopped and 10 * (T - read) >= T:
            n += 1
        else:
            stopped = True
        i += 1
    return n, (i, stopped)


def bias_ratio(beta_hist, t):
    """(1 - prod beta1) / (1 - beta1_t^t) sqrt((1 - beta2_t^t) / (1 - prod beta2)) over the first t entries of
    beta_hist [(beta1, beta2) per step]: fused AdamW's step over the one a bias correction of the betas used would
    give (eps ignored, decision 98)."""
    hist = beta_hist[:t]
    if len(hist) != t or t < 1:
        raise ValueError(f"{len(beta_hist)} steps of betas, t = {t}")
    p1, p2 = math.prod(b[0] for b in hist), math.prod(b[1] for b in hist)
    b1, b2 = hist[-1]
    return (1 - p1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - p2))


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def header_tokens(path):
    with open(path, "rb") as f:
        head = f.read(HEADER_BYTES)
    if len(head) < HEADER_BYTES:
        raise SystemExit(f"muonh_s3: {path} has {len(head)} header bytes, {HEADER_BYTES} expected")
    magic, version, tokens = struct.unpack("<3i", head[:12])
    if (magic, version) != (MAGIC, VERSION):
        raise SystemExit(f"muonh_s3: {path}: magic {magic}, version {version} ({MAGIC}, {VERSION} expected)")
    return tokens


def shard_bound(T, B_max, pattern=TRAIN_PATTERN):
    """The shards that T tokens can use at most, from the headers: a shard of n tokens gives at least n - B_max - 1
    of them, since the loader drops the rest when pos + B + 1 >= n. The dict has the fields that
    track3_sweep37_cbs.reserved reads (pattern, shards_used). SystemExit if the shards cannot hold T."""
    files = sorted(Path.cwd().glob(pattern))
    total = 0
    for used, path in enumerate(files, 1):
        total += header_tokens(path) - B_max - 1
        if total >= T:
            return dict(pattern=pattern, tokens=T, batch_tokens_max=B_max, shards_used=used,
                        shards_available=len(files))
    raise SystemExit(f"muonh_s3: {len(files)} shards match {pattern}; they do not hold {T} tokens at B {B_max}")


# ----------------------------------------------------------------------------- the settings (sec. 2)

@dataclass(frozen=True)
class Config:
    """The settings; never theta. sweep.Recorder reads out, record, save_steps and save_dir."""
    mode: str
    level: str
    mult: str
    tokens: int
    estimator: str | None
    plan: str | None
    plan_key: str | None
    t0: str | None  # simple: the plan's t0, which people may see (decision 94)
    batch: int | None
    forced: tuple
    probe: bool
    normalize: bool
    trace: bool
    determinism: str
    record: bool
    out: str
    save_steps: tuple = ()
    save_dir: str | None = None


def _int(env, name, required=True):
    text = env.get(name)
    if text is None:
        if required:
            raise SystemExit(f"muonh_s3: {name} is required")
        return None
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise SystemExit(f"muonh_s3: {name} must be a positive integer, not {text!r}")
    return int(text)


def _choice(env, name, choices, default):
    text = env.get(name, default)
    if text not in choices:
        raise SystemExit(f"muonh_s3: {name} must be one of {', '.join(choices)}, not {text!r}")
    return text


def _batch(B, what):
    if B % MB_TOKENS or not B_MIN <= B <= B_MAX:
        raise SystemExit(f"muonh_s3: {what} {B} is not a multiple of {MB_TOKENS} from {B_MIN} to {B_MAX}")
    return B


def plan_value(path, key):
    """The decimal string at key in the plan JSON. SystemExit names the path, the key and what is wrong, never the
    value or the file's content (decisions 94, 108)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"muonh_s3: the plan {path} cannot be read ({type(e).__name__})") from None
    if not isinstance(data, dict) or key not in data:
        raise SystemExit(f"muonh_s3: the plan {path} has no field {key!r}")
    text = data[key]
    if not isinstance(text, str) or not DECIMAL.fullmatch(text):
        raise SystemExit(f"muonh_s3: the field {key!r} of the plan {path} is not a decimal string")
    return text


def _forced(text, T):
    if not re.fullmatch(r"0:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*", text):
        raise SystemExit(f"muonh_s3: MUONH_S3_FORCED must be <tokens>:<B>,... starting with 0:, not {text!r}")
    points = tuple((int(a), int(b)) for a, b in (x.split(":") for x in text.split(",")))
    for (a, _), (c, _) in zip(points, points[1:]):
        if not a < c:
            raise SystemExit(f"muonh_s3: the tokens of MUONH_S3_FORCED are not ascending: {text}")
    if points[-1][0] >= T:
        raise SystemExit(f"muonh_s3: MUONH_S3_FORCED has a point at {points[-1][0]} tokens, not below T {T}")
    for _, B in points:
        _batch(B, "a batch of MUONH_S3_FORCED")
    return points


def _save_settings(env, mode, K):
    text, save_dir = env.get("SWEEP_SAVE_STEPS"), env.get("SWEEP_SAVE_DIR")
    if text is None:
        if save_dir is not None:
            raise SystemExit("muonh_s3: SWEEP_SAVE_DIR is given without SWEEP_SAVE_STEPS")
        return (), None
    if mode != "fixed":
        raise SystemExit("muonh_s3: SWEEP_SAVE_STEPS is for MUONH_S3_MODE=fixed only (the steps of a fixed B)")
    if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", text):
        raise SystemExit(f"muonh_s3: SWEEP_SAVE_STEPS must be comma-separated positive integers, not {text!r}")
    steps = [int(x) for x in text.split(",")]
    if len(set(steps)) != len(steps) or steps != sorted(steps) or steps[-1] > K:
        raise SystemExit(f"muonh_s3: SWEEP_SAVE_STEPS must be ascending, without duplicates, in 1..{K}: {text}")
    if not save_dir:
        raise SystemExit("muonh_s3: SWEEP_SAVE_DIR is required with SWEEP_SAVE_STEPS")
    if os.path.lexists(save_dir):
        raise SystemExit(f"muonh_s3: SWEEP_SAVE_DIR {save_dir} exists; it is not reused")
    return tuple(steps), save_dir


def load_config(env=None, argv=None):
    """The settings of sec. 2 (theta is read only to check it, and dropped); SystemExit before anything is built."""
    env = os.environ if env is None else env
    argv = sys.argv if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(f"muonh_s3: the code takes no arguments (the settings are variables), got {argv[1:]}")
    unknown = sorted(k for k in env if (k.startswith("MUONH_") and k not in KNOWN_MUONH)
                     or (k.startswith("SWEEP_") and k not in KNOWN_SWEEP))
    if unknown:
        raise SystemExit(f"muonh_s3: unknown variables {unknown} (known: {', '.join(KNOWN_MUONH + KNOWN_SWEEP)})")
    mode = _choice(env, "MUONH_S3_MODE", MODES, None)
    level = _choice(env, "MUONH_S3_LEVEL", tuple(LEVELS), None)
    mult = _choice(env, "MUONH_S3_MULT", tuple(MULTS), None)
    T = _int(env, "MUONH_S3_TOKENS")
    if T % T_UNIT or T > T_MAX:
        raise SystemExit(f"muonh_s3: MUONH_S3_TOKENS {T} is not a multiple of {T_UNIT} up to {T_MAX}")
    allowed = dict(MUONH_S3_ESTIMATOR=("adapt",), MUONH_S3_PLAN=("adapt", "simple"),
                   MUONH_S3_PLAN_KEY=("adapt", "simple"), MUONH_S3_B=("fixed",), MUONH_S3_FORCED=("forced",))
    for name, modes in allowed.items():
        if (name in env) != (mode in modes):
            raise SystemExit(f"muonh_s3: {name} is {'required' if mode in modes else 'refused'} with mode {mode}")
    estimator = _choice(env, "MUONH_S3_ESTIMATOR", ESTIMATORS, None) if mode == "adapt" else None
    plan = key = t0 = None
    if mode in ("adapt", "simple"):
        plan, key = env["MUONH_S3_PLAN"], env["MUONH_S3_PLAN_KEY"]
        text = plan_value(plan, key)
        if mode == "simple":
            t0 = text
        elif not Fraction(text) > 0:
            raise SystemExit(f"muonh_s3: the field {key!r} of the plan {plan} is not positive")
        del text  # theta goes to ProbeDriver only, which reads the plan again
    B = _batch(_int(env, "MUONH_S3_B"), "MUONH_S3_B") if mode == "fixed" else None
    if B is not None and T % B:
        raise SystemExit(f"muonh_s3: MUONH_S3_TOKENS {T} is not a multiple of MUONH_S3_B {B}")
    forced = _forced(env["MUONH_S3_FORCED"], T) if mode == "forced" else ()
    probe = _choice(env, "MUONH_S3_PROBE", ("on", "off"), "on" if mode == "adapt" else "off") == "on"
    if (mode == "adapt" and not probe) or (mode in ("simple", "forced") and probe):
        raise SystemExit(f"muonh_s3: MUONH_S3_PROBE must be {'on' if mode == 'adapt' else 'off'} with mode {mode}")
    normalize = _choice(env, "MUONH_S3_NORMALIZE", ("on", "off"), "on") == "on"
    trace = _choice(env, "MUONH_S3_TRACE", ("0", "1"), "0") == "1"
    if (not normalize or trace) and mode != "forced":
        raise SystemExit("muonh_s3: MUONH_S3_NORMALIZE=off and MUONH_S3_TRACE=1 are for mode forced only")
    det = _choice(env, "MUONH_CBS_DETERMINISM", ("keep", "off_during_cbs"), "keep")
    record = _choice(env, "SWEEP_RECORD", ("0", "1"), "1") == "1"
    out = env.get("SWEEP_OUT", str(Path.cwd() / "sweep"))
    if not out:
        raise SystemExit("muonh_s3: SWEEP_OUT is empty")
    if os.path.lexists(out):
        raise SystemExit(f"muonh_s3: SWEEP_OUT {out} exists; it is not reused")
    save, save_dir = _save_settings(env, mode, T // B if B else 0)
    return Config(mode, level, mult, T, estimator, plan, key, t0, B, forced, probe, normalize, trace, det, record, out,
                  save, save_dir)


def start_batch(cfg):
    """B_sched of step 0: fixed B, forced's first, 1/4x doubled by the taus <= 0 (simple), 1/4x (adapt)."""
    if cfg.mode == "fixed":
        return cfg.batch
    if cfg.mode == "forced":
        return cfg.forced[0][1]
    if cfg.mode == "simple":
        n, _ = simple_next(0, cfg.tokens, (0, False), simple_schedule(cfg.t0, cfg.tokens))
        return B_MIN * 2 ** n
    return B_MIN


def save_steps(cfg):
    return set(cfg.save_steps)


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_files():
    return dict(s3_file=str(Path(__file__).resolve()), s3_sha256=sha256_file(__file__),
                composite_file=str(Path(COMP.__file__).resolve()), composite_sha256=sha256_file(COMP.__file__),
                table_file=str(Path(HP.__file__).resolve()), table_sha256=sha256_file(HP.__file__))


def config_line(cfg):
    """One log line: the settings (never theta) and the SHA-256 of this module, the composite and the table."""
    return "muonh_s3_config: " + json.dumps(dict(config=asdict(cfg), **code_files()), sort_keys=True)


def hparams_record(cfg, groups, files):
    """hparams.json (D8): the settings, the plan's path and key (its SHA-256 is in the closed s3_plan_ref.json,
    decision 108), t0 for simple, the groups at the start and the SHA-256 of the function files; never theta."""
    return dict(mode=cfg.mode, level=cfg.level, level_beta=LEVELS[cfg.level], mult=cfg.mult,
                mult_value=MULTS[cfg.mult], tokens=cfg.tokens, estimator=cfg.estimator, plan_path=cfg.plan,
                plan_key=cfg.plan_key, t0=cfg.t0, batch_tokens=cfg.batch, forced=[list(x) for x in cfg.forced],
                probe=cfg.probe, normalize=cfg.normalize, trace=cfg.trace, determinism=cfg.determinism,
                start_batch=start_batch(cfg), row_1x=ROW_1X._asdict(),
                beta_rows={str(b): [r.adam_beta1, r.adam_beta2] for b, r in ROWS.items()}, beta_note=BETA_NOTE,
                groups=groups, files=files)


def open_fields(record):
    """The fields of one of the open files that OPEN_KEYS_S3 lets through, the others dropped."""
    return {k: v for k, v in record.items() if k in OPEN_KEYS_S3}


class TokenPoints:
    """Points every `interval` tokens: at read 0, at the first boundary with read >= m interval (read < T), and at
    read T if `end`. due() is asked once per boundary, in order."""

    def __init__(self, T, interval, end):
        self.T, self.interval, self.end, self.next = T, interval, end, 1

    def due(self, read):
        if read == self.T:
            return self.end
        if read == 0:
            return True
        if read >= self.next * self.interval:
            self.next = read // self.interval + 1
            return True
        return False


def dn_compare(rows, excluded):
    """Sec. 10 E: per interval of one B_actual, the median of Delta_n = T_n - T_n-1 (the console clock) over its steps
    without n <= 10 and the excluded ones, against the time table's t(B): flagged when they differ by more than 5% with
    at least 50 steps left; t(B) is None for a B outside the table."""
    out, prev, deltas = [], 0.0, []
    for r in rows:
        deltas.append((r["step"], r["B_actual"], r["clock_s"] - prev))
        prev = r["clock_s"]
    i = 0
    while i < len(deltas):
        j = i
        while j < len(deltas) and deltas[j][1] == deltas[i][1]:
            j += 1
        B = deltas[i][1]
        kept = [d for s, _, d in deltas[i:j] if s + 1 > DN_FIRST and s not in excluded]
        med = statistics.median(kept) if kept else None
        t = T_STEP.get(B)
        rel = None if med is None or t is None else med / t - 1
        out.append(dict(B=B, first_step=deltas[i][0], last_step=deltas[j - 1][0], n_steps=j - i, n_kept=len(kept),
                        median_s=med, t_table_s=t, rel_diff=rel,
                        flag=rel is not None and len(kept) >= DN_MIN and abs(rel) > DN_REL))
        i = j
    return out


# ----------------------------------------------------------------------------- the parts that use torch

TORCH_PARTS = ("TokenLoader", "AdaptRecorder", "ProbeDriver")


def __getattr__(name):
    if name in TORCH_PARTS:
        _torch_parts()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _torch_parts():
    """Defines TORCH_PARTS in this module, once."""
    if all(name in globals() for name in TORCH_PARTS):
        return
    import atexit
    import socket
    from collections import Counter

    import torch

    import track3_cbs_estimators as E
    import track3_cbs_probe as P
    import track3_sweep37_cbs as cbs
    import track3_sweep_common as sweep

    class TokenLoader:
        """The training's batches of B tokens by the rule of #37's distributed_data_generator at world size 1 (the
        files in name order through cbs.guard_train_files; when pos + B + 1 >= the shard's tokens the rest is dropped
        and the next shard is loaded; inputs int32 and targets int64), with B given per call: with one B it yields the
        same batches. position() is D7's data_position; read and batches count the tokens and batches given."""

        def __init__(self, pattern, load_shard, seq_len=1024, device="cuda"):
            self.files = sorted(Path.cwd().glob(pattern))
            self.load_shard, self.seq_len, self.device = load_shard, seq_len, device
            self._iter = self.tokens = None
            self.index, self.pos, self.read, self.batches = 0, 0, 0, 0
            self.used = []  # per shard loaded: index, file, header tokens and the position where it was left

        def _load(self):
            try:
                path = next(self._iter)
            except StopIteration:
                raise RuntimeError(f"muonh_s3: the {len(self.files)} training shards ran out") from None
            self.tokens, self.pos = self.load_shard(path), 0
            self.used.append(dict(index=self.files.index(path), file=str(path), tokens=len(self.tokens), left_at=0))

        def next(self, B):
            if self._iter is None:
                self._iter = iter(cbs.guard_train_files(self.files))
                self._load()
            elif self.pos + B + 1 >= len(self.tokens):
                self._load()
            buf = self.tokens[self.pos:][:B + 1]
            inputs = buf[:-1].to(device=self.device, dtype=torch.int32, non_blocking=True)
            targets = buf[1:].to(device=self.device, dtype=torch.int64, non_blocking=True)
            self.pos += B
            self.index = self.used[-1]["index"]
            self.used[-1]["left_at"] = self.pos
            self.read += B
            self.batches += 1
            return inputs.view(-1, self.seq_len), targets.view(-1, self.seq_len)

        def position(self):
            """The shard (index in name order, file) of the last batch and the position after it; shard 0 at 0
            before any batch."""
            return dict(shard=self.index, file=str(self.files[self.index]), pos=self.pos)

    class AdaptRecorder(sweep.Recorder):
        """sweep.Recorder with tokens = read, batch_tokens = B_actual and train_loss_batch over B_actual (D7); the
        saves' data_position, the steps and the tokens from the TokenLoader; summary.json of sec. 6. eval and
        after_step take read (and B_actual)."""

        def __init__(self, cfg, optimizers, loader, print0):
            super().__init__(cfg, optimizers, None, None, None, [], [], print0)
            self.loader = loader

        def eval(self, step, val_loss, training_time, read):
            if self.rank != 0:
                return
            v = float(val_loss)
            self.evals.append((step, read, v))
            self._write(dict(kind="eval", step=step, tokens=read, val_loss=v, train_time_s=float(training_time)))

        def after_step(self, step, read, B_actual):
            if self.rank != 0 or not self.cfg.record:
                return
            update = {}
            for (name, g), copies in zip(self.groups, self._copies):
                sq = sum((p.detach().float() - c.float()).square().sum() for p, c in zip(g["params"], copies))
                update[name] = math.sqrt(float(sq))
            self._write(dict(kind="grad", step=step, tokens=read, batch_tokens=B_actual,
                             first_mb_tokens=sweep.MB_TOKENS,
                             first_mb_sqsum={k: float(v) for k, v in self._first.items()},
                             batch_sqsum={k: float(v) for k, v in self._batch.items()}, update_norm=update,
                             train_loss_first_mb=float(self._first_loss) / sweep.MB_TOKENS,
                             train_loss_batch=float(self._loss) / B_actual))
            self._first = self._first_loss = self._loss = self._batch = self._copies = None

        def save(self, step, model):
            if self.rank != 0:
                return
            t = time.perf_counter()
            path = self.save_dir / f"step{step:06d}.pt"
            if os.path.lexists(path):
                raise SystemExit(f"muonh_s3: {path} exists; it is not replaced")
            payload = dict(step=step, model=model.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
                           data_position=self.loader.position(), config=asdict(self.cfg),
                           batch_tokens=self.cfg.batch, tokens=self.loader.read, code_sha256=self.files["code_sha256"],
                           common_sha256=self.files["common_sha256"], torch=str(torch.__version__),
                           saved_at=sweep.now_text())
            tmp = path.with_name(f".{path.name}.tmp")
            made = False
            try:
                with open(tmp, "xb") as f:
                    made = True
                    torch.save(payload, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            except BaseException:
                if made:
                    tmp.unlink(missing_ok=True)
                raise
            row = dict(kind="save", step=step, path=str(path.resolve()), bytes=path.stat().st_size,
                       sha256=sweep.sha256_file(path))
            row["seconds"] = time.perf_counter() - t
            self.saves.append(row)
            self._write(row)

        def summary(self, finished):
            final = [v for _, r, v in self.evals if r == self.cfg.tokens]
            return dict(
                finished=finished, mode=self.cfg.mode, tokens_planned=self.cfg.tokens, tokens=self.loader.read,
                train_steps=self.loader.batches, n_eval_points=len(self.evals),
                val_loss_all_finite=all(math.isfinite(v) for _, _, v in self.evals),
                final_val_loss=final[0] if final else None,
                last_eval_tokens=self.evals[-1][1] if self.evals else None,
                shards=self.loader.used, shards_used=len(self.loader.used), group_names=self.names, saves=self.saves,
                **self.files, backend=sweep.backend_settings(), torch=torch.__version__,
                hostname=socket.gethostname(), start_time=self.start_time, end_time=sweep.now_text())

    class ProbeDriver:
        """The probe's schedule, the R_l composite, the batch of each step (adapt, simple, fixed, forced) and the
        records s3_steps.jsonl, cbs_events.jsonl, s3_summary.json (open) and cbs_probe.jsonl, s3_alg1.jsonl,
        s3_trace.jsonl, s3_plan_ref.json (closed). Built after the optimizers (SystemExit on a wrong setting or the
        radius check before step 0); per boundary eval_due(read) and, before a step, before_step(step, read), which
        returns B_sched, and record_due(read); per step after_step(...); finish() at the end. The probe calls
        record_probe as track3_sweep37_cbs.Hooks.before_step does, with a tracker of beta 0 for record (C) only;
        the batch comes from next_batch and eligible (sec. 10 F). Theta stays in a private attribute and is never
        written. seq_len, probe_seqs and probe_mb_seq are changed by the tests only."""

        def __init__(self, cfg, model, optimizers, res, *, out, print0, load_shard, seq_len=E.SEQ,
                     probe_seqs=P.PROBE_SEQS, probe_mb_seq=P.PROBE_MB_SEQ):
            self.cfg, self.model, self.optimizers, self.res = cfg, model, optimizers, res
            self.T, self.print0, self.load_shard = cfg.tokens, print0, load_shard
            self.seq_len, self.probe_seqs, self.probe_mb_seq = seq_len, probe_seqs, probe_mb_seq
            self.rank, world = cbs._rank_world()
            if world != 1:
                raise SystemExit(f"muonh_s3: stage 3 runs at world size 1, not {world}")
            named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
            if len(named) != cbs.N_MATRICES:
                raise SystemExit(f"muonh_s3: the model has {len(named)} matrices in its blocks, {cbs.N_MATRICES} "
                                 "expected")
            muonh = [o for o in optimizers if type(o).__name__ == "MuonH"]
            if len(muonh) != 1 or len(muonh[0].param_groups) != 1:
                raise SystemExit("muonh_s3: one MuonH optimizer with one param group expected")
            group = muonh[0].param_groups[0]
            if len(group["params"]) != cbs.N_MATRICES or set(group["params"]) != {p for _, p in named}:
                raise SystemExit("muonh_s3: MuonH's params are not the 72 matrices of the blocks")
            self.names, self.params = [n for n, _ in named], [p for _, p in named]
            self.mu, self.matrix_cf = group["mu"], group["cooldown_frac"]
            self.all_named = list(model.named_parameters())
            self.group_names = sweep.group_names(optimizers)
            self.groups = [(name, g) for row, o in zip(self.group_names, optimizers)
                           for name, g in zip(row, o.param_groups)]
            self.k_max = (self.T - 1) // I_PROBE if cfg.probe else 0
            if cfg.probe:
                if (res["seqs"], res["seq_len"]) != (probe_seqs, seq_len):
                    raise SystemExit(f"muonh_s3: the blocks are of {res['seqs']} x {res['seq_len']} tokens, the probe "
                                     f"reads {probe_seqs} x {seq_len}")
                if 2 * self.k_max - 1 > len(res["blocks"]):
                    raise SystemExit(f"muonh_s3: the last probe needs block {2 * self.k_max - 1}, there are "
                                     f"{len(res['blocks'])}")
            self.__theta = float(plan_value(cfg.plan, cfg.plan_key)) if cfg.mode == "adapt" else None
            self.tracker = E.Alg1Tracker(P.PROBE_KEYS, 0, 0)
            self.B = B_MIN if cfg.mode in ("adapt", "simple") else start_batch(cfg)
            self.taus = simple_schedule(cfg.t0, self.T) if cfg.mode == "simple" else []
            self.simple_done = (0, False)
            self.forced_next = 0
            self.k_next = 1
            self.ema = {b: dict(N=None, M=None, B=B_MIN) for b in EMA_BETAS}
            self.evals = TokenPoints(self.T, EVAL_TOKENS, True)
            self.records = TokenPoints(self.T, RECORD_TOKENS, False)
            self.eval_steps, self.record_steps, self.probe_steps, self.change_steps = set(), set(), set(), []
            self.eval_seconds, self._eval_open = [], None
            self.steps, self.prev_B = [], None
            self.beta_products, self.t = (1.0, 1.0), 0
            self.bias_max = self.bias_min = None
            self.probe_done, self.n_usable, self.radius_ok = [], 0, True
            self.start_seconds = None
            self.errors = []
            self._trace_loss = self._trace_before = self._trace_after = self._trace_copies = self._trace_lr = None
            self.finished = False
            self.start_time = sweep.now_text()
            if self.rank != 0:
                return
            self.out = Path(out)
            self.files = {}
            for name, on in ((EVENTS_FILE, True), (STEPS_FILE, True), (ALG1_FILE, cfg.probe), (TRACE_FILE, cfg.trace)):
                if on:
                    self.files[name] = open(self.out / name, "x")
            self.recorder = P.ProbeRecorder(self.out, P.PROBE_FILE) if cfg.probe else None
            if cfg.plan:
                with open(self.out / PLAN_REF_FILE, "x") as f:
                    f.write(json.dumps(dict(plan_path=str(Path(cfg.plan).resolve()), plan_key=cfg.plan_key,
                                            plan_sha256=sha256_file(cfg.plan))) + "\n")
            atexit.register(self._at_exit)
            self.w_first = self._norms()
            ok, off = COMP.radius_check(self.names, self.w_first)
            self._event(dict(kind="radius", step=0, when="before step 0", names=self.names,
                             shapes=[list(p.shape) for p in self.params], w_frob=self.w_first, radius_ok=ok))
            if not ok:
                raise SystemExit(f"muonh_s3: the radii of {off} matrices are not #37's ratios within 1% (a name taken "
                                 "for another?); nothing is trained (spec 11-4a sec. 10 G)")
            if cfg.trace:
                self._line(TRACE_FILE, dict(kind="names", names=[n for n, _ in self.all_named]))
            self._say(f"mode {cfg.mode}, probes {self.k_max}, reserved shards {res['first_index']}.."
                      f"{res['shards'][-1]['index']}, {len(res['blocks'])} blocks")

        # -------------------------------------------------------------- small parts

        def _norms(self):
            """|W_l|_F of the 72 matrices in float64, as Hooks._norms (read only)."""
            with torch.no_grad():
                return torch.stack([p.detach().to(torch.float64).norm() for p in self.params]).tolist()

        def _line(self, name, row):
            try:
                self.files[name].write(json.dumps(row) + "\n")
                self.files[name].flush()
            except Exception as e:  # noqa: BLE001 - recorded, never stops the training
                self.errors.append(f"{name} not written: {cbs._error(e)}")

        def _event(self, row):
            self._line(EVENTS_FILE, row)

        def _say(self, text):
            """Status, point, block and seconds only: theta and the points' n and m never go to the log or console."""
            try:
                self.print0(f"muonh_s3: {text}", console=True)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"print: {cbs._error(e)}")

        def _close_eval(self):
            if self._eval_open is not None:
                self.eval_seconds.append(time.perf_counter() - self._eval_open)
                self._eval_open = None

        # -------------------------------------------------------------- per boundary

        def eval_due(self, read, step):
            due = self.evals.due(read)
            if due:
                self.eval_steps.add(step)
                self._eval_open = time.perf_counter()  # closed at the next call: the eval, and a save if any
            return due

        def record_due(self, read, step):
            due = self.records.due(read)
            if due:
                self.record_steps.add(step)
            return due

        def before_step(self, step, read):
            """At the boundary before step `step` (read tokens consumed, every p.grad None): the probe if due, then
            the batch of this step, B_sched."""
            self._close_eval()
            if self.start_seconds is None:
                self.start_seconds = time.perf_counter() - IMPORTED
            if self.cfg.probe and self.k_next * I_PROBE <= read < self.T:
                self.probe_steps.add(step)
                self._probe(step, read, self.k_next)
                self.k_next += 1
            if self.cfg.mode == "forced":
                points = self.cfg.forced
                while self.forced_next < len(points) and points[self.forced_next][0] <= read:
                    self.B = points[self.forced_next][1]
                    self.forced_next += 1
            elif self.cfg.mode == "simple":
                n, self.simple_done = simple_next(read, self.T, self.simple_done, self.taus)
                self.B *= 2 ** n
            if self.prev_B is not None and self.B != self.prev_B:
                self.change_steps.append(step)
            self.prev_B = self.B
            return self.B

        def _probe(self, step, read, k):
            t0 = time.perf_counter()
            m = 2 * k
            eta = eta_at(read, self.T, self.matrix_cf)
            row = dict(kind="probe_step", step=step, m=m, block=m - 1)
            out = None
            if self.rank == 0:
                try:
                    data = P.probe_data(self.load_shard, self.res["blocks"], m, seqs=self.probe_seqs,
                                        seq_len=self.seq_len)
                    with cbs.cbs_determinism(self.cfg.determinism, row):
                        out = self.recorder.record_probe(
                            self.model, self.params, self.names, self.tracker, data, step=step, tokens=read, m=m,
                            lr_mult=eta, weights=self.params, beta=self.mu, K=step + 1, mb_seq=self.probe_mb_seq,
                            k=1)
                    row.update(status=out["status"], first_call=out.get("first_call"))
                except Exception as e:  # noqa: BLE001 - recorded, never stops the training
                    row.update(status="error", error=cbs._error(e))
                try:
                    row["w_frob"] = self._norms()
                except Exception as e:  # noqa: BLE001
                    row["w_frob"], row["w_frob_error"] = None, cbs._error(e)
                row["seconds"] = time.perf_counter() - t0
                self._event(row)
                self._say(f"probe step {step} m {m} block {m - 1} {row['status']} {row['seconds']:.3f}s")
            sec = (out or {}).get("seconds")
            self.probe_done.append(dict(step=step, status=row.get("status"), first_call=row.get("first_call"),
                                        seconds=sec.get("total") if isinstance(sec, dict) else None))
            self._alg1(step, read, k, m, row, out)

        def _terms(self, row, out):
            """(the estimator terms {key: (n, m, note)} of muonh_up (R_l) and s1_d0, radius ok, w_frob's source)."""
            w = row.get("w_frob")
            ok, _ = COMP.radius_check(self.names, w if w is not None else self.w_first)
            terms = {}
            if out is not None and out.get("matrices") is not None and out.get("alg1_terms") is not None:
                terms.update(COMP.alg1_terms_R(out, w, self.w_first))
                terms["s1_d0"] = COMP.s1_d0_terms(out)
            return terms, ok, "probe" if w is not None else "step 0"

        def _alg1(self, step, read, k, m, row, out):
            """One line of s3_alg1.jsonl and, for adapt, the batch after point k (from this step on)."""
            alg = dict(kind="s3_alg1", k=k, step=step, read=read, m=m, block=m - 1, eligible=eligible(read, self.T),
                       point_status=row.get("status"), B_before=self.B)
            try:
                terms, ok, source = self._terms(row, out)
                self.radius_ok = self.radius_ok and ok
                point = []
                if row.get("status") in ("invalid", "error"):
                    point.append(row["status"])
                if not 20 * read > 3 * self.T:
                    point.append("warm-up")
                if not 10 * (self.T - read) >= self.T:
                    point.append("lr floor")
                if not ok:
                    point.append("radius")
                for key in ESTIMATORS:
                    n, mm, note = terms.get(key, (None, None, None))
                    why = list(point)
                    if key not in terms:
                        why.append("no terms")
                    else:
                        if not finite(n):
                            why.append("n not finite")
                        if not (finite(mm) and mm > 0):
                            why.append("m <= 0 or not finite")
                    alg[key] = dict(n=n, m=mm, note=note, status="no_estimate" if why else "ok", reasons=why)
                alg.update(radius_ok=ok, w_frob_from=source)
                alg["record_c"] = None if out is None else {
                    key: {x: a.get(x) for x in ("n", "m", "status")} for key, a in (out.get("alg1") or {}).items()}
                used = self.cfg.mode == "adapt" and alg[self.cfg.estimator]["status"] == "ok"
                alg.update(drive=self.cfg.estimator, used=used)
                if self.cfg.mode == "adapt":
                    est = alg[self.cfg.estimator]
                    nxt = {"0": next_batch(est["n"], est["m"], self.__theta, self.B) if used else self.B}
                    for b in EMA_BETAS:
                        st = self.ema[b]
                        if used:
                            if st["N"] is None:
                                st["N"], st["M"] = est["n"], est["m"]
                            else:
                                st["N"] = b * st["N"] + (1 - b) * est["n"]
                                st["M"] = b * st["M"] + (1 - b) * est["m"]
                            st["B"] = next_batch(st["N"], st["M"], self.__theta, st["B"])
                        nxt[str(b)] = st["B"]
                    alg["B_next"] = nxt
                    self.n_usable += used
                    self.B = nxt["0"]
            except Exception as e:  # noqa: BLE001 - recorded, never stops the training; the batch stays
                alg["error"] = cbs._error(e)
                self.errors.append(f"s3_alg1 step {step}: {cbs._error(e)}")
            if self.rank == 0:
                self._line(ALG1_FILE, alg)

        # -------------------------------------------------------------- the trace (TRACE=1)

        def trace_loss(self, loss):
            if self.cfg.trace:
                loss = loss.detach()
                self._trace_loss = loss if self._trace_loss is None else self._trace_loss + loss

        def _sqsums(self):
            """Each tensor's sum of g^2 in float32 (decision 107), a zero in place of a p.grad that is None."""
            device = self.params[0].device
            return ([torch.zeros((), device=device) if p.grad is None else p.grad.float().pow(2).sum()
                     for _, p in self.all_named], [p.grad is None for _, p in self.all_named])

        def trace_before(self):
            """Right after rec.full_batch: before the normalization."""
            if self.cfg.trace:
                self._trace_before = self._sqsums()

        def trace_after(self):
            """Right before opt.step(): after the normalization (MuonH's grad.lerp_ overwrites p.grad in opt.step)."""
            if self.cfg.trace:
                self._trace_after = self._sqsums()
                self._trace_copies = [[p.detach().clone() for p in g["params"]] for _, g in self.groups]
                self._trace_lr = {name: g["lr"] for name, g in self.groups}

        def _trace_step(self, step, B_actual, scale):
            """The squared sums before and after, the update norms and the loss read from the GPU at once."""
            (before, none_b), (after, none_a) = self._trace_before, self._trace_after
            upd = [sum((p.detach().float() - c.float()).square().sum() for p, c in zip(g["params"], copies))
                   for (_, g), copies in zip(self.groups, self._trace_copies)]
            vals = torch.cat([torch.stack(before), torch.stack(after), torch.stack(upd),
                              self._trace_loss.float().reshape(1)]).to(torch.float64).cpu().tolist()
            L = len(self.all_named)
            b, a, u, loss = vals[:L], vals[L:2 * L], vals[2 * L:2 * L + len(upd)], vals[-1]
            sq = {name: None if none_b[i] or none_a[i] else [b[i], a[i]]
                  for i, (name, _) in enumerate(self.all_named)}
            self._line(TRACE_FILE, dict(kind="trace", step=step, B_actual=B_actual, grad_scale=scale, sq=sq))
            out = dict(train_loss=loss / B_actual, update_norm={name: math.sqrt(x) for (name, _), x in
                                                                zip(self.groups, u)}, lr=self._trace_lr)
            self._trace_loss = self._trace_before = self._trace_after = self._trace_copies = self._trace_lr = None
            return out

        # -------------------------------------------------------------- per step

        def after_step(self, step, read, B_sched, B_actual, clock_s):
            """One line of s3_steps.jsonl after the update of step `step` (clock_s: the console's clock)."""
            beta1, beta2 = betas(B_actual)
            self.t += 1
            self.beta_products = (self.beta_products[0] * beta1, self.beta_products[1] * beta2)
            p1, p2 = self.beta_products
            ratio = (1 - p1) / (1 - beta1 ** self.t) * math.sqrt((1 - beta2 ** self.t) / (1 - p2))
            self.bias_max = ratio if self.bias_max is None else max(self.bias_max, ratio)
            self.bias_min = ratio if self.bias_min is None else min(self.bias_min, ratio)
            scale = B1 / B_actual if self.cfg.normalize and B_actual != B1 else 1.0
            row = dict(step=step, read=read, B_sched=B_sched, B_actual=B_actual,
                       eta=eta_at(read, self.T, self.matrix_cf), betas=[beta1, beta2], grad_scale=scale,
                       bias_ratio=ratio, clock_s=clock_s, wall=time.time())
            if self.cfg.trace and self.rank == 0:
                try:
                    row.update(self._trace_step(step, B_actual, scale))
                except Exception as e:  # noqa: BLE001 - recorded, never stops the training
                    self.errors.append(f"trace step {step}: {cbs._error(e)}")
            self.steps.append(dict(step=step, B_actual=B_actual, clock_s=clock_s))
            if self.rank == 0:
                self._line(STEPS_FILE, row)

        # -------------------------------------------------------------- the end

        def summary(self, finished):
            probes = self.probe_done
            excluded = set(self.eval_steps) | set(self.record_steps)
            for s in list(self.probe_steps) + self.change_steps:
                excluded |= {s, s + 1}
            dn = dn_compare(self.steps, excluded)
            secs = [p["seconds"] for p in probes if p["first_call"] is False and p["seconds"] is not None]
            return dict(
                finished=finished, mode=self.cfg.mode, tokens_planned=self.T, train_steps=len(self.steps),
                n_probes=len(probes),
                probe_status={s: dict(Counter(p["status"] for p in probes)).get(s, 0)
                              for s in ("ok", "invalid", "no_estimate", "error")},
                n_usable=self.n_usable, n_batch_changes=len(self.change_steps),
                batch_change_steps=self.change_steps, radius_ok=self.radius_ok,
                bias_flag="yes" if self.bias_max is not None and (self.bias_max > BIAS_FLAG
                                                                  or self.bias_min < 1 / BIAS_FLAG) else "no",
                bias_ratio_max=self.bias_max, bias_ratio_min=self.bias_min,
                probe_seconds_median=statistics.median(secs) if secs else None,
                probe_seconds_first=probes[0]["seconds"] if probes else None,
                eval_seconds_total=sum(self.eval_seconds), eval_seconds_first=self.eval_seconds[0]
                if self.eval_seconds else None, n_evals=len(self.eval_seconds), start_seconds=self.start_seconds,
                first_step_seconds=self.steps[0]["clock_s"] if self.steps else None, dn=dn,
                dn_flag="yes" if any(d["flag"] for d in dn) else "no", n_errors=len(self.errors),
                hostname=socket.gethostname(), start_time=self.start_time, end_time=sweep.now_text())

        def _write_summary(self, finished):
            for f in list(self.files.values()) + ([self.recorder.file] if self.recorder else []):
                f.close()
            with open(self.out / SUMMARY_FILE, "w") as f:
                f.write(json.dumps(self.summary(finished), indent=1) + "\n")

        def finish(self):
            self._close_eval()
            if self.rank != 0 or self.finished:
                return
            self._write_summary(True)
            self.finished = True
            atexit.unregister(self._at_exit)
            self.print0(f"muonh_s3: wrote {self.out}", console=True, log=False)

        def _at_exit(self):
            if self.finished:
                return
            try:
                self._write_summary(False)
            except Exception as e:  # nothing may hide the run's own exit status
                print(f"muonh_s3: {SUMMARY_FILE} not written at exit: {cbs._error(e)}", file=sys.stderr)

    globals().update(TokenLoader=TokenLoader, AdaptRecorder=AdaptRecorder, ProbeDriver=ProbeDriver)
