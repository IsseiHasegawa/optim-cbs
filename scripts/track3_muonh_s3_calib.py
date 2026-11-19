"""exp03 stream M stage 3 (spec 11-4b; todo9.md stage 2 commit 2 items 5 and 6 as revised by decision B13; decisions
51, 55, 58, 60, 61, 64, 65, 91, 94, 96, 108): theta (per estimator) and t0 calibrated on the probe points of run 1, the
base level's x1 at 1x. Standard library only: torch is never imported (track3_muonh_s3 loads it only for its torch
parts, which this tool does not use).

    selfcheck  --check-dir <the check job's directory> --ledger-dir <ledger/runs> --out <a new directory>
               Sec. 9: the replays against the check job exp03-todo9-s3-check_j50088227 ((i) simple_neg and
               simple_stop, (ii) alg1_up and alg1_s1) and the points rebuilt from cbs_probe.jsonl and cbs_events.jsonl
               against s3_alg1.jsonl ((iii)). Writes <out>/selfcheck_open.json; exit 0 if everything matches, else 1.
    calib      --run1-dir --run1-ledger --bstar --selfcheck --out
               Secs. 3-8 and 10: the checks of sec. 3, the points of sec. 4, theta of each estimator (sec. 6), t0
               (sec. 7) and the expected mechanical bias (sec. 8). Writes <out>/closed/ (700: the extracted
               cbs_probe.jsonl, calib_closed.json, s3_plan_v1.json, s3_plan_ref.json), <out>/closed.tgz (600) and
               <out>/calib_open.json, which is also printed.
    recheck    --run-dir --run-ledger --plan --bstar --out [--latest-plan <the latest plan>]
               Sec. 11 (decision 65): the window's tokens / steps of the base level's first adaptive run against the
               target; outside +-10%, the one recalibration on that run's own points. Revision 1 (spec 11-4c sec. 8):
               the new plan is --latest-plan (--plan if it is left out) with the estimator's theta replaced, its
               version that one's + 1; exit 2 if the estimator is in --latest-plan's recalibrated, exit 1 if its theta
               there is not the one in --plan; recheck_open.json names --latest-plan's path and version.

Theta, the points' n and m and the plan JSON's content and SHA-256 are written to the closed files only (decisions 91,
94, 108); the open outputs, the console and the error texts never hold them. After the closed data is read, an
unexpected exception prints only its type and the stage. Exit codes: 1 a check failed or a step stopped, 2 a second
recalibration asked of recheck (not in decision 65), 3 V is not monotone (the user is asked).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402

TOOL = Path(__file__).resolve()
T_RUN = 1_703_936_000  # decision 51: the first budget
POINT_TOKENS = 65_536_000  # run 1's fixed-batch grid of probe points (decision 6)
POINTS_M = tuple(range(4, 23, 2))  # sec. 2: k = 2..11, m = 2k
RUN1_JOB, RUN1_B, RUN1_K = "49993242", 524288, 3250
BASE_LEVEL, BASE_MULT = "0950", "1000"
BSTAR_SHA256 = "a74720cca631fd4844b3ec9d1c9db37a7f0e3ca2b64e32a44774561ff2d03ee2"
THETA_ENDS = ("0.01", "100")  # decision 55
T0_ENDS = (Fraction(-576, 1000), Fraction(9, 10))  # sec. 7: -3d with d = 0.192, and 0.9
GRID = 200
RISE_LIMIT = Fraction(3, 1000)  # sec. 6 item 1
THETA_WIDTH = 1e-6  # in ln theta
T0_WIDTH = Fraction(1, 10 ** 9)
SIG_DIGITS = 10
T0_DECIMALS = 10
# Sec. 8: r (i), H2's prediction (a), the ratio of kappa_w (todo9.md); r (ii) is rho_obs's point in the target's file
KAPPA_RATIO = {"0929": 1.519, "0975": 1 / 2.190}
OTHER_LEVELS = ("0929", "0975")
S1_NOTE = "s1_d0 with r = the ratio of kappa_w is an assumption (sec. 8): kappa_w is the ratio of MuonH's composite"
CHECK_JOB = "50088227"
CHECK_GROUP = "exp03-step5-muonh-s3_check"
CHECK_SIMPLE = {"simple_neg": "-0.1", "simple_stop": "0.35"}  # spec 11-4a sec. 7.1
CHECK_ALG1 = {"alg1_up": "muonh_up", "alg1_s1": "s1_d0"}
CHECK_T_SIMPLE, CHECK_T_ALG1, CHECK_THETA = 131_072_000, 393_216_000, "0.01"
CHECK_KEYS = tuple(f"i_{s}" for s in CHECK_SIMPLE) + tuple(f"{x}_{s}" for x in ("ii", "iii") for s in CHECK_ALG1)
BACKUP_DIRS = ("bridges2_backup_2026-11", "bridges2_home_backup_2026-11")
SIDES = ("at_or_below", "above")  # sec. 6 item 4: the value at or below the target, or the one above it
EST = timezone(timedelta(hours=-5), "EST")
MATCH, MISMATCH = "match", "mismatch"


class Stop(Exception):
    """A check failed or a step stopped: the text names what, never a value of theta, n, m or the plan."""

    def __init__(self, text, code=1):
        super().__init__(text)
        self.code = code


# ----------------------------------------------------------------------------- small parts

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def tool_info():
    """The tool's SHA-256 with the three modules it runs or reads (the copy, the composite, and the hparams table that
    the check of run 1's ledger compares with), and the git commit of its checkout."""
    commit = None
    try:
        got = subprocess.run(["git", "-C", str(TOOL.parent), "rev-parse", "HEAD"], capture_output=True, text=True,
                             env=_git_env())
        if got.returncode == 0:
            commit = got.stdout.strip()
    except OSError:
        pass
    return dict(file=str(TOOL), sha256=S3.sha256_file(TOOL), s3_sha256=S3.sha256_file(S3.__file__),
                composite_sha256=S3.sha256_file(COMP.__file__), hparams_sha256=S3.sha256_file(HP.__file__),
                git_commit=commit)


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def now_texts():
    t = datetime.now(timezone.utc).replace(microsecond=0)
    return dict(time_est=t.astimezone(EST).strftime("%Y-%m-%d %H:%M:%S EST"),
                time_utc=t.strftime("%Y-%m-%d %H:%M:%S UTC"))


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Stop(f"{what} cannot be read ({type(e).__name__})") from None


def read_jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_jsonl_file(path, what):
    try:
        return read_jsonl(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Stop(f"{what} cannot be read ({type(e).__name__})") from None


def check_out(out):
    """Sec. 3 item 5: --out is new, outside the backup folders of Bridges-2 and outside every git working tree."""
    out = Path(out).resolve()
    if os.path.lexists(out):
        raise Stop("--out exists; a new directory is required")
    if any(part in BACKUP_DIRS for part in out.parts):
        raise Stop("--out is under a backup folder of Bridges-2 (nothing is written there)")
    anc = out.parent
    while not anc.exists():
        anc = anc.parent
    try:
        got = subprocess.run(["git", "-C", str(anc), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             env=_git_env())
    except OSError:
        raise Stop("git cannot be run to check that --out is outside a working tree") from None
    if got.returncode == 0:
        raise Stop("--out is inside a git working tree")
    return out


def make_out(out):
    out.mkdir(parents=True)
    os.chmod(out, 0o700)
    closed = out / "closed"
    closed.mkdir()
    os.chmod(closed, 0o700)
    return closed


def write_file(path, data):
    with open(path, "xb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.chmod(path, 0o600)


def pack_closed(out):
    """<out>/closed.tgz (600) of <out>/closed/; its SHA-256."""
    path = out / "closed.tgz"
    with tarfile.open(path, "x:gz") as tar:
        tar.add(out / "closed", arcname="closed")
    os.chmod(path, 0o600)
    return S3.sha256_file(path)


def closed_member(tgz, ledger, name, what):
    """The bytes of member `name` of a closed.tgz, after the ledger's closed_sha256 and the member's SHA-256 in
    closed_members are checked (sec. 3 item 2); read in memory, nothing is extracted next to the copy."""
    if not Path(tgz).is_file() or ledger.get("closed_sha256") != S3.sha256_file(tgz):
        raise Stop(f"{what}: closed.tgz is missing or its SHA-256 is not the ledger's closed_sha256")
    rows = [m for m in ledger.get("closed_members") or [] if isinstance(m, dict) and m.get("name") == name]
    if len(rows) != 1:
        raise Stop(f"{what}: the ledger's closed_members has {len(rows)} rows of {name}, 1 expected")
    try:
        with tarfile.open(tgz, "r:gz") as tar:
            member = tar.getmember(name)
            if not member.isfile():
                raise KeyError(name)
            data = tar.extractfile(member).read()
    except (KeyError, OSError, tarfile.TarError):
        raise Stop(f"{what}: closed.tgz has no file {name}") from None
    if sha256_bytes(data) != rows[0].get("sha256"):
        raise Stop(f"{what}: the SHA-256 of {name} is not the one in closed_members")
    return data


# ----------------------------------------------------------------------------- the replays (sec. 5)

def replay_adapt(points, theta_text, T):
    """The copy's before_step and _alg1 (track3_muonh_s3.py lines 752-866) on points {m: (n, m, status)}: [(step,
    read, B_sched, B_actual)]. Probe k at the first boundary with read >= k I; at an eligible one with point 2k ok,
    B = next_batch(n, m, theta, B) from that boundary's step on; B_actual = min(B, T - read)."""
    return _replay_adapt(points, float(theta_text), T)


def _replay_adapt(points, theta, T):
    B, read, k_next, step, steps = S3.B_MIN, 0, 1, 0, []
    while read < T:
        if k_next * S3.I_PROBE <= read:
            k, k_next = k_next, k_next + 1
            if S3.eligible(read, T):
                if 2 * k not in points:
                    raise ValueError(f"no point m = {2 * k} for probe k = {k}")
                n, m, status = points[2 * k]
                if status == "ok":
                    B = S3.next_batch(n, m, theta, B)
        actual = min(B, T - read)
        steps.append((step, read, B, actual))
        read += actual
        step += 1
    return steps


def replay_simple(t0_text, T):
    """The copy's simple mode: B = B_MIN, done = (0, False), tau = simple_schedule(t0, T); at every boundary from
    read 0 on, n, done = simple_next(read, T, done, tau) and B = B 2^n. t0 is a decimal string or a Fraction."""
    taus = S3.simple_schedule(t0_text, T)
    B, done, read, step, steps = S3.B_MIN, (0, False), 0, 0, []
    while read < T:
        n, done = S3.simple_next(read, T, done, taus)
        B *= 2 ** n
        actual = min(B, T - read)
        steps.append((step, read, B, actual))
        read += actual
        step += 1
    return steps


def _read_actual(s):
    return (s["read"], s["B_actual"]) if isinstance(s, dict) else (s[1], s[3])


def window_value(steps, T):
    """The window's tokens / steps (decision 60): the sum of B_actual over the steps whose read is eligible, over
    their number, a Fraction. steps: (step, read, B_sched, B_actual) tuples or rows of s3_steps.jsonl."""
    total = count = 0
    for s in steps:
        read, actual = _read_actual(s)
        if S3.eligible(read, T):
            total += actual
            count += 1
    if not count:
        raise ValueError("no step in the window")
    return Fraction(total, count)


def window_token_mean(steps, T):
    """todo9.md stage 2 commit 2 item 5: the token-weighted mean of B_actual in the window (recorded only)."""
    num = den = 0
    for s in steps:
        read, actual = _read_actual(s)
        if S3.eligible(read, T):
            num += actual * actual
            den += actual
    return Fraction(num, den) if den else None


def runs_of(steps):
    """The B sequence as runs [first step, its read, B_sched, B_actual, steps]."""
    out = []
    for step, read, b, a in steps:
        if out and out[-1][2] == b and out[-1][3] == a:
            out[-1][4] += 1
        else:
            out.append([step, read, b, a, 1])
    return out


# ----------------------------------------------------------------------------- the choice (secs. 6, 7)

def sig_text(x, up):
    """x (a float or a Decimal, > 0) to 10 significant digits, rounded up or down, in plain decimal notation."""
    d = Decimal(x)
    r = d.quantize(Decimal(1).scaleb(d.adjusted() - (SIG_DIGITS - 1)), rounding=ROUND_CEILING if up else ROUND_FLOOR)
    if r.adjusted() != d.adjusted():  # rounded up to the next power of ten
        r = r.quantize(Decimal(1).scaleb(r.adjusted() - (SIG_DIGITS - 1)))
    return format(r, "f")


def t0_text(x, up):
    """A Fraction to 10 decimals, rounded up or down."""
    k = x * 10 ** T0_DECIMALS
    k = math.ceil(k) if up else math.floor(k)
    sign, k = ("-" if k < 0 else ""), abs(k)
    return f"{sign}{k // 10 ** T0_DECIMALS}.{k % 10 ** T0_DECIMALS:0{T0_DECIMALS}d}"


def choose(target, v_hi, v_lo):
    """B13: the side whose |ln(V / target)| is smaller, the one at or below the target on a tie."""
    return SIDES[0] if target * target <= v_hi * v_lo else SIDES[1]


def check_monotone(values, what):
    """Sec. 6 item 1: the number of rises between neighbours; a rise of more than 3e-3 relative stops (exit 3)."""
    rises = 0
    for a, b in zip(values, values[1:]):
        if b > a:
            rises += 1
            if b - a > RISE_LIMIT * a:
                raise Stop(f"V is not monotone ({what}); the user is asked", code=3)
    return rises


def solve_theta(V, target, what):
    """Sec. 6 for one V: theta (a float) -> Fraction, decreasing in steps. A dict with the decimal string (closed),
    V, V_hi, V_lo, the side, the end mark and the rises."""
    lo, hi = THETA_ENDS
    x_lo, x_hi = math.log(float(lo)), math.log(float(hi))
    grid = [float(lo)] + [math.exp(x_lo + (x_hi - x_lo) * i / (GRID - 1)) for i in range(1, GRID - 1)] + [float(hi)]
    rises = check_monotone([V(t) for t in grid], what)
    v_a, v_b = V(float(lo)), V(float(hi))
    if v_a <= target:
        text, side, end, v_hi, v_lo = sig_text(Decimal(lo), False), SIDES[0], "lower", None, None
        value = v_a
    elif v_b > target:
        text, side, end, v_hi, v_lo = sig_text(Decimal(hi), False), SIDES[1], "upper", None, None
        value = v_b
    else:
        a, b = (x_lo, float(lo)), (x_hi, float(hi))
        while b[0] - a[0] > THETA_WIDTH:
            x = (a[0] + b[0]) / 2
            t = math.exp(x)
            if V(t) <= target:
                b = (x, t)
            else:
                a = (x, t)
        v_hi, v_lo = V(b[1]), V(a[1])
        side, end = choose(target, v_hi, v_lo), None
        # rounded into the theta interval of the chosen value: up from b, down from a
        text = sig_text(b[1], True) if side == SIDES[0] else sig_text(a[1], False)
        value = v_hi if side == SIDES[0] else v_lo
    if not S3.DECIMAL.fullmatch(text) or V(float(text)) != value:
        raise Stop(f"the rounded theta does not give the chosen V ({what})")
    return dict(text=text, V=value, V_hi=v_hi, V_lo=v_lo, side=side, end=end, rises=rises)


def solve_t0(V, target):
    """Sec. 7: V: t0 (a Fraction) -> Fraction, decreasing; as solve_theta on [-0.576, 0.9] to a width of 1e-9."""
    lo, hi = T0_ENDS
    rises = check_monotone([V(lo + (hi - lo) * i / (GRID - 1)) for i in range(GRID)], "t0")
    v_a, v_b = V(lo), V(hi)
    if v_a <= target:
        text, side, end, v_hi, v_lo, value = t0_text(lo, False), SIDES[0], "lower", None, None, v_a
    elif v_b > target:
        text, side, end, v_hi, v_lo, value = t0_text(hi, False), SIDES[1], "upper", None, None, v_b
    else:
        a, b = lo, hi
        while b - a > T0_WIDTH:
            mid = (a + b) / 2
            if V(mid) <= target:
                b = mid
            else:
                a = mid
        v_hi, v_lo = V(b), V(a)
        side, end = choose(target, v_hi, v_lo), None
        text = t0_text(b, True) if side == SIDES[0] else t0_text(a, False)
        value = v_hi if side == SIDES[0] else v_lo
    if not S3.DECIMAL.fullmatch(text) or V(Fraction(text)) != value:
        raise Stop("the rounded t0 does not give the chosen V")
    return dict(text=text, V=value, V_hi=v_hi, V_lo=v_lo, side=side, end=end, rises=rises)


def theta_V(points, T=T_RUN):
    return lambda theta: window_value(_replay_adapt(points, theta, T), T)


def t0_V(T=T_RUN):
    return lambda t0: window_value(replay_simple(t0, T), T)


def frac_text(x):
    return None if x is None else f"{x.numerator}/{x.denominator}"


def fit_open(fit, target):
    """The fields of a fit people may see (decision 94): V / target, the side, the end mark, the rises."""
    return dict(V_over_target=float(fit["V"] / target), side=fit["side"], end=fit["end"], rises=fit["rises"])


def fit_closed(fit, steps, target, T):
    return dict(text=fit["text"], V=frac_text(fit["V"]), V_float=float(fit["V"]), V_hi=frac_text(fit["V_hi"]),
                V_lo=frac_text(fit["V_lo"]), V_over_target=float(fit["V"] / target), side=fit["side"], end=fit["end"],
                rises=fit["rises"], B_runs=runs_of(steps), run_tokens_over_steps=float(Fraction(T, len(steps))),
                window_token_mean=float(window_token_mean(steps, T)))


# ----------------------------------------------------------------------------- the points (sec. 4)

def point_values(prow, ev, names, w_first):
    """{estimator: dict(n, m, note, status, reasons)}, w_frob's source and the radius check of one probe point, as the
    copy's _terms and _alg1 build them (track3_muonh_s3.py lines 805-866) without the window's reasons, which the
    replay checks. One try holds both estimators, as in the copy: an exception makes both no_estimate."""
    w = ev.get("w_frob")
    source = "probe" if w is not None else "w_first"
    base = [ev["status"]] if ev.get("status") in ("invalid", "error") else []
    try:
        ok, _ = COMP.radius_check(names, w if w is not None else w_first)
        terms = {}
        if prow is not None and prow.get("matrices") is not None and prow.get("alg1_terms") is not None:
            terms.update(COMP.alg1_terms_R(prow, w, w_first))
            terms["s1_d0"] = COMP.s1_d0_terms(prow)
    except Exception:  # noqa: BLE001 - as the copy's _alg1: recorded, the batch stays
        why = base + ["exception"]
        return ({key: dict(n=None, m=None, note=None, status="no_estimate", reasons=why) for key in S3.ESTIMATORS},
                source, None)
    if not ok:
        base.append("radius")
    out = {}
    for key in S3.ESTIMATORS:
        n, m, note = terms.get(key, (None, None, None))
        why = list(base)
        if key not in terms:
            why.append("no terms")
        else:
            if not S3.finite(n):
                why.append("n not finite")
            if not (S3.finite(m) and m > 0):
                why.append("m <= 0 or not finite")
        out[key] = dict(n=n, m=m, note=note, status="no_estimate" if why else "ok", reasons=why)
    return out, source, ok


def events_parts(rows, what):
    radius = [r for r in rows if r.get("kind") == "radius" and r.get("step") == 0]
    if len(radius) != 1:
        raise Stop(f"{what}: cbs_events.jsonl has {len(radius)} radius rows at step 0, 1 expected")
    names, w_first = radius[0].get("names"), radius[0].get("w_frob")
    if not isinstance(names, list) or not isinstance(w_first, list):
        raise Stop(f"{what}: the radius row has no names or w_frob")
    return names, w_first, [r for r in rows if r.get("kind") == "probe_step"]


def block_ok(prow, m):
    """Sec. 4: block["index"] = m - 1, or no block and status invalid."""
    block = prow.get("block")
    if block is None:
        return prow.get("status") == "invalid"
    return isinstance(block, dict) and block.get("index") == m - 1


def run1_points(probe_rows, event_rows):
    """Sec. 4 on run 1: the 10 points m = 4, 6, ..., 22. Stop if a row is missing, doubled or does not match."""
    names, w_first, probes = events_parts(event_rows, "run 1")
    cbs = [r for r in probe_rows if r.get("kind") == "cbs_probe"]
    points, sources = {}, []
    for m in POINTS_M:
        rows = [r for r in cbs if r.get("m") == m]
        if len(rows) != 1:
            raise Stop(f"run 1: cbs_probe.jsonl has {len(rows)} rows of point {m}, 1 expected")
        row = rows[0]
        if row.get("tokens") != m * POINT_TOKENS:
            raise Stop(f"run 1: the row of point {m} is not at {m} x {POINT_TOKENS} tokens")
        if not block_ok(row, m):
            raise Stop(f"run 1: the block of point {m} is not block {m - 1} (or a missing block with status invalid)")
        evs = [e for e in probes if (e.get("step"), e.get("m")) == (row.get("step"), m)]
        if len(evs) != 1:
            raise Stop(f"run 1: cbs_events.jsonl has {len(evs)} probe_step rows of point {m}, 1 expected")
        vals, source, _ = point_values(row, evs[0], names, w_first)
        points[m] = dict(vals, status=evs[0].get("status"), step=row.get("step"))
        sources.append(source)
    return points, sources


def estimator_points(points, key):
    return {m: (p[key]["n"], p[key]["m"], p[key]["status"]) for m, p in points.items()}


def point_counts(points, sources):
    """Sec. 4: the open counts (ok and no_estimate per estimator, the reasons that do not depend on the estimates,
    w_frob's source) and the closed ones (n not finite, m <= 0, an exception)."""
    open_ = dict(n_points=len(points), per_estimator={}, reasons={}, w_frob_from={})
    closed = {}
    for key in S3.ESTIMATORS:
        st = [p[key]["status"] for p in points.values()]
        open_["per_estimator"][key] = dict(ok=st.count("ok"), no_estimate=st.count("no_estimate"),
                                           no_terms=sum("no terms" in p[key]["reasons"] for p in points.values()))
        closed[key] = {why: sum(why in p[key]["reasons"] for p in points.values())
                       for why in ("n not finite", "m <= 0 or not finite", "exception")}
    first = S3.ESTIMATORS[0]
    for why in ("invalid", "error", "radius"):
        open_["reasons"][why] = sum(why in p[first]["reasons"] for p in points.values())
    for src in ("probe", "w_first"):
        open_["w_frob_from"][src] = sources.count(src)
    return open_, closed


# ----------------------------------------------------------------------------- the target (sec. 2)

def load_target(bstar):
    """(the target as Fraction(float), {level: rho_obs's point}) of the target's file; Stop unless its SHA-256 is
    sec. 2's and the base level's target is a point."""
    if S3.sha256_file(bstar) != BSTAR_SHA256:
        raise Stop("--bstar's SHA-256 is not the one of sec. 2")
    data = read_json(bstar, "--bstar")
    levels = [x for x in data.get("levels") or [] if isinstance(x, dict) and x.get("level") == BASE_LEVEL]
    if len(levels) != 1:
        raise Stop(f"--bstar has {len(levels)} entries of level {BASE_LEVEL}, 1 expected")
    tgt = levels[0].get("calibration_target_decision_61") or {}
    if tgt.get("kind") != "point":
        raise Stop("the target of decision 61 is not a point; the user is asked")
    tokens = tgt.get("tokens")
    if not isinstance(tokens, float) or not math.isfinite(tokens) or tokens <= 0:
        raise Stop("the target's tokens is not a positive JSON float")
    rho = {}
    for level in OTHER_LEVELS:
        rows = [x for x in data.get("rho_obs") or [] if isinstance(x, dict) and x.get("level") == level]
        if len(rows) != 1 or not isinstance(rows[0].get("point"), float):
            raise Stop(f"--bstar has no single rho_obs point of level {level}")
        rho[level] = rows[0]["point"]
    return Fraction(tokens), tokens, rho


# ----------------------------------------------------------------------------- the expected bias (sec. 8)

def expectations(points, fits, rho):
    """Per estimator, level and way of r: V_r (n times r, m kept, the chosen theta) over V_1 r; rho: rho_obs's
    points by level."""
    out = {}
    for key in S3.ESTIMATORS:
        pts, theta, v1 = estimator_points(points, key), fits[key]["text"], fits[key]["V"]
        out[key] = {}
        for level in OTHER_LEVELS:
            out[key][level] = {}
            for how, r in (("kappa_w", KAPPA_RATIO[level]), ("rho_obs", rho[level])):
                scaled = {m: (n * r if S3.finite(n) else n, mm, st) for m, (n, mm, st) in pts.items()}
                vr = window_value(replay_adapt(scaled, theta, T_RUN), T_RUN)
                e = vr / (v1 * Fraction(r))
                out[key][level][how] = dict(r=r, V_r=frac_text(vr), expected=frac_text(e), expected_float=float(e))
    return out



# ----------------------------------------------------------------------------- calib (secs. 3, 10)

class Stage:
    name = "start"


def check_run1_ledger(rec):
    """Sec. 3 item 1 on the fields of run 1's stage-0 ledger. That ledger has no level or multiplier field: they are
    read from setting and hparams_row (muon_mu the level's beta, muon_lr 0.018 times the multiplier)."""
    bad = []
    rid = rec.get("run_id")
    if not isinstance(rid, str) or not rid.endswith(f"_j{RUN1_JOB}") or str(rec.get("job_id")) != RUN1_JOB:
        bad.append(f"job {RUN1_JOB}")
    if rec.get("batch_tokens") != RUN1_B:
        bad.append(f"B {RUN1_B}")
    if rec.get("train_steps") != RUN1_K:
        bad.append(f"K {RUN1_K}")
    row = rec.get("hparams_row") or {}
    want = HP.hparams("dang", RUN1_B)._asdict()
    rest = ("muon_mu", "muon_lr")
    if rec.get("setting") != "dang" or {k: v for k, v in row.items() if k not in rest} != \
            {k: v for k, v in want.items() if k not in rest}:
        bad.append("setting dang with its row at 1x")
    if row.get("muon_mu") != HP.LEVELS[BASE_LEVEL]:
        bad.append(f"level {BASE_LEVEL}")
    if row.get("muon_lr") != S3.ROW_1X.muon_lr * HP.MULTS[BASE_MULT]:
        bad.append(f"multiplier {BASE_MULT}")
    if bad:
        raise Stop(f"run 1's ledger does not have {', '.join(bad)}")


def check_selfcheck(path):
    data = read_json(path, "--selfcheck")
    res = data.get("results") if isinstance(data, dict) else None
    if not isinstance(res, dict) or set(res) != set(CHECK_KEYS) or data.get("all_match") is not True or \
            any(not isinstance(v, dict) or v.get("result") != MATCH for v in res.values()):
        raise Stop("--selfcheck is not a match in every check of sec. 9")
    now, then = tool_info(), data.get("tool") or {}
    if any(then.get(k) != now[k] for k in ("sha256", "s3_sha256", "composite_sha256", "hparams_sha256")):
        raise Stop("--selfcheck was made by another version of the tool (its SHA-256 differs)")
    return S3.sha256_file(path)


def calib(args, stage):
    stage.name = "3 checks"
    run1_dir, ledger_path = Path(args.run1_dir).resolve(), Path(args.run1_ledger).resolve()
    bstar, selfcheck = Path(args.bstar).resolve(), Path(args.selfcheck).resolve()
    ledger = read_json(ledger_path, "run 1's ledger")
    check_run1_ledger(ledger)  # item 1
    probe_bytes = closed_member(run1_dir / "closed.tgz", ledger, "sweep/cbs_probe.jsonl", "run 1")  # item 2
    target, target_float, rho = load_target(bstar)  # item 3
    sc_sha = check_selfcheck(selfcheck)  # item 4
    out = check_out(args.out)  # item 5
    events = run1_dir / "sweep" / "cbs_events.jsonl"
    if not events.is_file():
        raise Stop("run 1 has no sweep/cbs_events.jsonl")
    events_sha = S3.sha256_file(events)
    event_rows = read_jsonl_file(events, "run 1's cbs_events.jsonl")
    # the closed data from here on
    closed = make_out(out)
    write_file(closed / "cbs_probe.jsonl", probe_bytes)
    stage.name = "4 points"
    points, sources = run1_points(read_jsonl(probe_bytes.decode()), event_rows)
    counts_open, counts_closed = point_counts(points, sources)
    stage.name = "6 theta"
    fits, steps = {}, {}
    for key in S3.ESTIMATORS:
        fits[key] = solve_theta(theta_V(estimator_points(points, key)), target, key)
        steps[key] = replay_adapt(estimator_points(points, key), fits[key]["text"], T_RUN)
    stage.name = "7 t0"
    t0 = solve_t0(t0_V(), target)
    t0_steps = replay_simple(t0["text"], T_RUN)
    stage.name = "8 expectations"
    expect = expectations(points, fits, rho)
    stage.name = "10 output"
    plan = {f"theta_{key}": fits[key]["text"] for key in S3.ESTIMATORS}
    plan.update(t0=t0["text"], version=1, recalibrated={})
    plan_path = closed / "s3_plan_v1.json"
    write_file(plan_path, json.dumps(plan, indent=1) + "\n")
    plan_sha = S3.sha256_file(plan_path)
    write_file(closed / "s3_plan_ref.json", json.dumps(dict(plan_path=str(plan_path), plan_sha256=plan_sha,
                                                            version=1)) + "\n")
    record = dict(
        target=frac_text(target), target_float=target_float, T=T_RUN,
        points={str(m): dict(step=p["step"], event_status=p["status"],
                             **{key: p[key] for key in S3.ESTIMATORS}) for m, p in points.items()},
        counts_closed=counts_closed,
        theta={key: fit_closed(fits[key], steps[key], target, T_RUN) for key in S3.ESTIMATORS},
        t0=fit_closed(t0, t0_steps, target, T_RUN), expectations=expect, s1_note=S1_NOTE,
        kappa_ratio=KAPPA_RATIO, rho_obs=rho, tool=tool_info())
    write_file(closed / "calib_closed.json", json.dumps(record, indent=1) + "\n")
    tgz_sha = pack_closed(out)
    result = dict(
        tool=tool_info(), **now_texts(), t0=t0["text"], t0_fit=fit_open(t0, target),
        theta={key: fit_open(fits[key], target) for key in S3.ESTIMATORS}, points=counts_open,
        checks=dict(run1_ledger=str(ledger_path), run1_ledger_sha256=S3.sha256_file(ledger_path),
                    run1_ledger_fields=MATCH, closed_sha256=MATCH, cbs_probe_sha256=MATCH, bstar_sha256=MATCH,
                    selfcheck=MATCH, out=MATCH, events=str(events), events_sha256=events_sha),
        target=dict(tokens=target_float, kind="point", source=str(bstar), source_sha256=BSTAR_SHA256),
        selfcheck=str(selfcheck), selfcheck_sha256=sc_sha, expectations_computed=True,
        closed_tgz=str(out / "closed.tgz"), closed_tgz_sha256=tgz_sha, plan_path=str(plan_path))
    text = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    write_file(out / "calib_open.json", text)
    print(text, end="")
    return 0


# ----------------------------------------------------------------------------- selfcheck (sec. 9)

def check_ledger(ledger_dir, check_dir, sub):
    """The check ledger of a sub-run and the sub-run's directory in the copy, from the ledger's work_dir and job_dir
    (Bridges-2's paths: the copy keeps the job directory's name and the sub-run's)."""
    rid = f"{CHECK_GROUP}_{sub}_j{CHECK_JOB}"
    path = Path(ledger_dir) / f"{rid}.json"
    rec = read_json(path, f"the ledger of {sub}")
    work, job = PurePosixPath(str(rec.get("work_dir"))), PurePosixPath(str(rec.get("job_dir")))
    if rec.get("run_id") != rid or rec.get("sub_run") != sub or str(rec.get("job_id")) != CHECK_JOB or \
            work.name != sub or work.parent != job or job.name != Path(check_dir).name or \
            PurePosixPath(str(rec.get("sweep_out"))) != work / "sweep":
        raise Stop(f"the ledger of {sub} does not lead to <check-dir>/{sub}")
    local = Path(check_dir) / sub
    if not (local / "sweep").is_dir():
        raise Stop(f"<check-dir>/{sub}/sweep is not found")
    return rec, local, S3.sha256_file(path)


def compare_steps(rows, replay):
    """None if every step's (read, B_sched, B_actual) matches, else the first step that differs."""
    for i in range(max(len(rows), len(replay))):
        got = rows[i] if i < len(rows) else None
        want = replay[i] if i < len(replay) else None
        if got is None or want is None or (got.get("read"), got.get("B_sched"), got.get("B_actual")) != want[1:]:
            return i
    return None


def alg_rows(data, what):
    rows = sorted((r for r in read_jsonl(data.decode()) if r.get("kind") == "s3_alg1"), key=lambda r: r.get("k"))
    if [r.get("k") for r in rows] != list(range(1, len(rows) + 1)) or any(r.get("m") != 2 * r["k"] for r in rows):
        raise Stop(f"{what}: s3_alg1.jsonl's k are not 1, 2, ... with m = 2k")
    return rows


def alg_value(row, key):
    """(n, m, status) of an estimator in a row of s3_alg1.jsonl; (None, None, no_estimate) without its field (the
    copy's _alg1 writes none after an exception)."""
    est = row.get(key)
    if not isinstance(est, dict):
        return None, None, "no_estimate"
    return est.get("n"), est.get("m"), est.get("status")


def same_float(a, b):
    """Sec. 9 (iii): None with None, else the 8 bytes of the doubles (NaN with NaN)."""
    if a is None or b is None:
        return a is None and b is None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)):
        return False
    return struct.pack("<d", a) == struct.pack("<d", b)


def as_written(x):
    """A value as the copy's s3_alg1.jsonl holds it after json.dumps and json.loads (a NaN loses its sign there)."""
    return json.loads(json.dumps(x))


def compare_points(alg, probe_rows, event_rows, T):
    """Sec. 9 (iii): None if the points rebuilt as sec. 4 builds them (the row: m = 2k and tokens = the k's read;
    the block as sec. 4) match s3_alg1.jsonl's n, m, status of both estimators at every k, else (k, what)."""
    names, w_first, probes = events_parts(event_rows, "the check sub-run")
    cbs = [r for r in probe_rows if r.get("kind") == "cbs_probe"]
    for row in alg:
        k, read = row["k"], row.get("read")
        m = 2 * k
        rows = [r for r in cbs if r.get("m") == m and r.get("tokens") == read]
        if len(rows) != 1 or not block_ok(rows[0], m):
            return k, "row"
        evs = [e for e in probes if (e.get("step"), e.get("m")) == (rows[0].get("step"), m)]
        if len(evs) != 1:
            return k, "row"
        vals, _, _ = point_values(rows[0], evs[0], names, w_first)
        for key in S3.ESTIMATORS:
            n, mm, status = alg_value(row, key)
            mine = vals[key]
            st = mine["status"] if S3.eligible(read, T) else "no_estimate"  # the copy's status holds the window
            if not same_float(as_written(mine["n"]), n):
                return k, f"{key} n"
            if not same_float(as_written(mine["m"]), mm):
                return k, f"{key} m"
            if st != status:
                return k, f"{key} status"
    return None


def selfcheck(args, stage):
    stage.name = "9 checks"
    check_dir, ledger_dir = Path(args.check_dir).resolve(), Path(args.ledger_dir).resolve()
    out = check_out(args.out)
    results, ledgers = {}, {}
    for sub, t0 in CHECK_SIMPLE.items():
        stage.name = f"9 (i) {sub}"
        rec, local, sha = check_ledger(ledger_dir, check_dir, sub)
        ledgers[rec["run_id"]] = sha
        rows = read_jsonl_file(local / "sweep" / S3.STEPS_FILE, f"{sub}'s s3_steps.jsonl")
        first = compare_steps(rows, replay_simple(t0, CHECK_T_SIMPLE))
        results[f"i_{sub}"] = dict(result=MATCH) if first is None else dict(result=MISMATCH, first_step=first)
    for sub, key in CHECK_ALG1.items():
        stage.name = f"9 (ii) {sub}"
        rec, local, sha = check_ledger(ledger_dir, check_dir, sub)
        ledgers[rec["run_id"]] = sha
        tgz = local / "closed.tgz"
        alg = alg_rows(closed_member(tgz, rec, f"sweep/{S3.ALG1_FILE}", sub), sub)
        if any(r.get("drive") not in (None, key) for r in alg):
            raise Stop(f"{sub}: s3_alg1.jsonl's drive is not {key}")
        points = {2 * r["k"]: alg_value(r, key) for r in alg}
        rows = read_jsonl_file(local / "sweep" / S3.STEPS_FILE, f"{sub}'s s3_steps.jsonl")
        first = compare_steps(rows, replay_adapt(points, CHECK_THETA, CHECK_T_ALG1))
        results[f"ii_{sub}"] = dict(result=MATCH) if first is None else dict(result=MISMATCH, first_step=first)
        stage.name = f"9 (iii) {sub}"
        probe_rows = read_jsonl(closed_member(tgz, rec, "sweep/cbs_probe.jsonl", sub).decode())
        event_rows = read_jsonl_file(local / "sweep" / S3.EVENTS_FILE, f"{sub}'s cbs_events.jsonl")
        got = compare_points(alg, probe_rows, event_rows, CHECK_T_ALG1)
        results[f"iii_{sub}"] = dict(result=MATCH) if got is None else dict(result=MISMATCH, first_k=got[0],
                                                                             what=got[1])
    stage.name = "9 output"
    all_match = all(v["result"] == MATCH for v in results.values())
    result = dict(tool=tool_info(), **now_texts(), check_dir=str(check_dir), ledger_dir=str(ledger_dir),
                  ledgers_sha256=ledgers, results={k: results[k] for k in CHECK_KEYS}, all_match=all_match)
    out.mkdir(parents=True)
    os.chmod(out, 0o700)
    text = json.dumps(result, indent=1) + "\n"
    write_file(out / "selfcheck_open.json", text)
    print(text, end="")
    return 0 if all_match else 1


# ----------------------------------------------------------------------------- recheck (sec. 11)

def check_run(run_dir):
    """Sec. 11's checks of the open files: (estimator, the steps)."""
    sweep = run_dir / "sweep"
    hp = read_json(sweep / "hparams.json", "the run's hparams.json")
    e = hp.get("estimator")
    if hp.get("mode") != "adapt" or hp.get("level") != BASE_LEVEL or hp.get("mult") != BASE_MULT or \
            hp.get("tokens") != T_RUN or e not in S3.ESTIMATORS or hp.get("plan_key") != f"theta_{e}":
        raise Stop(f"the run is not the base level's first adaptive run (mode adapt, level {BASE_LEVEL}, multiplier "
                   f"{BASE_MULT}, T {T_RUN}, plan_key theta_<estimator>)")
    if read_json(sweep / "summary.json", "the run's summary.json").get("finished") is not True:
        raise Stop("the run did not finish (summary.json)")
    steps = read_jsonl_file(sweep / S3.STEPS_FILE, "the run's s3_steps.jsonl")
    read = 0
    for i, s in enumerate(steps):
        a = s.get("B_actual")
        if s.get("step") != i or s.get("read") != read or not isinstance(a, int) or isinstance(a, bool) or a <= 0:
            raise Stop("the run's s3_steps.jsonl does not read from 0 to T without a gap")
        read += a
    if read != T_RUN:
        raise Stop("the run's s3_steps.jsonl does not end at T")
    return e, steps


def load_plan(path, what="--plan"):
    plan = read_json(path, what)
    keys = {f"theta_{k}" for k in S3.ESTIMATORS} | {"t0", "version", "recalibrated"}
    if not isinstance(plan, dict) or set(plan) != keys or not isinstance(plan["version"], int) or \
            isinstance(plan["version"], bool) or not isinstance(plan["recalibrated"], dict):
        raise Stop(f"{what} does not have the fields of sec. 2")
    return plan


def recheck(args, stage):
    stage.name = "11 checks"
    run_dir, plan_path = Path(args.run_dir).resolve(), Path(args.plan).resolve()
    ledger = read_json(Path(args.run_ledger).resolve(), "the run's ledger")
    e, steps = check_run(run_dir)
    tgz = run_dir / "closed.tgz"
    ref = read_jsonl(closed_member(tgz, ledger, f"sweep/{S3.PLAN_REF_FILE}", "the run").decode())
    alg_bytes = closed_member(tgz, ledger, f"sweep/{S3.ALG1_FILE}", "the run")
    target, target_float, _ = load_target(Path(args.bstar).resolve())
    plan = load_plan(plan_path)
    plan_sha = S3.sha256_file(plan_path)
    if len(ref) != 1 or ref[0].get("plan_sha256") != plan_sha:
        raise Stop("the run's s3_plan_ref.json: the plan's SHA-256 is a mismatch with --plan")
    if ref[0].get("plan_key") != f"theta_{e}":
        raise Stop("the run's s3_plan_ref.json: plan_key is a mismatch")
    out = check_out(args.out)
    rid = ledger.get("run_id")
    if not isinstance(rid, str) or not rid:
        raise Stop("the run's ledger has no run_id")
    stage.name = "11 the check"
    v_run = window_value(steps, T_RUN)
    passed = 10 * v_run >= 9 * target and 10 * v_run <= 11 * target
    result = dict(tool=tool_info(), **now_texts(), run_id=rid, estimator=e, ratio=float(v_run / target),
                  passed=passed, plan_sha256_match=MATCH, plan_key_match=MATCH,
                  target=dict(tokens=target_float, source_sha256=BSTAR_SHA256))
    code = 0
    if not passed:
        # Revision 1 (spec 11-4c sec. 8): the new plan is built on the latest one, which another estimator's
        # recalibration may have made after the run's plan
        latest_path = Path(args.latest_plan).resolve() if args.latest_plan else plan_path
        latest = load_plan(latest_path, "--latest-plan") if args.latest_plan else plan
        if e in latest["recalibrated"]:
            result.update(stopped="a second recalibration is not in decision 65")
            code = 2
        elif latest[f"theta_{e}"] != plan[f"theta_{e}"]:
            raise Stop(f"{e} in --latest-plan is not the one in --plan: {e} changed after the run's plan")
        else:
            stage.name = "11 recalibration"
            alg = alg_rows(alg_bytes, "the run")
            points = {}
            for r in alg:
                n, m, status = alg_value(r, e)
                points[2 * r["k"]] = (n, m, "ok" if r.get("eligible") is True and status == "ok" else "no_estimate")
            closed = make_out(out)
            fit = solve_theta(theta_V(points), target, e)
            new_steps = replay_adapt(points, fit["text"], T_RUN)
            new = dict(latest, **{f"theta_{e}": fit["text"]}, version=latest["version"] + 1,
                       recalibrated=dict(latest["recalibrated"], **{e: rid}))
            new_path = closed / f"s3_plan_v{new['version']}.json"
            write_file(new_path, json.dumps(new, indent=1) + "\n")
            write_file(closed / "s3_plan_ref.json", json.dumps(dict(
                plan_path=str(new_path), plan_sha256=S3.sha256_file(new_path), version=new["version"])) + "\n")
            write_file(closed / "recheck_closed.json", json.dumps(dict(
                run_id=rid, estimator=e, points={str(m): list(p) for m, p in points.items()},
                theta=fit_closed(fit, new_steps, target, T_RUN), V_run=frac_text(v_run),
                old_plan_sha256=plan_sha, tool=tool_info()), indent=1) + "\n")
            tgz_sha = pack_closed(out)
            result.update(new_fit=fit_open(fit, target), calibration_run=rid,
                          calibration_run_note="calibration run (not used in the comparison, decision 65)",
                          plan_path=str(new_path), closed_tgz=str(out / "closed.tgz"), closed_tgz_sha256=tgz_sha,
                          latest_plan_path=str(latest_path), latest_version=latest["version"])
    stage.name = "11 output"
    if not out.exists():
        out.mkdir(parents=True)
        os.chmod(out, 0o700)
    text = json.dumps(result, indent=1) + "\n"
    write_file(out / "recheck_open.json", text)
    print(text, end="")
    if code:
        print("recheck: a second recalibration is not in decision 65 (the user is asked)", file=sys.stderr)
    return code


# ----------------------------------------------------------------------------- main

def parser():
    p = argparse.ArgumentParser(prog="track3_muonh_s3_calib.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck")
    for a in ("--check-dir", "--ledger-dir", "--out"):
        s.add_argument(a, required=True)
    c = sub.add_parser("calib")
    for a in ("--run1-dir", "--run1-ledger", "--bstar", "--selfcheck", "--out"):
        c.add_argument(a, required=True)
    r = sub.add_parser("recheck")
    for a in ("--run-dir", "--run-ledger", "--plan", "--bstar", "--out"):
        r.add_argument(a, required=True)
    r.add_argument("--latest-plan")  # revision 1 (spec 11-4c sec. 8): left out, --plan
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    stage = Stage()
    old = os.umask(0o077)  # sec. 3: before anything is written
    try:
        return dict(selfcheck=selfcheck, calib=calib, recheck=recheck)[args.cmd](args, stage)
    except Stop as e:
        print(f"{args.cmd}: {e}", file=sys.stderr)
        return e.code
    except Exception as e:  # noqa: BLE001 - sec. 10: the type and the stage only, never a value
        print(f"{args.cmd}: stopped at stage {stage.name!r} ({type(e).__name__})", file=sys.stderr)
        return 1
    finally:
        os.umask(old)


if __name__ == "__main__":
    sys.exit(main())
