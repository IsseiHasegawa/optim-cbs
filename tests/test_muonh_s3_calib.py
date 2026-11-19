"""Spec 11-4b sec. 12 (exp03 stream M stage 3): scripts/track3_muonh_s3_calib.py on made-up data only. Items 1-12:
no torch, the replays against the real ProbeDriver of the copy, the check job's numbers, the choice of B13, the decimal
strings, the point of probe k, the checks of sec. 3, the leaks of theta, n, m and the plan's SHA-256, recheck, the
expected bias, selfcheck and nothing written next to the copy or in the working tree. No real data (Anvil's copy of
Bridges-2) is read; the target's file is the repository's (its values are open, sec. 2). CPU only."""
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
import test_muonh_s3 as M3  # noqa: E402
import test_sweep37_adapt as TA  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_calib as CAL  # noqa: E402

BSTAR = REPO / "experiments" / "exp03_track3_baseline" / "results" / "todo9_s2_bstar.json"
T = CAL.T_RUN
I = S3.I_PROBE
RUN1_ID = "exp03-step5-muonh-s0_dang_B524288_K3250_j49993242"
KINDS = ("attn.q", "attn.k", "attn.v", "attn.proj", "mlp.fc", "mlp.proj")
NAMES = [f"blocks.{i}.{k}.weight" for i in range(12) for k in KINDS]
W_FIRST = [(10.0 + int(n.split(".")[1])) * COMP.RATIOS[".".join(n.split(".")[2:4])] for n in NAMES]
CHECK_NAME = "exp03-todo9-s3-check_j50088227"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def n_for(d):
    """n with next_batch(n, 1.0, 0.5, B) = 65,536 d for B below it: n / 0.25 / 64 = d - 0.5 exactly."""
    return 16.0 * d - 8.0


def steps_of(rows):
    return [(r["step"], r["read"], r["B_sched"], r["B_actual"]) for r in rows]


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ----------------------------------------------------------------------------- 1. no torch

def test_1_the_tool_does_not_import_torch():
    code = (f"import sys; sys.path.insert(0, {str(REPO / 'scripts')!r}); import track3_muonh_s3_calib as C; "
            "C.replay_simple('0.18', 131072000); C.tool_info(); print('torch' in sys.modules)")
    got = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert got.stdout.strip() == "False"


# ----------------------------------------------------------------------------- 2. the copy's rules (ProbeDriver)

def patch_probe(monkeypatch, table, fail=()):
    """record_probe returns a row with matrices and alg1_terms, so that the copy's _terms runs the composite; the
    composite's two functions return table[m][estimator] (the stub rows of test_muonh_s3 have neither and would
    leave every point no_estimate). At an m of `fail` the probe raises (status error, no row)."""
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: dict(
        block=blocks[m - 1], error=None, seconds=0.0, seqs=seqs))

    def record(self, model, params, names, tracker, data, *, step, tokens, m, **kw):
        if m in fail:
            raise RuntimeError("made-up probe failure")
        return dict(kind="cbs_probe", step=step, tokens=tokens, m=m, status=table[m].get("row", "ok"),
                    first_call=False, seconds=dict(total=0.0), matrices=[], alg1_terms={}, kappa={})

    monkeypatch.setattr(P.ProbeRecorder, "record_probe", record)
    monkeypatch.setattr(COMP, "alg1_terms_R", lambda row, w, w_first=None: {"muonh_up": table[row["m"]]["muonh_up"]})
    monkeypatch.setattr(COMP, "s1_d0_terms", lambda row: table[row["m"]]["s1_d0"])


def table_points(table, fail, key):
    """{m: (n, m, status)} as sec. 4 builds them from the table: no_estimate for a failed probe (no terms), an
    invalid row, n not finite, m not finite or not positive."""
    out = {}
    for m, row in table.items():
        n, mm, _ = row[key]
        bad = m in fail or row.get("row", "ok") in ("invalid", "error") or not S3.finite(n) or \
            not (S3.finite(mm) and mm > 0)
        out[m] = (None, None, "no_estimate") if m in fail else (n, mm, "no_estimate" if bad else "ok")
    return out


def run_driver(tmp, cfg, after=False):
    """The copy's loop on the real ProbeDriver: B_sched from before_step, B_actual = min(B_sched, T - read)."""
    driver, _ = M3.driver_for(tmp, cfg)
    read = step = 0
    got = []
    while read < cfg.tokens:
        B = driver.before_step(step, read)
        actual = min(B, cfg.tokens - read)
        if after:
            driver.after_step(step, read, B, actual, 0.0)
        got.append((step, read, B, actual))
        read, step = read + actual, step + 1
    driver.finish()
    return got


def scenario(name):
    """(T, table, fail). A: T = 20 I; batches dividing I, so probes 3 and 18 read exactly 0.15 T (not eligible) and
    0.9 T (eligible). B: the first budget; 196,608 and other batches that overshoot k I, an error probe, a NaN, a
    negative m and a last step shorter than its B."""
    def row(d_up, d_s1=None, **kw):
        up = (n_for(d_up), 1.0, None) if d_up is not None else (math.nan, 1.0, None)
        s1 = (n_for(d_s1 if d_s1 is not None else d_up or 2), 1.0, None)
        return dict(muonh_up=up, s1_d0=s1, **kw)
    if name == "A":
        d = {2: 32, 4: 32, 6: 32, 8: 5, 10: 4, 12: None, 14: 32, 16: 10, 36: 16, 38: 32}
        table = {m: row(v) for m, v in d.items()}
        table.update({m: row(10) for m in range(18, 35, 2)})
        table[14]["row"] = "invalid"
        table[20]["s1_d0"] = (math.nan, 1.0, None)
        return 20 * I, table, ()
    d = {2: 32, 4: 3, 6: 7, 8: 2, 10: 9, 12: 7, 14: 7, 16: 7, 18: 11, 20: 11, 22: 13, 24: 32}
    table = {m: row(v) for m, v in d.items()}
    table[16]["s1_d0"] = (n_for(7), -1.0, None)
    table[12]["muonh_up"] = (math.inf, 1.0, None)
    return T, table, (10,)


@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("key", S3.ESTIMATORS)
def test_2_replay_adapt_is_the_real_probedrivers(tmp_path, monkeypatch, name, key):
    Tn, table, fail = scenario(name)
    patch_probe(monkeypatch, table, fail)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"theta": "0.5"}))
    cfg = TA.s3_config(tmp_path / "out", "adapt", Tn, estimator=key, plan=str(plan), plan_key="theta", probe=True)
    got = run_driver(tmp_path, cfg)
    want = CAL.replay_adapt(table_points(table, fail, key), "0.5", Tn)
    assert got == want
    # not a match of two loops that do nothing: B changes twice or more and never reaches 4x
    changes = [s for s, (a, b) in enumerate(zip(got, got[1:]), 1) if a[2] != b[2]]
    assert len(changes) >= 2 and max(s[2] for s in got) < S3.B_MAX
    alg = jsonl(Path(cfg.out) / S3.ALG1_FILE)
    reads = {r["k"]: r["read"] for r in alg}
    for r in alg:  # the copy's status folds the window in; sec. 4's does not
        want_st = table_points(table, fail, key)[r["m"]][2] if r["eligible"] else "no_estimate"
        assert (r[key]["status"] if key in r else "no_estimate") == want_st, r["k"]
    if name == "A":
        assert reads[3] == 3 * Tn // 20 and not S3.eligible(reads[3], Tn)
        assert reads[18] == 9 * Tn // 10 and S3.eligible(reads[18], Tn)
        assert got[-1][3] == got[-1][2]
    else:
        assert any(reads[k] > k * I for k in reads)  # an overshoot
        assert got[-1][3] < got[-1][2] and got[-1][1] + got[-1][3] == Tn  # the last step
        assert any(not S3.eligible(r, Tn) for r in reads.values()) and reads[2] > 3 * Tn // 20


def t0_crossing_at_the_floor(Tn):
    """A t0 whose second tau is at or below 0.9 T but first met at a boundary above 0.9 T (so no doubling); Tn is
    not a multiple of 13,107,200, so 0.9 T falls between two boundaries."""
    for i in range(1, 10000):
        t0 = f"0.{70000 + i:05d}"
        taus = S3.simple_schedule(t0, Tn)
        met = [s for s in CAL.replay_simple(t0, Tn) if s[1] >= taus[1]]
        if taus[1] <= 9 * Tn // 10 < met[0][1]:
            return t0
    raise AssertionError("no such t0")


@pytest.mark.parametrize("t0", ["0.1801", "-0.3", "0.35", "floor"])
def test_2_replay_simple_is_the_real_probedrivers(tmp_path, t0):
    Tn = 131_072_000 if t0 != "floor" else 131072 * 1001
    if t0 == "floor":
        t0 = t0_crossing_at_the_floor(Tn)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"t0": t0}))
    cfg = TA.s3_config(tmp_path / "out", "simple", Tn, plan=str(plan), plan_key="t0", t0=t0)
    got = run_driver(tmp_path, cfg)
    assert got == CAL.replay_simple(t0, Tn)
    assert got[0][2] == S3.start_batch(cfg)
    taus = S3.simple_schedule(t0, Tn)
    if t0 == "0.1801":  # tau_0 is crossed, not met exactly
        first = next(s for s in got if s[2] > S3.B_MIN)
        assert first[1] > taus[0] and first[1] - got[first[0] - 1][1] == S3.B_MIN
        assert all(s[1] != taus[0] for s in got)
    if t0 == "-0.3":
        assert taus[0] <= 0 and taus[1] <= 0 and got[0][2] == 4 * S3.B_MIN
    if Tn == 131072 * 1001:  # one doubling only: tau_1 is met above 0.9 T
        assert sorted({s[2] for s in got}) == [S3.B_MIN, 2 * S3.B_MIN]


# ----------------------------------------------------------------------------- 3. the check job's simple numbers

def test_3_simple_neg_simple_stop_and_t0_018():
    Tn = 131_072_000
    assert S3.simple_schedule("-0.1", Tn) == [-13_107_200, 12_058_624, 37_224_448, 62_390_272]
    neg = CAL.replay_simple("-0.1", Tn)
    assert len(neg) == 151 and [r[2:] for r in CAL.runs_of(neg)] == [
        [262144, 262144, 46], [524288, 524288, 48], [1048576, 1048576, 24], [2097152, 2097152, 32],
        [2097152, 1572864, 1]]
    assert S3.simple_schedule("0.35", Tn) == [45_875_200, 71_041_024, 96_206_848, 121_372_672]
    stop = CAL.replay_simple("0.35", Tn)
    assert len(stop) == 528 and [r[2:] for r in CAL.runs_of(stop)] == [
        [131072, 131072, 350], [262144, 262144, 96], [524288, 524288, 48], [1048576, 1048576, 33],
        [1048576, 262144, 1]]
    taus = S3.simple_schedule("0.18", T)
    assert [Fraction(t, T) for t in taus] == [Fraction(x) for x in ("0.18", "0.372", "0.564", "0.756")]
    steps = CAL.replay_simple("0.18", T)
    doubles = [(a, s) for a, s in zip(steps, steps[1:]) if s[2] == 2 * a[2]]
    assert len(doubles) == 4 and all(a[1] < t <= s[1] for (a, s), t in zip(doubles, taus))


# ----------------------------------------------------------------------------- 4. the choice, the ends, monotone

def step_V(cut, v_lo, v_hi):
    """V = v_lo below cut and v_hi at and above it (theta or t0)."""
    return lambda x: Fraction(v_lo) if x < cut else Fraction(v_hi)


@pytest.mark.parametrize("target, side", [(600000, "at_or_below"), (650000, "above"), (500000, "at_or_below")])
def test_4_the_nearer_value_and_the_tie(target, side):
    """V_hi 400,000 and V_lo 900,000: the target 600,000 is their geometric mean (a tie, the side at or below)."""
    cut = 0.3141592653589793
    fit = CAL.solve_theta(step_V(cut, 900000, 400000), Fraction(target), "made-up")
    assert (fit["side"], fit["end"], fit["V_hi"], fit["V_lo"]) == (side, None, 400000, 900000)
    assert fit["V"] == (400000 if side == "at_or_below" else 900000)
    assert (float(fit["text"]) >= cut) == (side == "at_or_below")
    assert CAL.choose(Fraction(600000), Fraction(400000), Fraction(900000)) == "at_or_below"
    t0 = CAL.solve_t0(step_V(Fraction(1, 7), 900000, 400000), Fraction(target))
    assert (t0["side"], t0["V"]) == (side, fit["V"])
    assert (Fraction(t0["text"]) >= Fraction(1, 7)) == (side == "at_or_below")


def test_4_the_ends():
    low = CAL.solve_theta(lambda t: Fraction(100), Fraction(500), "made-up")
    high = CAL.solve_theta(lambda t: Fraction(1000), Fraction(500), "made-up")
    assert (low["text"], low["end"], low["side"]) == ("0.01000000000", "lower", "at_or_below")
    assert (high["text"], high["end"], high["side"]) == ("100.0000000", "upper", "above")
    t_low = CAL.solve_t0(lambda t: Fraction(100), Fraction(500))
    t_high = CAL.solve_t0(lambda t: Fraction(1000), Fraction(500))
    assert (t_low["text"], t_low["end"]) == ("-0.5760000000", "lower")
    assert (t_high["text"], t_high["end"]) == ("0.9000000000", "upper")


def grid_theta():
    lo, hi = math.log(0.01), math.log(100.0)
    return [0.01] + [math.exp(lo + (hi - lo) * i / 199) for i in range(1, 199)] + [100.0]


@pytest.mark.parametrize("rel, stops", [(Fraction(2, 1000), False), (Fraction(3, 1000), False),
                                        (Fraction(31, 10000), True)])
def test_4_monotone_check_counts_small_rises_and_stops_above_3e_3(rel, stops):
    g = grid_theta()
    i = 120

    def V(t):  # decreasing, with one rise of rel at the grid point i
        base = Fraction(10 ** 6) / Fraction(1 + int(t * 1000))
        if g[i] * 0.999 <= t <= g[i] * 1.001:
            prev = Fraction(10 ** 6) / Fraction(1 + int(g[i - 1] * 1000))
            return prev * (1 + rel)
        return base
    if stops:
        with pytest.raises(CAL.Stop) as e:
            CAL.solve_theta(V, Fraction(5000), "made-up")
        assert e.value.code == 3 and str(e.value) == "V is not monotone (made-up); the user is asked"
    else:
        assert CAL.solve_theta(V, Fraction(5000), "made-up")["rises"] == 1


@pytest.mark.parametrize("rel, stops", [(Fraction(2, 1000), False), (Fraction(3, 1000), False),
                                        (Fraction(31, 10000), True)])
def test_4_t0_monotone_check_counts_small_rises_and_stops_above_3e_3(tmp_path, capsys, monkeypatch, calib_done,
                                                                     rel, stops):
    """Sec. 7 applies sec. 6 item 1 to t0: calib with t0's replay swapped for one that rises by rel (relative to the
    grid point before) at one grid point stops with exit 3 above 3e-3, and at or below it only counts the rise."""
    lo, hi = CAL.T0_ENDS
    grid = [lo + (hi - lo) * i / (CAL.GRID - 1) for i in range(CAL.GRID)]
    real = CAL.t0_V
    V0 = real()
    i = 120
    # the real V does not rise around grid point i, so the swap adds exactly one rise
    assert V0(grid[i - 1]) >= V0(grid[i]) >= V0(grid[i + 1])
    bumped = V0(grid[i - 1]) * (1 + rel)

    def swapped(Tn=T):
        V = real(Tn)
        return lambda t0: bumped if t0 == grid[i] else V(t0)
    monkeypatch.setattr(CAL, "t0_V", swapped)
    env = Env(tmp_path)
    code, out, err = run_calib(env, capsys)
    if stops:
        assert code == 3 and out == "" and err == "calib: V is not monotone (t0); the user is asked\n"
        assert not (env.out / "calib_open.json").exists() and not (env.out / "closed.tgz").exists()
    else:
        assert code == 0, err
        base = json.loads((calib_done["env"].out / "calib_open.json").read_text())["t0_fit"]["rises"]
        assert json.loads((env.out / "calib_open.json").read_text())["t0_fit"]["rises"] == base + 1


def logged(V, log):
    def f(x):
        log.append(x)
        return V(x)
    return f


# solve_theta and solve_t0 call V on the grid, at the two ends, once per halving, then at b (V_hi), at a (V_lo) and at
# the chosen string
CALLS_OUTSIDE_THE_HALVINGS = CAL.GRID + 2 + 3


@pytest.mark.parametrize("pair", ["V_hi_V_lo_upper", "V_hi_V_lo_lower"])
def test_4_theta_bisection_ends_on_two_neighbouring_steps(pair):
    """Made-up points whose V has two steps 5.0e-4 apart in ln theta: point 4 moves B from 8 to 7 x 65,536 at theta
    0.5, points 6..22 (n larger by 1e-3) at 0.5 sqrt(1.001). The bisection makes 24 halvings (ln(1e4) / 2^23 > 1e-6
    >= ln(1e4) / 2^24) and its two ends fall on neighbouring steps, whichever step the target crosses."""
    pts = {4: (112.0, 1.0, "ok")}
    pts.update({m: (112.112, 1.0, "ok") for m in range(6, 23, 2)})
    V = CAL.theta_V(pts)
    a, b = 0.5, 0.5 * math.sqrt(1.001)
    assert 0 < math.log(b) - math.log(a) < 1e-3
    v1, v2, v3 = V(a * 0.999), V((a + b) / 2), V(b * 1.001)
    assert v1 > v2 > v3
    hi_lo = (v3, v2) if pair == "V_hi_V_lo_upper" else (v2, v1)
    log = []
    fit = CAL.solve_theta(logged(V, log), sum(hi_lo) / 2, "made-up")
    assert (fit["V_hi"], fit["V_lo"], fit["end"]) == (*hi_lo, None)
    assert len(log) - CALLS_OUTSIDE_THE_HALVINGS == 24
    assert 0 < math.log(log[-3]) - math.log(log[-2]) <= CAL.THETA_WIDTH
    assert V(float(fit["text"])) == fit["V"]


@pytest.mark.parametrize("pair", ["V_hi_V_lo_upper", "V_hi_V_lo_lower"])
def test_4_t0_bisection_ends_on_two_neighbouring_steps(pair):
    """The same for t0 with a made-up V of two steps 1e-9 apart (at 1/7 and 1/7 + 1e-9): 31 halvings (1.476 / 2^30 >
    1e-9 >= 1.476 / 2^31), the last interval exactly 1.476 / 2^31, its ends on neighbouring steps."""
    c1 = Fraction(1, 7)
    c2 = c1 + Fraction(1, 10 ** 9)

    def V(t):
        return Fraction(900000) if t < c1 else Fraction(600000) if t < c2 else Fraction(400000)
    hi_lo = (400000, 600000) if pair == "V_hi_V_lo_upper" else (600000, 900000)
    log = []
    fit = CAL.solve_t0(logged(V, log), Fraction(sum(hi_lo), 2))
    assert (fit["V_hi"], fit["V_lo"], fit["end"]) == (*hi_lo, None)
    lo, hi = CAL.T0_ENDS
    assert len(log) - CALLS_OUTSIDE_THE_HALVINGS == 31
    assert log[-3] - log[-2] == (hi - lo) / 2 ** 31 <= CAL.T0_WIDTH < (hi - lo) / 2 ** 30
    assert V(Fraction(fit["text"])) == fit["V"]


def test_4_window_value_at_its_edges_by_hand():
    Tn = 20 * I
    lo, hi = 3 * Tn // 20, 9 * Tn // 10
    steps = [(0, lo - 7, 3, 3), (1, lo, 10, 10), (2, lo + 10, 20, 20), (3, hi, 30, 30), (4, hi + 1, 40, 40)]
    assert CAL.window_value(steps, Tn) == Fraction(20 + 30, 2)
    rows = [dict(step=s, read=r, B_sched=b, B_actual=a) for s, r, b, a in steps]
    assert CAL.window_value(rows, Tn) == 25
    assert CAL.window_token_mean(steps, Tn) == Fraction(20 * 20 + 30 * 30, 50)


# ----------------------------------------------------------------------------- 5. the strings

def nearest(x):
    d = Decimal(x)
    return format(d.quantize(Decimal(1).scaleb(d.adjusted() - 9), rounding=ROUND_HALF_EVEN), "f")


def test_5_strings_their_direction_and_the_rounding_near_a_step():
    for x in (0.0123456789987, 3.14159265358979, 47.0000000001, 9.99999999999, 0.01, 100.0):
        up, down = CAL.sig_text(x, True), CAL.sig_text(x, False)
        for s in (up, down):
            assert S3.DECIMAL.fullmatch(s) and "e" not in s.lower()
            assert len(Decimal(s).normalize().as_tuple().digits) <= 10
        assert Decimal(up) >= Decimal(x) >= Decimal(down)
    # a step at cut: the value just above it rounded to the nearest 10 digits falls below the step (V_lo), rounded
    # up it stays above (V_hi); just below, rounded down it stays below
    cut = 0.123456789012
    above, below = math.nextafter(cut, math.inf), math.nextafter(cut, 0.0)
    V = step_V(cut, 900000, 400000)
    assert V(float(nearest(above))) == 900000 and V(float(CAL.sig_text(above, True))) == 400000
    assert V(float(CAL.sig_text(below, False))) == 900000
    assert CAL.t0_text(Fraction(1, 3), True) == "0.3333333334" and CAL.t0_text(Fraction(1, 3), False) == \
        "0.3333333333"
    assert CAL.t0_text(Fraction(-1, 3), True) == "-0.3333333333" and CAL.t0_text(Fraction(-1, 3), False) == \
        "-0.3333333334"
    for target in (600000, 650000):
        fit = CAL.solve_theta(V, Fraction(target), "made-up")
        assert S3.DECIMAL.fullmatch(fit["text"]) and V(float(fit["text"])) == fit["V"]
        t0 = CAL.solve_t0(step_V(Fraction(1, 7), 900000, 400000), Fraction(target))
        assert re.fullmatch(r"-?[0-9]+\.[0-9]{10}", t0["text"]) and S3.DECIMAL.fullmatch(t0["text"])


def test_5_a_chosen_string_that_leaves_the_value_stops():
    """The rounding is checked by running the string again: a V that differs at a 10-digit theta (none of the grid
    or the bisection has so few digits; the ends are left alone) stops (exit 1)."""
    def V(t):
        if len(Decimal(repr(t)).normalize().as_tuple().digits) <= 10 and t not in (0.01, 100.0):
            return Fraction(1)
        return Fraction(900000) if t < 0.3 else Fraction(400000)
    with pytest.raises(CAL.Stop) as e:
        CAL.solve_theta(V, Fraction(500000), "made-up")
    assert e.value.code == 1 and str(e.value) == "the rounded theta does not give the chosen V (made-up)"


# ----------------------------------------------------------------------------- 6. probe k uses point m = 2k

def test_6_probe_k_uses_point_2k_and_the_target_is_the_float():
    pts = {m: (n_for(2), 1.0, "ok") for m in range(2, 26, 2)}
    pts[10] = (n_for(9), 1.0, "ok")  # only point 10 moves B: probe 5
    steps = CAL.replay_adapt(pts, "0.5", T)
    first = next(s for s in steps if s[2] != S3.B_MIN)
    assert (first[1], first[2]) == (5 * I, 9 * 65536)
    for shift in (-2, 2):  # point 2k - 2 or 2k + 2 would move B one probe later or earlier
        moved = CAL.replay_adapt({m + shift: v for m, v in pts.items()}, "0.5", T)
        assert next(s for s in moved if s[2] != S3.B_MIN)[1] != 5 * I
    with pytest.raises(ValueError, match="no point m = 4 for probe k = 2"):  # points at odd m are never read
        CAL.replay_adapt({m - 1: v for m, v in pts.items()}, "0.5", T)
    target, as_float, rho = CAL.load_target(BSTAR)
    data = json.loads(BSTAR.read_text())
    tokens = next(x for x in data["levels"] if x["level"] == "0950")["calibration_target_decision_61"]["tokens"]
    assert as_float == tokens and target == Fraction(tokens) and target != Fraction(repr(tokens))
    assert rho == {x["level"]: x["point"] for x in data["rho_obs"]}


# ----------------------------------------------------------------------------- made-up run 1 and the calib inputs

def run1_rows(flat=False):
    """Run 1's records as the stage-0 Hooks write them: points m = 1..23 at step 125 m (tokens 65,536,000 m), each
    with the 72 matrices' values, kappa_w and s1_d0's alg1_terms. Not flat: point 8 without w_frob (w_first),
    point 14 invalid without a block, s1_d0's m of point 18 negative."""
    events = [dict(kind="radius", step=0, when="before step 0", names=NAMES, shapes=[[4, 4]] * 72, w_frob=W_FIRST)]
    probes = []
    for m in range(1, 24):
        step = 125 * m
        a = 61.25 if flat else 55.0 + 1.37 * m
        kappa = 1.0 if flat else 1.0 + 0.0013 * m
        s1 = 4321.0 if flat else 3100.0 * (1 + 0.05 * m) * 1.2345
        mats = [dict(nu=a, D0=1.0, ip_A=0.25, ip_B=0.25, wn=0.5, invalid=False) for _ in NAMES]
        row = dict(kind="cbs_probe", step=step, tokens=step * 524288, m=m,
                   block=dict(index=m - 1, file="/x/fineweb_train_000095.bin", shard=95, pos=0, tokens=8193,
                              sha256="0" * 64),
                   status="ok", reason=None, matrices=mats, kappa=dict(kappa_w=kappa, kappa_stationary=kappa),
                   alg1_terms={"s1_d0": dict(n=s1, m=0.87654, note=None)}, alg1={})
        w = W_FIRST if flat else None if m == 8 else [x * (1 + 0.0001 * m) for x in W_FIRST]
        ev = dict(kind="probe_step", step=step, m=m, block=m - 1, status="ok", first_call=False, w_frob=w,
                  seconds=1.0)
        if m == 14 and not flat:
            row.update(status="invalid", block=None, matrices=None, alg1_terms=None, reason="no probe block")
            ev["status"] = "invalid"
        if m == 18 and not flat:
            row["alg1_terms"]["s1_d0"]["m"] = -1.0
        probes.append(row)
        events.append(ev)
    return probes, events


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_tgz(run_dir, names):
    """<run_dir>/closed.tgz of sweep/<name> as the ledgers' close writes it; (its SHA-256, closed_members)."""
    sweep = run_dir / "sweep"
    tgz = run_dir / "closed.tgz"
    if tgz.exists():
        tgz.unlink()
    with tarfile.open(tgz, "x:gz") as tar:
        for n in names:
            tar.add(sweep / n, arcname=f"sweep/{n}")
    members = [dict(name=f"sweep/{n}", bytes=(sweep / n).stat().st_size, sha256=sha256(sweep / n)) for n in names]
    return sha256(tgz), members


def run1_ledger(**edits):
    rec = dict(run_id=RUN1_ID, job_id="49993242", experiment="exp03", todo="todo9", stage="s0", role_name="dang",
               setting="dang", hparams_row=HP.hparams("dang", 524288)._asdict(), batch_tokens=524288,
               train_steps=3250, status="complete")
    rec.update(edits)
    return rec


def selfcheck_record(**edits):
    rec = dict(tool=CAL.tool_info(), results={k: dict(result="match") for k in CAL.CHECK_KEYS}, all_match=True)
    rec.update(edits)
    return rec


class Env:
    """The made-up inputs of calib in tmp: run1/dang (sweep/cbs_events.jsonl, closed.tgz), the ledger, the
    selfcheck file; the target's file is the repository's."""

    def __init__(self, tmp, flat=False, probes=None, events=None, ledger=None, selfcheck=None):
        self.tmp = tmp
        self.run1 = tmp / "copy" / "runs" / "exp03" / "exp03-todo9-s0-dang_j49993242" / "dang"
        p, e = run1_rows(flat)
        probes = p if probes is None else probes
        events = e if events is None else events
        write_lines(self.run1 / "sweep" / "cbs_probe.jsonl", probes)
        write_lines(self.run1 / "sweep" / "metrics.jsonl", [dict(kind="eval", step=0)])
        write_lines(self.run1 / "sweep" / "cbs_events.jsonl", events)
        sha, members = make_tgz(self.run1, ["cbs_probe.jsonl", "metrics.jsonl"])
        rec = run1_ledger(closed_sha256=sha, closed_members=members, closed_path=str(self.run1 / "closed.tgz"))
        rec.update(ledger or {})
        self.ledger = tmp / "copy" / "ledger" / "runs" / f"{RUN1_ID}.json"
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps(rec, indent=1))
        self.selfcheck = tmp / "sc" / "selfcheck_open.json"
        self.selfcheck.parent.mkdir(parents=True, exist_ok=True)
        self.selfcheck.write_text(json.dumps(selfcheck if selfcheck is not None else selfcheck_record()))
        self.bstar = BSTAR
        self.out = tmp / "out"

    def argv(self, **over):
        a = dict(run1_dir=self.run1, run1_ledger=self.ledger, bstar=self.bstar, selfcheck=self.selfcheck,
                 out=self.out)
        a.update(over)
        return ["calib"] + [x for k, v in a.items() for x in (f"--{k.replace('_', '-')}", str(v))]


def run_calib(env, capsys, **over):
    code = CAL.main(env.argv(**over))
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture(scope="module")
def calib_done(tmp_path_factory):
    """One calib on the made-up run 1 (not flat), for the tests that read its outputs."""
    tmp = tmp_path_factory.mktemp("calib")
    env = Env(tmp)
    before = {p.relative_to(tmp / "copy"): sha256(p) for p in (tmp / "copy").rglob("*") if p.is_file()}
    import io
    from contextlib import redirect_stderr, redirect_stdout
    so, se = io.StringIO(), io.StringIO()
    with redirect_stdout(so), redirect_stderr(se):
        code = CAL.main(env.argv())
    return dict(env=env, code=code, stdout=so.getvalue(), stderr=se.getvalue(), before=before)


def test_7_calib_runs_on_the_made_up_run_1(calib_done):
    assert calib_done["code"] == 0, calib_done["stderr"]
    env = calib_done["env"]
    opened = json.loads((env.out / "calib_open.json").read_text())
    assert calib_done["stdout"] == (env.out / "calib_open.json").read_text()
    assert opened["points"] == dict(
        n_points=10, per_estimator=dict(muonh_up=dict(ok=9, no_estimate=1, no_terms=1),
                                        s1_d0=dict(ok=8, no_estimate=2, no_terms=1)),
        reasons=dict(invalid=1, error=0, radius=0), w_frob_from=dict(probe=9, w_first=1))
    assert opened["checks"]["events_sha256"] == sha256(env.run1 / "sweep" / "cbs_events.jsonl")
    assert opened["target"] == dict(tokens=561418.7984089896, kind="point", source=str(BSTAR),
                                    source_sha256=CAL.BSTAR_SHA256)
    assert opened["selfcheck_sha256"] == sha256(env.selfcheck) and opened["expectations_computed"] is True
    assert opened["closed_tgz_sha256"] == sha256(env.out / "closed.tgz")
    assert opened["plan_path"] == str((env.out / "closed" / "s3_plan_v1.json").resolve())
    assert set(opened["theta"]) == set(S3.ESTIMATORS) and S3.DECIMAL.fullmatch(opened["t0"])
    plan = json.loads((env.out / "closed" / "s3_plan_v1.json").read_text())
    assert set(plan) == {"theta_muonh_up", "theta_s1_d0", "t0", "version", "recalibrated"}
    assert plan["version"] == 1 and plan["recalibrated"] == {} and plan["t0"] == opened["t0"]
    for key in S3.ESTIMATORS:  # the copy reads the plan as it will
        assert S3.plan_value(env.out / "closed" / "s3_plan_v1.json", f"theta_{key}") == plan[f"theta_{key}"]
        assert float(plan[f"theta_{key}"]) > 0
    ref = json.loads((env.out / "closed" / "s3_plan_ref.json").read_text())
    assert ref["plan_sha256"] == sha256(env.out / "closed" / "s3_plan_v1.json")
    with tarfile.open(env.out / "closed.tgz") as tar:
        assert sorted(tar.getnames()) == ["closed", "closed/calib_closed.json", "closed/cbs_probe.jsonl",
                                          "closed/s3_plan_ref.json", "closed/s3_plan_v1.json"]
    closed = json.loads((env.out / "closed" / "calib_closed.json").read_text())
    # the fits are those of the replays on the points written
    for key in S3.ESTIMATORS:
        pts = {int(m): (p[key]["n"], p[key]["m"], p[key]["status"]) for m, p in closed["points"].items()}
        v = CAL.window_value(CAL.replay_adapt(pts, plan[f"theta_{key}"], T), T)
        assert closed["theta"][key]["V"] == f"{v.numerator}/{v.denominator}"
    v = CAL.window_value(CAL.replay_simple(plan["t0"], T), T)
    assert closed["t0"]["V"] == f"{v.numerator}/{v.denominator}"
    assert closed["points"]["18"]["s1_d0"]["reasons"] == ["m <= 0 or not finite"]
    assert closed["points"]["14"]["muonh_up"]["reasons"] == ["invalid", "no terms"]
    assert closed["counts_closed"]["s1_d0"]["m <= 0 or not finite"] == 1


CHECKS = [
    ("job", dict(ledger=dict(job_id="49993243")), "run 1's ledger does not have job 49993242"),
    ("run_id", dict(ledger=dict(run_id=RUN1_ID.replace("49993242", "49993243"))), "does not have job 49993242"),
    ("B", dict(ledger=dict(batch_tokens=262144)), "does not have B 524288"),
    ("K", dict(ledger=dict(train_steps=3000)), "does not have K 3250"),
    ("level", dict(ledger=dict(hparams_row=dict(HP.hparams("dang", 524288)._asdict(), muon_mu=0.929))),
     "does not have level 0950"),
    ("mult", dict(ledger=dict(hparams_row=dict(HP.hparams("dang", 524288)._asdict(), muon_lr=0.018 * math.sqrt(2)))),
     "does not have multiplier 1000"),
    ("closed_sha256", dict(ledger=dict(closed_sha256="0" * 64)), "closed.tgz is missing or its SHA-256"),
    ("members_missing", dict(ledger=dict(closed_members=[])), "closed_members has 0 rows of sweep/cbs_probe.jsonl"),
    ("member_sha", "member_sha", "the SHA-256 of sweep/cbs_probe.jsonl is not the one in closed_members"),
    ("bstar", "bstar", "--bstar's SHA-256 is not the one of sec. 2"),
    ("selfcheck_mismatch", dict(selfcheck=selfcheck_record(
        results={**{k: dict(result="match") for k in CAL.CHECK_KEYS}, "i_simple_neg": dict(result="mismatch")})),
     "--selfcheck is not a match"),
    ("selfcheck_all", dict(selfcheck=selfcheck_record(all_match=False)), "--selfcheck is not a match"),
    ("selfcheck_tool", "selfcheck_tool", "made by another version of the tool"),
    ("selfcheck_hparams", "selfcheck_hparams", "made by another version of the tool"),
    ("out_exists", "out_exists", "--out exists"),
    ("out_backup", "out_backup", "--out is under a backup folder"),
    ("out_tree", "out_tree", "--out is inside a git working tree"),
]


@pytest.mark.parametrize("case, how, text", CHECKS, ids=[c[0] for c in CHECKS])
def test_7_each_check_of_sec_3_stops_with_its_name(tmp_path, capsys, case, how, text):
    kw = how if isinstance(how, dict) else {}
    env = Env(tmp_path, **kw)
    over = {}
    if how == "member_sha":
        rec = json.loads(env.ledger.read_text())
        rec["closed_members"][0]["sha256"] = "f" * 64
        env.ledger.write_text(json.dumps(rec))
    elif how == "bstar":
        other = tmp_path / "bstar.json"
        other.write_bytes(BSTAR.read_bytes() + b" ")
        over["bstar"] = other
    elif how in ("selfcheck_tool", "selfcheck_hparams"):
        # the hparams table counts: check 1 compares run 1's ledger with its row
        rec = selfcheck_record()
        field = "sha256" if how == "selfcheck_tool" else "hparams_sha256"
        assert rec["tool"]["hparams_sha256"] == sha256(REPO / "scripts" / "track3_muonh_hparams.py")
        rec["tool"][field] = "0" * 64
        env.selfcheck.write_text(json.dumps(rec))
    elif how == "out_exists":
        env.out.mkdir()
    elif how == "out_backup":
        over["out"] = tmp_path / "anvil" / "bridges2_backup_2026-11" / "calib_out"
    elif how == "out_tree":
        over["out"] = REPO / "logs" / "11-4" / "calib_out_never_made"
    code, out, err = run_calib(env, capsys, **over)
    assert code == 1 and out == "" and text in err, err
    target = over.get("out", env.out)
    assert not (target.exists() and case != "out_exists")
    if case == "out_exists":
        assert list(env.out.iterdir()) == []


POINT_EDITS = {
    "row_missing": (lambda p, e: ([r for r in p if r["m"] != 10], e), "has 0 rows of point 10"),
    "row_twice": (lambda p, e: (p + [r for r in p if r["m"] == 10], e), "has 2 rows of point 10"),
    "tokens": (lambda p, e: ([dict(r, tokens=r["tokens"] + 524288) if r["m"] == 12 else r for r in p], e),
               "the row of point 12 is not at"),
    "block": (lambda p, e: ([dict(r, block=dict(r["block"], index=3)) if r["m"] == 16 else r for r in p], e),
              "the block of point 16"),
    "block_none_ok": (lambda p, e: ([dict(r, block=None) if r["m"] == 20 else r for r in p], e),
                      "the block of point 20"),
    "event_missing": (lambda p, e: (p, [r for r in e if r.get("m") != 6]), "has 0 probe_step rows of point 6"),
    "radius_row": (lambda p, e: (p, [r for r in e if r["kind"] != "radius"]), "0 radius rows at step 0"),
}


@pytest.mark.parametrize("case", sorted(POINT_EDITS))
def test_7_the_point_rows_of_sec_4_stop(tmp_path, capsys, case):
    edit, text = POINT_EDITS[case]
    probes, events = edit(*run1_rows())
    env = Env(tmp_path, probes=probes, events=events)
    code, out, err = run_calib(env, capsys)
    assert code == 1 and out == "" and text in err, err
    assert not (env.out / "calib_open.json").exists() and not (env.out / "closed.tgz").exists()


# ----------------------------------------------------------------------------- 8. the leaks

def number_patterns(text):
    """Regexes of a decimal string and of its roundings and truncations to 3..9 significant digits, standing alone
    (no digit or point before, no digit after)."""
    d = Decimal(text)
    forms = {text, format(d.normalize(), "f")}
    for digits in range(3, 10):
        q = Decimal(1).scaleb(d.adjusted() - (digits - 1))
        for rounding in (ROUND_HALF_EVEN, ROUND_DOWN):
            forms.add(format(d.quantize(q, rounding=rounding), "f"))
            forms.add(format(d.quantize(q, rounding=rounding).normalize(), "f"))
    return [re.compile(r"(?<![0-9.])" + re.escape(f) + r"(?![0-9])") for f in forms]


def secrets_of(closed_dir):
    """The theta strings (and their roundings), the points' n and m (repr) and the plan's SHA-256."""
    plan = json.loads((closed_dir / "s3_plan_v1.json").read_text())
    pats = [p for key in S3.ESTIMATORS for p in number_patterns(plan[f"theta_{key}"])]
    closed = json.loads((closed_dir / "calib_closed.json").read_text())
    reprs = {repr(p[key][x]) for p in closed["points"].values() for key in S3.ESTIMATORS for x in ("n", "m")
             if isinstance(p[key][x], float) and len(repr(p[key][x])) >= 6}
    return pats, reprs, sha256(closed_dir / "s3_plan_v1.json")


def assert_no_leak(texts, pats, reprs, plan_sha):
    for t in texts:
        for p in pats:
            assert not p.search(t), p.pattern
        for r in reprs:
            assert r not in t, r
        assert plan_sha not in t


def test_8_no_theta_n_m_or_plan_sha_in_the_open_outputs(calib_done):
    env = calib_done["env"]
    pats, reprs, plan_sha = secrets_of(env.out / "closed")
    assert len(reprs) >= 20 and len(pats) >= 20
    assert_no_leak([(env.out / "calib_open.json").read_text(), calib_done["stdout"], calib_done["stderr"]], pats,
                   reprs, plan_sha)
    # the expected values of sec. 8 are in the closed file only
    closed = json.loads((env.out / "closed" / "calib_closed.json").read_text())
    for key in S3.ESTIMATORS:
        for level in CAL.OTHER_LEVELS:
            for how in ("kappa_w", "rho_obs"):
                assert repr(closed["expectations"][key][level][how]["expected_float"]) not in \
                    (env.out / "calib_open.json").read_text()


def test_8_the_permissions(calib_done):
    out = calib_done["env"].out
    mode = lambda p: stat.S_IMODE(p.stat().st_mode)  # noqa: E731
    assert mode(out / "closed") == 0o700 and mode(out / "closed.tgz") == 0o600
    assert all(mode(p) == 0o600 for p in (out / "closed").iterdir())


def test_8_no_leak_when_v_is_not_monotone_or_a_stage_fails(tmp_path, capsys, monkeypatch, calib_done):
    pats, reprs, plan_sha = secrets_of(calib_done["env"].out / "closed")
    real = CAL.theta_V

    def bumpy(points, Tn=T):  # the replay with a rise of 1% at theta in [0.5, 0.6)
        V = real(points, Tn)
        return lambda t: V(t) * Fraction(101, 100) if 0.5 <= t < 0.6 else V(t)
    monkeypatch.setattr(CAL, "theta_V", bumpy)
    env = Env(tmp_path / "a")
    code, out, err = run_calib(env, capsys)
    assert code == 3 and out == "" and err == "calib: V is not monotone (muonh_up); the user is asked\n"
    assert not (env.out / "calib_open.json").exists()
    monkeypatch.setattr(CAL, "theta_V", real)
    secret = repr(json.loads((calib_done["env"].out / "closed" / "calib_closed.json").read_text())
                  ["points"]["10"]["muonh_up"]["n"])

    def boom(*a, **k):
        raise ValueError(f"made-up failure holding {secret}")
    monkeypatch.setattr(CAL, "solve_t0", boom)
    env = Env(tmp_path / "b")
    code, out, err = run_calib(env, capsys)
    assert code == 1 and err == "calib: stopped at stage '7 t0' (ValueError)\n" and secret not in err
    for case, how, _ in CHECKS[:3]:
        env = Env(tmp_path / case, **how)
        code, out, err = run_calib(env, capsys)
        assert code == 1
        assert_no_leak([out, err], pats, reprs, plan_sha)


# ----------------------------------------------------------------------------- 9. recheck

TARGET = 655360.0  # 10 x 65,536: 0.9 and 1.1 of it are batches


def made_up_bstar(tmp, monkeypatch):
    path = tmp / "bstar.json"
    path.write_text(json.dumps(dict(
        levels=[dict(level="0950", calibration_target_decision_61=dict(kind="point", tokens=TARGET))],
        rho_obs=[dict(level="0929", point=1.0566), dict(level="0975", point=0.9366)])))
    monkeypatch.setattr(CAL, "BSTAR_SHA256", sha256(path))
    return path


def made_up_run(tmp, key, Bw, plan, finished=True, plan_sha=None, rows=None):
    """The base level's first adaptive run of estimator key: 1/4x up to I, then Bw to the end (every step of the
    window at Bw), or the given step rows; its s3_alg1.jsonl with points whose n / m put the target within reach."""
    run = tmp / "run"
    sweep = run / "sweep"
    sweep.mkdir(parents=True)
    (sweep / "hparams.json").write_text(json.dumps(dict(mode="adapt", level="0950", mult="1000", tokens=T,
                                                        estimator=key, plan_path=str(plan),
                                                        plan_key=f"theta_{key}")))
    (sweep / "summary.json").write_text(json.dumps(dict(finished=finished)))
    if rows is None:
        rows, read, step = [], 0, 0
        while read < T:
            B = S3.B_MIN if read < I else Bw
            rows.append(dict(step=step, read=read, B_sched=B, B_actual=min(B, T - read)))
            read, step = read + rows[-1]["B_actual"], step + 1
    write_lines(sweep / S3.STEPS_FILE, rows)
    alg = []
    for k in range(1, 13):
        read = next(r["read"] for r in rows if r["read"] >= k * I)
        el = S3.eligible(read, T)
        val = dict(n=313.6 * (1 + 0.02 * k) * 0.77, m=0.77, status="ok" if el else "no_estimate")
        other = dict(n=1.0, m=1.0, status="ok" if el else "no_estimate")
        alg.append(dict(kind="s3_alg1", k=k, step=rows.index(next(r for r in rows if r["read"] == read)), read=read,
                        m=2 * k, block=2 * k - 1, eligible=el, drive=key,
                        **{e: (val if e == key else other) for e in S3.ESTIMATORS}))
    write_lines(sweep / S3.ALG1_FILE, alg)
    write_lines(sweep / S3.PLAN_REF_FILE, [dict(plan_path=str(plan), plan_key=f"theta_{key}",
                                                plan_sha256=plan_sha or sha256(plan))])
    sha, members = make_tgz(run, [S3.ALG1_FILE, S3.PLAN_REF_FILE])
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps(dict(run_id=f"exp03-step5-muonh-s3_adapt_up_mu0950_T{T}_j1234",
                                      closed_sha256=sha, closed_members=members)))
    return run, ledger


def made_up_plan(tmp, recalibrated=None):
    plan = tmp / "plan" / "s3_plan_v1.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps(dict(theta_muonh_up="0.4123456789", theta_s1_d0="0.5123456789", t0="0.1234567890",
                                    version=1, recalibrated=recalibrated or {})))
    return plan


def run_recheck(capsys, run, ledger, plan, bstar, out):
    code = CAL.main(["recheck", "--run-dir", str(run), "--run-ledger", str(ledger), "--plan", str(plan),
                     "--bstar", str(bstar), "--out", str(out)])
    got = capsys.readouterr()
    return code, got.out, got.err


@pytest.mark.parametrize("Bw, ratio", [(589824, 0.9), (720896, 1.1)])
def test_9_recheck_passes_at_0_9_and_1_1_exactly(tmp_path, capsys, monkeypatch, Bw, ratio):
    bstar = made_up_bstar(tmp_path, monkeypatch)
    plan = made_up_plan(tmp_path)
    run, ledger = made_up_run(tmp_path, "muonh_up", Bw, plan)
    code, out, err = run_recheck(capsys, run, ledger, plan, bstar, tmp_path / "out")
    assert code == 0, err
    got = json.loads((tmp_path / "out" / "recheck_open.json").read_text())
    assert got["ratio"] == ratio and got["passed"] is True and "new_fit" not in got
    assert not (tmp_path / "out" / "closed").exists()


@pytest.mark.parametrize("key", S3.ESTIMATORS)
@pytest.mark.parametrize("Bw", [786432, 524288])
def test_9_recheck_outside_recalibrates_once_then_exit_2(tmp_path, capsys, monkeypatch, key, Bw):
    bstar = made_up_bstar(tmp_path, monkeypatch)
    plan = made_up_plan(tmp_path)
    old = json.loads(plan.read_text())
    run, ledger = made_up_run(tmp_path, key, Bw, plan)
    out = tmp_path / "out"
    code, text, err = run_recheck(capsys, run, ledger, plan, bstar, out)
    assert code == 0, err
    got = json.loads((out / "recheck_open.json").read_text())
    assert got["passed"] is False and got["ratio"] == Bw / TARGET
    assert got["calibration_run"] == json.loads(ledger.read_text())["run_id"]
    assert "not used in the comparison" in got["calibration_run_note"]
    new_path = out / "closed" / "s3_plan_v2.json"
    new = json.loads(new_path.read_text())
    assert got["plan_path"] == str(new_path.resolve())
    assert new["version"] == 2 and new["recalibrated"] == {key: got["calibration_run"]}
    assert new[f"theta_{key}"] != old[f"theta_{key}"]
    assert {k: v for k, v in new.items() if k not in (f"theta_{key}", "version", "recalibrated")} == \
        {k: v for k, v in old.items() if k not in (f"theta_{key}", "version", "recalibrated")}
    assert json.loads((out / "closed" / "s3_plan_ref.json").read_text())["plan_sha256"] == sha256(new_path)
    # the new theta is the choice of sec. 6 on the run's own points
    pts = {2 * r["k"]: (r[key]["n"], r[key]["m"], r[key]["status"] if r["eligible"] else "no_estimate")
           for r in jsonl(run / "sweep" / S3.ALG1_FILE)}
    assert CAL.solve_theta(CAL.theta_V(pts), Fraction(TARGET), key)["text"] == new[f"theta_{key}"]
    # the open output and the console hold neither theta nor the plans' SHA-256
    for t in ((out / "recheck_open.json").read_text(), text, err):
        for p in number_patterns(new[f"theta_{key}"]) + number_patterns(old[f"theta_{key}"]):
            assert not p.search(t), p.pattern
        assert sha256(new_path) not in t and sha256(plan) not in t
    # a second recalibration of the same estimator: exit 2
    plan2 = tmp_path / "second" / "s3_plan_v2.json"
    plan2.parent.mkdir()
    shutil.copy(new_path, plan2)
    run2, ledger2 = made_up_run(tmp_path / "second", key, Bw, plan2)
    code, text, err = run_recheck(capsys, run2, ledger2, plan2, bstar, tmp_path / "out2")
    assert code == 2 and "a second recalibration is not in decision 65" in err
    assert not (tmp_path / "out2" / "closed").exists()


def rows_with_window(total, count):
    """Step rows from read 0 to T: 1/4x up to the first read past 0.15 T, then the window's `count` steps summing to
    `total` (the larger ones first), then 4x and the rest to T."""
    lo = 3 * T // 20
    assert lo % S3.B_MIN == 0
    sizes = [S3.B_MIN] * (lo // S3.B_MIN + 1)
    q, r = divmod(total, count)
    sizes += [q + 1] * r + [q] * (count - r)
    rest = T - sum(sizes)
    sizes += [S3.B_MAX] * (rest // S3.B_MAX) + ([rest % S3.B_MAX] if rest % S3.B_MAX else [])
    rows, read = [], 0
    for step, b in enumerate(sizes):
        rows.append(dict(step=step, read=read, B_sched=b, B_actual=b))
        read += b
    assert read == T and sum(S3.eligible(x["read"], T) for x in rows) == count
    return rows


@pytest.mark.parametrize("bound", [Fraction(9, 10), Fraction(11, 10)])
@pytest.mark.parametrize("inside", [True, False])
def test_9_recheck_parts_just_inside_and_just_outside_0_9_and_1_1_in_fractions(tmp_path, capsys, bound, inside):
    """The repository's target, a binary float that no short decimal gives and of which 0.9 and 1.1 are no whole
    tokens: a window whose tokens / steps is the fraction of its step count nearest the bound on the inside passes,
    the next one on the outside does not. Both are within 1 / count token of the bound, nearer than a target rounded
    to the token would put it."""
    target, as_float, _ = CAL.load_target(BSTAR)
    edge = bound * target
    assert target != Fraction(repr(as_float)) and edge.denominator > 1
    lo, hi = 3 * T // 20, 9 * T // 10
    count = int((hi - lo - S3.B_MIN) / edge) + 1
    assert (edge * count).denominator > 1
    near = math.floor(edge * count) if bound > 1 else math.ceil(edge * count)
    total = near if inside else near + (1 if bound > 1 else -1)
    V = Fraction(total, count)
    assert 0 < abs(V - edge) < Fraction(1, count) and abs(V - edge) < abs(bound * round(as_float) - edge)
    assert (9 * target <= 10 * V <= 11 * target) == inside
    rows = rows_with_window(total, count)
    assert CAL.window_value(rows, T) == V
    plan = made_up_plan(tmp_path)
    run, ledger = made_up_run(tmp_path, "muonh_up", None, plan, rows=rows)
    code, out, err = run_recheck(capsys, run, ledger, plan, BSTAR, tmp_path / "out")
    assert code == 0, err
    got = json.loads((tmp_path / "out" / "recheck_open.json").read_text())
    assert got["passed"] is inside and got["ratio"] == float(V / target)
    assert ("new_fit" in got) is not inside and (tmp_path / "out" / "closed").exists() is not inside


@pytest.mark.parametrize("bound", [Fraction(9, 10), Fraction(11, 10)])
@pytest.mark.parametrize("inside", [True, False])
def test_9_recheck_parts_the_bounds_closer_than_a_double_can(tmp_path, capsys, monkeypatch, bound, inside):
    """Whole tokens in a few thousand steps keep the window's value about 1e-9 (relative) from the bound, which a
    double still resolves; with the run's window value swapped for the bound +- 1e-30 tokens, a double cannot tell
    the two sides apart (both give the ratio 0.9 or 1.1 and the same float), the fractions do."""
    target, _, _ = CAL.load_target(BSTAR)
    edge = bound * target
    eps = Fraction(1, 10 ** 30)
    V = edge + (eps if (bound > 1) != inside else -eps)
    assert float(V / target) == float(bound) and float(V) == float(edge)
    real = CAL.window_value
    # the run's rows are dicts; the replays of the recalibration (tuples) keep the real one
    monkeypatch.setattr(CAL, "window_value", lambda steps, Tn: V if isinstance(steps[0], dict) else real(steps, Tn))
    plan = made_up_plan(tmp_path)
    run, ledger = made_up_run(tmp_path, "muonh_up", 589824, plan)
    code, out, err = run_recheck(capsys, run, ledger, plan, BSTAR, tmp_path / "out")
    assert code == 0, err
    got = json.loads((tmp_path / "out" / "recheck_open.json").read_text())
    assert got["passed"] is inside and got["ratio"] == float(bound)
    assert ("new_fit" in got) is not inside


@pytest.mark.parametrize("case, text", [("unfinished", "the run did not finish"),
                                        ("plan_sha", "the plan's SHA-256 is a mismatch with --plan"),
                                        ("steps_gap", "does not read from 0 to T without a gap"),
                                        ("closed_sha", "closed.tgz is missing or its SHA-256"),
                                        ("plan_fields", "--plan does not have the fields of sec. 2")])
def test_9_recheck_stops(tmp_path, capsys, monkeypatch, case, text):
    bstar = made_up_bstar(tmp_path, monkeypatch)
    plan = made_up_plan(tmp_path)
    run, ledger = made_up_run(tmp_path, "s1_d0", 786432, plan, finished=case != "unfinished",
                              plan_sha="0" * 64 if case == "plan_sha" else None)
    if case == "steps_gap":
        rows = jsonl(run / "sweep" / S3.STEPS_FILE)
        rows[100]["read"] += 65536
        write_lines(run / "sweep" / S3.STEPS_FILE, rows)
    if case == "closed_sha":
        rec = json.loads(ledger.read_text())
        ledger.write_text(json.dumps(dict(rec, closed_sha256="0" * 64)))
    if case == "plan_fields":
        plan.write_text(json.dumps(dict(json.loads(plan.read_text()), extra="1")))
        rec = json.loads(ledger.read_text())
        run, ledger = made_up_run(tmp_path / "again", "s1_d0", 786432, plan)
    code, out, err = run_recheck(capsys, run, ledger, plan, bstar, tmp_path / "out")
    assert code == 1 and text in err and out == ""
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------- 10. the expected bias

def test_10_expected_bias_by_hand_on_flat_points(tmp_path, capsys):
    env = Env(tmp_path, flat=True)
    code, out, err = run_calib(env, capsys)
    assert code == 0, err
    closed = json.loads((env.out / "closed" / "calib_closed.json").read_text())
    plan = json.loads((env.out / "closed" / "s3_plan_v1.json").read_text())
    rho = {x["level"]: x["point"] for x in json.loads(BSTAR.read_text())["rho_obs"]}
    lo, hi = 3 * T // 20, 9 * T // 10
    assert lo == 1950 * S3.B_MIN and (2 * I - lo) // S3.B_MIN - 1 == 49

    def V(n, m, theta):  # 49 steps of 1/4x in the window before probe 2 (at 2 I), then b to the window's end
        b = min(S3.B_MAX, max(S3.B_MIN, 65536 * math.ceil(n / (float(theta) ** 2 * m) / 64)))
        c = (hi - 2 * I) // b + 1
        return Fraction(49 * S3.B_MIN + c * b, 49 + c)
    for key in S3.ESTIMATORS:
        p = closed["points"]["4"][key]
        assert all((q[key]["n"], q[key]["m"]) == (p["n"], p["m"]) for q in closed["points"].values())
        theta = plan[f"theta_{key}"]
        v1 = V(p["n"], p["m"], theta)
        assert closed["theta"][key]["V"] == f"{v1.numerator}/{v1.denominator}"
        for level in ("0929", "0975"):
            for how, r in (("kappa_w", {"0929": 1.519, "0975": 1 / 2.190}[level]), ("rho_obs", rho[level])):
                e = V(p["n"] * r, p["m"], theta) / (v1 * Fraction(r))
                got = closed["expectations"][key][level][how]
                assert got["r"] == r and got["expected"] == f"{e.numerator}/{e.denominator}"
    assert "assumption" in closed["s1_note"]
    assert "expectations" not in json.loads((env.out / "calib_open.json").read_text())


# ----------------------------------------------------------------------------- 11. selfcheck

def realistic_record(fault=None):
    """record_probe writing a row with 72 matrices, kappa_w and s1_d0's terms into cbs_probe.jsonl (as the real
    recorder does) and returning it. fault {m: 's1_nan' | 'no_kappa'}."""
    fault = fault or {}

    def record(self, model, params, names, tracker, data, *, step, tokens, m, **kw):
        mats = [dict(nu=0.3 + 0.01 * i + 0.001 * m, D0=0.02 + 0.0001 * i, ip_A=1e-4, ip_B=2e-4, wn=0.5,
                     invalid=False) for i in range(len(names))]
        row = dict(kind="cbs_probe", step=step, tokens=tokens, m=m, block=dict(index=m - 1), status="ok",
                   reason=None, matrices=mats, kappa=dict(kappa_w=1.7 + 0.01 * m, kappa_stationary=2.0),
                   alg1_terms={"s1_d0": dict(n=55.51234567 + 1.01010101 * m, m=0.01234567 * m, note=None)},
                   alg1={}, first_call=False, seconds=dict(total=0.0))
        if fault.get(m) == "s1_nan":
            row["alg1_terms"]["s1_d0"]["n"] = math.nan
        if fault.get(m) == "no_kappa":
            del row["kappa"]
        self.write(row)
        return row
    return record


def make_check(tmp, monkeypatch, faults=None):
    """The check job's four sub-runs of sec. 9 made by the real ProbeDriver in <tmp>/copy/<job>/<sub>/sweep, closed
    as the ledger's close does, with their ledgers (Bridges-2's paths in work_dir and job_dir)."""
    faults = faults or {}
    check = tmp / "copy" / "runs" / "exp03" / CHECK_NAME
    ledgers = tmp / "copy" / "ledger" / "runs"
    ledgers.mkdir(parents=True)
    plan = tmp / "check_plan.json"
    plan.write_text(json.dumps({"theta": "0.01", "t0_neg": "-0.1", "t0_stop": "0.35"}))
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: dict(
        block=blocks[m - 1], error=None, seconds=0.0, seqs=seqs))
    for sub in ("simple_neg", "simple_stop", "alg1_up", "alg1_s1"):
        out = check / sub / "sweep"
        if sub.startswith("simple"):
            key = "t0_neg" if sub == "simple_neg" else "t0_stop"
            cfg = TA.s3_config(out, "simple", CAL.CHECK_T_SIMPLE, plan=str(plan), plan_key=key,
                               t0=CAL.CHECK_SIMPLE[sub])
        else:
            monkeypatch.setattr(P.ProbeRecorder, "record_probe", realistic_record(faults.get(sub)))
            cfg = TA.s3_config(out, "adapt", CAL.CHECK_T_ALG1, estimator=CAL.CHECK_ALG1[sub], plan=str(plan),
                               plan_key="theta", probe=True)
        run_driver(tmp / f"m_{sub}", cfg, after=True)
        names = [n for n in ("cbs_probe.jsonl", S3.ALG1_FILE, S3.PLAN_REF_FILE) if (out / n).exists()]
        sha, members = make_tgz(check / sub, names)
        work = f"/ocean/projects/x/ihasegaw/runs/exp03/{CHECK_NAME}/{sub}"
        rid = f"exp03-step5-muonh-s3_check_{sub}_j50088227"
        (ledgers / f"{rid}.json").write_text(json.dumps(dict(
            run_id=rid, sub_run=sub, job_id="50088227", work_dir=work, job_dir=str(Path(work).parent),
            sweep_out=f"{work}/sweep", closed_path=f"{work}/closed.tgz", closed_sha256=sha, closed_members=members)))
    return check, ledgers


def run_selfcheck(capsys, check, ledgers, out):
    code = CAL.main(["selfcheck", "--check-dir", str(check), "--ledger-dir", str(ledgers), "--out", str(out)])
    got = capsys.readouterr()
    return code, got.out, got.err


def repack(check, ledgers, sub):
    names = [n for n in ("cbs_probe.jsonl", S3.ALG1_FILE, S3.PLAN_REF_FILE) if (check / sub / "sweep" / n).exists()]
    sha, members = make_tgz(check / sub, names)
    path = ledgers / f"exp03-step5-muonh-s3_check_{sub}_j50088227.json"
    rec = json.loads(path.read_text())
    path.write_text(json.dumps(dict(rec, closed_sha256=sha, closed_members=members)))


def test_11_selfcheck_matches_the_real_copy(tmp_path, capsys, monkeypatch):
    check, ledgers = make_check(tmp_path, monkeypatch, {"alg1_up": {4: "s1_nan"}, "alg1_s1": {4: "no_kappa"}})
    before = {p: sha256(p) for p in check.rglob("*") if p.is_file()}
    code, out, err = run_selfcheck(capsys, check, ledgers, tmp_path / "out")
    assert code == 0, err
    got = json.loads((tmp_path / "out" / "selfcheck_open.json").read_text())
    assert got["all_match"] is True and set(got["results"]) == set(CAL.CHECK_KEYS)
    assert got["tool"]["sha256"] == sha256(REPO / "scripts" / "track3_muonh_s3_calib.py")
    assert set(got["ledgers_sha256"]) == {f"exp03-step5-muonh-s3_check_{s}_j50088227" for s in
                                          ("simple_neg", "simple_stop", "alg1_up", "alg1_s1")}
    assert {p: sha256(p) for p in check.rglob("*") if p.is_file()} == before  # nothing written in the copy
    # the cases the sub-runs hold: B changed at probe 1, a NaN at probe 2 (alg1_up), an exception there (alg1_s1)
    up = jsonl(check / "alg1_up" / "sweep" / S3.ALG1_FILE)
    s1 = jsonl(check / "alg1_s1" / "sweep" / S3.ALG1_FILE)
    assert up[0]["B_next"]["0"] > up[0]["B_before"] and math.isnan(up[1]["s1_d0"]["n"])
    assert "error" in s1[1] and "s1_d0" not in s1[1]
    # the n and m of the check runs never reach the open output
    reprs = {repr(r[k][x]) for r in up + s1 for k in S3.ESTIMATORS if k in r for x in ("n", "m")
             if isinstance(r[k][x], float) and math.isfinite(r[k][x])}
    assert reprs
    for t in ((tmp_path / "out" / "selfcheck_open.json").read_text(), out, err):
        assert not any(r in t for r in reprs)


def test_11_selfcheck_finds_the_first_difference(tmp_path, capsys, monkeypatch):
    check, ledgers = make_check(tmp_path, monkeypatch)
    # (i): one B_actual of simple_neg's step 47
    path = check / "simple_neg" / "sweep" / S3.STEPS_FILE
    rows = jsonl(path)
    rows[47]["B_actual"] += 65536
    write_lines(path, rows)
    # (ii): alg1_s1's step 1100
    path = check / "alg1_s1" / "sweep" / S3.STEPS_FILE
    rows = jsonl(path)
    rows[1100]["B_sched"] = 131072
    write_lines(path, rows)
    # (iii): one bit of muonh_up's n at probe 1 of alg1_up (B stays at the cap of 4x)
    path = check / "alg1_up" / "sweep" / S3.ALG1_FILE
    rows = jsonl(path)
    n = rows[0]["muonh_up"]["n"]
    rows[0]["muonh_up"]["n"] = struct.unpack("<d", (struct.unpack("<q", struct.pack("<d", n))[0] ^ 1)
                                             .to_bytes(8, "little", signed=True))[0]
    write_lines(path, rows)
    repack(check, ledgers, "alg1_up")
    # (iii): the tokens of alg1_s1's probe 2 row
    path = check / "alg1_s1" / "sweep" / "cbs_probe.jsonl"
    rows = jsonl(path)
    rows[1]["tokens"] += 65536
    write_lines(path, rows)
    repack(check, ledgers, "alg1_s1")
    code, out, err = run_selfcheck(capsys, check, ledgers, tmp_path / "out")
    assert code == 1
    got = json.loads((tmp_path / "out" / "selfcheck_open.json").read_text())["results"]
    assert got["i_simple_neg"] == dict(result="mismatch", first_step=47)
    assert got["i_simple_stop"] == dict(result="match")
    assert got["ii_alg1_up"] == dict(result="match") and got["ii_alg1_s1"] == dict(result="mismatch", first_step=1100)
    assert got["iii_alg1_up"] == dict(result="mismatch", first_k=1, what="muonh_up n")
    assert got["iii_alg1_s1"] == dict(result="mismatch", first_k=2, what="row")


@pytest.mark.parametrize("how", ["last_dropped", "one_added"])
def test_11_selfcheck_finds_a_missing_or_an_extra_last_step(tmp_path, capsys, monkeypatch, how):
    """s3_steps.jsonl of a simple and of an adaptive sub-run one row short (its last dropped) or one row long: a
    mismatch at the step where the lengths part; the other checks stay a match."""
    check, ledgers = make_check(tmp_path, monkeypatch)
    first = {}
    for sub in ("simple_stop", "alg1_up"):
        path = check / sub / "sweep" / S3.STEPS_FILE
        rows = jsonl(path)
        if how == "last_dropped":
            first[sub] = len(rows) - 1
            rows = rows[:-1]
        else:
            first[sub] = len(rows)
            last = rows[-1]
            rows.append(dict(last, step=last["step"] + 1, read=last["read"] + last["B_actual"]))
        write_lines(path, rows)
    code, out, err = run_selfcheck(capsys, check, ledgers, tmp_path / "out")
    assert code == 1, err
    got = json.loads((tmp_path / "out" / "selfcheck_open.json").read_text())
    assert got["all_match"] is False
    assert got["results"]["i_simple_stop"] == dict(result="mismatch", first_step=first["simple_stop"])
    assert got["results"]["ii_alg1_up"] == dict(result="mismatch", first_step=first["alg1_up"])
    assert all(got["results"][k] == dict(result="match") for k in ("i_simple_neg", "ii_alg1_s1", "iii_alg1_up",
                                                                     "iii_alg1_s1"))


def test_11_selfcheck_stops_on_a_ledger_that_does_not_lead_there(tmp_path, capsys, monkeypatch):
    check, ledgers = make_check(tmp_path, monkeypatch)
    path = ledgers / "exp03-step5-muonh-s3_check_alg1_up_j50088227.json"
    rec = json.loads(path.read_text())
    path.write_text(json.dumps(dict(rec, job_dir="/ocean/elsewhere/exp03-todo9-s3-check_j1")))
    code, out, err = run_selfcheck(capsys, check, ledgers, tmp_path / "out")
    assert code == 1 and "the ledger of alg1_up does not lead to <check-dir>/alg1_up" in err
    assert not (tmp_path / "out").exists()


def test_11_the_comparison_of_iii_nan_none_and_an_exception():
    nan_neg = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]
    assert CAL.same_float(math.nan, math.nan) and CAL.same_float(None, None)
    assert CAL.same_float(CAL.as_written(nan_neg), math.nan)  # the sign a NaN loses in the copy's JSON
    assert not CAL.same_float(None, 0.0) and not CAL.same_float(0.0, -0.0) and not CAL.same_float(1.0, None)
    assert not CAL.same_float(1.0, math.nextafter(1.0, 2.0))
    probes, events = run1_rows()
    ev = next(e for e in events if e.get("m") == 4)
    row = next(r for r in probes if r["m"] == 4)
    vals, source, ok = CAL.point_values(row, ev, NAMES, W_FIRST)
    assert {k: v["status"] for k, v in vals.items()} == {"muonh_up": "ok", "s1_d0": "ok"} and ok
    for broken in (dict(row, kappa={}), dict(row, alg1_terms={"other": {}})):  # either function raises
        vals, _, _ = CAL.point_values(broken, ev, NAMES, W_FIRST)
        assert all(v["status"] == "no_estimate" and v["reasons"] == ["exception"] and v["n"] is None
                   for v in vals.values())
    vals, _, ok = CAL.point_values(row, dict(ev, w_frob=[x * (1 + 0.1 * (i == 3)) for i, x in enumerate(W_FIRST)]),
                                   NAMES, W_FIRST)
    assert ok is False and all(v["reasons"] == ["radius"] for v in vals.values())


# ----------------------------------------------------------------------------- 12. nothing written there

def test_12_nothing_is_written_next_to_the_copy_or_in_the_working_tree(calib_done, tmp_path, capsys):
    env = calib_done["env"]
    tmp = env.tmp
    after = {p.relative_to(tmp / "copy"): sha256(p) for p in (tmp / "copy").rglob("*") if p.is_file()}
    assert after == calib_done["before"]
    assert not any(p.is_relative_to(tmp / "copy") for p in env.out.rglob("*"))
    status = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "status", "--porcelain",
                             "--untracked-files=all"], capture_output=True, text=True, check=True).stdout
    assert "calib_out_never_made" not in status and "selfcheck_open" not in status and "calib_open" not in status
    for args in (["calib"] + Env(tmp_path / "e").argv(out=REPO / "x_calib_out")[1:],
                 ["selfcheck", "--check-dir", str(tmp_path), "--ledger-dir", str(tmp_path), "--out",
                  str(REPO / "x_selfcheck_out")],
                 ["recheck", "--run-dir", str(tmp_path), "--run-ledger", str(tmp_path / "l.json"), "--plan",
                  str(tmp_path / "p.json"), "--bstar", str(BSTAR), "--out", str(REPO / "x_recheck_out")]):
        CAL.main(args)
        capsys.readouterr()
    assert not any((REPO / x).exists() for x in ("x_calib_out", "x_selfcheck_out", "x_recheck_out"))


# ----------------------------------------------------------------------------- spec 11-4c sec. 8 (revision 1)

def run_recheck_latest(capsys, run, ledger, plan, latest, bstar, out):
    argv = ["recheck", "--run-dir", str(run), "--run-ledger", str(ledger), "--plan", str(plan), "--bstar", str(bstar),
            "--out", str(out)] + (["--latest-plan", str(latest)] if latest is not None else [])
    code = CAL.main(argv)
    got = capsys.readouterr()
    return code, got.out, got.err


def test_11_4c_two_estimators_recalibrated_in_turn_make_v2_then_v3(tmp_path, capsys, monkeypatch):
    """Both first runs ran on v1 and both fall outside: muonh_up's recheck makes v2 (from v1), s1_d0's recheck
    (--plan v1 --latest-plan v2) makes v3 with both new thetas and both in recalibrated. recheck_open.json names the
    latest plan's path and version, never a value."""
    bstar = made_up_bstar(tmp_path, monkeypatch)
    plan1 = made_up_plan(tmp_path)
    old = json.loads(plan1.read_text())
    run_up, led_up = made_up_run(tmp_path / "up", "muonh_up", 786432, plan1)
    code, text, err = run_recheck_latest(capsys, run_up, led_up, plan1, None, bstar, tmp_path / "out_up")
    assert code == 0, err
    v2 = tmp_path / "out_up" / "closed" / "s3_plan_v2.json"
    got = json.loads((tmp_path / "out_up" / "recheck_open.json").read_text())
    assert got["latest_version"] == 1 and got["latest_plan_path"] == str(plan1.resolve())
    run_s1, led_s1 = made_up_run(tmp_path / "s1", "s1_d0", 786432, plan1)
    code, text, err = run_recheck_latest(capsys, run_s1, led_s1, plan1, v2, bstar, tmp_path / "out_s1")
    assert code == 0, err
    got = json.loads((tmp_path / "out_s1" / "recheck_open.json").read_text())
    v3 = tmp_path / "out_s1" / "closed" / "s3_plan_v3.json"
    assert got["plan_path"] == str(v3.resolve()) and got["latest_version"] == 2
    assert got["latest_plan_path"] == str(v2.resolve())
    new2, new3 = json.loads(v2.read_text()), json.loads(v3.read_text())
    assert new3["version"] == 3 and set(new3["recalibrated"]) == {"muonh_up", "s1_d0"}
    assert new3["theta_muonh_up"] == new2["theta_muonh_up"] != old["theta_muonh_up"]
    assert new3["theta_s1_d0"] != old["theta_s1_d0"] and new3["t0"] == old["t0"]
    for t in ((tmp_path / "out_s1" / "recheck_open.json").read_text(), text, err):
        for th in (new3["theta_s1_d0"], new3["theta_muonh_up"], old["theta_s1_d0"]):
            for p in number_patterns(th):
                assert not p.search(t), p.pattern
        assert sha256(v3) not in t and sha256(v2) not in t and sha256(plan1) not in t
    # a recheck of the same estimator again: exit 2 (recalibrated in --latest-plan)
    run2, led2 = made_up_run(tmp_path / "again", "s1_d0", 786432, plan1)
    code, text, err = run_recheck_latest(capsys, run2, led2, plan1, v3, bstar, tmp_path / "out_again")
    assert code == 2 and "a second recalibration is not in decision 65" in err
    assert not (tmp_path / "out_again" / "closed").exists()


def test_11_4c_latest_plan_where_the_estimator_changed_stops(tmp_path, capsys, monkeypatch):
    bstar = made_up_bstar(tmp_path, monkeypatch)
    plan1 = made_up_plan(tmp_path)
    latest = tmp_path / "other" / "s3_plan_v2.json"
    latest.parent.mkdir()
    latest.write_text(json.dumps(dict(json.loads(plan1.read_text()), theta_s1_d0="0.9999999999", version=2)))
    run, led = made_up_run(tmp_path / "s1", "s1_d0", 786432, plan1)
    code, text, err = run_recheck_latest(capsys, run, led, plan1, latest, bstar, tmp_path / "out")
    assert code == 1 and "s1_d0 changed after the run's plan" in err and text == ""
    assert "0.9999999999" not in err and not (tmp_path / "out").exists()
    # passed: --latest-plan is not read
    run, led = made_up_run(tmp_path / "ok", "s1_d0", 589824, plan1)
    code, text, err = run_recheck_latest(capsys, run, led, plan1, tmp_path / "missing.json", bstar, tmp_path / "o2")
    assert code == 0, err
    assert json.loads((tmp_path / "o2" / "recheck_open.json").read_text())["passed"] is True
