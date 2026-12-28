"""exp07 TODO6's rules before the runs (todo/todo6.md "区間の門と乾いた試行"; design v3.1 sec. 3.2-3.7, 5.1, 5.2; the
part 18 request of 2026-12-27, sec. 3): the branch table and the handling of a missing S_2, the scales c_3 and c_r,
the LR fit, the decision functions (part 19 calls them during training), the dry run and g-hat, the frontier sets
(the hyperbola refit checked against todo5's npz, and the lower convex hull), the model of McCandlish et al. (eq. D.1)
and the interval gate.

    python -u todo6_rules.py gate --root <MyDrive/optim-cbs/exp07> --out <new folder>

writes gate.json (format exp07-todo6-gate-1; its keys action, n and reasons are what part 19 reads) and manifest.json,
and prints "gate: complete" with the files' names and SHA-256 only: no branch, no action, no value. An exception prints
its type and a text without values, leaves no file and exits with 1. No GPU is used.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


IN = _load("todo6_inputs", "exp07_todo6_inputs")
T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False

StopAndAsk = IN.StopAndAsk
INF = math.inf
NAN = math.nan

# ----------------------------------------------------------------------------- sec. 3.1: constants

B0 = 65536
STEP_BATCH = 65536
TOKEN_CAP = 800_000_000
DELTA = 0.10
GATE_LIMIT = 1.10
N_SIM = 300
N_FRONT = I5.N_RESAMPLE
N_BOOT = 1000
G_CLIP = (1.0, 30.0)
CEILING_MARK = 0.5
BORDER_REL = 1e-3
EXCL_LIMIT = 0.2
UNDEF_LIMIT = 0.025
RANK_LO, RANK_HI = FA.RANK_LO, FA.RANK_HI
Z95 = 1.96
Z99 = 2.576
SEED_FRONT = FA.SEED_SEED2 + IN.LINE
SEED_GATE = 8100
SEED_SE = 8101
SEED_RESULT = 8200
# t_{0.975, nu} for nu = 1..8 (a table, so that scipy is not needed)
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004}
GPU_TEST_MINUTES = 20.0
RUN_MINUTES = {"adapt": 39.5, "ramp": 21.1}  # design v3.1 sec. 8's high case, one run
N_CHOICES = (1, 2, 3, 4)
MODEL_BATCH = IN.B_MAIN
GATE_FORMAT = "exp07-todo6-gate-1"
MANIFEST_FORMAT = "exp07-todo6-manifest-1"

MARK_KEPT = "非有限で据え置き"
MARK_BORDER = "切り上げの境目に近い"
MARK_E1_END = "乾いた試行の終わりをE1(65,536)で代用"
MARK_CEILING = "天井の版との比が0.5を超える"
MARK_WINDOW_START = "窓の始まりの点が非有限"

ROW_NAMES = {1: "決まらない", 2: "○以下", 3: "○以上", 4: "双曲線の式に合わない",
             5: "区間の両端が有限で、seed 2の当てはめ直しのS_min,2かE_min,2が0", 6: "区間の両端が有限"}
SEEDS = dict(
    frontier=dict(seed=SEED_FRONT, call="numpy.random.default_rng(7103).normal(0.0, sigma, size=(10000, G)), once; "
                  "G = the number of line-3 groups, columns in ascending batch (missing S_2 included)"),
    gate=dict(seed=SEED_GATE, call="rng = numpy.random.default_rng([8100, i]) for i = 4p + (n - 1); "
              "obs = rng.standard_normal((300, 2)); iv = rng.standard_normal((300, 10000, 2)); column 0 adaptive, "
              "column 1 ramp; both times sigma / sqrt(n)"),
    median_se=dict(seed=SEED_SE, call="rng = numpy.random.default_rng(8101); rng.integers(0, 300, size=(1000, 300)) "
                   "once per case i = 0..7 in order; the same indices for U and U_q"),
    result=dict(seed=SEED_RESULT, call="rng = numpy.random.default_rng(8200); rng.standard_normal(10000) for the "
                "adaptive arm, then rng.standard_normal(10000) for the ramp arm (always both)"))


def finite_pos(x):
    return IN.finite_pos(x)


def group_at(groups, batch):
    return next((g for g in groups if g["batch"] == batch), None)


def expected_minutes(n, both):
    """sec. 3.1: 20 min of GPU tests plus (n + 1) runs of each arm run (record only)."""
    per = RUN_MINUTES["adapt"] + (RUN_MINUTES["ramp"] if both else 0.0)
    return GPU_TEST_MINUTES + (n + 1) * per


# ----------------------------------------------------------------------------- sec. 3.2: the branch table

def refit_zero(refit):
    """Row 5's condition on the seed-2 refit: S_min,2 or E_min,2 is 0 (a limit solution, or the value 0)."""
    if refit["solved_by"] in (FA.HOW[1], FA.HOW[2]):
        return True
    return refit["S_min_2"] == 0 or refit["E_min_2"] == 0


def branch(inp):
    """sec. 3.2.1: the first item that holds decides; outcome "d" (do not run) or "run" with the table's row."""
    out = dict(row=None, name=None, outcome=None, reasons=[], statement_kind=None, hyperbola_mismatch=None,
               refit_zero=None, excluded_share=None)
    g = group_at(inp["groups"], IN.B_MAIN)
    if g is None or not finite_pos(g["S2"]):
        out.update(outcome="d", reasons=["線3・262,144の組のS2が有限でない"])
        return out
    w = inp["window"]
    if w["status"] != "computed" or w["main_A_U"]["status"] != "computed":
        out.update(outcome="d", reasons=["窓のmain/statusかmain_A_Uのstatusがcomputedでない（B̄3が決まらない）"])
        return out
    n_used, n_excl = w["main_A_U"]["n_used"], w["main_A_U"]["n_excluded_nonfinite"]
    if n_used + n_excl <= 0:
        raise StopAndAsk("figB_windows.json: main_A_U is computed with no point in the window")
    share = n_excl / (n_used + n_excl)
    out["excluded_share"] = dict(n_used=n_used, n_excluded_nonfinite=n_excl, share=share)
    if share >= EXCL_LIMIT:
        out.update(outcome="d", reasons=["2割の規則：窓の非有限の点が2割以上"])
        return out
    fit = inp["fit"]
    st = fit["statement"]
    kind = None if st is None else st["kind"]
    out["statement_kind"] = kind
    out["hyperbola_mismatch"] = bool((fit["marks"] or {}).get("hyperbola_mismatch") is True)
    out["refit_zero"] = refit_zero(inp["refit"])
    if kind is None or kind == "undetermined":
        row = 1
    elif kind == "at_most":
        row = 2
    elif kind == "at_least":
        row = 3
    elif out["hyperbola_mismatch"]:
        row = 4
    elif kind == "interval" and out["refit_zero"]:
        row = 5
    elif kind == "interval":
        row = 6
    else:
        raise StopAndAsk("figA_lines.json: the line-3 main fit's statement has a kind the table does not know")
    out.update(row=row, name=ROW_NAMES[row])
    if row == 1:
        out.update(outcome="d", reasons=["分岐の表の行1（決まらない）"])
    else:
        out["outcome"] = "run"
    return out


def dry_end(groups):
    """sec. 3.2.2: the dry run's end token, E_2(65,536), or E_1(65,536) with a mark; None when neither is finite."""
    g = group_at(groups, B0)
    if g is not None and finite_pos(g["S2"]) and finite_pos(g["E2"]):
        return dict(token=g["E2"], source="E2", s2_missing=False, marks=[])
    if g is not None and finite_pos(g["E1"]):
        return dict(token=g["E1"], source="E1", s2_missing=True, marks=[MARK_E1_END])
    return None


def measured_range(groups, B_cap):
    """sec. 3.2.3: from E_2 of the smallest batch >= B_0 with a finite S_2 to E_2 of the largest batch <= B_cap with a
    finite S_2; undetermined (M2 not judged) with fewer than 2 such groups."""
    use = [g for g in groups if B0 <= g["batch"] <= B_cap and finite_pos(g["S2"]) and finite_pos(g["E2"])]
    if len(use) < 2:
        return dict(status="undetermined", why="fewer than 2 groups with a finite S_2 at batches >= B_0", lo=None,
                    hi=None, batch_lo=None, batch_hi=None)
    lo, hi = min(use, key=lambda g: g["batch"]), max(use, key=lambda g: g["batch"])
    return dict(status="determined", why=None, lo=lo["E2"], hi=hi["E2"], batch_lo=lo["batch"], batch_hi=hi["batch"])


def in_range(E, rng):
    if rng is None or rng["status"] != "determined" or E is None or not math.isfinite(E):
        return False
    return rng["lo"] <= E <= rng["hi"]


# ----------------------------------------------------------------------------- sec. 3.3: scales

def clip_bcrit(B_crit, B_cap):
    """clip(B_crit,3, B_0, B_cap): +inf gives B_cap, 0 gives B_0."""
    if B_crit is None or math.isnan(B_crit):
        return None
    return float(min(max(B_crit, B0), B_cap))


def scales(inp, clipv):
    w = inp["window"]
    U, N = w["main_A_U"], w["naganuma_U"]
    T_a, T_b = w["T_a"], U["T_end"]
    c3 = clipv / U["mean"]
    out = dict(clip=clipv, B_crit=inp["fit"]["B_crit"], Bbar3=U["mean"], c3=c3, c3_inv_sqrt=c3 ** -0.5,
               T_a=T_a, T_b=T_b, c_r=clipv / ((T_a + T_b) / 2), theta_S1_eff=None, theta_S1_eff_why=None,
               Bbar3_S1=None, window_marks=dict(main_A_U=list(U["marks"]), naganuma_U=list(N["marks"])),
               window_start_shift={})
    if N["status"] == "computed" and finite_pos(N["mean"]):
        out.update(Bbar3_S1=N["mean"], theta_S1_eff=(N["mean"] / clipv) ** 0.5)
    else:
        out["theta_S1_eff_why"] = "naganuma_U's window is not computed"
    for name, rec in (("main_A_U", U), ("naganuma_U", N)):
        if MARK_WINDOW_START in rec["marks"]:
            out["window_start_shift"][name] = dict(T_start=rec["T_start"], T_a=T_a)
    return out


# ----------------------------------------------------------------------------- sec. 3.4: the LR fit

def lr_fit(groups):
    """ln LR_ref = alpha + gamma ln B by least squares over every line-3 group with an lr_ref; None for fewer than 2."""
    use = [g for g in groups if g["lr_ref"] is not None]
    if len(use) < 2:
        return None
    if any(not finite_pos(g["lr_ref"]) for g in use):
        raise StopAndAsk("figA_groups.json: a line-3 lr_ref is not a positive finite number")
    x = [math.log(g["batch"]) for g in use]
    y = [math.log(g["lr_ref"]) for g in use]
    n = len(use)
    xm, ym = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - xm) ** 2 for a in x)
    sxy = math.fsum((a - xm) * (b - ym) for a, b in zip(x, y))
    gamma = sxy / sxx
    alpha = ym - gamma * xm
    return dict(alpha=alpha, gamma=gamma, batches=[g["batch"] for g in use],
                residuals=[b - (alpha + gamma * a) for a, b in zip(x, y)])


def lr_ref_of(B, fit):
    """LR_ref(B) = e^alpha B^gamma."""
    return math.exp(fit["alpha"]) * B ** fit["gamma"]


def matrix_lr(B, fit):
    """eta(B) = LR_ref(B) sqrt(B / 524,288), written as train_exp07.batch_hparams writes muon_lr."""
    return lr_ref_of(B, fit) * math.sqrt(B / T.REF_BATCH)


# ----------------------------------------------------------------------------- sec. 3.5: the decision functions

def decision_crossed(tokens_before, tokens_after):
    """The j >= 1 with tokens_before < T_4j <= tokens_after, None when there is none; ValueError for two or more
    (with B_cap <= 1,048,576 one step's tokens are fewer than the gap between neighbouring grid points)."""
    hit, j = [], 1
    while True:
        Tj = T.grid_tokens(4 * j)
        if Tj > tokens_after:
            break
        if Tj > tokens_before:
            hit.append(j)
        j += 1
    if len(hit) > 1:
        raise ValueError("one step crosses two decision points")
    return hit[0] if hit else None


def next_batch_adaptive(B_k, estimate_token, c3, B_cap):
    """The adaptive rule: B_{k+1} = max{B_k, min{B_cap, 65,536 ceil(x)}}, x = c_3 estimate / 65,536; a non-finite
    estimate keeps B_k. Also m = floor(x + 0.5) and the border mark (m >= 1 and |x - m| <= 1e-3 m)."""
    if FB.nonfinite(estimate_token):
        return dict(batch=B_k, x=None, m=None, kept_nonfinite=True, near_border=False, marks=[MARK_KEPT])
    x = c3 * estimate_token / STEP_BATCH
    nxt = max(B_k, min(B_cap, STEP_BATCH * math.ceil(x)))
    m = math.floor(x + 0.5)
    near = m >= 1 and abs(x - m) <= BORDER_REL * m
    return dict(batch=nxt, x=x, m=m, kept_nonfinite=False, near_border=near, marks=[MARK_BORDER] if near else [])


def next_batch_ramp(B_k, tokens_k, c_r, B_cap):
    """The ramp rule: B_{k+1} = max{B_k, min{B_cap, 65,536 ceil(c_r T_k / 65,536)}}, T_k the tokens consumed by the
    decision step."""
    x = c_r * tokens_k / STEP_BATCH
    return dict(batch=max(B_k, min(B_cap, STEP_BATCH * math.ceil(x))), x=x)


def _ratio(a, b):
    return None if FB.nonfinite(a) or FB.nonfinite(b) else a / b


def decision_diagnostics(values):
    """design v3.1 sec. 3.6's records 2 and 3 from values in todo5_figb.point_values' form (numbers, not JSON forms):
    main_A_U / ceiling, main_A_U / main_A_L, main_A_U / B_U (tokens; null when either side is non-finite), and the mark
    for a ceiling ratio above 0.5."""
    if values is None:
        return dict(ceiling_ratio=None, U_over_L=None, U_over_B=None, ceiling_mark=False)
    u = values["main_A_U"]["token"]
    cr = _ratio(u, values["ceiling"]["token"])
    return dict(ceiling_ratio=cr, U_over_L=_ratio(u, values["main_A_L"]["token"]),
                U_over_B=_ratio(u, values["B_U"]["token"]), ceiling_mark=cr is not None and cr > CEILING_MARK)


# ----------------------------------------------------------------------------- sec. 3.6: the dry run and g-hat

def grid_j_of_step(step, batch, j_max=64):
    """The j >= 1 whose decision step ceil(T_4j / batch) is step (None if there is none)."""
    for j in range(1, j_max + 1):
        s = -(-T.grid_tokens(4 * j) // batch)
        if s == step:
            return j
        if s > step:
            return None
    return None


def dry_run(points_small, points_main, end_token, c3, B_cap):
    """sec. 3.6: the adaptive rule on line 3's 65,536 seed-2 estimates (grid4 points from T_4 to before the end
    token), diagnostics, g-hat and the 65,536 / 262,144 ratio at the same grid index j."""
    T4 = T.grid_tokens(4)
    pts = sorted((p for p in points_small if "grid4" in p["kinds"] and T4 <= p["tokens"] < end_token),
                 key=lambda p: p["step"])
    B, rows = B0, []
    for p in pts:
        d = next_batch_adaptive(B, p["value"], c3, B_cap)
        rows.append(dict(step=p["step"], tokens=p["tokens"], status=p["status"], value=p["value"],
                         batch_before=B, batch_after=d["batch"], x=d["x"], m=d["m"], marks=d["marks"],
                         diagnostics=decision_diagnostics(p["values"])))
        B = d["batch"]
    reasons = []
    if all(r["batch_after"] == B0 for r in rows):
        reasons.append("乾いた試行で一度もB0から変わらない")
    elif rows[0]["batch_after"] == B_cap:
        reasons.append("乾いた試行で最初の点でB_capになる")
    fin = [r["value"] for r in rows if r["value"] is not None]
    g = dict(status=None, raw=None, value=None, n_finite=len(fin), why=None)
    if len(fin) < 4:
        g.update(status="undetermined", why="fewer than 4 finite points")
        reasons.append("乾いた試行の有限の点が4点未満（ĝが決まらない）")
    else:
        raw = math.sqrt(fin[-2] * fin[-1]) / math.sqrt(fin[0] * fin[1])
        g.update(status="determined", raw=raw, value=min(max(raw, G_CLIP[0]), G_CLIP[1]))
    main_by_step = {p["step"]: p for p in points_main if "grid4" in p["kinds"]}
    pairs = []
    for r in rows:
        j = grid_j_of_step(r["step"], B0)
        if j is None:
            continue
        q = main_by_step.get(-(-T.grid_tokens(4 * j) // MODEL_BATCH))
        if r["status"] != "estimated" or q is None or q["status"] != "estimated":
            continue
        pairs.append(dict(j=j, step_small=r["step"], step_main=q["step"], value_small=r["value"],
                          value_main=q["value"], ratio=_ratio(r["value"], q["value"])))
    return dict(points=rows, n_points=len(rows), n_nonfinite=sum(1 for r in rows if r["value"] is None),
                n_ceiling_marked=sum(1 for r in rows if r["diagnostics"]["ceiling_mark"]),
                n_border=sum(1 for r in rows if MARK_BORDER in r["marks"]),
                batches_after=[r["batch_after"] for r in rows], g_hat=g, ratio_small_main=pairs, d_reasons=reasons)


# ----------------------------------------------------------------------------- sec. 3.7: the frontier sets

def frontier_noise(sigma, G, n_front=N_FRONT):
    return np.random.default_rng(SEED_FRONT).normal(0.0, sigma, size=(n_front, G))


def s2_columns(groups):
    """The columns (indices into the line-3 groups in ascending batch) of the groups with a finite S_2, as todo5's
    seed2_refit chooses them."""
    return [i for i, g in enumerate(groups) if IN.finite(g["S2"])]


def hyperbola_refit(groups, noise):
    """The seed-2 refit's 10,000 fits: todo5_figa.fit_many on ln S_2 + the noise of those groups' columns."""
    use = s2_columns(groups)
    yy = [math.log(groups[i]["S2"]) for i in use]
    Bv = np.array([groups[i]["batch"] for i in use], dtype=np.float64)
    fr = FA.fit_many(np.array(yy)[None, :] + noise[:, use], Bv)
    return np.exp(fr["logS"]), np.exp(fr["logE"])


def check_refit(inp, noise):
    """sec. 3.7.2: the refit record's rng and, when todo5 wrote the arrays, the arrays rebuilt bit for bit. Returns
    (S_min sets, E_min sets) or None when there are no arrays (no hyperbola sets)."""
    rf, groups = inp["refit"], inp["groups"]
    batches = [g["batch"] for g in groups]
    if rf["rng"]["seed"] != SEED_FRONT or rf["rng"]["sd"] != inp["sigma"] or rf["rng"]["columns"] != batches:
        raise StopAndAsk("figA_seed2_refit.json: lines/[line=3]/fits/main/rng is not seed 7103, sigma-hat and every "
                         "line-3 batch")
    S_arr, E_arr = rf["arrays"]["S_min"], rf["arrays"]["E_min"]
    if rf["status"] != "fitted" or inp["sigma"] is None:
        return None
    if S_arr is None or E_arr is None:
        raise StopAndAsk("figA_seed2_refit.npz: l3_main_S_min or l3_main_E_min is missing for a fitted refit")
    S_b, E_b = hyperbola_refit(groups, noise)
    if not (np.array_equal(S_b, S_arr) and np.array_equal(E_b, E_arr)):
        raise StopAndAsk("figA_seed2_refit.npz: the rebuilt refit is not bit for bit l3_main_S_min and l3_main_E_min")
    return S_b, E_b


def hyper_front(S_min, E_min, E):
    """S_front(E) = S_min E / (E - E_min); NaN (undefined) for E <= E_min (checked first), 0 for S_min = 0, S_min for
    E_min = 0. Broadcasts."""
    S_min, E_min, E = np.broadcast_arrays(np.asarray(S_min, dtype=np.float64), np.asarray(E_min, dtype=np.float64),
                                          np.asarray(E, dtype=np.float64))
    undef = ~(E > E_min)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        val = np.where(S_min == 0, 0.0, np.where(E_min == 0, S_min, S_min * E / (E - E_min)))
    return np.where(undef, np.nan, val)


def lower_hull(x, y):
    """The lower convex hull (the lower half of the monotone chain) of points (x, y): vertices in ascending x; of points
    with the same x the lower is kept."""
    pts = sorted(zip(x, y))
    uniq = []
    for p in pts:
        if not uniq or p[0] != uniq[-1][0]:
            uniq.append(p)
    hull = []
    for p in uniq:
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) <= 0:
            hull.pop()
        hull.append(p)
    return hull


def hull_arrays(xs, ys):
    """Hulls of several point sets, rows of xs and ys (N, k): vertices padded with NaN, and their numbers."""
    N, k = xs.shape
    HX, HY = np.full((N, k), np.nan), np.full((N, k), np.nan)
    NV = np.zeros(N, dtype=np.int64)
    for b in range(N):
        h = lower_hull(xs[b].tolist(), ys[b].tolist())
        NV[b] = len(h)
        HX[b, :len(h)] = [p[0] for p in h]
        HY[b, :len(h)] = [p[1] for p in h]
    return HX, HY, NV


def hull_eval(HX, HY, NV, lnE):
    """y on each set's hull at lnE (broadcast against the sets' last axis): linear between neighbouring vertices
    inside [first vertex, last vertex], NaN (undefined) outside, at a NaN lnE, or for a set with fewer than 2 vertices."""
    lnE = np.asarray(lnE, dtype=np.float64)
    shape = np.broadcast_shapes(lnE.shape, HX[:, 0].shape)
    out = np.full(shape, np.nan)
    done = np.zeros(shape, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in range(HX.shape[1] - 1):
            x0, x1, y0, y1 = HX[:, k], HX[:, k + 1], HY[:, k], HY[:, k + 1]
            hit = (k + 1 < NV) & (lnE >= x0) & (lnE <= x1) & ~done
            y = y0 + (lnE - x0) * (y1 - y0) / (x1 - x0)
            out = np.where(hit, y, out)
            done |= hit
    return out


def safe_log(E):
    E = np.asarray(E, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(E > 0, np.log(np.where(E > 0, E, 1.0)), np.nan)


class Frontier:
    """A frontier with its point estimate and its 10,000 sets: point(E) and sets(E) give S, NaN where undefined."""

    def __init__(self, kind, point_fn, sets_fn, record):
        self.kind, self._point, self._sets, self.record = kind, point_fn, sets_fn, record

    def point(self, E):
        return float(self._point(np.asarray(E, dtype=np.float64)))

    def point_many(self, E):
        return self._point(np.asarray(E, dtype=np.float64))

    def sets(self, E):
        return self._sets(np.asarray(E, dtype=np.float64))


def hyperbola_frontier(refit, sets):
    S0, E0 = refit["S_min_2"], refit["E_min_2"]
    S_b, E_b = sets
    return Frontier("hyperbola", lambda E: hyper_front(S0, E0, E), lambda E: hyper_front(S_b, E_b, E),
                    dict(kind="hyperbola", S_min=S0, E_min=E0, batches=refit["batches"]))


def hull_frontier(groups, noise):
    """sec. 3.7.4: the lower hull of (ln E_2, ln S_2) of the groups with a finite S_2, and its sets with the noise
    added to both coordinates; None with fewer than 2 points."""
    use = [i for i in s2_columns(groups) if finite_pos(groups[i]["E2"])]
    if len(use) < 2:
        return None
    x = np.array([math.log(groups[i]["E2"]) for i in use])
    y = np.array([math.log(groups[i]["S2"]) for i in use])
    PX, PY, PN = hull_arrays(x[None, :], y[None, :])
    nz = noise[:, use]
    HX, HY, NV = hull_arrays(x[None, :] + nz, y[None, :] + nz)

    def point(E):
        return np.exp(hull_eval(PX, PY, PN, safe_log(E)[..., None])[..., 0])

    def sets(E):
        return np.exp(hull_eval(HX, HY, NV, safe_log(E)))
    verts = [dict(lnE=float(PX[0, k]), lnS=float(PY[0, k])) for k in range(int(PN[0]))]
    return Frontier("hull", point, sets, dict(kind="hull", batches=[groups[i]["batch"] for i in use],
                                              vertices=verts))


def build_frontier(inp, row, noise):
    """sec. 3.9.2: row 6 the seed-2 refit's hyperbola, rows 4 and 5 the hull; (frontier or None, why)."""
    if row == 6:
        sets = check_refit(inp, noise)
        if inp["refit"]["status"] != "fitted" or sets is None:
            return None, "the seed-2 refit is not fitted or has no sets"
        return hyperbola_frontier(inp["refit"], sets), None
    check_refit(inp, noise)
    f = hull_frontier(inp["groups"], noise)
    return (f, None) if f is not None else (None, "the hull has fewer than 2 points")


# ----------------------------------------------------------------------------- sec. 3.8: the model of McCandlish et al.

class NoiseModel:
    """B_noise(s) = b_0 g^(s / S), b_0 = B ln g / (g - 1) (B for g = 1), with S = S-hat and B = E-hat / S-hat; its mean
    over [0, S] is B."""

    def __init__(self, S_hat, E_hat, g):
        self.S, self.E, self.g = float(S_hat), float(E_hat), float(g)
        self.B = self.E / self.S
        self.b0 = self.B if self.g == 1.0 else self.B * math.log(self.g) / (self.g - 1.0)

    def noise(self, s):
        return self.b0 if self.g == 1.0 else self.b0 * self.g ** (s / self.S)

    def integral(self, sa, sb):
        if self.g == 1.0:
            return self.b0 * (sb - sa)
        return self.b0 * self.S * (self.g ** (sb / self.S) - self.g ** (sa / self.S)) / math.log(self.g)

    def advance(self, s, B, n):
        """s after n steps at batch B: the root of B (y - s) + I(s, y) = n B, by bisection to a relative width 1e-12."""
        if n == 0:
            return s
        lo, hi = s, s + n
        target = n * B
        while hi - lo > 1e-12 * abs(hi):
            mid = (lo + hi) / 2
            if mid == lo or mid == hi:
                break
            if B * (mid - s) + self.integral(s, mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def front(self, E):
        return float(hyper_front(self.S, self.E, E))


def model_scale(model, clipv):
    """The model's 262,144 run read as Figure B's window: grid points j = 0, 1, ... at step ceil(T_4j / 262,144), the
    value B_noise at that step; T_a the first point at step >= 100; E_t = 262,144 S + E; todo5_figb.window's mean."""
    E_t = MODEL_BATCH * model.S + model.E
    pts, j = [], 0
    while True:
        step = -(-T.grid_tokens(4 * j) // MODEL_BATCH)
        tok = step * MODEL_BATCH
        s = model.advance(0.0, MODEL_BATCH, step)
        pts.append(dict(step=step, tokens=tok, kinds=["grid4"], status="estimated",
                        values={"main_A_U": {"token": model.noise(s)}}))
        if tok > E_t and step >= I5.STEP_MIN_DRAW:
            break
        j += 1
    run = dict(points=pts)
    T_a = FB.first_drawn_tokens(run)
    if T_a is None or E_t <= T_a:
        return dict(status="undetermined", why="E_t <= T_a", E_t=E_t, T_a=T_a)
    w = FB.window(run, E_t, "main_A_U", None, T_a)
    if w["status"] != "computed":
        return dict(status="undetermined", why="the model's window is not computed", E_t=E_t, T_a=T_a)
    return dict(status="computed", why=None, E_t=E_t, T_a=T_a, mean=w["mean"], c3=clipv / w["mean"],
                c_r=clipv / ((T_a + E_t) / 2), n_points=len(pts))


def model_run(model, decide, B_start=B0):
    """One rule in the model, decision by decision (the request's sec. 3.8): S (not an integer), E, B_x, the batch
    sequence; status "unreached" past 8e8 tokens."""
    s, tok, steps, B = 0.0, 0, 0, B_start
    seq = [dict(tokens=0, batch=B)]
    j = 1
    while True:
        while T.grid_tokens(4 * j) <= tok:
            j += 1
        Tj = T.grid_tokens(4 * j)
        n = -(-(Tj - tok) // B)
        tok_d = tok + B * n
        need = B * (model.S - s) + model.integral(s, model.S)
        if tok + need <= tok_d:
            E = tok + need
            if E > TOKEN_CAP:
                return dict(status="unreached", S=None, E=None, Bx=None, batches=seq)
            return dict(status="reached", S=steps + (model.S - s) + model.integral(s, model.S) / B, E=E, Bx=B,
                        batches=seq)
        s = model.advance(s, B, n)
        tok, steps = tok_d, steps + n
        if tok > TOKEN_CAP:
            return dict(status="unreached", S=None, E=None, Bx=None, batches=seq)
        nb = decide(j, s, tok, B)
        if nb != B:
            seq.append(dict(tokens=tok, batch=nb))
        B = nb
        j += 1


def model_rules(model, clipv, B_cap):
    """The adaptive, ramp and fixed-first rules in the model with its own scales c_3,m and c_r,m; r on the model's
    frontier, q = r_ad / r_rp."""
    sc = model_scale(model, clipv)
    out = dict(S_hat=model.S, E_hat=model.E, B_hat=model.B, g=model.g, b0=model.b0, scale=sc, rules={}, q=None,
               fixed_over_ramp=None)
    if sc["status"] != "computed":
        return out
    c3m, crm = sc["c3"], sc["c_r"]

    def adapt(j, s, tok, B):
        return next_batch_adaptive(B, model.noise(s), c3m, B_cap)["batch"]

    def ramp(j, s, tok, B):
        return next_batch_ramp(B, tok, crm, B_cap)["batch"]

    def first(j, s, tok, B):
        return adapt(j, s, tok, B) if j == 1 else B
    for name, fn in (("adapt", adapt), ("ramp", ramp), ("fixed_first", first)):
        res = model_run(model, fn)
        res["r"] = None if res["status"] != "reached" else res["S"] / model.front(res["E"])
        out["rules"][name] = res
    ra, rr, rf = (out["rules"][k]["r"] for k in ("adapt", "ramp", "fixed_first"))
    if ra is not None and rr is not None:
        out["q"] = ra / rr
    if rf is not None and rr is not None:
        out["fixed_over_ramp"] = rf / rr
    return out


def model_inputs(inp, row):
    """sec. 3.8's S-hat and E-hat: rows 4 and 6 the seed-2 refit, row 5 (and row 4 with a zero refit value; the user's
    decision of 2026-12-27) the Figure A main fit."""
    rf, fit = inp["refit"], inp["fit"]
    if row == 6 or (row == 4 and not refit_zero(rf)):
        return rf["S_min_2"], rf["E_min_2"], "seed-2 refit"
    return fit["S_min"], fit["E_min"], "Figure A main fit"


# ----------------------------------------------------------------------------- sec. 3.9: the interval gate

def upper_end(values, undefined, rank_hi=RANK_HI):
    """The upper end along the last axis: undefined sets at +inf, ascending, the rank_hi-th."""
    return np.sort(np.where(undefined, INF, values), axis=-1)[..., rank_hi - 1]


def lower_end(values, undefined, rank_lo=RANK_LO):
    return np.sort(np.where(undefined, 0.0, values), axis=-1)[..., rank_lo - 1]


def sim_arm(front, true_pt, eo, eb, rng, rank_hi=RANK_HI):
    """Each simulated observation of one arm and its interval: S_o = S_t e^eo, E_o = E_t + B_x S_t (e^eo - 1); S^b =
    S_o e^eb, E^b = E_o + B_x S_o (e^eb - 1), r^b = S^b / F^b(E^b). M2 is judged when E_o is in the range and at most
    2.5% of the sets are undefined; U = +inf otherwise."""
    S_t, E_t, Bx = true_pt["S"], true_pt["E"], true_pt["Bx"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        S_o = S_t * np.exp(eo)
        E_o = E_t + Bx * S_t * (np.exp(eo) - 1.0)
        S_b = S_o[:, None] * np.exp(eb)
        E_b = E_o[:, None] + Bx * S_o[:, None] * (np.exp(eb) - 1.0)
        r_b = S_b / front.sets(E_b)
    undef = np.isnan(r_b)
    share = undef.sum(axis=1) / r_b.shape[1]
    if rng is None or rng["status"] != "determined":
        inr = np.zeros(E_o.shape, dtype=bool)
    else:
        inr = (E_o >= rng["lo"]) & (E_o <= rng["hi"])
    judged = inr & (share <= UNDEF_LIMIT)
    U = np.where(judged, upper_end(r_b, undef, rank_hi), INF)
    return dict(U=U, judged=judged, r_b=r_b, undef=undef)


def q_upper(ad, rp, rank_hi=RANK_HI):
    """U_q per simulation: q^b = r_ad^b / r_rp^b where both are defined (inf / inf undefined), the upper end; +inf when
    either arm is not judged."""
    with np.errstate(invalid="ignore", divide="ignore"):
        q = ad["r_b"] / rp["r_b"]
    undef = ad["undef"] | rp["undef"] | np.isnan(q)
    return np.where(ad["judged"] & rp["judged"], upper_end(q, undef, rank_hi), INF)


def median_se(values, idx):
    """The SD (ddof 1) of the medians of values[idx] (rows of idx); None with a reason when a median is +inf."""
    med = np.median(values[idx], axis=1)
    if np.isinf(med).any():
        return None, "中央値が+∞を含む"
    return float(np.std(med, ddof=1)), None


def true_points(front, model_res, model, clipv, B_cap):
    """sec. 3.9.3: the knee (M2 only) E = 2 E-hat, B_x = 65,536 ceil(clip(B-hat) / 65,536), S = F(E); the model's
    positions (E, B_x) of the adaptive and ramp rules, S = F(E). None where F(E) is undefined or the rule is unreached."""
    def at(E, Bx):
        if E is None:
            return None
        S = front.point(E)
        return None if math.isnan(S) else dict(S=S, E=E, Bx=Bx)
    Bk = STEP_BATCH * math.ceil(min(max(model.B, B0), B_cap) / STEP_BATCH)
    out = dict(knee=at(2.0 * model.E, Bk))
    for name in ("adapt", "ramp"):
        r = model_res["rules"].get(name)
        out[name] = None if r is None or r["status"] != "reached" else at(r["E"], r["Bx"])
    return out


def run_gate(front, pts, rng, sigma, *, n_sim=N_SIM, n_front=N_FRONT, n_boot=N_BOOT, rank_hi=RANK_HI):
    """sec. 3.9.5-3.9.7: the eight cases i = 4p + (n - 1), the medians, their standard errors, the choice."""
    knee, ad, rp = pts["knee"], pts["adapt"], pts["ramp"]
    knee_used = knee is not None and in_range(knee["E"], rng)
    ad_ok = ad is not None and in_range(ad["E"], rng)
    rp_ok = rp is not None and in_range(rp["E"], rng)
    cases, store = [], {}
    for i in range(8):
        p, n = i // 4, i % 4 + 1
        sd = sigma / math.sqrt(n)
        g = np.random.default_rng([SEED_GATE, i])
        obs = g.standard_normal((n_sim, 2))
        iv = g.standard_normal((n_sim, n_front, 2))
        case = dict(i=i, p=p, n=n, sd=sd, simulated=False, why=None, U_median=None, U_se=None, U_se_why=None,
                    M2_not_judged_share=None, Uq_median=None, Uq_se=None, Uq_se_why=None, M4_not_judged_share=None,
                    good_probability=None)
        if p == 0:
            if not knee_used:
                case["why"] = "the knee is not used (its E is out of the range or F(E) is undefined)"
            else:
                a = sim_arm(front, knee, obs[:, 0] * sd, iv[:, :, 0] * sd, rng, rank_hi)
                store[i] = dict(U=a["U"])
                case.update(simulated=True, U_median=float(np.median(a["U"])),
                            M2_not_judged_share=float(1.0 - a["judged"].mean()))
        else:
            if not ad_ok:
                case["why"] = "the model's adaptive position is out of the range (M2 and M4 do not pass)"
            else:
                a = sim_arm(front, ad, obs[:, 0] * sd, iv[:, :, 0] * sd, rng, rank_hi)
                case.update(simulated=True, U_median=float(np.median(a["U"])),
                            M2_not_judged_share=float(1.0 - a["judged"].mean()))
                store[i] = dict(U=a["U"])
                if rp_ok:
                    r = sim_arm(front, rp, obs[:, 1] * sd, iv[:, :, 1] * sd, rng, rank_hi)
                    Uq = q_upper(a, r, rank_hi)
                    good_pt = dict(ad, S=0.9 * front.point(ad["E"]))
                    a9 = sim_arm(front, good_pt, obs[:, 0] * sd, iv[:, :, 0] * sd, rng, rank_hi)
                    Uq9 = q_upper(a9, r, rank_hi)
                    store[i]["Uq"] = Uq
                    case.update(Uq_median=float(np.median(Uq)),
                                M4_not_judged_share=float(1.0 - (a["judged"] & r["judged"]).mean()),
                                good_probability=float((Uq9 < 1.0).mean()))
                else:
                    case["why"] = "the model's ramp position is out of the range (M4 does not pass)"
        cases.append(case)
    se = np.random.default_rng(SEED_SE)
    for i in range(8):
        idx = se.integers(0, n_sim, size=(n_boot, n_sim))
        if i in store:
            cases[i]["U_se"], cases[i]["U_se_why"] = median_se(store[i]["U"], idx)
            if "Uq" in store[i]:
                cases[i]["Uq_se"], cases[i]["Uq_se_why"] = median_se(store[i]["Uq"], idx)
    choice = []
    for n in N_CHOICES:
        kc, mc = cases[n - 1], cases[4 + n - 1]
        m2_model = mc["U_median"] if ad_ok else INF
        u_m2 = max(kc["U_median"], m2_model) if knee_used else m2_model
        u_m4 = mc["Uq_median"] if (ad_ok and rp_ok) else INF
        choice.append(dict(n=n, U_M2=u_m2, U_M4=u_m4, M2_pass=u_m2 <= GATE_LIMIT, M4_pass=u_m4 <= GATE_LIMIT,
                           minutes_both=expected_minutes(n, True), minutes_adaptive_only=expected_minutes(n, False)))
    both = [c["n"] for c in choice if c["M2_pass"] and c["M4_pass"]]
    m2 = [c["n"] for c in choice if c["M2_pass"]]
    if both:
        action, n, why = "run_both", both[0], "門のM2とM4がどちらも1.10以下になる最小の本数"
    elif m2:
        action, n, why = "run_adaptive_only", m2[0], "門のM2だけが1.10以下になる最小の本数（(c)）"
    else:
        action, n, why = "do_not_run", None, "門のM2が1.10以下になる本数がない（(d)）"
    return dict(knee_used=knee_used, knee_why=None if knee_used else "膝のEが範囲の外かF(E)が定義なし：M2は模型の位置だけで見る",
                adapt_in_range=ad_ok, ramp_in_range=rp_ok, cases=cases, choice=choice, action=action, n=n, why=why)


# ----------------------------------------------------------------------------- sec. 3.10: the whole gate

def front_points_record(pts):
    return {k: (None if v is None else dict(S=v["S"], E=v["E"], Bx=v["Bx"])) for k, v in pts.items()}


def stage_common(inp):
    """sec. 3.2-3.4 (with the dry run's end and the range): every record up to the scales and the LR fit, and the
    reasons for (d) found on the way (the first stage that gives (d) ends the computation)."""
    rec = dict(branch=branch(inp), s2_missing=None, range=None, lr_fit=None, scales=None, reasons=[], stopped_at=None)
    if rec["branch"]["outcome"] == "d":
        rec.update(reasons=list(rec["branch"]["reasons"]), stopped_at="branch")
        return rec
    end = dry_end(inp["groups"])
    rec["s2_missing"] = dict(small_S2_missing=end is None or end["s2_missing"],
                             dry_end=None if end is None else dict(token=end["token"], source=end["source"],
                                                                   marks=end["marks"]),
                             missing_batches=[g["batch"] for g in inp["groups"] if not finite_pos(g["S2"])])
    if end is None:
        rec.update(reasons=["65,536のS2とE1がどちらも有限でない（乾いた試行の終わりが決まらない）"],
                   stopped_at="s2_missing")
        return rec
    rec["range"] = measured_range(inp["groups"], inp["B_cap"])
    fit = lr_fit(inp["groups"])
    if fit is None:
        rec.update(reasons=["学習率の当てはめに使えるlr_refの組が2つ未満"], stopped_at="lr_fit")
        return rec
    rec["lr_fit"] = fit
    clipv = clip_bcrit(inp["fit"]["B_crit"], inp["B_cap"])
    if clipv is None:
        rec.update(reasons=["線3の主の当てはめのB_critがない"], stopped_at="scales")
        return rec
    rec["scales"] = scales(inp, clipv)
    return rec


def compute_gate(inp, *, n_sim=N_SIM, n_front=N_FRONT, n_boot=N_BOOT, rank_hi=RANK_HI):
    """sec. 3.2-3.9 in order: the gate.json record (without its inputs)."""
    rec = stage_common(inp)
    rec.update(dry_run=None, g_hat=None, frontier=None, model=None, gate=None, action=None, n=None)
    groups, B_cap = inp["groups"], inp["B_cap"]
    rec["B_cap"], rec["sigma"], rec["sigma_m"] = B_cap, inp["sigma"], inp["sigma_m"]
    rec["groups"] = [dict(name=f"l3_b{g['batch']}_s2", batch=g["batch"], lr_ref=g["lr_ref"], S1=g["S1"], S2=g["S2"],
                          E1=g["E1"], E2=g["E2"]) for g in groups]

    def stop(reasons, where):
        rec.update(action="do_not_run", n=None, reasons=list(reasons), stopped_at=where)
        return rec
    if rec["stopped_at"] is not None:
        return stop(rec["reasons"], rec["stopped_at"])
    row, sc = rec["branch"]["row"], rec["scales"]
    dr = dry_run(inp["points"][B0], inp["points"][IN.B_MAIN], rec["s2_missing"]["dry_end"]["token"], sc["c3"], B_cap)
    rec["dry_run"], rec["g_hat"] = dr, dr["g_hat"]
    if dr["d_reasons"]:
        return stop(dr["d_reasons"], "dry_run")
    if inp["sigma"] is None:
        return stop(["σ̂がない（frontierの乱数を作れない）"], "frontier")
    noise = frontier_noise(inp["sigma"], len(groups), n_front)
    if row in (2, 3):
        check_refit(inp, noise)
        rec["frontier"] = dict(kind=None, why="rows 2 and 3 compute no gate", refit_checked=True)
        rec.update(action="run_adaptive_only", n=1,
                   reasons=[f"分岐の表の行{row}（{ROW_NAMES[row]}）：門を計算せず、適応の腕だけを選ばないrun 1本で走らせる"])
        return rec
    front, why = build_frontier(inp, row, noise)
    if front is None:
        rec["frontier"] = dict(kind=None, why=why)
        return stop([f"必要なfrontierが作れない（{why}）：門はM2を通さない"], "frontier")
    rec["frontier"] = dict(front.record, why=None)
    S_hat, E_hat, src = model_inputs(inp, row)
    if not (finite_pos(S_hat) and finite_pos(E_hat)):
        rec["model"] = dict(status="undetermined", source=src, why="S-hat or E-hat is not a positive finite number")
        return stop(["模型が作れない（S-hatかE-hatが正の有限の数でない）：門はM2を通さない"], "model")
    model = NoiseModel(S_hat, E_hat, dr["g_hat"]["value"])
    mres = model_rules(model, sc["clip"], B_cap)
    mres.update(source=src)
    if mres["scale"]["status"] != "computed":
        mres["status"] = "undetermined"
        rec["model"] = mres
        return stop(["模型が作れない（模型の窓が決まらない）：門はM2を通さない"], "model")
    mres["status"] = "computed"
    rec["model"] = mres
    pts = true_points(front, mres, model, sc["clip"], B_cap)
    gate = run_gate(front, pts, rec["range"], inp["sigma"], n_sim=n_sim, n_front=n_front, n_boot=n_boot,
                    rank_hi=rank_hi)
    gate["true_points"] = front_points_record(pts)
    rec["gate"] = gate
    rec.update(action=gate["action"], n=gate["n"], reasons=[gate["why"]])
    if gate["action"] == "do_not_run":
        rec["stopped_at"] = "gate"
    return rec


def gate_record(inp, comp):
    """gate.json: the format, the conclusion keys first, the inputs (names and SHA-256), the computation, the seeds and
    the versions."""
    out = dict(format=GATE_FORMAT, action=comp["action"], n=comp["n"], reasons=comp["reasons"],
               inputs=dict(summary=inp["summary"], folders=inp["folders"], files=inp["inputs"], tools=inp["tools"],
                           for_cd=inp["for_cd"]),
               numpy=np.__version__, seeds=SEEDS,
               constants=dict(B0=B0, step=STEP_BATCH, token_cap=TOKEN_CAP, delta=DELTA, gate_limit=GATE_LIMIT,
                              n_sim=N_SIM, n_front=N_FRONT, n_boot=N_BOOT, g_clip=list(G_CLIP),
                              ceiling_mark=CEILING_MARK, border_rel=BORDER_REL, excluded_limit=EXCL_LIMIT,
                              undefined_limit=UNDEF_LIMIT, ranks=[RANK_LO, RANK_HI], z95=Z95, z99=Z99,
                              t975={str(k): v for k, v in T975.items()}, run_minutes=RUN_MINUTES,
                              gpu_test_minutes=GPU_TEST_MINUTES),
               expected_minutes=[dict(n=n, both=expected_minutes(n, True), adaptive_only=expected_minutes(n, False))
                                 for n in N_CHOICES])
    for key in ("stopped_at", "branch", "s2_missing", "range", "B_cap", "sigma", "sigma_m", "groups", "scales",
                "lr_fit", "dry_run", "g_hat", "frontier", "model", "gate"):
        out[key] = comp.get(key)
    return out


# ----------------------------------------------------------------------------- writing

def manifest(inputs, outputs):
    return dict(format=MANIFEST_FORMAT, tool=IN.tool_record(), inputs=inputs, outputs=outputs)


def write_outputs(out_dir, files, inputs):
    """Write the files (name -> str or bytes) and manifest.json into a new folder: refused when it exists; on an
    exception every file written is removed with the folder. Returns {name: SHA-256} with the manifest's."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise StopAndAsk("the output folder exists: an output is never overwritten")
    out_dir.mkdir(parents=True)
    written = []
    try:
        shas = {}
        for name, data in files.items():
            written.append(out_dir / name)
            shas[name] = FA.write_file(out_dir / name, data)
        written.append(out_dir / "manifest.json")
        shas["manifest.json"] = FA.write_file(out_dir / "manifest.json",
                                              FA.json_str(manifest(inputs, {k: shas[k] for k in sorted(shas)})))
        return shas
    except BaseException:
        for p in written:
            for q in (p, p.with_name(p.name + ".tmp")):
                if q.exists():
                    q.unlink()
        if out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()
        raise


def report(status, shas):
    print(status)
    for name in sorted(shas):
        print(f"{name} {shas[name]}")


def fail_text(e):
    """An exception's type and, for this tool's own exceptions (whose texts carry no value), its text."""
    if isinstance(e, (StopAndAsk, C.ToolError)):
        return f"{type(e).__name__}: {e}"
    return f"{type(e).__name__}: (the text is not shown: it may carry a value)"


def gate_command(args):
    inp = IN.read_inputs(args.root)
    comp = compute_gate(inp)
    data = FA.json_str(gate_record(inp, comp))
    return write_outputs(args.out, {"gate.json": data}, inp["inputs"])


def parse(argv):
    p = argparse.ArgumentParser(description="exp07 TODO6: the branch table, the dry run and the interval gate")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--root", required=True)
    g.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        shas = gate_command(args)
    except Exception as e:
        print(f"gate: stopped ({fail_text(e)})")
        return 1
    report("gate: complete", shas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
