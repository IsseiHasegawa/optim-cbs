"""exp07 part 20c (the request of 2026-12-29, sec. 4.3 to 4.6): Figure D's analysis after the review of parts 20a and
20b: the control arm's case 4 (S1), a world whose answer is known with the tables, captions and marks (S2), the input
checks that stop (S3), the κ-only column of arms not measured (N2), alpha that is not a number (N3) and P2's τ in the
tables (N8). It uses the made-up worlds of tests/test_exp07_part20b_world.py; every number here is made up. It lists
no file of experiments/exp07_colab_abcd/.

The known answer: the made-up measurement gives R_arm(b) = R_0(b / κ_arm), so B^loc(arm) / B^loc(β = 0) is κ_arm.
"""
import contextlib
import copy
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exp07_part20b_world as W  # noqa: E402

C, RC, R, CP, FE, FB = W.C, W.RC, W.R, W.CP, W.FE, W.FB
A = W._load("todo7_analysis", "exp07_todo7_analysis")
StopAndAsk = W.StopAndAsk
INF = math.inf
P1, P2 = RC.POINT_NAMES[1], RC.POINT_NAMES[2]
H100 = "NVIDIA H100 80GB HBM3"
TAU_FB_CAPTION = "τ_fb = "
H100_CAPTION = "measured on an H100"


# ----------------------------------------------------------------------------- worlds

def new_world(d, res, **kw):
    root = W.build(d, res)
    inp = W.read(root, res)
    W.write_inputs_json(root, inp)
    return root, inp


def measure_env(root, inp, env, world=None):
    """P1 and then P2 measured in one environment (part 20b's measure_world fixes P1's)."""
    w = dict(real_bc=True, **(world or {}))
    p1 = W.Run(root, W.ctx_real(inp, 1, env=env), world=w, env=env)
    assert p1.drive()["action"] == "end"
    p2 = W.Run(root, W.ctx_real(inp, 2, p1=W.p1_refs(p1), env=env), world=w, env=env)
    assert p2.drive()["action"] == "end"
    return dict(P1=p1, P2=p2)


def results(root, inp):
    res = A.compute_results(inp, A.collect_records(root, inp), A.read_materials(root, inp))
    return res, A.tables_md(res), A.captions(res)


@pytest.fixture(scope="module")
def reserved(tmp_path_factory):
    return W.make_reserved(tmp_path_factory.mktemp("res20c") / "reserved")


@pytest.fixture(scope="module")
def known(tmp_path_factory, reserved):
    """Noise 0.02: every ratio's interval holds κ (sec. 4.4 1)."""
    d = tmp_path_factory.mktemp("known20c")
    root, inp = new_world(d, reserved)
    runs = W.measure_world(root, inp, world=dict(noise=0.02))
    res, md, cap = results(root, inp)
    return dict(d=d, root=root, inp=inp, runs=runs, res=res, md=md, cap=cap)


def run_analyze(root, res, out):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = A.main(W.analyze_args(root, res, out))
    return code, buf.getvalue()


def stops(root, res, out, text):
    code, screen = run_analyze(root, res, out)
    assert code == 1 and screen.startswith("analyze: stopped (StopAndAsk: "), screen
    assert text in screen, screen
    assert W.RID_MARK not in screen and W.LR_TEXT not in screen and str(root) not in screen
    assert not Path(out).exists()
    return screen


def md_rows(md):
    """Table D-1's rows from the Markdown: {arm: [the 11 cells]}."""
    lines = md.splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.startswith("| 腕 |"))
    out = {}
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        cells = [c.strip() for c in ln.strip("|").split(" | ")]
        assert len(cells) == 11, ln
        out[cells[0]] = cells
    return out


COL = dict(B=3, r=4, r_over_kappa=5, precise=6, word=7, marks=8, kappa_only=9, composite=10)


# ----------------------------------------------------------------------------- 4.4 1: the known answer

def test_44_1_every_interval_holds_kappa_and_the_claim_is_true(known):
    p1 = known["res"]["P1"]
    for a in CP.ARMS:
        assert p1["arms"][f"v1:{a}"]["status"] == "measured", a
    for a in CP.ARMS[1:]:
        r = p1["ratios"][a]
        k = CP.KAPPA[a]
        assert r["lower"] <= k <= r["upper"], (a, r["lower"], r["upper"], k)
        assert p1["arms"][f"v1:{a}"]["crossing"] == "inside"
    for a in A.OTHER_ARMS + (A.MAIN,):
        assert p1["words"][a] == A.W_MATCH, a
    assert p1["main"]["word"] == A.W_MATCH and p1["main"]["text"] == A.W_MATCH and p1["main"]["note"] is None
    assert p1["control"] == A.CTRL_OK and p1["control_case"] == 2 and p1["control_reason"] is None
    assert p1["claim"] == dict(value=True, reason=None) and p1["report"] == []
    assert "Claim: true" in known["cap"] and "- 図の主張：真" in known["md"]
    # N1: the direction is the manuscript's formula, not an observation
    assert "4. Differences from the mentor's sketch: in the manuscript's formula, the local value falls with β;" \
        in known["cap"]


# ----------------------------------------------------------------------------- 4.4 2: table D-1

def test_44_2_table_d1_columns(known):
    res, md = known["res"], known["md"]
    p1, est = res["P1"], res["estimators"]["kappa_only"]
    rows = md_rows(md)
    assert list(rows) == list(A.TABLE_ARMS)
    for a in CP.ARMS:
        cells = rows[a]
        arm = p1["arms"][f"v1:{a}"]
        # the κ-only column: the estimator over the crossing, the interval with its ends swapped
        e = est[a]["estimate"]
        assert e is not None and math.isfinite(e)
        pt, lo, up = e / arm["value_token"], e / arm["upper_token"], e / arm["lower_token"]
        assert cells[COL["kappa_only"]] == f"{A.f4(pt)} [{A.f4(lo)}, {A.f4(up)}]"
        assert (est[a]["point"], est[a]["lower"], est[a]["upper"]) == (pt, lo, up)
        # the marks column: the arm's marks, then the fractions outside the grid
        want = arm["marks"] + [f"out_below={A.f4(arm['frac_below'])}", f"out_above={A.f4(arm['frac_above'])}"]
        assert cells[COL["marks"]] == ", ".join(want)
        assert cells[COL["B"]] == f"{A.f4(arm['value_token'])} [{A.f4(arm['lower_token'])}, {A.f4(arm['upper_token'])}]"
        if a == A.BASE:
            assert cells[COL["word"]] == "—（基準）"
        elif a == A.CONTROL:
            assert cells[COL["word"]] == A.CTRL_OK
        elif a == A.MAIN:
            assert cells[COL["word"]] == p1["main"]["text"]
        else:
            assert cells[COL["word"]] == p1["words"][a]
        if a != A.BASE:
            r = p1["ratios"][a]
            assert cells[COL["r"]] == f"{A.f4(r['point'])} [{A.f4(r['lower'])}, {A.f4(r['upper'])}]"
            assert cells[COL["precise"]] == ("入る" if r["precise"] else "入らない")


def test_44_2_words_notes_and_statuses_in_table_d1(known):
    res = copy.deepcopy(known["res"])
    p1 = res["P1"]
    # 予測より大きい carries its note; the main row carries the control's note (case 3 here)
    p1["words"]["beta0.8"] = A.W_LARGER
    p1["words"]["beta0.9"] = A.W_SMALLER
    p1["control"], p1["control_case"] = A.CTRL_IMPRECISE, 3
    p1["main"] = dict(word=A.W_LARGER, text=A.main_text(A.W_LARGER, A.CTRL_IMPRECISE), note=A.NOTE_IMPRECISE,
                      reason=None)
    rows = md_rows(A.tables_md(res))
    assert rows["beta0.8"][COL["word"]] == A.W_LARGER + A.LARGER_NOTE
    assert rows["beta0.9"][COL["word"]] == A.W_SMALLER
    assert rows["beta0.95"][COL["word"]] == f"{A.W_LARGER}（{A.NOTE_IMPRECISE}）{A.LARGER_NOTE}"
    assert rows["control"][COL["word"]] == A.CTRL_IMPRECISE
    # arms not measured: the status text in the word and κ-only columns
    p1["arms"]["v1:beta0.98"] = dict(status="cap_unmeasured")
    p1["arms"]["v1:beta0.99"] = dict(status="unbuildable")
    del p1["words"]["beta0.98"], p1["words"]["beta0.99"]
    p1["statuses"] = {"beta0.98": "cap_unmeasured", "beta0.99": "unbuildable"}
    for a, st in p1["statuses"].items():
        p1["ratios"].pop(a, None)
        res["estimators"]["kappa_only"][a].update(point=None, lower=None, upper=None, reason=A.STATUS_TEXT[st])
    rows = md_rows(A.tables_md(res))
    for a, st in p1["statuses"].items():
        assert rows[a][COL["word"]] == A.STATUS_TEXT[st]
        assert rows[a][COL["kappa_only"]] == f"null（{A.STATUS_TEXT[st]}）"
        assert rows[a][COL["B"]] == "-" and rows[a][COL["r"]] == "-"


# ----------------------------------------------------------------------------- 4.4 3: table D-2, appendix, caption 6

def test_44_3_table_d2_ratio_row_and_the_appendix_tables(known):
    res, md = known["res"], known["md"]
    # build(): line l's B_crit is 3e5 l; window j of line l has mean 1e5 (l + j), line 2's window 2 is undetermined
    cells = []
    for j, v in enumerate(FB.WINDOW_VERSIONS):
        cells.append("null（a window's status is not computed）" if j == 2 else A.f4((3 + j) / (2 + j)))
    want = f"| 比（線3÷線2） | {A.f4(1.5)} | - | - | " + " | ".join(cells) + " |"
    assert want in md.splitlines()
    assert A.D2_SENTENCE in md
    # the appendix's R(b) tables: one per measured arm (P1 and P2) and P1's beta0 with 48 histories
    p1, p2 = res["P1"], res["P2"]
    heads = [ln for ln in md.splitlines() if ln.startswith("#### ")]
    want_heads = [f"#### P1 {a}（{96 if a in R.MAIN_ARMS else 48}本）" for a in CP.ARMS] + \
        ["#### P1 beta0（48本）"] + [f"#### P2 {a}（48本）" for a in ("beta0", "beta0.95")]
    assert [h.split(" 印：")[0] for h in heads] == want_heads
    lines = md.splitlines()
    for head, arm in ((want_heads[0], p1["arms"]["v1:beta0"]), (want_heads[len(CP.ARMS)], p1["beta0_48"]),
                      (want_heads[-1], p2["arms"]["v1:beta0.95"])):
        i = next(j for j, ln in enumerate(lines) if ln.startswith(head + " "))
        body = lines[i + 4:i + 4 + len(arm["points"])]
        assert body == [f"| {b} | {A.f4(Rb)} | {arm['chosen_k'][j]} |" for j, (b, Rb) in enumerate(arm["points"])]
    ap = res["appendix"]
    assert ap["v2"]["ratio"] is not None and f"κ_{{0.95,72}} = {A.f5(CP.KAPPA['beta0.95'])}" in md


def test_44_3_caption_6_tau_fb_and_h100_only_where_they_hold(known, reserved, tmp_path):
    assert known["res"]["tau"] == 0.9 and known["res"]["gpu"]["kind"] == "a100"
    assert TAU_FB_CAPTION not in known["cap"] and H100_CAPTION not in known["cap"]
    assert "τ_fbを使った" not in known["md"]
    # tau_fb: R stays below 0.9 (scale 0.85), so stage 3 falls back to one of 0.8, 0.7, 0.5
    root, inp = new_world(tmp_path / "fb", reserved)
    W.measure_world(root, inp, world=dict(scale=0.85))
    res, md, cap = results(root, inp)
    t = res["tau"]
    assert t in R.TAU_FB and res["gpu"]["kind"] == "a100"
    assert f"{TAU_FB_CAPTION}{A.tau_label(t)} was used." in cap and H100_CAPTION not in cap
    assert f"- τ：{A.tau_label(t)}（τ_fbを使った。縦軸の名前もこのτにした）" in md
    # H100: every piece on an H100
    root, inp = new_world(tmp_path / "h100", reserved)
    measure_env(root, inp, dict(W.ENV, gpu_name=H100))
    res, md, cap = results(root, inp)
    assert res["gpu"] == dict(names=[H100], kind="h100") and res["tau"] == 0.9
    assert H100_CAPTION in cap and TAU_FB_CAPTION not in cap


# ----------------------------------------------------------------------------- 4.4 4: the analysis' marks

DS = (0.03, 0.05, 0.04)  # Delta of the three candidates; Delta*(inf) = 0.05, so R(b) is the given R


def arm_rec(bs, Rs, status="measured", n_hist=48, arm="beta0.8"):
    """A made-up record of one measured arm whose pieces give R(b) = Rs exactly (every history the same)."""
    L = 3.0
    pieces, names, n = {}, {}, 0
    for b, Rb in zip(bs, Rs):
        names[b] = []
        for hs in RC.histories_of(n_hist):
            n += 1
            name = f"s4_{n:04d}"
            pieces[name] = dict(name=name, sha256="0" * 64, doc=dict(
                name=name, histories=list(hs), payload=dict(loss_after={str(h): [L - Rb * d for d in DS] for h in hs})))
            names[b].append(name)
    summary = dict(arms={f"v1:{arm}": dict(status=status, points=list(bs), pieces=names)}, grid=[-1, 0, 1], L=L,
                   dsi=max(DS), tau=dict(tau=0.9))
    return dict(q=1, summary=summary, pieces=pieces), f"v1:{arm}"


@pytest.mark.parametrize("bs,Rs,status,marks", [
    ((8, 16, 32, 64), (0.5, 0.95, 0.96, 0.97), "measured", []),
    ((2, 3, 8, 16), (0.5, 0.95, 0.96, 0.97), "measured", ["batch_below_4_sequences"]),       # the pair at 2 and 3
    ((2, 8, 16, 32), (0.95, 0.96, 0.97, 0.98), "measured", ["batch_below_4_sequences"]),     # below, first point 2
    ((4, 8, 16, 32), (0.5, 0.95, 0.96, 0.97), "measured", []),                               # 4 is not below 4
    ((8, 16, 32, 64), (0.5, 0.95, 0.93, 0.97), "measured", ["drops"]),
    ((8, 16, 32, 64, 128), (0.5, 0.95, 0.96, 0.85, 0.97), "measured", ["after_below", "drops"]),
    ((8, 16, 32, 64), (0.5, 0.95, 0.96, 0.97), "stopped_extending", ["stopped_extending"]),
])
def test_44_4_marks_where_they_hold_and_not_elsewhere(bs, Rs, status, marks):
    rec, tag = arm_rec(bs, Rs, status)
    out = A.arm_v1(rec, tag, 48)
    assert [p[1] for p in out["points"]] == pytest.approx(list(Rs))
    assert out["status"] == status
    assert [m for m in out["marks"] if not m.startswith("main_step")] == marks


# ----------------------------------------------------------------------------- 4.4 5: beta0's 48 histories

def test_44_5_beta0_48_is_the_planners_resample_48(known):
    b48 = known["res"]["P1"]["beta0_48"]
    ext = [d["doc"] for d in known["runs"]["P1"].records["decisions"]
           if d["doc"]["kind"] == "extend" and d["doc"]["value"]["arm"] == "beta0" and d["doc"]["value"]["version"]
           == "v1"]
    rs = RC.unjson(ext[-1]["value"])["resample"]["48"]
    assert b48["n_hist"] == 48 and rs["n_hist"] == 48
    for k in ("crossing", "value", "lower", "upper", "frac_below", "frac_above", "pair"):
        assert rs[k] == b48[k], k
    assert [list(p) for p in rs["points"]] == [list(p) for p in b48["points"]]


# ----------------------------------------------------------------------------- 4.3: the control arm's case 4 (S1)

def made_arm(value, crossings, crossing="inside", status="measured", n_hist=96):
    c = [float(x) for x in crossings]
    lo, up = R.interval(c)
    return dict(status=status, crossing=crossing, value=value, value_token=A.tok(value), lower=lo, upper=up,
                lower_token=A.tok(lo), upper_token=A.tok(up), crossings=c, frac_below=0.0, frac_above=0.0,
                points=[[64, 0.5], [128, 0.95], [256, 0.96]], n_hist=n_hist, marks=[], chosen_k=[0, 0, 0], pair=1)


def made_table(ctrl=None, base=None):
    """beta0 at 100 sequences; the control arm at 100/31 (case 2) unless given; every other arm at κ 100."""
    rng = np.random.default_rng(3)
    t = {("v1:beta0", 96): base or made_arm(100.0, np.full(2000, 100.0)),
         ("v1:beta0", 48): made_arm(100.0, np.full(2000, 100.0), n_hist=48)}
    for a in CP.ARMS[1:]:
        v = 100.0 * CP.KAPPA[a]
        t[(f"v1:{a}", 96 if a in R.MAIN_ARMS else 48)] = made_arm(v, v * rng.uniform(0.98, 1.02, 2000),
                                                                 n_hist=96 if a in R.MAIN_ARMS else 48)
    if ctrl is not None:
        t[("v1:control", 96)] = ctrl
    t[("v2:beta0", None)] = made_arm(300.0, np.full(2000, 300.0))
    t[("v2:beta0.95", None)] = made_arm(10.0, np.full(2000, 10.0))
    return t


def made_rec(statuses=None):
    arms = {f"v1:{a}": dict(status="measured", points=[], pieces={}) for a in CP.ARMS}
    arms.update({"v2:beta0": dict(status="measured", points=[], pieces={}),
                 "v2:beta0.95": dict(status="measured", points=[], pieces={})})
    for t, s in (statuses or {}).items():
        arms[t]["status"] = s
    return dict(q=1, summary=dict(point=P1, end="done", unmeasurable=None, arms=arms))


def install(monkeypatch, table):
    def v1(rec, tag, n_hist):
        st = rec["summary"]["arms"][tag]["status"]
        return table[(tag, n_hist)] if st in A.MEASURED else dict(status=st)

    def v2(rec, tag):
        st = rec["summary"]["arms"][tag]["status"]
        return table[(tag, None)] if st in A.MEASURED else dict(status=st)
    monkeypatch.setattr(A, "arm_v1", v1)
    monkeypatch.setattr(A, "arm_v2", v2)


def test_43_a_control_reason_order():
    ins = made_arm(1.0, np.ones(2000))
    out = made_arm(INF, np.full(2000, INF), crossing="above")
    low = made_arm(0.0, np.zeros(2000), crossing="below")
    st = dict(status="stopped_extending")
    assert A.control_reason(None, ins) == A.CTRL_WHY_ARM
    assert A.control_reason(dict(status="cap_unmeasured"), None) == A.CTRL_WHY_ARM
    assert A.control_reason(out, None) == A.CTRL_WHY_ARM_OUT          # 2 before 3
    assert A.control_reason(low, low) == A.CTRL_WHY_ARM_OUT           # 2 before 4
    assert A.control_reason(ins, None) == A.CTRL_WHY_BASE
    assert A.control_reason(ins, dict(status="dropped")) == A.CTRL_WHY_BASE
    assert A.control_reason(ins, out) == A.CTRL_WHY_BASE_OUT
    assert A.control_reason(ins, low) == A.CTRL_WHY_BASE_OUT
    assert A.control_reason(ins, ins) is None
    assert A.control_reason(dict(ins, **st), dict(ins, **st)) is None  # stopped_extending counts as measured
    # with a reason the interval is not looked at; without one, cases 1 to 3 as before
    k = 1 / 31
    for why in (A.CTRL_WHY_ARM, A.CTRL_WHY_ARM_OUT, A.CTRL_WHY_BASE, A.CTRL_WHY_BASE_OUT):
        assert A.control_reading(dict(lower=k * 0.9, upper=k * 1.1), why) == A.CTRL_NONE
    assert A.control_reading(dict(lower=INF, upper=INF)) == A.CTRL_BIAS
    assert A.control_reading(dict(lower=k * 0.9, upper=k * 1.1)) == A.CTRL_OK


@pytest.mark.parametrize("case", ["arm_not_measured", "arm_above", "arm_below", "base_not_measured", "base_above",
                                  "base_below"])
def test_43_b_case_4_in_p1_results_table_and_caption(monkeypatch, known, case):
    ctrl_in = None  # made_table's control (inside, case 2)
    ctrl, base, statuses, why = ctrl_in, None, {}, None
    if case == "arm_not_measured":
        statuses, why = {"v1:control": "cap_unmeasured"}, A.CTRL_WHY_ARM
    elif case == "arm_above":
        ctrl, why = made_arm(INF, np.full(2000, INF), crossing="above"), A.CTRL_WHY_ARM_OUT
    elif case == "arm_below":
        ctrl, why = made_arm(0.0, np.zeros(2000), crossing="below"), A.CTRL_WHY_ARM_OUT
    elif case == "base_not_measured":
        statuses, why = {"v1:beta0": "cap_unmeasured"}, A.CTRL_WHY_BASE
    elif case == "base_above":
        base, why = made_arm(INF, np.full(2000, INF), crossing="above"), A.CTRL_WHY_BASE_OUT
    else:
        base, why = made_arm(0.0, np.zeros(2000), crossing="below"), A.CTRL_WHY_BASE_OUT
    install(monkeypatch, made_table(ctrl, base))
    p1 = A.p1_results(made_rec(statuses))
    assert p1["control"] == A.CTRL_NONE and p1["control_case"] == 4 and p1["control_reason"] == why
    assert p1["claim"]["value"] is False
    if p1["main"]["word"] not in (None, A.W_NONE):
        assert p1["main"]["note"] == A.NOTE_IMPRECISE and p1["main"]["text"].endswith(f"（{A.NOTE_IMPRECISE}）")
    if p1["main"]["word"] in (A.W_LARGER, A.W_SMALLER):
        assert A.REPORT_UNSPLIT in p1["report"]
    r = p1["ratios"].get("control")
    if case in ("arm_above", "arm_below", "base_above", "base_below"):
        # the ratio is still computed and shown; only the case changes (the old reading was case 1 or 3)
        assert r is not None and A.control_reading(r) in (A.CTRL_BIAS, A.CTRL_IMPRECISE)
    res = dict(known["res"], P1=p1)
    rows = md_rows(A.tables_md(res))
    assert rows["control"][COL["word"]] == f"{A.CTRL_NONE}（{why}）"
    if r is not None:
        assert rows["control"][COL["r"]] == f"{A.f4(r['point'])} [{A.f4(r['lower'])}, {A.f4(r['upper'])}]"
    cap = A.captions(res)
    assert f"Control arm: the procedure cannot be checked ({A.CTRL_WHY_EN[why]})." in cap


def test_43_c_case_1_and_case_2_are_as_before(monkeypatch, known):
    # inside with an interval away from 1/31: case 1, no reason
    install(monkeypatch, made_table(made_arm(50.0, np.full(2000, 50.0))))
    p1 = A.p1_results(made_rec())
    assert p1["control"] == A.CTRL_BIAS and p1["control_case"] == 1 and p1["control_reason"] is None
    res = dict(known["res"], P1=p1)
    assert md_rows(A.tables_md(res))["control"][COL["word"]] == A.CTRL_BIAS
    assert "Control arm: the procedure is biased." in A.captions(res)
    install(monkeypatch, made_table())
    p1 = A.p1_results(made_rec())
    assert p1["control"] == A.CTRL_OK and p1["control_reason"] is None and p1["claim"]["value"] is True


def test_43_d_p1_not_measurable_is_case_4_with_the_arm_not_measured():
    p1 = A.p1_results(made_rec_um())
    assert p1["control"] == A.CTRL_NONE and p1["control_reason"] == A.CTRL_WHY_ARM


def made_rec_um():
    return dict(q=1, summary=dict(point=P1, end="done", unmeasurable=dict(reason="no_crossing"), arms={}))


# ----------------------------------------------------------------------------- 4.5: input checks that stop (S3)

def test_45_the_materials_and_items_checks_stop(reserved, tmp_path):
    good = W.made_up_materials(step=W.STEP1)
    mau = W.main_A_U_of(good)
    names = list(good["run"]["names"])
    names[0], names[1] = names[1], names[0]
    cases = (
        ("names", dict(materials=dict(good, run=dict(good["run"], names=names)), main_A_U=mau),
         "run.names is not the expected one"),
        ("n", dict(materials=dict(good, run=dict(good["run"], n=4096)), main_A_U=mau), "run.n is not the expected one"),
        ("nonfinite", dict(main_A_U={k: v for k, v in mau.items() if k != "nonfinite"}),
         "main_A_U is not of point_values' form"),
        ("K0", dict(K_ck=0), "K_ck is not a positive integer"),
    )
    for name, kw, text in cases:
        d = tmp_path / name
        root = W.build(d, reserved, **kw)
        inp = W.read(root, reserved)
        W.write_inputs_json(root, inp)
        stops(root, reserved, d / "out", text)


# ----------------------------------------------------------------------------- 4.6: N2

def no_crossing_text(md, cap):
    assert "交差がない" not in md and "no crossing" not in cap


def test_46_n2_arms_not_measured_in_the_kappa_only_column(reserved, tmp_path):
    root, inp = new_world(tmp_path / "cap", reserved)
    zero = {k: 0.0 for k in W.TC}
    W.measure_world(root, inp, p2=False, tc=zero, per_piece=R.CAP_S / 150.0)
    res, md, cap = results(root, inp)
    p1, est = res["P1"], res["estimators"]["kappa_only"]
    assert p1["arms"]["v1:beta0.95"]["status"] == "cap_unmeasured"
    rows = md_rows(md)
    n = 0
    for a in CP.ARMS:
        st = p1["arms"][f"v1:{a}"]["status"]
        if st in A.MEASURED:
            continue
        n += 1
        assert est[a]["point"] is None and est[a]["reason"] == A.STATUS_TEXT[st]
        assert est[a]["reason_en"] == A.STATUS_EN[st]
        assert rows[a][COL["kappa_only"]] == f"null（{A.STATUS_TEXT[st]}）"
    assert n >= 1
    assert f"({A.STATUS_EN['cap_unmeasured']})." in cap.splitlines()[[i for i, ln in enumerate(cap.splitlines())
                                                                         if ln.startswith("3. ")][0]]
    no_crossing_text(md, cap)


def test_46_n2_p1_not_measurable(reserved, tmp_path):
    root, inp = new_world(tmp_path / "um", reserved)
    W.measure_world(root, inp, world=dict(scale=0.4, B1=1e9), p2=False)
    res, md, cap = results(root, inp)
    assert res["P1"]["unmeasurable"]["reason"] == "no_crossing"
    rows = md_rows(md)
    for a in CP.ARMS:
        k = res["estimators"]["kappa_only"][a]
        assert k["estimate"] is not None and k["point"] is None
        assert k["reason"] == "P1では測れない（no_crossing）" and k["reason_en"] == "not measurable at P1 (no_crossing)"
        assert rows[a][COL["kappa_only"]] == "null（P1では測れない（no_crossing））"
    assert "3. The estimator's ratio to the local value at β = 0.95 is not available (not measurable at P1 " \
           "(no_crossing))." in cap
    no_crossing_text(md, cap)


def test_46_n2_a_reason_that_cannot_be_found_stops():
    with pytest.raises(StopAndAsk, match="its status is not known"):
        A.no_local_reason("beta0.8", None, None)
    with pytest.raises(StopAndAsk, match="its status is not known"):
        A.no_local_reason("beta0.8", None, dict(status="made_up"))
    assert A.no_local_reason("beta0.8", None, dict(status="dropped")) == (A.STATUS_TEXT["dropped"],
                                                                          A.STATUS_EN["dropped"])


# ----------------------------------------------------------------------------- 4.6: N3 in the analysis

def copy_root(known, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(known["root"], root)
    return root


def spoil_alpha(root, kind, value):
    """The first <kind> piece of P1's a1: one history's alpha set to value, and every decision that names the piece
    given its new SHA-256 (so the records stay confirmed and consistent)."""
    td = RC.point_dir(root, P1) / "a1"
    names = sorted(p.name[:-len(".json")] for p in (td / "pieces").glob(f"{kind}_*.json")
                   if not p.name.endswith(".sha256.json"))
    name = min(names, key=RC.piece_number)
    f = td / "pieces" / f"{name}.json"
    h = json.loads(f.read_text())["histories"][0]
    W.rewrite(f, lambda d: d["payload"]["alpha"].__setitem__(str(h), value))
    sha = C.sha256_file(f)
    n = 0
    for g in sorted((td / "decisions").glob("d*.json")):
        if g.name.endswith(".sha256.json"):
            continue
        doc = json.loads(g.read_text())
        if any(r["name"] == name for r in doc["inputs"].get("pieces") or []):
            assert doc["kind"] not in RC.P1_KINDS_FOR_P2  # P2's p1_decisions stay as they are
            W.rewrite(g, lambda d: [r.update(sha256=sha) for r in d["inputs"]["pieces"] if r["name"] == name])
            n += 1
    assert n >= 1
    return name, h


@pytest.mark.parametrize("kind,value", [("s2", None), ("s4ii", "0.5")])
def test_46_n3_alpha_not_a_number_stops_the_analysis(known, reserved, tmp_path, kind, value):
    root = copy_root(known, tmp_path)
    assert run_analyze(root, reserved, tmp_path / "before")[0] == 0  # the copy analyzes before it is spoiled
    name, h = spoil_alpha(root, kind, value)
    stops(root, reserved, tmp_path / "out", f"piece {name}: payload alpha of history {h} is not a number")


# ----------------------------------------------------------------------------- 4.6: N8

def test_46_n8_p2_tau_in_the_tables(known, reserved, tmp_path):
    t2 = known["res"]["points"]["P2"]["tau"]["tau"]
    lines = known["md"].splitlines()
    i = lines.index("### P2（記述だけ）")
    j = lines.index("## 表D-2（記述だけ）")
    assert f"- P2で使ったτ：{A.tau_label(t2)}" in lines[i:j]
    assert sum(ln.startswith("- P2で使ったτ") for ln in lines) == 1
    # no P2: no line
    root, inp = new_world(tmp_path / "nop2", reserved)
    zero = {k: 0.0 for k in W.TC}
    W.measure_world(root, inp, p2=False, tc=zero, per_piece=R.CAP_S / 150.0)
    res, md, _ = results(root, inp)
    assert res["points"]["P2"] is None and "P2で使ったτ" not in md
