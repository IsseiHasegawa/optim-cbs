"""exp07 part 20b (the request of 2026-12-29, sec. 5.1 items 3, 4 and 8): the verdicts and words, the ratios'
denominators and Figure D's drawing, on made-up intervals and results. Every number here is made up."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exp07_part20b_world as W  # noqa: E402

CP, R = W.CP, W.R
A = W._load("todo7_analysis", "exp07_todo7_analysis")
INF = math.inf
K95 = CP.KAPPA["beta0.95"]


# ----------------------------------------------------------------------------- item 3: the words

@pytest.mark.parametrize("L,U,k,word", [
    (0.5, 2.0, 0.8, A.W_INDIST),                  # kappa and 1 in
    (0.8, 1.0, 0.8, A.W_INDIST),                  # L = kappa, U = 1
    (0.6, 1.2, 0.9, A.W_INDIST),
    (0.02, 0.04, 0.03, A.W_MATCH),                # [2/3, 3/2] holds
    (0.02, 0.045, 0.03, A.W_MATCH),               # U / kappa = 3/2 exactly
    (0.5, 0.9, 0.75, A.W_MATCH),                  # L / kappa = 2/3 exactly
    (0.019, 0.04, 0.03, A.W_CONSISTENT),          # L / kappa < 2/3
    (0.02, 0.0451, 0.03, A.W_CONSISTENT),         # U / kappa > 3/2
    (0.03, 0.045, 0.03, A.W_MATCH),               # L = kappa (in, inclusive), U / kappa = 3/2
    (0.01, 0.03, 0.03, A.W_CONSISTENT),           # U = kappa (in), L / kappa = 1/3
    (0.031, 0.05, 0.03, A.W_LARGER),
    (0.01, 0.029, 0.03, A.W_SMALLER),
    (0.0, INF, 0.03, A.W_INDIST),
    (0.04, INF, 0.03, A.W_LARGER),
    (0.0, 0.02, 0.03, A.W_SMALLER),
])
def test_03_a_verdict_words_and_ends(L, U, k, word):
    assert A.verdict(L, U, k) == word


def test_03_b_ends_are_exact_floats():
    assert 0.03 / 0.02 * 0.02 / 0.03 == 1.0
    assert 0.5 / 0.75 == A.LOW and 0.045 / 0.03 == A.HIGH


def rr(L, U):
    return dict(lower=L, upper=U)


def test_03_c_control_readings():
    k = 1 / 31
    assert A.control_reading(rr(k * 1.1, k * 2)) == A.CTRL_BIAS
    assert A.control_reading(rr(k * 0.1, k * 0.9)) == A.CTRL_BIAS
    assert A.control_reading(rr(k * 0.7, k * 1.4)) == A.CTRL_OK
    assert A.control_reading(rr(k, k)) == A.CTRL_OK  # both ends on 1/31
    assert A.control_reading(rr(k * 0.5, k * 1.4)) == A.CTRL_IMPRECISE
    assert A.control_reading(rr(0.0, INF)) == A.CTRL_IMPRECISE
    assert A.control_reading(None) == A.CTRL_NONE


def test_03_d_main_note_claim_and_report_for_every_pair():
    ctrls = (A.CTRL_BIAS, A.CTRL_OK, A.CTRL_IMPRECISE, A.CTRL_NONE)
    for w in A.WORDS:
        for c in ctrls:
            case = A.CTRL_CASE[c]
            text = A.main_text(w, c)
            if w == A.W_NONE or case == 2:
                assert text == w
            elif case == 1:
                assert text == f"{w}（手順の偏りを含む）"
            else:
                assert text == f"{w}（手順の確かめは精度不足）"
            cl = A.claim(w, c)
            assert cl["value"] is (w == A.W_MATCH and case == 2)
            assert (cl["reason"] is None) is cl["value"]
            rep = A.report_sentences(w, c)
            if w in (A.W_LARGER, A.W_SMALLER):
                assert rep[0] == "κ_wだけでは説明できない"
                assert rep[1:] == {1: [], 2: [A.REPORT_NOT_PROC], 3: [A.REPORT_UNSPLIT], 4: [A.REPORT_UNSPLIT]}[case]
            else:
                assert rep == []
    assert A.main_text(None, A.CTRL_OK) is None


def test_03_e_counts_and_shape():
    words = {"beta0.5": A.W_MATCH, "beta0.8": A.W_MATCH, "beta0.9": A.W_LARGER, "beta0.95": A.W_SMALLER,
             "control": None}
    statuses = {"beta0.98": "cap_unmeasured", "beta0.99": "unbuildable"}
    c = A.counts(words, statuses)
    assert c == dict(words={A.W_MATCH: 2, A.W_LARGER: 1}, statuses={"cap_unmeasured": 1, "unbuildable": 1})
    assert A.shape([(0.0, 100.0), (0.5, 50.0), (0.9, 0.0)]) == dict(decreasing=True, first_not=None, reason=None)
    assert A.shape([(0.5, 50.0), (0.0, 100.0), (0.8, 50.0), (0.9, 1.0)])["first_not"] == [0.5, 0.8]
    assert A.shape([(0.0, INF), (0.5, INF)])["decreasing"] is False
    assert A.shape([(0.0, 1.0)])["decreasing"] is None


# ----------------------------------------------------------------------------- item 4 and p1_results on made-up arms

def arm(value, crossings, status="measured", n_hist=96, crossing="inside", b=(64, 128, 256)):
    c = list(crossings)
    lo, up = R.interval(c)
    return dict(status=status, crossing=crossing, value=value, value_token=A.tok(value), lower=lo, upper=up,
                lower_token=A.tok(lo), upper_token=A.tok(up), crossings=c, frac_below=0.0, frac_above=0.0,
                points=[[x, 0.5] for x in b], n_hist=n_hist, marks=[], chosen_k=[0] * len(b), pair=1)


def made_up_rec(statuses=None, um=None):
    arms = {f"v1:{a}": dict(status="measured", points=[], pieces={}) for a in CP.ARMS}
    arms.update({"v2:beta0": dict(status="measured", points=[], pieces={}),
                 "v2:beta0.95": dict(status="measured", points=[], pieces={})})
    for t, s in (statuses or {}).items():
        arms[t]["status"] = s
    return dict(q=1, summary=dict(point="l3_b262144_s2_P1", end="done", unmeasurable=um, arms={} if um else arms))


def install(monkeypatch, table):
    """arm_v1 and arm_v2 give the made-up results of table[(tag, n_hist)]."""
    def v1(rec, tag, n_hist):
        st = rec["summary"]["arms"][tag]["status"]
        return table[(tag, n_hist)] if st in A.MEASURED else dict(status=st)

    def v2(rec, tag):
        st = rec["summary"]["arms"][tag]["status"]
        return table[(tag, None)] if st in A.MEASURED else dict(status=st)
    monkeypatch.setattr(A, "arm_v1", v1)
    monkeypatch.setattr(A, "arm_v2", v2)


def full_table(base96=100.0, base48=200.0):
    rng = np.random.default_rng(1)
    t = {("v1:beta0", 96): arm(base96, np.full(2000, base96)), ("v1:beta0", 48): arm(base48, np.full(2000, base48),
                                                                                     n_hist=48)}
    for a in CP.ARMS[1:]:
        v = 10.0 * (1 + CP.ARMS.index(a))
        t[(f"v1:{a}", 96 if a in R.MAIN_ARMS else 48)] = arm(v, v * rng.uniform(0.9, 1.1, 2000),
                                                            n_hist=96 if a in R.MAIN_ARMS else 48)
    t[("v2:beta0", None)] = arm(300.0, np.full(2000, 300.0))
    t[("v2:beta0.95", None)] = arm(10.0, np.full(2000, 10.0))
    return t


def test_04_a_denominators_96_for_the_main_arms_and_48_for_the_others(monkeypatch):
    t = full_table()
    install(monkeypatch, t)
    p1 = A.p1_results(made_up_rec())
    for a in CP.ARMS[1:]:
        want = 96 if a in ("beta0.95", "control") else 48
        r = p1["ratios"][a]
        assert r["denominator_n_hist"] == want
        base = 100.0 if want == 96 else 200.0
        assert r["point"] == t[(f"v1:{a}", 96 if a in R.MAIN_ARMS else 48)]["value"] / base
        assert r["lower_over_kappa"] == r["lower"] / CP.KAPPA[a]
    assert p1["ratios"]["control"]["upper_over_kappa"] == pytest.approx(31 * p1["ratios"]["control"]["upper"])
    assert p1["beta0_48"]["value"] == 200.0


def test_04_b_zero_and_infinite_crossings():
    a0 = arm(0.0, np.zeros(2000))
    ai = arm(INF, np.full(2000, INF))
    a1 = arm(5.0, np.full(2000, 5.0))
    r = A.ratio(a0, a0, 1.0)
    assert r["point"] is None and r["point_reason"] and (r["lower"], r["upper"]) == (0.0, INF)
    r = A.ratio(ai, ai, 1.0)
    assert r["point"] is None and (r["lower"], r["upper"]) == (0.0, INF)
    r = A.ratio(a1, a0, 1.0)
    assert r["point"] == INF and (r["lower"], r["upper"]) == (INF, INF)
    r = A.ratio(a0, a1, 1.0)
    assert r["point"] == 0.0 and (r["lower"], r["upper"]) == (0.0, 0.0)


def test_04_c_statuses_and_beta0_not_measured(monkeypatch):
    install(monkeypatch, full_table())
    p1 = A.p1_results(made_up_rec({"v1:beta0.98": "cap_unmeasured", "v1:beta0.99": "unbuildable",
                                   "v1:control": "dropped"}))
    assert p1["statuses"] == {"beta0.98": "cap_unmeasured", "beta0.99": "unbuildable", "control": "dropped"}
    assert p1["control"] == A.CTRL_NONE and "beta0.98" not in p1["words"]
    assert p1["counts"]["statuses"] == {"cap_unmeasured": 1, "unbuildable": 1}
    p1 = A.p1_results(made_up_rec({"v1:beta0": "cap_unmeasured"}))
    assert p1["ratios"]["beta0.95"] is None and p1["words"]["beta0.95"] == A.W_NONE
    assert p1["control"] == A.CTRL_NONE and p1["main"]["text"] == A.W_NONE and p1["main"]["note"] is None
    p1 = A.p1_results(made_up_rec({"v1:beta0.95": "cap_unmeasured"}))
    assert p1["main"]["word"] is None and p1["main"]["reason"] == "上限で測れなかった"
    assert p1["claim"]["value"] is False and p1["report"] == []


def test_04_d_p1_not_measurable_gives_no_verdict_for_every_beta():
    p1 = A.p1_results(made_up_rec(um=dict(reason="no_crossing")))
    assert all(p1["words"][a] == A.W_NONE for a in CP.ARMS[1:])
    assert all(p1["word_reasons"][a] == "no_crossing" for a in CP.ARMS[1:])
    assert p1["arms"] == {} and p1["control"] == A.CTRL_NONE and p1["claim"]["value"] is False
    assert p1["main"]["text"] == A.W_NONE and p1["counts"]["words"] == {A.W_NONE: 5}


# ----------------------------------------------------------------------------- item 8: Figure D

def fig_res(arms, tau=0.9, um=None, v2=None):
    return dict(tau=tau, P1=dict(unmeasurable=um, arms=arms), appendix=dict(v2=v2 or dict(beta0=None, beta095=None)))


def all_arms(**over):
    out = {}
    for i, a in enumerate(W.CP.ARMS):
        v = 2.0e3 * CP.KAPPA[a] + 5
        out[f"v1:{a}"] = arm(v, np.full(2000, v), b=(max(1, int(v / 2)), int(v), int(2 * v)))
        out[f"v1:{a}"].update(lower_token=A.tok(v * 0.7), upper_token=A.tok(v * 1.4))
    for k, val in over.items():
        out[k.replace("__", ".").replace("_", ":", 1)] = val
    return out


def filled_markers(ax):
    return [ln for ln in ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() != "white"]


def check_fig(fig, ylabel_tau="0.9"):
    assert A.no_text_overlap(fig), A.text_overlaps(fig)
    ax = fig.axes[0]
    assert f"_{{{ylabel_tau}}}" in ax.get_ylabel()
    assert ax.get_title() == A.TITLE_D
    assert ax.xaxis_inverted()
    return ax


def test_08_a_every_beta():
    fig = A.draw_main(fig_res(all_arms()))
    ax = check_fig(fig)
    f = filled_markers(ax)
    assert len(f) == 1 and f[0].get_xdata()[0] == pytest.approx(0.05)
    assert any(ln.get_label().startswith("Theory") for ln in ax.lines)
    A._mpl().close(fig)


def test_08_b_some_betas_not_measured_and_one_sided_intervals():
    arms = all_arms()
    arms["v1:beta0.98"] = dict(status="cap_unmeasured")
    arms["v1:beta0.99"] = dict(status="unbuildable")
    arms["v1:beta0.5"].update(lower_token=0.0)
    arms["v1:beta0.8"].update(upper_token=INF)
    fig = A.draw_main(fig_res(arms))
    ax = check_fig(fig)
    xs = sorted(round(float(ln.get_xdata()[0]), 6) for ln in ax.lines if ln.get_marker() == "o")
    assert xs == sorted(round(1 - b, 6) for b in (0.0, 0.5, 0.8, 0.9, 0.95))
    lo, hi = ax.get_ylim()
    heads = [t for t in ax.texts if getattr(t, "arrow_patch", None) is not None]
    # the one-sided intervals run to the axis' ends and end in arrowheads
    assert sorted(t.xy[1] for t in heads) == [lo, hi]
    assert {round(t.xy[0], 6) for t in heads} == {0.5, 0.2}
    A._mpl().close(fig)


def test_08_c_crossing_below_and_above_and_no_theory_line():
    arms = all_arms()
    b = arms["v1:beta0"]
    b.update(crossing="below", value=0.0, value_token=0.0, lower_token=0.0)
    c = arms["v1:beta0.99"]
    c.update(crossing="above", value=INF, value_token=INF, upper_token=INF)
    fig = A.draw_main(fig_res(arms))
    ax = check_fig(fig)
    assert not any(ln.get_label().startswith("Theory") for ln in ax.lines)
    marks = {round(float(ln.get_xdata()[0]), 6): float(ln.get_ydata()[0]) for ln in ax.lines if ln.get_marker() == "o"}
    assert marks[1.0] == b["points"][0][0] * 1024 and marks[round(1 - 0.99, 6)] == c["points"][-1][0] * 1024
    A._mpl().close(fig)


def test_08_d_tau_fallback_names_the_axis():
    fig = A.draw_main(fig_res(all_arms(), tau=0.7))
    check_fig(fig, "0.7")
    A._mpl().close(fig)


def test_08_e_nothing_to_draw():
    fig = A.draw_main(fig_res({}, um=dict(reason="no_crossing")))
    ax = check_fig(fig)
    assert [t.get_text() for t in ax.texts] == ["Not measurable at P1: no_crossing"]
    assert not [ln for ln in ax.lines if ln.get_marker() == "o"]
    A._mpl().close(fig)
    fig = A.draw_main(fig_res({f"v1:{a}": dict(status="cap_unmeasured") for a in CP.ARMS}))
    ax = check_fig(fig)
    assert [t.get_text() for t in ax.texts] == ["No arm was measured"]
    A._mpl().close(fig)


def test_08_f_appendix_figure():
    v2 = dict(beta0=arm(3000.0, np.full(2000, 3000.0)), beta095=arm(100.0, np.full(2000, 100.0)))
    v2["beta095"].update(upper_token=INF)
    fig = A.draw_appendix(fig_res({}, v2=v2))
    assert A.no_text_overlap(fig)
    ax = fig.axes[0]
    assert ax.get_title() == A.TITLE_APP and "B^{(1)}_{0.9}" in ax.get_ylabel()
    assert any(ln.get_linestyle() == ":" for ln in ax.lines)
    A._mpl().close(fig)
    fig = A.draw_appendix(fig_res({}))
    assert [t.get_text() for t in fig.axes[0].texts] == ["Version (ii) was not measured"]
    A._mpl().close(fig)


def test_08_g_the_overlap_check_finds_overlaps():
    plt = A._mpl()
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "made up text", transform=ax.transAxes)
    ax.text(0.5, 0.5, "made up text two", transform=ax.transAxes)
    assert not A.no_text_overlap(fig)
    plt.close(fig)
