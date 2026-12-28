"""exp07 part 18 (the request of 2026-12-27, sec. 5.1 items 10 and 11): todo6_analysis' M1, M2, M4, M3, the runs'
summary check, the descriptions, the figures and the outputs of gate and analyze. Made-up values only; the world and
the runs' summary are part 18's own (test_exp07_part18_world.py).
"""
import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part18_world as W  # noqa: E402

T, FA, FB, IN, RU, AN, C, I5 = W.T, W.FA, W.FB, W.IN, W.RU, W.AN, W.C, W.I5
INF, NAN = math.inf, math.nan


def set_gate(gate_dir, **changes):
    """gate.json with some keys changed (a made-up gate for a test), its manifest's SHA-256 kept in step."""
    gate_dir = Path(gate_dir)
    g = json.loads((gate_dir / "gate.json").read_text())
    g.update(changes)
    FA.write_file(gate_dir / "gate.json", FA.json_str(g))
    man = json.loads((gate_dir / "manifest.json").read_text())
    man["outputs"]["gate.json"] = C.sha256_file(gate_dir / "gate.json")
    FA.write_file(gate_dir / "manifest.json", FA.json_str(man))


def gate_of(w, out, **changes):
    assert RU.main(["gate", "--root", str(w.root), "--out", str(out)]) == 0
    if changes:
        set_gate(out, **changes)
    return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p18an")
    w = W.world(tmp)
    gate = gate_of(w, tmp / "gate", action="run_both", n=2)
    inp = IN.read_inputs(w.root, with_vals=True)
    return dict(w=w, tmp=tmp, gate=gate, inp=inp, gate_doc=json.loads((gate / "gate.json").read_text()))


def results(setup, runs, gate_changes=None, inp=None, **kw):
    gate = copy.deepcopy(setup["gate_doc"])
    gate.update(gate_changes or {})
    gate = json.loads(FA.json_str(gate))
    rs = AN.check_runs(json.loads(json.dumps(W.runs_doc(runs, **kw))))
    return AN.compute_results(copy.deepcopy(inp or setup["inp"]), gate, rs)


# ----------------------------------------------------------------------------- item 10: words, ends, q

def test_10_a_verdict_words_at_their_borders():
    v = AN.verdict_m2
    assert v(0.8, 0.9999) == AN.M2_WORDS[0] and v(0.8, 1.0) == AN.M2_WORDS[1] and v(0.8, 1.10) == AN.M2_WORDS[1]
    assert v(1.05, math.nextafter(1.10, INF)) == AN.M2_WORDS[3]
    assert v(math.nextafter(1.10, INF), 1.3) == AN.M2_WORDS[2] and v(1.10, 1.3) == AN.M2_WORDS[3]
    assert v(0.8, 0.9, AN.M4_WORDS) == AN.M4_WORDS[0] and v(1.2, 1.3, AN.M4_WORDS) == AN.M4_WORDS[2]
    m = AN.verdict_m1
    assert m(0.5, 0.9999) == AN.M1_WORDS[0] and m(1.0001, 2.0) == AN.M1_WORDS[1] and m(0.9, 1.0) == AN.M1_WORDS[2]
    assert m(1.0, 1.2) == AN.M1_WORDS[2]


def test_10_b_q_with_one_side_undefined_and_inf_over_inf():
    n = 10000
    ra, rr = np.full(n, 1.0), np.full(n, 1.0)
    ua, ur = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    ra[:100], rr[100:200] = INF, INF
    ra[200:300] = INF
    rr[200:300] = INF  # inf / inf: undefined, never nan in the ends
    ua[300:400] = True
    q = AN.q_interval((ra, ua), (rr, ur))
    assert q["undefined_share"] == 0.02 and q["interval"][0] == 0.0 and q["interval"][1] == INF
    ra[:] = 1.0
    rr[:] = 1.0
    ua[:] = False
    ua[:250] = True  # exactly 250 undefined: L = 0 and U = +inf; 249: both finite
    assert AN.q_interval((ra, ua), (rr, ur))["interval"] == [0.0, INF]
    ua[249] = False
    assert AN.q_interval((ra, ua), (rr, ur))["interval"] == [1.0, 1.0]


class FlatFront:
    """F(E) = 1000; sets 1000 e^(z_b); undefined below lo_def or in the first `undefined` sets."""

    def __init__(self, sd=0.01, lo_def=0.0, undefined=0, n=10000):
        self.z = np.random.default_rng(3).normal(0.0, sd, n)
        self.lo_def, self.u = lo_def, np.arange(n) < undefined
        self.kind = "test"

    def point(self, E):
        return NAN if E < self.lo_def else 1000.0

    def sets(self, E):
        return np.where(self.u | (E < self.lo_def), NAN, 1000.0 * np.exp(self.z) * np.ones_like(E))


def arm(S=1000.0, E=2e8, Bx=262144.0, n=2, sigma=0.02, judged=True, marked=False, s2=None):
    v = sigma ** 2
    av = dict(arm="adapt", tested=True, judged=judged, reasons=[] if judged else ["x"], runs=[], n_prime=n,
              lnS=math.log(S), lnE=math.log(E), S=S, E=E, Bx=Bx, s2_arm=s2, version="v",
              wobble=dict(d=0.1, limit=0.07, marked=marked, v_widened=0.005 if marked else None),
              v_main=0.005 if marked else v, v_original=v, v_sub=None if s2 is None else max(v, s2))
    return av


RANGE = dict(status="determined", lo=1e8, hi=4e8)


def test_10_c_m2_of_one_arm():
    z = np.random.default_rng(8200).standard_normal(10000)
    av = arm(S=1050.0)
    out = AN.m2_arm(FlatFront(), av, z, RANGE)
    assert out["judged"] and out["r"] == 1.05
    eb = math.sqrt(av["v_main"] / 2) * z
    Sb = 1050.0 * np.exp(eb)
    rb = Sb / (1000.0 * np.exp(FlatFront().z))
    L, U = np.sort(rb)[249], np.sort(rb)[9750]
    assert out["main"]["interval"] == [L, U] and out["main"]["verdict"] == AN.verdict_m2(L, U)
    # more than 2.5% undefined: not judged; 2.5% exactly: judged
    assert not AN.m2_arm(FlatFront(undefined=251), av, z, RANGE)["judged"]
    assert AN.m2_arm(FlatFront(undefined=250), av, z, RANGE)["judged"]
    out = AN.m2_arm(FlatFront(), arm(E=5e8), z, RANGE)
    assert not out["judged"] and "範囲の外" in out["reasons"][0]
    assert not AN.m2_arm(FlatFront(), arm(), z, dict(status="undetermined"))["judged"]
    assert AN.m2_arm(FlatFront(), arm(judged=False), z, RANGE)["reasons"] == ["腕を判定しない"]
    # the wobble mark: the widened variance is the main; the original is listed
    out = AN.m2_arm(FlatFront(), arm(marked=True), z, RANGE)
    assert out["main"]["v"] == 0.005 and out["original"]["v"] == 0.02 ** 2
    w = out["main"]["interval"]
    o = out["original"]["interval"]
    assert w[0] <= o[0] and w[1] >= o[1]
    out = AN.m2_arm(FlatFront(), arm(s2=0.001), z, RANGE)
    assert out["sub"]["v"] == 0.001


def test_10_d_the_pair_differences():
    front = FlatFront(sd=0.01)
    recs_ad = {s: dict(S=1000.0 * (1 + 0.01 * s), E=2e8) for s in (1, 2, 3, 4)}
    recs_rp = {s: dict(S=1100.0 * (1 - 0.005 * s), E=2.2e8) for s in (1, 2, 3, 4)}
    ad, rp = arm(S=1020.0, E=2e8), arm(S=1080.0, E=2.2e8)
    out = AN.pair_diff(front, recs_ad, recs_rp, [2, 3, 4], ad, rp)
    d = [math.log(recs_ad[s]["S"] / 1000.0) - math.log(recs_rp[s]["S"] / 1000.0) for s in (2, 3, 4)]
    db = sum(d) / 3
    sd = float(np.std(d, ddof=1))
    assert out["d"] == d and out["d_bar"] == db and out["s_d"] == sd and out["t"] == 4.302653
    lq = (math.log(1020.0) - np.log(1000.0 * np.exp(front.z))) - (math.log(1080.0) - np.log(1000.0 * np.exp(front.z)))
    sdf = float(np.std(lq, ddof=1))
    assert out["sd_f"] == sdf
    wdt = math.sqrt((4.302653 * sd / math.sqrt(3)) ** 2 + (1.96 * sdf) ** 2)
    assert out["interval"] == [math.exp(db - wdt), math.exp(db + wdt)]
    assert AN.pearson([0.1, 0.2], [0.3, 0.1]) == (None, "fewer than 3 pairs")
    r, why = AN.pearson([0.1, 0.2, 0.4], [0.2, 0.3, 0.5])
    assert why is None and abs(r - 1.0) < 1e-12


# ----------------------------------------------------------------------------- item 10: the runs' summary

def test_10_e_check_runs_shapes():
    rows = W.all_runs(1)
    rs = AN.check_runs(W.runs_doc(rows))
    assert sorted(rs["runs"]) == [("adapt", 1), ("adapt", 2), ("ramp", 1), ("ramp", 2)]
    for change, text in [
            (lambda d: d.update(format="x"), "format"), (lambda d: d.update(gpu_kind="v100"), "gpu_kind"),
            (lambda d: d["runs"][0].update(name="l3_adapt_s7"), "disagree"),
            (lambda d: d["runs"][0].update(arm="ramp"), "disagree"),
            (lambda d: d["runs"][1].update(seed=2), "disagree"),
            (lambda d: d["runs"].append(copy.deepcopy(d["runs"][0])), "twice"),
            (lambda d: d["runs"][0].update(status="done"), "status"),
            (lambda d: d["runs"][2].update(selected_version=None), "selected_version"),
            (lambda d: d["runs"][1]["decisions"][0].update(values={}), "ramp decision has values"),
            (lambda d: d["runs"][0]["decisions"][0]["values"].pop("ceiling"), "ceiling"),
            (lambda d: d["runs"][0].pop("batches"), "lacks")]:
        doc = copy.deepcopy(W.runs_doc(rows))
        change(doc)
        with pytest.raises(IN.StopAndAsk, match=text):
            AN.check_runs(doc)


def shape(rows, action="run_both", n=2, cap=False):
    rs = AN.check_runs(W.runs_doc(rows, stopped_at_cap=cap))
    return AN.run_shape(rs["runs"], action, n, cap)


def test_10_f_run_shape():
    rows = W.all_runs(2)
    assert shape(rows)["n_prime"] == 2 and not shape(rows)["c_mode"]
    with pytest.raises(IN.StopAndAsk, match="missing and nothing explains it"):
        shape(rows[:-1])
    with pytest.raises(IN.StopAndAsk, match="is not a run of gate.json's action"):
        shape(rows, action="run_adaptive_only")
    only = [r for r in rows if r["arm"] == "adapt"]
    assert shape(only, action="run_adaptive_only")["c_mode"]
    # the adaptive seed 1 did not reach: no other run (the ramp included)
    a1 = W.run_row("adapt", 1, W.arm_batches("adapt", 900.0), 900.0, status="unreached")
    sh = shape([a1])
    assert sh["excluded"] == ["l3_adapt_s2", "l3_adapt_s3", "l3_ramp_s1", "l3_ramp_s2", "l3_ramp_s3"]
    with pytest.raises(IN.StopAndAsk, match="ran although the rules leave it out"):
        shape([a1] + rows[1:2])
    # the ramp's seed 1 did not reach: the ramp's later runs are left out, (c)
    r1 = W.run_row("ramp", 1, W.arm_batches("ramp", 900.0), 900.0, status="diverged")
    sh = shape([rows[0], r1] + [r for r in rows if r["arm"] == "adapt" and r["seed"] > 1])
    assert sh["c_mode"] and sh["excluded"] == ["l3_ramp_s2", "l3_ramp_s3"]
    # stopped at the cap: n' counts the seeds from 2 with both arms there and not stopped at the cap
    capped = copy.deepcopy(rows[:5])
    capped[4]["status"] = "stopped_at_cap"
    assert shape(capped, cap=True)["n_prime"] == 1
    assert shape(rows[:4], cap=True)["n_prime"] == 1
    assert shape(rows[:3], cap=True)["n_prime"] == 0
    with pytest.raises(IN.StopAndAsk, match="follows the run stopped at the cap"):
        c2 = copy.deepcopy(rows[:5])
        c2[3]["status"] = "stopped_at_cap"
        shape(c2, cap=True)
    with pytest.raises(IN.StopAndAsk, match="missing before a later run"):
        shape(rows[:2] + rows[3:5], cap=True)
    with pytest.raises(IN.StopAndAsk, match="stopped_at_cap is false"):
        c3 = copy.deepcopy(rows)
        c3[5]["status"] = "stopped_at_cap"
        shape(c3)


def test_10_g_reading_E_and_Bx():
    b = W.segments([(1, 100, 65536), (101, 300, 131072)])
    row = W.run_row("adapt", 1, b, 250.0)
    rd = AN.reading(row, W.L_STAR, W.VERSION)
    S = FA.S_of(row["val_rows"], W.L_STAR, W.VERSION)
    assert rd["S"] == S and rd["s1"] == 240 and rd["s2"] == 256 and rd["Bx"] == 131072.0
    assert rd["E"] == W.tokens_at(b, 240) + (S - 240) * 131072
    # a switch between the two val points: stop
    bad = copy.deepcopy(row)
    bad["val_rows"] = [r for r in bad["val_rows"] if r["step"] not in (100, 240)]
    bad["batches"] = W.segments([(1, 230, 65536), (231, 300, 131072)])
    for r in bad["val_rows"]:
        r["tokens"] = W.tokens_at(bad["batches"], r["step"])
    with pytest.raises(IN.StopAndAsk, match="slope"):
        AN.reading(bad, W.L_STAR, W.VERSION)
    # no point before: E = tok(s2), B_x the batch of step s2
    first = W.run_row("adapt", 1, b, 10.0)
    rd = AN.reading(first, W.L_STAR, W.VERSION)
    assert rd["S"] == 16.0 and rd["s1"] is None and rd["E"] == 16 * 65536 and rd["Bx"] == 65536.0


def test_10_h_arm_values_wobble_sub_and_reasons():
    sigma = 0.02
    S = {("adapt", 1): 1000.0, ("adapt", 2): 1000.0 * math.exp(0.08), ("adapt", 3): 990.0}
    rows = W.all_runs(2, arms=("adapt",), S=S)
    rs = AN.check_runs(W.runs_doc(rows))
    sh = AN.run_shape(rs["runs"], "run_adaptive_only", 2, False)
    av = AN.arm_values("adapt", rs["runs"], sh, sigma, W.L_STAR, True)
    s1, s2 = av["runs"][0]["S"], av["runs"][1]["S"]
    d = math.log(s1) - math.log(s2)
    assert av["wobble"]["marked"] and abs(d) > 2.576 * math.sqrt(2) * sigma
    assert av["v_main"] == max(sigma ** 2, d * d / 2) and av["v_original"] == sigma ** 2
    lnS = [math.log(r["S"]) for r in av["runs"][1:]]
    assert av["lnS"] == math.fsum(lnS) / 2 and av["s2_arm"] == float(np.var(lnS, ddof=1))
    assert av["v_sub"] == max(sigma ** 2, av["s2_arm"])
    assert av["Bx"] == math.exp(math.fsum(math.log(r["Bx"]) for r in av["runs"][1:]) / 2)
    rows[2]["status"] = "diverged"
    rs = AN.check_runs(W.runs_doc(rows))
    av = AN.arm_values("adapt", rs["runs"], sh, sigma, W.L_STAR, True)
    assert not av["judged"] and "使うseedのrunが届かない、またはない" in av["reasons"]
    sh0 = dict(sh, n_prime=0)
    av = AN.arm_values("adapt", rs["runs"], sh0, sigma, W.L_STAR, True)
    assert "n' = 0" in av["reasons"]


def counting_rng(monkeypatch):
    """numpy.random.default_rng wrapped: the calls of standard_normal on the generator of seed 8200 are counted."""
    real = np.random.default_rng
    calls = []

    class Counted:
        def __init__(self, g):
            self.g = g

        def standard_normal(self, size):
            calls.append(size)
            return self.g.standard_normal(size)

        def __getattr__(self, name):
            return getattr(self.g, name)

    def wrapped(seed=None):
        g = real(seed)
        return Counted(g) if isinstance(seed, int) and seed == 8200 else g
    monkeypatch.setattr(np.random, "default_rng", wrapped)
    return calls


def test_10_i_the_result_rng_draws_twice_without_the_ramp(setup, monkeypatch):
    calls = counting_rng(monkeypatch)
    res = results(setup, W.all_runs(2, arms=("adapt",)), dict(action="run_adaptive_only"))
    assert calls == [10000, 10000]
    monkeypatch.undo()
    assert res["shape"]["c_mode"] and AN.NOTE_B_UNTESTED in res["notes"]
    assert res["M4"]["judged"] is False and res["M4"]["reasons"] == [AN.NOTE_B_UNTESTED]
    # the adaptive arm's eps comes from the first draw: M1's paired step interval rebuilt here
    z = np.random.default_rng(8200).standard_normal(10000)
    av = res["arms"]["adapt"]
    g65 = setup["inp"]["groups"][0]
    noise = RU.frontier_noise(W.SIGMA, len(W.BATCHES))
    eb = math.sqrt(av["v_main"] / av["n_prime"]) * z
    sb = np.exp(av["lnS"] + eb) / (g65["S2"] * np.exp(noise[:, 0]))
    assert res["M1"]["adapt"]["main"]["step_interval_paired"] == [np.sort(sb)[249], np.sort(sb)[9750]]


# ----------------------------------------------------------------------------- item 10: the analysis on the world

def test_10_j_both_arms(setup):
    res = results(setup, W.all_runs(2))
    ad, rp = res["arms"]["adapt"], res["arms"]["ramp"]
    assert ad["judged"] and rp["judged"] and res["shape"]["n_prime"] == 2
    g65 = setup["inp"]["groups"][0]
    m1 = res["M1"]["adapt"]["main"]
    assert m1["step_ratio"] == ad["S"] / g65["S2"] and m1["token_ratio"] == ad["E"] / g65["E2"]
    half = 1.96 * math.sqrt(W.SIGMA ** 2 / 2 + W.SIGMA ** 2)
    assert m1["step_interval"] == [math.exp(math.log(m1["step_ratio"]) - half),
                                   math.exp(math.log(m1["step_ratio"]) + half)]
    assert res["M1"]["adapt"]["role"] == "judged" and res["M1"]["ramp"]["role"] == "description"
    for a in ("adapt", "ramp"):
        m2 = res["M2"][a]
        assert m2["E_in_range"] and m2["judged"], m2["reasons"]
        assert m2["r"] == res["arms"][a]["S"] / RU.hyper_front(setup["inp"]["refit"]["S_min_2"],
                                                               setup["inp"]["refit"]["E_min_2"], res["arms"][a]["E"])
    m4 = res["M4"]
    assert m4["judged"] and m4["q"] == res["M2"]["adapt"]["r"] / res["M2"]["ramp"]["r"]
    assert m4["pairs"] == dict(why="n' < 3") and m4["pairs_with_seed1"]["m"] == 3
    assert m4["correlation_why"] is None or m4["correlation"] is None
    assert res["sub_targets"][0]["frontier"]["batches"] == list(W.BATCHES)
    assert set(res["sub_targets"][0]["arms"]) == {"adapt", "ramp"}
    assert [x["batch"] for x in res["lr_difference"]["adapt"]] == [65536, 131072, 262144]
    assert all(abs(x["steps"]) < 1e-9 for x in res["lr_difference"]["adapt"])  # the made-up lr_ref lie on the fit
    assert set(res["ewa"]) == {"adapt", "ramp"}
    assert res["model_vs_actual"]["actual"]["q"] == m4["q"]
    assert len(res["M3"]["runs"]) == 6
    m3 = res["M3"]["runs"][0]
    run = next(r for r in W.all_runs(2) if r["name"] == m3["name"])
    exp = math.fsum((b["to_step"] - b["from_step"] + 1) * (0.056 + 0.116 * b["batch"] / 65536)
                    for b in run["batches"])
    assert m3["modelled_train_s"] == exp and m3["modelled_total_s"] == exp + 56.25
    assert [c["compare"] for c in res["can_say"]][:3] == ["M1", "M2", "M4"]
    assert res["fewer_steps_with_no_loss_degradation"] == (
        res["M1"]["adapt"]["main"]["verdict"] == AN.M1_WORDS[0] and res["M2"]["adapt"]["main"]["verdict"] in
        AN.M2_WORDS[:2])
    # part 18's check N10: the intervals and the words rebuilt here; the adaptive arm's eps from the first draw of
    # 8200, the ramp's from the second
    zr = np.random.default_rng(8200)
    z = {"adapt": zr.standard_normal(10000), "ramp": zr.standard_normal(10000)}
    inp = setup["inp"]
    noise = RU.frontier_noise(W.SIGMA, len(W.BATCHES))
    front = RU.hyperbola_frontier(inp["refit"], RU.check_refit(inp, noise))

    def m1_word(L, U):
        return AN.M1_WORDS[0] if U < 1 else (AN.M1_WORDS[1] if L > 1 else AN.M1_WORDS[2])

    def m2_word(L, U, words):
        if U < 1:
            return words[0]
        if U <= 1 + RU.DELTA:
            return words[1]
        return words[2] if L > 1 + RU.DELTA else words[3]
    assert m1["verdict"] == m1_word(*m1["step_interval"])
    sets = {}
    for a in ("adapt", "ramp"):
        av = res["arms"][a]
        eb = math.sqrt(av["v_main"] / av["n_prime"]) * z[a]
        sb = np.exp(av["lnS"] + eb) / (g65["S2"] * np.exp(noise[:, 0]))
        tb = (av["E"] + av["Bx"] * av["S"] * (np.exp(eb) - 1.0)) / (g65["E2"] * np.exp(noise[:, 0]))
        mm = res["M1"][a]["main"]
        assert mm["step_interval_paired"] == [np.sort(sb)[249], np.sort(sb)[9750]]
        assert mm["token_interval_paired"] == [np.sort(tb)[249], np.sort(tb)[9750]]
        Sb = av["S"] * np.exp(eb)
        Eb = av["E"] + av["Bx"] * av["S"] * (np.exp(eb) - 1.0)
        r = Sb / front.sets(Eb)
        u = np.isnan(r)
        L, U = float(np.sort(np.where(u, 0.0, r))[249]), float(np.sort(np.where(u, INF, r))[9750])
        assert res["M2"][a]["main"]["interval"] == [L, U]
        assert res["M2"][a]["main"]["verdict"] == m2_word(L, U, AN.M2_WORDS)
        sets[a] = (r, u)
    q = sets["adapt"][0] / sets["ramp"][0]
    uq = sets["adapt"][1] | sets["ramp"][1] | np.isnan(q)
    L, U = float(np.sort(np.where(uq, 0.0, q))[249]), float(np.sort(np.where(uq, INF, q))[9750])
    assert m4["main"]["interval"] == [L, U] and m4["main"]["verdict"] == m2_word(L, U, AN.M4_WORDS)


def plane_fig(inp, res, monkeypatch):
    monkeypatch.setattr(AN, "_fig_bytes", lambda fig: fig)
    fig = AN.draw_plane(inp, res)
    monkeypatch.undo()
    labels = fig.axes[0].get_legend_handles_labels()[1]
    import matplotlib.pyplot as plt
    plt.close(fig)
    return labels


def test_10_j2_the_plane_and_the_captions_by_the_frontier(setup, monkeypatch):
    # part 18's check S1: the legend and the appendix text by the frontier's kind
    res = results(setup, W.all_runs(2))
    inp = setup["inp"]
    assert res["_draw"]["front"].kind == "hyperbola"
    labels = plane_fig(inp, res, monkeypatch)
    assert "Frontier (seed-2 refit)" in labels and not any("hull" in x for x in labels)
    text = AN.captions(inp, setup["gate_doc"], res)
    assert "the frontier refit on seed 2 with its 95% band" in text and "convex hull" not in text
    noise = RU.frontier_noise(W.SIGMA, len(W.BATCHES))
    res["_draw"]["front"] = RU.hull_frontier(inp["groups"], noise)
    labels = plane_fig(inp, res, monkeypatch)
    assert "Frontier (lower convex hull of the fixed points)" in labels and "Frontier (seed-2 refit)" not in labels
    text = AN.captions(inp, setup["gate_doc"], res)
    assert ("the lower convex hull of the fixed batches' points $(S_2, E_2)$, with its 95% band from the same "
            "resampling") in text
    assert "the frontier refit on seed 2" not in text


def test_10_j3_caption_item_3_by_the_fitted_gamma(setup):
    # part 18's check N8: caption item 3 by the fitted gamma of gate.json (the matrix LR is proportional to
    # B^(gamma + 1/2))
    res = results(setup, W.all_runs(2))
    inp = setup["inp"]
    for gamma, word in ((-0.3, "rises"), (-0.7, "falls"), (-0.5, "stays the same")):
        gate = copy.deepcopy(setup["gate_doc"])
        gate["lr_fit"] = dict(gate["lr_fit"], gamma=gamma)
        text = AN.captions(inp, gate, res)
        assert f"the matrix learning rate {word} at every batch increase" in text
        assert r"$\eta(B) \propto B^{\gamma+1/2}$" in text
        assert "it rises at every batch increase" not in text


def test_10_k_the_wobble_mark_widens_the_main(setup):
    S = {("adapt", 1): 910.0 * math.exp(0.1), ("adapt", 2): 910.0, ("adapt", 3): 905.0}
    res = results(setup, W.all_runs(2, S=S))
    ad = res["arms"]["adapt"]
    assert ad["wobble"]["marked"] and ad["v_main"] > W.SIGMA ** 2
    m1 = res["M1"]["adapt"]
    assert m1["main"]["v"] == ad["v_main"] and m1["original"]["v"] == W.SIGMA ** 2
    assert res["M2"]["adapt"]["original"]["v"] == W.SIGMA ** 2
    if res["M4"]["judged"]:
        assert res["M4"]["original"] is not None


def test_10_l_unreached_arms_and_seed_1(setup):
    rows = W.all_runs(2)
    rows[4]["status"] = "unreached"  # l3_adapt_s3
    res = results(setup, rows)
    assert not res["arms"]["adapt"]["judged"] and res["M1"]["adapt"]["judged"] is False
    assert res["M4"]["judged"] is False
    a1 = W.run_row("adapt", 1, W.arm_batches("adapt", 900.0), 900.0, status="unreached")
    res = results(setup, [a1])
    for a in ("adapt", "ramp"):
        assert not res["arms"][a]["judged"]
        assert any("規則によって走らせなかった" in x for x in res["arms"][a]["reasons"])
    # the ramp's seed 1 did not reach: (c), M1 and M2 judged, M4 not, the note
    r1 = W.run_row("ramp", 1, W.arm_batches("ramp", 1265.0), 1265.0, status="unreached")
    rows = [W.all_runs(2)[0], r1] + [r for r in W.all_runs(2) if r["arm"] == "adapt" and r["seed"] > 1]
    res = results(setup, rows)
    assert res["shape"]["c_mode"] and res["arms"]["adapt"]["judged"] and not res["arms"]["ramp"]["tested"]
    assert res["M4"]["reasons"] == [AN.NOTE_B_UNTESTED] and AN.NOTE_B_UNTESTED in res["notes"]


def test_10_m_stopped_at_the_cap(setup):
    rows = copy.deepcopy(W.all_runs(2)[:5])
    rows[4]["status"] = "stopped_at_cap"
    res = results(setup, rows, stopped_at_cap=True)
    assert res["shape"]["n_prime"] == 1 and res["arms"]["adapt"]["judged"] and res["arms"]["adapt"]["s2_arm"] is None
    assert res["gpu"]["stopped_at_cap"] is True


def test_10_n_dominance_and_out_of_range(setup):
    S = {("adapt", s): 650.0 * (1 + 0.002 * s) for s in (1, 2, 3)}
    res = results(setup, W.all_runs(2, S=S))
    ad = res["arms"]["adapt"]
    assert ad["E"] < setup["inp"]["groups"][0]["E2"] and not res["M2"]["adapt"]["judged"]
    m1 = res["M1"]["adapt"]
    assert m1["main"]["step_interval_paired"][1] < 1 and m1["main"]["token_interval_paired"][1] < 1
    assert m1["dominance"] == AN.DOMINANCE
    assert res["M4"]["judged"] is False and "step_ratio" in res["M4"]["description"]


def test_10_o_the_65536_S2_missing_and_rows_2_3(tmp_path):
    w = W.World(tmp_path / "a")
    w.set_S2(65536, INF)
    w.write()
    gate = gate_of(w, tmp_path / "a_gate", action="run_both", n=2)
    inp = IN.read_inputs(w.root, with_vals=True)
    st = dict(inp=inp, gate_doc=json.loads((gate / "gate.json").read_text()))
    res = results(st, W.all_runs(2))
    m1 = res["M1"]["adapt"]
    assert m1["judged"] is False and m1["s2_missing"] and m1["note"] == AN.NOTE_S1_BIAS
    assert m1["point_S1"]["step_ratio"] == res["arms"]["adapt"]["S"] / inp["groups"][0]["S1"]
    assert m1["dominance"] is None
    for kind, row, batch in (("at_most", 2, 65536), ("at_least", 3, max(W.BATCHES))):
        w = W.World(tmp_path / kind)
        w.fit3["statement"] = {"kind": kind}
        w.write()
        gate = gate_of(w, tmp_path / f"{kind}_gate")
        g = json.loads((gate / "gate.json").read_text())
        assert (g["action"], g["n"]) == ("run_adaptive_only", 1)
        inp = IN.read_inputs(w.root, with_vals=True)
        res = results(dict(inp=inp, gate_doc=g), W.all_runs(1, arms=("adapt",)))
        m2 = res["M2"]["adapt"]
        assert not m2["judged"] and m2["reasons"] == [f"分岐の表の行{row}"]
        assert m2["description"]["batch"] == batch and m2["description"]["judged"]
        assert AN.NOTE_ROWS23 in res["notes"] and res["M4"]["judged"] is False


def test_10_p_decisions_notes_and_naganuma(setup):
    rows = W.all_runs(2)
    for r in rows:
        if r["arm"] == "adapt":
            for d in r["decisions"]:
                d["values"]["ceiling"]["token"] = d["values"]["main_A_U"]["token"] * 1.5  # ratio 0.67 > 0.5
    res = results(setup, rows)
    dn = res["decisions"]
    assert dn["n_ceiling_used"] == 4 and AN.NOTE_SATURATED in res["M4"]["notes"]
    assert all(p["increases_after_first"] == 1 for p in dn["runs"]) and AN.NOTE_JUMP not in dn["notes"]
    flat = W.all_runs(2)
    for r in flat:
        if r["arm"] == "adapt":
            r["decisions"] = r["decisions"][:1]
    res = results(setup, flat)
    assert AN.NOTE_JUMP in res["M4"]["notes"]
    p = res["decisions"]["runs"][0]
    assert p["last_over_first"] == 1.0 and p["n_decisions"] == 1
    ng = res["M1"]["naganuma"]
    assert ng["source"] == "E2" and ng["token"] == setup["inp"]["groups"][0]["E2"]
    assert ng["loss"] is None or ng["difference"] == ng["loss"] - W.L_STAR


def test_10_q_h100_and_overlap_notes(setup):
    res = results(setup, W.all_runs(2), gpu_kind="h100")
    assert any("H100" in x for x in res["notes"])
    assert not res["_draw"]["overlap"]  # n' = 2


# ----------------------------------------------------------------------------- item 10: analyze's stops

def test_10_r_analyze_stops(setup, tmp_path, capsys):
    w = setup["w"]
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps(W.runs_doc(W.all_runs(2))))
    g2 = tmp_path / "gate2"
    import shutil
    shutil.copytree(setup["gate"], g2)
    files = copy.deepcopy(setup["gate_doc"]["inputs"])
    files["files"][1]["sha256"] = "0" * 64
    set_gate(g2, inputs=files)
    args = ["analyze", "--root", str(w.root), "--gate", str(g2), "--runs", str(runs)]
    assert AN.main(args + ["--out", str(tmp_path / "o1")]) == 1
    assert "not gate.json's inputs" in capsys.readouterr().out and not (tmp_path / "o1").exists()
    shutil.rmtree(g2)
    shutil.copytree(setup["gate"], g2)
    set_gate(g2, action="do_not_run", n=None)
    assert AN.main(args + ["--out", str(tmp_path / "o2")]) == 1
    assert "do_not_run" in capsys.readouterr().out and not (tmp_path / "o2").exists()
    (g2 / "gate.json").write_text((g2 / "gate.json").read_text() + " ")
    assert AN.main(args + ["--out", str(tmp_path / "o3")]) == 1
    assert "SHA-256 is not its manifest's" in capsys.readouterr().out


# ----------------------------------------------------------------------------- item 11: outputs

def all_files(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


def test_11_a_gate_and_analyze_twice_bit_identical_and_the_screen(setup, tmp_path, capsys):
    w = setup["w"]
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps(W.runs_doc(W.all_runs(2))))
    outs = []
    for k in (1, 2):
        assert RU.main(["gate", "--root", str(w.root), "--out", str(tmp_path / f"g{k}")]) == 0
        set_gate(tmp_path / f"g{k}", action="run_both", n=2)
        assert AN.main(["analyze", "--root", str(w.root), "--gate", str(tmp_path / f"g{k}"), "--runs", str(runs),
                        "--out", str(tmp_path / f"a{k}")]) == 0
        outs.append((all_files(tmp_path / f"g{k}"), all_files(tmp_path / f"a{k}")))
    assert outs[0] == outs[1]
    assert sorted(outs[0][1]) == sorted(AN.FILES + ("manifest.json",))
    cap = capsys.readouterr()
    lines = cap.out.strip().splitlines()
    assert cap.err == "" and all(W.SCREEN_LINE.fullmatch(x) for x in lines), lines
    assert lines.count("gate: complete") == 2 and lines.count("analyze: complete") == 2
    # the figures are there and are a PNG and a PDF
    a = outs[0][1]
    for f in ("figC_main", "figC_appendix_plane", "figC_appendix_batches"):
        assert a[f + ".png"][:8] == b"\x89PNG\r\n\x1a\n" and a[f + ".pdf"][:5] == b"%PDF-"
    # no fake run_id outside the manifest's inputs
    for name, data in list(outs[0][0].items()) + list(a.items()):
        if name == "manifest.json":
            man = json.loads(data)
            assert all(W.RID_MARK not in json.dumps(v) for k, v in man.items() if k != "inputs")
            assert any(W.RID_MARK in i["path"] for i in man["inputs"]) == (name in a and data == a["manifest.json"])
        else:
            assert W.RID_MARK.encode() not in data, name
    res = json.loads(a["figC_results.json"])
    assert list(res)[0] == "format" and res["format"] == AN.RESULTS_FORMAT
    cap_md = a["figC_captions.md"].decode()
    assert "Main figure" in cap_md and "Verdicts" in cap_md and "not recomputed" in cap_md


def test_11_b_exception_texts_carry_no_value(setup, tmp_path, capsys, monkeypatch):
    w = setup["w"]
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps(W.runs_doc(W.all_runs(2))))

    def boom(*a, **k):
        raise ValueError("a value 1.2345 and l3_adapt_s2")
    monkeypatch.setattr(AN, "compute_results", boom)
    assert AN.main(["analyze", "--root", str(w.root), "--gate", str(setup["gate"]), "--runs", str(runs), "--out",
                    str(tmp_path / "o")]) == 1
    out = capsys.readouterr().out
    assert out.strip() == "analyze: stopped (ValueError: (the text is not shown: it may carry a value))"
    monkeypatch.undo()
    monkeypatch.setattr(RU, "compute_gate", boom)
    assert RU.main(["gate", "--root", str(w.root), "--out", str(tmp_path / "g")]) == 1
    assert capsys.readouterr().out.strip() == "gate: stopped (ValueError: (the text is not shown: it may carry a " \
                                              "value))"
    assert not (tmp_path / "g").exists() and not (tmp_path / "o").exists()
    monkeypatch.undo()
    # the tools' own stops: no decimal number, no run_id
    bad = W.runs_doc(W.all_runs(2))
    bad["runs"][3]["batches"][-1]["batch"] = 12345  # l3_ramp_s2: the batch at the crossing is not the slope
    runs.write_text(json.dumps(bad))
    assert AN.main(["analyze", "--root", str(w.root), "--gate", str(setup["gate"]), "--runs", str(runs), "--out",
                    str(tmp_path / "o")]) == 1
    out = capsys.readouterr().out
    assert out.startswith("analyze: stopped (StopAndAsk: ") and not re.search(r"\d\.\d", out)
    assert W.RID_MARK not in out


def test_11_c_the_output_folder_is_new(setup, tmp_path, capsys):
    (tmp_path / "g").mkdir()
    assert RU.main(["gate", "--root", str(setup["w"].root), "--out", str(tmp_path / "g")]) == 1
    assert "output folder exists" in capsys.readouterr().out and not any((tmp_path / "g").iterdir())
