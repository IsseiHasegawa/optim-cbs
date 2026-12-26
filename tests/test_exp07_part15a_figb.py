"""exp07 part 15a (the request of 2026-12-26, sec. 7.1, item 4): todo5_figb, Figure B's analysis (todo5 図Bの解析 8's
tests 1 to 6 and the request's additions) on made-up records and made-up estimates (the part 15a world). Only the part
15a world file is imported; every number is made up.
"""
import contextlib
import io
import json
import math
import re
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part15a_world import (FA, FB, FE, I4, I5, INF, L_STAR, T, C, build_world,  # noqa: E402
                                      use_target, write_estimates, write_json)

SCREEN = re.compile(r"^(figB \((all|line3)\): complete, [0-9]+ runs, [0-9]+ points|"
                    r"written: [A-Za-z0-9_./]+ sha256 [0-9a-f]{64})$")
WV = FB.WINDOW_VERSIONS


def main_quiet(argv):
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        code = FB.main(argv)
    return code, buf.getvalue(), err.getvalue()


def specials(w):
    """Line 3's main run: U side +inf at the 8th sqrt(2)-grid step, L side alone +inf at the 9th, non-finite weights at
    the 11th; the appendix run of line 1 at 131,072 misses its first estimate."""
    g4 = T.grid_steps(262144, 10 ** 6, 4)
    r1 = "run_l3_b262144_p4_s2"
    sp = {(r1, g4[7]): "U_inf", (r1, g4[8]): "L_inf", (r1, g4[10]): "nonfinite_weights"}
    rd = I5.run_dir(w.root, "run_l1_b131072_p4_s2")
    first = I5.run_checkpoints(rd)["included"][0]["step"]
    return sp, {("run_l1_b131072_p4_s2", first)}, g4


@pytest.fixture(scope="module")
def fb(tmp_path_factory):
    root = tmp_path_factory.mktemp("figb")
    w = build_world(root / "drive")
    with pytest.MonkeyPatch.context() as mp:
        use_target(mp, w)
        assert FA.main(["--root", str(w.root), "--out", str(root / "figa")]) == 0
        groups = I5.read_groups(w.root)
        runs = I5.required_runs(groups) + I5.appendix_runs(groups)["rows"]
        sp, missing, g4 = specials(w)
        comps = write_estimates(w, root / "est", runs, special=sp, missing=missing)
        outs = {}
        for scope in ("all", "line3"):
            code, out, err = main_quiet(["analyze", "--root", str(w.root), "--estimates", str(root / "est"), "--figa",
                                         str(root / "figa"), "--out", str(root / f"out_{scope}"), "--scope", scope])
            assert code == 0 and err == "", err
            outs[scope] = out
        yield dict(world=w, root=root, est=root / "est", figa=root / "figa", out=root / "out_all",
                   out3=root / "out_line3", screen=outs, comps=comps, special=sp, missing=missing, g4=g4)


def load(out, name):
    return json.loads((Path(out) / name).read_text())


def back(x):
    """+inf as the output files write it (figb_estimate.jsonable) back to a float."""
    return INF if x == {"infinite": True} else x


def run_rec(points_doc, rid):
    return next(r for r in points_doc["runs"] if r["run_id"] == rid)


# ----------------------------------------------------------------------------- made-up point rows for the windows

def P(step, tokens, kinds=("grid4",), value=1.0, status="estimated"):
    vals = {}
    for v in WV + ("main_A_L",):
        tok = value if not callable(value) else value(tokens)
        vals[v] = dict(token=tok, bnd_tau0p9=tok, nonfinite=FB.nonfinite(tok), infinite=tok == INF)
    return dict(step=step, tokens=tokens, kinds=list(kinds), status=status,
                values=vals if status == "estimated" else None)


def prun(points, rid="R"):
    return dict(run_id=rid, line=3, batch=I5.MAIN_BATCH, seed=2, role="required", points=points)


GRID = [(100, 1000), (141, 1410), (200, 2000), (283, 2830), (400, 4000), (566, 5660)]


def grid_run(value=1.0, extra=()):
    return prun([P(s, t, value=value) for s, t in GRID] + list(extra))


# ----------------------------------------------------------------------------- test 1: window means

def test_1_a_constant_gives_itself():
    w = FB.window(grid_run(7.5), 4500.0, "main_A_U", None, 1000)
    assert w["status"] == "computed" and w["mean"] == pytest.approx(7.5, rel=1e-14)
    assert (w["T_start"], w["T_end"], w["n_used"], w["marks"]) == (1000, 4500.0, 5, [])
    assert w["E_from"] == dict(kind="interpolated", steps=[400, 566])


def test_1_a_line_gives_the_trapezoid_rule():
    def f(t):
        return 3.0 + 0.002 * t
    w = FB.window(grid_run(f), 4000.0, "main_A_U", None, 1000)  # E at a checkpoint's tokens
    assert w["E_from"] == dict(kind="checkpoint", steps=[400]) and w["E_value"] == f(4000)
    assert w["mean"] == pytest.approx(f((1000 + 4000) / 2), rel=1e-13)
    pts = [(t, f(t)) for _, t in GRID if t <= 4000]
    trap = sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in zip(pts[:-1], pts[1:])) / (4000 - 1000)
    assert w["mean"] == trap


def test_1_the_value_at_E_is_log_log():
    def f(t):
        return 0.5 * t ** 0.7
    w = FB.window(grid_run(f), 3000.0, "main_A_U", None, 1000)
    x0, x1 = math.log(2830), math.log(4000)
    want = math.exp(math.log(f(2830)) + (math.log(3000) - x0) * (math.log(f(4000)) - math.log(f(2830))) / (x1 - x0))
    assert w["E_value"] == want and w["E_value"] == pytest.approx(f(3000), rel=1e-12)  # a power law exactly
    assert w["T_end"] == 3000.0 and w["n_used"] == 4


def test_1_no_grid_point_after_E_uses_the_next_checkpoint_of_any_kind():
    run = grid_run(2.0, extra=[P(700, 7000, kinds=("last",), value=8.0)])
    w = FB.window(run, 6000.0, "main_A_U", None, 1000)
    assert w["E_from"] == dict(kind="interpolated", steps=[566, 700])
    assert w["E_value"] == pytest.approx(math.exp(math.log(2.0) + (math.log(6000) - math.log(5660)) *
                                                  (math.log(8.0) - math.log(2.0)) / (math.log(7000) - math.log(5660))))
    w = FB.window(run, 6000.0, "main_A_U", 650, 1000)  # that checkpoint after s_d
    assert "窓の端が発散の後の点に依る" in w["marks"]
    w = FB.window(grid_run(2.0), 6000.0, "main_A_U", None, 1000)  # no checkpoint after E at all
    assert w["marks"] == ["窓を早く終えた"] and w["T_end"] == 5660


# ----------------------------------------------------------------------------- test 2: non-finite points and E

def test_2_a_nonfinite_point_inside_is_left_out():
    pts = [P(s, t, value=(INF if s == 200 else 0.0 if s == 283 else 4.0)) for s, t in GRID]
    w = FB.window(prun(pts), 4500.0, "main_A_U", None, 1000)
    assert w["n_excluded_nonfinite"] == 2 and w["n_used"] == 3 and w["mean"] == pytest.approx(4.0, rel=1e-14)
    pts = [P(s, t, value=4.0) if s != 141 else P(s, t, status="nonfinite_weights") for s, t in GRID]
    w = FB.window(prun(pts), 4500.0, "main_A_U", None, 1000)
    assert w["n_excluded_nonfinite"] == 1


def test_2_a_nonfinite_neighbour_of_E_ends_the_window_early():
    pts = [P(s, t, value=(math.nan if s == 566 else 4.0)) for s, t in GRID]
    w = FB.window(prun(pts), 4500.0, "main_A_U", None, 1000)
    assert w["marks"] == ["窓を早く終えた"] and w["T_end"] == 4000 and w["E_value"] is None
    pts = [P(s, t, value=(INF if s == 400 else 4.0)) for s, t in GRID]
    w = FB.window(prun(pts), 4000.0, "main_A_U", None, 1000)  # E at a non-finite checkpoint
    assert w["marks"] == ["窓を早く終えた"] and w["T_end"] == 2830


def test_2_a_nonfinite_first_point_and_E_before_T_a():
    pts = [P(s, t, value=(INF if s == 100 else 4.0)) for s, t in GRID]
    w = FB.window(prun(pts), 4500.0, "main_A_U", None, 1000)
    assert "窓の始まりの点が非有限" in w["marks"] and (w["T_a"], w["T_start"]) == (1000, 1410)
    for E in (1000.0, 900.0):
        w = FB.window(grid_run(), E, "main_A_U", None, 1000)
        assert w["status"] == "undetermined" and w["why"] == "E <= T_a" and w["mean"] is None
    w = FB.window(grid_run(), None, "main_A_U", None, 1000)
    assert w["why"] == "E is missing"
    assert FB.first_drawn_tokens(prun([P(50, 500), P(141, 1410), P(120, 1200, kinds=("common",))])) == 1410


def figa_group(line, E2, E1=5000.0):
    return dict(line=line, batch=I5.MAIN_BATCH, main=dict(E2=E2, E1=E1, E2_reason=None if E2 else "no seed-2 run"))


def test_2_S2_missing_gives_the_E1_window_and_the_common_interval():
    runs = {3: grid_run(3.0), 2: grid_run(2.0), 1: grid_run(1.0)}
    for line, r in runs.items():
        r["run_id"], r["line"] = f"R{line}", line
    fg = dict(groups=[figa_group(3, None, E1=4500.0), figa_group(2, 5000.0), figa_group(1, 3000.0)])
    out, common = FB.windows(runs, fg, {})
    l3 = next(x for x in out if x["line"] == 3)
    assert l3["main"]["status"] == "undetermined" and l3["main"]["why"].startswith("S_2 is missing")
    assert all(v["status"] == "undetermined" for v in l3["main"]["versions"].values())
    assert l3["e1_substitute"]["mark"] == "窓の終わりをE1で代用" and l3["e1_substitute"]["E"] == 4500.0
    assert l3["e1_substitute"]["versions"]["main_A_U"]["mean"] == pytest.approx(3.0, rel=1e-14)
    assert [x["line"] for x in out] == [3, 1, 2]
    assert common["status"] == "computed" and common["same_T_a"] is True and common["E_end"] == 3000.0
    assert common["lines_without_E"] == [3] and common["note"] == "lines without E left out: [3]"
    assert set(common["by_line"]) == {"1", "2"}
    assert common["by_line"]["2"]["naganuma_U"]["T_end"] == 3000.0
    runs[1]["points"] = runs[1]["points"][1:]  # line 1's T_a moves: the lines no longer share it
    _, common = FB.windows(runs, fg, {})
    assert common["status"] == "undetermined" and common["why"] == "T_a differs between the lines"


# ----------------------------------------------------------------------------- test 3: s_d

def vrow(step, raw, sel=None, kinds=("fine",)):
    v = {"raw": dict(loss=raw)}
    if sel is not None:
        v["ewa0.9:keep"] = dict(loss=sel)
    return dict(step=step, kinds=list(kinds), versions=v)


def div(rows, version="raw", marked=True):
    run = dict(run_id="R", line=2, batch=I5.MAIN_BATCH, seed=2)
    g = dict(version=version, main=dict(marks=dict(after_target_nonfinite=dict(seed1=False, seed2=marked))))
    return FB.divergence(run, dict(val_rows=rows), g, 3.5)


def test_3_s_d():
    rows = [vrow(10, 3.8), vrow(20, 3.4), vrow(30, 3.45), vrow(40, 3.6), vrow(25, 1.0, kinds=("extra",))]
    d = div(rows)
    assert (d["first_below_step"], d["s_d"]) == (20, 20)  # no new minimum after the target
    rows = [vrow(10, 3.8), vrow(20, 3.4), vrow(30, 3.3), vrow(40, 3.6), vrow(50, math.nan)]
    assert div(rows)["s_d"] == 30
    # the raw weights never go below the target: the run's version decides the first val
    rows = [vrow(10, 3.9, 3.8), vrow(20, 3.7, 3.4), vrow(30, 3.6, 3.3), vrow(40, 3.65, 3.2)]
    d = div(rows, version="ewa0.9:keep")
    assert (d["first_below_step"], d["s_d"]) == (20, 30)
    d = div(rows, marked=False)
    assert d["s_d"] is None and d["why"] == "no divergence mark in Figure A"
    d = div([vrow(10, 3.9)], marked=True)
    assert d["s_d"] is None and d["why"].startswith("the version never goes below")


def test_3_the_world_run_that_diverges(fb):
    d = next(x for x in load(fb["out"], "figB_divergence.json")["runs"] if x["run_id"] == "run_l2_b262144_p4_s2")
    rec = I5.run_records(fb["world"].root, "run_l2_b262144_p4_s2")
    S2 = load(fb["figa"], "figA_groups.json")
    s2 = next(g for g in S2["groups"] if (g["line"], g["batch"]) == (2, 262144))["main"]["S2"]
    steps = [r["step"] for r in rec["val_rows"] if "extra" not in r["kinds"]]
    assert d["marked"] is True and d["s_d"] == max(s for s in steps if s <= 1.3 * s2)
    pts = run_rec(load(fb["out"], "figB_points.json"), "run_l2_b262144_p4_s2")["points"]
    after = [p for p in pts if p["step"] > d["s_d"]]
    assert after and all("after s_d" in p["excluded_reasons"] and not p["drawn"] for p in after)
    w = next(x for x in load(fb["out"], "figB_windows.json")["lines"] if x["line"] == 2)
    assert "窓の端が発散の後の点に依る" in w["main"]["versions"]["main_A_U"]["marks"]


# ----------------------------------------------------------------------------- test 4: description 2

def descr_inputs(bcrits, means):
    win = [dict(line=l, main=dict(versions={v: dict(status="computed" if means[l] is not None else "undetermined",
                                                    mean=means[l]) for v in WV}), e1_substitute=None)
           for l in (3, 1, 2)]
    lines = dict(lines=[dict(line=l, targets=[dict(k=0, fits=dict(main=(
        dict(status="undetermined", B_crit=None) if bcrits[l] == "u" else
        dict(status="fitted", B_crit=FE.jsonable(bcrits[l])))))]) for l in (1, 2, 3)])
    ratios = dict(targets=[dict(k=0, ratios=[dict(pair=[3, 2], point=2.0, interval=None, statement=None),
                                             dict(pair=[2, 1], point=0.5, interval=None, statement=None)])])
    return win, None, lines, ratios


def test_4_description_2_leaves_out_lines():
    d = FB.descriptions(*descr_inputs({1: 1e5, 2: 2e5, 3: 4e5}, {1: 10.0, 2: 20.0, 3: 20.0}))
    d2 = [x for x in d["description2"] if x["row"] == "main" and x["version"] == "main_A_U"][0]
    want = [math.log(1e4), math.log(1e4), math.log(2e4)]
    assert d2["status"] == "computed" and d2["log_c"] == pytest.approx(sum(want) / 3, rel=1e-14)
    assert d2["residuals"]["3"] == pytest.approx(math.log(2e4) - sum(want) / 3)
    d = FB.descriptions(*descr_inputs({1: 0.0, 2: INF, 3: 4e5}, {1: 10.0, 2: 20.0, 3: 20.0}))
    d2 = d["description2"][0]
    assert d2["status"] == "undetermined" and d2["why"] == "fewer than 2 lines remain"
    assert [x["line"] for x in d2["left_out"]] == [1, 2]
    d = FB.descriptions(*descr_inputs({1: "u", 2: 2e5, 3: 4e5}, {1: 10.0, 2: None, 3: 20.0}))
    d2 = d["description2"][0]
    assert d2["status"] == "undetermined"
    assert d2["left_out"] == [dict(line=1, why="B_crit is 0, +inf or not determined"),
                              dict(line=2, why="the window mean is not determined")]
    d = FB.descriptions(*descr_inputs({1: "u", 2: 2e5, 3: 4e5}, {1: 10.0, 2: 10.0, 3: 20.0}))
    assert d["description2"][0]["status"] == "computed" and d["description2"][0]["residuals"].keys() == {"2", "3"}
    d1 = d["description1"][0]
    assert d1["pair"] == [3, 2] and d1["B_crit_ratio"] == 2.0 and d1["window_ratio"] == 2.0
    assert {x["row"] for x in d["description1"]} == {"main"} and {x["version"] for x in d["description1"]} == set(WV)


# ----------------------------------------------------------------------------- test 5: P1 and P2

PGRID = [(100, 100), (141, 141), (200, 200), (283, 283), (400, 400), (566, 566), (800, 800)]


def test_5_P1_and_P2_choice():
    run = prun([P(s, t) for s, t in PGRID] + [P(850, 850, kinds=("last",))])
    (p1, w1, _), (p2, _, _) = FB.pick_P(run, 400.0)  # E at a checkpoint's tokens: that checkpoint
    assert p1["step"] == 400 and w1 is None and p2["tokens"] == 100
    (p1, _, _), _ = FB.pick_P(run, 399.9)
    assert p1["step"] == 283
    tie = prun([P(100, 100), P(400, 400), P(800, 800)])
    (p1, _, _), (p2, _, _) = FB.pick_P(tie, 800.0)  # 100 and 400 equally near 200: fewer tokens
    assert p1["step"] == 800 and p2["step"] == 100
    (p1, _, rule), (p2, _, _) = FB.pick_P(run, None)  # S_2 missing: the run's last checkpoint
    assert p1["step"] == 850 and rule.startswith("S_2 is missing") and p2["tokens"] == 200
    (p1, w1, _), (p2, w2, _) = FB.pick_P(run, 50.0)
    assert p1 is None and w1 == "no sqrt(2)-grid checkpoint with tokens <= E" and p2 is None and w2 == "P1 is not there"
    nf = prun([P(100, 100, status="nonfinite_weights"), P(400, 400, status="nonfinite_weights")])
    rec = FB.P_record(nf, 400.0, "/nonexistent", Path("/nonexistent"), 3)  # nothing is read for such a point
    for tag, step in (("P1", 400), ("P2", 100)):
        assert rec[tag]["step"] == step and rec[tag]["items"] is None and rec[tag]["copies"] is None
        assert rec[tag]["why"] == "the checkpoint has no estimate (nonfinite_weights)"


def test_5_the_copies_and_the_items(fb):
    Pdoc = load(fb["out"], "figB_P.json")
    assert [x["line"] for x in Pdoc["lines"]] == [3, 1, 2]
    pts = load(fb["out"], "figB_points.json")
    for ln in Pdoc["lines"]:
        for tag in ("P1", "P2"):
            r = ln[tag]
            assert r["items"] is not None, (ln["line"], tag, r["why"])
            names = sorted(r["copies"])
            stem = f"P/l{ln['line']}_{tag}"
            assert names == [stem + ".json", stem + ".pt"]
            src = Path(fb["est"]) / ln["run_id"] / f"step{r['step']:07d}"
            for ext in ("pt", "json"):
                f = src.with_name(src.name + "." + ext)
                assert (fb["out"] / f"{stem}.{ext}").read_bytes() == f.read_bytes()
                assert r["source_sha256"][f.name] == C.sha256_file(f) == r["copies"][f"{stem}.{ext}"]["sha256"]
            mats = torch.load(fb["out"] / f"{stem}.pt", map_location="cpu", weights_only=True)
            js = json.loads((fb["out"] / f"{stem}.json").read_text())
            assert FE.jsonable(FE.composites(mats)) == js["composites"]  # nothing of the materials is missing
            it = r["items"]
            row = next(p for p in run_rec(pts, ln["run_id"])["points"] if p["step"] == r["step"])
            assert it["main_A_U"] == row["values"]["main_A_U"] and it["K_ck"] == r["step"] + 1
            n = mats["run"]["n"]
            cm = js["composites"]["versions"]["main"]["constants"]
            for name, m in mats["matrices"].items():
                pm = it["per_matrix"][name]
                assert pm["nu1"] == m["numerator"][str(n)]["nu"] and pm["sv_G"] == m["sv_G"].tolist()
                assert (pm["D0"], pm["Di"], pm["X"], pm["Y"], pm["Z"], pm["w_s1"], pm["W_fro"]) == (
                    m["D0"], m["Di"], m["X"], m["Y"], m["Z"], m["w_s1"], m["W_fro"])
                assert (pm["a"], pm["b"], pm["rho"], pm["ell_max"]) == (cm[name]["a"], cm[name]["b"], cm[name]["rho"],
                                                                       cm[name]["ell_max"])
                want = math.sqrt(m["r"]) if js["composites"]["polar"] == "svd" else min(b["ell"] for b in m["blocks"])
                assert pm["ell_min"] == want
                for Pn, v in m["numerator"].items():
                    assert pm["numerator"][Pn] == dict(nu=v["nu"], chosen=v["chosen"], row_tr_sqrt=v["row"]["tr_sqrt"],
                                                       col_tr_sqrt=v["col"]["tr_sqrt"])
    l3 = next(x for x in Pdoc["lines"] if x["line"] == 3)
    E = load(fb["figa"], "figA_groups.json")
    E2 = next(g for g in E["groups"] if (g["line"], g["batch"]) == (3, 262144))["main"]["E2"]
    g4 = [p for p in run_rec(pts, "run_l3_b262144_p4_s2")["points"] if "grid4" in p["kinds"]]
    assert l3["P1"]["tokens"] == max(p["tokens"] for p in g4 if p["tokens"] <= E2) and l3["E"] == E2
    goal = l3["P1"]["tokens"] / 4
    assert l3["P2"]["tokens"] == min(g4, key=lambda p: (abs(math.log(p["tokens"] / goal)), p["tokens"]))["tokens"]


# ----------------------------------------------------------------------------- test 6: two runs and compare-line3

def test_6_two_runs_give_the_same_bytes_and_line_3_agrees(fb, monkeypatch):
    use_target(monkeypatch, fb["world"])
    out2 = fb["root"] / "out_all_2"
    code, screen, _ = main_quiet(["analyze", "--root", str(fb["world"].root), "--estimates", str(fb["est"]),
                                  "--figa", str(fb["figa"]), "--out", str(out2), "--scope", "all"])
    assert code == 0 and screen == fb["screen"]["all"]
    files = sorted(str(p.relative_to(fb["out"])) for p in fb["out"].rglob("*") if p.is_file())
    assert files == sorted(str(p.relative_to(out2)) for p in out2.rglob("*") if p.is_file())
    for f in files:
        assert (fb["out"] / f).read_bytes() == (out2 / f).read_bytes(), f
    cmp = fb["root"] / "cmp.json"
    code, out, _ = main_quiet(["compare-line3", "--partial", str(fb["out3"]), "--full", str(fb["out"]), "--out",
                               str(cmp)])
    rec = json.loads(cmp.read_text())
    assert code == 0 and rec["passed"] is True and rec["differ"] == []
    assert "P/l3_P1.pt" in rec["items"] and "figB_windows.json/lines/3" in rec["items"]
    assert out.splitlines()[0] == f"compare-line3: passed, {len(rec['items'])} items, 0 differ"
    # one line-3 item changed in a copy of the full output
    bad = fb["root"] / "out_all_bad"
    shutil.copytree(fb["out"], bad)
    doc = json.loads((bad / "figB_windows.json").read_text())
    doc["lines"][0]["T_a"] += 1
    (bad / "figB_windows.json").write_text(C.json_text(doc))
    code, out, _ = main_quiet(["compare-line3", "--partial", str(fb["out3"]), "--full", str(bad), "--out", str(cmp)])
    rec = json.loads(cmp.read_text())
    assert code == 1 and rec["passed"] is False and rec["differ"] == ["figB_windows.json/lines/3"]
    shutil.rmtree(bad)
    shutil.copytree(fb["out"], bad)
    (bad / "P" / "l3_P2.pt").write_bytes((bad / "P" / "l3_P2.pt").read_bytes() + b"\0")
    assert FB.compare_line3(fb["out3"], bad)["differ"] == ["P/l3_P2.pt"]
    shutil.rmtree(bad)


def test_the_line3_scope_holds_line_3_only(fb):
    pts = load(fb["out3"], "figB_points.json")
    assert [(r["line"], r["batch"], r["seed"]) for r in pts["runs"]] == [(3, 262144, 2), (3, 65536, 2)]
    assert [x["line"] for x in load(fb["out3"], "figB_windows.json")["lines"]] == [3]
    assert load(fb["out3"], "figB_windows.json")["common"] is None
    assert not (fb["out3"] / "figB_descriptions.json").exists() and (fb["out"] / "figB_descriptions.json").exists()
    assert sorted(p.name for p in (fb["out3"] / "P").iterdir()) == ["l3_P1.json", "l3_P1.pt", "l3_P2.json",
                                                                     "l3_P2.pt"]


# ----------------------------------------------------------------------------- the point table and the exclusions

def test_nonfinite_is_not_a_positive_finite_number():
    for x in (INF, 0.0, math.nan, -1.0, None, -INF):
        assert FB.nonfinite(x) is True
    assert FB.nonfinite(1e-300) is False and FB.nonfinite(5.0) is False


def test_the_point_table_and_the_y_value(fb):
    pts = load(fb["out"], "figB_points.json")
    r1 = run_rec(pts, "run_l3_b262144_p4_s2")
    g4 = fb["g4"]
    by = {p["step"]: p for p in r1["points"]}
    for (rid, step), comps in fb["comps"].items():
        if rid != "run_l3_b262144_p4_s2":
            continue
        p = by[step]
        js = json.loads(C.json_text(FE.jsonable(comps)))
        for name, path in FB.VALUE_PATHS.items():
            e = FB.get(js, path)
            assert back(p["values"][name]["token"]) == FB.num(e["token"])
            assert back(p["values"][name]["bnd_tau0p9"]) == FB.num(e["bnd_tau0p9"])  # units()' bnd_tau0p9
        kap = comps["kappa_w"]
        assert back(p["values"]["main_A_U_nokappa"]["token"]) == comps["versions"]["main"]["A"]["U"]["token"] / kap
        assert p["K"] == step + 1 and p["kappa_w"] == kap and p["polar"] == "ns5"
    assert set(by[g4[0]]["values"]) == set(FB.VALUE_PATHS) | {"main_A_U_nokappa", "main_A_L_nokappa"}
    u, l, nf = by[g4[7]], by[g4[8]], by[g4[10]]
    assert u["values"]["main_A_U"]["nonfinite"] is True and u["values"]["main_A_U"]["infinite"] is True
    assert u["excluded_reasons"] == ["U side is non-finite"] and u["drawn"] is False
    assert l["drawn"] is True and l["band_to_top"] is True and l["values"]["main_A_L"]["infinite"] is True
    assert nf["status"] == "nonfinite_weights" and nf["values"] is None and nf["excluded_reasons"] == [
        "non-finite weights"]
    early = by[g4[0]]
    assert early["step"] < 100 and early["excluded_reasons"] == ["step < 100"]
    assert r1["counts"]["U_nonfinite"] == 1 and r1["counts"]["nonfinite_weights"] == 1
    assert r1["counts"]["L_only_nonfinite"] == 1
    common = [p for p in r1["points"] if "common" in p["kinds"]][0]
    assert common["drawn"] is True and "grid4" not in common["kinds"]
    for p in r1["points"]:
        if p["status"] == "estimated":
            val = [v for v in FE.val_losses(I5.run_dir(fb["world"].root, r1["run_id"]) / "val.jsonl", p["step"])
                   if "extra" not in v["kinds"]]
            assert p["val_loss_raw"] == [v["loss"] for v in val]
    app = run_rec(pts, "run_l1_b131072_p4_s2")
    miss = [p for p in app["points"] if p["status"] == "not_estimated"]
    assert len(miss) == 1 and miss[0]["why"] == "no .sha256.json (not estimated)"
    assert app["counts"]["not_estimated"] == 1


def test_decide_drawn_reasons():
    run = prun([P(150, 1500, kinds=("grid8",)), P(90, 900), P(300, 3000, value=INF), P(400, 4000)])
    FB.decide_drawn(run, 350)
    reasons = {p["step"]: p["excluded_reasons"] for p in run["points"]}
    assert reasons == {150: ["not a point of the sqrt(2) grid, common_step or the last step"], 90: ["step < 100"],
                       300: ["U side is non-finite"], 400: ["after s_d"]}


def test_a_missing_required_estimate_stops_and_warmup_must_be_0(fb, tmp_path, monkeypatch):
    use_target(monkeypatch, fb["world"])
    est = tmp_path / "est"
    shutil.copytree(fb["est"], est)
    victim = sorted((est / "run_l3_b65536_p4_s2").glob("*.sha256.json"))[3]
    victim.unlink()
    code, out, err = main_quiet(["analyze", "--root", str(fb["world"].root), "--estimates", str(est), "--figa",
                                 str(fb["figa"]), "--out", str(tmp_path / "o1"), "--scope", "line3"])
    assert code == 1 and out == "" and "run_l3_b65536_p4_s2 step" in err and "the estimate is missing" in err
    assert not (tmp_path / "o1").exists()
    # an estimate whose file does not match its SHA-256 is missing too
    shutil.rmtree(est)
    shutil.copytree(fb["est"], est)
    js = sorted((est / "run_l3_b65536_p4_s2").glob("step*[0-9].json"))[2]
    js.write_text(js.read_text() + " ")
    with pytest.raises(ValueError, match="is not there with the SHA-256"):
        FB.analyze(fb["world"].root, est, fb["figa"], "line3")
    # warmup_steps other than 0
    w = build_world(tmp_path / "w")
    use_target(monkeypatch, w)
    cfgp = I5.run_dir(w.root, "run_l3_b262144_p4_s2") / "config.json"
    cfg = json.loads(cfgp.read_text())
    cfg["run"]["warmup_steps"] = 5
    write_json(cfgp, cfg)
    with pytest.raises(ValueError, match="warmup_steps is not 0"):
        FB.analyze(w.root, fb["est"], fb["figa"], "line3")


def test_figa_files_are_checked_against_their_manifest(fb, tmp_path):
    figa = tmp_path / "figa"
    shutil.copytree(fb["figa"], figa)
    (figa / "figA_lines.json").write_text((figa / "figA_lines.json").read_text() + " ")
    with pytest.raises(ValueError, match="figA figA_lines.json: SHA-256 is not the manifest's"):
        FB.read_figa(figa)


def test_for_cd_paths_are_all_in_the_outputs(fb):
    assert I5.check_for_cd(fb["out"], FB.FOR_CD_ALL) > 0
    assert I5.check_for_cd(fb["out3"], FB.FOR_CD_LINE3) > 0
    man = load(fb["out"], "manifest.json")
    assert man["FOR_CD"] == json.loads(json.dumps(FB.FOR_CD_ALL)) and man["scope"] == "all"
    assert load(fb["out3"], "manifest.json")["FOR_CD"] == json.loads(json.dumps(FB.FOR_CD_LINE3))
    for x in man["inputs"]:
        base = fb["figa"].parent if x["path"].startswith("figA/") else (
            fb["est"].parent if x["path"].startswith("estimates/") else fb["world"].root)
        p = (fb["figa"] / x["path"][5:]) if x["path"].startswith("figA/") else (
            fb["est"] / x["path"][len("estimates/"):] if x["path"].startswith("estimates/") else base / x["path"])
        assert C.sha256_file(p) == x["sha256"], x["path"]
    for name, sha in man["outputs"].items():
        assert C.sha256_file(fb["out"] / name) == sha


def test_the_screen_has_no_value(fb):
    for scope, screen in fb["screen"].items():
        lines = screen.strip().splitlines()
        assert all(SCREEN.match(x) for x in lines), lines
        assert lines[0].startswith(f"figB ({scope}): complete")
        man = load(fb["out"] if scope == "all" else fb["out3"], "manifest.json")
        assert len(lines) == 1 + len(man["outputs"]) + 1  # the outputs and the manifest itself


def test_windows_and_line1_table_of_the_world(fb):
    win = load(fb["out"], "figB_windows.json")
    l3 = next(x for x in win["lines"] if x["line"] == 3)
    g4 = fb["g4"]
    assert l3["T_a"] == min(s for s in g4 if s >= 100) * 262144
    u = l3["main"]["versions"]["main_A_U"]
    assert u["status"] == "computed" and u["n_excluded_nonfinite"] == 2  # the U side +inf and the weights
    assert u["E_from"]["kind"] == "interpolated" and "grid4" not in next(
        p for p in run_rec(load(fb["out"], "figB_points.json"), l3["run_id"])["points"]
        if p["step"] == u["E_from"]["steps"][1])["kinds"]  # no sqrt(2)-grid checkpoint after E: the last one
    assert win["common"]["status"] == "computed" and win["common"]["same_T_a"] is True
    E1 = min(x["E"] for x in win["lines"])
    assert win["common"]["E_end"] == E1
    tab = load(fb["out"], "figB_line1_singular.json")
    rows = tab["rows"]
    assert rows and {r["run_id"] for r in rows} <= {r["run_id"] for r in load(fb["out"], "figB_points.json")["runs"]
                                                     if r["line"] == 1}
    r0 = rows[0]
    prefix = Path(fb["est"]) / r0["run_id"] / f"step{r0['step']:07d}"
    mats = torch.load(prefix.with_name(prefix.name + ".pt"), map_location="cpu", weights_only=True)
    comps = json.loads(prefix.with_name(prefix.name + ".json").read_text())["composites"]
    for name, m in r0["matrices"].items():
        bl = mats["matrices"][name]["blocks"]
        s = sorted(b["s_min"] for b in bl)
        assert m["s_min_min"] == s[0] and m["s_min_median"] == (s[3] + s[4]) / 2
        assert m["rank_min"] == min(b["rank"] for b in bl) and m["n_below"] == [b["n_below"] for b in bl]
        assert m["n_below_max"] == max(m["n_below"]) and m["rank_below_r"] == comps["rank_below_r"][name]
    assert any(any(m["rank_below_r"] for m in r["matrices"].values()) for r in rows)


def test_the_figures_draw(fb):
    for fig in FB.FIGURES:
        assert (fb["out"] / f"{fig}.png").stat().st_size > 1000
        assert (fb["out"] / f"{fig}.pdf").read_bytes().startswith(b"%PDF")
    cap = (fb["out"] / "figB_captions.md").read_text()
    assert "bound-based" in cap.lower() and "0.5" not in cap.replace("1/2", "")
