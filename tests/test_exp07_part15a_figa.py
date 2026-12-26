"""exp07 part 15a (the request of 2026-12-26, sec. 7.1, item 3): todo5_figa, Figure A's analysis (todo5 図Aの解析 8's
tests 1 to 8 and the request's additions) on made-up records (the part 15a world). Only the part 15a world file is
imported; every number is made up.
"""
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
from test_exp07_part15a_world import (FA, I4, I5, INF, L_STAR, R4, T, build_world, curve,  # noqa: E402
                                      use_target, write_json)

BASE = np.array([65536.0, 131072.0, 262144.0, 524288.0])
FIVE = np.array([65536.0, 131072.0, 262144.0, 524288.0, 1048576.0])
SCREEN = re.compile(r"^(figA: complete, [0-9]+ groups, [0-9]+ runs read|written: [A-Za-z0-9_.]+ sha256 [0-9a-f]{64})$")


def hyper(B, S_min, E_min):
    return np.log(S_min + E_min / B)


@pytest.fixture(scope="module")
def figa(tmp_path_factory):
    """The default world and one run of the tool's command line (the screen kept)."""
    root = tmp_path_factory.mktemp("figa")
    w = build_world(root / "drive")
    with pytest.MonkeyPatch.context() as mp:
        use_target(mp, w)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = FA.main(["--root", str(w.root), "--out", str(root / "out1")])
        assert code == 0
        yield dict(world=w, out=root / "out1", screen=buf.getvalue(), root=root)


def load(out, name):
    return json.loads((Path(out) / name).read_text())


def line_rec(lines_doc, line, k=0):
    ln = next(x for x in lines_doc["lines"] if x["line"] == line)
    return next(t for t in ln["targets"] if t["k"] == k)


def grp(groups_doc, line, batch):
    return next(g for g in groups_doc["groups"] if g["line"] == line and g["batch"] == batch)


# ----------------------------------------------------------------------------- tests 1 and 2: the fit

@pytest.mark.parametrize("B", [BASE, FIVE])
@pytest.mark.parametrize("S_min,B_crit", [(1500.0, 200000.0), (800.0, 40000.0), (3000.0, 900000.0)])
def test_1_a_hyperbola_gives_back_S_min_and_E_min(B, S_min, B_crit):
    E_min = S_min * B_crit
    rec, _ = FA.fit_record("main", list(B), list(hyper(B, S_min, E_min)), list(range(len(B))), None, None, 1, None)
    assert rec["status"] == "fitted" and rec["solved_by"] == "interior"
    assert abs(rec["S_min"] - S_min) / S_min <= 1e-6 and abs(rec["E_min"] - E_min) / E_min <= 1e-6
    assert abs(rec["B_crit"] - B_crit) / B_crit <= 1e-6
    assert max(abs(r["residual"]) for r in rec["residuals"]) < 1e-9 and rec["Q"] < 1e-15


def test_2_the_limits_are_chosen():
    const = np.full(4, math.log(2000.0))
    f = FA.fit_many(const[None, :], BASE)
    assert (int(f["how"][0]), float(f["Bc"][0])) == (1, 0.0) and math.isclose(math.exp(f["logS"][0]), 2000.0)
    assert f["logE"][0] == -INF
    slope = math.log(4e8) - np.log(BASE)  # S = 4e8 / B: slope -1
    f = FA.fit_many(slope[None, :], BASE)
    assert (int(f["how"][0]), float(f["Bc"][0])) == (2, INF) and math.isclose(math.exp(f["logE"][0]), 4e8)
    assert f["logS"][0] == -INF
    # the true minimum outside the grid: the interior minimum at a grid end becomes that side's limit
    lo = hyper(BASE, 2000.0, 2000.0 * 1e-8 * BASE.min())
    f = FA.fit_many(lo[None, :], BASE)
    assert bool(f["edge"][0]) and int(f["how"][0]) == 1 and f["Bc"][0] == 0.0
    hi = hyper(BASE, 2000.0, 2000.0 * 1e8 * BASE.max())
    f = FA.fit_many(hi[None, :], BASE)
    assert bool(f["edge"][0]) and int(f["how"][0]) == 2 and f["Bc"][0] == INF
    # the record's form of a limit, and the residuals of the limit's own formula
    rec, _ = FA.fit_record("main", list(BASE), list(slope), [0, 1, 2, 3], None, None, 1, None)
    assert rec["solved_by"] == "limit S_min = 0 (B_crit = +inf)" and rec["S_min"] == 0.0 and rec["B_crit"] == INF
    assert max(abs(r["residual"]) for r in rec["residuals"]) < 1e-12
    rec, _ = FA.fit_record("main", list(BASE), list(const), [0, 1, 2, 3], None, None, 1, None)
    assert rec["solved_by"] == "limit E_min = 0 (B_crit = 0)" and rec["E_min"] == 0.0 and rec["B_crit"] == 0.0


def test_2_rows_are_independent_of_each_other():
    rng = np.random.default_rng(1)
    Y = hyper(FIVE, 1500.0, 3e8)[None, :] + rng.normal(0, 0.05, size=(600, 5))
    f = FA.fit_many(Y, FIVE)
    for i in (0, 249, 250, 599):  # across the chunks of 250
        g = FA.fit_many(Y[i:i + 1], FIVE)
        assert g["Bc"][0] == f["Bc"][i] and g["logS"][0] == f["logS"][i] and g["how"][0] == f["how"][i]


# ----------------------------------------------------------------------------- test 3: the marker under a hyperbola

def test_3_the_marker_is_B_crit_under_the_hyperbola():
    for k in range(4):  # B_crit at the k-th position sqrt(2) B_k: r = 1/sqrt(2) there
        Bc = math.sqrt(FIVE[k] * FIVE[k + 1])
        y = list(hyper(FIVE, 1000.0, 1000.0 * Bc))
        m = FA.line_marker(list(FIVE), y)["point"]
        assert m["kind"] in ("value", "le_min") and abs(m["value"] - Bc) / Bc < 1e-9, (k, m)
        assert m["multiple"] is False
    pos = [math.sqrt(FIVE[i] * FIVE[i + 1]) for i in range(4)]
    for Bc in (1.2e5, 2.5e5, 6e5):  # between positions: in the same pair, within the interpolation's reach
        m = FA.line_marker(list(FIVE), list(hyper(FIVE, 1000.0, 1000.0 * Bc)))["point"]
        j = next(i for i in range(4) if pos[i] >= Bc)
        assert m["kind"] == "value" and pos[j - 1] <= m["value"] <= pos[j] and abs(m["value"] - Bc) / Bc < 0.05


# ----------------------------------------------------------------------------- test 4: interval ends and statements

def test_4_the_ranks_and_the_four_statements():
    v = np.random.default_rng(3).permutation(np.arange(1, 10001, dtype=np.float64))
    assert FA.ends(v) == (250.0, 9751.0)
    w = np.concatenate([np.zeros(250), np.full(249, INF), np.arange(1, 9502, dtype=np.float64)])
    lo, hi = FA.ends(w)
    assert lo == 0.0 and hi == 9501.0  # 9,751st: 250 zeros, then 1..9501
    w2 = np.concatenate([np.zeros(249), np.full(250, INF), np.arange(1, 9502, dtype=np.float64)])
    assert FA.ends(w2) == (1.0, INF)
    st = FA.statement(0.0, INF, 1e5, 65536, 524288)
    assert st["kind"] == "undetermined" and st["text"] == "決まらない（区間が[0,∞]）"
    st = FA.statement(3e4, INF, 1e5, 65536, 524288)
    assert (st["kind"], st["bound"], st["text"]) == ("at_least", 3e4, "B_crit は下端以上")
    st = FA.statement(0.0, 7e5, 1e5, 65536, 524288)
    assert (st["kind"], st["bound"], st["text"]) == ("at_most", 7e5, "B_crit は上端以下")
    st = FA.statement(5e4, 7e5, 1e5, 65536, 524288)
    assert (st["kind"], st["outside_measured_range"], st["text"]) == ("interval", False, "区間を報告する")
    for point, out in ((32768.0, False), (32767.0, True), (1048576.0, False), (1048577.0, True)):
        st = FA.statement(1.0, 2e7, point, 65536, 524288)
        assert st["outside_measured_range"] is out and st["text"].endswith("（測った範囲の外）") is out


# ----------------------------------------------------------------------------- test 5: ratios

def test_5_ratio_conventions():
    assert FA.ratio_conv(0.0, 0.0) == (0.0, INF, None) and FA.ratio_conv(INF, INF) == (0.0, INF, None)
    assert FA.ratio_conv(INF, 5.0) == (INF, INF, INF) and FA.ratio_conv(5.0, 0.0) == (INF, INF, INF)
    assert FA.ratio_conv(5.0, INF) == (0.0, 0.0, 0.0) and FA.ratio_conv(0.0, 5.0) == (0.0, 0.0, 0.0)
    assert FA.ratio_conv(6.0, 3.0) == (2.0, 2.0, 2.0)


def fitted(Bc):
    return dict(status="fitted", B_crit=Bc)


def test_5_ratio_statements_never_say_no_difference():
    n = I5.N_RESAMPLE
    big, small = dict(B_crit=np.full(n, 4e5)), dict(B_crit=np.full(n, 1e5))
    r = FA.ratio_record("a/b", fitted(4e5), fitted(1e5), big, small)
    assert r["statement"]["kind"] == "a_larger" and r["point"] == 4.0 and r["interval"]["lo"] == 4.0
    r = FA.ratio_record("a/b", fitted(1e5), fitted(4e5), small, big)
    assert r["statement"]["kind"] == "b_larger" and r["statement"]["form"] == "区間"
    mixed = dict(B_crit=np.concatenate([np.full(n // 2, 5e4), np.full(n // 2, 2e5)]))
    r = FA.ratio_record("a/b", fitted(1e5), fitted(1e5), mixed, small)
    assert r["statement"]["kind"] == "indistinguishable" and r["statement"]["text"] == "区別できない"
    # 0/0 counted 0 for the lower end and +inf for the upper end
    zeros = dict(B_crit=np.zeros(n))
    r = FA.ratio_record("a/b", fitted(0.0), fitted(0.0), zeros, zeros)
    assert r["point"] is None and r["point_status"].startswith("undetermined")
    assert (r["interval"]["lo"], r["interval"]["hi"], r["statement"]["form"]) == (0.0, INF, "[0,∞]")
    infs = dict(B_crit=np.full(n, INF))
    r = FA.ratio_record("a/b", fitted(INF), fitted(3.0), infs, small)
    assert r["point"] == INF and r["statement"]["form"] == "下端以上" and r["statement"]["kind"] == "a_larger"
    r = FA.ratio_record("a/b", fitted(2.0), fitted(INF), small, infs)
    assert r["point"] == 0.0 and r["statement"]["form"] == "上端以下" and r["statement"]["kind"] == "b_larger"
    r = FA.ratio_record("a/b", dict(status="undetermined"), fitted(1.0), None, small)
    assert r["statement"]["kind"] == "undetermined" and r["interval"] is None
    r = FA.ratio_record("a/b", fitted(2.0), fitted(1.0), None, None)
    assert r["point"] == 2.0 and r["interval"]["status"] == "undetermined"
    texts = [FA.ratio_record("x", fitted(a), fitted(b), dict(B_crit=np.full(n, a)), dict(B_crit=np.full(n, b)))
             ["statement"]["text"] for a, b in ((1.0, 1.0), (2.0, 1.0), (1.0, 2.0))]
    assert texts[0] == "区別できない" and not any("差がない" in t for t in texts)


# ----------------------------------------------------------------------------- test 6: the groups' marks and sub-fits

def test_6_marks_of_the_world(figa):
    g = load(figa["out"], "figA_groups.json")
    s2m = grp(g, 1, I4.ADD_LOW)["main"]
    assert s2m["marks"]["S2_missing"] is True and s2m["E2"] is None and s2m["Sbar"] is None and s2m["d"] is None
    assert s2m["E2_reason"] == "seed 2 did not reach the target (status complete, stop_reason max_steps)"
    assert s2m["S2"] == {"infinite": True} and s2m["S1"] > 0
    div = grp(g, 2, 262144)["main"]["marks"]["after_target_nonfinite"]
    assert div == {"seed1": False, "seed2": True}
    l3 = grp(g, 3, 262144)["main"]
    assert l3["E2"] == l3["S2"] * 262144 and l3["E2_reason"] is None
    assert l3["E1"] == l3["S1"] * 262144 and l3["Sbar"] == math.sqrt(l3["S1"] * l3["S2"])
    assert l3["d"] == math.log(l3["S1"]) - math.log(l3["S2"])
    for key, marked in (((3, 524288), True), ((3, 1048576), True), ((2, 524288), True), ((3, 262144), False)):
        e = grp(g, *key)["main"]["marks"]["ewa"]
        assert e["marked"] is marked, key
    top = grp(g, 1, 524288)["main"]["marks"]["ewa"]
    assert top["candidate_tau"] is None and top["why"].startswith("上の候補なし（上端）")
    raw = grp(g, 1, 262144)["main"]["marks"]["ewa"]
    assert raw["candidate_tau"] == 0.9 and raw["candidate_versions"] == ["ewa0.9:keep"] and raw["marked"] is False
    edge = grp(g, 2, 65536)["main"]["marks"]["lr_edge"]
    assert edge["at_end"] is True and edge["which"] == "min" and edge["state_marks"] == []
    assert grp(g, 2, 131072)["main"]["marks"]["lr_edge"]["at_end"] is False
    for gg in g["groups"]:
        assert [t["k"] for t in gg["sub_targets"]] == [1, 2, 3]
        assert gg["sub_targets"][2]["target"] == L_STAR + 0.1
    lines = load(figa["out"], "figA_lines.json")
    t3 = line_rec(lines, 3)
    assert set(t3["fits"]) == {"main", "four", "ewa_excl"} and t3["ewa_marked_batches"] == [524288, 1048576]
    assert t3["fits"]["main"]["n_points"] == 5 and t3["fits"]["four"]["batches"] == list(BASE.astype(int))
    assert t3["fits"]["ewa_excl"]["batches"] == [65536, 131072, 262144]
    t1 = line_rec(lines, 1)
    assert t1["excluded_from_fit"] == [dict(batch=I4.ADD_LOW, why="S_2 is missing")]
    assert set(t1["fits"]) == {"main", "four"} and t1["fits"]["main"]["batches"] == list(BASE.astype(int))
    t2 = line_rec(lines, 2)
    assert set(t2["fits"]) == {"main", "ewa_excl"} and t2["added_batches"] == []
    ratios = load(figa["out"], "figA_ratios.json")["targets"][0]
    kinds = sorted((tuple(s["pair"]), s["kind"]) for s in ratios["sub_ratios"])
    assert kinds == [((2, 1), "ewa_excl"), ((2, 1), "four_point"), ((3, 1), "ewa_excl"), ((3, 1), "four_point"),
                     ((3, 2), "ewa_excl"), ((3, 2), "four_point")]
    assert all(r["note"] == "EWAの上端の印の組を含む" for r in ratios["ratios"])


def test_6_the_ewa_mark_at_5_percent_and_its_other_cases():
    cfg = dict(ewa_taus=[0.05, 0.5], ewa_radius=["keep", "shrink"], warmup_steps=10)
    m = FA.ewa_mark(cfg, "ewa0.5:keep", 11.0)  # the selected tau is the largest one
    assert m["candidate_tau"] is None and m["marked"] is False
    m = FA.ewa_mark(cfg, "ewa0.05:shrink", 11.0)  # 0.5^(11 - 10) = 0.5
    assert m["candidate_tau"] == 0.5 and m["candidate_versions"] == ["ewa0.5:shrink"] and m["marked"] is True
    cfg2 = dict(ewa_taus=[0.01, 0.05], ewa_radius=["keep"], warmup_steps=10)
    m = FA.ewa_mark(cfg2, "ewa0.01:keep", 11.0)  # exactly 5%: marked
    assert m["weight"] == 0.05 and m["marked"] is True
    m = FA.ewa_mark(cfg2, "ewa0.01:keep", 11.0001)
    assert m["weight"] < 0.05 and m["marked"] is False and m["why"] == "below 5%"
    m = FA.ewa_mark(cfg2, "ewa0.01:keep", 3.0)  # S_1 < W: the initial weights are all of the copy
    assert m["weight"] == 1.0 and m["marked"] is True
    m = FA.ewa_mark(cfg2, "raw", 1.0)  # raw: the smallest tau is the next one
    assert m["candidate_tau"] == 0.01 and m["candidate_versions"] == ["ewa0.01:keep"] and m["weight"] == 1.0
    m = FA.ewa_mark(cfg2, "raw", INF)
    assert m["weight"] is None and m["marked"] is False


def test_6_fewer_than_3_points_and_the_unreached_group(tmp_path, monkeypatch):
    rec, arr = FA.fit_record("main", [65536, 131072], [8.0, 7.5], [0, 1], None, 0.1, 1, 0.07)
    assert rec["status"] == "undetermined" and rec["why"].startswith("fewer than 3 points") and arr is None
    w = build_world(tmp_path / "w", added_specs={(1, I4.ADD_LOW): dict(S1=INF, S2=INF, state="unreached")})
    use_target(monkeypatch, w)
    groups = I5.read_groups(w.root)
    runs = FA.Runs(w.root, L_STAR)
    FA.reread(groups, runs, L_STAR)
    grecs = [FA.group_record(g, runs, L_STAR) for g in groups]
    u = next(r for r in grecs if (r["line"], r["batch"]) == (1, I4.ADD_LOW))
    assert u["main"]["marks"]["unreached"] is True and u["run_id_seed1"] is None and u["main"]["S1"] is None
    assert u["main"]["marks"]["coarseness"]["why"] == "the group is unreached"
    sig = FA.sigmas(grecs, 0)
    lines, ratios, arrays = FA.target_analysis(grecs, L_STAR, 0, sig)
    l1 = next(x for x in lines if x["line"] == 1)
    assert l1["excluded_from_fit"] == [dict(batch=I4.ADD_LOW, why="unreached")]
    assert l1["rng"]["columns"] == [I4.ADD_LOW] + list(BASE.astype(int))  # the unreached group keeps its column
    assert l1["fits"]["main"]["rng"]["columns"] == [1, 2, 3, 4]
    assert I5.appendix_runs(groups)["skipped"] == [dict(line=1, batch=I4.ADD_LOW, group_id=I4.group_id(1, I4.ADD_LOW),
                                                        reason="the group is unreached")]
    FA.copied(w.root, grecs)  # rule 13's re-check is unaffected by the added group


# ----------------------------------------------------------------------------- test 7: the re-read and its stops

def fresh(tmp_path, monkeypatch, **kw):
    w = build_world(tmp_path / "w", **kw)
    use_target(monkeypatch, w)
    return w


def edit_state(w, line, batch, fn):
    p = w.todo4 / "groups" / I4.group_id(line, batch) / "state.json"
    st = json.loads(p.read_text())
    fn(st["result"])
    write_json(p, st)


def reread(w):
    groups = I5.read_groups(w.root)
    FA.reread(groups, FA.Runs(w.root, L_STAR), L_STAR)


def test_7_the_reread_stops_on_a_difference(tmp_path, monkeypatch):
    w = fresh(tmp_path, monkeypatch)
    reread(w)

    def nudge(rel):
        def f(res):
            res["points"][1]["S"] *= (1 + rel)
            res["selected"]["S"] = res["points"][1]["S"]
        return f
    edit_state(w, 3, 131072, nudge(5e-13))
    reread(w)  # within 1e-12
    edit_state(w, 3, 131072, nudge(2e-12))
    with pytest.raises(ValueError, match=r"point run_l3_b131072_p4_s1: re-read S differs from the record by more"):
        reread(w)


@pytest.mark.parametrize("case", ["inf_vs_finite", "finite_vs_inf", "version", "seed2_S", "seed2_version",
                                  "selected_S", "selected_run", "atn"])
def test_7_the_reread_stops(tmp_path, monkeypatch, case):
    w = fresh(tmp_path, monkeypatch)

    def f(res):
        if case == "inf_vs_finite":
            res["points"][0]["S"] = None
        elif case == "finite_vs_inf":
            res["seed2"]["S"] = 1234.5  # line 1's 32,768: seed 2 never reaches the target
        elif case == "version":
            res["points"][0]["version"] = "ewa0.9:keep"
        elif case == "seed2_S":
            res["seed2"]["S"] += 1.0
        elif case == "seed2_version":
            res["seed2"]["version"] = "ewa0.999:keep"
        elif case == "selected_S":
            res["selected"]["S"] += 1.0
        elif case == "selected_run":
            res["selected"]["run_id"] = "another"
        else:
            res["seed2"]["after_target_nonfinite"] = True
    key = (1, I4.ADD_LOW) if case == "finite_vs_inf" else (2, 131072)
    edit_state(w, *key, f)
    want = {"inf_vs_finite": "finite in one and \\+inf in the other", "finite_vs_inf": "finite in one",
            "version": "re-read version is not", "seed2_S": "seed2 .*re-read S differs",
            "seed2_version": "result.seed2's version", "selected_S": "selected .*re-read S differs",
            "selected_run": "version or run_id is not its point's row's", "atn": "after_target_nonfinite"}[case]
    with pytest.raises(ValueError, match=want) as e:
        reread(w)
    assert not re.search(r"\d\.\d", str(e.value).replace("0.95", ""))  # names and keys only


def test_7_target_json_and_rule_13_stop(tmp_path, monkeypatch):
    w = fresh(tmp_path, monkeypatch)
    target = w.root / "todo3" / "decisions" / "target.json"
    write_json(target, dict(value=dict(L_star=L_STAR + 0.01)))
    with pytest.raises(ValueError, match="SHA-256 is not todo4_items.INPUT_FILES"):
        FA.read_target(w.root)
    monkeypatch.setattr(I5, "TARGET_FILE", dict(path=w.target["path"], sha256=I5.C.sha256_file(target)))
    L, _, _ = FA.read_target(w.root)
    groups = I5.read_groups(w.root)
    with pytest.raises(ValueError, match="config.json's target_loss is not target.json's L_star"):
        FA.reread(groups, FA.Runs(w.root, L), L)
    target.unlink()
    with pytest.raises(ValueError, match="target.json is not there"):
        FA.read_target(w.root)
    w2 = fresh(tmp_path / "b", monkeypatch)
    p = w2.todo4 / "decisions" / "rule13_l2.json"
    doc = json.loads(p.read_text())
    doc["value"]["low"]["add"] = not doc["value"]["low"]["add"]  # added kept, so read_groups still agrees
    write_json(p, doc)
    groups = I5.read_groups(w2.root)
    runs = FA.Runs(w2.root, L_STAR)
    grecs = [FA.group_record(g, runs, L_STAR) for g in groups]
    with pytest.raises(ValueError, match="rule13_l2.json: rule 13 from the re-read S is not the file's"):
        FA.copied(w2.root, grecs)
    (w2.todo4 / "decisions" / "aux_rule.json").unlink()
    with pytest.raises(ValueError, match="aux_rule.json is not there"):
        FA.copied(w2.root, grecs)


def test_7_main_reports_a_stop_without_values(tmp_path, monkeypatch, capsys):
    w = fresh(tmp_path, monkeypatch)
    edit_state(w, 3, 131072, lambda res: res["points"][1].update(S=res["points"][1]["S"] * 1.001))
    assert FA.main(["--root", str(w.root), "--out", str(tmp_path / "out")]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.startswith("ERROR: ValueError: point run_l3_b131072_p4_s1: re-read S")
    assert not (tmp_path / "out").exists()
    (tmp_path / "exists").mkdir()
    assert FA.main(["--root", str(w.root), "--out", str(tmp_path / "exists")]) == 1
    assert "must be new" in capsys.readouterr().err


# ----------------------------------------------------------------------------- test 8 and the outputs

def test_8_two_runs_give_the_same_bytes(figa, monkeypatch, capsys):
    use_target(monkeypatch, figa["world"])
    out2 = figa["root"] / "out2"
    assert FA.main(["--root", str(figa["world"].root), "--out", str(out2)]) == 0
    names = sorted(p.name for p in figa["out"].iterdir())
    assert names == sorted(FA.OUTPUTS) and sorted(p.name for p in out2.iterdir()) == names
    for name in names:  # the manifest names the root, not the output folder, so it is the same too
        assert (figa["out"] / name).read_bytes() == (out2 / name).read_bytes(), name
    assert capsys.readouterr().out == figa["screen"]


def test_the_screen_has_no_value(figa):
    lines = figa["screen"].strip().splitlines()
    assert all(SCREEN.match(x) for x in lines), lines
    assert len(lines) == 1 + len(FA.OUTPUTS)
    man = load(figa["out"], "manifest.json")
    for name, sha in man["outputs"].items():
        assert f"written: {name} sha256 {sha}" in lines


def test_for_cd_paths_are_all_in_the_outputs(figa):
    man = load(figa["out"], "manifest.json")
    assert man["FOR_CD"] == json.loads(json.dumps(FA.FOR_CD))
    assert I5.check_for_cd(figa["out"], FA.FOR_CD) > 0
    for entries in FA.FOR_CD.values():
        for name, path in entries:
            assert I5.cd_lookup(load(figa["out"], name), path), (name, path)
    e2 = I5.cd_lookup(load(figa["out"], "figA_groups.json"), "groups/[line=3,batch=262144]/main/E2")
    assert len(e2) == 1 and e2[0] > 0


def test_the_manifest_records_the_code_and_the_inputs(figa):
    man = load(figa["out"], "manifest.json")
    assert man["tool"]["todo5_figa_sha256"] == I5.C.sha256_file(FA.HERE / "todo5_figa.py")
    paths = {x["path"] for x in man["inputs"]}
    assert "todo3/decisions/target.json" in paths and "todo4/decisions/rule13_l3.json" in paths
    assert f"todo4/groups/{I4.group_id(3, 262144)}/state.json" in paths
    assert "todo4/run_l3_b262144_p4_s2/val.jsonl" in paths
    for x in man["inputs"]:
        assert x["sha256"] == I5.C.sha256_file(figa["world"].root / x["path"])
    for name, sha in man["outputs"].items():
        assert I5.C.sha256_file(figa["out"] / name) == sha


def test_the_sigma_and_the_resampling_seeds_and_columns(figa):
    g = load(figa["out"], "figA_groups.json")
    lines = load(figa["out"], "figA_lines.json")
    npz = np.load(figa["out"] / "figA_resamples.npz")
    for k in FA.TARGETS:
        sig = lines["sigma"][k]
        ds = [(gg["line"], gg["batch"], (gg["main"] if k == 0 else gg["sub_targets"][k - 1])["d"]) for gg in g["groups"]]
        ds = [x for x in ds if x[2] is not None]
        assert sig["main"]["m"] == len(ds) and sig["main"]["sigma2"] == sum(d * d for _, _, d in ds) / (2 * len(ds))
        sd = math.sqrt(sig["main"]["sigma2"] / 2)
        for line in (1, 2, 3):
            t = line_rec(lines, line, k)
            batches = sorted(gg["batch"] for gg in g["groups"] if gg["line"] == line)
            seed = 7000 + line if k == 0 else 7000 + 10 * k + line
            assert t["rng"] == dict(seed=seed, sd=sd, columns=batches)
            assert int(npz[f"t{k}_l{line}_seed"]) == seed
            noise = np.random.default_rng(seed).normal(0.0, sd, size=(I5.N_RESAMPLE, len(batches)))
            gl = sorted((gg for gg in g["groups"] if gg["line"] == line), key=lambda x: x["batch"])
            tv = [gg["main"] if k == 0 else gg["sub_targets"][k - 1] for gg in gl]
            use = [i for i, x in enumerate(tv) if x["Sbar"] is not None]
            y = np.array([math.log(tv[i]["Sbar"]) for i in use])
            fr = FA.fit_many(y[None, :] + noise[:, use], np.array([batches[i] for i in use], float))
            assert np.array_equal(npz[f"t{k}_l{line}_main_B_crit"], fr["Bc"])
            assert np.array_equal(npz[f"t{k}_l{line}_main_S_min"], np.exp(fr["logS"]))
            f = t["fits"]["main"]
            lo, hi = FA.ends(fr["Bc"])
            assert (f["interval"]["lo"], f["interval"]["hi"]) == (lo, hi)
            assert f["marks"]["threshold"] == 3 * sig["main"]["sigma"] / math.sqrt(2)


def test_the_seed_2_refit(figa):
    g = load(figa["out"], "figA_groups.json")
    s2 = load(figa["out"], "figA_seed2_refit.json")
    npz = np.load(figa["out"] / "figA_seed2_refit.npz")
    sigma = load(figa["out"], "figA_lines.json")["sigma"][0]["main"]["sigma"]
    assert s2["sd"] == sigma
    for ln in s2["lines"]:
        line = ln["line"]
        gl = sorted((gg for gg in g["groups"] if gg["line"] == line), key=lambda x: x["batch"])
        batches = [gg["batch"] for gg in gl]
        assert int(npz[f"l{line}_seed"]) == 7100 + line and ln["fits"]["main"]["rng"]["seed"] == 7100 + line
        noise = np.random.default_rng(7100 + line).normal(0.0, sigma, size=(I5.N_RESAMPLE, len(gl)))
        use = [i for i, gg in enumerate(gl) if isinstance(gg["main"]["S2"], float)]
        y = np.array([math.log(gl[i]["main"]["S2"]) for i in use])
        fr = FA.fit_many(y[None, :] + noise[:, use], np.array([batches[i] for i in use], float))
        assert np.array_equal(npz[f"l{line}_main_S_min"], np.exp(fr["logS"]))
        assert np.array_equal(npz[f"l{line}_main_E_min"], np.exp(fr["logE"]))
        f = FA.fit_many(y[None, :], np.array([batches[i] for i in use], float))
        assert ln["fits"]["main"]["B_crit"] == float(f["Bc"][0])
        assert ("four" in ln["fits"]) == any(b not in I4.BASE_BATCHES for b in batches)


def test_the_copied_decisions_and_the_table(figa):
    cop = load(figa["out"], "figA_copied.json")
    assert set(FA.COPIED) <= set(cop) and cop["aux_rule_l3_b1048576"]["value"] == dict(worked=False)
    assert cop["stopping_check_same"][0] == dict(group_id=I4.group_id(3, 524288), same=True)
    assert [c["added"] for c in cop["rule13_recheck"]] == [[I4.ADD_LOW], [], [I4.ADD_HIGH]]
    table = (figa["out"] / "figA_table.csv").read_text().splitlines()
    assert table[0] == "section,line,batch,pair,field,value"
    assert "group,1,32768,,marks,S2_missing" in table
    assert sum(1 for x in table if x.startswith("ratio,")) == 9


# ----------------------------------------------------------------------------- the marker's cases

P5 = [1.0, 2.0, 4.0, 8.0, 16.0]


def test_the_marker_cases():
    a, b = 0.9, 0.6  # above and below 1/sqrt(2)
    m = FA.marker(P5, [a] * 5)
    assert (m["kind"], m["value"], m["multiple"]) == ("le_min", 1.0, False)
    m = FA.marker(P5, [b] * 5)
    assert (m["kind"], m["value"], m["multiple"]) == ("ge_max", 16.0, False)
    m = FA.marker(P5, [b, b, a, a, a])
    assert m["kind"] == "value" and 2.0 < m["value"] < 4.0 and m["multiple"] is False and len(m["crossings"]) == 1
    m = FA.marker(P5, [b, a, b, a, a])  # crosses three times: the first crossing, marked
    assert m["kind"] == "value" and 1.0 < m["value"] < 2.0 and m["multiple"] is True and len(m["crossings"]) == 3
    m = FA.marker(P5, [a, a, b, b, b])  # downward only: at most the smallest position, marked
    assert (m["kind"], m["value"], m["multiple"]) == ("le_min", 1.0, True) and len(m["crossings"]) == 1
    m = FA.marker(P5, [b, None, a, a, a])  # unknown before the first r >= 1/sqrt(2)
    assert m["kind"] == "undetermined" and m["value"] is None and m["why"] == "決まらない（欠けた組のため）"
    m = FA.marker(P5, [b, b, None, b, b])  # no r >= 1/sqrt(2) and an unknown somewhere
    assert m["kind"] == "undetermined"
    m = FA.marker(P5, [b, a, None, a, a])  # unknown only after the crossing
    assert m["kind"] == "value" and m["multiple"] is False
    m = FA.marker(P5, [a, None, b, a, a])
    assert m["kind"] == "le_min" and m["multiple"] is True
    # g = 0 at a position: the interpolation gives the position
    t = FA.THRESH
    m = FA.marker(P5, [b, t, a, a, a])
    assert m["kind"] == "value" and m["value"] == pytest.approx(2.0, rel=1e-12)
    # the r < 0.5 marks are separate
    rec = FA.line_marker([1, 2, 4], [math.log(10.0), math.log(4.0), math.log(3.5)])
    assert rec["out_of_formula"] == [True, False] and rec["r"][0] == pytest.approx(0.4)


def test_the_marker_interval_counting():
    def mk(kind, value=None):
        return dict(kind=kind, value=value)
    n = I5.N_RESAMPLE
    res = [mk("le_min", 1.0)] * 250 + [mk("value", 3.0)] * (n - 250)
    iv = FA.marker_ends(res, P5)
    assert iv["lo"] == dict(kind="le_min", value=1.0) and iv["hi"] == dict(kind="value", value=3.0)
    assert iv["statement"]["kind"] == "at_most" and iv["statement"]["text"] == "目印は上端以下"
    res = [mk("undetermined")] * 249 + [mk("value", 3.0)] * (n - 249)
    iv = FA.marker_ends(res, P5)
    assert iv["lo"] == dict(kind="value", value=3.0) and iv["statement"]["kind"] == "interval"
    res = [mk("undetermined")] * 250 + [mk("value", 2.0)] * (n - 500) + [mk("undetermined")] * 250
    iv = FA.marker_ends(res, P5)
    assert iv["lo"]["kind"] == "undetermined" and iv["hi"]["kind"] == "undetermined"
    assert iv["statement"]["text"] == "決まらない（区間が[0,∞]）"
    res = [mk("value", 2.0)] * (n - 250) + [mk("ge_max", 16.0)] * 250
    iv = FA.marker_ends(res, P5)
    assert iv["hi"] == dict(kind="ge_max", value=16.0) and iv["statement"]["text"] == "目印は下端以上"
    vals = [mk("value", float(v)) for v in np.random.default_rng(0).permutation(np.arange(1, n + 1))]
    iv = FA.marker_ends(vals, P5)
    assert (iv["lo"]["value"], iv["hi"]["value"]) == (250.0, 9751.0)


# ----------------------------------------------------------------------------- coarseness and the grid read

def pts3(lrs, Ss, sel=4):
    return [dict(point=p, lr_ref=lr, run_id=f"r{p}", S=s) for p, lr, s in zip((sel - 1, sel, sel + 1), lrs, Ss)]


def test_coarseness_and_its_none_reasons():
    lrs = [0.01, 0.01 * math.sqrt(2), 0.02]
    pts = pts3(lrs, [1200.0, 1000.0, 1100.0])
    c = FA.coarseness(pts, 4, lambda p: p["S"])
    x, y = [math.log(v) for v in lrs], [math.log(v) for v in (1200.0, 1000.0, 1100.0)]
    A = np.polyfit(x, y, 2)
    assert c["value"] == pytest.approx(y[1] - np.polyval(A, -A[1] / (2 * A[0])), rel=1e-9) and c["value"] > 0
    c = FA.coarseness(pts[:2], 4, lambda p: p["S"])
    assert c["value"] is None and c["why"].startswith("a neighbour was not run")
    c = FA.coarseness(pts3(lrs, [INF, 1000.0, 1100.0]), 4, lambda p: p["S"])
    assert c["value"] is None and c["why"].startswith("a neighbour (or the point) did not reach")
    c = FA.coarseness(pts3(lrs, [800.0, 1000.0, 1100.0]), 4, lambda p: p["S"])  # concave in ln LR
    assert c["value"] is None and c["why"] == "the quadratic coefficient is not positive"


def vrow(step, loss, kinds=("fine",)):
    return dict(step=step, kinds=list(kinds), versions={"raw": dict(loss=loss), "ewa0.9:keep": None})


def test_the_grid_read():
    rows = [vrow(0, 5.0, ("initial", "fine")), vrow(10, 4.0), vrow(20, 3.0), vrow(15, 0.1, ("extra",))]
    g = FA.grid_read(rows, 3.5, "raw")
    assert g["grid"] == "細かい" and g["steps"] == [10, 20]
    rows = [vrow(0, 5.0), vrow(10, 4.0, ("coarse",)), vrow(20, 3.0)]
    g = FA.grid_read(rows, 3.5, "raw")
    assert g["grid"] == "粗い" and g["why"] == "a point is not fine"
    g = FA.grid_read([vrow(0, 3.0), vrow(10, 2.0)], 3.5, "raw")
    assert g["grid"] == "前の点なし" and g["steps"] == [0]
    assert FA.grid_read([vrow(0, 5.0)], 3.5, "raw")["grid"] is None
    assert FA.grid_read(rows, 3.5, "ewa0.9:keep")["grid"] is None  # null values (before W) are left out
    assert T.crossing_steps(rows, 3.5, ["raw"])["raw"] == 15.0


def test_the_world_curve_is_linear():
    assert curve(100.0, 100.0) == L_STAR and curve(INF, 5) > L_STAR


def test_rule13_recheck_reads_sbar_through_rule13(figa):
    g = load(figa["out"], "figA_groups.json")
    S = {gg["batch"]: (gg["main"]["S1"], gg["main"]["S2"]) for gg in g["groups"]
         if gg["line"] == 3 and gg["batch"] in I4.BASE_BATCHES}
    assert R4.rule13(S)["added"] == [I4.ADD_HIGH]


def test_the_figure_draws_from_made_up_data(figa, tmp_path):
    lines = load(figa["out"], "figA_lines.json")
    g = load(figa["out"], "figA_groups.json")

    def back(x):  # the files' +inf forms back to floats, as analyze hands them to draw
        if isinstance(x, dict):
            if x.get("infinite"):
                return INF
            return {k: back(v) for k, v in x.items()}
        if isinstance(x, list):
            return [back(v) for v in x]
        return x
    lines_out = [t for ln in back(lines)["lines"] for t in ln["targets"]]
    FA.draw(back(g)["groups"], lines_out, tmp_path / "a.png", tmp_path / "a.pdf")
    assert (tmp_path / "a.png").stat().st_size > 1000 and (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
