"""exp07 part 3 (the request of 2026-12-22, sec. 5): part 3a's records of train_exp07.py and the group planner
exp07_group.py (tests 1 to 7). CPU only, no GPU, no network, compile off.

The planner's tests (1 to 5) run it on records written by hand: each decided run gets a run folder on the "mirror"
with config.json, end.json and val.jsonl whose crossing gives the S the test wants (a row per version, the target
crossed half-way between two steps, so S is exact). Tests 6 and 7 train #37's model at seq_len 64 and are marked SLOW
(skipped with EXP07_QUICK=1). The modules are loaded by their paths under names used nowhere else in the repo.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: earlier tests in the same process leave TF32, CUBLAS_WORKSPACE_CONFIG and deterministic
# algorithms on; full float32 and those off for this module and each test, and the state found put back after
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
CPU = torch.device("cpu")


def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("exp07_group", "exp07_part3_group")
T, C = G.T, G.C  # the train_exp07 and exp07_common that the planner uses
INF = math.inf
B = 524288
CAP = 800_000_000
CAP_STEPS = CAP // B  # 1525
TARGET = 3.5
VERSIONS = ["raw", "ewa0.9:restore", "ewa0.99:restore"]
TEMPLATE = dict(aux_mult=1.0, warmup_steps=0, data_dir="/content/track3data/fineweb10B",
                reserved_files="/content/track3data/reserved_files.json", ewa_taus=[0.9, 0.99], ewa_radius=["restore"],
                val_subset_m=8, val_microbatch_seqs=64, val_grid="grid", target_loss=TARGET, fine_margin=0.1)
FORMAT = "figa-{polar}_mu{mu4}_lr{lr}_b{batch}_s{seed}_{gpu}_x{aux}_a{attempt}"
LR = [0.018 * 2 ** ((k - 3.5) / 2) for k in range(8)]


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def group(**kw):
    g = dict(group_id="l3_b524288", polar="ns5", mu=0.95, batch_tokens=B, microbatch_seqs=64, gpu_kind="a100",
             lr_points=list(LR), point_rule="all", select_versions=list(VERSIONS), token_cap=CAP, seed1=1, seed2=2,
             seed2_common_tokens=None, after_selection=[], cap_after_selection=True, on_interrupted="restart",
             run_template=dict(TEMPLATE), run_id_format=FORMAT)
    if kw.get("polar") == "svd" or kw.get("mu") == 0:
        g["line3_groups"] = ["l3_b65536", "l3_b131072", "l3_b262144", "l3_b524288"]
        g.update(point_rule="adaptive", group_id="l2_b524288")
    g.update(kw)
    return g


def checked(g, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    return G.check_group(copy.deepcopy(g), seq, vcs)


# ----------------------------------------------------------------------------- records written by hand

def version_rows(versions_s, target, last_step):
    """val.jsonl rows that give each version its S: a row per version and step (the other versions null), the loss
    target + 1 at step 0, target + 0.25 at s1 and target - 0.25 at s2, S = s1 + (s2 - s1) / 2 (S an integer or a half)."""
    rows = []
    for v, s in versions_s.items():
        def row(step, loss):
            versions = {name: None for name in versions_s}
            versions[v] = dict(loss=loss)
            return dict(step=step, kinds=["coarse"], versions=versions)
        rows.append(row(0, target + 1))
        if s is None:
            rows.append(row(last_step, target + 1))
            continue
        assert (2 * s) == int(2 * s) and s >= 1
        s1 = math.floor(s) if s != int(s) else int(s) - 1
        s2 = int(2 * s - s1)
        rows += [row(s1, target + 0.25), row(s2, target - 0.25)]
    return rows


def finish(mirror, run, outcome, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    """The records of a run that ended: outcome is its S (None: not reached), {version: S}, "nonfinite", or a status
    (a string) for a run that ended otherwise."""
    run = T.validate_run(run, seq, vcs)
    d = Path(mirror) / run["run_id"]
    d.mkdir(parents=True)
    versions = run["stop_versions"]
    status = "complete"
    if isinstance(outcome, str):
        status, per = outcome, {v: None for v in versions}
    elif isinstance(outcome, dict):
        per = {v: outcome.get(v) for v in versions}
    else:
        per = {v: outcome for v in versions}
    rows = version_rows(per, run["target_loss"], run["max_steps"])
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    end = dict(run_id=run["run_id"], status=status, S=T.crossing_steps(rows, run["target_loss"], versions))
    (d / "end.json").write_text(json.dumps(end))


def start_group(mirror, g):
    gdir = G.group_dir(mirror, g["group_id"])
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "group.json").write_text(json.dumps(g))
    return gdir


def drive(mirror, g, outcome, *, limit=40, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    """Runs the planner on records written by hand until it stops: outcome(decision) gives each run's end. Returns
    (decisions, the stop)."""
    gc = checked(g, seq, vcs)
    start_group(mirror, g)
    seq_out = []
    for _ in range(limit):
        d = G.plan(gc, G.rebuild(gc, mirror))
        if d["kind"] != "run":
            return seq_out, d
        G.record_decision(gc, mirror, d, process="test", seq_len=seq, val_class_seqs=vcs)
        seq_out.append(d)
        finish(mirror, d["run"], outcome(d), seq, vcs)
    raise AssertionError("the planner did not stop")


def by_point(table):
    return lambda d: table[d["point"]] if d["role"] == "point" else table.get(d["role"], 100)


# ----------------------------------------------------------------------------- test 1: all and the 1.5x rule

def test_01_all_runs_its_order_and_the_1_5x_rule_by_hand(tmp_path):
    """Rule 1 and 6: S of point 4 is 1100 (1.5 x 1100 = 1650 > 1525: the cap decides), point 5 900.5 (S_min, ceil(1.5 x
    900.5) = ceil(1350.75) = 1351), 7 800 (S_min again, 1200); 3, 2, 1 and 8 do not reach; 6 950."""
    S = {4: 1100, 5: 900.5, 3: None, 6: 950, 2: None, 7: 800, 1: None, 8: None, "seed2": 810}
    decisions, stop = drive(tmp_path, group(), by_point(S))
    assert [d["point"] for d in decisions[:8]] == [4, 5, 3, 6, 2, 7, 1, 8]
    caps = [d["cap"] for d in decisions[:8]]
    assert [c["max_steps"] for c in caps] == [1525, 1525, 1351, 1351, 1351, 1351, 1200, 1200]
    assert [c["decided_by"] for c in caps] == ["token_cap"] * 2 + ["1.5_S_min"] * 6
    assert [c["S_min"] for c in caps] == [None, 1100, 900.5, 900.5, 900.5, 900.5, 800, 800]
    assert [c["rule_steps"] for c in caps] == [None, 1650, 1351, 1351, 1351, 1351, 1200, 1200]
    ids = {d["point"]: d["run"]["run_id"] for d in decisions[:8]}
    assert [c["S_min_run_id"] for c in caps] == [None, ids[4], ids[5], ids[5], ids[5], ids[5], ids[7], ids[7]]
    assert all(c["token_cap_steps"] == CAP_STEPS == 1525 for c in caps)
    for d in decisions[:8]:  # rule 10 and the run keys the planner sets
        r = d["run"]
        assert r["stop_versions"] == VERSIONS and r["stop_at_target"] and not r["fine_from_start"]
        assert r["seed"] == 1 and r["ckpt_grid"] == 8 and r["lr_ref"] == LR[d["point"] - 1]
        assert r["max_steps"] == d["cap"]["max_steps"] and r["aux_mult"] == 1.0
        assert r["run_id"] == f"figa-ns5_mu0950_lr{G.num4(LR[d['point'] - 1])}_b524288_s1_a100_x1p000_a1"
    # rule 7 and 8: point 7, seed 2 with the cap alone and its version only
    s2 = decisions[8]
    assert s2["role"] == "seed2" and s2["point"] == 7 and len(decisions) == 9
    assert s2["run"]["max_steps"] == CAP_STEPS and s2["run"]["stop_versions"] == ["raw"] and s2["run"]["seed"] == 2
    assert s2["run"]["ckpt_grid"] == 4 and s2["run"]["lr_ref"] == LR[6] and s2["cap"]["rule_applied"] is False
    assert stop["state"] == "done" and stop["marks"] == [] and stop["selected"]["point"] == 7
    assert stop["selected"]["S"] == 800 and stop["selected"]["version"] == "raw"


def test_01_the_hand_numbers_of_the_rule():
    assert math.ceil(1.5 * 900.5) == 1351 and 1.5 * 900.5 == 1350.75 and CAP // B == 1525
    g = checked(group())
    R = {4: (1016.0, "raw", "x")}
    assert G.cap_rule(g, R, True)["max_steps"] == 1524 and G.cap_rule(g, R, True)["decided_by"] == "1.5_S_min"
    R = {4: (1017.0, "raw", "x")}  # ceil(1525.5) = 1526 > 1525: the cap
    assert G.cap_rule(g, R, True)["max_steps"] == 1525 and G.cap_rule(g, R, True)["decided_by"] == "token_cap"
    R = {4: (INF, None, "x")}
    assert G.cap_rule(g, R, True)["max_steps"] == 1525 and G.cap_rule(g, R, True)["S_min"] is None
    assert G.cap_rule(g, {4: (100.0, "raw", "x")}, False)["max_steps"] == 1525


def test_01_outer_points_are_a_further_sqrt2():
    g = checked(group())
    assert G.point_lr(g, 0) == pytest.approx(LR[0] / math.sqrt(2), rel=1e-15)
    assert G.point_lr(g, -1) == LR[0] / 2 and G.point_lr(g, 10) == LR[7] * 2
    assert G.point_lr(g, 9) == pytest.approx(LR[7] * math.sqrt(2), rel=1e-15)


# ----------------------------------------------------------------------------- test 2: adaptive

def adaptive_group(**kw):
    return group(polar="ns5", mu=0, **kw)


@pytest.mark.parametrize("S, points", [
    ({4: 100, 5: 120, 3: 110}, [4, 5, 3]),                       # inside, 3 points
    ({4: 100, 5: 110, 3: 95, 2: 105}, [4, 5, 3, 2]),             # inside, 4 points
])
def test_02_adaptive_stops_inside(tmp_path, S, points):
    decisions, stop = drive(tmp_path, adaptive_group(), by_point(dict(S, seed2=90)))
    assert [d["point"] for d in decisions if d["role"] == "point"] == points
    best = min(S, key=lambda p: (S[p], p))
    assert stop["state"] == "done" and stop["marks"] == [] and stop["selected"]["point"] == best
    assert [d["role"] for d in decisions] == ["point"] * len(points) + ["seed2"]


def test_02_adaptive_goes_to_the_edge_and_marks_it(tmp_path):
    S = {4: 100, 5: 120, 3: 90, 2: 80, 1: 70, 0: 60, -1: 50}
    decisions, stop = drive(tmp_path, adaptive_group(), by_point(dict(S, seed2=55)))
    assert [d["point"] for d in decisions if d["role"] == "point"] == [4, 5, 3, 2, 1, 0, -1]
    assert stop["marks"] == ["edge"] and stop["selected"]["point"] == -1 and stop["state"] == "done"
    assert decisions[-1]["role"] == "seed2" and decisions[-1]["run"]["lr_ref"] == LR[0] / 2


def test_02_edges_stop_when_the_outer_point_is_worse(tmp_path):
    S = {4: 120, 5: 110, 6: 100, 7: 90, 8: 80, 9: 85}  # 9 is worse than 8: no 10, no mark
    decisions, stop = drive(tmp_path, adaptive_group(), by_point(dict(S, seed2=80)))
    assert [d["point"] for d in decisions if d["role"] == "point"] == [4, 5, 6, 7, 8, 9]
    assert stop["marks"] == [] and stop["selected"]["point"] == 8


def test_02_adaptive_with_one_of_4_and_5_not_reached(tmp_path):
    decisions, stop = drive(tmp_path, adaptive_group(), by_point({4: None, 5: 100, 6: 120, "seed2": 99}))
    assert [d["point"] for d in decisions if d["role"] == "point"] == [4, 5, 6]
    assert stop["selected"]["point"] == 5 and stop["state"] == "done"


def test_02_adaptive_with_4_and_5_not_reached_asks(tmp_path):
    decisions, stop = drive(tmp_path, adaptive_group(), by_point({4: None, 5: None}))
    assert [d["point"] for d in decisions] == [4, 5]
    assert stop["state"] == "ask" and "rule 3" in stop["reason"] and stop["selected"] is None


def test_02_all_with_nothing_reached_is_unreached(tmp_path):
    decisions, stop = drive(tmp_path, group(), lambda d: None)
    assert len(decisions) == 8 and stop["state"] == "unreached" and "rule 5" in stop["reason"]


# ----------------------------------------------------------------------------- test 3: adaptive_matches

def line3(mirror, batch, S, **kw):
    """A finished line 3 group (all) with the S of its points, its state.json written as the entry would."""
    g = group(**dict(dict(group_id=f"l3_b{batch}", batch_tokens=batch), **kw))
    decisions, stop = drive(mirror, g, by_point(dict(S, seed2=min(v for v in S.values() if v) + 1)))
    gc = checked(g)
    G.write_state(G.group_dir(mirror, g["group_id"]), gc, stop["state"], stop["reason"], marks=stop["marks"],
                  selected=stop["selected"])
    return g


UNIMODAL = {1: 300, 2: 250, 3: 200, 4: 150, 5: 120, 6: 140, 7: 180, 8: 260}
TWO_MINIMA = {1: 300, 2: 100, 3: 200, 4: 150, 5: 120, 6: 140, 7: 180, 8: 260}  # adaptive stops at 5, least is 2


def test_03_adaptive_matches_when_all_four_select_the_least():
    groups = [dict(group=dict(group_id=f"g{b}", batch_tokens=b), points={p: (s, "raw", f"r{p}")
                                                                          for p, s in UNIMODAL.items()})
              for b in G.LINE3_BATCHES]
    res = G.adaptive_matches(groups)
    assert res["matches"] is True and all(x["least_point"] == x["adaptive_point"] == 5 for x in res["per_batch"])
    groups[2]["points"] = {p: (s, "raw", f"r{p}") for p, s in TWO_MINIMA.items()}
    res = G.adaptive_matches(groups)
    assert res["matches"] is False
    assert [x["same"] for x in res["per_batch"]] == [True, True, False, True]
    assert res["per_batch"][2]["least_point"] == 2 and res["per_batch"][2]["adaptive_point"] == 5


def test_03_the_walk_needs_a_point_line_3_did_not_run():
    # the least is 7, but the walk from 4 and 5 goes down to 1 and then asks for 0, which line 3 did not run
    pts = {1: 70, 2: 80, 3: 90, 4: 100, 5: 110, 6: 200, 7: 50, 8: 300}
    pts = {p: (float(s), "raw", "x") for p, s in pts.items()}
    walk, why = G.adaptive_walk(pts)
    assert walk is None and "point 0" in why
    res = G.adaptive_matches([dict(group=dict(group_id="g", batch_tokens=b), points=pts) for b in G.LINE3_BATCHES])
    assert res["matches"] is False and res["per_batch"][0]["least_point"] == 7


def test_03_line3_check_reads_the_named_groups_and_compares_point_rule(tmp_path):
    for b in G.LINE3_BATCHES:
        line3(tmp_path, b, UNIMODAL)
    g = checked(adaptive_group())
    rec = G.line3_check(g, tmp_path)
    assert rec["result"]["matches"] is True and rec["point_rule_from_result"] == "adaptive"
    assert rec["read_sha256"] and all(len(v) == 64 for v in rec["read_sha256"].values())
    assert {k.split("/")[1] for k in rec["read_sha256"] if k.startswith("groups/")} == {
        "l3_b65536", "l3_b131072", "l3_b262144", "l3_b524288"}
    # point_rule all where the result is adaptive: refused, with the points of every batch, and nothing rewritten
    g_all = checked(adaptive_group(point_rule="all"))
    with pytest.raises(C.Refused, match="adaptive_matches is True, so lines 1 and 2 run adaptive.*least point 5"):
        G.line3_check(g_all, tmp_path)


def test_03_line3_check_refuses(tmp_path):
    for b in G.LINE3_BATCHES:
        line3(tmp_path, b, UNIMODAL)
    line3(tmp_path, 65536, UNIMODAL, group_id="l3_b65536_bis", run_id_format="bis-" + FORMAT)  # a second 65,536
    good = adaptive_group()

    def refused(match, **kw):
        with pytest.raises(C.Refused, match=match):
            G.line3_check(checked(dict(good, **kw)), tmp_path)
    refused("no group l3_b999", line3_groups=["l3_b999", "l3_b131072", "l3_b262144", "l3_b524288"])
    refused("the batches are .*65536, 65536", line3_groups=["l3_b65536", "l3_b65536_bis", "l3_b262144", "l3_b524288"])
    gdir = G.group_dir(tmp_path, "l3_b262144")  # a state other than done
    state = json.loads((gdir / "state.json").read_text())
    (gdir / "state.json").write_text(json.dumps(dict(state, state="unreached")))
    refused("l3_b262144 is 'unreached', not done; rule 11 cannot be judged")
    (gdir / "state.json").write_text(json.dumps(dict(state, state="ask")))
    refused("l3_b262144 is 'ask', not done")
    (gdir / "state.json").write_text(json.dumps(state))
    other = G.group_dir(tmp_path, "l2_other")  # a group that is not line 3
    other.mkdir(parents=True)
    (other / "group.json").write_text(json.dumps(adaptive_group(group_id="l2_other")))
    refused("l2_other is line 2, not line 3", line3_groups=["l2_other", "l3_b131072", "l3_b262144", "l3_b524288"])
    refused("adaptive_matches is True, so lines 1 and 2 run adaptive", point_rule="all")
    assert G.line3_check(checked(good), tmp_path)["result"]["matches"] is True


def test_03_line3_groups_belongs_to_lines_1_and_2_only():
    with pytest.raises(ValueError, match="line3_groups is for lines 1 and 2 only"):
        checked(dict(group(), line3_groups=["a", "b", "c", "d"]))
    g = adaptive_group()
    del g["line3_groups"]
    with pytest.raises(ValueError, match="missing \\['line3_groups'\\]"):
        checked(g)
    with pytest.raises(ValueError, match="line 3 runs all 8 points"):
        checked(group(point_rule="adaptive"))


# ----------------------------------------------------------------------------- test 4: seed 2 and after_selection

def test_04_seed2_stops_on_the_selected_version_only(tmp_path):
    S = {4: 1000, 5: {"raw": 900, "ewa0.9:restore": 850, "ewa0.99:restore": None}, 3: 1100, 6: 990, 2: 1200,
         7: 1300, 1: 1400, 8: 1500, "seed2": 860}
    decisions, stop = drive(tmp_path, group(), by_point(S))
    s2 = decisions[-1]
    assert stop["selected"] == dict(point=5, lr_ref=LR[4], version="ewa0.9:restore", S=850,
                                    run_id=decisions[1]["run"]["run_id"])
    assert s2["role"] == "seed2" and s2["run"]["stop_versions"] == ["ewa0.9:restore"]
    assert s2["run"]["max_steps"] == CAP_STEPS and s2["run"]["stop_at_target"] and not s2["run"]["fine_from_start"]
    assert s2["run"]["seed"] == 2 and s2["run"]["ckpt_grid"] == 4 and s2["run"]["lr_ref"] == LR[4]
    assert s2["cap"]["decided_by"] == "token_cap" and s2["cap"]["rule_applied"] is False


def test_04_seed2_with_common_tokens(tmp_path):
    """Part 14a (the request of 2026-12-25, sec. 4.1 (d) and 7.2): seed 2 runs to the token cap's steps with
    common_step at the common tokens' step (rule X extends it), not stopping at the target."""
    S = dict(UNIMODAL, seed2=130)
    decisions, _ = drive(tmp_path, group(seed2_common_tokens=300_000_000), by_point(S))
    r = decisions[-1]["run"]
    assert math.ceil(300_000_000 / B) == 573
    assert r["max_steps"] == CAP_STEPS == 1525 and r["common_step"] == 573
    assert r["stop_at_target"] is False and r["fine_from_start"] is True
    assert r["stop_versions"] == ["raw"] and decisions[-1]["cap"]["decided_by"] == "token_cap"
    assert decisions[-1]["cap"] == dict(rule_applied=False, max_steps=1525, decided_by="token_cap", common_step=573)
    with pytest.raises(ValueError, match="needs more than token_cap"):
        checked(group(seed2_common_tokens=CAP + 1))


@pytest.mark.parametrize("cap_after", [True, False])
def test_04_after_selection(tmp_path, cap_after):
    """Template aux_mult 0.5 x the multipliers 0.5 and 2 (the answer of 2026-12-22); S_min is 120 (point 5), which
    the after runs' own S (100 and 90) do not change."""
    tpl = dict(TEMPLATE, aux_mult=0.5)
    S = dict(UNIMODAL, seed2=125, after0=100, after1=90)
    decisions, stop = drive(tmp_path, group(after_selection=[0.5, 2], cap_after_selection=cap_after, run_template=tpl),
                            lambda d: S["after%d" % d["index"]] if d["role"] == "after" else by_point(S)(d))
    roles = [d["role"] for d in decisions]
    assert roles == ["point"] * 8 + ["seed2", "after", "after"] and stop["state"] == "done"
    for d, m in zip(decisions[9:], (0.5, 2.0)):
        r = d["run"]
        # part 14a (sec. 4.1 (i)): seed 2, stopping on the selected version only
        assert r["aux_mult"] == 0.5 * m and r["seed"] == 2 and r["lr_ref"] == LR[4] and r["ckpt_grid"] == 8
        assert r["stop_versions"] == ["raw"] == [stop["selected"]["version"]]
        assert r["stop_at_target"] and not r["fine_from_start"] and "common_step" not in r
        assert r["max_steps"] == (min(CAP_STEPS, math.ceil(1.5 * 120)) if cap_after else CAP_STEPS)
        assert d["cap"]["S_min"] == (120 if cap_after else None) and d["cap"]["rule_applied"] is cap_after
    assert decisions[9]["run"]["run_id"].endswith("_x0p2500_a1") and decisions[10]["run"]["run_id"].endswith(
        "_x1p000_a1")
    assert decisions[8]["run"]["aux_mult"] == 0.5 and all(d["run"]["aux_mult"] == 0.5 for d in decisions[:8])


# ----------------------------------------------------------------------------- test 5: after a disconnect

def ledger(mirror, run_id, **kw):
    path = C.ledger_path(mirror, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(run_id=run_id, status="running", runtime_id="other", start_epoch=1000.0,
               heartbeats=[dict(at="t", epoch=2000.0)], stop_requests_accepted=[], supervisor_pid=None,
               torchrun_pid=None)
    rec.update(kw)
    path.write_text(json.dumps(rec))


def interrupted_group(tmp_path, **kw):
    """Points 4 and 5 finished; point 3 decided, its config.json on the mirror and no end.json."""
    g = group(**kw)
    S = {4: 150, 5: 120}
    gc = checked(g)
    start_group(tmp_path, g)
    for _ in range(3):
        d = G.plan(gc, G.rebuild(gc, tmp_path))
        G.record_decision(gc, tmp_path, d, process="p1")
        if d["point"] in S:
            finish(tmp_path, d["run"], S[d["point"]])
    rid = d["run"]["run_id"]
    run = T.validate_run(d["run"])
    (tmp_path / rid).mkdir()
    (tmp_path / rid / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    return gc, d


def test_05_the_records_alone_give_the_same_next_run(tmp_path):
    g = group()
    gc = checked(g)
    start_group(tmp_path / "m", g)
    S = {4: 150, 5: 120, 3: None}
    for _ in range(3):
        d = G.plan(gc, G.rebuild(gc, tmp_path / "m"))
        G.record_decision(gc, tmp_path / "m", d, process="p1")
        finish(tmp_path / "m", d["run"], S[d["point"]])
    want = G.plan(gc, G.rebuild(gc, tmp_path / "m"))
    shutil.copytree(tmp_path / "m", tmp_path / "other_vm")  # a new VM sees only the mirror's copy
    for _ in range(2):
        got = G.plan(gc, G.rebuild(gc, tmp_path / "other_vm"))
        assert got == want
    assert want["point"] == 6 and want["cap"]["max_steps"] == 180 and want["cap"]["S_min"] == 120


def test_05_an_interrupted_run_restarts_as_the_next_attempt(tmp_path):
    gc, d = interrupted_group(tmp_path)
    rid = d["run"]["run_id"]
    att = G.rebuild(gc, tmp_path)
    with pytest.raises(C.Refused, match="no end.json and no supervisor ledger"):
        G.classify_pending(gc, tmp_path, att, now=3000.0, current_runtime="here")
    ledger(tmp_path, rid)
    with pytest.raises(C.Refused, match="500 s old, at most 600 s"):
        G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=2500.0, current_runtime="here")
    rows = G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=2601.0, current_runtime="here")
    assert [r["status"] for r in rows] == ["interrupted"] and rows[0]["mirror_has_config"] is True
    nxt = G.plan(gc, G.rebuild(gc, tmp_path))
    assert nxt["kind"] == "run" and nxt["point"] == 3 and nxt["attempt"] == 2
    assert nxt["run"]["run_id"] == rid[:-len("_a1")] + "_a2" and "restart as attempt 2" in nxt["reason"]
    assert {k: v for k, v in nxt["run"].items() if k != "run_id"} == {k: v for k, v in d["run"].items()
                                                                      if k != "run_id"}
    # the classification is made once: a later look from another runtime keeps it
    assert G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=9e9, current_runtime="x") == []


def test_05_an_interrupted_run_resumes_with_its_run_id(tmp_path):
    gc, d = interrupted_group(tmp_path, on_interrupted="resume")
    ledger(tmp_path, d["run"]["run_id"])
    G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=2601.0, current_runtime="here")
    nxt = G.plan(gc, G.rebuild(gc, tmp_path))
    assert nxt["kind"] == "resume" and nxt["run_id"] == d["run"]["run_id"] and nxt["run"] == d["run"]
    assert nxt["settings_sha256"] == T.run_settings_sha256(T.validate_run(d["run"]))


@pytest.mark.parametrize("kw, status", [
    (dict(runtime_id="here"), "tool_error"),                                   # same runtime, processes gone
    (dict(stop_requests_accepted=[dict(id="s1")]), "stopped_by_user"),         # another runtime, a stop accepted
])
def test_05_other_classifications_stop_the_group(tmp_path, kw, status):
    gc, d = interrupted_group(tmp_path)
    ledger(tmp_path, d["run"]["run_id"], **kw)
    rows = G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=2601.0, current_runtime="here",
                              alive=lambda pid, rid: False)
    assert rows[0]["status"] == status
    stop = G.plan(gc, G.rebuild(gc, tmp_path))
    assert stop["kind"] == "stop" and stop["state"] == "ask" and status in stop["reason"]


def test_05_a_live_run_in_this_runtime_is_refused(tmp_path):
    gc, d = interrupted_group(tmp_path)
    ledger(tmp_path, d["run"]["run_id"], runtime_id="here", supervisor_pid=os.getpid())
    with pytest.raises(C.Refused, match="still runs in this runtime"):
        G.classify_pending(gc, tmp_path, G.rebuild(gc, tmp_path), now=2601.0, current_runtime="here",
                           alive=lambda pid, rid: pid == os.getpid())


@pytest.mark.parametrize("status", ["oom", "exception", "tool_error", "data_exhausted", "stopped_by_user"])
def test_05_a_run_that_ended_so_stops_the_group(tmp_path, status):
    decisions, stop = drive(tmp_path, group(), lambda d: status if d["point"] == 5 else 150)
    assert [d["point"] for d in decisions] == [4, 5]
    assert stop["state"] == "ask" and status in stop["reason"] and "does not go on by itself" in stop["reason"]


def test_05_nonfinite_is_a_run_that_did_not_reach(tmp_path):
    decisions, stop = drive(tmp_path, adaptive_group(), lambda d: "nonfinite" if d["point"] == 5 else
                            {4: 100, 3: 120}.get(d["point"], 99))
    assert [d["point"] for d in decisions if d["role"] == "point"] == [4, 5, 3]
    assert stop["state"] == "done" and stop["selected"]["point"] == 4


def entry_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EXP07_TEST", "1")
    monkeypatch.setenv("EXP07_CONTENT", str(tmp_path / "content"))
    boot = tmp_path / "boot_id"
    boot.write_text("boot-test\n")
    monkeypatch.setenv("EXP07_BOOT_ID_FILE", str(boot))


def inputs_file(tmp_path, **kw):
    """Part 14a: a process's inputs file (sec. 4.2)."""
    js = tmp_path / "inputs.json"
    js.write_text(json.dumps(dict(dict(drive_usage_bytes=0, drive_read_at="2026-12-25T00:00:00Z", first_check=None),
                                  **kw)))
    return js


def test_05_the_entry_refuses_another_gpu_kind_and_a_changed_group(tmp_path, monkeypatch, capsys):
    entry_env(monkeypatch, tmp_path)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(group()))
    argv = ["--group", str(js), "--out-dir", str(tmp_path / "out"), "--mirror-dir", str(tmp_path / "m"),
            "--on-nonfinite", "stop_process", "--state-every-minutes", "30", "--inputs", str(inputs_file(tmp_path))]
    assert G.main(argv, gpu=("NVIDIA L4", "l4")) == 2
    log = C.read_jsonl(G.group_dir(tmp_path / "m", "l3_b524288") / "plan.jsonl")
    # part 14b (F3): the refused row, then the process_end row as the last
    assert [r["kind"] for r in log][-2:] == ["refused", "process_end"]
    assert "not the group's gpu_kind a100" in log[-2]["reason"]
    assert log[-1]["ended_by"] == "refused" and log[-1]["exit_code"] == 2
    assert G.main(argv, gpu=("Tesla T4", None)) == 2
    assert not (G.group_dir(tmp_path / "m", "l3_b524288") / "state.json").exists()
    js.write_text(json.dumps(group(token_cap=CAP // 2)))
    assert G.main(argv, gpu=("NVIDIA A100-SXM4-40GB", "a100")) == 2
    assert "is not the group.json recorded" in capsys.readouterr().err
    assert C.gpu_kind("NVIDIA A100 80GB PCIe") == "a100" and C.gpu_kind("NVIDIA L4") == "l4"
    assert C.gpu_kind("Tesla T4") is None


def test_05_the_entry_refuses_a_resume_without_a_slot_and_runs_the_next_attempt(tmp_path, monkeypatch, capsys):
    """Part 14a (sec. 4.5 and 7.2; the test that was test_05_the_entry_stops_a_resume_without_a_state): no slot on
    the mirror is a resume_refused row and the next attempt from the start, in the same process; train_exp07.main is
    a stub that takes the planner's run (B = 524,288 cannot train on the CPU), so the run never starts and the
    process's end classifies it not_started."""
    entry_env(monkeypatch, tmp_path)
    gc, d = interrupted_group(tmp_path / "m", on_interrupted="resume")
    rid = d["run"]["run_id"]
    ledger(tmp_path / "m", rid)
    js = tmp_path / "group.json"
    js.write_text((G.group_dir(tmp_path / "m", gc["group_id"]) / "group.json").read_text())
    argv = ["--group", str(js), "--out-dir", str(tmp_path / "out"), "--mirror-dir", str(tmp_path / "m"),
            "--on-nonfinite", "stop_process", "--state-every-minutes", "30", "--inputs", str(inputs_file(tmp_path))]
    seen = {}

    def stub(targv, *, next_run, **kw):
        seen.update(argv=list(targv), kw=kw, run=next_run([]))
        return SimpleNamespace(stopped=None)
    monkeypatch.setattr(T, "main", stub)
    assert G.main(argv, gpu=("NVIDIA A100-SXM4-80GB", "a100"), now=2601.0) == 0
    gdir = G.group_dir(tmp_path / "m", gc["group_id"])
    log = C.read_jsonl(gdir / "plan.jsonl")
    assert [r["kind"] for r in log][-6:] == ["process_start", "classified", "resume_refused", "run", "classified",
                                             "process_end"]
    refused = log[-4]
    assert refused["run_id"] == rid and refused["dir"] == str(tmp_path / "m" / rid / "resume")
    assert refused["slots"] == []
    assert "exp07_resume_select" in capsys.readouterr().out
    run = log[-3]
    assert run["point"] == 3 and run["attempt"] == 2 and run["run_id"] == rid[:-len("_a1")] + "_a2"
    assert "its resume was refused (no usable slot): attempt 2 from the start" in run["reason"]
    assert run["drive_estimate"] == dict(usage=0, copied=0, estimate=0, limit=350 * 10**9, run_ids=[])
    assert seen["run"]["run_id"] == run["run_id"]
    assert seen["argv"][seen["argv"].index("--resume-every") + 1] == "none"
    assert seen["argv"][seen["argv"].index("--state-every-minutes") + 1] == "30.0"
    assert "--resume-from-slots" not in seen["argv"] and "--resume-from" not in seen["argv"]
    assert log[-2]["status"] == "not_started"
    state = json.loads((gdir / "state.json").read_text())
    assert state["state"] == "ask" and "not_started" in state["reason"]


def test_05_the_group_json_checks():
    with pytest.raises(ValueError, match="missing \\['token_cap'\\]"):
        checked({k: v for k, v in group().items() if k != "token_cap"})
    with pytest.raises(ValueError, match="unknown keys \\['val_every'\\]"):
        checked(dict(group(), val_every=1))
    with pytest.raises(ValueError, match="adjacent ratio"):
        checked(group(lr_points=[x * (1 + 2e-9) ** k for k, x in enumerate(LR)]))
    checked(group(lr_points=[x * (1 + 1e-10) ** k for k, x in enumerate(LR)]))
    with pytest.raises(ValueError, match="run_template must hold"):
        checked(group(run_template=dict(TEMPLATE, max_steps=10)))
    with pytest.raises(ValueError, match="run_template must hold"):
        checked(group(run_template={k: v for k, v in TEMPLATE.items() if k != "fine_margin"}))
    # part 14a (sec. 4.1 (g)): a run_id names every field, the batch included
    with pytest.raises(ValueError, match="lacks \\['polar', 'mu4', 'batch', 'gpu', 'attempt'\\]: a run_id names all"):
        checked(group(run_id_format="x_{lr}_{seed}_{aux}"))
    with pytest.raises(ValueError, match="lacks \\['batch'\\]"):
        checked(group(run_id_format=FORMAT.replace("_b{batch}", "")))
    with pytest.raises(ValueError, match="select_versions"):
        checked(group(select_versions=["raw", "ewa0.5:restore"]))
    with pytest.raises(ValueError, match="not a line of Figure A"):
        checked(group(polar="svd", mu=0.95))


# ----------------------------------------------------------------------------- test 6: the records of sec. 2.1

SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=root, json=js, names=names)


def small_run(rid, data, **kw):
    r = dict(run_id=rid, polar="ns5", mu=0.95, batch_tokens=SEQ, lr_ref=0.018, aux_mult=1.0, warmup_steps=0, seed=1,
             microbatch_seqs=1, max_steps=4, data_dir=str(data.dir), reserved_files=str(data.json), ewa_taus=[0.9],
             ewa_radius=["restore"], val_subset_m=8, val_microbatch_seqs=1, val_grid="grid", target_loss=None,
             fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=8)
    r.update(kw)
    return r


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def test_06_the_compile_counter_counts_dynamo_frames():
    """The method of sec. 2.1 (4), checked here as on the Mac's torch 2.14.0: a first call and a new shape compile a
    frame each; a second call of the same shape does not."""
    before = T._compile_counts()
    f = torch.compile(lambda x: (x * 2).sin(), backend="eager", dynamic=False)
    f(torch.ones(3))
    one = T._compile_counts()
    f(torch.ones(3))
    same = T._compile_counts()
    f(torch.ones(5))
    new = T._compile_counts()
    assert one["frames_ok"] - before["frames_ok"] == 1 and same == one and new["frames_ok"] - one["frames_ok"] == 1
    assert torch.__version__.startswith("2.14.0")


@SLOW
def test_06_the_new_records_of_a_small_cpu_run(tmp_path, monkeypatch):
    """GRID_T0 = 64 tokens and B = 64: checkpoints at steps 1, 2 and 4, resume states at 1 and 2, the dump of step 3."""
    monkeypatch.setattr(T, "GRID_T0", 64)
    data = make_data(tmp_path / "data", [400, 400])
    out, mir = tmp_path / "out", tmp_path / "mir"
    try:
        res = T.run_all([T.validate_run(small_run("N", data, dump_step=3, extra_val=[
            dict(step=2, subset_m=4, versions=["raw"])]), SEQ, VCS)], out, device=CPU, compile_on=False,
            process=dict(test=True), code="", on_nonfinite="stop_process", resume_every="ckpt", mirror_dir=mir,
            seq_len=SEQ, val_class_seqs=VCS, restore_check="always")
        assert res.exit_code == 0
        d, m = out / "N", mir / "N"
        end = json.loads((d / "end.json").read_text())
        assert end["max_memory_allocated"] is None and end["max_memory_reserved"] is None  # the CPU
        assert isinstance(end["train_time_s"], float) and 0 < end["train_time_s"] <= end["wall_s"]
        assert 0 < end["first_step_s"] <= end["wall_s"] and end["first_step_since_process_start_s"] is None
        assert end["compiles"] == 0 and end["compile_counts"] == dict(frames_total=0, frames_ok=0, unique_graphs=0)
        assert "compiles_error" not in end
        rows = T.read_jsonl(d / "val.jsonl")
        assert all(isinstance(r["train_time_s"], float) for r in rows)
        times = [r["train_time_s"] for r in rows]
        assert times == sorted(times) and 0 <= times[0] < times[1] and times[-1] == end["train_time_s"]
        assert [r["step"] for r in rows if "extra" in r["kinds"]] == [2]
        # state_index.jsonl: a row per resume state; the last one is the state on disk
        idx = T.read_jsonl(d / "state_index.jsonl")
        assert [r["step"] for r in idx] == [1, 2] and all(r["file"] == "resume/state.pt" for r in idx)
        assert all(r["seconds"] > 0 and r["bytes"] > 0 and len(r["sha256"]) == 64 for r in idx)
        state = d / "resume/state.pt"
        assert idx[-1]["sha256"] == C.sha256_file(state) and idx[-1]["bytes"] == state.stat().st_size
        assert idx[-1]["parts_sha256"] == T.load_resume_state(state)["sha256"]
        assert (m / "state_index.jsonl").read_text() == (d / "state_index.jsonl").read_text()
        # the dump: copied to the mirror as a checkpoint is, with its row in mirror_log.jsonl
        dump = d / "dump_step3.pt"
        assert (m / "dump_step3.pt").is_file() and C.sha256_file(m / "dump_step3.pt") == C.sha256_file(dump)
        log = T.read_jsonl(d / "mirror_log.jsonl")
        row = [r for r in log if r["file"] == "dump_step3.pt"]
        assert len(row) == 1 and row[0]["result"] == "ok" and row[0]["step"] == 3
        assert row[0]["sha256"] == C.sha256_file(dump) and row[0]["size"] == dump.stat().st_size
        # state_index.jsonl goes to the mirror before its state, after the checkpoint
        for step in (1, 2):
            files = [r["file"] for r in log if r["step"] == step]
            assert files.index("state_index.jsonl") < files.index("resume/state.pt") == len(files) - 1
            assert files[0].startswith("ckpt/")
        measured("test 6 state_index rows", [(r["step"], r["bytes"], round(r["seconds"], 3)) for r in idx])
        measured("test 6 first_step_s, train_time_s", (round(end["first_step_s"], 3), round(end["train_time_s"], 3)))
    finally:
        drop_pt(tmp_path)


@SLOW
def test_06_main_takes_next_run_and_an_empty_list(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "GRID_T0", 64)
    data = make_data(tmp_path / "data", [400, 400])
    js = tmp_path / "runs.json"
    js.write_text("[]")
    argv = ["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
            "stop_process", "--resume-every", "none"]
    with pytest.raises(SystemExit) as e:  # [] without a next_run: no run
        T.main(argv, seq_len=SEQ, val_class_seqs=VCS)
    assert e.value.code == 2
    left = [small_run("P1", data, max_steps=2, ckpt_grid=None, val_grid="ends")]
    seen = []

    def nxt(done):
        seen.append([r["run_id"] for r in done])
        return left.pop() if left else None
    try:
        res = T.main(argv, seq_len=SEQ, val_class_seqs=VCS, next_run=nxt)
        assert [r["run_id"] for r in res] == ["P1"] and seen == [[], ["P1"]]
        end = json.loads((tmp_path / "out/P1/end.json").read_text())
        assert 0 < end["first_step_s"] < end["first_step_since_process_start_s"]
        cfg = json.loads((tmp_path / "out/P1/config.json").read_text())
        assert cfg["process"]["next_run"] is True
        assert T._process_t0 is None
    finally:
        drop_pt(tmp_path)


# ----------------------------------------------------------------------------- test 7: the entry, a small CPU group

@SLOW
def test_07_the_entry_runs_a_small_group_in_one_process(tmp_path, monkeypatch):
    """A line 2 group (adaptive, B = 64 tokens) whose line 3 groups are records written by hand; a target no run
    reaches, so points 4 and 5 run (the cap alone: 3 steps) and the planner stops with ask (rule 3), returning None."""
    entry_env(monkeypatch, tmp_path)
    monkeypatch.setattr(T, "GRID_T0", 64)
    mirror = tmp_path / "mirror"
    tpl3 = dict(TEMPLATE, val_microbatch_seqs=1)
    for b in G.LINE3_BATCHES:
        g3 = group(group_id=f"l3_b{b}", batch_tokens=b, run_template=tpl3)
        decisions, stop = drive(mirror, g3, by_point(dict(UNIMODAL, seed2=121)), seq=SEQ, vcs=VCS)
        G.write_state(G.group_dir(mirror, g3["group_id"]), checked(g3, SEQ, VCS), stop["state"], stop["reason"])
    data = make_data(tmp_path / "data", [800, 800])
    tpl = dict(TEMPLATE, data_dir=str(data.dir), reserved_files=str(data.json), ewa_taus=[0.9],
               val_microbatch_seqs=1, target_loss=0.0)
    g = adaptive_group(batch_tokens=SEQ, microbatch_seqs=1, token_cap=3 * SEQ, select_versions=["raw",
                       "ewa0.9:restore"], run_template=tpl)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    argv = ["--group", str(js), "--out-dir", str(tmp_path / "out"), "--mirror-dir", str(mirror), "--on-nonfinite",
            "stop_process", "--state-every-minutes", "30", "--inputs", str(inputs_file(tmp_path)), "--no-compile"]
    calls = []
    real = G.plan

    def watched(*a, **kw):
        d = real(*a, **kw)
        calls.append(d["kind"] if d["kind"] != "run" else d["point"])
        return d
    monkeypatch.setattr(G, "plan", watched)
    try:
        code = G.main(argv, seq_len=SEQ, val_class_seqs=VCS, gpu=("cpu (test)", "a100"))
        assert code == 0
        gdir = G.group_dir(mirror, g["group_id"])
        log = C.read_jsonl(gdir / "plan.jsonl")
        runs = [r for r in log if r["kind"] == "run"]
        assert [r["point"] for r in runs] == [4, 5] and len({r["process"] for r in runs}) == 1
        assert all(r["cap"]["max_steps"] == 3 and r["cap"]["decided_by"] == "token_cap" for r in runs)
        # the line 3 check reads the 4 groups' plans; then at the start, next_run before each run and after the
        # last, and at the process's end
        assert calls == ["stop"] * 4 + [4, 4, 5, "stop", "stop"]
        state = json.loads((gdir / "state.json").read_text())
        assert state["state"] == "ask" and "rule 3" in state["reason"]
        assert state["gpu"]["kind"] == "a100" and state["gpu"]["name"] == "cpu (test)"
        check = [r for r in log if r["kind"] == "line3_check"]
        assert len(check) == 1 and check[0]["result"]["matches"] is True
        assert [r["kind"] for r in log][-2:] == ["stop", "process_end"] and log[-1]["exit_code"] == 0
        for r in runs:
            end = json.loads((mirror / r["run_id"] / "end.json").read_text())
            assert end["status"] == "complete" and end["steps"] == 3 and end["S"] == {"raw": None,
                                                                                    "ewa0.9:restore": None}
            assert end["first_step_since_process_start_s"] is not None
            cfg = json.loads((mirror / r["run_id"] / "config.json").read_text())
            assert cfg["settings_sha256"] == r["settings_sha256"] and cfg["process"]["next_run"] is True
        runs_file = json.loads(next(gdir.glob("process_*.runs.json")).read_text())
        assert runs_file == []
        # started again from the same records, the group stays where it is
        assert G.main(argv, seq_len=SEQ, val_class_seqs=VCS, gpu=("cpu (test)", "a100")) == 0
        assert [r["kind"] for r in C.read_jsonl(gdir / "plan.jsonl")].count("run") == 2
    finally:
        drop_pt(tmp_path)
