"""exp07 part 12, commit 23 (the request of 2026-12-24, sec. 3.3): todo3_items.py (the run table, run ids, stage 2's
values, items and costs) and todo3_rules.py (rules T, E, C and F and the report-only values). CPU only, nothing
trains, no network. The stage-2 summaries here are made up: no real stage-2 record is read. This file imports no other
part's test file. Tolerances are the request's and are not loosened here.
"""
import importlib.util
import json
import math
import random
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


I = _load("todo3_items", "exp07_todo3_items")
R = _load("todo3_rules", "exp07_todo3_rules")
I2 = _load("todo2_items", "exp07_todo2_items")
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")
T = _load("train_exp07", "exp07_part12b_train_exp07")
DATA, RESERVED = "/content/exp07_data", "/content/exp07_data_reserved_files.json"  # made up: nothing reads them
V8 = ["raw"] + [f"ewa{t!r}:keep" for t in (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)]
V9 = V8 + ["ewa0.9995:keep"]


# ----------------------------------------------------------------------------- test 1: the run table

def test_01_the_constants():
    assert I.GROUP == "exp07-todo3" and I.PREFIX == "exp07-todo3-" and I.EXPERIMENT == "exp07"
    assert I.LINES == I2.LINES == {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}
    assert (I.B, I.STEPS, I.TOKENS) == (524288, 763, 400_031_744) and I.TOKENS == I.B * I.STEPS
    assert I.STEPS == math.ceil(4e8 / I.B)
    assert (I.STATECHECK_STEPS, I.STATECHECK_LR, I.STATECHECK_AT, I.STATECHECK_KILL_AFTER) == (60, 0.018, (15, 30, 45),
                                                                                               50)
    assert I.EWA_TAUS_BASE == I2.EWA_TAUS and len(I.EWA_TAUS_BASE) == 7 and I.TAU_ADD == 0.9995
    assert (I.VAL_SUBSET_M, I.VAL_MBS, I.MBS, I.SEED, I.WARMUP_STEPS) == (4, 64, 64, 1, 0)
    assert (I.STATE_MINUTES, I.FINE_MARGIN, I.STAGE23_STOP) == (30, 0.65, 70)
    assert I.DRIVE_STOP_BYTES == I2.DRIVE_STOP_BYTES
    assert I.POLAR_IMPLS == T.POLAR_IMPLS
    assert {k: str(v) for k, v in I.COST.items()} == dict(prep="2.08", statecheck="2.12", target3="3.08",
                                                          target2="3.08", target1="6.44", trash="0")
    assert I.ITEMS == ("statecheck", "target3", "trash", "target2", "target1")


def test_01_b_the_grids_are_train_exp07s():
    assert I.COARSE_STEPS == tuple(T.grid_steps(I.B, I.STEPS, 4))
    fine = T.grid_steps(I.B, I.STEPS, 1)
    assert set(I.FULL_RAW_STEPS) <= set(fine)
    assert I.FULL_RAW_STEPS == tuple(math.ceil(T.grid_tokens(k) / I.B) for k in range(46, 51))


def expected_target(line, lr, aux, radius, taus):
    polar, mu = I.LINES[line]
    return dict(polar=polar, mu=mu, batch_tokens=524288, lr_ref=lr, aux_mult=aux, warmup_steps=0, seed=1,
                microbatch_seqs=64, max_steps=763, data_dir=DATA, reserved_files=RESERVED, ewa_taus=taus,
                ewa_radius=[radius], val_subset_m=4, val_microbatch_seqs=64, val_grid="grid", target_loss=None,
                fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=None,
                timing=False, dump_step=None,
                extra_val=[dict(step=s, subset_m=1, versions=["raw"]) for s in (514, 560, 611, 666, 726)]
                + [dict(step=763, subset_m=1, versions="all")])


def test_01_c_the_target_and_statecheck_runs_keys_pass_validate_run():
    for add, taus, vs in ((False, I2.EWA_TAUS, V8), (True, I2.EWA_TAUS + [0.9995], V9)):
        assert I.ewa_taus(add) == taus and I.versions("keep", add) == vs
        for line, lr in ((3, 0.02546), (2, 0.036), (1, 0.05091)):
            k = I.target_keys(line, 2, lr=lr, aux_mult=0.5, radius="keep", add_09995=add, data_dir=DATA,
                              reserved_files=RESERVED)
            want = dict(expected_target(line, lr, 0.5, "keep", taus), run_id=k["run_id"])
            assert k["run"] == want and set(k["run"]) == set(T.RUN_KEYS) | set(T.RUN_OPTIONAL)
            run = T.validate_run(dict(k["run"]), seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS)
            assert T.version_names(run["ewa_taus"], run["ewa_radius"]) == vs
            assert "polar_impl" not in run
            assert k["run_id"] == f"{k['unit']}_a2"
        for tag in ("u", "r"):
            k = I.statecheck_keys(tag, 1, radius="restore", add_09995=add, data_dir=DATA, reserved_files=RESERVED)
            want = dict(expected_target(3, 0.018, 1.0, "restore", taus), max_steps=60, val_grid="ends", extra_val=[],
                        run_id=k["run_id"])
            assert k["run"] == want
            T.validate_run(dict(k["run"]), seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS)
            assert k["run_id"] == f"exp07-todo3-statecheck_ns5_mu0950_b524288_lr0p018_s1_a100_{tag}_a1"
    with pytest.raises(ValueError, match="radius"):
        I.versions("both", False)
    with pytest.raises(ValueError, match="add_09995"):
        I.ewa_taus(1)


def test_01_d_line_1_has_polar_impl_only_when_stage_2_chose_one():
    k = I.target_keys(1, 1, lr=0.05, aux_mult=1, radius="keep", add_09995=False, data_dir=DATA,
                      reserved_files=RESERVED, polar_impl="qdwh")
    assert k["run"]["polar_impl"] == "qdwh"
    assert T.validate_run(dict(k["run"]), seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS)["polar_impl"] == "qdwh"
    for line in (2, 3):
        with pytest.raises(ValueError, match="line 1's only"):
            I.target_keys(line, 1, lr=0.05, aux_mult=1, radius="keep", add_09995=False, data_dir=DATA,
                          reserved_files=RESERVED, polar_impl="qdwh")
    with pytest.raises(ValueError, match="not one of"):
        I.target_keys(1, 1, lr=0.05, aux_mult=1, radius="keep", add_09995=False, data_dir=DATA,
                      reserved_files=RESERVED, polar_impl="svd")
    # through stage 2's values: chosen and passed, sweep1cur run, not chosen
    for change, impl in ((dict(), "qdwh"), (dict(done_add=["sweep1cur"]), None), (dict(chosen=None), None)):
        v = I.stage2_values(summary(**change))
        k = I.target_keys(1, 1, lr=v["center"][1], aux_mult=v["aux_mult"], radius=v["radius"],
                          add_09995=v["add_09995"], data_dir=DATA, reserved_files=RESERVED, polar_impl=v["polar_impl"])
        assert k["run"].get("polar_impl") == impl, change


def test_01_e_the_val_rows_of_a_target_run_by_train_exp07s_rule():
    run = I.target_keys(2, 1, lr=0.036, aux_mult=1, radius="keep", add_09995=True, data_dir=DATA,
                        reserved_files=RESERVED)["run"]
    run = T.validate_run(run, seq_len=T.SEQ_LEN, val_class_seqs=T.VAL_CLASS_SEQS)
    main, extra = set(), {}
    for s in range(I.STEPS + 1):  # fine_after stays null: the run has no target
        m, e = T.val_rows_needed(run, s, None)
        if m:
            main.add(s)
        if e:
            extra[s] = e
    assert sorted(main) == [0, *I.COARSE_STEPS, 763] and len(main) == 15
    assert extra == {s: {1: 1} for s in (514, 560, 611, 666, 726, 763)}


def test_01_f_run_ids_and_the_lr_spelling():
    assert I.unit_name("target", 3, 0.02546) == "exp07-todo3-target_ns5_mu0950_b524288_lr0p02546_s1_a100"
    assert I.unit_name("target", 1, 0.0045) == "exp07-todo3-target_svd_mu0000_b524288_lr0p0045_s1_a100"
    assert I.run_id(I.unit_name("target", 2, 0.036), 3) == "exp07-todo3-target_ns5_mu0000_b524288_lr0p036_s1_a100_a3"
    with pytest.raises(ValueError, match="exponent"):
        I.unit_name("target", 3, 1e-05)
    with pytest.raises(ValueError, match="tag"):
        I.unit_name("statecheck", 3, 0.018)
    with pytest.raises(ValueError, match="no tag"):
        I.unit_name("target", 3, 0.018, "u")
    assert I.record_name("setup", 1) == "exp07-todo3-setup_a100_a1"
    assert I.record_name("statecheck", 2) == "exp07-todo3-statecheck_a100_a2"
    assert I.record_name("drivecheck", 1, "cpu") == "exp07-todo3-drivecheck_cpu_a1"
    with pytest.raises(ValueError):
        I.record_name("setup", 1, "l4")
    rid = "exp07-todo3-statecheck_ns5_mu0950_b524288_lr0p018_s1_a100_r_a12"
    unit, att = I.parse_run_id(rid)
    assert att == 12 and I.role_of(rid) == "statecheck" and I.tag_of(unit) == "r" and I.lr_of(rid) == 0.018
    assert I.gpu_of(rid) == "a100" and I.batch_of(rid) == 524288 and I.line_of_name(rid) == 3
    assert I.is_training_name(rid) and not I.is_training_name("exp07-todo3-statecheck_a100_a2")
    rec = "exp07-todo3-statecheck_a100_a2"
    assert I.role_of(rec) == "statecheck" and I.lr_of(rec) is None and I.tag_of(rec) is None
    assert I.tag_of(I.unit_name("target", 1, 0.05)) is None and I.line_of_name(I.unit_name("target", 1, 0.05)) == 1
    assert I.parse_run_id("exp07-todo3-setup_a100_a01") is None and I.parse_run_id("exp07-todo2-det_a1") is None
    assert I.method("svd", 0.0) == "muonh_l8_d384_svd_mu0000" and I.method("ns5", 0.95) == "muonh_l8_d384_ns5_mu0950"


def test_01_g_the_process_arguments_pass_train_exp07s_parser():
    head = ["--runs", "runs.json", "--out-dir", "/content/exp07_runs"]
    for mode, det in (("normal", False), ("deterministic", True)):
        argv = I.process_args("target", mirror_dir="/content/drive/MyDrive/optim-cbs/exp07/todo3", mode=mode)
        assert argv == ["--resume-every", "none", "--state-every-minutes", "30", "--on-nonfinite", "stop_process",
                        "--mirror-dir", "/content/drive/MyDrive/optim-cbs/exp07/todo3"] + (["--deterministic"] * det)
        _, a = T.parse_args(head + argv)
        assert (a.resume_every, a.state_every_minutes, a.state_at_steps, a.on_nonfinite) == ("none", 30.0, None,
                                                                                            "stop_process")
        assert a.deterministic is det and a.mirror_dir == "/content/drive/MyDrive/optim-cbs/exp07/todo3"
        assert a.resume_from is None and a.resume_from_slots is None
    drive = "/content/drive/MyDrive/optim-cbs/exp07/todo3"
    for mode in (None, "normal", "deterministic"):  # rule H's mode is never statecheck's
        argv = I.process_args("statecheck", mirror_dir=drive, mode=mode)
        assert argv == ["--resume-every", "none", "--state-at-steps", "15,30,45", "--on-nonfinite", "stop_process",
                        "--deterministic", "--mirror-dir", drive]
        _, a = T.parse_args(head + argv)
        # the answer of 2026-12-24: statecheck copies to the same Drive folder as a target run (its r resumes there)
        target = I.process_args("target", mirror_dir=drive, mode="normal")
        assert a.mirror_dir == drive == target[target.index("--mirror-dir") + 1]
        assert (a.resume_every, a.state_every_minutes, a.state_at_steps) == ("none", None, [15, 30, 45])
        assert a.deterministic is True and a.on_nonfinite == "stop_process"
        _, a = T.parse_args(head + argv + ["--resume-from-slots", drive + "/x/resume"])  # statecheck's r resumes so
        assert a.resume_from_slots == drive + "/x/resume"
    with pytest.raises(ValueError, match="mode"):
        I.process_args("target", mirror_dir="/m", mode=None)
    with pytest.raises(ValueError):
        I.process_args("sweep", mirror_dir="/m")


def test_01_h_the_items_and_their_conditions():
    all_facts = dict(setup_here=True, statecheck_1to4=True, target3_complete=True, statecheck_5=True,
                     target2_complete=True)
    for item in I.ITEMS:
        assert I.prereq_problems(item, all_facts) == []
        assert I.prereq_problems(item, dict(all_facts, setup_here=False)) == [
            f"{item} waits until setup has passed in this runtime"]
    for item, key in (("target3", "statecheck_1to4"), ("trash", "target3_complete"), ("target2", "statecheck_5"),
                      ("target1", "target2_complete")):
        assert len(I.prereq_problems(item, dict(all_facts, **{key: False}))) == 1
        others = [i for i in I.ITEMS if i != item]
        assert all(I.prereq_problems(i, dict(all_facts, **{key: False})) == [] for i in others if
                   all(k != key for k, _ in I.PREREQS[i]))
    assert I.next_item([]) == "statecheck" and I.next_item(["statecheck", "target3"]) == "trash"
    assert I.next_item(list(I.ITEMS)) is None
    with pytest.raises(ValueError):
        I.prereq_problems("sweep3", all_facts)


# ----------------------------------------------------------------------------- test 2: stage 2's values

def summary(*, passed=True, chosen="qdwh", postcheck_passed=True, done_add=(), marks=None, **change):
    """A made-up summary of exp07_todo2_check.summarize's form (after_sweeps of todo2_run.after_sweeps's)."""
    marks = marks or {}
    s = dict(made_at="2026-12-25T01:00:00Z", all_passed=passed,
             done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck", *done_add]),
             after_sweeps=dict(
                 rule_E=dict(deltas={}, mean="0.001", radius="keep"),
                 recentered={str(line): dict(center=c, mark=marks.get(line), parabola=None, best=c)
                             for line, c in ((3, 0.02546), (2, 0.036), (1, 0.05091))},
                 rule_G=dict(radius="keep", runs=[], top_version="ewa0.999:keep", add_09995=True),
                 report_100m={}, items={"3": "sweep3", "2": "sweep2", "1": "sweep1"}, ewa65k="x"),
             rule_F=dict(value=dict(mult=0.5), detail={}, recomputed_same=True, recompute_error=None),
             rule_H=dict(value=dict(mode="deterministic", ratio_ok=True, method="m", method_raised=False), detail={},
                         recomputed_same=True, recompute_error=None),
             polar=dict(record="exp07-todo2-polar_a100_a1", chosen=chosen, reason="fastest"),
             postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", polar_impl=chosen,
                             passed=postcheck_passed, next=None, runs={})])
    for k, v in change.items():
        s[k] = v
    return json.loads(json.dumps(s))  # as read from the JSON file


def test_02_stage_2s_values_and_their_sources():
    v = I.stage2_values(summary())
    assert v["center"] == {3: 0.02546, 2: 0.036, 1: 0.05091} and v["mark"] == {3: None, 2: None, 1: None}
    assert (v["radius"], v["add_09995"], v["aux_mult"], v["mode"], v["polar_impl"]) == ("keep", True, 0.5,
                                                                                       "deterministic", "qdwh")
    assert v["marked"] == [] and v["versions"] == V9
    assert v["sources"] == {
        "center_3": "after_sweeps.recentered.3.center", "mark_3": "after_sweeps.recentered.3.mark",
        "center_2": "after_sweeps.recentered.2.center", "mark_2": "after_sweeps.recentered.2.mark",
        "center_1": "after_sweeps.recentered.1.center", "mark_1": "after_sweeps.recentered.1.mark",
        "radius": "after_sweeps.rule_E.radius", "add_09995": "after_sweeps.rule_G.add_09995",
        "aux_mult": "rule_F.value.mult", "mode": "rule_H.value.mode",
        "polar_impl": ["polar.chosen", "done", "postcheck[-1].passed"]}
    v = I.stage2_values(summary(marks={2: "端", 1: "隣の発散"}))
    assert v["marked"] == [dict(line=2, mark="端"), dict(line=1, mark="隣の発散")]
    with pytest.raises(ValueError, match="all_passed"):
        I.stage2_values(summary(passed=False))


def test_02_b_line_1s_polar_in_its_three_cases():
    assert I.stage2_values(summary())["polar_impl"] == "qdwh"  # chosen, and postcheck passed
    v = I.stage2_values(summary(postcheck_passed=False, done_add=["sweep1cur"]))  # postcheck failed: sweep1cur ran
    assert v["polar_impl"] is None and v["sources"]["polar_impl"] == ["polar.chosen", "done"]
    v = I.stage2_values(summary(chosen=None, postcheck=[]))  # no method chosen
    assert v["polar_impl"] is None
    assert I.stage2_values(summary(postcheck_passed=False))["polar_impl"] is None
    assert I.stage2_values(summary(postcheck=[]))["polar_impl"] is None  # chosen, no postcheck yet: not passed
    two = summary()
    two["postcheck"].insert(0, dict(two["postcheck"][0], passed=False))  # the last record counts
    assert I.stage2_values(two)["polar_impl"] == "qdwh"
    two["postcheck"].reverse()
    assert I.stage2_values(two)["polar_impl"] is None
    assert I.stage2_values(summary(postcheck_passed=None))["polar_impl"] is None


def test_02_c_a_missing_or_malformed_value_is_refused():
    def broken(fn):
        s = summary()
        fn(s)
        return s

    cases = [
        lambda s: s.pop("after_sweeps"),
        lambda s: s.__setitem__("after_sweeps", None),
        lambda s: s["after_sweeps"]["recentered"].pop("1"),
        lambda s: s["after_sweeps"]["recentered"]["2"].__setitem__("center", None),
        lambda s: s["after_sweeps"]["recentered"]["2"].__setitem__("center", "0.036"),
        lambda s: s["after_sweeps"]["recentered"]["2"].__setitem__("center", -0.036),
        lambda s: s["after_sweeps"]["recentered"]["3"].__setitem__("mark", "全部発散"),
        lambda s: s["after_sweeps"]["recentered"]["3"].__setitem__("mark", "edge"),
        lambda s: s["after_sweeps"]["rule_E"].__setitem__("radius", "both"),
        lambda s: s["after_sweeps"]["rule_G"].__setitem__("add_09995", "yes"),
        lambda s: s["after_sweeps"]["rule_G"].pop("add_09995"),
        lambda s: s["rule_F"].__setitem__("value", None),
        lambda s: s["rule_F"]["value"].__setitem__("mult", 3),
        lambda s: s["rule_F"]["value"].__setitem__("mult", True),
        lambda s: s["rule_H"]["value"].__setitem__("mode", "fast"),
        lambda s: s.__setitem__("polar", None),
        lambda s: s["polar"].__setitem__("chosen", "svd"),
        lambda s: s.__setitem__("done", "sweep1"),
        lambda s: s.__setitem__("postcheck", None),
        lambda s: s.pop("postcheck"),
        lambda s: s["postcheck"][-1].pop("passed"),
        lambda s: s.pop("all_passed"),
    ]
    for i, fn in enumerate(cases):
        with pytest.raises(ValueError):
            I.stage2_values(broken(fn))
        assert i >= 0


def test_02_d_the_latest_passing_summary_is_chosen():
    good, bad = summary(), summary(passed=False)
    items = [("todo2_20261224T230000Z.json", good), ("todo2_20261225T010000Z.json", dict(good, made_at="b")),
             ("todo2_20261225T020000Z.json", bad), ("todo2_20261225T030000Z_2.json", dict(good, made_at="c")),
             ("todo2_20261225T040000Z.md", dict(good, made_at="d")), ("todo1_20261226T000000Z.json", good)]
    name, chosen = I.choose_stage2_summary(items)
    assert name == "todo2_20261225T010000Z.json" and chosen["made_at"] == "b"
    in_folder = "check/todo2_20261226T000000Z.json"
    assert I.choose_stage2_summary([(in_folder, good)])[0] == in_folder
    assert I.choose_stage2_summary([("todo2_20261225T020000Z.json", bad)]) is None
    assert I.choose_stage2_summary([]) is None


# ----------------------------------------------------------------------------- tests 3 to 7: the rules

def row(step, kinds, losses, subset_m=4, t=None, versions=V8):
    vs = {v: (None if losses.get(v) is None else dict(class_sums=None, loss=losses[v], seconds=1.0)) for v in versions}
    return dict(step=step, tokens=step * I.B, kinds=kinds, subset_m=subset_m, versions=vs, train_time_s=t)


def finals(values):
    """Three complete runs whose last row has the given losses ({line: {version: loss}}), every other version 5.0."""
    return {line: dict(status="complete", rows=[row(763, ["final"], dict({v: 5.0 for v in V8}, **values[line]))])
            for line in (1, 2, 3)}


def test_03_rule_T():
    runs = finals({1: {"ewa0.99:keep": 3.95, "ewa0.995:keep": 3.95}, 2: {"raw": 3.9}, 3: {"ewa0.9:keep": 3.95}})
    t = R.target_loss(runs, V8)
    # line 1 and line 3 both give 3.95: the smaller number; in line 1 0.99 and 0.995 tie: the first in V
    assert t["L_star"] == "3.96" and t["L_star_float"] == 3.96 and t["line"] == 1
    assert t["lines"] == {1: dict(L="3.95", version="ewa0.99:keep"), 2: dict(L="3.9", version="raw"),
                          3: dict(L="3.95", version="ewa0.9:keep")}
    # decimal sums: 3.89389 + 0.01 is 3.90389, not float's 3.9038899999999996
    t = R.target_loss(finals({1: {"raw": 3.89389}, 2: {"raw": 3.8}, 3: {"raw": 3.7}}), V8)
    assert 3.89389 + 0.01 != 3.90389 and t["L_star"] == "3.90389" and t["L_star_float"] == 3.90389
    t = R.target_loss(finals({1: {"raw": 3.8938912345678901}, 2: {"raw": 3.0}, 3: {"raw": 3.0}}), V8)
    assert t["L_star"] == str(Decimal(repr(3.8938912345678901)) + Decimal("0.01"))  # not rounded
    # a run that is not complete: nothing
    runs = finals({1: {}, 2: {}, 3: {}})
    runs[2]["status"] = "interrupted"
    assert R.target_loss(runs, V8) is None
    # the last row: not the extra_val rows, not another subset, not another step
    runs = finals({1: {"raw": 3.9}, 2: {"raw": 3.9}, 3: {"raw": 3.9}})
    for line in (1, 2, 3):
        runs[line]["rows"] += [row(763, ["extra"], {v: 1.0 for v in V8}, subset_m=1),
                               row(763, ["final"], {v: 1.0 for v in V8}, subset_m=8),
                               row(762, ["final"], {v: 1.0 for v in V8})]
    assert R.target_loss(runs, V8)["L_star"] == "3.91"
    runs[3]["rows"].append(row(763, ["coarse", "final"], {v: 1.0 for v in V8}))
    with pytest.raises(ValueError, match="2 val rows"):
        R.target_loss(runs, V8)


def grid_run(per_version, versions=V8, extra=()):
    """A run with grid rows at 0, the coarse steps and 763, from per_version[v] = [loss at each of those steps]."""
    steps = [0, *I.COARSE_STEPS, 763]
    rows = []
    for i, s in enumerate(steps):
        kinds = ["initial"] if s == 0 else (["coarse"] if s != 763 else ["final"])
        rows.append(row(s, kinds, {v: per_version[v][i] for v in versions}, versions=versions))
    for s, losses in extra:
        rows.append(row(s, ["extra"], losses, subset_m=1, versions=versions))
    return dict(status="complete", rows=sorted(rows, key=lambda r: r["step"]))


def test_04_rule_E_follows_train_exp07s_crossing_step():
    rng = random.Random(12)
    for _ in range(500):
        n = rng.randint(0, 12)
        steps = sorted(rng.sample(range(0, 800), n))
        pts = [(s, rng.uniform(3.0, 5.0)) for s in steps]
        target = rng.uniform(2.9, 5.1)
        assert R.crossing_step(pts, target) == T.crossing_step(pts, target)
    steps = [0, *I.COARSE_STEPS, 763]
    per = {v: [10.0 - 6.5 * i / (len(steps) - 1) - 0.01 * j for i in range(len(steps))] for j, v in enumerate(V8)}
    runs = {line: grid_run(per) for line in (1, 2, 3)}
    e = R.tokens_to_target(runs, 4.0, V8)
    for line in (1, 2, 3):
        rows = runs[line]["rows"]
        assert e[line]["per_version"] == T.crossing_steps(rows, 4.0, V8)
        best = min(e[line]["per_version"].values())
        assert e[line]["S"] == best and e[line]["E"] == 524288 * best and e[line]["version"] == "ewa0.999:keep"


def test_04_b_rule_E_leaves_out_extra_rows_and_needs_a_point_below():
    steps = [0, *I.COARSE_STEPS, 763]
    flat = {v: [5.0] * len(steps) for v in V8}
    flat["raw"] = [5.0] * (len(steps) - 2) + [4.0, 3.5]  # 4.0 at step 611 is the target itself: not below
    # extra rows below the target before the crossing are not grid points
    runs = {line: grid_run(flat, extra=[(514, {"raw": 1.0}), (611, {"raw": 1.0})]) for line in (1, 2, 3)}
    runs[2] = grid_run({v: [5.0] * len(steps) for v in V8})  # never below
    e = R.tokens_to_target(runs, 4.0, V8)
    assert e[1]["S"] == 611 + (763 - 611) * (4.0 - 4.0) / (4.0 - 3.5) == 611.0 and e[1]["version"] == "raw"
    assert e[1]["per_version"]["raw"] == T.crossing_step([(s, x) for s, x in zip(steps, flat["raw"])], 4.0)
    assert e[2] == dict(S=None, E=None, version=None, per_version={v: None for v in V8})
    # equal S: the first in V
    same = {v: [5.0] * (len(steps) - 1) + [3.0] for v in V8}
    e = R.tokens_to_target({line: grid_run(same) for line in (1, 2, 3)}, 4.0, V8)
    assert e[3]["version"] == "raw" and len(set(e[3]["per_version"].values())) == 1
    # a null value (an EWA copy before W) is left out, as train_exp07.crossing_steps does
    nulls = {v: list(same[v]) for v in V8}
    nulls["ewa0.9:keep"][:3] = [None, None, None]
    run = grid_run(nulls)
    assert R.grid_points(run["rows"], "ewa0.9:keep")[0][0] == I.COARSE_STEPS[2 - 1 + 1]
    assert R.tokens_to_target({1: run, 2: run, 3: run}, 4.0, V8)[1]["per_version"] == T.crossing_steps(
        run["rows"], 4.0, V8)


def test_05_rule_C():
    def e(s1, s2, s3):
        return {1: dict(S=s1), 2: dict(S=s2), 3: dict(S=s3)}

    assert R.common_tokens(e(400.0, 300.0, 200.0)) == dict(steps=500, T_c=500 * 524288, S_max="400.0", line=1)
    assert R.common_tokens(e(100.0, 401.3, 401.3))["steps"] == 502 and R.common_tokens(e(1, 401.3, 401.3))["line"] == 2
    assert R.common_tokens(e(1.0, 2.0, 763.0)) == dict(steps=954, T_c=954 * 524288, S_max="763.0", line=3)
    assert R.common_tokens(e(1.0, 2.0, 763.2))["steps"] == 954  # 954.000 exactly: not rounded up
    assert R.common_tokens(e(611.0000000000001, 1.0, 1.0))["steps"] == 764
    assert R.common_tokens(e(8.0, 1.0, 1.0))["steps"] == 10 and R.common_tokens(e(8.1, 1.0, 1.0))["steps"] == 11
    with pytest.raises(ValueError, match="over 954"):
        R.common_tokens(e(1.0, 763.3, 1.0))  # 954.125: 955 steps
    with pytest.raises(ValueError, match="no S"):
        R.common_tokens(e(1.0, None, 1.0))


def class_sums_row(step, sums_by_version, versions):
    vs = {v: dict(class_sums=sums_by_version.get(v), loss=None, seconds=1.0) if v in sums_by_version else None
          for v in versions}
    return dict(step=step, tokens=step * I.B, kinds=["extra"], subset_m=1, versions=vs)


def whole_runs(seed):
    rng = random.Random(seed)
    runs = {}
    for line in (1, 2, 3):
        rows = []
        for s in R.F_RAW_STEPS:
            if s == 763:
                sums = {v: [rng.uniform(4.0e6, 4.4e6) for _ in range(8)] for v in V8}
            else:
                sums = {"raw": [rng.uniform(4.0e6, 4.4e6) for _ in range(8)]}
            rows.append(class_sums_row(s, sums, V8))
        rows.append(row(763, ["final"], {v: 4.0 for v in V8}))  # a subset row at 763: not the whole val's
        runs[line] = dict(status="complete", rows=rows)
    return runs


def test_06_rule_F_is_todo1_checks_computation():
    runs = whole_runs(3)
    f = R.full_val_diff(runs, V8)
    pooled = []
    for line in (1, 2, 3):
        last = R.whole_row(runs[line]["rows"], 763)
        for v in V8:
            cs = last["versions"][v]["class_sums"]
            assert f["last"][line][v] == dict(delta=str(K.part_loss(cs, 4) - K.part_loss(cs, 1)),
                                              L_full=str(K.part_loss(cs, 1)))
        ds = [K.part_loss(R.whole_row(runs[line]["rows"], s)["versions"]["raw"]["class_sums"], 4)
              - K.part_loss(R.whole_row(runs[line]["rows"], s)["versions"]["raw"]["class_sums"], 1)
              for s in (514, 560, 611, 666, 726, 763)]
        pooled += ds
        assert f["raw"][line]["deltas"] == [str(x) for x in ds]
        assert f["raw"][line]["sd"] == str(K.sd(ds)) and f["raw"][line]["mean"] == str(sum(ds, Decimal(0)) / 6)
    assert len(pooled) == 18 and f["pooled_sd"] == str(K.sd(pooled))
    mins = [min(K.part_loss(R.whole_row(runs[line]["rows"], 763)["versions"][v]["class_sums"], 1) for v in V8)
            for line in (1, 2, 3)]
    assert f["reference"] == str(max(mins) + Decimal("0.01"))
    assert (R.VAL_CLASS_SEQS, R.SEQ_LEN, R.VAL_CLASSES) == (K.VAL_CLASS_SEQS, K.SEQ_LEN, K.VAL_CLASSES)
    for xs in ([Decimal("0.1"), Decimal("0.3"), Decimal("0.35")], [Decimal(1), Decimal(1)]):
        assert R.sd(xs) == K.sd(xs)
    # the sequence count and seq_len are arguments (the tests' small val)
    cs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert R.part_loss(cs, 4, 2, 64) == Decimal(6) / (2 * 2 * 64)
    assert R.delta(cs, 2, 64) == (Decimal(6) / 256 - Decimal(36) / (8 * 2 * 64), Decimal(36) / (8 * 2 * 64))


def test_06_b_the_flag_is_over_0_001_not_at_it(monkeypatch):
    """The 18 Deltas set by hand (class_sums[0] names the point): deviations (3, -3, 1, -1, 0, 0) x 0.0005 give an sd
    of 0.001 exactly."""
    def runs_with(deltas):
        table = {}
        runs = {}
        for line in (1, 2, 3):
            rows = []
            for i, s in enumerate(R.F_RAW_STEPS):
                key = float(len(table) + 1)
                table[key] = deltas[line][i]
                sums = {v: [key] + [1.0] * 7 for v in (V8 if s == 763 else ["raw"])}
                rows.append(class_sums_row(s, sums, V8))
            runs[line] = dict(status="complete", rows=rows)
        return runs, table

    def fake_delta_for(table):
        def fake(cs, *a):
            return table.get(cs[0], Decimal(0)) if cs[0] in table else Decimal(0), Decimal(4)
        return fake

    at = [Decimal("0.0015"), Decimal("-0.0015"), Decimal("0.0005"), Decimal("-0.0005"), Decimal(0), Decimal(0)]
    for scale, over in ((Decimal(1), False), (Decimal("1.0000001"), True), (Decimal("0.5"), False)):
        deltas = {line: [x * scale for x in at] for line in (1, 2, 3)}
        runs, table = runs_with(deltas)
        monkeypatch.setattr(R, "delta", fake_delta_for(table))
        f = R.full_val_diff(runs, V8)
        assert f["sd_over"] is over, scale
        if scale == 1:
            assert all(Decimal(f["raw"][line]["sd"]) == Decimal("0.001") for line in (1, 2, 3))
    # the pooled sd alone over 0.001 (each run's small, their means apart)
    deltas = {1: [Decimal("0.002")] * 6, 2: [Decimal(0)] * 6, 3: [Decimal("-0.002")] * 6}
    runs, table = runs_with(deltas)
    monkeypatch.setattr(R, "delta", fake_delta_for(table))
    f = R.full_val_diff(runs, V8)
    assert all(Decimal(f["raw"][line]["sd"]) == 0 for line in (1, 2, 3)) and Decimal(f["pooled_sd"]) > Decimal("0.001")
    assert f["sd_over"] is True


def test_07_the_report_only_values():
    steps = [0, *I.COARSE_STEPS, 763]
    per = {v: [5.0] * len(steps) for v in V9}
    per["raw"] = [5.0] * (len(steps) - 3) + [4.55, 3.85, 3.8]  # crosses 3.9 between 432 and 611
    per["ewa0.9995:keep"] = list(per["raw"])  # ties with raw: gives the minimum, not the version recorded
    runs = {}
    for line in (1, 2, 3):
        run = grid_run(per, versions=V9)
        for r in run["rows"]:
            r["train_time_s"] = 2.0 * r["step"] + (0.5 if r["step"] == 763 else 0.0)
        runs[line] = run
    t = dict(L_star="3.9", L_star_float=3.9)
    e = R.tokens_to_target(runs, 3.9, V9)
    rep = R.report_only(runs, t, e, V9)
    assert rep["E"][1] == dict(E=e[1]["E"], S=e[1]["S"], version="raw")
    assert rep["tau_09995"][1] == dict(version="ewa0.9995:keep", S=e[1]["S"], gave_min=True, recorded=False)
    assert rep["line1_step_s"] == str((Decimal("1526.5") - Decimal("216.0")) / 655)
    # the point before the crossing is step 432, whose raw loss 4.55 is L* + 0.65 exactly: within
    assert rep["switch"][1] == dict(step=432, within=True, limit="4.55")
    per2 = {v: list(x) for v, x in per.items()}
    per2["raw"][-3] = per2["ewa0.9995:keep"][-3] = 4.550000000000001
    run2 = grid_run(per2, versions=V9)
    e2 = R.tokens_to_target({1: run2, 2: run2, 3: run2}, 3.9, V9)
    assert R.switch_margin(run2["rows"], e2[1]["version"], 3.9, "3.9") == (432, False)
    # 0.9995 alone the fastest: it gives the minimum and is the version recorded
    per3 = {v: list(x) for v, x in per.items()}
    per3["ewa0.9995:keep"][-3] = 3.85  # crosses between 306 and 432, before raw
    run3 = grid_run(per3, versions=V9)
    for r in run3["rows"]:
        r["train_time_s"] = float(r["step"])
    e3 = R.tokens_to_target({1: run3, 2: run3, 3: run3}, 3.9, V9)
    rep3 = R.report_only({1: run3, 2: run3, 3: run3}, t, e3, V9)
    assert rep3["tau_09995"][2] == dict(version="ewa0.9995:keep", S=e3[2]["S"], gave_min=True, recorded=True)
    assert rep3["line1_step_s"] == str((Decimal("763.0") - Decimal("108.0")) / 655) == "1.0"
    # no 0.9995 version in V: nothing to say
    run8 = grid_run({v: per[v] for v in V8})
    for r in run8["rows"]:
        r["train_time_s"] = float(r["step"])
    e8 = R.tokens_to_target({1: run8, 2: run8, 3: run8}, 3.9, V8)
    assert R.report_only({1: run8, 2: run8, 3: run8}, t, e8, V8)["tau_09995"] is None
    # a version that never goes below, or crosses at its first point: no point before it
    assert R.switch_margin(grid_run({v: [5.0] * len(steps) for v in V8})["rows"], "raw", 3.9, "3.9") == (None, None)
    assert R.switch_margin(grid_run({v: [3.0] * len(steps) for v in V8})["rows"], "raw", 3.9, "3.9") == (None, None)


# ----------------------------------------------------------------------------- test 8: the cost check

def test_08_the_cost_check():
    c = I.stage23_check("48.9", "0", [], 0)
    assert c["rows"] == [dict(item="prep", name=I.ROW_NAMES["prep"], units="2.08")] + [
        dict(item=i, name=I.ROW_NAMES[i], units=str(I.COST[i])) for i in I.ITEMS]
    assert c["total"] == "65.70" and c["ok"] is True and c["limit"] == "70"
    # exactly 70 goes on; 70.01 does not
    assert I.stage23_check("53.20", "0", [], 0) == dict(c, total="70.00", ok=True, stage2_used="53.20")
    assert I.stage23_check("53.21", "0", [], 0)["ok"] is False
    # after stage 3's first session the preparation row is 0 (a later session's is in what was used)
    c = I.stage23_check("50", "3.5", ["statecheck"], 2)
    assert c["rows"][0]["units"] == "0" and [r["item"] for r in c["rows"]] == ["prep", "target3", "trash", "target2",
                                                                              "target1"]
    assert Decimal(c["total"]) == Decimal("50") + Decimal("3.5") + Decimal("3.08") * 2 + Decimal("6.44")
    # a row stays whole until its item is done, whatever was used of it
    c = I.stage23_check("50", "9.9", ["statecheck", "target3", "trash", "target2"], 1)
    assert [(r["item"], r["units"]) for r in c["rows"]] == [("prep", "0"), ("target1", "6.44")]
    assert c["total"] == "66.34" and c["ok"] is True
    assert I.stage23_check(Decimal("60"), 3.57, list(I.ITEMS), 1)["total"] == "63.57"
    with pytest.raises(ValueError):
        I.stage23_check("1", "1", ["sweep3"], 0)
    with pytest.raises(ValueError):
        I.stage23_check("1", "1", [], -1)
