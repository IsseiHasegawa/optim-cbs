"""exp07 part 14a, commit 30 (the request of 2026-12-25, sec. 7.1 items 1, 3, 5 and 6): the standard-library modules
exp07_group_rules.py, todo4_items.py and todo4_rules.py. CPU only, no GPU, no network; nothing trains here.

Test 1 loads the three modules in a new process and checks that torch is not imported. The functions moved from
exp07_group.py to exp07_group_rules.py are compared with commit 29's exp07_group.py (git show, nothing written in the
tree) as source text. The stopping check is compared with exp07_group.line3_check on records written by hand (the
helpers of test_exp07_part3.py are copied, not imported). The cost rule is compared with numbers worked out by hand
in the comments. This file imports no other part's test file.
"""
import ast
import copy
import importlib.util
import json
import math
import re
import subprocess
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
BASE_COMMIT = "63a8bfc"  # commit 29
GROUP_BEFORE_SHA256 = "45295faba3941b0213a068a109e32d8c9fdd3f7c5db397ba95edb1d5950b8540"  # exp07_group.py there


def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("exp07_group", "exp07_part14a_rules_group")
T, C = G.T, G.C
RU = sys.modules["exp07_group_rules"]  # the one module exp07_group, todo4_items and todo4_rules share
R4 = _load("todo4_rules", "exp07_part14a_rules_todo4_rules")
I4 = R4.I4
INF = math.inf


# ----------------------------------------------------------------------------- 1: the standard library only

def test_01_the_three_modules_import_no_torch():
    code = ("import importlib.util, sys\n"
            "from pathlib import Path\n"
            f"EXP = Path({str(EXP)!r})\n"
            "for name in ('exp07_group_rules', 'todo4_items', 'todo4_rules'):\n"
            "    spec = importlib.util.spec_from_file_location('p14a_' + name, EXP / (name + '.py'))\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    sys.modules[spec.name] = mod\n"
            "    spec.loader.exec_module(mod)\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy')))\n")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_01_b_exp07_group_todo4_items_and_todo4_rules_share_one_rules_module():
    assert G.RU is RU and R4.RU is RU and G.adaptive_matches is RU.adaptive_matches and G.sweep is RU.sweep
    assert G.best_point is RU.best_point and G.adaptive_walk is RU.adaptive_walk and G.INF is RU.INF
    assert G.ALL_ORDER is RU.ALL_ORDER and R4.D is RU.D


# ----------------------------------------------------------------------------- 3: exp07_group_rules

@pytest.fixture(scope="module")
def group_c29():
    src = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show",
                          f"{BASE_COMMIT}:experiments/exp07_colab_abcd/exp07_group.py"],
                         capture_output=True, check=True).stdout
    import hashlib
    assert hashlib.sha256(src).hexdigest() == GROUP_BEFORE_SHA256
    return src.decode()


def _defs(src):
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.get_source_segment(src, node)
    return out


@pytest.mark.parametrize("name", ["INF", "ALL_ORDER", "best_point", "sweep", "adaptive_walk"])
def test_03_the_moved_functions_are_commit_29s_text(group_c29, name):
    old, new = _defs(group_c29), _defs((EXP / "exp07_group_rules.py").read_text())
    assert new[name] == old[name]
    assert name not in _defs((EXP / "exp07_group.py").read_text()) or name in ("INF", "ALL_ORDER")


def R(table):
    return {p: (INF if s is None else float(s), None if s is None else "raw", f"r{p}") for p, s in table.items()}


def one(table, gid="l3_b65536", batch=65536):
    return dict(group=dict(group_id=gid, batch_tokens=batch), points=R(table))


# the walk from 4 and 5: 4 is better, so 3, then 2 (worse than 3): it selects 3 with S 90
WALK3 = {1: 130, 2: 95, 3: 90, 4: 100, 5: 120, 6: 125, 7: 140, 8: 150}


def test_03_adaptive_matches_the_same_point():
    res = RU.adaptive_matches([one(WALK3)])
    assert res["matches"] is True and res["factor"] == "1.03"
    x = res["per_batch"][0]
    assert x == dict(group_id="l3_b65536", batch_tokens=65536, least_point=3, least_S=90.0, adaptive_point=3,
                     adaptive_S=90.0, ratio="1", within=True, same=True,
                     why="the adaptive rule runs [2, 3, 4, 5] and selects 3")


def test_03_another_point_within_1_03():
    x = RU.adaptive_matches([one({**WALK3, 8: 88})])  # 90 / 88 = 1.0227...
    p = x["per_batch"][0]
    assert x["matches"] is True and p["same"] is False and p["within"] is True and p["least_point"] == 8
    assert p["adaptive_point"] == 3 and Decimal(p["ratio"]) == Decimal("90.0") / Decimal("88.0")


def test_03_over_1_03_and_exactly_1_03():
    over = RU.adaptive_matches([one({**WALK3, 8: 87.3})])  # 90 / 87.3 = 1.0309... > 1.03
    assert over["matches"] is False and over["per_batch"][0]["within"] is False
    # 103 against 100: 1.03 x 100 = 103 exactly, which passes
    exact = RU.adaptive_matches([one({1: 130, 2: 105, 3: 103, 4: 110, 5: 120, 6: 125, 7: 140, 8: 100})])
    p = exact["per_batch"][0]
    assert exact["matches"] is True and p["within"] is True and p["ratio"] == "1.03" and p["adaptive_point"] == 3
    just_over = RU.adaptive_matches([one({1: 130, 2: 105, 3: 103.00000000000001, 4: 110, 5: 120, 6: 125, 7: 140,
                                          8: 100})])
    assert just_over["matches"] is False


def test_03_an_outer_point_is_the_least():
    # line 3 ran 0 and -1 since 1 was the best of the 8; the walk goes down to them and selects 0
    pts = {-1: 82, 0: 80, 1: 85, 2: 90, 3: 95, 4: 100, 5: 110, 6: 120, 7: 130, 8: 140}
    p = RU.adaptive_matches([one(pts)])["per_batch"][0]
    assert p["least_point"] == 0 and p["adaptive_point"] == 0 and p["same"] and p["within"]
    # the least is outer (9) but the walk stops at 3 inside, 90 / 85 = 1.0588 > 1.03
    pts = {**WALK3, 8: 86, 9: 85, 10: 87}
    p = RU.adaptive_matches([one(pts)])["per_batch"][0]
    assert p["least_point"] == 9 and p["adaptive_point"] == 3 and p["within"] is False


def test_03_a_walk_that_needs_a_point_the_group_did_not_run():
    # from 4 the walk goes down to 1 and asks for 0, which line 3 did not run (its best of the 8 was 8, so it ran 9)
    pts = {1: 95, 2: 100, 3: 105, 4: 110, 5: 115, 6: 120, 7: 90, 8: 80, 9: 85}
    p = RU.adaptive_matches([one(pts)])["per_batch"][0]
    assert p["adaptive_point"] is None and p["adaptive_S"] is None and p["within"] is False and p["ratio"] is None
    assert p["why"] == "the adaptive rule asks for point 0, which this group did not run" and p["least_point"] == 8


def test_03_rule_3_and_nothing_reached():
    p = RU.adaptive_matches([one({1: 90, 2: 95, 3: 100, 4: None, 5: None, 6: None, 7: None, 8: None})])["per_batch"][0]
    assert p["adaptive_point"] is None and p["within"] is False and p["least_point"] == 1
    assert p["why"] == "rule 3: points 4 and 5 both did not reach the target (adaptive)"
    nothing = RU.adaptive_matches([one({p: None for p in range(1, 9)})])
    p = nothing["per_batch"][0]
    assert nothing["matches"] is False and p["least_S"] is None and p["within"] is False
    assert p["why"].startswith("no point of the group reached the target (least S is not finite); rule 3")
    json.dumps(nothing, allow_nan=False)


def test_03_matches_needs_every_group():
    groups = [one(WALK3, f"g{b}", b) for b in (65536, 131072, 262144)]
    assert RU.adaptive_matches(groups)["matches"] is True
    groups.append(one({**WALK3, 8: 80}, "g524288", 524288))
    res = RU.adaptive_matches(groups)
    assert res["matches"] is False and [x["within"] for x in res["per_batch"]] == [True, True, True, False]


def test_03_first_check():
    assert RU.first_check(R({4: 100}), 100.0) is None and RU.first_check(R({5: 100, 3: 90}), 100.0) is None
    one_inf = RU.first_check(R({4: None, 5: 100, 3: 50}), 100.0)
    assert one_inf == dict(points={"4": None, "5": 100.0}, run_ids={"4": "r4", "5": "r5"}, S_min=100.0, S_ref=100.0,
                           ratio="1", lo="0.85", hi="1.15", passed=True)
    both = RU.first_check(R({4: None, 5: None}), 100.0)
    assert both["S_min"] is None and both["ratio"] is None and both["passed"] is False
    json.dumps(both, allow_nan=False)
    for s, ok in ((850.0, True), (1150.0, True), (849.9999999999999, False), (1150.0000000000002, False),
                  (1000.0, True), (600.0, False), (2000.0, False)):
        res = RU.first_check(R({4: s, 5: 2 * s}), 1000.0)
        assert res["passed"] is ok and res["S_min"] == s, s
    assert RU.first_check(R({4: 1200, 5: 1149}), 1000.0)["S_min"] == 1149.0  # the smaller of the two
    for bad in (0, -1.0, INF, math.nan, True, None, "1"):
        with pytest.raises(ValueError, match="S_ref .* is not a positive finite number"):
            RU.first_check(R({4: 1, 5: 1}), bad)


# ----------------------------------------------------------------------------- 5: todo4_items

def stage2_summary(*, mode="normal", chosen="ns_converged", radius="keep", add=True, mult=1.0):
    """A made-up stage-2 summary of exp07_todo2_check.summarize's form (as test_exp07_part13a.summary)."""
    centers = {3: 0.0123, 2: 0.0456, 1: 0.0789}
    return dict(made_at="2026-12-25T01:00:00Z", all_passed=True, units_used="30",
                done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]),
                after_sweeps=dict(rule_E=dict(deltas={}, mean="0.001", radius=radius),
                                  recentered={str(line): dict(center=c, mark=None, parabola=None, best=c)
                                              for line, c in centers.items()},
                                  rule_G=dict(radius=radius, runs=[], top_version="ewa0.9:keep", add_09995=add)),
                rule_F=dict(value=dict(mult=mult)), rule_H=dict(value=dict(mode=mode)),
                polar=dict(record="exp07-todo2-polar_a100_a1", chosen=chosen, reason="fastest"),
                postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", passed=True)])


def source(file, path):
    """A value's source as the tools record it: {"file": ..., "key": ...}. Built here so that no line of the tests
    reads key="<a long dotted path>", which the pre-commit secret scan takes for a key."""
    return dict(file=file, key=path)


S_REF = 612.25
T_C_STEPS = 700


def stage3_summary(s=S_REF):
    return dict(all_passed=True, decisions=dict(computed=dict(e={"3": dict(S=s), "2": dict(S=650.0)})))


def target_doc(l_star="3.91234", l_float=3.91234):
    return dict(name="target", value=dict(L_star=l_star, L_star_float=l_float))


def common_doc(t_c=524288 * T_C_STEPS, steps=T_C_STEPS, e3=S_REF):
    return dict(name="common_tokens", value=dict(C=dict(T_c=t_c, steps=steps), E={"3": dict(S=e3)}))


def values(**kw):
    return I4.production_values(stage2_summary(**kw), stage3_summary(), target_doc(), common_doc())


def test_05_constants():
    assert I4.GROUP == "exp07-todo4" and I4.PREFIX == "exp07-todo4-" and I4.LINE_ORDER == (3, 2, 1)
    assert I4.LINES == {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}
    assert I4.BASE_BATCHES == (524288, 65536, 262144, 131072) and (I4.ADD_HIGH, I4.ADD_LOW) == (1048576, 32768)
    assert (I4.TOKEN_CAP, I4.TOKEN_CAP_HIGH, I4.MBS, I4.MBS_LOW) == (800_000_000, 1_600_000_000, 64, 32)
    assert (I4.VAL_SUBSET_M, I4.VAL_MBS, I4.FINE_MARGIN, I4.WARMUP_STEPS) == (4, 64, 0.30, 0)
    assert (I4.SEED1, I4.SEED2, I4.GPU, I4.STATE_MINUTES, I4.AUX_MULTS) == (1, 2, "a100", 30, (0.5, 2.0))
    assert I4.AUX_ALWAYS == ((3, 65536), (3, 524288), (3, 1048576)) and I4.FIRST_CHECK_GROUP == (3, 524288)
    assert I4.UNITS_LIMIT == Decimal("340") and I4.DISK_MIN_BYTES == 40 * 10**9
    assert I4.DRIVE_LIMIT_BYTES == G.DRIVE_LIMIT_BYTES == 350 * 10**9 == R4.DRIVE_LIMIT_BYTES


def test_05_the_input_files_of_stages_2_and_3_are_todo3_md_results():
    text = (EXP / "todo" / "todo3.md").read_text()
    results = text[text.index("\n## 結果"):]
    for name in ("stage2_summary", "stage3_summary", "target", "common_tokens"):
        assert I4.INPUT_FILES[name]["sha256"] in results, name
        assert Path(I4.INPUT_FILES[name]["path"]).name in results, name
    assert sorted(I4.INPUT_FILES) == ["common_tokens", "cost_table", "stage2_summary", "stage3_summary", "target"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", x["sha256"]) for x in I4.INPUT_FILES.values())


def test_05_names_round_trip_with_exp07_group():
    v = values()
    assert I4.group_id(3, 524288) == "exp07-todo4-l3_b524288" and I4.group_id(1, 32768) == "exp07-todo4-l1_b32768"
    for bad in ((4, 524288), (3, 4096), (0, 65536)):
        with pytest.raises(ValueError):
            I4.group_id(*bad)
    for line in (1, 2, 3):
        for b in I4.ALL_BATCHES:
            g = I4.group_json(line, b, v, aux_worked=True, point_rule=None if line == 3 else "adaptive",
                              data_dir="/d", reserved_files="/r.json")
            for p, seed, aux, att in ((-1, 1, 1.0, 1), (4, 2, 0.5, 7), (10, 2, 2.0, 99)):
                lr = G.point_lr(g, p)
                rid = G.run_id(g, lr=lr, seed=seed, aux=aux, attempt=att)
                assert rid.startswith("exp07-todo4-")
                assert I4.parse_run_id(rid) == dict(polar=I4.LINES[line][0], mu4=G.mu4(I4.LINES[line][1]), batch=b,
                                                    lr=G.num4(lr), seed=seed, gpu="a100", aux=G.num4(aux),
                                                    attempt=att)
    for other in ("exp07-todo3-ns5_mu0950_b524288_lr0p01800_s1_a100_x1p000_a1", "exp07-todo4-l3_b524288",
                  "exp07-todo4-ns5_mu0950_b524288_lr0p01800_s1_a100_x1p000_a1_extra",
                  "exp07-todo4-ns5_mu950_b524288_lr0p01800_s1_a100_x1p000_a1", None, 5):
        assert I4.parse_run_id(other) is None


def test_05_the_longest_run_id_is_within_64_characters():
    longest = ""
    centers = sorted({0.001 * 1.07 ** k for k in range(200) if 0.001 * 1.07 ** k <= 0.5} | {0.001, 0.5, 0.00123456,
                                                                                          0.0998765})
    for mult in (0.5, 1.0, 2.0):
        for c in centers:
            v = dict(values(mult=mult), center={1: c, 2: c, 3: c})
            for line in (1, 2, 3):
                for b in I4.ALL_BATCHES:
                    g = I4.group_json(line, b, v, aux_worked=True, point_rule=None if line == 3 else "all",
                                      data_dir="/d", reserved_files="/r.json")
                    for p in range(-1, 11):
                        lr = G.point_lr(g, p)
                        for seed in (1, 2):
                            for aux in [mult] + [mult * m for m in I4.AUX_MULTS]:
                                rid = G.run_id(g, lr=lr, seed=seed, aux=aux, attempt=99)
                                if len(rid) > len(longest):
                                    longest = rid
    print(f"MEASURED the longest run_id ({len(longest)} characters): {longest}")
    assert len(longest) <= 64 and I4.parse_run_id(longest) is not None


def test_05_lr_points():
    for c in (0.001, 0.0123, 0.5):
        pts = I4.lr_points(c)
        assert len(pts) == 8
        for a, b in zip(pts, pts[1:]):
            assert b / a == pytest.approx(math.sqrt(2), rel=1e-14)
        assert math.sqrt(pts[3] * pts[4]) == pytest.approx(c, rel=1e-15)
        assert pts[0] == c * 2 ** (-3.5 / 2) and pts[7] == c * 2 ** (3.5 / 2)
    for bad in (0, -0.1, INF, math.nan, True, None):
        with pytest.raises(ValueError, match="is not a positive number"):
            I4.lr_points(bad)


def test_05_production_values_and_their_sources():
    v = values()
    assert v["center"] == {3: 0.0123, 2: 0.0456, 1: 0.0789} and v["mark"] == {3: None, 2: None, 1: None}
    assert v["radius"] == "keep" and v["add_09995"] is True and v["aux_mult"] == 1.0 and v["mode"] == "normal"
    assert v["polar_impl"] == "ns_converged" and v["ewa_taus"][-1] == 0.9995 and len(v["versions"]) == 9
    assert v["versions"][0] == "raw" and all(x.endswith(":keep") for x in v["versions"][1:])
    assert v["L_star"] == "3.91234" and v["target_loss"] == 3.91234 and v["T_c"] == 524288 * 700
    assert v["T_c_steps"] == 700 and v["S_ref"] == S_REF
    src = v["sources"]
    assert src["L_star"] == source("todo3/decisions/target.json", "value.L_star")
    assert src["T_c"] == source("todo3/decisions/common_tokens.json", "value.C.T_c")
    assert src["S_ref"] == source("todo3/check/todo3_20261225T071523Z.json", "decisions.computed.e.3.S")
    assert src["center_3"] == source("todo2/check/todo2_20261225T023521Z.json", "after_sweeps.recentered.3.center")
    assert src["mode"]["key"] == "rule_H.value.mode"
    json.dumps(v, allow_nan=False)
    assert I4.production_values(stage2_summary(chosen=None), stage3_summary(), target_doc(),
                                common_doc())["polar_impl"] is None


@pytest.mark.parametrize("args, match", [
    ((stage2_summary(mode="deterministic"), stage3_summary(), target_doc(), common_doc()),
     r"todo2/check/todo2_20261225T023521Z.json: rule_H.value.mode is 'deterministic', not normal"),
    ((stage2_summary(), stage3_summary(612.5), target_doc(), common_doc()),
     r"todo3/check/todo3_20261225T071523Z.json: decisions.computed.e.3.S 612.5 is not "
     r"todo3/decisions/common_tokens.json's value.E.3.S 612.25"),
    ((stage2_summary(), stage3_summary(), target_doc(), common_doc(t_c=524288 * 700 + 1)),
     r"todo3/decisions/common_tokens.json: value.C.T_c 367001601 is not 524288 x value.C.steps 700"),
    ((stage2_summary(), stage3_summary(), target_doc(), common_doc(steps=699)),
     r"value.C.T_c 367001600 is not 524288 x value.C.steps 699"),
    ((stage2_summary(), stage3_summary(), target_doc(l_float=3.91235), common_doc()),
     r"todo3/decisions/target.json: float\(value.L_star\) 3.91234 is not value.L_star_float 3.91235"),
    ((stage2_summary(), stage3_summary(), target_doc(l_star=3.91234), common_doc()),
     r"value.L_star 3.91234 is not a string"),
    ((stage2_summary(), dict(all_passed=True, decisions={}), target_doc(), common_doc()),
     r"todo3/check/todo3_20261225T071523Z.json: no decisions.computed.e.3.S"),
    ((stage2_summary(), stage3_summary(), dict(name="target", value={}), common_doc()),
     r"todo3/decisions/target.json: no value.L_star"),
    ((stage2_summary(), stage3_summary(), target_doc(), dict(common_doc(), name="target")),
     r"common_tokens.json: name is 'target', not common_tokens"),
    ((dict(stage2_summary(), all_passed=False), stage3_summary(), target_doc(), common_doc()),
     r"todo2/check/todo2_20261225T023521Z.json: the summary's all_passed is not true"),
])
def test_05_production_values_refuses(args, match):
    with pytest.raises(ValueError, match=match):
        I4.production_values(*args)


def test_05_group_json_for_every_line_and_batch():
    v = values()
    lr = {line: I4.lr_points(v["center"][line]) for line in (1, 2, 3)}
    for aux_worked in (False, True):
        for line in (1, 2, 3):
            for b in I4.ALL_BATCHES:
                rule = "all" if line == 3 else ("adaptive" if b != 32768 else "all")
                g = I4.group_json(line, b, v, aux_worked=aux_worked, point_rule=None if line == 3 else rule,
                                  data_dir="/data/fw", reserved_files="/data/reserved.json")
                aux = (line, b) in I4.AUX_ALWAYS or aux_worked
                want = dict(group_id=f"exp07-todo4-l{line}_b{b}", polar=I4.LINES[line][0], mu=I4.LINES[line][1],
                            batch_tokens=b, microbatch_seqs=32 if b == 32768 else 64, gpu_kind="a100",
                            lr_points=lr[line], point_rule=rule, select_versions=v["versions"],
                            token_cap=1_600_000_000 if b == 1048576 else 800_000_000, seed1=1, seed2=2,
                            seed2_common_tokens=v["T_c"] if line == 3 or b == 262144 else None,
                            after_selection=[0.5, 2.0] if aux else [], cap_after_selection=True,
                            on_interrupted="resume", run_id_format=I4.RUN_ID_FORMAT,
                            run_template=dict(aux_mult=1.0, warmup_steps=0, data_dir="/data/fw",
                                              reserved_files="/data/reserved.json", ewa_taus=v["ewa_taus"],
                                              ewa_radius=["keep"], val_subset_m=4, val_microbatch_seqs=64,
                                              val_grid="grid", target_loss=3.91234, fine_margin=0.30,
                                              **({"polar_impl": "ns_converged"} if line == 1 else {})))
                if line in (1, 2):
                    want["line3_groups"] = ["exp07-todo4-l3_b65536", "exp07-todo4-l3_b131072",
                                            "exp07-todo4-l3_b262144", "exp07-todo4-l3_b524288"]
                assert g == want, (line, b)
                gc = G.check_group(copy.deepcopy(g))  # the real sizes (seq_len 1024, val 1,280 sequences a class)
                assert gc["group_id"] == g["group_id"]
                if g["seed2_common_tokens"] is not None:
                    assert G.seed2_common_step(gc) == math.ceil(v["T_c"] / b)
    assert "polar_impl" not in I4.group_json(1, 65536, values(chosen=None), aux_worked=False, point_rule="all",
                                             data_dir="/d", reserved_files="/r")["run_template"]
    for line, rule in ((3, "adaptive"), (2, None), (1, "some")):
        with pytest.raises(ValueError, match="point_rule"):
            I4.group_json(line, 65536, v, aux_worked=False, point_rule=rule, data_dir="/d", reserved_files="/r")
    with pytest.raises(ValueError, match="is not one of"):
        I4.group_json(3, 4096, v, aux_worked=False, point_rule=None, data_dir="/d", reserved_files="/r")


def test_05_process_inputs():
    src = source("todo3/check/todo3_20261225T071523Z.json", "decisions.computed.e.3.S")
    x = I4.process_inputs(3, 524288, drive_usage_bytes=12, drive_read_at="2026-12-25T18:00:00Z", S_ref=S_REF,
                          S_ref_source=src)
    assert x == dict(drive_usage_bytes=12, drive_read_at="2026-12-25T18:00:00Z",
                     first_check=dict(S_ref=S_REF, source=src))
    assert G.check_inputs(json.loads(json.dumps(x))) == x
    for line in (1, 2, 3):
        for b in I4.ALL_BATCHES:
            if (line, b) == (3, 524288):
                with pytest.raises(ValueError, match="has the first check"):
                    I4.process_inputs(line, b, drive_usage_bytes=0, drive_read_at="t")
                continue
            y = I4.process_inputs(line, b, drive_usage_bytes=0, drive_read_at="t")
            assert y["first_check"] is None and G.check_inputs(y) == y
            with pytest.raises(ValueError, match="has no first check"):
                I4.process_inputs(line, b, drive_usage_bytes=0, drive_read_at="t", S_ref=S_REF, S_ref_source=src)
    for kw in (dict(drive_usage_bytes=-1), dict(drive_usage_bytes=True), dict(drive_usage_bytes=1.0),
               dict(drive_read_at="")):
        with pytest.raises(ValueError):
            I4.process_inputs(2, 65536, **dict(dict(drive_usage_bytes=0, drive_read_at="t"), **kw))


# a made-up cost table; the numbers are the ones the cost rule's hand computations below use
BASE_UNITS = {32768: 9, 65536: 6, 131072: 5, 262144: 4, 524288: 3, 1048576: 8}


def cost_obj():
    groups = []
    for b, u in BASE_UNITS.items():
        groups.append(dict(line=3, batch=b, variant="eight", units=u, runs=10))
        groups.append(dict(line=2, batch=b, variant="eight", units=u, runs=10))
        groups.append(dict(line=2, batch=b, variant="adaptive", units=u / 2, runs=5))
        groups.append(dict(line=1, batch=b, variant="eight", units=2 * u, runs=10))
        groups.append(dict(line=1, batch=b, variant="adaptive", units=u, runs=5))
    aux = [dict(line=line, batch=b, units={3: 1, 2: 0.5, 1: 1.5}[line], runs=2) for line in (1, 2, 3)
           for b in BASE_UNITS]
    return dict(schema="exp07_todo4_cost_table/v1", made="2026-12-25", scenario="central", unit_rate_per_hour=7.52,
                groups=groups, aux=aux, aux_always=[[3, 1048576], [3, 65536], [3, 524288]],
                figB_estimates=[dict(name="main_262144", units=2.5), dict(name="line3_65536_seed2", units=1.25)],
                session_prep=dict(units_per_session=0.75, expected_sessions=10, hours_per_session_assumed=3),
                outside_sessions_units_per_session=0.1, notes=["not read"])


def test_05_read_cost_table():
    t = I4.read_cost_table(cost_obj())
    assert len(t["groups"]) == 30 and len(t["aux"]) == 18
    assert t["groups"][(2, 32768, "adaptive")] == dict(units=Decimal("4.5"), runs=5)
    assert t["groups"][(3, 1048576, "eight")]["units"] == Decimal("8.0") and t["aux"][(2, 65536)]["units"] == \
        Decimal("0.5")
    assert sorted(t["aux_always"]) == sorted(I4.AUX_ALWAYS) and t["figB"] == {"main_262144": Decimal("2.5"),
                                                                              "line3_65536_seed2": Decimal("1.25")}
    assert t["session_prep"]["units_per_session"] == Decimal("0.75") and t["session_prep"]["expected_sessions"] == 10
    assert t["outside_sessions_units_per_session"] == Decimal("0.1")


def _bad(change):
    obj = cost_obj()
    change(obj)
    with pytest.raises(ValueError, match="cost table"):
        I4.read_cost_table(obj)


@pytest.mark.parametrize("change", [
    lambda o: o.update(schema="exp07_todo4_cost_table/v2"),
    lambda o: o["groups"].pop(),                                                   # a row missing
    lambda o: o["groups"].append(dict(o["groups"][0])),                            # a row twice
    lambda o: o["groups"].__setitem__(0, dict(o["groups"][0], variant="adaptive")),  # line 3 adaptive (and 29 rows)
    lambda o: o["groups"].__setitem__(1, dict(o["groups"][1], batch=4096)),
    lambda o: o["groups"][0].pop("runs"),                                          # another form
    lambda o: o["groups"][0].update(units=-0.5),                                   # a negative number
    lambda o: o["groups"][0].update(units=float("inf")),
    lambda o: o["groups"][0].update(units="3"),
    lambda o: o["groups"][0].update(runs=-1),
    lambda o: o["aux"].pop(),
    lambda o: o["aux"].append(dict(o["aux"][0])),
    lambda o: o["aux"][0].update(runs=3),
    lambda o: o["aux"][0].update(units=-1),
    lambda o: o.update(aux_always=[[3, 65536], [3, 524288]]),
    lambda o: o.update(aux_always=[[3, 65536], [3, 524288], [2, 1048576]]),
    lambda o: o.update(aux_always=[[3, 65536], [3, 524288], [3, 1048576], [3, 1048576]]),
    lambda o: o["figB_estimates"].pop(),
    lambda o: o["figB_estimates"].append(dict(name="main_262144", units=1)),
    lambda o: o["figB_estimates"].__setitem__(0, dict(name="other", units=1)),
    lambda o: o["figB_estimates"][0].update(units=-2),
    lambda o: o["session_prep"].update(units_per_session=-0.1),
    lambda o: o["session_prep"].update(expected_sessions=2.5),
    lambda o: o["session_prep"].pop("hours_per_session_assumed"),
    lambda o: o.update(outside_sessions_units_per_session=-1),
    lambda o: o.pop("outside_sessions_units_per_session"),
])
def test_05_read_cost_table_refuses(change):
    _bad(change)


# ----------------------------------------------------------------------------- 6: todo4_rules

# records written by hand (test_exp07_part3.py's helpers, copied): a run folder per decided run on the "mirror"
TARGET = 3.5
VERSIONS = ["raw", "ewa0.9:restore"]
TPL = dict(aux_mult=1.0, warmup_steps=0, data_dir="/d", reserved_files="/r.json", ewa_taus=[0.9],
           ewa_radius=["restore"], val_subset_m=8, val_microbatch_seqs=64, val_grid="grid", target_loss=TARGET,
           fine_margin=0.1)
LR = [0.018 * 2 ** ((k - 3.5) / 2) for k in range(8)]


def hand_group(batch, line=3, **kw):
    g = dict(group_id=f"l{line}_b{batch}", polar="ns5", mu=0.95 if line == 3 else 0.0, batch_tokens=batch,
             microbatch_seqs=64, gpu_kind="a100", lr_points=list(LR), point_rule="all", select_versions=list(VERSIONS),
             token_cap=800_000_000, seed1=1, seed2=2, seed2_common_tokens=None, after_selection=[],
             cap_after_selection=True, on_interrupted="restart", run_template=dict(TPL),
             run_id_format="t-{polar}_mu{mu4}_b{batch}_lr{lr}_s{seed}_{gpu}_x{aux}_a{attempt}")
    if line in (1, 2):
        g["line3_groups"] = [f"l3_b{b}" for b in (65536, 131072, 262144, 524288)]
    g.update(kw)
    return g


def version_rows(versions_s, target, last_step):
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


def finish(mirror, run, outcome):
    run = T.validate_run(run)
    d = Path(mirror) / run["run_id"]
    d.mkdir(parents=True)
    per = {v: outcome for v in run["stop_versions"]}
    rows = version_rows(per, run["target_loss"], run["max_steps"])
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    end = dict(run_id=run["run_id"], status="complete", S=T.crossing_steps(rows, run["target_loss"],
                                                                         run["stop_versions"]))
    (d / "end.json").write_text(json.dumps(end))


def drive_group(mirror, g, S):
    """The planner on records written by hand until it stops; S[point] (None: not reached), seed 2 one more than
    the least. state.json is written with its result, as the entry does."""
    gc = G.check_group(copy.deepcopy(g))
    gdir = G.group_dir(mirror, g["group_id"])
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "group.json").write_text(json.dumps(g))
    for _ in range(40):
        att = G.rebuild(gc, mirror)
        d = G.plan(gc, att)
        if d["kind"] != "run":
            G.write_state(gdir, gc, d["state"], d["reason"], marks=d["marks"], selected=d["selected"],
                          result=G.result_of(gc, att, d))
            return gc, d
        G.record_decision(gc, mirror, d, process="test")
        s = S.get(d["point"]) if d["role"] == "point" else min(x for x in S.values() if x) + 1
        finish(mirror, d["run"], s)
    raise AssertionError("the planner did not stop")


@pytest.mark.parametrize("tables, want", [
    ([WALK3] * 4, True),
    ([WALK3, WALK3, {**WALK3, 8: 89}, WALK3], True),
    ([WALK3, WALK3, WALK3, {**WALK3, 8: 80}], False),
    ([WALK3, {1: 95, 2: 100, 3: 105, 4: 110, 5: 115, 6: 120, 7: 90, 8: 80, 9: 85}, WALK3, WALK3], False),
])
def test_06_stopping_check_is_line3_check(tmp_path, tables, want):
    results = []
    for b, S in zip((65536, 131072, 262144, 524288), tables):
        gc, d = drive_group(tmp_path, hand_group(b), S)
        state = json.loads((G.group_dir(tmp_path, gc["group_id"]) / "state.json").read_text())
        results.append(dict(group_id=gc["group_id"], batch_tokens=b, result=state["result"]))
    l2 = G.check_group(hand_group(524288, line=2, point_rule="adaptive" if want else "all"))
    rec = G.line3_check(l2, tmp_path)
    got = R4.stopping_check(results)
    assert {k: got[k] for k in ("matches", "factor", "per_batch")} == rec["result"]
    assert got["point_rule"] == rec["point_rule_from_result"] == ("adaptive" if want else "all")
    assert got["matches"] is want
    with pytest.raises(ValueError, match="needs line 3's groups at"):
        R4.stopping_check(results[:3])
    with pytest.raises(ValueError, match="needs line 3's groups at"):
        R4.stopping_check(results[:3] + [dict(results[3], batch_tokens=1048576)])


def S13(**kw):
    s = {524288: (100.0, 100.0), 262144: (100.0, 200.0), 131072: (100.0, 100.0), 65536: (100.0, 200.0)}
    s.update({int(k[1:]): v for k, v in kw.items()})
    return s


def test_06_rule13_equal_adds_nothing():
    # 2 x 100 x 100 = 20,000 = 100 x 200 on both sides: Sbar ratio 1/sqrt(2) exactly, nothing added
    r = R4.rule13(S13())
    for side in ("high", "low"):
        assert r[side]["judged"] is True and r[side]["add"] is False
        assert Decimal(r[side]["lhs"]) == Decimal(r[side]["rhs"]) == Decimal(20000)
        assert Decimal(r[side]["sbar_ratio"]).quantize(Decimal("1e-20")) == (Decimal(1) / Decimal(2).sqrt()).quantize(
            Decimal("1e-20"))
    assert r["added"] == [] and r["consult"] == []
    assert r["high"]["batches"] == [524288, 262144] and r["low"]["batches"] == [131072, 65536]
    json.dumps(r, allow_nan=False)


def test_06_rule13_the_high_side_the_low_side_and_both():
    high = R4.rule13(S13(b262144=(150.0, 150.0)))  # 20,000 < 22,500: Sbar ratio 2/3 < 0.7071
    assert high["high"]["add"] is True and high["low"]["add"] is False and high["added"] == [1048576]
    assert Decimal(high["high"]["sbar_ratio"]) == (Decimal(10000) / Decimal(22500)).sqrt()
    low = R4.rule13(S13(b65536=(100.0, 150.0)))  # 20,000 > 15,000
    assert low["low"]["add"] is True and low["high"]["add"] is False and low["added"] == [32768]
    both = R4.rule13(S13(b262144=(150.0, 150.0), b65536=(100.0, 150.0)))
    assert both["added"] == [1048576, 32768] and both["consult"] == []
    # the other way on each side adds nothing
    none = R4.rule13(S13(b262144=(100.0, 150.0), b65536=(150.0, 150.0)))
    assert none["added"] == [] and none["high"]["judged"] and none["low"]["judged"]


@pytest.mark.parametrize("missing", [dict(b524288=(None, 100.0)), dict(b262144=(100.0, INF))])
def test_06_rule13_a_missing_group_is_consulted(missing):
    r = R4.rule13(S13(b65536=(100.0, 150.0), **missing))
    assert r["high"]["judged"] is False and r["high"]["add"] is False and r["high"]["lhs"] is None
    assert r["low"]["judged"] is True and r["added"] == [32768]
    assert len(r["consult"]) == 1 and "is not judged (todo4.md rule 13: consult)" in r["consult"][0]
    gone = R4.rule13({524288: (100.0, 100.0)})
    assert gone["added"] == [] and len(gone["consult"]) == 2


def aux_group(gid, s2, runs, batch=65536):
    return dict(group_id=gid, line=3, batch=batch, S2=s2, runs=[dict(dict(mult=m, status="complete", S=None,
                                                                         stop_reason="target_reached",
                                                                         max_steps=2000), **r)
                                                                for m, r in zip((0.5, 2.0), runs)])


def test_06_aux_rule():
    exact = R4.aux_rule([aux_group("g1", 1000.0, [dict(S=950.0), dict(S=1100.0)])])
    assert exact["worked"] is True and exact["consult"] is False and exact["factor"] == "0.95"
    assert [x["ratio"] for x in exact["ratios"]] == ["0.95", "1.1"] and exact["ratios"][0]["works"] is True
    above = R4.aux_rule([aux_group("g1", 1000.0, [dict(S=950.0000000000001), dict(S=1100.0)])])
    assert above["worked"] is False and above["consult"] is False
    # a run stopped at max_steps: S / S_2 > max_steps / S_2
    cut = R4.aux_rule([aux_group("g1", 1000.0, [dict(stop_reason="max_steps", max_steps=960),
                                                dict(status="nonfinite", stop_reason=None)])])
    assert cut["worked"] is False and cut["undetermined"] == [] and cut["consult"] is False
    assert [x["ratio"] for x in cut["ratios"]] == [">0.96", "nonfinite"] and [x["works"] for x in cut["ratios"]] == \
        [False, False]
    und = R4.aux_rule([aux_group("g1", 1000.0, [dict(stop_reason="max_steps", max_steps=950), dict(S=1001.0)])])
    assert und["worked"] is False and und["consult"] is True and len(und["undetermined"]) == 1
    assert und["ratios"][0]["ratio"] == ">0.95" and und["ratios"][0]["works"] is None
    # an undetermined run does not ask when another run worked
    both = R4.aux_rule([aux_group("g1", 1000.0, [dict(stop_reason="max_steps", max_steps=950), dict(S=900.0)])])
    assert both["worked"] is True and both["consult"] is False and len(both["undetermined"]) == 1
    json.dumps([exact, cut, und, both], allow_nan=False)


def test_06_aux_rule_without_S2_and_only_at_1048576():
    r = R4.aux_rule([aux_group("g1", None, [dict(S=1.0), dict(S=1.0)]),
                     aux_group("g2", 1000.0, [dict(S=990.0), dict(S=1000.0)], batch=524288)])
    assert r["uncomparable"] == ["g1"] and r["worked"] is False and r["consult"] is True
    assert r["ratios"][0]["ratio"] is None and r["ratios"][0]["works"] is None
    assert R4.aux_rule([aux_group("g1", INF, [dict(S=1.0), dict(S=1.0)])])["uncomparable"] == ["g1"]
    only = R4.aux_rule([aux_group("l3_b65536", 1000.0, [dict(S=990.0), dict(S=1000.0)]),
                        aux_group("l3_b524288", 1000.0, [dict(S=999.0), dict(S=980.0)], batch=524288),
                        aux_group("l3_b1048576", 1000.0, [dict(S=1200.0), dict(S=940.0)], batch=1048576)])
    assert only["worked"] is True and only["consult"] is False
    assert [x["works"] for x in only["ratios"]] == [False, False, False, False, False, True]


@pytest.mark.parametrize("run", [dict(status="oom", stop_reason=None), dict(status="complete", stop_reason="common_step"),
                                 dict(status="complete", stop_reason="target_reached"),
                                 dict(status="stopped_by_user", stop_reason=None)])
def test_06_aux_rule_refuses_other_ends(run):
    with pytest.raises(ValueError, match="the 5% rule cannot read it"):
        R4.aux_rule([aux_group("g1", 1000.0, [run, dict(S=1.0)])])


TABLE = None


def table():
    global TABLE
    if TABLE is None:
        TABLE = I4.read_cost_table(cost_obj())
    return TABLE


def cost(**kw):
    args = dict(used=0, groups={}, stopping_check=None, rule13={}, aux_worked=False, figb_done=[], sessions_started=1)
    args.update(kw)
    return R4.cost_check(table(), **args)


def test_06_cost_check_at_the_start():
    """Nothing started. Line 3 (eight): 524,288 3 + aux 1, 65,536 6 + aux 1, 262,144 4, 131,072 5, 1,048,576 (rule 13
    not yet) 8 + aux 1: 29. Line 2 (adaptive, the stopping check not yet): 1.5 + 3 + 2 + 2.5 + 4 = 13. Line 1
    (adaptive): 3 + 6 + 4 + 5 + 8 = 26. Figure B 2.5 + 1.25 = 3.75. Sessions (10 - 1) x 0.75 = 6.75. Ratios 1. Total
    29 + 13 + 26 + 3.75 + 6.75 = 78.5."""
    r = cost()
    assert Decimal(r["total"]) == Decimal("78.5") and Decimal(r["used"]) == 0 and r["ok"] is True
    assert Decimal(r["limit"]) == Decimal("340")
    assert {k: Decimal(x["ratio"]) for k, x in r["ratios"].items()} == {"3": 1, "2": 1, "1": 1}
    assert all(x["from_line"] is None for x in r["ratios"].values())
    groups = [x for x in r["rows"] if x["kind"] == "group"]
    assert [(x["line"], x["batch"]) for x in groups] == [(line, b) for line in (3, 2, 1) for b in
                                                        (524288, 65536, 262144, 131072, 1048576)]
    assert [x["variant"] for x in groups] == ["eight"] * 5 + ["adaptive"] * 10
    assert [x["has_aux"] for x in groups[:5]] == [True, True, False, False, True] and not any(
        x["has_aux"] for x in groups[5:])
    assert [Decimal(x["counted"]) for x in groups[:5]] == [4, 7, 4, 5, 9]
    figb = [x for x in r["rows"] if x["kind"] == "figB"]
    assert sum(Decimal(x["counted"]) for x in figb) == Decimal("3.75")
    sess = [x for x in r["rows"] if x["kind"] == "sessions"]
    assert sess == [dict(kind="sessions", expected=10, started=1, left=9, units_per_session="0.75",
                         counted=str(9 * Decimal("0.75")))]
    assert r["outside_sessions_units_per_session"] == "0.1"
    json.dumps(r, allow_nan=False)


def test_06_cost_check_ratios_started_groups_and_rule13():
    """Line 3: 524,288 done (actual 6, estimate 3 + aux 1 = 4) and 65,536 done (10.5 against 6 + 1 = 7): ratio 16.5 /
    11 = 1.5. 262,144 started without aux (actual 1): max(0, 4 x 1.5 - 1) = 5. 131,072 not started: 5 x 1.5 = 7.5.
    Rule 13 added 32,768 to line 3 (no 1,048,576): 9 x 1.5 = 13.5. Line 3: 26. Lines 2 and 1 (no group done) take
    line 3's 1.5: 13 x 1.5 = 19.5 and 26 x 1.5 = 39. Figure B: main_262144 done, 1.25 left. Sessions (10 - 3) x 0.75
    = 5.25. Used 20. Total 20 + 26 + 19.5 + 39 + 1.25 + 5.25 = 111."""
    groups = {(3, 524288): dict(status="done", actual=6, has_aux=True),
              (3, 65536): dict(status="done", actual=10.5, has_aux=True),
              (3, 262144): dict(status="started", actual=1.0, has_aux=False)}
    r = cost(used=20, groups=groups, rule13={3: [32768]}, figb_done=["main_262144"], sessions_started=3)
    assert Decimal(r["total"]) == Decimal("111") and r["ok"] is True
    assert r["ratios"]["3"]["from_line"] == 3 and Decimal(r["ratios"]["3"]["ratio"]) == Decimal("1.5")
    assert Decimal(r["ratios"]["3"]["actual"]) == Decimal("16.5") and Decimal(r["ratios"]["3"]["estimate"]) == 11
    assert r["ratios"]["2"]["from_line"] == 3 and Decimal(r["ratios"]["1"]["ratio"]) == Decimal("1.5")
    line3 = [x for x in r["rows"] if x["kind"] == "group" and x["line"] == 3]
    assert [(x["batch"], x["status"], Decimal(x["counted"])) for x in line3] == [
        (524288, "done", 0), (65536, "done", 0), (262144, "started", 5), (131072, "not_started", Decimal("7.5")),
        (32768, "not_started", Decimal("13.5"))]
    # a started group whose actual is past its estimate x ratio counts 0
    over = cost(used=20, groups={**groups, (3, 262144): dict(status="started", actual=7, has_aux=False)},
                rule13={3: [32768]}, figb_done=["main_262144"], sessions_started=3)
    assert Decimal(over["total"]) == Decimal("106")
    # a line with a group of its own done: line 2's 524,288 done (actual 3 against adaptive 1.5): ratio 2; line 2's
    # rest 3 + 2 + 2.5 + 4 = 11.5 x 2 = 23 in place of 19.5; total 111 - 19.5 + 23 = 114.5
    own = cost(used=20, groups={**groups, (2, 524288): dict(status="done", actual=3, has_aux=False)},
               rule13={3: [32768]}, figb_done=["main_262144"], sessions_started=3)
    assert Decimal(own["ratios"]["2"]["ratio"]) == 2 and own["ratios"]["2"]["from_line"] == 2
    assert Decimal(own["total"]) == Decimal("114.5")
    # rule 13 with nothing added, and with both: line 3's base 4 only (111 - 13.5 = 97.5), or + 1,048,576 with its
    # auxiliary runs (111 + (8 + 1) x 1.5 = 124.5)
    assert Decimal(cost(used=20, groups=groups, rule13={3: []}, figb_done=["main_262144"],
                        sessions_started=3)["total"]) == Decimal("97.5")
    assert Decimal(cost(used=20, groups=groups, rule13={3: [1048576, 32768]}, figb_done=["main_262144"],
                        sessions_started=3)["total"]) == Decimal("124.5")


def test_06_cost_check_variants_by_the_stopping_check():
    """Passed (True): as before it (78.5). Failed (False): lines 1 and 2 eight: line 2 3 + 6 + 4 + 5 + 8 = 26, line 1
    6 + 12 + 8 + 10 + 16 = 52: 29 + 26 + 52 + 3.75 + 6.75 = 117.5. Line 3 is eight in every case."""
    assert Decimal(cost(stopping_check=True)["total"]) == Decimal("78.5")
    failed = cost(stopping_check=False)
    assert Decimal(failed["total"]) == Decimal("117.5")
    assert {x["variant"] for x in failed["rows"] if x["kind"] == "group"} == {"eight"}
    assert {(x["line"], x["variant"]) for x in cost(stopping_check=True)["rows"] if x["kind"] == "group"} == {
        (3, "eight"), (2, "adaptive"), (1, "adaptive")}


def test_06_cost_check_aux():
    """aux_worked: every group not started has the 2 runs: line 3 26 + 5 x 1 = 31, line 2 13 + 5 x 0.5 = 15.5, line
    1 26 + 5 x 1.5 = 33.5: 31 + 15.5 + 33.5 + 3.75 + 6.75 = 90.5. A started group goes by its has_aux: line 2's
    65,536 started without them (actual 0) counts 3, not 3.5 (90); line 2's 524,288 started with them before the rule
    worked counts 1.5 + 0.5 (78.5 + 0.5 = 79)."""
    assert Decimal(cost(aux_worked=True)["total"]) == Decimal("90.5")
    assert Decimal(cost(aux_worked=True, groups={(2, 65536): dict(status="started", actual=0, has_aux=False)})[
        "total"]) == Decimal("90")
    assert Decimal(cost(groups={(2, 524288): dict(status="started", actual=0, has_aux=True)})["total"]) == \
        Decimal("79")


def test_06_cost_check_figb_sessions_and_the_limit():
    assert Decimal(cost(figb_done=["main_262144", "line3_65536_seed2"])["total"]) == Decimal("74.75")
    assert Decimal(cost(sessions_started=10)["total"]) == Decimal("71.75")
    assert Decimal(cost(sessions_started=12)["total"]) == Decimal("71.75")  # max(0, 10 - 12)
    assert Decimal(cost(sessions_started=0)["total"]) == Decimal("79.25")
    at = cost(used=261.5)
    assert Decimal(at["total"]) == Decimal("340") and at["ok"] is True
    past = cost(used=261.51)
    assert Decimal(past["total"]) == Decimal("340.01") and past["ok"] is False
    assert cost(used=Decimal("261.5"), limit=Decimal("339.99"))["ok"] is False
    with pytest.raises(ValueError, match="figb_done"):
        cost(figb_done=["other"])
    with pytest.raises(ValueError, match="status"):
        cost(groups={(3, 524288): dict(status="running", actual=0, has_aux=True)})
    with pytest.raises(ValueError, match="sessions_started"):
        cost(sessions_started=-1)


def test_06_drive_ok_and_disk_ok():
    assert R4.drive_ok(350 * 10**9 - 1) is True and R4.drive_ok(350 * 10**9) is False
    assert R4.disk_ok(40 * 10**9) is True and R4.disk_ok(40 * 10**9 - 1) is False
