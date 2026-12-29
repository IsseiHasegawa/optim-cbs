"""exp07 part 20b (the request of 2026-12-29, sec. 5.1 items 1 and 11): todo7_records.replay and its summary on the
made-up measurement (tests/test_exp07_part20b_world.py, copied from part 20a's planner test). Every number here is
made up."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exp07_part20b_world as W  # noqa: E402

C, RC, R, CP = W.C, W.RC, W.R, W.CP
StopAndAsk = W.StopAndAsk

# The reference digest of part 20a's `ref` world (P1 and P2 to the end, cap 1e12, part 20a's environment), computed
# with commit 47's code (52a9edd, todo7_records.py SHA-256 6c1977dc...) before todo7_records.py was changed:
# W.records_digest over the records W.reference_world wrote. W.records_digest leaves out rules_sha256 and the sha256
# of each element of inputs.p1_decisions (its docstring says why).
REF_DIGEST_COMMIT47 = "90e091dafb5a975626d27e06a56fe202e9b1813cc63c9e63d7ccdfb80249fb74"


def replayed(run):
    return RC.replay(run.ctx, run.records["pieces"], run.records["decisions"])


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    root = tmp_path_factory.mktemp("ref20b")
    p1, p2 = W.reference_world(root)
    return dict(root=root, p1=p1, p2=p2)


def check_done(rp):
    s = rp["summary"]
    done = s["done"]
    for tag, st in done["arms"].items():
        assert s["arms"][tag]["status"] == st
    for tag, pts in done["points"].items():
        assert s["arms"][tag]["points"] == pts


# ----------------------------------------------------------------------------- the planner is unchanged

def test_01_a_the_planner_is_unchanged_since_commit_47(ref):
    assert W.records_digest(ref["root"]) == REF_DIGEST_COMMIT47
    # the left-out sha256 of P2's p1_decisions are those of P1's decision files as they are now
    first = ref["p2"].records["decisions"][0]["doc"]
    refs = first["inputs"]["p1_decisions"]
    assert refs and [r["name"] for r in refs] == [d["name"] for d in W.p1_refs(ref["p1"])]
    for r in refs:
        f = ref["p1"].td / "decisions" / f"{r['name']}.json"
        assert C.sha256_file(f) == r["sha256"]


def test_01_b_recompute_and_next_action_are_as_before(ref):
    for run in (ref["p1"], ref["p2"]):
        rc = RC.recompute_decisions(run.ctx, run.records["pieces"], run.records["decisions"])
        assert rc == dict(same=True, first_differing=None, compared=len(run.records["decisions"]))
        assert run.next() == dict(action="end")


# ----------------------------------------------------------------------------- replay to the end

def test_01_c_replay_p1_and_p2_to_the_end(ref):
    rp = replayed(ref["p1"])
    assert rp["same"] and rp["ended"] and rp["first_differing"] is None
    assert rp["compared"] == len(ref["p1"].records["decisions"])
    s = rp["summary"]
    assert s["end"] == "done" and s["phase"] == "main" and s["unmeasurable"] is None
    check_done(rp)
    assert set(s["arms"]) == ({f"v1:{a}" for a in CP.ARMS} | {"v2:beta0", "v2:beta0.95"}
                              | {f"c256:{a}" for a in s["estimate_arms"]["ix"]})
    assert s["included"] == RC.unjson(ref["p1"].decisions("include")[-1]["value"])["included"] and s["dropped"] == []
    for a in CP.ARMS:
        arm = s["arms"][f"v1:{a}"]
        assert arm["n_hist"] == (96 if a in R.MAIN_ARMS else 48)
        assert arm["points"] == sorted(arm["pieces"])
        for b, names in arm["pieces"].items():
            docs = [ref["p1"].records["pieces"][n]["doc"] for n in names]
            assert {d["b"] for d in docs} == {b} and {d["arm"] for d in docs} == {a}
            assert [h for d in docs for h in d["histories"]] == sorted(h for d in docs for h in d["histories"])
    assert s["L"] == W.BASE_WORLD["L0"] and s["a_inf"] == W.BASE_WORLD["alpha_inf"]
    assert s["tau"] == RC.unjson(ref["p1"].decisions("tau")[-1]["value"])
    assert s["grids"] == RC.unjson(ref["p1"].decisions("grids")[0]["value"])
    assert s["grid"] == s["grids"]["candidates"] and s["grid_version"] == ref["p1"].decisions("grids")[0]["grid_version"]
    assert s["env"] == [dict(gpu_name=W.ENV_20A["gpu_name"], torch="2.14.0", cuda="13.0", commit="c" * 40)]
    # constants: the s4 piece at 256 when the arm measured 256, the c256 piece otherwise
    for a in CP.ARMS:
        name = s["constants"][a]
        doc = ref["p1"].records["pieces"][name]["doc"]
        assert doc["histories"] == list(range(1, 9)) and doc["b"] == 256 and doc["arm"] == a
        assert doc["kind"] == ("s4" if 256 in s["arms"][f"v1:{a}"]["points"] else "c256")
    rp2 = replayed(ref["p2"])
    assert rp2["same"] and rp2["ended"]
    s2 = rp2["summary"]
    check_done(rp2)
    assert s2["phase"] == "p2_main" and s2["included"] == ["x"] and set(s2["arms"]) == {"v1:beta0", "v1:beta0.95"}
    assert all(a["n_hist"] == 48 for a in s2["arms"].values()) and s2["constants"] == {}


def test_01_d_records_that_run_out_do_not_end(ref):
    run = ref["p1"]
    for cut in (1, 10, len(run.records["decisions"]) - 1):
        rp = RC.replay(run.ctx, run.records["pieces"], run.records["decisions"][:cut])
        assert rp["same"] and not rp["ended"] and rp["summary"] is None and rp["compared"] == cut


def test_01_e_a_changed_decision_differs(ref):
    run = ref["p1"]
    decs = json.loads(json.dumps(run.records["decisions"]))
    decs[5]["doc"]["marks"] = ["made_up"]
    rp = RC.replay(run.ctx, run.records["pieces"], decs)
    assert not rp["same"] and rp["first_differing"] == 6 and not rp["ended"] and rp["summary"] is None


def test_01_f_done_and_summary_must_agree(ref, monkeypatch):
    run = ref["p1"]
    real = RC._summary

    def broken(Wk):
        Wk.track["v1:beta0"]["points"] = Wk.track["v1:beta0"]["points"][:-1]
        return real(Wk)
    monkeypatch.setattr(RC, "_summary", broken)
    with pytest.raises(StopAndAsk, match="v1:beta0: the summary's points are not done's"):
        replayed(run)


# ----------------------------------------------------------------------------- the ways a point ends

def test_01_g_cap_reached_in_the_main_measurement(tmp_path):
    zero = {k: 0.0 for k in W.TC}
    run = W.Run(tmp_path, W.ctx_of(cap=1500.0), tc=zero)
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    assert rp["same"] and rp["ended"]
    s = rp["summary"]
    assert s["end"] == "cap_reached" and s["done"] is None and s["phase"] == "main"
    cur = s["cap_reached"]["current"]
    assert cur == dict(item="i", arm="beta0.95", status="cap_unmeasured")
    assert s["arms"]["v1:beta0"]["status"] == "measured"  # an arm that ended is not written over
    assert s["arms"]["v1:beta0.95"]["status"] == "cap_unmeasured"
    assert s["arms"]["v1:control"]["status"] == "cap_unmeasured"  # after the current arm in the same item
    for tag, a in s["arms"].items():
        if tag != "v1:beta0":
            assert a["status"] == "cap_unmeasured"


def test_01_h_cap_reached_while_extending_is_stopped_extending(tmp_path):
    zero = {k: 0.0 for k in W.TC}
    # the cap is put at a later point: after beta0's base points and its first extension point
    full = W.Run(tmp_path / "full", W.ctx_of(cap=1e12), tc=zero)
    full.drive()
    exts = [d for d in full.records["decisions"] if d["doc"]["kind"] == "extend"]
    assert exts and exts[0]["doc"]["value"]["added"]
    n_at = sum(1 for e in full.records["pieces"].values() if e["doc"]["planned_after"] < exts[0]["doc"]["number"])
    run = W.Run(tmp_path / "cap", W.ctx_of(cap=10.0 * n_at), tc=zero)
    assert run.drive()["action"] == "end"
    s = replayed(run)["summary"]
    assert s["end"] == "cap_reached"
    assert s["cap_reached"]["current"]["status"] == "stopped_extending"
    assert s["arms"]["v1:beta0"]["status"] == "stopped_extending"
    assert s["arms"]["v1:beta0.95"]["status"] == "cap_unmeasured"


def test_01_i_items_dropped_by_the_point_check(tmp_path):
    run = W.Run(tmp_path, W.ctx_of(cap=R.CAP_S))
    run.per_piece = 400.0
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    s = rp["summary"]
    check_done(rp)
    assert s["end"] == "done" and s["dropped"]
    last_inc = RC.unjson(run.decisions("include")[-1]["value"])["included"]
    assert s["included"] == [i for i in last_inc if i not in s["dropped"]]
    for tag, a in s["arms"].items():
        kind, arm = tag.split(":")
        item = "viii" if kind == "v2" else "ix" if kind == "c256" else next(
            i for i in ("i", "ii", "iii", "iv", "v", "vi", "vii") if arm in R.ITEM_ARMS[i])
        if item in s["dropped"]:
            assert a["status"] == "dropped", tag
        elif item not in last_inc:
            assert a["status"] == "not_included", tag


@pytest.mark.parametrize("why,world,measure", [
    ("input", {}, dict(ok=False, why="input: P1's why (made up)")),
    ("delta_star_inf", dict(delta_inf=lambda k: -0.01 - 0.001 * k * k), None),
    ("le16", dict(Bs=1.0, B1=0.5), None),
    ("no_crossing", dict(scale=0.4, B1=1e9), None),
])
def test_01_j_p1_unmeasurable_ways(tmp_path, why, world, measure):
    run = W.Run(tmp_path, W.ctx_of(measure=measure), world)
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    assert rp["same"] and rp["ended"]
    s = rp["summary"]
    assert s["unmeasurable"]["reason"] == why and s["arms"] == {} and s["included"] == []
    assert s["done"] == dict(measured=False, reason="unmeasurable")
    if why == "input":
        assert s["L"] is None and s["env"] == [] and s["pieces_used"] == []


def test_01_k_an_arm_whose_grid_cannot_be_made(tmp_path):
    run = W.Run(tmp_path, W.ctx_of(), dict(Bs=2.0, B1=1.0, noise=0.001))
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    s = rp["summary"]
    check_done(rp)
    assert s["arms"]["v1:beta0.98"]["status"] == "unbuildable" and s["arms"]["v1:beta0.99"]["status"] == "unbuildable"
    assert s["arms"]["v1:beta0.98"]["points"] == [] and s["constants"]["beta0.98"] is None


def test_01_l_consult_answered_b_before_the_main_measurement(tmp_path):
    run = W.Run(tmp_path, W.ctx_of(cap=1500.0))
    assert run.drive()["action"] == "consult"
    assert replayed(run)["ended"] is False  # waits for the answer
    W.answer(run, "b")
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    s = rp["summary"]
    assert rp["same"] and rp["ended"] and s["end"] == "cap_reached" and s["phase"] == "include"
    assert s["cap_reached"]["why"] == "consult_answer_b"
    grids = s["grids"]
    for tag, a in s["arms"].items():
        arm = tag.split(":")[1]
        if tag.startswith("v1:") and not grids["arms"][arm]["buildable"]:
            assert a["status"] == "unbuildable"
        else:
            assert a["status"] == "cap_unmeasured"
    assert {t for t in s["arms"] if t.startswith("v2:")} == {"v2:beta0", "v2:beta0.95"}
    assert not any(t.startswith("c256:") for t in s["arms"])


def test_01_m_p2_reestimate_does_not_fit(ref, tmp_path):
    run = W.Run(tmp_path, W.ctx_of(q=2, p1=W.p1_refs(ref["p1"]), cap=2000.0), env=W.ENV_20A)
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    s = rp["summary"]
    assert s["phase"] == "p2_reestimate" and s["done"]["reason"] == "cap_unmeasured" and s["included"] == []
    for a in ("beta0", "beta0.95"):
        exp = "cap_unmeasured" if s["grids"]["arms"][a]["buildable"] else "unbuildable"
        assert s["arms"][f"v1:{a}"]["status"] == exp


def test_01_n_p2_not_measured_by_its_gate(ref, tmp_path):
    run = W.Run(tmp_path, W.ctx_of(q=2, p1=W.p1_refs(ref["p1"]), measure=dict(ok=False, why="input: made up")),
                env=W.ENV_20A)
    assert run.drive()["action"] == "end"
    s = replayed(run)["summary"]
    assert s["done"]["reason"] == "input" and s["done"]["input_why"] == "input: made up" and s["arms"] == {}


def test_01_o_v2_unmeasurable_has_no_v2_arms(tmp_path):
    run = W.Run(tmp_path, W.ctx_of(), dict(alpha_inf=-0.5))
    assert run.drive()["action"] == "end"
    rp = replayed(run)
    s = rp["summary"]
    check_done(rp)
    assert s["b1hat"]["marks"] == ["v2_unmeasurable"] and not any(t.startswith("v2:") for t in s["arms"])
    assert not math.isfinite(s["a_inf"]) or s["a_inf"] <= 0
