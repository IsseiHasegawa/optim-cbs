"""exp07 part 20a (the request of 2026-12-29, sec. 5.1 items 8, 12 to 16): Figure D's records and the planner
(todo7_records), driven to the end by a made-up measurement. Every number here is made up (no value of production, of
stages 2 and 3 or of todo5); no other part's test file is imported.

The made-up measurement: L(W) = 3; Delta(eta_k, inf) = A - c (k - k0)^2; at a batch b of an arm with kappa, the
progress of candidate k is R(b / kappa) Delta(eta_k) (1 + noise), R(x) = x / (x + Bs) (version (i)), and alpha_h =
sqrt(x / (x + B1)) (1 + noise) (version (ii) and stage 2). The noise comes from a numpy generator seeded by the
piece's key (never its name or trial), so a piece measured again gives the same payload.
"""
import copy
import importlib.util
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
RC = _load("todo7_records", "exp07_todo7_records")
StopAndAsk = RC.StopAndAsk

RUN_ID_FAKE = "exp07-todo4-FAKERUNIDD7-l3-b262144-s2"
LR_FAKE = 0.0123456789
ENV = dict(code_sha256={"todo7_compute.py": "0" * 64, "made_up_measure.py": "1" * 64}, commit="c" * 40,
           gpu_name="Made-up GPU", torch="2.14.0", cuda="13.0")
MEASURE_FILES = ["todo7_compute.py", "made_up_measure.py"]
TC = dict(g1=0.01, g16=0.02, g64=0.05, g256=0.14, first_shape=2.0, ns5=0.3, record=0.1, fwd_bf16=4.0, fwd_fp32=9.0,
          pop_grad=30.0)
BIG_CAP = 1e12
BASE_WORLD = dict(L0=3.0, A=0.05, c=0.01, k0=0.3, Bs=300.0, B1=500.0, alpha_inf=1.0, noise=0.1, round_eps={},
                  scale=1.0, k0_small=None, split_b=None, delta_inf=None)
NAME = re.compile(r"^(base|inf|round|alpha_inf|s1|s2|s3|s4|s4ii|c256)_[0-9]{4}$")
DNAME = re.compile(r"^d[0-9]{3}_[a-z_0-9]+$")


# ----------------------------------------------------------------------------- the made-up measurement

def kappa_of(arm):
    return CP.KAPPA[arm] if arm else 1.0


def D_inf(w, k):
    if w["delta_inf"] is not None:
        return w["delta_inf"](k)
    return w["A"] - w["c"] * (k - w["k0"]) ** 2


def D_b(w, k, b):
    if w["split_b"] is None:
        return D_inf(w, k)
    k0 = w["k0_small"] if b < w["split_b"] else -w["k0_small"]
    return w["A"] - w["c"] * (k - k0) ** 2


def rng_of(act, h):
    arm_i = CP.ARMS.index(act["arm"]) if act["arm"] else 9
    return np.random.default_rng([11, act["q"], act["stage"] or 0, arm_i, act["b"] or 0, h,
                                  (act["grid_version"] or 0)])


def made_up_payload(act, w):
    kind, L0 = act["kind"], w["L0"]
    if kind == "base":
        return dict(loss_bf16=L0)
    if kind == "inf":
        return dict(loss_after_bf16=L0 - D_inf(w, act["k"]))
    if kind == "round":
        eps = w["round_eps"].get(act["k"], 0.001)
        return dict(loss_fp32=L0 + 0.001, loss_after_fp32=L0 + 0.001 - D_inf(w, act["k"]) * (1 + eps))
    if kind == "alpha_inf":
        return dict(alpha=w["alpha_inf"])
    if kind == "s1":
        return dict(recorded=True)
    x = act["b"] / kappa_of(act["arm"])
    out = {}
    if kind in ("s2", "s4ii"):
        out["alpha"] = {str(h): math.sqrt(x / (x + w["B1"])) * (1 + w["noise"] * rng_of(act, h).standard_normal())
                        for h in act["histories"]}
    elif kind in ("s3", "s4"):
        Rb = w["scale"] * x / (x + w["Bs"])
        out["loss_after"] = {}
        for h in act["histories"]:
            z = rng_of(act, h).standard_normal(len(act["candidates_k"]))
            out["loss_after"][str(h)] = [L0 - Rb * D_b(w, k, act["b"]) * (1 + w["noise"] * zz)
                                         for k, zz in zip(act["candidates_k"], z)]
    if act["with_constants"]:
        out["block_constants"] = dict(made_up=1)
    return out


def ctx_of(q=1, trial=1, cap=BIG_CAP, measure=None, p1=None, p2=True, number_from=1):
    return RC.make_point_ctx(q=q, trial=trial, lr=LR_FAKE, measure=measure or dict(ok=True, why=None), env=ENV,
                             measurement_files=MEASURE_FILES, cap_s=cap, number_from_=number_from,
                             p1_decisions=p1, p2_by_input=p2)


class Run:
    def __init__(self, root, ctx, world=None, tc=TC, records=None):
        self.root, self.ctx, self.w, self.tc = Path(root), ctx, dict(BASE_WORLD, **(world or {})), tc
        self.td = RC.trial_dir(root, ctx["point"], ctx["trial"])
        self.records = records or dict(pieces={}, decisions=[])
        self.actions = []

    def now(self):
        return dict(timecheck=self.tc, used_s=10.0 * len(self.records["pieces"]))

    def next(self):
        return RC.next_action(self.ctx, self.records, self.now())

    def do(self, act):
        if act["action"] == "piece":
            doc = RC.make_piece_doc(act, ENV, made_up_payload(act, self.w))
            sha = RC.write_piece(self.td, doc)
            back = json.loads((self.td / "pieces" / f"{doc['name']}.json").read_text())
            self.records["pieces"][doc["name"]] = dict(name=doc["name"], sha256=sha, doc=back)
        elif act["action"] == "decision":
            self.write_decision(act["decision"])

    def write_decision(self, doc):
        sha = RC.write_decision(self.td, doc)
        name = RC.decision_name(doc["number"], doc["kind"])
        back = json.loads((self.td / "decisions" / f"{name}.json").read_text())
        self.records["decisions"].append(dict(name=name, sha256=sha, doc=back))

    def drive(self, until=None, limit=4000):
        for _ in range(limit):
            act = self.next()
            self.actions.append(act)
            if until is not None and until(act, self):
                return act
            if act["action"] in ("end", "consult"):
                return act
            self.do(act)
        raise AssertionError("the plan did not end")

    def kinds(self):
        return [d["doc"]["kind"] for d in self.records["decisions"]]

    def decisions(self, kind):
        return [d["doc"] for d in self.records["decisions"] if d["doc"]["kind"] == kind]


def p1_refs(run):
    return [d for d in run.records["decisions"] if d["doc"]["kind"] in RC.P1_KINDS_FOR_P2]


def tree_bytes(td):
    return {p.relative_to(td).as_posix(): p.read_bytes() for p in sorted(Path(td).rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    """The reference: P1 and then P2 measured to the end with nothing stopped."""
    root = tmp_path_factory.mktemp("ref")
    p1 = Run(root, ctx_of())
    assert p1.drive()["action"] == "end"
    p2 = Run(root, ctx_of(q=2, p1=p1_refs(p1)))
    assert p2.drive()["action"] == "end"
    return dict(root=root, p1=p1, p2=p2)


# ----------------------------------------------------------------------------- item 14: the whole plan

def test_14_a_p1_and_p2_to_the_end(ref):
    p1, p2 = ref["p1"], ref["p2"]
    k = p1.kinds()
    assert k[0] == "eta_star" and k[1] == "grid" and k[-1] == "done"
    for kind in ("b1hat", "tau", "edge", "grids", "include", "point_check", "extend"):
        assert kind in k
    done = p1.decisions("done")[0]["value"]
    assert done["measured"] is True and "x" in done["included"]
    assert set(done["arms"]) >= {f"v1:{a}" for a in CP.ARMS} | {"v2:beta0", "v2:beta0.95"}
    k2 = p2.kinds()
    assert "include" not in k2 and "p2_reestimate" in k2 and k2[-1] == "done"
    assert p2.decisions("done")[0]["value"]["measured"] is True
    assert set(p2.decisions("done")[0]["value"]["arms"]) == {"v1:beta0", "v1:beta0.95"}
    assert p2.records["decisions"][0]["doc"]["inputs"]["p1_decisions"] == [
        dict(name=d["name"], sha256=d["sha256"]) for d in p1_refs(p1)]
    # P2's main measurement: 48 histories (6 pieces per point), both arms
    s4 = [e["doc"] for e in p2.records["pieces"].values() if e["doc"]["kind"] == "s4"]
    assert s4 and all(max(max(d["histories"]) for d in s4 if d["b"] == b0 and d["arm"] == a) == 72
                      for b0, a in {(d["b"], d["arm"]) for d in s4})


def test_14_b_the_same_records_give_the_same_action(ref):
    p1 = ref["p1"]
    for n in (5, 40, len(p1.records["decisions"]) - 3):
        recs = dict(pieces={k: v for k, v in p1.records["pieces"].items() if v["doc"]["planned_after"] < n},
                    decisions=p1.records["decisions"][:n])
        now = dict(timecheck=TC, used_s=10.0 * len(recs["pieces"]))
        assert RC.next_action(p1.ctx, recs, now) == RC.next_action(p1.ctx, copy.deepcopy(recs), dict(now))


def test_14_c_first_measurement_and_names(ref):
    firsts = [e["doc"] for run in (ref["p1"], ref["p2"]) for e in run.records["pieces"].values()
              if e["doc"]["first_measurement"]]
    assert len(firsts) == 1 and firsts[0]["kind"] == "inf" and firsts[0]["k"] == -4 and \
        firsts[0]["point"] == "l3_b262144_s2_P1"
    for run in (ref["p1"], ref["p2"]):
        for name, e in run.records["pieces"].items():
            assert NAME.match(name) and name.startswith(e["doc"]["kind"] + "_")
        for d in run.records["decisions"]:
            assert DNAME.match(d["name"])
    nums = sorted(RC.piece_number(n) for n in ref["p1"].records["pieces"])
    assert nums == list(range(1, len(nums) + 1))


def test_14_d_block_constants_and_c256_from_the_extended_grid(ref):
    p1 = ref["p1"]
    pts = p1.decisions("done")[0]["value"]["points"]
    c256 = {e["doc"]["arm"] for e in p1.records["pieces"].values() if e["doc"]["kind"] == "c256"}
    for arm in CP.ARMS:
        has256 = 256 in pts[f"v1:{arm}"]
        assert (arm in c256) == (not has256)
    for e in p1.records["pieces"].values():
        d = e["doc"]
        if d["kind"] == "c256" or (d["kind"] == "s4" and d["b"] == 256 and d["histories"] == list(range(1, 9))):
            assert "block_constants" in d["payload"]


def test_14_e_no_run_id_or_lr_in_any_record(ref):
    texts = [p.read_text() for p in sorted((ref["root"] / "todo7").rglob("*.json"))]
    assert texts
    for t in texts:
        assert "FAKERUNIDD7" not in t and repr(LR_FAKE) not in t and "0.0123456789" not in t


def crash(run, act):
    """The process stops: a planned piece is left unconfirmed (its .json without .sha256.json)."""
    if act["action"] == "piece":
        doc = RC.make_piece_doc(act, ENV, made_up_payload(act, run.w))
        C.write_checked(run.td / "pieces" / f"{doc['name']}.json", RC.text_of(doc))


def resumed(run, utc):
    moved = RC.move_aside(run.td, utc)
    recs = RC.load_records(RC.point_dir(run.root, run.ctx["point"]), run.ctx["trial"], ENV)
    return Run(run.root, run.ctx, records=dict(pieces=recs["pieces"], decisions=recs["decisions"])), moved


def test_14_f_resumed_after_stops_gives_the_same_decisions(ref, tmp_path):
    first_extend = [None]

    def stops():
        yield lambda a, r: a["action"] == "decision" and a["decision"]["kind"] == "eta_star"
        yield lambda a, r: a["action"] == "piece" and a["kind"] == "s3" and \
            len({e["doc"]["b"] for e in r.records["pieces"].values() if e["doc"]["kind"] == "s3"}) >= 2
        yield lambda a, r: a["action"] == "piece" and a["kind"] == "s4"
        yield lambda a, r: a["action"] == "piece" and a["kind"] == "s4" and "extend" in r.kinds() and \
            a["planned_after"] > r.kinds().index("extend") + 1
    run = Run(tmp_path, ctx_of())
    for i, until in enumerate(stops()):
        act = run.drive(until=until)
        assert act["action"] in ("piece", "decision")
        crash(run, act)
        run, moved = resumed(run, f"20261229T00000{i}Z")
        assert len(moved) == (1 if act["action"] == "piece" else 0)
    assert run.drive()["action"] == "end"
    a = tree_bytes(run.td)
    b = tree_bytes(ref["p1"].td)
    assert {k: v for k, v in a.items() if not k.startswith("aside/")} == b
    assert sum(k.startswith("aside/") for k in a) == 3


def read_half_piece(pieces):
    """beta0's first piece holding history 49 (the read half): changing it changes R."""
    return next(n for n, e in sorted(pieces.items()) if e["doc"]["kind"] == "s4" and e["doc"]["arm"] == "beta0"
                and 49 in e["doc"]["histories"])


def test_14_g_recompute_same_changed_payload_and_missing_piece(ref):
    p1 = ref["p1"]
    res = RC.recompute_decisions(p1.ctx, p1.records["pieces"], p1.records["decisions"])
    assert res == dict(same=True, first_differing=None, compared=len(p1.records["decisions"]))
    pieces = copy.deepcopy(p1.records["pieces"])
    name = read_half_piece(pieces)
    row = pieces[name]["doc"]["payload"]["loss_after"]
    row["49"] = [x - 0.01 for x in row["49"]]
    want = next(d["doc"]["number"] for d in p1.records["decisions"]
                if any(r["name"] == name for r in d["doc"]["inputs"]["pieces"]))
    res = RC.recompute_decisions(p1.ctx, pieces, p1.records["decisions"])
    assert res["same"] is False and res["first_differing"] == want
    pieces = dict(p1.records["pieces"])
    gone = next(n for n, e in sorted(pieces.items()) if e["doc"]["kind"] == "s4" and e["doc"]["arm"] == "control")
    planned_after = pieces.pop(gone)["doc"]["planned_after"]
    res = RC.recompute_decisions(p1.ctx, pieces, p1.records["decisions"])
    assert res == dict(same=False, first_differing=planned_after + 1, compared=planned_after)


def test_14_h_inherit_or_restart_and_continuing_from_inherit_json(ref, tmp_path):
    assert RC.inherit_or_restart(["experiments/exp07_colab_abcd/todo7_compute.py"], MEASURE_FILES) == "restart"
    assert RC.inherit_or_restart(["experiments/exp07_colab_abcd/todo7_rules.py", "README.md"],
                                 MEASURE_FILES) == "inherit"
    src = RC.point_dir(ref["root"], "l3_b262144_s2_P1")
    pd = RC.point_dir(tmp_path, "l3_b262144_s2_P1")
    shutil.copytree(src, pd)
    # a piece changed as new code would compute it: the payload and its .sha256.json rewritten together
    old = RC.read_trial(pd / "a1")
    name = read_half_piece(old["pieces"])
    js = pd / "a1" / "pieces" / f"{name}.json"
    doc = json.loads(js.read_text())
    doc["payload"]["loss_after"]["49"] = [x - 0.01 for x in doc["payload"]["loss_after"]["49"]]
    js.write_text(C.json_text(doc))
    (pd / "a1" / "pieces" / f"{name}.sha256.json").write_text(C.json_text({js.name: C.sha256_file(js)}))
    old = RC.read_trial(pd / "a1")
    res = RC.recompute_decisions(ctx_of(), old["pieces"], old["decisions"])
    d = res["first_differing"]
    assert res["same"] is False and d > 1
    RC.write_inherit(pd / "a2", RC.inherit_doc(1, d, old["decisions"], old["pieces"]))
    ctx2 = ctx_of(trial=2, number_from=RC.number_from(pd, 2))
    recs = RC.load_records(pd, 2, ENV)
    assert recs["inherited"] and len(recs["decisions"]) == d - 1
    run = Run(tmp_path, ctx2, records=dict(pieces=recs["pieces"], decisions=recs["decisions"]))
    assert run.drive()["action"] == "end" and run.kinds()[-1] == "done"
    own = [n for n, e in run.records["pieces"].items() if e["doc"]["trial"] == 2]
    assert own and min(RC.piece_number(n) for n in own) == ctx2["number_from"]
    counts = RC.piece_counts(pd)
    assert counts["a2"]["inherited"] == len(recs["inherited"]) and counts["a1"]["aside"] == 0


def test_14_i_p2_reads_p1(ref, tmp_path):
    p1 = ref["p1"]
    refs = copy.deepcopy(p1_refs(p1))
    for d in refs:
        if d["doc"]["kind"] == "include":
            d["doc"]["value"]["included"] = [i for i in d["doc"]["value"]["included"] if i != "x"]
    run = Run(tmp_path, ctx_of(q=2, p1=refs))
    assert run.drive()["action"] == "end"
    assert run.kinds() == ["done"] and run.decisions("done")[0]["value"]["reason"] == "x_not_included"
    assert not run.records["pieces"]
    bad = copy.deepcopy(p1_refs(p1)) + [dict(name="d999_unmeasurable", sha256="0" * 64, doc=dict(
        kind="unmeasurable", number=999, value=dict(reason="no_crossing")))]
    run = Run(tmp_path / "b", ctx_of(q=2, p1=bad))
    run.drive()
    assert run.decisions("done")[0]["value"]["reason"] == "p1_unmeasurable"
    dropped = copy.deepcopy(p1_refs(p1)) + [dict(name="d998_point_check", sha256="0" * 64, doc=dict(
        kind="point_check", number=998, value=dict(result="ok", dropped=["x"])))]
    run = Run(tmp_path / "c", ctx_of(q=2, p1=dropped))
    run.drive()
    assert run.decisions("done")[0]["value"]["reason"] == "x_dropped"
    run = Run(tmp_path / "d", ctx_of(q=2, p1=p1_refs(p1), measure=dict(ok=False, why="input: P2's step is P1's")))
    run.drive()
    assert run.decisions("done")[0]["value"]["reason"] == "input"


@pytest.mark.parametrize("why,world,measure", [
    ("input", {}, dict(ok=False, why="input: P1's why (made up)")),
    ("delta_star_inf", dict(delta_inf=lambda k: -0.01 - 0.001 * k * k), None),
    ("le16", dict(Bs=1.0, B1=0.5), None),
    ("no_crossing", dict(scale=0.4, B1=1e9), None),
])
def test_14_j_p1_unmeasurable_ways(tmp_path, why, world, measure):
    run = Run(tmp_path, ctx_of(measure=measure), world)
    assert run.drive()["action"] == "end"
    assert run.kinds()[-2:] == ["unmeasurable", "done"]
    assert run.decisions("unmeasurable")[0]["value"]["reason"] == why
    assert run.decisions("done")[0]["value"]["measured"] is False
    assert not any(e["doc"]["kind"] == "s4" for e in run.records["pieces"].values())
    if why == "input":
        assert not run.records["pieces"]


def test_14_k_alpha_inf_not_positive_plans_no_stage2(tmp_path):
    run = Run(tmp_path, ctx_of(), dict(alpha_inf=-0.5))
    run.drive(until=lambda a, r: a["action"] == "decision" and a["decision"]["kind"] == "grids")
    assert not any(e["doc"]["kind"] == "s2" for e in run.records["pieces"].values())
    b1 = run.decisions("b1hat")[0]
    assert b1["value"]["B1hat"] is None and b1["marks"] == ["v2_unmeasurable"]
    s3b = sorted({e["doc"]["b"] for e in run.records["pieces"].values() if e["doc"]["kind"] == "s3"})
    assert s3b[:2] == [16, 64]
    act = run.actions[-1]
    assert act["decision"]["value"]["window"] is None


def test_14_l_consult_then_answers(tmp_path):
    run = Run(tmp_path, ctx_of(cap=1500.0))
    act = run.drive()
    assert act["action"] == "consult" and [o["choice"] for o in act["options"]] == ["a", "b"]
    assert run.kinds()[-2:] == ["include", "consult"]
    assert not any(e["doc"]["kind"] in ("s4", "s4ii", "c256") for e in run.records["pieces"].values())
    assert run.next() == act  # waits for the answer
    # (a): a new cap; include is decided again after the answer and the measurement goes on
    run.write_decision(RC.consult_answer_doc(run.ctx, len(run.records["decisions"]) + 1, "a", BIG_CAP))
    act = run.drive(until=lambda a, r: a["action"] == "piece" and a["kind"] == "s4")
    assert run.kinds()[-5:] == ["include", "consult", "consult_answer", "include", "point_check"]
    inc = run.decisions("include")
    assert inc[0]["value"]["consult"] and not inc[-1]["value"]["consult"]
    assert inc[-1]["value"]["included"][:2] == ["i", "ii"]
    assert inc[-1]["inputs"]["time"]["cap_s"] == BIG_CAP
    # (b) in another folder: cap_reached and the end
    run = Run(tmp_path / "b", ctx_of(cap=1500.0))
    run.drive()
    run.write_decision(RC.consult_answer_doc(run.ctx, len(run.records["decisions"]) + 1, "b"))
    assert run.drive()["action"] == "end"
    assert run.kinds()[-3:] == ["consult", "consult_answer", "cap_reached"]
    assert run.decisions("cap_reached")[0]["value"]["why"] == "consult_answer_b"


def test_12_cap_reached_in_the_main_measurement(tmp_path):
    zero = {k: 0.0 for k in TC}
    run = Run(tmp_path, ctx_of(cap=1500.0), tc=zero)
    assert run.drive()["action"] == "end"
    assert run.kinds()[-1] == "cap_reached" and "done" not in run.kinds()
    v = run.decisions("cap_reached")[0]
    assert v["value"]["why"] == "cap" and v["inputs"]["time"]["used_s"] >= 1500.0
    assert isinstance(v["value"]["not_measured"], list)
    assert len(run.records["pieces"]) * 10.0 >= 1500.0
    # a point started before the cap is measured to its end: every point's pieces are complete
    by = {}
    for e in run.records["pieces"].values():
        d = e["doc"]
        if d["kind"] == "s4":
            by.setdefault((d["arm"], d["b"]), []).append(d["histories"])
    for (arm, b), hs in by.items():
        assert len(hs) == (12 if arm in R.MAIN_ARMS else 6)


def _first_extend(run, arm, calls):
    """Drive the run to the first extend decision of the arm; the n_hist of every resample_v1 its value made."""
    for _ in range(4000):
        calls.clear()
        act = run.next()
        if act["action"] == "decision" and act["decision"]["kind"] == "extend" and \
                act["decision"]["value"]["arm"] == arm:
            return act["decision"], list(calls)
        assert act["action"] not in ("end", "consult")
        run.do(act)
    raise AssertionError("no extend decision")


def test_11_c_beta0_extends_when_only_the_48_side_is_short(tmp_path, monkeypatch):
    """Part 20b sec. 5.2 (row 67 (d) (1)): through the planner, with resample_v1's frac_below and frac_above set per
    n_hist; the 96-history and 48-history sets of P1's beta0 are ORed, the other arms and P2 have one set."""
    real = R.resample_v1
    fracs, calls = {}, []

    def wrapped(q, points, n_hist, *a, **k):
        out = real(q, points, n_hist, *a, **k)
        calls.append(n_hist)
        out["frac_below"], out["frac_above"] = fracs[n_hist]
        return out
    monkeypatch.setattr(R, "resample_v1", wrapped)

    def scenario(name, f96, f48, arm="beta0"):
        fracs.clear()
        fracs.update({96: f96, 48: f48})
        run = Run(tmp_path / name, ctx_of())
        return _first_extend(run, arm, calls)
    d, c = scenario("low48", (0.0, 0.0), (0.02, 0.0))
    assert c == [96, 48] and [a[0] for a in d["value"]["added"]] == ["low"] and not d["value"]["finished"]
    d, c = scenario("none", (0.0, 0.0), (0.0, 0.0))
    assert c == [96, 48] and d["value"]["added"] == [] and d["value"]["finished"]
    d, c = scenario("high96", (0.0, 0.02), (0.0, 0.0))
    assert c == [96, 48] and [a[0] for a in d["value"]["added"]] == ["high"]
    for arm, want in (("beta0.95", [96]), ("control", [96]), ("beta0.8", [48])):
        d, c = scenario(f"one_{arm}", (0.0, 0.0), (0.0, 0.0), arm)
        assert c == want and set(d["value"]["resample"]) == {str(want[0])}
    fracs.clear()
    fracs.update({96: (0.0, 0.0), 48: (0.0, 0.0)})
    p1 = Run(tmp_path / "p1", ctx_of())
    assert p1.drive()["action"] == "end"
    fracs[48] = (0.02, 0.0)
    d, c = _first_extend(Run(tmp_path / "p2", ctx_of(q=2, p1=p1_refs(p1))), "beta0", calls)
    assert c == [48] and set(d["value"]["resample"]) == {"48"} and [a[0] for a in d["value"]["added"]] == ["low"]


def test_14_m_an_arm_whose_grid_cannot_be_made(tmp_path):
    run = Run(tmp_path, ctx_of(), dict(Bs=2.0, B1=1.0, noise=0.001))
    run.drive(until=lambda a, r: a["action"] == "decision" and a["decision"]["kind"] == "include")
    grids = run.decisions("grids")[0]["value"]
    assert grids["p"] == 16 and grids["unbuildable"] == ["beta0.98", "beta0.99"]
    inc = run.actions[-1]["decision"]["value"]
    assert "beta0.98" not in inc["arms"]["iv"] and inc["arms"]["iv"] == []


# ----------------------------------------------------------------------------- item 8: the grid in the planner

def to_grids(tmp_path, world):
    run = Run(tmp_path, ctx_of(), dict(world, noise=0.0002))
    run.drive(until=lambda a, r: a["action"] == "decision" and a["decision"]["kind"] in ("grids", "unmeasurable"))
    return run


def test_08_d_rounding_raised_in_the_planner(tmp_path):
    run = to_grids(tmp_path, dict(round_eps={-1: 0.2}))
    g = run.decisions("grid")[0]
    assert g["value"]["candidates"] == [0, 1, 2] and g["marks"] == ["raised"]
    run = to_grids(tmp_path / "b", dict(round_eps={-1: 0.2, 0: 0.3}))
    assert run.decisions("grid")[0]["marks"] == ["raised", "raised_still_over"]


def test_08_e_edge_up_twice_then_fixed_and_stage3_redone(tmp_path):
    run = to_grids(tmp_path, dict(delta_inf=lambda k: 0.05 + 0.001 * k, k0=0.0, c=0.0))
    eta = run.decisions("eta_star")[0]
    assert eta["value"]["k_star"] == 7 and eta["marks"] == ["coarse_edge"]
    edges = run.decisions("edge")
    assert [e["value"]["added_up"] for e in edges] == [9, 10, None]
    assert edges[-1]["marks"] == ["edge_fixed"] and edges[-1]["value"]["fixed"]
    assert [e["grid_version"] for e in edges] == [1, 2, 3]
    s3v = {e["doc"]["grid_version"] for e in run.records["pieces"].values() if e["doc"]["kind"] == "s3"}
    assert s3v == {1, 2, 3}
    assert len(run.decisions("tau")) == 3
    assert run.actions[-1]["decision"]["value"]["candidates"] == [6, 7, 8, 9, 10]


def test_08_f_edge_down_blocked_by_rounding_and_down_added(tmp_path):
    w = dict(delta_inf=lambda k: 0.05 - 0.001 * k, k0=0.0, c=0.0)
    run = to_grids(tmp_path, dict(w, round_eps={-10: 0.2}))
    edges = run.decisions("edge")
    assert run.decisions("eta_star")[0]["value"]["k_star"] == -8
    assert edges[0]["marks"] == ["down_blocked"] and edges[0]["value"]["fixed"] and len(edges) == 1
    run = to_grids(tmp_path / "b", w)
    edges = run.decisions("edge")
    assert edges[0]["value"]["added_down"] == -10 and edges[0]["value"]["to_version"] == 2


def test_08_g_edge_both_sides_count_once_and_tau_fallback(tmp_path):
    w = dict(delta_inf=lambda k: 0.05 - 0.0001 * k * k, c=0.0001, k0_small=2, split_b=2000)
    run = to_grids(tmp_path, w)
    edges = run.decisions("edge")
    assert [(e["value"]["added_down"], e["value"]["added_up"]) for e in edges[:2]] == [(-2, 2), (-3, 3)]
    assert [e["value"]["adds"] for e in edges] == [1, 2, 2] and edges[-1]["value"]["fixed"]
    assert edges[-1]["marks"] == []
    run = to_grids(tmp_path / "b", dict(scale=0.85))
    assert run.decisions("tau")[0]["value"]["tau"] == 0.8 and run.decisions("edge")


# ----------------------------------------------------------------------------- item 13: records

def test_13_a_piece_state(tmp_path):
    td = tmp_path / "a1"
    assert RC.piece_state(td / "pieces" / "base_0001") is None
    doc = RC.make_piece_doc(dict(name="base_0001", point="l3_b262144_s2_P1", trial=1, kind="base", stage=None,
                                 grid_version=None, arm=None, b=None, histories=None, k=None, planned_after=0,
                                 first_measurement=False), ENV, dict(loss_bf16=3.0))
    RC.write_piece(td, doc, extra={"base_0001.pt": b"made up"})
    assert RC.piece_state(td / "pieces" / "base_0001") is True
    shas = json.loads((td / "pieces" / "base_0001.sha256.json").read_text())
    assert sorted(shas) == ["base_0001.json", "base_0001.pt"]
    (td / "pieces" / "base_0001.pt").write_bytes(b"changed")
    with pytest.raises(StopAndAsk, match="nothing is written over"):
        RC.piece_state(td / "pieces" / "base_0001")
    with pytest.raises(StopAndAsk, match="already there"):
        RC.write_piece(td, doc)


def test_13_b_sha256_file_is_written_last(tmp_path, monkeypatch):
    order = []
    real = C.write_checked

    def rec(path, text):
        order.append(Path(path).name)
        return real(path, text)
    monkeypatch.setattr(C, "write_checked", rec)
    doc = RC.make_piece_doc(dict(name="inf_0002", point="l3_b262144_s2_P1", trial=1, kind="inf", stage=None,
                                 grid_version=None, arm=None, b=None, histories=None, k=0, planned_after=0,
                                 first_measurement=False), ENV, dict(loss_after_bf16=2.9))
    RC.write_piece(tmp_path, doc)
    assert order == ["inf_0002.json", "inf_0002.sha256.json"]


def test_13_c_usable_pieces_and_commit(ref):
    pieces = ref["p1"].records["pieces"]
    ok, bad, differs = RC.usable(pieces, ENV)
    assert len(ok) == len(pieces) and not bad and not differs
    for key, val in (("gpu_name", "Other GPU"), ("torch", "2.15.0"), ("cuda", "12.0"),
                     ("code_sha256", {"todo7_compute.py": "2" * 64})):
        ok, bad, differs = RC.usable(pieces, dict(ENV, **{key: val}))
        assert not ok and len(bad) == len(pieces) and not differs
    ok, bad, differs = RC.usable(pieces, dict(ENV, commit="d" * 40))
    assert not ok and differs
    ok, bad, differs = RC.usable(pieces, dict(ENV, commit="d" * 40), accept_commits=("c" * 40,))
    assert len(ok) == len(pieces) and differs is False


def test_13_d_move_aside_and_unconfirmed(tmp_path):
    td = tmp_path / "a1"
    (td / "pieces").mkdir(parents=True)
    (td / "pieces" / "s4_0007.json").write_text("{}")
    (td / "pieces" / "s4_0007.pt.tmp").write_bytes(b"x")
    rec = RC.read_trial(td)
    assert rec["unconfirmed"] == ["pieces/s4_0007"]
    with pytest.raises(StopAndAsk, match="move them aside"):
        RC.load_records(tmp_path, 1, ENV)
    assert RC.move_aside(td, "20261229T010203Z") == ["pieces/s4_0007"]
    assert sorted(p.name for p in (td / "aside" / "20261229T010203Z" / "pieces").iterdir()) == \
        ["s4_0007.json", "s4_0007.pt.tmp"]
    assert RC.read_trial(td)["unconfirmed"] == []
    assert RC.piece_counts(tmp_path)["a1"]["aside"] == 1


def test_13_e_decision_numbers_kinds_and_sha_mismatch(ref):
    p1 = ref["p1"]
    decs = p1.records["decisions"]
    with pytest.raises(StopAndAsk, match="not numbered"):
        RC.next_action(p1.ctx, dict(pieces=p1.records["pieces"], decisions=decs[:2] + decs[3:]), p1.now())
    bad = copy.deepcopy(decs[:3])
    bad[1]["doc"]["kind"] = "b1hat"
    with pytest.raises(StopAndAsk, match="the plan needs grid"):
        RC.next_action(p1.ctx, dict(pieces=p1.records["pieces"], decisions=bad), p1.now())
    pieces = copy.deepcopy(p1.records["pieces"])
    name = decs[0]["doc"]["inputs"]["pieces"][0]["name"]
    pieces[name]["sha256"] = "f" * 64
    with pytest.raises(StopAndAsk, match="not there with its SHA-256"):
        RC.next_action(p1.ctx, dict(pieces=pieces, decisions=decs[:1]), p1.now())


def test_13_f_classify_stop():
    s = dict(time="t")
    assert RC.classify_stop(s, None) == "disconnect"
    assert RC.classify_stop(s, dict(exception_type="OSError", drive_io=True)) == "drive_failure"
    assert RC.classify_stop(s, dict(exception_type="ValueError", drive_io=False)) == "tool_exception"
    assert RC.classify_stop(s, dict(exception_type="ValueError")) == "tool_exception"
    assert RC.classify_stop(s, dict(exit_code=1)) == "tool_exception"
    assert RC.classify_stop(s, dict(exit_code=0)) == "end"


def test_13_g_lock():
    me = dict(runtime_id="r1", boot_id="b1", pid=10)
    other = dict(runtime_id="r2", boot_id="b2", pid=11, last_record=1000.0)
    assert RC.lock_ok([other], 1000.0 + 1800.0, me) is True
    assert RC.lock_ok([other], 1000.0 + 1799.0, me) is False
    assert RC.lock_ok([dict(other, process_end=True)], 1001.0, me) is True
    assert RC.lock_ok([dict(me, last_record=1000.0)], 1001.0, me) is True
    assert RC.lock_ok([dict(other, last_record="2026-12-29T10:00:00Z")], "2026-12-29T10:29:59Z", me) is False


# ----------------------------------------------------------------------------- items 15 and 16

def test_15_a_nothing_on_the_screen(tmp_path, capsys):
    run = Run(tmp_path, ctx_of(), dict(noise=0.001))
    run.drive(until=lambda a, r: a["action"] == "piece" and a["kind"] == "s4")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_15_b_stop_texts_carry_no_value(tmp_path):
    texts = []
    run = Run(tmp_path, ctx_of(), dict(L0=math.inf))
    with pytest.raises(StopAndAsk) as e:
        run.drive()
    texts.append(str(e.value))
    run = Run(tmp_path / "b", ctx_of())
    run.drive(until=lambda a, r: a["action"] == "decision")
    run.records["pieces"]["base_0009"] = None
    with pytest.raises(Exception) as e:
        RC.next_action(run.ctx, dict(pieces={k: v for k, v in run.records["pieces"].items() if v}, decisions=[
            dict(name="d001_eta_star", sha256="0" * 64, doc=dict(number=2, point="l3_b262144_s2_P1"))]), run.now())
    texts.append(str(e.value))
    for t in texts:
        assert "FAKERUNIDD7" not in t and "0.0123456789" not in t and not re.search(r"[0-9]\.[0-9]", t)


def test_16_the_same_inputs_give_the_same_bytes(ref, tmp_path):
    run = Run(tmp_path, ctx_of())
    assert run.drive()["action"] == "end"
    assert tree_bytes(run.td) == tree_bytes(ref["p1"].td)


def test_12_p2_reestimate_does_not_fit(ref, tmp_path):
    run = Run(tmp_path, ctx_of(q=2, p1=p1_refs(ref["p1"]), cap=2000.0))
    assert run.drive()["action"] == "end"
    assert run.kinds()[-2:] == ["p2_reestimate", "done"]
    assert run.decisions("p2_reestimate")[0]["value"]["fits"] is False
    assert run.decisions("done")[0]["value"] == dict(measured=False, reason="cap_unmeasured", arms={})
    assert any(e["doc"]["kind"] == "s3" for e in run.records["pieces"].values())  # the search stays recorded
    assert not any(e["doc"]["kind"] == "s4" for e in run.records["pieces"].values())


# ----------------------------------------------------------------------------- part 20c: M1 and N3 in the planner

@pytest.mark.parametrize("B1,mode", [(3000.0, ("value", "only_32768")), (1e6, ("ge32768",))])
def test_20c_a_stage3_measures_16384_when_b1hat_is_above_2_to_the_14_5(tmp_path, B1, mode):
    """Part 20c sec. 4.2 3: B1hat above 2^14.5 = 23,170 sequences (the old start was [1024, 4096, 32768]); version
    (i)'s search measures b = 16,384 and starts at 1,024, 4,096 and 16,384."""
    run = Run(tmp_path, ctx_of(), dict(B1=B1))
    run.drive(until=lambda a, r: a["action"] == "decision" and a["decision"]["kind"] == "tau")
    b1 = run.decisions("b1hat")[0]["value"]
    assert b1["mode"] in mode and RC.unjson(b1["B1hat"]) > 2 ** 14.5
    s3 = sorted(e["doc"]["b"] for e in run.records["pieces"].values() if e["doc"]["kind"] == "s3")
    assert 16384 in s3 and {1024, 4096, 16384} <= set(s3)
    # planned order: the start's points from the smallest, two pieces (8 histories each) per point
    order = sorted(run.records["pieces"].values(), key=lambda e: RC.piece_number(e["name"]))
    s3_order = [e["doc"]["b"] for e in order if e["doc"]["kind"] == "s3" and e["doc"]["grid_version"] == 1]
    assert s3_order[:6] == [1024, 1024, 4096, 4096, 16384, 16384]


def records_copy(run):
    return json.loads(json.dumps(run.records))


def first_piece(recs, kind):
    return min((n for n, e in recs["pieces"].items() if e["doc"]["kind"] == kind), key=RC.piece_number)


@pytest.mark.parametrize("bad", [None, "0.5"])
def test_20c_b_alpha_that_is_not_a_number_stops_the_planner(ref, bad):
    """Part 20c sec. 3 N3: a null or a string alpha in a stage 2 or a version (ii) piece stops; a non-finite one (the
    float jsonable's form reads back as) does not."""
    run = ref["p1"]
    # stage 2: read on every walk
    recs = records_copy(run)
    name = first_piece(recs, "s2")
    h = recs["pieces"][name]["doc"]["histories"][0]
    recs["pieces"][name]["doc"]["payload"]["alpha"][str(h)] = bad
    with pytest.raises(StopAndAsk, match=f"^piece {name}: payload alpha of history {h} is not a number$"):
        RC.next_action(run.ctx, recs, run.now())
    with pytest.raises(StopAndAsk, match="payload alpha of history"):
        RC.recompute_decisions(run.ctx, recs["pieces"], recs["decisions"])
    # version (ii): read when its extend decision is computed (recompute, replay, or before it is recorded)
    recs = records_copy(run)
    name = first_piece(recs, "s4ii")
    h = recs["pieces"][name]["doc"]["histories"][0]
    recs["pieces"][name]["doc"]["payload"]["alpha"][str(h)] = bad
    with pytest.raises(StopAndAsk, match=f"^piece {name}: payload alpha of history {h} is not a number$"):
        RC.recompute_decisions(run.ctx, recs["pieces"], recs["decisions"])
    with pytest.raises(StopAndAsk, match="payload alpha of history"):
        RC.replay(run.ctx, recs["pieces"], recs["decisions"])
    n_ext = next(d["doc"]["number"] for d in recs["decisions"] if d["doc"]["kind"] == "extend"
                 and d["doc"]["value"]["version"] == "v2")
    with pytest.raises(StopAndAsk, match="payload alpha of history"):
        RC.next_action(run.ctx, dict(pieces=recs["pieces"], decisions=recs["decisions"][:n_ext - 1]), run.now())


def test_20c_c_non_finite_alpha_is_a_number(ref):
    run = ref["p1"]
    recs = records_copy(run)
    name = first_piece(recs, "s4ii")
    h = recs["pieces"][name]["doc"]["histories"][0]
    recs["pieces"][name]["doc"]["payload"]["alpha"][str(h)] = {"infinite": True, "sign": "negative"}
    rows = RC.alpha_rows([recs["pieces"][name]])
    assert rows[h] == -INF
    rc = RC.recompute_decisions(run.ctx, recs["pieces"], recs["decisions"])
    assert rc["same"] is False  # the value changes a decision, but nothing stops on its type
    assert RC.alpha_rows([run.records["pieces"][name]]) == {
        int(k): v for k, v in run.records["pieces"][name]["doc"]["payload"]["alpha"].items()}
