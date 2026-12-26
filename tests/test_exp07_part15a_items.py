"""exp07 part 15a (the request of 2026-12-26, sec. 7.1, item 1): todo5_items on made-up todo4/ folders (the groups,
the required and appendix runs, a run's checkpoints, the estimate plan, the FOR_CD lookup). Only the part 15a world
file is imported; every number is made up.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part15a_world import I4, I5, T, C, build_world, write_json, write_jsonl  # noqa: E402


# ----------------------------------------------------------------------------- a minimal todo4/ tree

def min_tree(root, added=None, *, states=None, results=None, skip=()):
    """rule13 files with the added batches, and each group's group.json and state.json (done, empty result)."""
    added = dict(added or {})
    t4 = Path(root) / "todo4"
    for line in (1, 2, 3):
        write_json(t4 / "decisions" / f"rule13_l{line}.json", dict(value=dict(added=added.get(line, []), consult=[])))
        polar, mu = I4.LINES[line]
        for b in I4.line_batches(line, added.get(line, [])):
            if (line, b) in skip:
                continue
            gid = I4.group_id(line, b)
            write_json(t4 / "groups" / gid / "group.json", dict(group_id=gid, polar=polar, mu=mu, batch_tokens=b))
            st = dict(state=(states or {}).get((line, b), "done"), marks=["m"],
                      result=(results or {}).get((line, b), {}))
            write_json(t4 / "groups" / gid / "state.json", st)
    return t4


@pytest.mark.parametrize("added", [{}, {3: [I4.ADD_HIGH]}, {1: [I4.ADD_LOW]}, {2: [I4.ADD_LOW, I4.ADD_HIGH]},
                                   {1: [I4.ADD_HIGH, I4.ADD_LOW], 3: [I4.ADD_LOW]}])
def test_read_groups_takes_rule_13s_added_batches(tmp_path, added):
    min_tree(tmp_path, added)
    groups = I5.read_groups(tmp_path)
    want = sorted((line, b) for line in (1, 2, 3) for b in I4.line_batches(line, added.get(line, [])))
    assert [(g["line"], g["batch"]) for g in groups] == want
    g = groups[0]
    assert set(g) == {"line", "batch", "group_id", "state", "marks", "selected", "result", "polar", "mu",
                      "batch_tokens", "sha256"}
    assert g["marks"] == ["m"] and g["polar"] == I4.LINES[g["line"]][0] and g["mu"] == I4.LINES[g["line"]][1]
    assert g["sha256"]["group.json"] == C.sha256_file(tmp_path / "todo4" / "groups" / g["group_id"] / "group.json")


def test_read_groups_stops_on_rule_13_files(tmp_path):
    t4 = min_tree(tmp_path)
    (t4 / "decisions" / "rule13_l2.json").unlink()
    with pytest.raises(ValueError, match="rule13_l2.json is not there"):
        I5.read_groups(tmp_path)
    write_json(t4 / "decisions" / "rule13_l2.json", dict(value=dict(added=[], consult=["S1 or S2 is missing"])))
    with pytest.raises(ValueError, match="non-empty consult"):
        I5.read_groups(tmp_path)
    write_json(t4 / "decisions" / "rule13_l2.json", dict(value=dict(added=None, consult=[])))
    with pytest.raises(ValueError, match="added is not a list"):
        I5.read_groups(tmp_path)
    write_json(t4 / "decisions" / "rule13_l2.json", dict(added=[], consult=[]))
    with pytest.raises(ValueError, match="has no value"):
        I5.read_groups(tmp_path)


def test_read_groups_stops_on_a_missing_or_extra_group(tmp_path):
    min_tree(tmp_path, skip={(2, 131072)})
    with pytest.raises(ValueError, match="exp07-todo4-l2_b131072: group.json or state.json"):
        I5.read_groups(tmp_path)
    t4 = min_tree(tmp_path / "b")
    write_json(t4 / "groups" / I4.group_id(3, I4.ADD_LOW) / "group.json", {})
    with pytest.raises(ValueError, match="outside rule 13's"):
        I5.read_groups(tmp_path / "b")
    (t4 / "groups" / "notes").mkdir()  # a folder that is not a production group is not refused
    (t4 / "groups" / I4.group_id(3, I4.ADD_LOW) / "group.json").unlink()
    (t4 / "groups" / I4.group_id(3, I4.ADD_LOW)).rmdir()
    assert len(I5.read_groups(tmp_path / "b")) == 12


@pytest.mark.parametrize("field,value", [("polar", "svd"), ("mu", 0.5), ("batch_tokens", 65536), ("mu", None)])
def test_read_groups_stops_on_a_group_json_of_another_line_or_batch(tmp_path, field, value):
    t4 = min_tree(tmp_path)
    gid = I4.group_id(3, 262144)
    g = json.loads((t4 / "groups" / gid / "group.json").read_text())
    g[field] = value
    write_json(t4 / "groups" / gid / "group.json", g)
    with pytest.raises(ValueError, match=f"groups/{gid}/group.json"):
        I5.read_groups(tmp_path)


@pytest.mark.parametrize("state", ["running", "consult", None])
def test_read_groups_stops_on_a_state_other_than_done_or_unreached(tmp_path, state):
    min_tree(tmp_path, states={(1, 65536): state})
    with pytest.raises(ValueError, match="is not done or unreached"):
        I5.read_groups(tmp_path)
    min_tree(tmp_path / "u", states={(1, 65536): "unreached"})
    assert {g["state"] for g in I5.read_groups(tmp_path / "u")} == {"done", "unreached"}


# ----------------------------------------------------------------------------- the runs

def result(line, b, *, s2=True, sel_row_id=None):
    rid1 = f"r{line}_{b}_s1"
    pts = [dict(point=3, run_id=f"r{line}_{b}_p3"), dict(point=4, run_id=sel_row_id or rid1),
           dict(point=5, run_id=f"r{line}_{b}_p5")]
    return dict(points=pts, selected=dict(point=4, run_id=rid1), seed2=dict(run_id=f"r{line}_{b}_s2") if s2 else None)


def all_results(added=None):
    added = dict(added or {})
    return {(line, b): result(line, b) for line in (1, 2, 3) for b in I4.line_batches(line, added.get(line, []))}


def test_required_runs_order_and_seed_1s_run_id(tmp_path):
    min_tree(tmp_path, results=all_results())
    rows = I5.required_runs(I5.read_groups(tmp_path))
    assert [(r["index"], r["order"], r["line"], r["batch"], r["seed"], r["run_id"], r["role"]) for r in rows] == [
        (1, 1, 3, 262144, 2, "r3_262144_s2", "required"), (2, 2, 3, 65536, 2, "r3_65536_s2", "required"),
        (3, 3, 2, 262144, 2, "r2_262144_s2", "required"), (4, 4, 1, 262144, 2, "r1_262144_s2", "required"),
        (5, 5, 3, 262144, 1, "r3_262144_s1", "required"), (6, 5, 2, 262144, 1, "r2_262144_s1", "required"),
        (7, 5, 1, 262144, 1, "r1_262144_s1", "required")]
    assert rows[0]["group_id"] == I4.group_id(3, 262144)


def test_required_runs_stop(tmp_path):
    res = all_results()
    res[(2, 262144)] = result(2, 262144, sel_row_id="another")
    min_tree(tmp_path / "a", results=res)
    with pytest.raises(ValueError, match="not result.selected.run_id"):
        I5.required_runs(I5.read_groups(tmp_path / "a"))
    res = all_results()
    res[(1, 262144)] = result(1, 262144, s2=False)
    min_tree(tmp_path / "b", results=res)
    with pytest.raises(ValueError, match="no seed-2 run"):
        I5.required_runs(I5.read_groups(tmp_path / "b"))
    min_tree(tmp_path / "c", results=all_results(), states={(3, 65536): "unreached"})
    with pytest.raises(ValueError, match="line 3 at 65536 is not done"):
        I5.required_runs(I5.read_groups(tmp_path / "c"))
    res = all_results()
    res[(3, 262144)] = dict(points=[], selected=None, seed2=dict(run_id="x"))
    min_tree(tmp_path / "d", results=res)
    with pytest.raises(ValueError, match="result.selected is not there"):
        I5.required_runs(I5.read_groups(tmp_path / "d"))
    res = all_results()
    res[(3, 262144)]["points"].append(dict(point=4, run_id="twice"))
    min_tree(tmp_path / "e", results=res)
    with pytest.raises(ValueError, match="2 rows at the selected point"):
        I5.required_runs(I5.read_groups(tmp_path / "e"))


def test_appendix_runs_order_with_both_added_batches_and_skips(tmp_path):
    added = {1: [I4.ADD_HIGH, I4.ADD_LOW], 3: [I4.ADD_LOW, I4.ADD_HIGH], 2: [I4.ADD_LOW]}
    res = all_results(added)
    res[(2, 131072)] = result(2, 131072, s2=False)
    min_tree(tmp_path, added, results=res, states={(1, 524288): "unreached"})
    out = I5.appendix_runs(I5.read_groups(tmp_path))
    assert [(r["line"], r["batch"]) for r in out["rows"]] == [
        (3, 524288), (2, 524288), (3, 131072), (1, 131072), (2, 65536), (1, 65536),
        (3, I4.ADD_HIGH), (1, I4.ADD_HIGH), (3, I4.ADD_LOW), (2, I4.ADD_LOW), (1, I4.ADD_LOW)]
    assert [r["index"] for r in out["rows"]] == list(range(1, 12))
    assert all(r["order"] == 6 and r["role"] == "appendix" and r["seed"] == 2 for r in out["rows"])
    assert out["rows"][0]["run_id"] == "r3_524288_s2"
    assert out["skipped"] == [
        dict(line=1, batch=524288, group_id=I4.group_id(1, 524288), reason="the group is unreached"),
        dict(line=2, batch=131072, group_id=I4.group_id(2, 131072), reason="the group has no seed-2 run")]


def test_appendix_runs_without_added_batches(tmp_path):
    min_tree(tmp_path, results=all_results())
    out = I5.appendix_runs(I5.read_groups(tmp_path))
    assert [(r["line"], r["batch"]) for r in out["rows"]] == [(3, 524288), (2, 524288), (1, 524288), (3, 131072),
                                                              (2, 131072), (1, 131072), (2, 65536), (1, 65536)]
    assert out["skipped"] == []


# ----------------------------------------------------------------------------- a run's checkpoints

def ckpt_run(d, rows, *, B=64, max_steps=20, common=6, last=8, files=None, mirror=None):
    """A run folder with config.json, end.json and the given ckpt_index rows; files and the mirror log follow the rows
    unless given."""
    d = Path(d)
    write_json(d / "config.json", dict(run=dict(batch_tokens=B, max_steps=max_steps, common_step=common)))
    write_json(d / "end.json", dict(steps=last, status="complete"))
    write_jsonl(d / "ckpt_index.jsonl", rows)
    for r in rows if files is None else files:
        p = d / r["file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"ckpt {r['step']}".encode())
    m = [dict(file=r["file"], step=r["step"], sha256=r["sha256"], result="ok") for r in rows] if mirror is None \
        else mirror
    write_jsonl(d / "mirror_log.jsonl", m)
    return d


def row(d, step, *, B=64, file=None, tokens=None, sha=None):
    f = file or f"ckpt/{T.ckpt_name(step)}"
    return dict(step=step, tokens=step * B if tokens is None else tokens, file=f,
                sha256=sha or C.sha256_bytes(f"ckpt {step}".encode()))


def test_run_checkpoints_kinds_and_order(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "GRID_T0", 64)  # the token grid from 64 tokens: grid4 1, 2, 3, 4, 6, 8, 12, 16
    assert T.grid_steps(64, 20, 4) == [1, 2, 3, 4, 6, 8, 12, 16] and T.grid_steps(64, 20, 8) == [1, 2, 4, 8, 16]
    d = tmp_path / "run_a"
    rows = [row(d, s) for s in (8, 3, 1, 6, 4, 5, 2)]  # written out of order
    ckpt_run(d, rows)
    out = I5.run_checkpoints(d)
    assert [c["step"] for c in out["included"]] == [1, 2, 3, 4, 5, 6, 8] and out["excluded"] == []
    kinds = {c["step"]: c["kinds"] for c in out["included"]}
    assert kinds == {1: ["grid4", "grid8"], 2: ["grid4", "grid8"], 3: ["grid4"], 4: ["grid4", "grid8"], 5: [],
                     6: ["grid4", "common"], 8: ["grid4", "grid8", "last"]}
    c = out["included"][0]
    assert c == dict(step=1, tokens=64, file="ckpt/step0000001.pt", ckpt=str(d / "ckpt/step0000001.pt"),
                     sha256=rows[2]["sha256"], kinds=["grid4", "grid8"])
    assert (out["run_id"], out["batch_tokens"], out["max_steps"], out["common_step"], out["last_step"]) == (
        "run_a", 64, 20, 6, 8)


def test_run_checkpoints_each_reason_to_exclude(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "GRID_T0", 64)
    d = tmp_path / "run_b"
    good = row(d, 1)
    pre = row(d, 2, file="ckpt/pre_resume1/step0000002.pt")
    wrong_name = row(d, 3, file="ckpt/step0000004.pt")
    bad_form = row(d, 4, file="ckpt/step4.pt")
    gone = row(d, 5)
    not_ok = row(d, 6)
    other_sha = row(d, 7)
    twice_a, twice_b = row(d, 8), row(d, 8)
    tok = row(d, 9, tokens=9 * 64 + 1)
    rows = [good, pre, wrong_name, bad_form, gone, not_ok, other_sha, twice_a, twice_b, tok]
    files = [r for r in rows if r is not gone]
    mirror = [dict(file=r["file"], sha256=r["sha256"], result="ok") for r in rows]
    mirror += [dict(file=not_ok["file"], sha256=not_ok["sha256"], result="error: copy failed"),
               dict(file=other_sha["file"], sha256="0" * 64, result="ok")]  # the last row of a file counts
    ckpt_run(d, rows, files=files, mirror=mirror, last=9)
    out = I5.run_checkpoints(d)
    assert [c["step"] for c in out["included"]] == [1]
    assert [(e["step"], e["reason"]) for e in out["excluded"]] == [
        (2, "under ckpt/pre_resume<n>/ (set aside by a resume)"),
        (3, "file is not ckpt/step<7 digits>.pt of its own step"),
        (4, "file is not ckpt/step<7 digits>.pt of its own step"),
        (5, "the file is not there"),
        (6, "the last mirror_log.jsonl row of the file is not ok"),
        (7, "the last mirror_log.jsonl row's sha256 is not ckpt_index.jsonl's"),
        (8, "the step has more than one row"), (8, "the step has more than one row"),
        (9, "tokens is not step x batch_tokens")]
    # a file without any mirror row
    d2 = tmp_path / "run_c"
    ckpt_run(d2, [row(d2, 1)], mirror=[])
    assert I5.run_checkpoints(d2)["excluded"][0]["reason"] == "the last mirror_log.jsonl row of the file is not ok"


# ----------------------------------------------------------------------------- the estimate plan

def test_estimate_plan_order_prefix_and_consult(tmp_path):
    w = build_world(tmp_path / "w")
    groups = I5.read_groups(w.root)
    req = I5.required_runs(groups)
    app = I5.appendix_runs(groups)["rows"][:2]
    # one excluded checkpoint in a required run and one in an appendix run
    for r in (req[1], app[0]):
        rd = I5.run_dir(w.root, r["run_id"])
        idx = [json.loads(x) for x in (rd / "ckpt_index.jsonl").read_text().splitlines()]
        (rd / idx[0]["file"]).unlink()
    plan = I5.estimate_plan(w.root, req + app, tmp_path / "est")
    assert plan["format"] == "exp07-todo5-plan-1"
    json.loads(json.dumps(plan))  # JSON as it is
    order = []
    for r in plan["rows"]:
        if not order or order[-1] != r["run_id"]:
            order.append(r["run_id"])
    assert order == [r["run_id"] for r in req + app]
    for rid in order:
        steps = [r["step"] for r in plan["rows"] if r["run_id"] == rid]
        assert steps == sorted(steps)
        ck = I5.run_checkpoints(I5.run_dir(w.root, rid))
        assert steps == [c["step"] for c in ck["included"]]
    r0 = plan["rows"][0]
    assert set(r0) == {"run_id", "line", "batch", "seed", "role", "step", "tokens", "kinds", "ckpt", "ckpt_sha256",
                       "val_jsonl", "out_prefix"}
    assert r0["out_prefix"] == str(tmp_path / "est" / r0["run_id"] / f"step{r0['step']:07d}")
    assert r0["val_jsonl"] == str(I5.run_dir(w.root, r0["run_id"]) / "val.jsonl")
    assert r0["tokens"] == r0["step"] * r0["batch"] and r0["role"] == "required"
    assert [c["run_id"] for c in plan["consult"]] == [req[1]["run_id"]]
    assert [e["run_id"] for e in plan["excluded"]] == [req[1]["run_id"], app[0]["run_id"]]
    assert plan["excluded"][1]["role"] == "appendix"


def test_run_records(tmp_path):
    w = build_world(tmp_path / "w")
    rid = I5.required_runs(I5.read_groups(w.root))[0]["run_id"]
    rec = I5.run_records(w.root, rid)
    assert rec["config"]["run"]["run_id"] == rid and rec["end"]["status"] == "complete"
    assert set(rec["sha256"]) == {"config.json", "end.json", "val.jsonl", "ckpt_index.jsonl"}
    assert rec["val_rows"][0]["step"] == 0 and rec["ckpt_index"]
    (I5.run_dir(w.root, rid) / "end.json").unlink()
    with pytest.raises(ValueError, match="end.json is not there"):
        I5.run_records(w.root, rid)


# ----------------------------------------------------------------------------- the FOR_CD lookup

def test_cd_lookup():
    doc = dict(a=dict(b=[dict(line=1, batch=2, x=10), dict(line=3, batch=4, x=dict(y=5))]), c={"k1": 1, "k2": 2})
    assert I5.cd_lookup(doc, "a/b/[line=3,batch=4]/x/y") == [5]
    assert I5.cd_lookup(doc, "a/b/*/line") == [1, 3]
    assert I5.cd_lookup(doc, "c/*") == [1, 2]
    for bad, what in (("a/b/[line=2]/x", "0 elements"), ("a/z", "no key z"), ("a/b/*/x/y", "no key y")):
        with pytest.raises(KeyError, match=what):
            I5.cd_lookup(doc, bad)
    with pytest.raises(KeyError, match="2 elements"):
        I5.cd_lookup(dict(r=[dict(k=1), dict(k=1)]), "r/[k=1]")
    with pytest.raises(KeyError, match="nothing under"):
        I5.cd_lookup(dict(r=[]), "r/*")
    rows = dict(r=[dict(status="estimated", v=dict(t=1)), dict(status="nonfinite_weights", v=None),
                   dict(status="estimated", v=dict(t=3))])
    assert I5.cd_lookup(rows, "r/*[status=estimated]/v/t") == [1, 3]
    with pytest.raises(KeyError, match="no key t"):
        I5.cd_lookup(rows, "r/*/v/t")
    with pytest.raises(KeyError, match=r"no element matches \*\[status=other\]"):
        I5.cd_lookup(rows, "r/*[status=other]/v")
