"""exp07 part 20b (the request of 2026-12-29, sec. 5.1 items 7, 9, 10 and 11): todo7_analysis analyze on the made-up
todo5 world and the made-up measurement (tests/test_exp07_part20b_world.py). Every number here is made up."""
import ast
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exp07_part20b_world as W  # noqa: E402

C, RC, R, CP, FE, FA = W.C, W.RC, W.R, W.CP, W.FE, W._load("todo5_figa", "exp07_todo5_figa")
A = W._load("todo7_analysis", "exp07_todo7_analysis")
StopAndAsk = W.StopAndAsk
OUT_FILES = ["figD_appendix_v2.pdf", "figD_appendix_v2.png", "figD_captions.md", "figD_main.pdf", "figD_main.png",
             "figD_results.json", "figD_tables.md", "manifest.json"]
P1, P2 = RC.POINT_NAMES[1], RC.POINT_NAMES[2]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("figD20b")
    res = W.make_reserved(d / "reserved")
    root = W.build(d, res)
    inp = W.read(root, res)
    W.write_inputs_json(root, inp)
    runs = W.measure_world(root, inp)
    return dict(d=d, res=res, root=root, inp=inp, runs=runs)


def copy_root(base, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(base["root"], root)
    return root


def run_analyze(root, res, out):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = A.main(W.analyze_args(root, res, out))
    return code, buf.getvalue()


def stops(root, res, out, text):
    code, screen = run_analyze(root, res, out)
    assert code == 1 and screen.startswith("analyze: stopped (StopAndAsk: "), screen
    assert text in screen, screen
    assert W.RID_MARK not in screen and W.LR_TEXT not in screen and str(root) not in screen
    assert not Path(out).exists()
    return screen


def tree(out):
    return {p.name: p.read_bytes() for p in sorted(Path(out).iterdir())}


# ----------------------------------------------------------------------------- item 7: the whole analysis

def test_07_a_analyze_writes_every_output(base, tmp_path):
    root = copy_root(base, tmp_path)
    out = tmp_path / "out"
    code, screen = run_analyze(root, base["res"], out)
    assert code == 0, screen
    lines = screen.splitlines()
    files = tree(out)
    assert sorted(files) == OUT_FILES
    assert lines[0] == "analyze: complete" and len(lines) == 1 + len(OUT_FILES)
    for line, name in zip(lines[1:], OUT_FILES):
        assert line == f"{name} {C.sha256_file(out / name)}"
    # item 9: no value, word or run_id on the screen; no run_id or learning rate in any output
    for word in A.WORDS + (A.CTRL_OK, A.CTRL_IMPRECISE, "e+0", "token"):
        assert word not in screen
    assert W.RID_MARK not in screen and W.LR_TEXT not in screen
    for name, data in files.items():
        if name.endswith((".json", ".md")):
            t = data.decode()
            assert W.RID_MARK not in t and W.LR_TEXT not in t and repr(W.LR_FAKE) not in t, name
    res = json.loads(files["figD_results.json"])
    assert res["format"] == A.RESULTS_FORMAT and res["gpu"] == dict(names=[W.ENV["gpu_name"]], kind="a100")
    assert set(res["P1"]["arms"]) == {f"v1:{a}" for a in CP.ARMS} | {"v2:beta0", "v2:beta0.95"}
    b0 = res["P1"]["arms"]["v1:beta0"]
    assert b0["n_hist"] == 96 and len(b0["crossings"]) == R.N_RESAMPLE and res["P1"]["beta0_48"]["n_hist"] == 48
    assert res["P2"]["measured"] and set(res["P2"]["arms"]) == {"v1:beta0", "v1:beta0.95"}
    assert all(a["n_hist"] == 48 for a in res["P2"]["arms"].values())
    assert res["P1"]["main"]["word"] in A.WORDS and res["P1"]["control"] in A.CTRL_CASE
    assert all(res["estimators"]["composite"][a]["value"] is not None for a in CP.ARMS)
    man = json.loads(files["manifest.json"])
    assert man["outputs"] == {n: C.sha256_file(out / n) for n in OUT_FILES if n != "manifest.json"}
    paths = [f["path"] for f in man["inputs"]["files"]]
    assert any("<run>" in p for p in paths) and not any(W.RID_MARK in p for p in paths)
    n_recs = sum(len(r.records["pieces"]) + len(r.records["decisions"]) for r in base["runs"].values())
    assert len(man["inputs"]["records"]) == n_recs
    assert man["inputs"]["inputs_json"] == [dict(path=f"todo7/inputs/{W.INPUTS_TIME}/inputs.json",
                                                 sha256=C.sha256_file(root / "todo7" / "inputs" / W.INPUTS_TIME /
                                                                      "inputs.json"))]
    tables = files["figD_tables.md"].decode()
    assert "表D-1" in tables and "表D-2" in tables and A.D2_SENTENCE in tables and A.V2_SENTENCE in tables
    # the crossings rebuilt from the pieces are the planner's (the last extend decision of each arm)
    for tag, a in res["P1"]["arms"].items():
        arm = tag.split(":")[1]
        ext = [d["doc"] for d in base["runs"]["P1"].records["decisions"]
               if d["doc"]["kind"] == "extend" and d["doc"]["value"]["arm"] == arm
               and d["doc"]["value"]["version"] == tag[:2]]
        rs = RC.unjson(ext[-1]["value"])["resample"][str(a["n_hist"])]
        assert (rs["lower"], rs["upper"], rs["crossing"]) == (FE_num(a["lower"]), FE_num(a["upper"]), a["crossing"])


def FE_num(x):
    return W.FB.num(x)


def test_07_b_compute_results_is_the_file_and_the_same_inputs_give_the_same_bytes(base, tmp_path):
    root = copy_root(base, tmp_path)
    assert run_analyze(root, base["res"], tmp_path / "o1")[0] == 0
    assert run_analyze(root, base["res"], tmp_path / "o2")[0] == 0
    assert tree(tmp_path / "o1") == tree(tmp_path / "o2")
    inp = W.read(root, base["res"])
    mats = A.read_materials(root, inp)
    res = A.compute_results(inp, A.collect_records(root, inp), mats)
    assert FA.json_str(res) == (tmp_path / "o1" / "figD_results.json").read_text()
    # an output folder that is there is refused
    code, screen = run_analyze(root, base["res"], tmp_path / "o1")
    assert code == 1 and "the output folder exists" in screen


def test_07_c_inputs_json_differs_or_is_missing(base, tmp_path):
    root = copy_root(base, tmp_path)
    f = root / "todo7" / "inputs" / W.INPUTS_TIME / "inputs.json"
    f.write_text(f.read_text().replace('"ok": true', '"ok": false', 1))
    stops(root, base["res"], tmp_path / "out", "is not the inputs read now")
    shutil.rmtree(root / "todo7" / "inputs")
    stops(root, base["res"], tmp_path / "out", "todo7/inputs/ holds no inputs.json")


def test_07_d_materials(base, tmp_path):
    inp = base["inp"]
    bad = dict(inp, files=[dict(f, sha256="0" * 64) if f["path"].endswith(A.PT_SUFFIX) else f
                           for f in inp["files"]])
    with pytest.raises(StopAndAsk, match="SHA-256 is not read_inputs'"):
        A.read_materials(base["root"], bad)
    for case, kw, text in (("K", dict(K_ck=W.STEP1 + 5), "run.K is not the expected one"),
                           ("polar", dict(materials=dict(W.made_up_materials(step=W.STEP1),
                                                         run=dict(W.made_up_materials(step=W.STEP1)["run"],
                                                                  polar="svd"))), "run.polar"),
                           ("token", dict(main_A_U=dict(W.main_A_U_of(W.made_up_materials(step=W.STEP1)),
                                                        token=123.0)), "main_A_U token is not figB_P.json's")):
        d = tmp_path / case
        root = W.build(d, base["res"], **kw)
        inp2 = W.read(root, base["res"])
        W.write_inputs_json(root, inp2)
        stops(root, base["res"], d / "out", text)


def p1_trial(root):
    return RC.point_dir(root, P1) / "a1"


def test_07_e_records_checks(base, tmp_path):
    res = base["res"]
    # a decision's piece SHA-256
    root = copy_root(base, tmp_path / "a")
    f = p1_trial(root) / "decisions" / "d001_eta_star.json"
    W.rewrite(f, lambda d: d["inputs"]["pieces"][0].update(sha256="0" * 64))
    stops(root, res, tmp_path / "a" / "out", "is not there with its SHA-256")
    # a changed decision: the replay is not the same
    root = copy_root(base, tmp_path / "b")
    f = p1_trial(root) / "decisions" / "d002_grid.json"
    W.rewrite(f, lambda d: d.update(marks=["made_up"]))
    stops(root, res, tmp_path / "b" / "out", "is not the same to its end")
    # records that stop before the end
    root = copy_root(base, tmp_path / "c")
    decs = sorted(p for p in (p1_trial(root) / "decisions").iterdir())
    for p in decs[-2:]:
        p.unlink()
    stops(root, res, tmp_path / "c" / "out", "is not the same to its end")
    # P2's p1_decisions are not P1's
    root = copy_root(base, tmp_path / "d")
    f = RC.point_dir(root, P2) / "a1" / "decisions" / "d001_eta_star.json"
    W.rewrite(f, lambda d: d["inputs"]["p1_decisions"][0].update(sha256="0" * 64))
    stops(root, res, tmp_path / "d" / "out", "p1_decisions are not P1's records")
    # an unconfirmed file
    root = copy_root(base, tmp_path / "e")
    (p1_trial(root) / "pieces" / "s4_9999.json").write_text("{}")
    stops(root, res, tmp_path / "e" / "out", "unconfirmed files")
    # no P1 folder
    root = copy_root(base, tmp_path / "f")
    shutil.rmtree(RC.point_dir(root, P1))
    stops(root, res, tmp_path / "f" / "out", f"{P1}: the point folder is not there")
    # no P2 folder while P1 ended with (x) in
    root = copy_root(base, tmp_path / "g")
    shutil.rmtree(RC.point_dir(root, P2))
    stops(root, res, tmp_path / "g" / "out", "P2 should have been measured")


def test_07_f_gpu_names(base, tmp_path):
    for case, name, text in (("two", "NVIDIA H100 80GB HBM3", "more than one kind"),
                             ("unknown", "Made-up GPU", "not a known A100 or H100 name")):
        d = tmp_path / case
        root = W.build(d, base["res"])
        inp = W.read(root, base["res"])
        W.write_inputs_json(root, inp)
        W.measure_world(root, inp, env2=dict(W.ENV, gpu_name=name))
        stops(root, base["res"], d / "out", text)


# ----------------------------------------------------------------------------- item 10: the tool record

def load_closure():
    seen, todo = set(), list(A.TOOL_START)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        tree_ = ast.parse((W.EXP / f).read_text(encoding="utf-8"))
        for node in ast.walk(tree_):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_load" and node.args and \
                    isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                todo.append(node.args[0].value + ".py")
    return sorted(seen)


def test_10_the_tool_record_is_the_load_closure(base, tmp_path):
    root = copy_root(base, tmp_path)
    assert run_analyze(root, base["res"], tmp_path / "out")[0] == 0
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    tool = man["tool"]
    want = load_closure()
    assert sorted(tool["sha256"]) == want and set(A.TOOL_START) <= set(want)
    assert all(tool["sha256"][f] == C.sha256_file(W.EXP / f) for f in want)
    assert set(tool) == {"sha256", "numpy", "matplotlib", "torch", "machine", "processor", "python"}


# ----------------------------------------------------------------------------- item 11: more worlds

def test_11_a_p1_not_measurable_by_its_input(base, tmp_path):
    root = W.build(tmp_path, base["res"], p1_why="made up")
    inp = W.read(root, base["res"])
    assert not inp["measure"]["P1"]["ok"]
    W.write_inputs_json(root, inp)
    W.measure_world(root, inp, p2=False)
    out = tmp_path / "out"
    code, screen = run_analyze(root, base["res"], out)
    assert code == 0, screen
    res = json.loads((out / "figD_results.json").read_text())
    assert res["P1"]["unmeasurable"]["reason"] == "input" and res["P2_missing"] == "input"
    assert all(res["P1"]["words"][a] == A.W_NONE for a in CP.ARMS[1:]) and res["gpu"] == dict(names=[], kind=None)
    assert all(res["estimators"]["kappa_only"][a]["reason"] == A.NO_FIGB for a in CP.ARMS)
    assert A.W_NONE in (out / "figD_tables.md").read_text()


def test_11_b_cap_between_beta0_and_beta095_and_no_p2_folder(base, tmp_path):
    root = W.build(tmp_path, base["res"])
    inp = W.read(root, base["res"])
    W.write_inputs_json(root, inp)
    zero = {k: 0.0 for k in W.TC}
    W.measure_world(root, inp, p2=False, tc=zero, per_piece=R.CAP_S / 150.0)
    out = tmp_path / "out"
    code, screen = run_analyze(root, base["res"], out)
    assert code == 0, screen
    res = json.loads((out / "figD_results.json").read_text())
    s1 = res["points"]["P1"]
    assert s1["end"] == "cap_reached" and res["P2_missing"] == "p1_cap_reached"
    assert s1["arms"]["v1:beta0"]["status"] == "measured" and s1["arms"]["v1:beta0.95"]["status"] == "cap_unmeasured"
    assert res["P1"]["main"]["word"] is None and res["P1"]["main"]["reason"] == "上限で測れなかった"
    assert res["P1"]["control"] == A.CTRL_NONE and res["P2"] == dict(measured=False, reason="p1_cap_reached",
                                                                      arms={}, ratio=None)
    assert "上限で測れなかった" in (out / "figD_tables.md").read_text()


def test_11_c_a2_inherits_a1(base, tmp_path):
    root = W.build(tmp_path, base["res"])
    inp = W.read(root, base["res"])
    W.write_inputs_json(root, inp)
    world = W.inherit_world(root, inp)
    assert world["inherited"]
    out = tmp_path / "out"
    code, screen = run_analyze(root, base["res"], out)
    assert code == 0, screen
    res = json.loads((out / "figD_results.json").read_text())
    assert res["points"]["P1"]["trial"] == 2 and res["points"]["P1"]["inherited"] == world["inherited"]
    man = json.loads((out / "manifest.json").read_text())
    assert {r["name"] for r in man["inputs"]["records"] if r["point"] == P1} >= set(world["inherited"])
