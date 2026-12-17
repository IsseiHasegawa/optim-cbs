"""exp05 TODO2 (experiments/exp05_onestep_cbs/todo/todo2.md): the measuring parts, the rules, the gates, the records, the
tables, the figures and the upload. CPU only, no network.

No checkpoint and no log of TODO1 is read: the problems are small random ones, and where the run tool is tested its
sets are made-up numbers.
"""
import fcntl
import json
import math
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp05_onestep_cbs"
sys.path.insert(0, str(EXP))
import exp05_todo1_run as R  # noqa: E402
import exp05_todo2_judge as J  # noqa: E402
import exp05_todo2_measure as M  # noqa: E402
import exp05_todo2_precheck as P  # noqa: E402
import exp05_todo2_run as RUN  # noqa: E402
import onestep_cbs as O  # noqa: E402


@pytest.fixture(scope="module")
def small():
    """Two small problems: {name: (network, reference problem, grid index of the middle batch)}."""
    return {"small": (*P.both(*P.small_problem()), 12),
            "wider": (*P.both(*P.small_problem(6, 2000, (16, 32, 20, 8))), 12)}


def test_1_the_reference_with_the_same_random_numbers(small):
    ok, text, _ = P.test1(small)
    assert ok, text


def test_2_mixing_weights(small):
    ok, text, _ = P.test2(small["small"][0], 300, count=4000)
    assert ok, text


def test_3_the_mean_of_a_pair_is_the_center(small):
    ok, text, _ = P.test3(small["small"][0], 12)
    assert ok, text


def test_4_todo1s_progress():
    ok, text, _ = P.test4(P.todo1_problem())
    assert ok, text


def test_5_norms(small):
    ok, text, _ = P.test5([small["small"][0], small["wider"][0]])
    assert ok, text


@pytest.mark.parametrize("rules", [P.rule_sets, P.rule_place, P.rule_one_set, P.rule_judge])
def test_6_rules(rules):
    rows = dict(rules())
    assert rows and [name for name, ok in rows.items() if not ok] == []


def test_7_going_on_after_a_break(small):
    ok, text, _ = P.test7(small["small"][0], 60.0)
    assert ok, text


# ------------------------------------------------------------------------------ the measuring parts, more closely
def test_a_whole_condition_is_the_references(small, tmp_path):
    """From the start to the value, the interval and the side values, with the same random numbers."""
    net, p, _ = small["wider"]

    def gen_of(number, retry):
        return torch.Generator().manual_seed(O.seed64(77, number, retry))
    sets = RUN.measure_condition(RUN.Store(tmp_path, "c"), 60.0, M.measurer(net, gen_of))
    mine, (ref, _) = M.result(sets), P.REF.measure(p, 60.0, gen_of, P.REF.kappa())
    same = {"sets": "sets", "needed": "need", "middle_batch": "center", "chunk_points": "chunk", "sets_at_an_end": "at_end"}
    assert {k: mine[k] for k in same} == {k: ref[v] for k, v in same.items()} and mine["rel"] == list(ref["rel"])
    for k, v in {"cbs": "cbs", "half_width": "half_width", "spread": "spread", "side_a": "side_a", "side_b": "side_b"}.items():
        assert mine[k] == ref[v] if ref[v] is None else mine[k] == pytest.approx(ref[v], rel=1e-3), k
    assert mine["side_b"] is not None and mine["side_b"] != pytest.approx(mine["cbs"], rel=1e-4)


def test_the_gradient_is_autograds(small):
    net, p, _ = small["wider"]
    points = torch.tensor([3, 3, 3, 10, 500, 1999])
    assert P.relative(net.mean_gradient(points), p.grad(points)) < 1e-6


def test_the_first_order_part_comes_from_the_center(small):
    """Another center changes the progress by minus (its difference) times the movement, and by nothing else."""
    net, _, _ = small["small"]
    points, g = torch.arange(700), torch.Generator().manual_seed(2)
    own = net.mean_gradient(points)
    other = [v + 0.01 * torch.randn(v.shape, generator=g) for v in own]
    after = M.muonh_step(net.w, M.directions(own), 0.1)
    plain = net.loss(net.w, net.x[points], net.y[points]) - net.loss(after, net.x[points], net.y[points])
    assert M.Progress(net, points, own)(after) == pytest.approx(plain, abs=1e-6)
    moved = sum(float(((o - v).double() * (a - w).double()).sum()) for o, v, a, w in zip(other, own, after, net.w))
    assert abs(moved) > 1e-4
    assert M.Progress(net, points, other)(after) - plain == pytest.approx(-moved, abs=1e-6)


def test_a_set_sees_only_samples(small, monkeypatch):
    """64 gradients of c points and one of 4,096; every loss on those 4,096; nothing runs over all the data."""
    net, _, _ = small["small"]
    seen = {"gradient": [], "loss": set()}
    gradient, loss = M.Net.mean_gradient, M.Net.loss
    monkeypatch.setattr(M.Net, "mean_gradient", lambda s, i: (seen["gradient"].append(len(i)), gradient(s, i))[1])
    monkeypatch.setattr(M.Net, "loss", lambda s, w, x, y: (seen["loss"].add((len(x), len(y))), loss(s, w, x, y))[1])
    M.measure_set(net, 8, 137, M.REL, None, torch.Generator().manual_seed(1))
    assert seen == {"gradient": [137] * 64 + [4096], "loss": {(4096, 4096)}}


def test_the_measuring_code_is_apart_from_the_reference():
    for name in ("exp05_todo2_measure.py", "exp05_todo2_run.py", "exp05_todo2_judge.py"):
        lines = (EXP / name).read_text().splitlines()
        assert not [x for x in lines if x.split("#")[0].strip().startswith(("import todo2", "from todo2"))], name
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import exp05_todo2_run; "
            "print([m for m in sys.modules if m.startswith('todo2_')])")
    out = subprocess.run([sys.executable, "-B", "-c", code, str(EXP)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_the_numbers_of_the_preregistration():
    """todo2.md "測り方", "合格基準" and the details, written out again."""
    from scipy.stats import t
    assert (RUN.SEEDS, RUN.STEPS) == ((0, 10, 20), (5, 15, 40, 100, 300)) and M.DRAW_BASE == 20261218
    assert (M.CHUNKS, M.MIXTURES, M.LOSS_POINTS, M.DATA_FACTOR, M.FIRST, M.MOST) == (64, 16, 4096, 10, 12, 80)
    assert M.REL == (.7, .85, 1., 1.2, 1.4) and O.SHIFT == {"low": .7, "high": 1.35} and O.MAX_SHIFTS == 3
    assert (M.SEARCH, M.SEARCH_POINTS, M.SHRINKS, M.START_FACTOR, O.LEVEL) == ((.004, 1.6), 32, 16, 3, .9)
    assert (M.LOWEST, M.HIGHEST) == (-8, 6) and M.KAPPA == 0.03039304975800586 and M.TARGET == math.log(1.1)
    assert (J.MOST_SETS, J.MEAN_LIMIT, J.POINT_LIMIT, J.GROWTH_LIMIT, J.GROWTH) == (80, 1.1, 1.25, 1.15, 6.2)
    for mine, df, text in ((M.T11, 11, 2.201), (J.T14, 14, 2.145), (J.T13, 13, 2.160)):
        assert mine == pytest.approx(t.ppf(0.975, df), rel=1e-9) and round(mine, 3) == text
    assert R.REGISTERED == {"python": "3.14.11", "torch": "2.14.0", "numpy": "2.5.3"} and R.THREADS == 4
    text = (EXP / "todo/todo2.md").read_text()
    assert RUN.MANIFEST_SHA in text and RUN.TODO1_SHA in text
    assert RUN.TODO1_SHA == R.sha256(EXP / "results/todo1_analysis.json")


def test_the_random_numbers_of_a_set():
    want = np.random.SeedSequence([20261218, 10, 40, 3, 0]).generate_state(1, np.uint64)[0]
    a, b = M.generator(10, 40, 3, 0), torch.Generator().manual_seed(int(want))
    assert torch.equal(torch.randint(16384, (50,), generator=a), torch.randint(16384, (50,), generator=b))
    firsts = {M.generator(s, t, n, r).initial_seed() for s in RUN.SEEDS for t in RUN.STEPS for n, r in
              ((0, 0), (0, 1), (1, 0), (80, 0))}
    assert len(firsts) == 60


def test_the_reference_files_are_unchanged():
    want = {"todo2_reference.py": "373956b2d492ed15124a31846668de6e0dc38582a4ba0dc4acb67be9eb3fd798",
            "todo2_rehearsal.py": "db765cc9af45a505ba750b8c43f5fbd4882defc501403b7fcc43ee155baa170c",
            "todo2_criteria.py": "9db867df454ddbf41758d385458aac78f50391c018ec3d06765e9ab82a61f495",
            "todo2_rehearsal_figure.py": "b17996a3a9b22140d4d492482f337a0dda93ea44e2d60d168262f9c3f5f4c2a2",
            "todo2_rehearsal_conditions.csv": "ec5e347550306e58b92982853a73aa3ad8f32cf4fadc9901d7875e7a265c52b8",
            "todo2_rehearsal_settings.csv": "49a1ac21bb6867abcfb9675458b5b43044d67bb541bb6895a9a61d1939248e73"}
    assert {n: R.sha256(EXP / "reference" / n) for n in want} == want


# ------------------------------------------------------------------------------ the run tool, on made-up sets
ANSWERS = {(p["seed"], p["step"]): p["result"]["measured"] for p in
           json.loads((EXP / "results/todo1_analysis.json").read_text())["main"] if p["method"] == "muonh"}


class FakeSets:
    """Stands in for RUN.Sets: the sets of a condition scatter by SPREAD around BIAS times TODO1's answer, and are read by
    the real read_set(). hook(seed, step, plan) may raise or return other arguments for the made-up curve."""
    BIAS, SPREAD = 1.02, 0.10
    hook = staticmethod(lambda seed, step, plan: {})

    def __init__(self, place):
        self.asked = []

    def __call__(self, seed, step):
        def one_set(plan):
            change = self.hook(seed, step, plan)
            if plan["set"] > 0:                 # the center of the set before came along, also after a break
                assert float(plan["center"][0][0]) == plan["set"] - 1
            rng = np.random.default_rng([seed, step, plan["set"], plan["retry"]])
            cbs = ANSWERS[seed, step] * self.BIAS * math.exp(self.SPREAD * rng.normal())
            along, pairs = P.curve(**{"cbs": cbs, "c": plan["c"], **change})
            return dict(M.read_set(along, pairs, plan["k0"], plan["c"], plan["rel"]),
                        center=[torch.tensor([float(plan["set"])])] * 3)
        return one_set


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def commit(repo):
    sh("git", "add", "-A", cwd=repo)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null", "commit",
       "-qm", "x", cwd=repo)


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A git tree of its own with TODO1's results and made-up checkpoints; its versions count as the registered ones."""
    repo = tmp_path / "repo"
    repo.mkdir()
    p = RUN.place_of(repo)
    p.results.mkdir(parents=True)
    shutil.copy(REPO / ".gitignore", repo)
    shutil.copy(EXP / "results/todo1_analysis.json", p.results)
    sh("git", "init", "-q", cwd=repo)
    commit(repo)
    p.checkpoints.mkdir()
    files = {}
    for seed in RUN.SEEDS:
        for step in RUN.STEPS:
            f = p.checkpoints / R.checkpoint_name(seed, step)
            f.write_bytes(b"not weights %d %d" % (seed, step))
            files[f.name] = dict(sha256=R.sha256(f))
    R.write_json(p.checkpoints / "manifest.json", dict(files=files, data_sha256={str(s): "0" for s in RUN.SEEDS}))
    monkeypatch.setattr(RUN, "MANIFEST_SHA", R.sha256(p.checkpoints / "manifest.json"))
    monkeypatch.setattr(R, "REGISTERED", {k: v.split("+")[0] for k, v in R.versions().items()})
    monkeypatch.setitem(RUN.COMMANDS, "main", lambda q: RUN.cmd_main(q, FakeSets))
    monkeypatch.setitem(RUN.COMMANDS, "precheck", lambda q: RUN.cmd_precheck(q, made_up_tests()))
    (p.logs.parent / "exp05_todo1").mkdir(parents=True)
    (p.logs.parent / "exp05_todo1" / "lock").touch()
    threads = torch.get_num_threads()
    yield p
    torch.set_num_threads(threads)


def made_up_tests(bad=(), count=8):
    return lambda: ((n, n not in bad, f"made up {n}", {"value": math.nan}) for n in range(1, count + 1))


def trial_dirs(p):
    return sorted(d.name for d in p.logs.glob("exp05-todo2-*"))


def refused(p, capsys, text):
    capsys.readouterr()
    assert RUN.main(["main"], p) == 2
    err = capsys.readouterr().err
    assert text in err and trial_dirs(p) == [], err


def test_precheck_runs_all_eight_and_keeps_their_values(place, capsys):
    assert RUN.cmd_precheck(place, made_up_tests(bad=(3,))) == 1
    out = capsys.readouterr().out
    assert "test 3: FAIL  made up 3" in out and "test 8: pass" in out and "precheck: FAIL" in out
    rec = R.read_json(next((place.logs / "precheck").glob("*.json")))
    assert not rec["passed"] and list(rec["tests"]) == [str(n) for n in range(1, 9)]
    assert rec["tests"]["3"]["details"] == {"value": "nan"}
    assert rec["identity"]["code_sha256"].keys() == set(RUN.CODE_FILES)
    assert RUN.cmd_precheck(place, made_up_tests(count=7)) == 1  # a missing test is not a pass
    assert RUN.cmd_precheck(place, made_up_tests()) == 0


def test_gate_precheck(place, monkeypatch, capsys):
    refused(place, capsys, "run `precheck` first")
    assert RUN.cmd_precheck(place, made_up_tests(bad=(8,))) == 1
    refused(place, capsys, "did not pass")
    assert RUN.main(["precheck"], place) == 0
    shas = R.code_shas
    monkeypatch.setattr(R, "code_shas", lambda names: dict(shas(names), **{names[0]: "changed"}))
    refused(place, capsys, "run `precheck` first")


def test_gate_inputs(place, monkeypatch, capsys):
    assert RUN.main(["precheck"], place) == 0
    one = place.checkpoints / "s10_step040.npz"
    good = one.read_bytes()
    one.write_bytes(good + b" ")
    refused(place, capsys, "missing or changed")
    one.write_bytes(good)
    manifest = place.checkpoints / "manifest.json"
    good = manifest.read_bytes()
    manifest.write_bytes(good + b" ")
    refused(place, capsys, "manifest.json is not the file of todo2.md")
    manifest.write_bytes(good)
    results = place.results / "todo1_analysis.json"
    results.write_bytes(results.read_bytes() + b" ")
    refused(place, capsys, "uncommitted changes")
    commit(place.repo)
    refused(place, capsys, "todo1_analysis.json is not the file of todo2.md")


def test_gate_versions_and_tree(place, monkeypatch, capsys):
    assert RUN.main(["precheck"], place) == 0
    (place.repo / "Claude outputs").mkdir()
    (place.repo / "Claude outputs" / "x").touch()
    other = place.repo / "new.py"
    other.touch()
    refused(place, capsys, "uncommitted changes: ['new.py']")
    other.unlink()
    monkeypatch.setattr(R, "REGISTERED", dict(R.REGISTERED, torch="0.0.1"))
    refused(place, capsys, "registered 0.0.1")


def test_gate_other_measurements(place, capsys):
    assert RUN.main(["precheck"], place) == 0
    for folder, name in ((place.logs, "TODO2"), (place.logs.parent / "exp05_todo1", "TODO1")):
        with open(folder / "lock") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            refused(place, capsys, f"another command of {name} is running")
    lock = place.logs.parent / "exp05_todo1" / "lock"
    lock.write_text("as it was")                # TODO1's folder is only read
    before = lock.stat().st_mtime_ns
    with RUN.one_at_a_time(place, measuring=True):
        with open(lock) as f, pytest.raises(OSError):
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        assert RUN.main(["main"], place) == RUN.main(["analyze"], place) == 2
    assert lock.read_text() == "as it was" and lock.stat().st_mtime_ns == before


def test_the_checkpoints_give_weights_data_and_labels_only(place, monkeypatch):
    """With new random weights in place of a checkpoint: nothing builds TODO1's Checkpoint, which has the true gradient."""
    w, x, y = P.todo1_problem(seed=10)
    f = place.checkpoints / "s10_step015.npz"
    R.write_npz(f, {b: v.numpy() for b, v in w.items()})
    m = R.read_json(place.checkpoints / "manifest.json")
    m["files"][f.name]["sha256"], m["data_sha256"]["10"] = R.sha256(f), R.data_sha(x, y)
    R.write_json(place.checkpoints / "manifest.json", m)

    def never(*a, **k):
        raise AssertionError("the true gradient or the loss on all data was computed")
    monkeypatch.setattr(O.ref, "Checkpoint", never)
    nets = []
    monkeypatch.setattr(M, "measurer", lambda net, gen_of: (nets.append(net), gen_of)[1])
    gen_of = RUN.Sets(place)(10, 15)
    assert all(torch.equal(a, w[b]) for a, b in zip(nets[0].w, O.BLOCKS))
    assert torch.equal(nets[0].x, x) and torch.equal(nets[0].y, y)
    assert gen_of(4, 0).initial_seed() == O.seed64(20261218, 10, 15, 4, 0)


LINES = re.compile(r"exp05-todo2-main_s\d+_a\d+( step\d{3})?: (set \d+( \(shift \d\))? done in \d+\.\d s \| "
                   r"\d+\.\d min so far, at least \d+ min left|finished|STOPPED by a rule, going on with the next one|"
                   r"measured before)")


def shows_no_value(out, stopped=()):
    """The lines of main, all of them, have one of the known forms, none of which has a place for a value."""
    lines = out.strip().splitlines()
    i = next(i for i, x in enumerate(lines) if x.startswith("main: "))
    assert [x for x in lines[:i] if not LINES.fullmatch(x)] == []
    assert lines[i] == f"main: {15 - len(stopped)} of 15 conditions have a value, {len(stopped)} stopped by a rule"
    assert [x.strip() for x in lines[i + 1:]] == list(stopped)
    return lines[:i]


def test_the_whole_way(place, monkeypatch, capsys):
    assert RUN.main(["precheck"], place) == 0
    assert RUN.main(["analyze"], place) == 2 and RUN.main(["figures"], place) == 2 and RUN.main(["upload"], place) == 2
    capsys.readouterr()
    assert RUN.main(["main"], place) == 0
    lines = shows_no_value(capsys.readouterr().out)
    assert [x.split(":")[0] for x in lines if x.endswith("finished")] == [
        f"exp05-todo2-main_s{s}_a1 step{t:03d}" for s in (0, 10, 20) for t in (5, 15, 40, 100, 300)]
    assert trial_dirs(place) == [f"exp05-todo2-main_s{s}_a1" for s in RUN.SEEDS]
    assert R.uncommitted(place) == []           # main writes nothing into the tree

    folder = place.logs / "exp05-todo2-main_s10_a1"
    led = R.read_json(folder / "ledger.json")
    assert led["status"] == "complete" and led["experiment"] == "exp05" and led["method"] == "muonh_mlp_chunks"
    assert led["role"] == "main" and led["draw_base"] == 20261218 and led["sessions"][0]["ended_at"]
    for k in ("commit", "preregistration_sha256", "code_sha256", "versions", "machine", "started_at", "ended_at"):
        assert led[k], k
    assert led["preregistration_sha256"] == R.sha256(EXP / "todo/todo2.md") and led["machine"]["threads"] == 4
    rec = RUN.load_conditions(folder)["step040"]
    r, n = rec["result"], rec["result"]["sets"]
    assert led["conditions"]["step040"] == dict(status="done", rule=None, seconds=rec["seconds"], sets=n + 1)
    files = sorted(f.name for f in (folder / "sets" / "step040").iterdir())
    assert files == [f"set{i:03d}_r0.json" for i in range(n + 1)] and list(rec["sets_sha256"]) == files
    assert len(list((folder / "centers" / "step040").iterdir())) == n + 1
    assert rec["draws"]["set003_r0"] == O.seed64(20261218, 10, 40, 3, 0)
    assert rec["start"] == 3 * rec["estimate"] and rec["answer"] == ANSWERS[10, 40]
    one = R.read_json(folder / "sets" / "step040" / files[5])
    for k in ("cbs", "middle_batch", "chunk_points", "shares", "raw", "best", "kept", "full", "step_size", "rel", "ends",
              "seconds", "center_sha256"):
        assert one[k] is not None, k
    assert np.array(one["raw"]).shape == (len(one["batches"]), 16, 5)
    values = [R.read_json(folder / "sets" / "step040" / f)["cbs"] for f in files[1:]]
    s = np.std(np.log(values[:12]), ddof=1)
    assert n == max(12, math.ceil((2.2009851600916 * s / math.log(1.1)) ** 2)) and r["spread"] == pytest.approx(s)
    assert r["cbs"] == pytest.approx(np.exp(np.mean(np.log(values))))
    assert r["ratio"] == pytest.approx(r["cbs"] / ANSWERS[10, 40])
    half = math.hypot(2.2009851600916 * s / math.sqrt(n), math.log(rec["answer_ci"][1] / rec["answer_ci"][0]) / 2)
    assert r["ratio_ci"] == pytest.approx([r["ratio"] * math.exp(-half), r["ratio"] * math.exp(half)])

    monkeypatch.setitem(RUN.COMMANDS, "main", lambda q: RUN.cmd_main(q, lambda p: pytest.fail))
    assert RUN.main(["main"], place) == 0       # nothing is measured again
    assert len(shows_no_value(capsys.readouterr().out)) == 3

    assert RUN.main(["analyze"], place) == 0
    res = R.read_json(place.results / "todo2_analysis.json")
    assert len(res["conditions"]) == 15 and res["judgement"]["passed"] is True
    d = np.array([c["result"]["ratio"] for c in res["conditions"]])
    c = res["judgement"]["criteria"]
    assert c["2"]["mean"] == pytest.approx(np.exp(np.log(d).mean())) and c["3"]["largest"] == pytest.approx(d.max())
    assert c["1"]["most_needed"] == max(x["result"]["needed"] for x in res["conditions"])
    text = (place.results / "todo2_tables.md").read_text()
    assert "- 合否：**合格**" in text and text.count("満たす |") == 4 and "nan" not in text and "None" not in text
    assert text.count("\n| 10 | 40 |") == 2 and "止める規則に当たった条件\n\nなし" in text

    assert RUN.main(["figures"], place) == 0    # 1 if any text overlaps
    assert {f.name for f in place.figures.iterdir()} == {f"{n}.{e}" for n in ("todo2_fig_a_cbs", "todo2_fig_b_ratio")
                                                         for e in ("png", "pdf")}

    sent = fake_wandb(monkeypatch)
    assert RUN.main(["upload"], place) == 0
    assert [s.kw["id"] for s in sent] == [f"exp05-todo2-main_s{s}_a1" for s in RUN.SEEDS]
    one = sent[1]
    assert (one.kw["entity"], one.kw["project"]) == ("hasegawa01-allegheny-college", "soap-cbs")
    assert (one.kw["group"], one.kw["job_type"], one.kw["name"]) == ("exp05-todo2", "main", one.kw["id"])
    assert one.kw["resume"] == "never" and len(one.rows) == 5 and one.rows[2]["cbs"] == r["cbs"]
    in_sets = [f for f in one.files if f.startswith("sets/")]
    assert len(in_sets) == sum(c["sets"] for c in led["conditions"].values())
    assert not [f for f in one.files if f.endswith(".npz") or "center" in f]  # detail 9
    assert {f.split("/")[0] for f in one.files} == {"ledger.json", "conditions", "sets"}
    assert RUN.main(["upload"], place) == 0 and len(sent) == 3  # not sent twice


def numbers(p):
    """Every recorded number of every set and condition, without times."""
    out = {}
    for f in sorted([*p.logs.glob("*/sets/*/*.json"), *p.logs.glob("*/conditions/*.json")]):
        rec = R.read_json(f)
        for k in ("seconds", "finished_at", "sets_sha256"):
            rec.pop(k, None)
        out[str(f.relative_to(p.logs))] = rec
    return out


def at_the_low_end_twice(seed, step, plan):
    """Set 0 of one condition chooses the low end until its range was shifted twice."""
    return dict(top=0.9 * 0.7 * 0.7) if (seed, step) == (0, 15) else {}


def test_interrupted_main_goes_on(place, monkeypatch, capsys):
    monkeypatch.setattr(FakeSets, "hook", staticmethod(at_the_low_end_twice))
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 0
    want = numbers(place)
    assert "exp05-todo2-main_s0_a1/sets/step015/set000_r2.json" in want
    for d in place.logs.glob("exp05-todo2-*"):
        shutil.rmtree(d)
    breaks = [(0, 15, 0, 1), (0, 15, 0, 2), (0, 15, 1, 0), (0, 40, 12, 0), (10, 5, 0, 0)]

    def hook(seed, step, plan):
        if breaks and breaks[0] == (seed, step, plan["set"], plan["retry"]):
            raise KeyboardInterrupt(str(breaks.pop(0)))
        return at_the_low_end_twice(seed, step, plan)
    monkeypatch.setattr(FakeSets, "hook", staticmethod(hook))
    for _ in range(5):
        assert RUN.main(["main"], place) == 130
        assert RUN.main(["analyze"], place) == 2 and RUN.main(["upload"], place) == 2
    led = R.read_json(place.logs / "exp05-todo2-main_s10_a1" / "ledger.json")
    assert led["status"] == "interrupted" and "KeyboardInterrupt" in led["failure_reason"]
    capsys.readouterr()
    assert RUN.main(["main"], place) == 0
    shows_no_value(capsys.readouterr().out)
    assert breaks == [] and numbers(place) == want
    led = R.read_json(place.logs / "exp05-todo2-main_s0_a1" / "ledger.json")
    assert led["status"] == "complete" and len(led["sessions"]) == 5 and led["failure_reason"] is None


def test_a_lost_center_is_noticed(place, monkeypatch, capsys):
    def hook(seed, step, plan):
        if plan["set"] == 4:
            raise KeyboardInterrupt
        return {}
    monkeypatch.setattr(FakeSets, "hook", staticmethod(hook))
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 130
    f = place.logs / "exp05-todo2-main_s0_a1" / "centers" / "step005" / "set003_r0.npz"
    f.write_bytes(f.read_bytes()[:-1])
    assert RUN.main(["main"], place) == 2 and "set003_r0.npz" in capsys.readouterr().err


def test_changed_code_does_not_go_on(place, monkeypatch, capsys):
    def hook(seed, step, plan):
        if (seed, plan["set"]) == (10, 3):
            raise KeyboardInterrupt
        return {}
    monkeypatch.setattr(FakeSets, "hook", staticmethod(hook))
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 130
    shas = R.code_shas
    monkeypatch.setattr(R, "code_shas", lambda names: dict(shas(names), **{"onestep_cbs.py": "changed"}))
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 2
    assert "the measuring code changed since exp05-todo2-main_s10_a1 began" in capsys.readouterr().err


def test_stop_rules_leave_the_condition_and_go_on(place, monkeypatch, capsys):
    def hook(seed, step, plan):
        if (seed, step) == (0, 40):
            return dict(size=2.0)               # the best step is at an end: set 0 stops at once
        if (seed, step, plan["set"]) == (10, 100, 7):
            return dict(kept=2.5)               # the 100% is not positive
        if (seed, step) == (20, 5):
            return dict(top=0.01)               # the low end, whatever the range
        return {}
    monkeypatch.setattr(FakeSets, "hook", staticmethod(hook))
    assert RUN.main(["precheck"], place) == 0
    capsys.readouterr()
    assert RUN.main(["main"], place) == 1
    rules = ("seed 0 step040: the best step size along the center is an end of the searched range",
             "seed 10 step100: the 100% value is not positive",
             "seed 20 step005: set 0 chose an end of the range of step sizes after 3 shifts")
    lines = shows_no_value(capsys.readouterr().out, rules)
    assert sum(x.endswith("going on with the next one") for x in lines) == 3
    folder = place.logs / "exp05-todo2-main_s10_a1"
    rec = RUN.load_conditions(folder)["step100"]
    assert rec["status"] == "stopped" and rec["result"] is None and "not positive: -0.0" in rec["reason"]
    assert rec["unfinished_set"]["best"] > 0 and len(rec["sets_sha256"]) == 7  # sets 0 to 6 are kept
    assert R.read_json(folder / "ledger.json")["status"] == "complete"
    before = numbers(place)
    assert RUN.main(["main"], place) == 1 and numbers(place) == before  # a stopped condition is not measured again

    assert RUN.main(["analyze"], place) == 0
    res = R.read_json(place.results / "todo2_analysis.json")
    assert res["judgement"] == dict(passed=False, criteria=None, without_value=[
        "seed 0 step 40", "seed 10 step 100", "seed 20 step 5"])
    text = (place.results / "todo2_tables.md").read_text()
    assert "**不合格**" in text and "| 20 | 5 | set 0 chose an end" in text and text.count("\n| 20 | 15 |") == 2
    assert RUN.main(["figures"], place) == 0
    sent = fake_wandb(monkeypatch)
    assert RUN.main(["upload"], place) == 0
    assert sent[0].summary["stopped_by_a_rule"] == 1 and "cbs" not in sent[0].rows[2] and len(sent[0].rows) == 5


def test_a_stopped_condition_is_not_measured_again_after_a_break(place, monkeypatch, capsys):
    asked, at = [], (0, 100, 2)

    def hook(seed, step, plan):
        asked.append((seed, step, plan["set"]))
        if asked[-1] == at and asked.count(at) == 1:
            raise KeyboardInterrupt
        return dict(size=2.0) if (seed, step) == (0, 15) else {}
    monkeypatch.setattr(FakeSets, "hook", staticmethod(hook))
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 130
    before = dict(numbers(place))
    assert RUN.main(["main"], place) == 1
    assert asked.count((0, 15, 0)) == 1 and asked.count((0, 5, 0)) == 1 and asked.count((0, 100, 1)) == 1
    assert {k: v for k, v in numbers(place).items() if k in before} == before


def test_an_invalid_trial_needs_new_random_numbers(place, monkeypatch, capsys):
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 0
    for s in RUN.SEEDS:
        f = place.logs / f"exp05-todo2-main_s{s}_a1" / "ledger.json"
        R.write_json(f, dict(R.read_json(f), status="invalid"))
    assert RUN.main(["main"], place) == 2 and "invalid trial used the same first number" in capsys.readouterr().err
    monkeypatch.setattr(M, "DRAW_BASE", 20261219)
    assert RUN.main(["main"], place) == 0
    assert trial_dirs(place) == [f"exp05-todo2-main_s{s}_a{a}" for s in RUN.SEEDS for a in (1, 2)]


def test_records_changed_afterwards(place, capsys):
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 0
    f = place.logs / "exp05-todo2-main_s20_a1" / "sets" / "step300" / "set004_r0.json"
    good = f.read_text()
    f.write_text(good + " ")
    assert RUN.main(["analyze"], place) == 2 and "changed since it was measured" in capsys.readouterr().err
    f.write_text(good)
    c = place.logs / "exp05-todo2-main_s20_a1" / "conditions" / "step300.json"
    rec = R.read_json(c)
    rec["result"]["cbs"] *= 1.001
    R.write_json(c, rec)
    with pytest.raises(ValueError, match="the raw progress gives"):
        RUN.main(["analyze"], place)


def test_failed_uploads(place, monkeypatch, capsys):
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 0
    ledger = place.logs / "exp05-todo2-main_s0_a1" / "ledger.json"
    fake_wandb(monkeypatch, fail=("init",))     # W&B already has the id, or no login: nothing of ours is there
    assert RUN.main(["upload"], place) == 1 and R.read_json(ledger)["wandb_status"] is None
    fake_wandb(monkeypatch, fail=("log",))
    assert RUN.main(["upload"], place) == 1 and R.read_json(ledger)["wandb_status"] == "failed"
    sent = fake_wandb(monkeypatch)
    assert RUN.main(["upload"], place) == 0 and sent[0].kw["resume"] == "allow"


def fake_wandb(monkeypatch, fail=()):
    sent = []

    class Run:
        step, url = 0, "https://wandb.invalid/run"

        def __init__(self, **kw):
            self.kw, self.rows, self.files, self.summary = kw, [], [], {}
            sent.append(self)

        def log(self, row, step):
            if "log" in fail:
                raise RuntimeError("no network")
            self.rows.append(row)

        def log_artifact(self, art):
            self.files = art.names

        def finish(self):
            pass

    class Artifact:
        def __init__(self, name, type):
            self.names = []

        def add_file(self, path):
            self.names.append(Path(path).name)

        def add_dir(self, path, name):
            self.names += [f"{name}/{f.relative_to(path)}" for f in Path(path).rglob("*") if f.is_file()]

    def init(**kw):
        if "init" in fail:
            raise RuntimeError("the id exists")
        return Run(**kw)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init, Artifact=Artifact))
    return sent


@pytest.mark.parametrize("spread,bias", [(0.02, 1.0), (0.25, 1.3), (0.33, 0.6)])
def test_figures_have_no_overlaps(place, monkeypatch, capsys, spread, bias):
    monkeypatch.setattr(FakeSets, "SPREAD", spread)
    monkeypatch.setattr(FakeSets, "BIAS", bias)
    assert RUN.main(["precheck"], place) == 0 and RUN.main(["main"], place) == 0
    assert RUN.main(["figures"], place) == 0, capsys.readouterr().out
