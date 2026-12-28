"""exp07 part 15b (commit 35, the request of 2026-12-26, sec. 8.1 items 8 to 11): exp07_todo5_check (todo5's pass
criteria 1 to 9), todo5_upload_wandb with a fake wandb module, what the commands put on the screen, drivecheck and
finish-check. One made-up world goes through notebook todo5_colab.ipynb's sections A, S, B1 and B2 with todo5_run's
commands (Figure A's child copies todo5_figa's real output, F16 and figb_estimate are stand-ins writing the part 15a
world's made-up estimates, Figure B's child is todo5_figb itself); each break of a criterion is undone after its test.
Every number is made up. The world's runtime is at commit 35, as todo5's real sessions were (at_commit35).
"""
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test, full_float32, process_state)
from test_exp07_part15b_env import (A100, C, COST_NUMBERS, GB, R5, READ_AT, SLOW, TC, _load, appendix,  # noqa: E402
                                    cost_obj, env5, figa_template, finish, pid_of, put_setup, required, run5,
                                    set_gpu, wait_ended, write_cost_table, write_json)
from test_exp07_part15a_world import FA  # noqa: E402

E5 = _load("exp07_todo5_check", "exp07_todo5_check_tool")
U5 = _load("todo5_upload_wandb", "exp07_todo5_upload_tool")
RUN1 = "l3_b262144_s2"
pytestmark = SLOW

# Every todo5 session and setup ran at commit 35: the notebook checks COMMIT out (change log rows 32 and 43).
# exp07_todo5_check's criteria 1 and 2 read the real repo's git and working tree, which have moved on since: commit 36
# changed todo4_run.py and the todo4 notebook, commit 41 added todo5.md's results (change log rows 38, 50 and 51).
COMMIT35 = "be61b2a1ab943bb056a96876c1e35ef69b78a299"
TODO5_MD = "experiments/exp07_colab_abcd/todo/todo5.md"


def bytes_at(commit, path):
    """A file's bytes at a commit of the real repo (git show; the working tree is not touched)."""
    return subprocess.run(["git", "--no-optional-locks", "show", f"{commit}:{path}"], cwd=TC.REPO,
                          capture_output=True, check=True).stdout


class CommonAt35:
    """exp07_common as the summary sees it in the made-up world: todo/todo5.md has commit 35's bytes."""

    def __init__(self, real, todo5_path, todo5_sha):
        self._real, self._todo5, self._sha = real, Path(todo5_path).resolve(), todo5_sha

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sha256_file(self, path):
        return self._sha if Path(path).resolve() == self._todo5 else self._real.sha256_file(path)


def at_commit35(mp):
    """The made-up world's runtime at commit 35: HEAD in the summary's git commands, this runtime's commit (written into
    the setup and other records) and todo/todo5.md's SHA-256 (read by the summary) are commit 35's. The summary's
    constants (the approved SHA-256, c5720ed) are not changed, and neither are the repo's files."""
    sha = hashlib.sha256(bytes_at(COMMIT35, TODO5_MD)).hexdigest()
    git_out = E5.git_out
    mp.setattr(TC, "commit", lambda: COMMIT35)
    mp.setattr(E5, "git_out", lambda *args: git_out(*[COMMIT35 if a == "HEAD" else a for a in args]))
    mp.setattr(E5, "C", CommonAt35(E5.C, E5.HERE / "todo" / "todo5.md", sha))


# ----------------------------------------------------------------------------- a fake wandb

class FakeRun:
    def __init__(self, kw):
        self.kw, self.logs, self.summary, self.artifacts, self.finished = kw, [], {}, [], False
        self.step = 0
        self.url = f"https://wandb.invalid/{kw['id']}"

    def log(self, row, step=None):
        self.logs.append((step, dict(row)))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        self.finished = True


class FakeArtifact:
    def __init__(self, name, type):  # noqa: A002 - wandb's keyword
        self.name, self.type, self.files = name, type, []

    def add_file(self, path, name=None):
        assert Path(path).is_file()
        self.files.append(name)


def fake_wandb(runs):
    mod = types.ModuleType("wandb")

    def init(**kw):
        runs.append(FakeRun(kw))
        return runs[-1]
    mod.init = init
    mod.Artifact = FakeArtifact
    return mod


def upload(ns, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = U5.main(list(args))
    text = out.getvalue() + err.getvalue()
    ns.outs.append(text)
    return code, text


def summary(ns):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = E5.main([])
    text = out.getvalue() + err.getvalue()
    ns.outs.append(text)
    return code, text


def new_runtime(ns, boot):
    """A new VM on the same Drive: another boot id, and none of the old VM's local files."""
    ns.boot.write_text(boot + "\n")
    for name in ("exp07_tmp", "exp07_supervisor"):
        src = ns.content / name
        if src.exists():
            src.rename(ns.content / f"{name}_{boot}_before")
    R5._SHA_CACHE.clear()


# ----------------------------------------------------------------------------- the made-up world, start to end

@pytest.fixture(scope="module")
def w5(tmp_path_factory, figa_template):
    mp = pytest.MonkeyPatch()
    base = tmp_path_factory.mktemp("w5")
    try:
        at_commit35(mp)  # before the first record is written: the records carry this runtime's commit
        # a module fixture's commands run in this process (they call train_exp07's functions and change torch's CPU
        # random state), so this one sets full float32 and gives the process state back itself, as small_run does
        with full_float32(), process_state():
            ns = env5(mp, base, gpu="", session=False, figa_template=figa_template)
            ns.outs, ns.runs = [], []
            mp.setitem(sys.modules, "wandb", fake_wandb(ns.runs))

            def cmd(*args, code=0):
                got, out = run5(*args)
                ns.outs.append(out)
                assert got == code, (args, out)
                return out
            # A: Figure A (a CPU runtime)
            cmd("session", "begin", "--units", "300", "--read-at", READ_AT)
            put_setup(ns, "cpu")
            cmd("next")
            cmd("figa", "--units-now", "299")
            cmd("session", "end", "--units", "298")
            cmd("finish-check")
            # S: Figure B's estimates (an A100 runtime; the same VM in the test)
            set_gpu(mp, ns, A100)
            mp.setenv("EXP07_TEST_FAKE_TODO5_ESTIMATE", str(ns.fakes["f16"]))
            mp.setenv("EXP07_TEST_FAKE_FIGB_ESTIMATE", str(ns.fakes["fe"]))
            cmd("session", "begin", "--units", "297", "--read-at", READ_AT)
            put_setup(ns, "a100")
            cmd("next")
            cmd("first-check", "--units-now", "296")
            ns.usage = 400 * GB  # one start refused by Drive's usage, then started after the next check
            cmd("start", RUN1, "--units-now", "295", code=R5.EXIT_REFUSED)
            ns.usage = 2000
            ns.pids = [pid_of(cmd("start", RUN1, "--units-now", "294"))]
            wait_ended(ns.pids[0])
            cmd("watch", "--process", ns.pids[0])
            cmd("next")
            ns.pids.append(pid_of(cmd("start", "l3_b65536_s2", "--units-now", "293")))
            wait_ended(ns.pids[1])
            finish(ns, required(ns)[2:])  # the other required runs' estimates, written without a process
            cmd("session", "end", "--units", "292")
            cmd("session", "begin", "--units", "291", "--read-at", READ_AT, "--appendix")
            ns.pids.append(pid_of(cmd("start", appendix(ns)[0]["run_id"], "--units-now", "290")))
            wait_ended(ns.pids[2])
            cmd("watch")
            finish(ns, appendix(ns)[1:])  # the other appendix runs, written without a process (a complete world)
            cmd("next")
            cmd("session", "end", "--units", "289")
            cmd("finish-check")
            # B1: Figure B's analyses (a CPU runtime)
            set_gpu(mp, ns, "")
            cmd("session", "begin", "--units", "288", "--read-at", READ_AT)
            put_setup(ns, "cpu")
            cmd("next")
            cmd("figb", "--scope", "line3", "--units-now", "287")
            cmd("figb", "--scope", "all", "--units-now", "286")
            cmd("next")
            cmd("session", "end", "--units", "285")
            cmd("finish-check")
            # B2: drivecheck, W&B, the summary and W&B (a new CPU runtime)
            new_runtime(ns, "boot-2")
            cmd("session", "begin", "--units", "284", "--read-at", READ_AT)
            put_setup(ns, "cpu")
            cmd("drivecheck")
            assert upload(ns)[0] == 0
            ns.n_runs_before_check = len(ns.runs)
            code, ns.summary_text = summary(ns)
            assert code == 0, ns.summary_text
            assert upload(ns)[0] == 0
            cmd("session", "end", "--units", "283")
            cmd("finish-check")
        yield ns
    finally:
        mp.undo()


def crit(ns):
    R5._SHA_CACHE.clear()
    res = E5.summarize(ns.root, ns.t5)
    return res, {k: v["passed"] for k, v in res["criteria"].items()}


def only_failing(passed, k):
    assert passed[k] is False, passed
    assert all(v for kk, v in passed.items() if kk != k), passed


@contextlib.contextmanager
def kept(*paths):
    """The files' bytes given back after the block (each break of a criterion is undone)."""
    saved = {Path(p): Path(p).read_bytes() for p in paths}
    try:
        yield
    finally:
        for p, b in saved.items():
            p.write_bytes(b)


@contextlib.contextmanager
def removed_after(*paths, later=None):
    """The paths (and those put into later inside the block) removed after the block."""
    try:
        yield
    finally:
        for p in list(paths) + list(later or []):
            p = Path(p)
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()


# ----------------------------------------------------------------------------- 8. the summary

def test_8_commit_35_has_the_approved_todo5_md_and_production_files_as_at_c5720ed():
    """at_commit35's premise, from the real repo: at commit 35, criteria 1 and 2 hold for todo5.md and production's
    files with the summary's own constants."""
    assert hashlib.sha256(bytes_at(COMMIT35, TODO5_MD)).hexdigest() == E5.TODO5_SHA256
    res = TC.git("diff", "--name-only", E5.TODO5_COMMIT, COMMIT35)
    assert res.returncode == 0
    assert not set(res.stdout.split()) & set(E5.production_files())
    assert len(E5.production_files()) > 0


def test_8_the_complete_world_meets_every_criterion(w5):
    check = sorted(R5.check_root(w5.t5).glob("todo5_*.json"))
    assert len(check) == 1
    res = json.loads(check[0].read_text())
    assert res["all_passed"] is True, {k: v for k, v in res["criteria"].items() if not v["passed"]}
    assert "すべて満たす: True" in w5.summary_text and E5.CONSULT_LINE not in w5.summary_text
    # check/ is not one of criterion 9's records: the summary just written has no wandb_status before its upload,
    # and a second summary still meets 9
    again, passed = crit(w5)
    assert all(passed.values()), passed
    assert not any("check" in n for n in again["criteria"]["9"]["wandb_not_ok"])
    # criteria 1 and 2 were met at commit 35 (at_commit35): the approved todo5.md, no production file changed
    assert again["criteria"]["1"]["approved"] is True
    assert again["criteria"]["2"]["head"] == [] and set(again["criteria"]["2"]["setup_commits"]) == {COMMIT35}
    # the start refused by Drive's usage has its own cost record that no start names; criterion 5 still holds
    refused = [json.loads(p.read_text()) for p in sorted(R5.cost_root(w5.t5).glob("*.json"))]
    refused = [r for r in refused if r["item"] == f"start {RUN1}" and r["drive_ok"] is False]
    assert len(refused) == 1 and refused[0]["passed"] is False
    assert len(again["criteria"]["5"]["starts"]) == 1 + 1 + 3 + 2  # figA, the first check, 3 processes, 2 figB


def break_1(ns):
    rr = R5.analysis_folders(ns.t5, "figA")[0] / "run_record.json"
    doc = json.loads(rr.read_text())
    doc["started_at"] = "2026-01-01T00:00:00Z"  # before c5720ed's commit time
    rr.write_text(C.json_text(doc))


def break_2(ns):
    old = TC.git("rev-parse", "b303027").stdout.strip()  # commit 30: production's files differ from c5720ed's
    folder = R5.new_folder(R5.setup_root(ns.t5), prefix="cpu_")
    write_json(folder / "record.json", dict(record_id=folder.name, role="cpu", status="complete", commit=old,
                                            runtime_id="old", boot_id="old", wandb_status="ok", started_at="0"))
    return folder


def break_3(ns):
    (folder, rec), = R5.first_checks(ns.t5)
    (folder / "record.json").write_text(C.json_text(dict(rec, passed=False)))


def break_4(ns):
    name = "20261226T000000Z_checkpoint_excluded.json"
    write_json(R5.consult_root(ns.t5) / name, dict(kind="checkpoint_excluded", run_id="made up", resolved_at="made up",
                                                    note="a resolved one fails too"))
    return R5.consult_root(ns.t5) / name


def break_5(ns):
    sess = [s for s in TC.sessions(ns.t5) for r in s["readings"] if r.get("process_id") == ns.pids[0]]
    name = [r for r in sess[0]["readings"] if r.get("process_id") == ns.pids[0]][0]["cost_record"]
    p = R5.cost_root(ns.t5) / name
    p.write_text(C.json_text(dict(json.loads(p.read_text()), starts=dict(process_id="another"))))


def break_7(ns):
    p = R5.newest_analysis(ns.t5, "figB", "all") / "compare_line3.json"
    p.write_text(C.json_text(dict(json.loads(p.read_text()), passed=False)))


def break_9(ns):
    p = sorted(R5.setup_root(ns.t5).glob("cpu_*/record.json"))[0]
    p.write_text(C.json_text(dict(json.loads(p.read_text()), wandb_status="failed")))


def files_of(ns, k):
    t5 = ns.t5
    if k == "1":
        return [R5.analysis_folders(t5, "figA")[0] / "run_record.json"]
    if k == "3":
        return [R5.first_checks(t5)[0][0] / "record.json"]
    if k == "5":
        return sorted(R5.cost_root(t5).glob("*.json"))
    if k == "7":
        return [R5.newest_analysis(t5, "figB", "all") / "compare_line3.json"]
    if k == "9":
        return sorted(R5.setup_root(t5).glob("cpu_*/record.json"))
    return []


@pytest.mark.parametrize("k", ["1", "2", "3", "4", "5", "6", "7", "8", "9"])
def test_8_breaking_one_criterions_condition_fails_that_criterion_only(w5, k, monkeypatch):
    made = []
    with kept(*files_of(w5, k)), removed_after(later=made), monkeypatch.context() as m:
        if k == "6":
            m.setenv("EXP07_TEST_FIGA_MODE", "differ")  # todo5_figa run again gives another output
        elif k == "8":
            m.setattr(FA, "FOR_CD", dict(FA.FOR_CD, extra=[("figA_groups.json", "no_such_key")]))
        else:
            got = globals()[f"break_{k}"](w5)
            if got is not None:
                made.append(got)
        res, passed = crit(w5)
        only_failing(passed, k)
        if k == "6":
            assert res["criteria"]["6"]["rerun_same"] is False and res["criteria"]["6"]["differences"] == []
    _, passed = crit(w5)
    assert all(passed.values())


def test_8_a_total_over_340_at_the_end_still_meets_5(w5):
    sid = "20261227T000000Z"
    p = TC.session_path(w5.todo4, sid)
    with removed_after(p):
        write_json(p, dict(session_id=sid, readings=[dict(kind="start", units="500", epoch=1.0, at="a"),
                                                     dict(kind="end", units="100", epoch=2.0, at="b")],
                           purchases=[], closed=True))
        res, passed = crit(w5)
        assert all(passed.values()), passed
        assert Decimal(res["units"]["combined"]) > 340


def test_8_another_version_or_tool_is_reported_and_not_run_again(w5, monkeypatch):
    real = R5.versions_now()
    monkeypatch.setattr(R5, "versions_now", lambda: dict(real, matplotlib="0.0.made-up"))

    def no_child(*a, **kw):
        raise AssertionError("run again although a version differs")
    monkeypatch.setattr(R5, "run_child", no_child)
    res, passed = crit(w5)
    for k in ("6", "7"):
        c = res["criteria"][k]
        assert c["rerun_same"] is None and c["rerun"] == "版か道具が違うので、もう一度は走らせない"
        assert [d["item"] for d in c["differences"]] == ["matplotlib (run_record.json)"]
    assert all(passed.values())


def test_8_a_file_not_checkable_here_fails_9(w5):
    w5.boot.write_text("boot-1\n")  # the boot id that wrote the estimates of the processes and the analyses
    try:
        before = {p.parent for p in R5.setup_root(w5.t5).glob("drivecheck_*/record.json")}
        code, out = run5("drivecheck")
        assert code == 0 and "ここでは確かめられない" in out
        (new,) = {p.parent for p in R5.setup_root(w5.t5).glob("drivecheck_*/record.json")} - before
        with removed_after(new):
            rec = json.loads((new / "record.json").read_text())
            rec["wandb_status"] = "ok"  # uploaded: only its files decide
            (new / "record.json").write_text(C.json_text(rec))
            assert rec["counts"]["not_checkable_here"] > 0 and rec["counts"]["mismatch"] == 0
            parts = {f["part"] for f in rec["files"] if f["result"] == "not_checkable_here"}
            assert parts == {"estimates", "figA", "figB", "first_check"}  # every writer but finish() was boot-1
            res, passed = crit(w5)
            only_failing(passed, "9")
            assert res["criteria"]["9"]["wandb_not_ok"] == []
    finally:
        w5.boot.write_text("boot-2\n")


def test_8_an_estimate_not_in_figure_bs_inputs_fails_7_without_running_it_again(w5, monkeypatch):
    from test_exp07_part15a_world import fake_materials, write_estimate
    rid = required(w5)[0]["run_id"]
    prefix = R5.estimates_root(w5.t5) / rid / "step0009999"
    new = [prefix.with_name(prefix.name + x) for x in (".pt", ".json", ".sha256.json")]
    with removed_after(*new), monkeypatch.context() as m:
        write_estimate(prefix, fake_materials("ns5", 0.95, 9999, 262144, rid, seed=7), dict(run_id=rid, step=9999))
        real = R5.run_child

        def child(cmd, folder, tag):
            assert str(R5.FIGB_PY) not in [str(x) for x in cmd], "Figure B run again with new inputs"
            return real(cmd, folder, tag)
        m.setattr(R5, "run_child", child)
        res, passed = crit(w5)
        c7 = res["criteria"]["7"]
        assert passed["7"] is False and c7["inputs_changed"] is True
        assert c7["estimates_not_in_inputs"] == [f"estimates/{rid}/step0009999.json", f"estimates/{rid}/step0009999.pt"]
        assert passed["9"] is False and res["criteria"]["9"]["files_new_since"]  # new since the last drivecheck
    _, passed = crit(w5)
    assert all(passed.values())


# ----------------------------------------------------------------------------- 9. W&B

def test_9_one_run_per_record_with_its_name_group_job_type_and_config(w5):
    names = [r.kw["name"] for r in w5.runs]
    assert len(names) == len(set(names)) and all(r.kw["id"] == r.kw["name"] for r in w5.runs)
    assert all(r.kw["entity"] == "hasegawa01-allegheny-college" and r.kw["project"] == "soap-cbs" and
               r.kw["group"] == "exp07-todo5" and r.kw["resume"] == "allow" and r.finished for r in w5.runs)
    want = {n for _, n, _, _ in U5.targets(w5.t5)}
    assert set(names) == want
    jobs = {r.kw["name"]: r.kw["job_type"] for r in w5.runs}
    by_kind = {}
    for kind, name, path, _ in U5.targets(w5.t5):
        by_kind.setdefault(kind, []).append(name)
        folder = path.parent.name if kind != "check" else path.stem
        assert name == f"exp07-todo5-{kind}-{folder}"
    assert sorted(jobs[n] for n in by_kind["setup"]) == ["a100", "cpu", "cpu", "cpu", "drivecheck"]
    assert [jobs[n] for n in by_kind["first_check"]] == ["first_check"]
    assert sorted(jobs[n] for n in by_kind["process"]) == ["appendix", "estimate", "estimate"]
    assert [jobs[n] for n in by_kind["figA"]] == ["figA"]
    assert sorted(jobs[n] for n in by_kind["figB"]) == ["figB_all", "figB_line3"]
    assert [jobs[n] for n in by_kind["check"]] == ["check"]
    runs = {r.kw["name"]: r for r in w5.runs}
    proc = runs[by_kind["process"][0]]
    assert set(proc.kw["config"]) == {"process_id", "run_id", "label", "row", "n_plan_rows", "plan_sha256",
                                      "estimate_code_sha256", "gpu_name", "commit", "runtime_id", "boot_id",
                                      "session_id"}
    assert proc.logs and all(set(row) == {"child", "index", "step", "tokens", "status", "seconds",
                                          "gpu_memory_max_allocated", "gpu_memory_max_reserved"}
                             for _, row in proc.logs)
    assert set(proc.summary) == {"status", "closing", "children", "n_children", "flags"}
    fc = runs[by_kind["first_check"][0]]
    assert fc.artifacts[0].files == ["compare.json", "record.json"]
    for n in by_kind["figA"] + by_kind["figB"]:
        r = runs[n]
        files = r.artifacts[0].files
        assert files[0] == "out/manifest.json" and "run_record.json" in files
        assert set(r.summary) == {"manifest", "manifest_sha256", "same"}
    assert "compare_line3.json" in runs[[n for n in by_kind["figB"] if jobs[n] == "figB_all"][0]].artifacts[0].files
    for kind, name, path, _ in U5.targets(w5.t5):
        rec = json.loads(path.read_text())
        assert rec["wandb_status"] == "ok" and rec["wandb_url"].endswith(name)


def significant(text):
    return len(text.split("e")[0].replace("-", "").replace(".", "").strip("0"))


def value_strings(ns, n_files=6):
    """Made-up estimate and analysis values as text: repr and 6 significant digits of every float that is not a whole
    number, each kept when it has a decimal point and 5 significant digits or more (so neither a step, a batch nor a
    piece of a SHA-256 counts)."""
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, float) and x == x and abs(x) != float("inf") and not x.is_integer():
            for t in (repr(x), f"{x:.6g}"):
                if "." in t and significant(t) >= 5:
                    out.add(t)
    est = sorted(p for p in R5.estimates_root(ns.t5).glob("*/*.json") if not p.name.endswith(".sha256.json"))
    for p in est[:: max(1, len(est) // n_files)]:
        walk(json.loads(p.read_text())["composites"])
    for kind in ("figA", "figB"):
        for folder in R5.analysis_folders(ns.t5, kind):
            for p in sorted((folder / "out").glob("*.json")):
                if p.name != "manifest.json":
                    walk(json.loads(p.read_text()))
    assert len(out) > 100
    return out


def test_9_no_estimate_value_in_config_history_or_summary(w5):
    vals = value_strings(w5)
    for r in w5.runs:
        text = json.dumps([r.kw["config"], [row for _, row in r.logs], r.summary], default=str)
        hits = [v for v in vals if v in text]
        assert hits == [], (r.kw["name"], hits[:5])


def test_9_ok_records_are_not_uploaded_again_and_nothing_goes_up_while_a_process_runs(w5):
    n = len(w5.runs)
    code, out = upload(w5)
    assert code == 0 and len(w5.runs) == n and "上げてある。上げ直さない" in out
    d = R5.processes_root(w5.t5) / "20261228T000000Z"
    with removed_after(d):
        write_json(d / "supervisor.json", dict(status="running", run_id="made up"))
        code, out = upload(w5)
        assert code == 2 and "nothing is uploaded" in out and len(w5.runs) == n
    assert w5.n_runs_before_check == n - 1  # the summary went up last, by itself


# ----------------------------------------------------------------------------- 10. the screen

def test_10_no_value_and_no_cost_number_on_the_screen(w5):
    vals = value_strings(w5)
    text = "\n".join(w5.outs)
    assert "process: " in text and "図Aの解析：完了" in text and "GPUの最初の確かめ：合格" in text
    assert [v for v in vals if v in text] == []
    assert [c for c in COST_NUMBERS if c in text] == []
    md = sorted(R5.check_root(w5.t5).glob("todo5_*.md"))
    for p in md:
        assert [c for c in COST_NUMBERS if c in p.read_text()] == [] and not [v for v in vals if v in p.read_text()]


def test_10_a_broken_cost_table_shows_only_its_type_and_keys(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    obj = cost_obj()
    obj["session_prep"]["expected_sessions"] = 2.4375  # read_cost_table's ValueError names the value
    write_cost_table(monkeypatch, ns.root, obj)
    outs = [run5("next"), run5("setup"), run5("start", RUN1, "--units-now", "299")]
    text = "\n".join(o for _, o in outs)
    assert "費用：確かめられない（ValueError; keys: session_prep, expected_sessions）" in text
    assert "setup: the cost table: ValueError (keys: session_prep, expected_sessions)" in text
    assert [c for c in COST_NUMBERS if c in text] == []
    kept_text = json.dumps(R5.current_session(ns.t5)["items"])
    assert "2.4375" in kept_text  # the whole text is in the session's items
    put_setup(ns, "cpu")
    code, out = run5("figa", "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "2.4375" not in out and "ValueError" in out


# ----------------------------------------------------------------------------- 11. drivecheck and finish-check

def test_11_drivecheck_records_a_changed_file(w5):
    est = sorted(p for p in R5.estimates_root(w5.t5).glob("*/*.json") if not p.name.endswith(".sha256.json"))[0]
    before = {p.parent for p in R5.setup_root(w5.t5).glob("drivecheck_*/record.json")}
    with kept(est):
        est.write_bytes(est.read_bytes() + b" ")
        code, out = run5("drivecheck")
        assert code == 1 and "食い違い 1" in out
    (new,) = {p.parent for p in R5.setup_root(w5.t5).glob("drivecheck_*/record.json")} - before
    with removed_after(new):
        rec = json.loads((new / "record.json").read_text())
        bad = [f for f in rec["files"] if f["result"] == "mismatch"]
        assert [f["file"] for f in bad] == [R5.rel(w5.t5, est)] and rec["checked_all_match"] is False


def test_11_drivecheck_refuses_without_a_boot_id(w5, monkeypatch):
    monkeypatch.setenv("EXP07_BOOT_ID_FILE", str(w5.tmp / "no_such_boot_id"))
    code, out = run5("drivecheck")
    assert code == R5.EXIT_REFUSED and "boot id cannot be read" in out


def test_11_finish_check_is_not_ok_when_a_local_record_and_its_drive_copy_differ(w5):
    pid = w5.pids[0]
    local = R5.local_pdir(pid)
    with removed_after(local):
        local.mkdir(parents=True)
        for name in ("process.json", "supervisor.json"):
            shutil.copy(R5.processes_root(w5.t5) / pid / name, local / name)
        code, out = run5("finish-check")
        assert code == 0 and out.strip().endswith("OK")
        sup = json.loads((local / "supervisor.json").read_text())
        (local / "supervisor.json").write_text(C.json_text(dict(sup, wandb_status="failed")))
        code, out = run5("finish-check")
        assert code == 0  # W&B fields are left out of the comparison
        (local / "supervisor.json").write_text(C.json_text(dict(sup, status_note="changed here")))
        code, out = run5("finish-check")
        assert code == 1 and f"process {pid}: Drive's supervisor.json is not the local one" in out
