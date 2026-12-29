"""exp07 part 19b (commit 45, the request of 2026-12-27, sec. 8.1): tests 4 (the gate), 5 (the GPU tests), 15 (W&B,
a made-up wandb module) and 19 (the notebook). CPU only, no GPU, no network, nothing uploaded; made-up values only.
"""
import json
import re
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_exp07_part19b_env import (A100, EXP, R6, TC, C, U6, env6, exp07_full_float32_module,  # noqa: E402,F401
                                    exp07_full_float32_test, exp07_process_state_module, exp07_process_state_test,
                                    flags_of, gate_up, gpu_ready, items, put_trial, quiet, run6, sha)


# ============================================================================= test 4: the gate

def test_4_a_the_gate_twice_its_inputs_copied_and_made_once(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, gpu="")
    code, text = run6("gate")
    assert code == R6.EXIT_REFUSED and "setup --cpu" in text  # no setup here yet
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("gate")
    assert code == 0, text
    folder = R6.existing_gate(ns.t6)
    assert folder is not None and (folder / "out" / "gate.json").is_file()
    rr = C.read_json(folder / "run_record.json")
    assert rr["exit_code"] == 0 and rr["comparison"]["same"] is True and rr["second_run"]["exit_code"] == 0
    assert rr["manifest_sha256"] == sha(folder / "out" / "manifest.json")
    assert rr["inputs_copy"]["folder"] == f"inputs/{folder.name}" and rr["inputs_copy"]["matched"] is True
    assert rr["boot_id"] == "boot-1" and rr["runtime_id"] == C.runtime_id() and rr["commit"] == TC.commit()
    assert "todo6_rules.py" in rr["tool_sha256"] and "todo6_inputs.py" in rr["tool_sha256"]
    g = C.read_json(folder / "out" / "gate.json")
    for f in g["inputs"]["files"]:
        assert sha(ns.t6 / "inputs" / folder.name / f["path"]) == f["sha256"]
    assert (folder / "run1.stdout.txt").is_file() and (folder / "run2.stdout.txt").is_file()
    assert not list((folder / "out").glob("*.txt"))  # the children's output is outside out/
    assert f"区間の門：完了、2回の走らせは同じ、入力の写しが合う（gate/{folder.name}/" in text
    assert "action" not in text and "run_adaptive_only" not in text and "branch" not in text
    code, text = run6("gate")
    assert code == R6.EXIT_REFUSED and "made once" in text
    assert len(R6.gate_folders(ns.t6)) == 1


def test_4_b_failed_differing_and_wrong_inputs_gates_are_flagged_and_kept(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, gpu="")
    assert run6("setup", "--cpu")[0] == 0
    monkeypatch.setenv("EXP07_TEST_FAKE_TODO6_RULES", str(ns.fakes["rules"]))
    for mode, kind in (("fail", "gate_failed"), ("differ", "gate_not_reproducible"), ("badsha", "gate_failed")):
        monkeypatch.setenv("EXP07_TEST_RULES_MODE", mode)
        time.sleep(1.05)
        code, text = run6("gate")
        assert code == 1 and f"相談の印：" in text, (mode, text)
        flag = flags_of(ns)[-1]
        assert flag["kind"] == kind and not flag.get("resolved_at")
        assert R6.existing_gate(ns.t6) is None
        code, text = run6("gate")
        assert code == R6.EXIT_REFUSED and "unresolved consult flags" in text
        name = R6.flags(ns.t6)[-1][0].name
        assert run6("resolve", name, "--note", "talked")[0] == 0
    assert len(R6.gate_folders(ns.t6)) == 3  # the failed gate folders are kept
    monkeypatch.setenv("EXP07_TEST_RULES_MODE", "")
    time.sleep(1.05)
    assert run6("gate")[0] == 0 and R6.existing_gate(ns.t6) is not None


def test_4_c_the_gate_not_on_wandb_refuses_gputest_and_start(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    assert run6("setup", "--cpu")[0] == 0
    assert run6("gate")[0] == 0
    code, text = run6("next")
    assert code == 0 and "W&Bに区間の門を上げる" in text
    assert run6("setup")[0] == 0
    for cmd in (["gputest", "t1"], ["start", "l3_adapt_s1"]):
        code, text = run6(*cmd)
        assert code == R6.EXIT_REFUSED and "not on W&B yet" in text, (cmd, text)
        assert items(ns)[-1]["refused"] == "gate"


def test_4_d_do_not_run(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, statement=None)
    gate_up(ns)
    assert R6.gate_action(R6.existing_gate(ns.t6)) == "do_not_run"
    code, text = run6("next")
    assert code == 0
    assert text.splitlines()[0] == "図Cは走らせない（(d)）。相談する"
    assert "GPU" not in text and "analyze" not in text and "時間" not in text
    assert run6("setup")[0] == 0
    for cmd in (["gputest", "t1"], ["start", "l3_adapt_s1"]):
        code, text = run6(*cmd)
        assert code == R6.EXIT_REFUSED and "走らせない" in text, (cmd, text)
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("analyze")
    assert code == R6.EXIT_REFUSED and "走らせない" in text


# ============================================================================= test 5: the GPU tests

def test_5_a_pass_fail_and_exception_and_what_passed_means(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    assert run6("setup")[0] == 0
    code, text = run6("gputest", "t1")
    assert code == 0 and "GPUのテスト t1：合格" in text and re.search(r"written: gputest/\S+/record.json sha256", text)
    folder, rr = R6.gputest_records(ns.t6)[-1]
    inner = folder / folder.name
    assert rr["passed"] is True and rr["test"] == "t1" and rr["gpu_kind"] == "a100" and rr["gpu_name"] == A100
    assert rr["record_sha256"] == sha(inner / "record.json") and rr["manifest_sha256"] == sha(inner / "manifest.json")
    assert rr["manifest_files"] == {"record.json": sha(inner / "record.json")}
    assert rr["boot_id"] == "boot-1" and rr["runtime_id"] == C.runtime_id() and rr["commit"] == TC.commit()
    assert not (inner / "run_record.json").exists() and (folder / "child.stdout.txt").is_file()
    assert R6.passed_tests(ns.t6, TC.commit()) == {"t1": folder.name}
    assert R6.passed_tests(ns.t6, "0" * 40) == {}  # another commit
    monkeypatch.setenv("EXP07_TEST_GT_MODE", json.dumps({"t2": "fail"}))
    code, text = run6("gputest", "t2")
    assert code == 1 and "不合格" in text and "相談の印：" in text
    f = flags_of(ns, "gputest_failed")
    assert len(f) == 1 and f[0]["test"] == "t2" and f[0]["gpu_kind"] == "a100"
    code, text = run6("gputest", "t3")
    assert code == R6.EXIT_REFUSED and "unresolved consult flags" in text
    assert run6("resolve", R6.flags(ns.t6)[-1][0].name, "--note", "talked")[0] == 0
    monkeypatch.setenv("EXP07_TEST_GT_MODE", json.dumps({"t3": "exception"}))
    code, text = run6("gputest", "t3")
    assert code == 1 and [f["test"] for f in flags_of(ns, "gputest_failed")].count("t3") == 1
    _, rr3 = R6.gputest_records(ns.t6)[-1]
    assert rr3["passed"] is False and rr3["record_sha256"] is None
    assert set(R6.passed_tests(ns.t6, TC.commit())) == {"t1"}


def test_5_b_a_missing_test_refuses_start_and_t4_gets_only_its_arguments(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    gpu_ready(ns, ("t1", "t2", "t4"))
    code, text = run6("start", "l3_adapt_s1")
    assert code == R6.EXIT_REFUSED and "['t3']" in text and items(ns)[-1]["refused"] == "4 tests"
    calls = {}
    for p in (ns.tmp / "markers").glob("gputest_*.json"):
        calls[p.name.split("_")[1]] = json.loads(p.read_text())
    t4 = calls["t4"]
    assert t4[0] == "t4" and sorted(t4[1::2]) == ["--gpu-kind", "--out", "--process-log"]
    t1 = calls["t1"]
    for a in ("--root", "--gate", "--data-dir", "--reserved-files", "--probe-seqs", "--reserved-dir",
              "--reserved-json"):
        assert a in t1
    out = Path(t1[t1.index("--out") + 1])
    assert out.parent.parent.name == "gputest" and out.name == out.parent.name and out.name.endswith("_t1")


def test_5_c_the_real_t4_twice_with_no_collision(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    assert run6("setup")[0] == 0
    monkeypatch.delenv("EXP07_TEST_FAKE_TODO6_GPUTEST")
    names = []
    for _ in range(2):
        code, text = run6("gputest", "t4")
        assert code == 0, text
        folder, rr = R6.gputest_records(ns.t6)[-1]
        names.append(folder.name)
        assert rr["passed"] is True and (folder / folder.name / "record.json").is_file()
    assert names[0] != names[1] and all(n.endswith("_t4") for n in names)
    assert len(list((ns.t6 / "processes").glob("*_gputest_t4.jsonl"))) >= 1


# ============================================================================= test 15: W&B

class FakeRun:
    def __init__(self, store, **kw):
        self.kw, self.logs, self.summary, self.artifacts, self.step = kw, [], {}, [], 0
        self.url = f"https://wandb.example/{kw['id']}"
        store.append(self)

    def log(self, row, step):
        self.logs.append((step, dict(row)))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        self.finished = True


class FakeSettings:
    def __init__(self, **kw):
        self.kw = kw


SILENT = dict(quiet=True, silent=True, console="off")  # part 19c, sec. 2.1: no wandb line on the screen


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, path, name):
        assert Path(path).is_file()
        self.files.append(name)


def fake_wandb(monkeypatch, store):
    mod = types.ModuleType("wandb")
    mod.init = lambda **kw: FakeRun(store, **kw)
    mod.Artifact = FakeArtifact
    mod.Settings = FakeSettings
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.setenv("WANDB_DIR", "unset")
    monkeypatch.delenv("WANDB_SILENT", raising=False)


def records_world(monkeypatch, ns):
    """A record of every kind of the upload table."""
    gate_up(ns)
    gpu_ready(ns, ("t1",))
    folder = R6.existing_gate(ns.t6)
    rr = C.read_json(folder / "run_record.json")
    TC.drive_write(folder / "run_record.json", C.json_text(R6.no_w(rr)))
    rid = put_trial(ns, "l3_adapt_s1", 1, "unreached")
    run_dir = R6.runs_root(ns.t6) / rid
    (run_dir / "train_loss.jsonl").write_text("".join(json.dumps(dict(
        step=s, tokens=64 * s, batch=64, train_loss=5.0, lr_mult=1.0, matrix_lr=0.01, adam_beta2=0.95)) + "\n"
        for s in (1, 2, 3)))
    (run_dir / "val.jsonl").write_text(json.dumps(dict(step=2, tokens=128, kinds=["grid"], subset_m=8, versions={
        "raw": dict(loss=5.5), "ewa0.9:keep": None}, train_time_s=1.5)) + "\n")
    (run_dir / "decisions.jsonl").write_text(json.dumps(dict(j=1, step=3, batch_before=64, batch_after=128)) + "\n")
    (run_dir / "end.json").write_text(json.dumps(dict(status="complete", stop_reason="token_cap")))
    for kind, prefix in (("cap", "cap_"), ("trash", "trash_")):
        d = R6.sub(ns.t6, kind)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{prefix}{C.compact()}.json").write_text(json.dumps(dict(made="up", test_mode=True)))
    an = R6.sub(ns.t6, "analysis") / C.compact()
    (an / "out").mkdir(parents=True)
    (an / "out" / "a.json").write_text("{}")
    (an / "out" / "manifest.json").write_text(json.dumps(dict(outputs={"a.json": sha(an / "out" / "a.json")})))
    (an / "runs.json").write_text("{}")
    (an / "run_record.json").write_text(json.dumps(dict(exit_code=0, comparison=dict(same=True), test_mode=True)))
    ck = R6.sub(ns.t6, "check")
    ck.mkdir(parents=True, exist_ok=True)
    (ck / f"todo6_{C.compact()}.json").write_text(json.dumps(dict(all_passed=True, criteria={"1": dict(passed=True)})))
    (ck / f"todo6_{C.compact()}.md").write_text("# made up\n")
    return rid


def test_15_one_run_per_record_skipped_when_ok_and_only(monkeypatch, tmp_path, capsys):
    ns = env6(monkeypatch, tmp_path)
    rid = records_world(monkeypatch, ns)
    store = []
    fake_wandb(monkeypatch, store)
    assert U6.main(["--only", "gate"]) == 0
    assert len(store) == 1 and store[0].kw["job_type"] == "gate"
    g = store[0]
    assert g.kw["name"] == g.kw["id"] == f"exp07-todo6-gate-{R6.existing_gate(ns.t6).name}"
    assert g.kw["entity"] == "hasegawa01-allegheny-college" and g.kw["project"] == "soap-cbs"
    assert g.kw["group"] == "exp07-todo6" and g.kw["resume"] == "allow"
    assert g.kw["settings"].kw == SILENT
    files = g.artifacts[0].files
    assert "run_record.json" in files and "out/gate.json" in files and "out/manifest.json" in files
    rr = C.read_json(R6.existing_gate(ns.t6) / "run_record.json")
    assert rr["wandb_status"] == "ok" and rr["wandb_url"] == g.url and rr["wandb_error"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rr["wandb_at"])
    store.clear()
    capsys.readouterr()
    assert U6.main([]) == 0
    kinds = {}
    for r in store:
        kinds.setdefault(r.kw["name"].split("-")[2] if not r.kw["name"].startswith(R6.RUN_PREFIX) else "trial",
                         []).append(r)
    assert sorted(kinds) == sorted(["setup", "gpu_kind", "gputest", "trial", "cap", "trash", "analysis", "check"])
    assert "gate" not in kinds  # ok already: not uploaded again
    assert "ok（上げてある。上げ直さない）" in capsys.readouterr().out
    trial = kinds["trial"][0]
    assert trial.kw["name"] == trial.kw["id"] == rid and trial.kw["job_type"] == "adapt"
    assert set(trial.kw["config"]) == {"spec", "config", "ledger", "probe"}
    keys = set()
    for _, row in trial.logs:
        keys |= set(row)
    assert {"train_loss", "batch", "tokens", "lr_mult", "matrix_lr", "adam_beta2", "val/raw", "train_time_s",
            "decision_j", "batch_before", "batch_after"} <= keys
    assert trial.summary["status"] == "complete"
    gt = kinds["gputest"][0]
    assert gt.kw["job_type"] == "gputest" and sorted(gt.artifacts[0].files) == ["manifest.json", "record.json",
                                                                                 "run_record.json"]
    an = kinds["analysis"][0]
    assert an.kw["job_type"] == "analysis" and {"runs.json", "run_record.json", "out/a.json"} <= set(an.artifacts[0].files)
    for k in ("setup", "gpu_kind", "cap", "trash"):
        assert all(r.kw["job_type"] == k for r in kinds[k])
    assert C.read_json(R6.runs_root(ns.t6) / rid / "supervisor" / "ledger.json")["wandb_status"] == "ok"
    assert all(r.kw["settings"].kw == SILENT for r in store)
    store.clear()
    assert U6.main([]) == 0 and store == []  # everything is ok: nothing goes up twice


def test_15_b_nothing_uploads_while_a_process_runs(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    records_world(monkeypatch, ns)
    put_trial(ns, "l3_adapt_s2", 1, "running")
    store = []
    fake_wandb(monkeypatch, store)
    assert quiet(U6.main, []) == 2 and store == []


# ============================================================================= test 19: the notebook

def test_19_the_notebook():
    nb = json.loads((EXP / "notebooks" / "todo6_colab.ipynb").read_text())
    cells = nb["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    tools = set(re.findall(r"exp07_colab_abcd/([A-Za-z0-9_]+\.py)", text))
    assert tools == {"todo6_run.py", "todo6_upload_wandb.py", "exp07_todo6_check.py"}
    assert "\u2014" not in text
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for src in code:
        for name in re.findall(r"^([A-Z_]+) = (.*)$", src, re.M):
            if name[0] in ("COMMIT", "UNITS_START", "UNITS_END", "UNITS_NOW", "UNITS_ADDED", "READ_AT"):
                assert name[1] == '""', name
        if "flush_and_unmount" in src:
            assert "if FINISH_OK:" in src and src.index("if FINISH_OK:") < src.index("flush_and_unmount")
        if '"finish-check"]' in src:
            assert 'FINISH_OK = r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == ["OK"]' in src
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        if c["cell_type"] == "code" and "WANDB_API_KEY" in src:
            before = "".join(cells[i - 1]["source"])
            assert "新しく上げたnotebookでは、シークレットの『ノートブックからのアクセス』をもう一度オンにする" in before
            assert 'replace(env["WANDB_API_KEY"], "<key>")' in src
    heads = [(i, "".join(c["source"]).splitlines()[0]) for i, c in enumerate(cells) if c["cell_type"] == "markdown"
             and "".join(c["source"]).startswith("# ") and re.match(r"# (G|T|R|A|B2)\. ", "".join(c["source"]))]
    assert [h.split(".")[0][2:] for _, h in heads] == ["G", "T", "R", "A", "B2"]
    for i, _ in heads:
        assert "ランタイムのタイプを変更" in "".join(cells[i]["source"]).splitlines()[1]
    assert nb["metadata"]["colab"]["gpuType"] == "A100" and nb["nbformat"] == 4
    assert "HEAD == COMMIT:" in text and "GITHUB_TOKEN_OPTIMCBS" in text
    # the commands of todo6_run the notebook uses are its own
    cmds = set(re.findall(r"todo6_run\.py (\w[\w-]*)", text)) | set(re.findall(r'todo6_run\.py", "([\w-]+)"', text))
    assert cmds <= {"probe", "session", "setup", "next", "gate", "gputest", "start", "watch", "stop", "classify",
                    "resolve", "release", "gpu-kind", "analyze", "drivecheck", "finish-check"}
    assert {"gate", "gputest", "start", "watch", "analyze", "drivecheck", "finish-check"} <= cmds
