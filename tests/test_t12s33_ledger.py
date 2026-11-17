"""Spec 14-6 sec. 14 (exp03 TODO12 stages 3-2 and 3-3): scripts/track3_cmp_ledger_t12s33.py, L1-L5. CPU only, no
Slurm, no network; the time of the records is left out where records are compared."""
import importlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_plan as TP  # noqa: E402  (the synthetic ledgers)
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402
import track3_cmp_ledger_t12s33 as LW  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402

ORIGINAL = (CL.EXPECTED_CLUSTER, CL.slurm_out, CL.train_start_record, CL.train_job_name)
TIME_KEYS = ("start_time", "start_epoch")


def originals():
    return (CL.EXPECTED_CLUSTER, CL.slurm_out, CL.train_start_record, CL.train_job_name)


def inputs(tmp, kind="job", test="q975", job_name="t12s33-h2", method="muonh", K=3250, mu="0.975"):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "manifest_103.json").write_text("{}\n")
    (tmp / "pip_freeze.txt").write_text("torch==2.14.0\n")
    tid = CL.train_id(3, test, method, "dang", 1, 524288, K, 1, mu, "0.7071067811865476")
    work = tmp / "project" / "runs" / "exp03" / "t12s33" / f"{job_name}_j23000001_r001" / f"{job_name}_j23000001" / "run"
    pt = PL.Point(method, {"0.975": "975", None: "95", "0.929": "929"}[mu], 524288)
    env = TP.env_of(kind, "h2" if kind == "job" else "check", 0, 1, pt.name, "first" if kind == "job" else "check")
    args = (tid, "23000001", job_name, TP.C40, TP.C40, TP.GPU, 2880, tmp / "manifest_103.json", TP.VERSIONS,
            tmp / "pip_freeze.txt", work, "a001", tmp / "project", tmp / "project" / "ledger" / "runs_t12s33")
    return tid, args, dict(tree_clean=True, environ=env)


def original_with(job_name, *args, **kw):
    """The original train_start_record with EXPECTED_CLUSTER anvil and train_job_name giving job_name."""
    saved = CL.EXPECTED_CLUSTER, CL.train_job_name
    CL.EXPECTED_CLUSTER, CL.train_job_name = "anvil", (lambda stage, test: job_name)
    try:
        return ORIGINAL[2](*args, **kw)
    finally:
        CL.EXPECTED_CLUSTER, CL.train_job_name = saved


@pytest.mark.parametrize("kind,test,job_name,method,mu", [
    ("job", "q975", "t12s33-h2", "muonh", "0.975"), ("job", "q95", "t12s33-w1r2", "muonw", None),
    ("check", "chk", "t12s33-check", "muonw", None)])
def test_l1_the_wrapper_changes_only_three_fields(tmp_path, frozen_files, kind, test, job_name, method, mu):
    _, args, kw = inputs(tmp_path, kind, test, job_name, method, mu=mu)
    with LW.patched():
        got = CL.train_start_record(*args, **kw)
    want = original_with(job_name, *args, **kw)
    assert set(got) - set(want) == {"t12s33", "code_sha256_t12s33"} and not set(want) - set(got)
    assert {k for k in want if k not in TIME_KEYS and got[k] != want[k]} == {"wandb_group"}
    assert got["wandb_group"] == ("exp03-step6-muoncmp-s33-anvil" if kind == "job" else "exp03-step6-muoncmp-s33-check")
    assert want["wandb_group"] == "exp03-step6-muoncmp-s3" and got["cluster"] == "anvil"
    t = got["t12s33"]
    assert t["kind"] == kind and t["run_serial"] == "001" and t["resume_n"] == 0
    assert t["plan_log"] == dict(file="/p/t12s33_plan/x.jsonl", line=1) and t["lr_table_commit"] == TP.C40
    assert got["code_sha256_t12s33"] == {rel: CL.sha256_file(REPO / rel) for rel in LW.FROZEN}
    assert got["wandb_run_name"] == got["run_id"]  # the display name is W&B's only (sec. 7)


def test_l1_the_files_of_sec_0():
    assert set(LW.FROZEN) == {
        "experiments/exp03_track3_baseline/todo12_s33_anvil_job.sbatch",
        "experiments/exp03_track3_baseline/todo12_s33_anvil_run.sh", "scripts/track3_cmp_ledger_t12s33.py",
        "scripts/track3_cmp_t12s33_upload.py", "scripts/track3_cmp_t12s33_plan.py",
        "scripts/track3_cmp_t12s33_driver.py", "experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh",
        "experiments/exp03_track3_baseline/results/todo12_s31_select.json",
        "experiments/exp03_track3_baseline/results/todo12_s33_lr_table.json",
        "experiments/exp03_track3_baseline/results/todo12_s33_step_seconds.json", "scripts/track3_sweep_plan.py",
        "scripts/track3_cmp_s33_lr_match.py"}
    assert "scripts/track3_cmp_t12s33.py" not in LW.FROZEN  # the tool is not frozen


def test_l1_a_missing_or_malformed_t12s33_variable_stops(tmp_path, frozen_files):
    for name, value in (("T12S33_PURPOSE", "seed2"), ("T12S33_POINT", "muonh_95"), ("T12S33_RESUME_N", "01"),
                        ("T12_RUN_SERIAL", "1"), ("T12S33_LR_TABLE_SHA256", "x"), ("T12S33_PLAN_LINE", "0"),
                        ("T12S33_JOB_LABEL", "w4"), ("T12S33_PLAN_LOG", None), ("T12S33_KIND", None)):
        _, args, kw = inputs(tmp_path / name)
        env = dict(kw["environ"])
        if value is None:
            env.pop(name)
        else:
            env[name] = value
        with LW.patched(), pytest.raises(CL.LedgerError):
            CL.train_start_record(*args, tree_clean=True, environ=env)


def test_l1_a_run_id_in_the_replica_stops(tmp_path, frozen_files, monkeypatch):
    tid, args, kw = inputs(tmp_path)
    rep = tmp_path / "replica"
    rep.mkdir()
    monkeypatch.setattr(LA, "REPLICA_LEDGER", rep)
    (rep / f"{CL.tid_run_id(tid, '23000001')}.json").write_text("{}")
    with LW.patched(), pytest.raises(CL.LedgerError, match="replica of Bridges-2"):
        CL.train_start_record(*args, **kw)


def test_l2_patched_puts_everything_back():
    importlib.reload(LW)  # reading the module changes nothing
    assert originals() == ORIGINAL
    with LW.patched():
        assert CL.EXPECTED_CLUSTER == "anvil" and CL.slurm_out is not ORIGINAL[1]
        assert CL.train_start_record is not ORIGINAL[2]
    assert originals() == ORIGINAL
    with pytest.raises(RuntimeError), LW.patched():
        raise RuntimeError("inside")
    assert originals() == ORIGINAL


def test_l2_main_puts_everything_back(monkeypatch, capsys):
    monkeypatch.setenv("T12S33_KIND", "job")
    assert LW.main(["train-cluster"]) == 0 and capsys.readouterr().out == "anvil\n"
    assert originals() == ORIGINAL

    def boom(argv):
        assert CL.EXPECTED_CLUSTER == "anvil"
        raise RuntimeError("inside")
    monkeypatch.setattr(CL, "main", boom)
    with pytest.raises(RuntimeError):
        LW.main(["train-cluster"])
    monkeypatch.undo()
    assert originals() == ORIGINAL


@pytest.mark.parametrize("cmd", ["train-list", "invalidate", "train-blocked", "s1-plan", "start", "finish", "cap-h"])
def test_l3_other_sub_commands_are_refused(cmd, monkeypatch, capsys):
    monkeypatch.setenv("T12S33_KIND", "job")
    assert LW.main([cmd, "--ledger-dir", "x"]) == 1 and "is refused" in capsys.readouterr().err


@pytest.mark.parametrize("kind", [None, "", "jobs", "CHECK"])
def test_l3_without_t12s33_kind_nothing_runs(kind, monkeypatch, capsys):
    if kind is None:
        monkeypatch.delenv("T12S33_KIND", raising=False)
    else:
        monkeypatch.setenv("T12S33_KIND", kind)
    assert LW.main(["train-cluster"]) == 1 and "T12S33_KIND" in capsys.readouterr().err


def test_l3_the_ledger_directory(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    (project / "ledger").mkdir(parents=True)
    (tmp_path / "link").symlink_to(project / "ledger")
    monkeypatch.setenv("PROJECT", str(project))
    argv = ["train-precheck", "--stage", "3", "--test", "q95", "--method", "muonw", "--setting", "dang", "--seed", "1",
            "--batch-tokens", "524288", "--train-steps", "3250", "--record-matrix", "1", "--ledger-dir"]
    for kind, d, ok in (("job", project / "ledger" / "runs_t12s33", True),
                        ("job", tmp_path / "link" / "runs_t12s33", True),  # the same after resolve()
                        ("job", project / "ledger" / "runs", False), ("job", project / "ledger" / "runs_t12s33_check",
                                                                      False),
                        ("check", project / "ledger" / "runs_t12s33_check", True),
                        ("check", project / "ledger" / "runs_t12s33", False)):
        monkeypatch.setenv("T12S33_KIND", kind)
        rc = LW.main(argv + [str(d)])
        err = capsys.readouterr().err
        assert (rc == 0) == ok, (kind, d, err)
        if not ok:
            assert "is not" in err
    monkeypatch.delenv("PROJECT")
    monkeypatch.setenv("T12S33_KIND", "job")
    assert LW.main(argv + [str(project / "ledger" / "runs_t12s33")]) == 1 and "PROJECT" in capsys.readouterr().err


@pytest.mark.parametrize("kind,job_name,test,ok", [
    ("job", "t12s33-w1", "q95", True), ("job", "t12s33-h3r12", "q929", True), ("job", "t12s33-w4", "q95", False),
    ("job", "t12s33-w1r0", "q95", False), ("job", "exp03-todo12-s3-q95", "q95", False), ("job", "t12s33-w1", "chk", False),
    ("job", "t12s33-w1", "lr95c", False), ("job", "t12s33-check", "q95", False), ("check", "t12s33-check", "chk", True),
    ("check", "t12s33-check", "q95", False), ("check", "t12s33-w1", "chk", False)])
def test_l3_the_job_name_and_the_test(kind, job_name, test, ok):
    if ok:
        LW.check_names(kind, job_name, test)
    else:
        with pytest.raises(CL.LedgerError):
            LW.check_names(kind, job_name, test)


def test_l3_train_finish_ends_only_anvils_runs(tmp_path, monkeypatch, capsys, frozen_files):
    project = tmp_path / "project"
    rec = TP.make_rec(project, PL.Point("muonw", "95", 524288), 3250, 1, outcome="failed", cluster="bridges2")
    monkeypatch.setenv("T12S33_KIND", "job")
    monkeypatch.setenv("PROJECT", str(project))
    rc = LW.main(["train-finish", "--run-id", rec["run_id"], "--ledger-dir", str(project / "ledger" / "runs_t12s33"),
                  "--torchrun-exit", "0", "--run-check", "x"])
    assert rc == 1 and "not anvil" in capsys.readouterr().err


def test_l4_step_k_state_reads_copy_out_inside_patched_only(tmp_path, frozen_files):
    project = tmp_path / "project"
    rec = TP.make_rec(project, PL.Point("muonw", "95", 524288), 3250, 1)
    # only copy.out has the step K line: the log and metrics.jsonl lose theirs, the ledger forgets
    rec2 = dict(rec, final_step=25, final_val_loss_text=None)
    log = Path(rec["work_dir"]) / "logs" / "a.txt"
    log.write_text("code\n" + "=" * 100 + "\n" + TP.val_line(25, 3250, "6.00000") + "\n")
    (Path(rec["sweep_out"]) / "metrics.jsonl").write_text(json.dumps(dict(kind="eval", step=0, val_loss=1.0)) + "\n")
    out = Path(rec["work_dir"]).parent.parent / "copy.out"
    with LW.patched():
        st = CL.step_k_state(rec2)
    assert len(st.where) == 1 and str(out) in st.where[0] and not st.unreadable
    st = CL.step_k_state(rec2)  # outside: logs/<job name>-<job id>.out under the repository, not there
    assert st.where == [] and any("Slurm output" in u for u in st.unreadable)


def test_l5_train_precheck(tmp_path, frozen_files):
    project = tmp_path / "project"
    led = project / "ledger" / "runs_t12s33"
    pt = PL.Point("muonw", "95", 524288)
    rec = TP.make_rec(project, pt, 3250, 1, outcome="failed")
    tid = CL.ledger_train_id(rec)
    with LW.patched():
        with pytest.raises(CL.LedgerError, match="valid ledger of the same run exists"):
            CL.train_precheck(led, tid)  # the same identity twice
        with pytest.raises(CL.LedgerError, match="still in the queue"):
            CL.train_precheck(led, tid, "23000001", in_queue=lambda j: True)
        assert "retry of" in CL.train_precheck(led, tid, "23000001", in_queue=lambda j: False)[0]
    # at most 3 runs of one identity (the first and 2 retries)
    TP.make_rec(project, pt, 3250, 1, job="23000002", outcome="failed", retry_of_job="23000001", purpose="fail_retry",
                label="w1", resume_n=1, saves=PL.save_steps(3250))
    TP.make_rec(project, pt, 3250, 1, job="23000003", outcome="failed", retry_of_job="23000002", purpose="fail_retry",
                label="w1", resume_n=2, saves=PL.save_steps(3250))
    with LW.patched(), pytest.raises(CL.LedgerError, match="at most 3"):
        CL.train_precheck(led, tid, "23000003", in_queue=lambda j: False)


def test_the_wandb_wrapper_names_the_run_by_its_handle(tmp_path, monkeypatch, frozen_files):
    """Sec. 7 and 20-2 (SF4): with a stand-in wandb (init records its arguments), name is the handle, id the run_id,
    project soap-cbs-t12s33; afterwards U.PROJECT and wandb.init are the originals."""
    import types
    import track3_cmp_t12s33_upload as UP
    import upload_track3_cmp_wandb as U
    calls = []

    class Run:
        url, settings, offline, disabled = "https://wandb.ai/x", types.SimpleNamespace(mode="online"), False, False
        summary = types.SimpleNamespace(update=lambda d: None)

        def log(self, *a, **kw):
            pass

        def finish(self):
            pass

        def log_artifact(self, art):
            pass

    class Artifact:
        def __init__(self, name, type):
            self.name = name

        def add_file(self, path):
            pass

    def init(**kw):
        calls.append(kw)
        return Run()
    fake = types.ModuleType("wandb")
    fake.init, fake.Artifact = init, Artifact
    monkeypatch.setitem(sys.modules, "wandb", fake)
    project = tmp_path / "project"
    rec = TP.make_rec(project, PL.Point("muonh", "975", 524288), 3250, 11, job="23000005", serial=7, label="h2",
                      resume_n=2, purpose="krule", saves=(), lr="0.7071067811865476")
    path = project / "ledger" / "runs_t12s33" / f"{rec['run_id']}.json"
    assert UP.main([str(path)]) == 0
    assert len(calls) == 1
    kw = calls[0]
    assert kw["name"] == "t12s33-h2r2-j23000005-r007" and kw["id"] == rec["run_id"] and kw["project"] == "soap-cbs-t12s33"
    assert "K3250" not in kw["name"] and kw["group"] == "exp03-step6-muoncmp-s33-anvil"
    assert U.PROJECT == "soap-cbs" and fake.init is init
    after = json.loads(path.read_text())
    assert after["wandb_status"] == "ok" and after["wandb_run_name"] == rec["run_id"]
