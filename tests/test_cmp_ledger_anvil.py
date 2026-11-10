"""Spec 14-5 sec. 8-2 (exp03 TODO12 stage 3-1 case C): scripts/track3_cmp_ledger_anvil.py, the ledger commands of the
training jobs on Anvil AI. CPU only, no Slurm, no network; the time of the records is fixed where it is compared."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

ORIGINAL_START = CL.train_start_record
C40 = "c" * 40
# The 11/7 check job's versions in VERSIONS_PY's form (cuDNN an integer, NCCL a string)
VERSIONS = dict(cuda="13.0", cudnn=92400, nccl="2.30.7", python="3.12.14", torch="2.14.0+cu130", triton="3.8.0")
TIME_KEYS = ("start_time", "start_epoch")


def inputs(tmp, test="lr95p1", method="muon2", setting="dang", batch=524288, steps=3250, mu=None, lr="2.0",
           job="23000001", cluster="anvil"):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "manifest_103.json").write_text("{}\n")
    (tmp / "pip_freeze.txt").write_text("torch==2.14.0\n")
    tid = CL.train_id(3, test, method, setting, 0, batch, steps, 1, mu, lr)
    name = CL.train_job_name(3, test)
    work = tmp / "project" / "runs" / "exp03" / f"{name}_j{job}" / "run"
    args = (tid, job, name, C40, C40, "NVIDIA H100 80GB HBM3", 180, tmp / "manifest_103.json", VERSIONS,
            tmp / "pip_freeze.txt", work, "a001", tmp / "project", tmp / "led")
    kw = dict(tree_clean=True, environ=dict(SLURM_CLUSTER_NAME=cluster, SLURM_JOB_ID=job))
    return tid, args, kw


def wrapped(*args, **kw):
    saved = CL.EXPECTED_CLUSTER
    CL.EXPECTED_CLUSTER = "anvil"
    try:
        return LA.wrap_start(ORIGINAL_START)(*args, **kw)
    finally:
        CL.EXPECTED_CLUSTER = saved


def original_anvil(*args, **kw):
    saved = CL.EXPECTED_CLUSTER
    CL.EXPECTED_CLUSTER = "anvil"
    try:
        return ORIGINAL_START(*args, **kw)
    finally:
        CL.EXPECTED_CLUSTER = saved


@pytest.mark.parametrize("test,method,setting,batch,steps,mu,lr", [
    ("lr95p1", "muon2", "dang", 524288, 3250, None, "2.0"), ("lr975n1", "muonh", "dang", 2097152, 1275, "0.975",
                                                           "0.7071067811865476"),
    ("dref", "muonw", "dang", 2097152, 813, None, None), ("anvrec", "muonh", "rec", 524288, 3250, None, None)])
def test_1_the_wrapper_changes_only_three_fields(tmp_path, test, method, setting, batch, steps, mu, lr):
    _, args, kw = inputs(tmp_path, test, method, setting, batch, steps, mu, lr)
    got, want = wrapped(*args, **kw), original_anvil(*args, **kw)
    assert got["wandb_group"] == f"exp03-step6-muoncmp-s3-anvil" and want["wandb_group"] == "exp03-step6-muoncmp-s3"
    assert got["anvil_code_sha256"] == {rel: CL.sha256_file(REPO / rel) for rel in LA.ANVIL_CODE}
    assert set(got) - set(want) == {"anvil_code_sha256"} and not set(want) - set(got)
    differ = {k for k in want if k not in TIME_KEYS and got[k] != want[k]}
    assert differ == ({"wandb_group", "seed_role"} if test == "anvrec" else {"wandb_group"})
    assert got["cluster"] == got["slurm_cluster_name"] == "anvil"


def test_2_main_puts_back_what_it_replaced(monkeypatch, capsys):
    import importlib
    importlib.reload(LA)  # reading the module changes nothing
    assert CL.EXPECTED_CLUSTER == "bridges2" and CL.train_start_record is ORIGINAL_START
    assert LA.main(["train-cluster"]) == 0 and capsys.readouterr().out.strip() == "anvil"
    assert CL.EXPECTED_CLUSTER == "bridges2" and CL.train_start_record is ORIGINAL_START

    def boom(argv):
        assert CL.EXPECTED_CLUSTER == "anvil" and CL.train_start_record is not ORIGINAL_START
        raise RuntimeError("inside")
    monkeypatch.setattr(CL, "main", boom)
    with pytest.raises(RuntimeError):
        LA.main(["train-list", "--stage", "3", "--test", "dref", "--ledger-dir", "x"])
    assert CL.EXPECTED_CLUSTER == "bridges2" and CL.train_start_record is ORIGINAL_START


def test_3_the_cluster(tmp_path, monkeypatch, capsys):
    _, args, kw = inputs(tmp_path, cluster="bridges2")
    with pytest.raises(CL.LedgerError, match="not 'anvil'"):
        wrapped(*args, **kw)
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "bridges2")
    rc = LA.main(["train-start", "--stage", "3", "--test", "dref", "--method", "muonw", "--setting", "dang", "--seed",
                  "0", "--batch-tokens", "2097152", "--train-steps", "813", "--record-matrix", "1", "--job-id", "1",
                  "--job-name", "exp03-todo12-s3-dref", "--commit", C40, "--submit-commit", C40, "--gpu-model", "g",
                  "--manifest", "m", "--versions", json.dumps(VERSIONS), "--pip-freeze", "p", "--work-dir", "w", "--host", "h",
                  "--project", "p", "--ledger-dir", str(tmp_path / "led"), "--cap-min", "180"])
    assert rc == 1 and "SLURM_CLUSTER_NAME is 'bridges2', not 'anvil'" in capsys.readouterr().err
    assert LA.main(["train-cluster"]) == 0 and capsys.readouterr().out == "anvil\n"


@pytest.mark.parametrize("cmd", ["s1-plan", "s1-env", "s1-precheck", "start", "finish", "run-id", "cap-h"])
def test_4_stage_1_commands_are_refused(cmd, capsys):
    assert LA.main([cmd]) == 1 and "stage 1 command" in capsys.readouterr().err


def test_5_a_ledger_dir_in_a_replica_is_refused(tmp_path, monkeypatch, capsys):
    rep_o, rep_h = tmp_path / "rep_o", tmp_path / "rep_h"
    (rep_o / "ledger" / "runs").mkdir(parents=True)
    rep_h.mkdir()
    (tmp_path / "link").symlink_to(rep_o / "ledger")
    monkeypatch.setattr(LA, "REPLICAS", (rep_o, rep_h))
    for d in (rep_o / "ledger" / "runs", rep_h, tmp_path / "link" / "runs", tmp_path / "link"):
        assert LA.main(["train-list", "--stage", "3", "--test", "dref", "--ledger-dir", str(d)]) == 1
        assert "inside a replica of Bridges-2" in capsys.readouterr().err
    assert LA.main(["train-list", "--stage", "3", "--test", "dref", "--ledger-dir", str(tmp_path / "led")]) == 0


def test_6_a_run_id_in_the_replica_stops_train_start(tmp_path, monkeypatch):
    tid, args, kw = inputs(tmp_path)
    rep = tmp_path / "rep" / "ledger" / "runs"
    rep.mkdir(parents=True)
    monkeypatch.setattr(LA, "REPLICA_LEDGER", rep)
    assert wrapped(*args, **kw)["run_id"] == CL.tid_run_id(tid, "23000001")
    (rep / f"{CL.tid_run_id(tid, '23000001')}.json").write_text("{}\n")
    with pytest.raises(CL.LedgerError, match="replica of Bridges-2's ledgers"):
        wrapped(*args, **kw)


def write(led, rec):
    led.mkdir(parents=True, exist_ok=True)
    (led / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def test_7_train_finish_refuses_another_cluster(tmp_path, capsys):
    _, args, kw = inputs(tmp_path)
    rec = write(tmp_path / "led", dict(wrapped(*args, **kw), cluster="bridges2"))
    rc = LA.main(["train-finish", "--run-id", rec["run_id"], "--ledger-dir", str(tmp_path / "led"),
                  "--torchrun-exit", "0", "--run-check", str(tmp_path / "rc.json")])
    assert rc == 1 and "has the cluster 'bridges2', not anvil" in capsys.readouterr().err
    write(tmp_path / "led", dict(rec, cluster="anvil"))  # then the original's own checks run (here: not its job)
    rc = LA.main(["train-finish", "--run-id", rec["run_id"], "--ledger-dir", str(tmp_path / "led"),
                  "--torchrun-exit", "0", "--run-check", str(tmp_path / "rc.json")])
    assert rc == 1 and "SLURM_JOB_ID" in capsys.readouterr().err


@pytest.mark.parametrize("test,method,setting,batch,steps,lr,role", [
    ("anvrec", "muonw", "rec", 524288, 3250, None, "check"), ("lr95p1", "muon2", "dang", 524288, 3250, "2.0",
                                                           "development"),
    ("lr95p2", "muon2", "dang", 524288, 3250, "4.0", "development"),
    ("dref", "muonh", "dang", 2097152, 813, None, "development")])
def test_8_seed_role(tmp_path, test, method, setting, batch, steps, lr, role):
    _, args, kw = inputs(tmp_path, test, method, setting, batch, steps, None, lr)
    assert wrapped(*args, **kw)["seed_role"] == role


def ledger_of(tmp, test, method, job, batch=None, steps=None, lr=None, setting="dang"):
    batch = batch or (2097152 if test == "dref" else 524288)
    steps = steps or (813 if test == "dref" else 3250)
    _, args, kw = inputs(tmp / f"j{job}", test, method, setting, batch, steps, None, lr, job=job)
    return write(tmp / "led", dict(wrapped(*args, **kw), status="failed"))


@pytest.mark.parametrize("head", LA.HEADS)
def test_9_invalidate_takes_the_three_heads(tmp_path, monkeypatch, head):
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    ledger_of(tmp_path, "lr95p1", "muon2", "23000001", lr="2.0")
    with pytest.raises(CL.LedgerError, match="must start with"):
        LA.invalidate(tmp_path / "led", "23000001", "no head", read_queue=lambda: [])
    with pytest.raises(CL.LedgerError, match="must start with"):
        LA.invalidate(tmp_path / "led", "23000001", f"{head}x glued", read_queue=lambda: [])
    LA.invalidate(tmp_path / "led", "23000001", f"{head} revision 9: why", read_queue=lambda: [])
    rec = json.loads(next((tmp_path / "led").glob("*j23000001.json")).read_text())
    assert rec["invalid"] is True and rec["invalid_reason"] == f"{head} revision 9: why"
    assert LA.reason_head(rec["invalid_reason"]) == head and LA.reason_head("[caseC:other] x") is None


def test_9_the_queue_of_a_dref_run(tmp_path, monkeypatch):
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    ledger_of(tmp_path, "dref", "muonw", "23000002")
    name = "exp03-todo12-s3-dref"
    other = [(name, f"{C40} muonh B2097152 dref"), ("exp03-todo12-s3-lr95p1", f"{C40} muonw B524288 lr95p1")]
    LA.invalidate(tmp_path / "led", "23000002", "[caseC:rerun] r", read_queue=lambda: other)  # another method passes
    ledger_of(tmp_path, "dref", "muonw", "23000003")
    for queued in ([(name, f"{C40} muonw B2097152 dref")], [(name, "cannot be read")]):
        with pytest.raises(CL.LedgerError, match="exp03-todo12-s3-dref job is in the queue"):
            LA.invalidate(tmp_path / "led", "23000003", "[caseC:rerun] r", read_queue=lambda: queued)
    # a condition's run keeps the original rule: a queued job of the same condition refuses it
    ledger_of(tmp_path, "lr95p1", "muon2", "23000004", lr="2.0")
    with pytest.raises(CL.LedgerError, match="same stage 3-1 condition"):
        LA.invalidate(tmp_path / "led", "23000004", "[caseC:rerun] r",
                      read_queue=lambda: [("exp03-todo12-s3-lr95p2", f"{C40} muon2 B524288 lr95p2")])


def test_9_invalidate_calls_the_original_with_queue_names(tmp_path, monkeypatch, capsys):
    ledger_of(tmp_path, "anvrec", "muonh", "23000005", setting="rec")
    seen = {}

    def fake(ledger_dir, job, reason, queue_names=None, queue_jobs=None):
        seen.update(job=job, reason=reason, names=queue_names, jobs=queue_jobs)
        return [], ["tag later"]
    monkeypatch.setattr(CL, "invalidate", fake)
    monkeypatch.setattr(CL, "main", lambda argv: pytest.fail("CL.main must not run for invalidate"))
    monkeypatch.setattr(CL, "queue_name_comments", lambda: [("exp03-todo12-s3-anvrec", f"{C40} muonw B524288 anvrec"),
                                                           ("exp03-todo12-s3-anvrec", f"{C40} muonh B524288 anvrec")])
    assert LA.main(["invalidate", "--job", "23000005", "--reason", "[caseC:div] d", "--ledger-dir",
                    str(tmp_path / "led")]) == 0
    assert seen["job"] == "23000005" and seen["reason"] == "[caseC:div] d" and callable(seen["names"])
    assert seen["names"]() == ["exp03-todo12-s3-anvrec"]  # the muonh job only, not the muonw one
    assert capsys.readouterr().err == "WARNING: tag later\n"  # as the original main's branch


def test_9_the_display_and_exit_code_are_the_originals(tmp_path, monkeypatch, capsys):
    """An error of CL.invalidate gives what the original main gives (ERROR: ..., exit 1)."""
    monkeypatch.setattr(CL, "queue_name_comments", lambda: [])
    args = ["invalidate", "--job", "99", "--reason", "[caseC:D3a] x", "--ledger-dir", str(tmp_path / "led")]
    (tmp_path / "led").mkdir()
    assert LA.main(args) == CL.main(args) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2 and err[0] == err[1] and err[0].startswith("ERROR: no TODO12 ledger of job 99")


KINDS = {  # spec 14-5 sec. 8-2, 10 (revision 4, S3): A, O, anvrec and dref, each on its own
    "A": ("lr975n1", "muonh", "dang", 2097152, 1275, "0.975", "0.7071067811865476"),
    "O": ("lr95p2", "muon2", "dang", 524288, 3250, None, "4.0"),
    "anvrec": ("anvrec", "muonw", "rec", 524288, 3250, None, None),
    "dref": ("dref", "muonw", "dang", 2097152, 813, None, None)}


@pytest.mark.parametrize("kind", KINDS)
def test_10_train_precheck_is_the_originals(tmp_path, capsys, kind):
    test, method, setting, batch, steps, mu, lr = KINDS[kind]
    led = tmp_path / "led"
    ident = ["--stage", "3", "--test", test, "--method", method, "--setting", setting, "--seed", "0",
             "--batch-tokens", str(batch), "--train-steps", str(steps), "--record-matrix", "1", "--ledger-dir",
             str(led)] + (["--mu", mu] if mu else []) + (["--lr-mult", lr] if lr else [])
    led.mkdir()
    outs = []
    for k in range(4):
        got = [(f(["train-precheck", *ident]), capsys.readouterr()) for f in (LA.main, CL.main)]
        assert got[0][0] == got[1][0] and got[0][1] == got[1][1]
        outs.append((got[0][0], got[0][1].err))
        _, args, kw = inputs(tmp_path / f"j{k}", test, method, setting, batch, steps, mu, lr, job=f"2300010{k}")
        write(led, dict(wrapped(*args, **kw), status="failed"))
    assert [rc for rc, _ in outs] == [0, 1, 1, 1]
    assert "a valid ledger of the same run exists" in outs[1][1]
    assert "this identity has 3 runs" in outs[3][1] and "at most 3" in outs[3][1]  # U12, the generation's count


@pytest.mark.parametrize("head,ok", [(LA.HEADS[1], False), (LA.HEADS[2], False), (LA.HEADS[0], True)])
def test_11_a_check_failed_run_takes_only_d3a(tmp_path, monkeypatch, head, ok):
    """Decision 22 (revision 4, S1): the original refuses to mark a ledger twice, so a wrong head on a check_failed run
    could never be undone; the wrapper refuses [caseC:div] and [caseC:rerun] on a ledger of that form."""
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    rec = ledger_of(tmp_path, "lr95p2", "muon2", "23000009", lr="4.0")
    write(tmp_path / "led", dict(rec, status="complete", final_step=3250, run_check_ok=False, diverged=False))
    if ok:
        LA.invalidate(tmp_path / "led", "23000009", f"{head} revision 9", read_queue=lambda: [])
        assert json.loads((tmp_path / "led" / f"{rec['run_id']}.json").read_text())["invalid"] is True
    else:
        with pytest.raises(CL.LedgerError, match=r"check_failed\): D4 ends only with \[caseC:D3a\]"):
            LA.invalidate(tmp_path / "led", "23000009", f"{head} revision 9", read_queue=lambda: [])
        assert "invalid" not in json.loads((tmp_path / "led" / f"{rec['run_id']}.json").read_text())
    # a run that diverged or did not reach step K is not of that form
    other = ledger_of(tmp_path, "lr95p1", "muon2", "23000010", lr="2.0")
    write(tmp_path / "led", dict(other, final_step=1625, run_check_ok=False, diverged=True))
    LA.invalidate(tmp_path / "led", "23000010", f"{LA.HEADS[1]} revision 9", read_queue=lambda: [])


@pytest.mark.parametrize("head,ok", [(LA.HEADS[1], False), (LA.HEADS[2], False), (LA.HEADS[0], True)])
def test_12_a_diverged_run_whose_tree_changed_is_check_failed_too(tmp_path, monkeypatch, head, ok):
    """Revision 5, 検討1: S.run_state does not take a divergence of a run whose tree changed as a divergence
    (track3_cmp_s31.py line 452), so a ledger with diverged and tree_changed both true, run_check_ok false and step K
    reached is of the check_failed form."""
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    rec = ledger_of(tmp_path, "lr95p2", "muon2", "23000011", lr="4.0")
    write(tmp_path / "led", dict(rec, status="failed", final_step=3250, run_check_ok=False, diverged=True,
                                 tree_changed=True))
    if ok:
        LA.invalidate(tmp_path / "led", "23000011", f"{head} revision 9", read_queue=lambda: [])
        assert json.loads((tmp_path / "led" / f"{rec['run_id']}.json").read_text())["invalid"] is True
    else:
        with pytest.raises(CL.LedgerError, match=r"check_failed\): D4 ends only with \[caseC:D3a\]"):
            LA.invalidate(tmp_path / "led", "23000011", f"{head} revision 9", read_queue=lambda: [])
        assert "invalid" not in json.loads((tmp_path / "led" / f"{rec['run_id']}.json").read_text())
    # the same with the tree unchanged is a divergence (S.run_state's diverged): not of that form
    other = ledger_of(tmp_path, "lr95p1", "muon2", "23000012", lr="2.0")
    write(tmp_path / "led", dict(other, status="failed", final_step=3250, run_check_ok=False, diverged=True,
                                 tree_changed=False))
    LA.invalidate(tmp_path / "led", "23000012", f"{LA.HEADS[1]} revision 9", read_queue=lambda: [])
