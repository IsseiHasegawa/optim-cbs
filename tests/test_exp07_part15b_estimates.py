"""exp07 part 15b (commit 35, the request of 2026-12-26, sec. 8.1 items 4, 5, 6 and 12): todo5_run's first-check,
start's checks, the estimate process under its supervisor, classify, stop and resolve. The first check's whole path
runs once on the CPU with part 15a's small model; the other tests run F16's stand-in, which writes the part 15a
world's made-up estimates. Every number is made up.
"""
import json
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part15b_env import (C, R5, SLOW, TC, _load, appendix, env5, finish, flags_of, items,  # noqa: E402
                                    pid_of, put_figa, put_first_check, put_setup, put_small_run, quiet, required,
                                    run5, small_run, wait_ended, write_estimates, write_json, READ_AT)
from test_exp07_part15a_world import I5  # noqa: E402

E5 = _load("exp07_todo5_check", "exp07_todo5_check_tool")
RUN1 = "l3_b262144_s2"


def a100_env(monkeypatch, tmp_path, *, figa=True, first=True, fake=True, **kw):
    ns = env5(monkeypatch, tmp_path, **kw)
    put_setup(ns, "a100")
    if figa:
        put_figa(ns)
    if first:
        put_first_check(ns)
    if fake:
        monkeypatch.setenv("EXP07_TEST_FAKE_TODO5_ESTIMATE", str(ns.fakes["f16"]))
    return ns


def est_mode(monkeypatch, **mode):
    monkeypatch.setenv("EXP07_TEST_EST_MODE", json.dumps(mode))


def run1(ns):
    return required(ns)[0]


def ckpt_row(ns, rid, *, step, file):
    """One more ckpt_index.jsonl row of a run (excluded: its file is not there or is under ckpt/pre_resume<n>/)."""
    rd = I5.run_dir(ns.root, rid)
    B = json.loads((rd / "config.json").read_text())["run"]["batch_tokens"]
    with open(rd / "ckpt_index.jsonl", "a") as f:
        f.write(json.dumps(dict(step=step, tokens=step * B, file=file, size=1, sha256="0" * 64)) + "\n")


def started(ns, run=RUN1, units="299"):
    code, out = run5("start", run, "--units-now", units)
    assert code == 0, out
    return pid_of(out)


def stale_process(ns, pid, *, rid, status="running", failed_step=None, done_steps=()):
    """A process of another runtime on Drive, as a lost runtime leaves it: its supervisor record (last heartbeat
    10,000 s old) and its child's process record."""
    d = R5.processes_root(ns.t5) / pid
    old = time.time() - 10000
    children = [dict(index=1, record="process_record_a1.json", retry=False, outcome=None,
                     failed_point=None if failed_step is None else dict(run_id=rid, step=failed_step))]
    write_json(d / "supervisor.json", dict(format=R5.SUP_FORMAT, process_id=pid, group=R5.GROUP, kind="estimate",
                                           run_id=rid, status=status, start_epoch=old, runtime_id="other-runtime",
                                           boot_id="boot-other", supervisor_pid=999999, torchrun_pid=None,
                                           heartbeats=[dict(at="made up", epoch=old)], stop_requests_accepted=[],
                                           children=children, flags=[]))
    rows = [dict(index=i + 1, run_id=rid, step=s, status="estimated", seconds=1.0) for i, s in enumerate(done_steps)]
    if failed_step is not None:
        rows.append(dict(index=len(rows) + 1, run_id=rid, step=failed_step, status="failed", seconds=None))
    write_json(d / "process_record_a1.json", dict(status="failed" if failed_step else "running", rows=rows))
    return d


def steps_of(ns, rid):
    return [c["step"] for c in I5.run_checkpoints(I5.run_dir(ns.root, rid))["included"]]


# ----------------------------------------------------------------------------- 4. first-check

@SLOW
def test_4_the_first_check_on_the_cpu_with_the_small_model(monkeypatch, tmp_path, small_run):
    ns = a100_env(monkeypatch, tmp_path, first=False, fake=False)
    put_small_run(ns, small_run)
    code, out = run5("first-check", "--units-now", "299")
    assert code == 0, out
    (folder,) = [f for f, _ in R5.first_checks(ns.t5)]
    rec = json.loads((folder / "record.json").read_text())
    assert rec["passed"] is True and rec["failure"] is None and rec["step"] == 1
    assert set(rec["relative_differences"]) == {"versions.main.A.U", "versions.main.A.L", "B.U", "naganuma.U",
                                                "ceiling"}
    assert all(set(d) == {"a-b", "a-c", "b-c"} for d in rec["relative_differences"].values())
    s = rec["seconds"]
    assert len(s["f16_rows"]) == 2 and all(x > 0 for x in s["f16_rows"])
    assert s["f16_prep"] > 0 and s["f16_total"] > 0 and s["figb_estimate"] > 0 and s["figb_estimate_wall"] > 0
    rid = run1(ns)["run_id"]
    for k in ("a", "b", "c"):
        assert f"{k}/{rid}/step0000001.json" in rec["files"]
    assert rec["files"]["compare.json"] == C.sha256_file(folder / "compare.json")
    assert rec["boot_id"] == "boot-1" and rec["runtime_id"] == C.runtime_id()
    assert "秒：F16" in out and "GPUの最初の確かめ：合格" in out and "ceiling: a-b" in out
    sess = R5.current_session(ns.t5)
    cut = [r for r in sess["readings"] if r["kind"] == "first_check_start"]
    assert len(cut) == 1 and cut[0]["folder"] == f"first_check/{folder.name}"
    cost = json.loads((R5.cost_root(ns.t5) / cut[0]["cost_record"]).read_text())
    assert cost["starts"] == dict(folder=f"first_check/{folder.name}") and cost["passed"] is True
    assert flags_of(ns) == [] and R5.first_check_passed(ns.t5)
    code, out = run5("first-check", "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "a passed first check exists already" in out


def fake_first(monkeypatch, ns, scale="1"):
    monkeypatch.setenv("EXP07_TEST_FAKE_FIGB_ESTIMATE", str(ns.fakes["fe"]))
    monkeypatch.setenv("EXP07_TEST_FE_SCALE", scale)


def test_4_a_large_difference_fails_flags_and_start_is_refused(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    fake_first(monkeypatch, ns, scale="2")
    code, out = run5("first-check", "--units-now", "299")
    assert code == 1 and "GPUの最初の確かめ：不合格" in out
    (folder,) = [f for f, _ in R5.first_checks(ns.t5)]
    rec = json.loads((folder / "record.json").read_text())
    assert rec["passed"] is False and rec["relative_differences"]["ceiling"]["a-c"] == 0.5
    assert rec["relative_differences"]["ceiling"]["a-b"] == 0.0
    assert rec["seconds"]["f16_rows"] == [0.5, 0.5] and rec["seconds"]["f16_prep"] == 0.25
    assert rec["seconds"]["figb_estimate"] == 0.75
    assert [f["kind"] for f in flags_of(ns)] == ["first_check_failed"]
    code, out = run5("start", RUN1, "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "unresolved consult flags" in out
    (flag,) = R5.flags(ns.t5)
    assert run5("resolve", flag[0].name, "--note", "made-up talk")[0] == 0
    code, out = run5("start", RUN1, "--units-now", "297")
    assert code == R5.EXIT_REFUSED and "the first GPU check has not passed" in out
    assert not R5.processes_root(ns.t5).exists()


def test_4_an_excluded_checkpoint_of_run_1_stops_the_first_check(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    fake_first(monkeypatch, ns)
    rid = run1(ns)["run_id"]
    ckpt_row(ns, rid, step=9999, file="ckpt/step0009999.pt")
    code, out = run5("first-check", "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "excluded" in out
    (flag,) = flags_of(ns)
    assert flag["kind"] == "checkpoint_excluded" and flag["run_id"] == rid
    assert flag["excluded"] == [dict(step=9999, file="ckpt/step0009999.pt", reason="the file is not there")]
    assert R5.first_checks(ns.t5) == []
    assert items(ns)[-1]["refused"] == "9"


def test_4_a_child_exception_is_first_check_failed_without_a_retry(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    fake_first(monkeypatch, ns)
    est_mode(monkeypatch, fail=dict(at=1, times=9))
    code, out = run5("first-check", "--units-now", "299")
    assert code == 1
    (folder,) = [f for f, _ in R5.first_checks(ns.t5)]
    rec = json.loads((folder / "record.json").read_text())
    assert rec["failure"] == "f16" and set(rec["children"]) == {"f16"}
    (flag,) = flags_of(ns)
    assert flag["kind"] == "first_check_failed" and "RuntimeError" in flag["reason"]
    markers = list((tmp_path / "markers").glob("fail_*"))
    assert len(markers) == 1 and markers[0].read_text() == "1"  # one try only
    assert "a made-up failure" not in out


def test_4_a_checkpoint_sha256_mismatch_is_checkpoint_sha_mismatch(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    fake_first(monkeypatch, ns)
    est_mode(monkeypatch, sha_mismatch=1)
    assert run5("first-check", "--units-now", "299")[0] == 1
    (flag,) = flags_of(ns)
    assert flag["kind"] == "checkpoint_sha_mismatch" and flag["run_id"] == run1(ns)["run_id"]
    assert flag["step"] == steps_of(ns, flag["run_id"])[0]


def test_4_a_first_check_folder_without_its_record_does_not_block_the_next(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    fake_first(monkeypatch, ns)
    (R5.first_root(ns.t5) / "20261226T000000Z").mkdir(parents=True)
    code, out = run5("first-check", "--units-now", "299")
    assert code == 0, out
    names = [f.name for f, _ in R5.first_checks(ns.t5)]
    assert len(names) == 2 and names[0] == "20261226T000000Z" and R5.first_check_passed(ns.t5)


# ----------------------------------------------------------------------------- 5. start's checks

def test_5_start_waits_for_figure_a_and_the_first_check(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, figa=False, first=False)
    code, out = run5("start", RUN1, "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "Figure A's analysis is not there yet" in out
    assert items(ns)[-1]["refused"] == "4"
    put_figa(ns)
    code, out = run5("start", RUN1, "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "the first GPU check has not passed" in out
    assert not R5.processes_root(ns.t5).exists()


def test_5_runs_out_of_order_and_sessions_of_the_other_kind_are_refused(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    code, out = run5("start", "l3_b65536_s2", "--units-now", "299")  # required run (2) before (1)
    assert code == R5.EXIT_REFUSED and "next does not start l3_b65536_s2" in out
    assert items(ns)[-1]["refused"] == "5"
    app = appendix(ns)[0]
    code, out = run5("start", app["run_id"], "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "is an appendix run" in out
    sess = R5.current_session(ns.t5)
    sess["appendix"] = True  # an appendix session (its opening is tested in part15b_env)
    TC.save_session(ns.t5, sess)
    code, out = run5("start", RUN1, "--units-now", "297")
    assert code == R5.EXIT_REFUSED and "is a required run: an appendix session runs only the appendix runs" in out
    code, out = run5("start", "l9_b1_s1", "--units-now", "296")
    assert code == R5.EXIT_REFUSED and "not one of todo5's runs" in out
    assert not R5.processes_root(ns.t5).exists()


def test_5_drives_usage_at_the_limit_or_unreadable_refuses_start(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    ns.usage = 350 * 10**9
    code, out = run5("start", RUN1, "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "is 350000000000 bytes or more" in out and items(ns)[-1]["refused"] == "8"
    ns.usage, ns.quota_error = 2000, "made-up"
    code, out = run5("start", RUN1, "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "could not be read" in out and items(ns)[-1]["refused"] == "8"
    assert not R5.processes_root(ns.t5).exists()


def test_5_drives_usage_at_the_limit_or_unreadable_refuses_the_first_check(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path, first=False)
    ns.usage = 350 * 10**9
    code, out = run5("first-check", "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "is 350000000000 bytes or more" in out and items(ns)[-1]["refused"] == "8"
    ns.usage, ns.quota_error = 2000, "made-up"
    code, out = run5("first-check", "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "could not be read" in out and items(ns)[-1]["refused"] == "8"
    assert not R5.first_root(ns.t5).exists() or not any(R5.first_root(ns.t5).iterdir())


@SLOW
def test_5_a_running_supervisor_record_on_drive_refuses_until_classify(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    rid = run1(ns)["run_id"]
    stale_process(ns, "20261225T000000Z", rid=rid)
    code, out = run5("start", RUN1, "--units-now", "299")
    assert code == R5.EXIT_REFUSED and "supervisor records still running: ['20261225T000000Z']" in out
    code, out = run5("classify", "--process", "20261225T000000Z")
    assert code == 0 and "interrupted" in out
    sup = wait_ended(started(ns, units="298"))
    assert sup["status"] == "complete"


@SLOW
def test_5_an_excluded_checkpoint_of_a_required_run_needs_a_resolved_flag_with_the_same_list(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    rid = run1(ns)["run_id"]
    ckpt_row(ns, rid, step=9999, file="ckpt/step0009999.pt")
    code, out = run5("start", RUN1, "--units-now", "299")
    assert code == R5.EXIT_REFUSED and items(ns)[-1]["refused"] == "9"
    (f1,) = R5.flags(ns.t5)
    assert run5("resolve", f1[0].name, "--note", "made-up: go on without step 9999")[0] == 0
    ckpt_row(ns, rid, step=9998, file="ckpt/step0009998.pt")  # a different list now
    code, out = run5("start", RUN1, "--units-now", "298")
    assert code == R5.EXIT_REFUSED
    f2 = [p for p, f in R5.unresolved(ns.t5)]
    assert len(f2) == 1 and len(R5.flags(ns.t5)) == 2
    assert run5("resolve", f2[0].name, "--note", "made-up: both")[0] == 0
    pid = started(ns, units="297")
    spec = json.loads((R5.local_pdir(pid) / "process.json").read_text())
    assert spec["excluded_accepted_flag"] == f2[0].name
    assert wait_ended(pid)["status"] == "complete"
    c4 = E5.criterion4(R5.State(ns.root, ns.t5), ns.t5)
    assert c4["passed"] is False and RUN1 in c4["runs_not_met"] and len(c4["flags"]) == 2
    assert [x["step"] for x in c4["runs"][RUN1]["excluded_other"]] == [9999, 9998]
    assert c4["runs"][RUN1]["not_done"] == []  # met by its estimates, not by the excluded checkpoints


@SLOW
def test_5_only_pre_resume_checkpoints_excluded_does_not_refuse(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    rid = run1(ns)["run_id"]
    ckpt_row(ns, rid, step=9997, file="ckpt/pre_resume1/step0009997.pt")
    pid = started(ns)
    assert wait_ended(pid)["status"] == "complete" and flags_of(ns) == []
    assert E5.criterion4(R5.State(ns.root, ns.t5), ns.t5)["runs"][RUN1]["excluded_pre_resume"] == 1


def open_appendix_session(ns, units="290"):
    """All required runs done and an appendix session of this runtime (the mean from one made-up process record)."""
    finish(ns, required(ns))
    write_json(R5.processes_root(ns.t5) / "20261225T000000Z" / "process_record_a1.json",
               dict(rows=[dict(status="estimated", seconds=2.0)]))
    quiet(R5.session_end, ns.t5, "295")
    code, out = run5("session", "begin", "--units", units, "--read-at", READ_AT, "--appendix")
    assert code == 0, out
    ns.session = R5.current_session(ns.t5)


@SLOW
def test_5_an_appendix_runs_excluded_checkpoints_are_recorded_and_it_goes_on(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    open_appendix_session(ns)
    app = appendix(ns)[0]
    ckpt_row(ns, app["run_id"], step=9999, file="ckpt/step0009999.pt")
    pid = started(ns, run=app["run_id"], units="289")
    exc = json.loads((R5.processes_root(ns.t5) / pid / "excluded.json").read_text())
    assert exc["run_id"] == app["run_id"] and [x["step"] for x in exc["excluded"]] == [9999]
    it = [i for i in items(ns) if i.get("process_id") == pid and "excluded" in i]
    assert len(it) == 1
    sup = wait_ended(pid)
    assert sup["status"] == "complete" and sup["kind"] == "appendix" and flags_of(ns) == []
    est = [r for r in R5.current_session(ns.t5)["readings"] if r["kind"] == "estimate_start"]
    assert est[-1]["row"] == "appendix"


def test_5_an_a100_setup_with_another_torch_does_not_pass(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    ns.probe["torch"] = "2.13.0+cu130"
    code, out = run5("setup")
    assert code == 1 and "不合格" in out and "2.13.0+cu130" in out
    assert R5.setup_records(ns.t5)[-1]["status"] == "failed" and R5.this_setup(ns.t5, "a100") is None
    time.sleep(1.05)
    ns.probe["torch"] = TC.EXPECT_TORCH
    code, out = run5("setup")
    assert code == 0 and "合格" in out, out
    rec = R5.this_setup(ns.t5, "a100")
    assert rec["probe_seqs_sha256"] == C.sha256_file(TC.data_root() / "probe_seqs.json")
    assert rec["cost_table_sha256"] and rec["production_summary"]["all_passed"] is True
    assert rec["boot_id"] == "boot-1" and rec["runtime_id"] == C.runtime_id() and rec["versions"]["numpy"]


# ----------------------------------------------------------------------------- 6. the supervisor

@SLOW
def test_6_a_first_exception_is_retried_once_with_the_same_plan_and_done_points_stay(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, fail=dict(at=3, times=1))
    pid = started(ns)
    sup = wait_ended(pid)
    assert sup["status"] == "complete" and [c["outcome"] for c in sup["children"]] == ["exception", "complete"]
    a1, a2 = sup["children"]
    assert a1["retry_next"] is True and a2["retry"] is True and a2["record"] == "process_record_a2.json"
    assert sup["boot_id"] == "boot-1" and sup["runtime_id"] == C.runtime_id()
    assert R5.process_dirs(ns.t5) == [R5.processes_root(ns.t5) / pid]
    rec2 = json.loads((R5.processes_root(ns.t5) / pid / "process_record_a2.json").read_text())
    assert [r["status"] for r in rec2["rows"][:2]] == ["skipped_done", "skipped_done"]
    for r in rec2["rows"][:2]:
        prefix = Path(r["prefix"])
        shas = json.loads(prefix.with_name(prefix.name + ".sha256.json").read_text())
        for name, sha in shas.items():
            f = prefix.parent / name
            assert C.sha256_file(f) == sha and f.stat().st_mtime < a2["started_epoch"]
    est = [r for r in R5.current_session(ns.t5)["readings"] if r["kind"] == "estimate_start"]
    assert len(est) == 1 and est[0]["process_id"] == pid  # the retry is not a new start
    assert len([p for p in R5.cost_root(ns.t5).glob("*.json")]) == 1


@SLOW
def test_6_a_second_exception_is_estimate_failed_twice(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, fail=dict(at=2, times=2))
    sup = wait_ended(started(ns))
    assert sup["status"] == "consult" and len(sup["children"]) == 2
    (flag,) = flags_of(ns)
    assert flag["kind"] == "estimate_failed_twice" and flag["step"] == steps_of(ns, flag["run_id"])[1]
    assert sup["flags"] == [p.name for p, _ in R5.flags(ns.t5)]


@SLOW
def test_6_a_child_killed_by_a_signal_counts_as_an_exception(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, kill=dict(at=2, times=1))
    sup = wait_ended(started(ns))
    a1, a2 = sup["children"]
    assert a1["signal"] == "SIGKILL" and a1["outcome"] == "exception" and a2["retry"] is True
    assert sup["status"] == "complete"


@SLOW
def test_6_a_point_that_failed_in_an_interrupted_process_is_not_retried(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    rid = run1(ns)["run_id"]
    first = steps_of(ns, rid)[0]
    stale_process(ns, "20261225T000000Z", rid=rid, failed_step=first)
    assert run5("classify", "--process", "20261225T000000Z")[1].strip().endswith("interrupted")
    est_mode(monkeypatch, fail=dict(at=1, times=1))
    sup = wait_ended(started(ns))
    assert sup["status"] == "consult" and len(sup["children"]) == 1
    assert sup["children"][0]["failed_point"] == dict(run_id=rid, step=first)
    assert [f["kind"] for f in flags_of(ns)] == ["estimate_failed_twice"]


@SLOW
def test_6_a_checkpoint_sha256_mismatch_is_not_retried(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, sha_mismatch=2)
    sup = wait_ended(started(ns))
    assert sup["status"] == "consult" and len(sup["children"]) == 1 and sup["children"][0]["outcome"] == "sha_mismatch"
    (flag,) = flags_of(ns)
    assert flag["kind"] == "checkpoint_sha_mismatch" and flag["step"] == steps_of(ns, flag["run_id"])[1]


@SLOW
def test_6_stop_closes_stopped_by_user_without_a_retry(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, sleep=0.5)
    pid = started(ns)
    code, out = run5("stop", "--process", pid)
    assert code == 0 and "stop requested" in out
    sup = wait_ended(pid)
    assert sup["status"] == "stopped_by_user" and len(sup["children"]) == 1
    assert len(sup["stop_requests_accepted"]) == 1 and flags_of(ns) == []
    assert run5("finish-check")[1].strip().splitlines()[-1] == "OK"


@SLOW
def test_6_a_stale_record_of_another_runtime_is_interrupted_and_the_next_start_goes_on(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    rid = run1(ns)["run_id"]
    steps = steps_of(ns, rid)
    write_estimates(ns.world, R5.estimates_root(ns.t5), [run1(ns)], missing=[(rid, s) for s in steps[2:]])
    stale_process(ns, "20261225T000000Z", rid=rid, done_steps=steps[:2])
    code, out = run5("classify", "--process", "20261225T000000Z")
    assert code == 0 and out.strip().endswith("interrupted")
    old = json.loads((R5.processes_root(ns.t5) / "20261225T000000Z" / "supervisor.json").read_text())
    assert old["status"] == "interrupted" and old["classified_by_runtime_id"] == C.runtime_id()
    est_mode(monkeypatch, fail=dict(at=3, times=1))  # the new process still has its one retry
    sup = wait_ended(started(ns))
    assert sup["status"] == "complete" and len(sup["children"]) == 2
    rec = json.loads((R5.processes_root(ns.t5) / sup["process_id"] / "process_record_a1.json").read_text())
    assert [r["status"] for r in rec["rows"][:2]] == ["skipped_done", "skipped_done"]


@SLOW
def test_6_killing_the_supervisor_in_its_runtime_is_tool_error_and_supervisor_lost(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, sleep=0.5)
    pid = started(ns)
    st = json.loads((R5.local_pdir(pid) / "started.json").read_text())
    os.kill(st["supervisor_pid"], signal.SIGKILL)
    os.waitpid(st["supervisor_pid"], 0)
    try:
        os.killpg(st["child_pid"], signal.SIGKILL)
    except ProcessLookupError:
        pass
    t0 = time.time()
    while C.pid_alive(st["child_pid"]) and time.time() - t0 < 30:
        time.sleep(0.1)
    drive_sup = json.loads((R5.processes_root(ns.t5) / pid / "supervisor.json").read_text())
    assert drive_sup["status"] == "running"
    code, out = run5("finish-check")
    assert code == 1 and "still running" in out
    code, out = run5("classify", "--process", pid)
    assert code == 0 and out.strip().endswith("tool_error"), out
    assert [f["kind"] for f in flags_of(ns)] == ["supervisor_lost"]
    local = json.loads((R5.local_pdir(pid) / "supervisor.json").read_text())
    assert local["status"] == "tool_error" and local["flags"]


# ----------------------------------------------------------------------------- 12. resolve

def test_12_resolve_needs_a_note_and_only_adds_resolved_at_and_the_note(monkeypatch, tmp_path):
    ns = env5(monkeypatch, tmp_path)
    name = quiet(R5.write_flag, ns.t5, "figa_failed", "made-up reason")
    path = R5.consult_root(ns.t5) / name
    before = json.loads(path.read_text())
    code, out = run5("resolve", name, "--note", "   ")
    assert code == R5.EXIT_REFUSED and json.loads(path.read_text()) == before
    code, out = run5("resolve", name, "--note", "made-up words of the talk")
    assert code == 0
    after = json.loads(path.read_text())
    assert {k: v for k, v in after.items() if k not in ("resolved_at", "note")} == before
    assert after["note"] == "made-up words of the talk" and after["resolved_at"]
    assert run5("resolve", name, "--note", "again")[0] == 1
    assert sorted(p.name for p in R5.consult_root(ns.t5).iterdir()) == [name]


@SLOW
def test_12_a_resolved_flag_no_longer_blocks_start(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    name = quiet(R5.write_flag, ns.t5, "figb_failed", "made-up reason")
    code, out = run5("start", RUN1, "--units-now", "299")
    assert code == R5.EXIT_REFUSED and name in out
    assert run5("resolve", name, "--note", "made-up")[0] == 0
    assert wait_ended(started(ns, units="298"))["status"] == "complete"


@SLOW
def test_12_a_resolved_sha_mismatch_still_stops_next_and_start_at_its_run(monkeypatch, tmp_path):
    ns = a100_env(monkeypatch, tmp_path)
    est_mode(monkeypatch, sha_mismatch=1)
    wait_ended(started(ns))
    (flag,) = R5.flags(ns.t5)
    code, out = run5("resolve", flag[0].name, "--note", "made-up")
    assert code == 0 and "stays stopped" in out
    monkeypatch.delenv("EXP07_TEST_EST_MODE")
    code, out = run5("start", RUN1, "--units-now", "298")
    assert code == R5.EXIT_REFUSED and "checkpoint_sha_mismatch flag" in out
    code, out = run5("next")
    assert code == 0 and "保存点のSHA-256の食い違いの印がある" in out
