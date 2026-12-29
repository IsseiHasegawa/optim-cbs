"""exp07 part 19c (commit 46), secs. 2.2 to 2.5 and 2.7: a trial stopped at the cap with no record (S1), the training
process started while the supervisor has no other thread (S2), the GPU work time of a live pid by its command line (S3),
the W&B fields dropped when a ledger is opened again (S4) and the tool's own stops in the ledger for classify (N5). CPU
only, no GPU, no network, nothing uploaded; made-up values only.
"""
import contextlib
import io
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_exp07_part19b_env import (CK, PL, R6, U6, W19, C, env6, exp07_full_float32_module,  # noqa: E402,F401
                                    exp07_full_float32_test, exp07_process_state_module, exp07_process_state_test,
                                    flags_of, kill_tree, ledger, new_runtime, put_trial, quiet, run6, wait_ended)
from test_exp07_part19b_e2e import fake_wandb  # noqa: E402
from test_exp07_part19b_runs import RID1, S1, lose_runtime, ready, started  # noqa: E402

AN = PL.AN


def summary_of(ns):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), W19.small_sizes():
        return CK.summarize(ns.root, ns.t6)


def stopped_at_cap_with_no_record(mp, tmp_path):
    """The made-up training stopped at the cap before it wrote config.json: the run's Drive folder has the ledger only."""
    ns = ready(mp, tmp_path, mode=dict(pre_sleep=120))
    mp.setenv("EXP07_TEST_CAP_S", "3")
    pid = started()
    sup = wait_ended(pid)
    assert ledger(ns, RID1)["status"] == sup["status"] == "stopped_at_cap"
    run = R6.runs_root(ns.t6) / RID1
    assert sorted(p.name for p in run.iterdir()) == ["supervisor"]  # no config.json, val.jsonl, end.json
    return ns, pid


def the_cpu_runtime(mp, ns, boot="boot-2"):
    mp.setenv("EXP07_FAKE_GPU", "")
    ns.gpu = ""
    new_runtime(mp, ns, boot)
    assert run6("setup", "--cpu")[0] == 0


# ============================================================================= 2.2 (S1)

def test_19c_2_a_a_capped_trial_with_no_record_is_counted_with_nothing_measured(monkeypatch, tmp_path):
    ns, pid = stopped_at_cap_with_no_record(monkeypatch, tmp_path)
    g = R6.gate_doc(R6.existing_gate(ns.t6))
    att = R6.attempts(ns.t6, g, "a100")
    t = att[S1][0]
    spec = C.read_json(R6.drive_pdir(ns.t6, pid) / "spec.json")
    assert t["status"] == "stopped_at_cap" and t["record_missing"] is True and t["val_rows"] == []
    assert t["stop_versions"] == spec["stop_versions"] and t["target_loss"] == spec["target_loss"]
    assert t["spec_json"] == str(R6.drive_pdir(ns.t6, pid) / "spec.json")
    assert PL.next_action(g, att)["action"] == "done"
    code, text = run6("next")
    assert code == 0 and "時間：上限に届いた（図Cのrunは終わり）" in text
    # the analysis: the summary keeps the row, with the spec's settings and nothing measured
    the_cpu_runtime(monkeypatch, ns)
    code, text = run6("analyze")
    assert code == 0, text
    doc = C.read_json(R6.newest_analysis(ns.t6) / "runs.json")
    assert doc["stopped_at_cap"] is True
    (row,) = doc["runs"]
    assert row["status"] == "stopped_at_cap" and row["record_missing"] is True
    assert (row["val_rows"], row["batches"], row["decisions"]) == ([], [], [])
    assert (row["train_time_s"], row["estimate_seconds_total"]) == (0.0, 0.0)
    assert row["config"] == {k: spec[k] for k in AN.CONFIG_KEYS} and row["selected_version"] is None
    # todo6_analysis takes it out of every judgement: seed 1 not reached, n' = 0, the arm not judged
    rs = AN.check_runs(doc)
    shape = AN.run_shape(rs["runs"], g["action"], g["n"], True)
    assert shape["n_prime"] == 0
    rec = AN.run_record(rs["runs"][("adapt", 1)], 3.4, None)
    assert rec["S"] is None and rec["version"] is None
    av = AN.arm_values("adapt", rs["runs"], shape, 0.01, 3.4, True)
    assert av["judged"] is False and "seed 1が届かない（版を選べない）" in av["reasons"]
    assert AN.adaptive_notes(list(rs["runs"].values()), set(), 128)["runs"][0]["n_decisions"] == 0
    assert AN.m3_run(rs["runs"][("adapt", 1)])["modelled_train_s"] == 0.0
    # the summary: counted, criterion 7 met, no recompute, judged normal from the argv and spec.json
    res = summary_of(ns)
    c = res["criteria"]
    assert c["7"]["passed"] is True
    assert c["3"]["record_missing"] == [S1] and S1 not in c["3"]["not_normal_mode"] and "error" not in c["3"]
    assert c["4"]["record_missing"] == [S1] and c["4"]["decisions_differ"] == {} and "error" not in c["4"]
    md = CK.markdown(res)
    assert f"記録なし {S1}" in md and f"記録なし {S1}（計算し直しはなし）" in md


def test_19c_2_b_an_unreadable_spec_json_stops(monkeypatch, tmp_path):
    ns, pid = stopped_at_cap_with_no_record(monkeypatch, tmp_path)
    (R6.drive_pdir(ns.t6, pid) / "spec.json").write_text("not json")
    g = R6.gate_doc(R6.existing_gate(ns.t6))
    with pytest.raises(R6.IN().StopAndAsk, match="spec.json cannot be read"):
        R6.attempts(ns.t6, g, "a100")
    res = summary_of(ns)
    assert res["criteria"]["3"]["passed"] is False  # unreadable: not met
    assert S1 in res["criteria"]["3"]["not_normal_mode"]


def test_19c_2_c_a_capped_trial_with_config_json_and_no_val_jsonl(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    monkeypatch.setenv("EXP07_TEST_CAP_S", "3")
    assert wait_ended(started())["status"] == "stopped_at_cap"
    run = R6.runs_root(ns.t6) / RID1
    for name in ("val.jsonl", "train_loss.jsonl", "decisions.jsonl", "end.json"):
        (run / name).unlink(missing_ok=True)
    g = R6.gate_doc(R6.existing_gate(ns.t6))
    att = R6.attempts(ns.t6, g, "a100")
    assert att[S1][0]["val_rows"] == [] and "record_missing" not in att[S1][0]
    assert PL.next_action(g, att)["action"] == "done"
    assert "時間：上限に届いた" in run6("next")[1]
    the_cpu_runtime(monkeypatch, ns)
    code, text = run6("analyze")
    assert code == 0, text
    (row,) = C.read_json(R6.newest_analysis(ns.t6) / "runs.json")["runs"]
    assert row["status"] == "stopped_at_cap" and row["val_rows"] == [] and "record_missing" not in row
    assert summary_of(ns)["criteria"]["7"]["passed"] is True


def test_19c_2_d_the_summary_row_of_a_missing_record_checks_its_spec(tmp_path):
    d = tmp_path / "data"
    data = types.SimpleNamespace(dir=d, json=d / "r.json", probe=d / "p.json", reserved_dir=d / "reserved")
    spec = W19.spec(data, arm="adapt", seed=2, attempt=1)
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    row = PL.summary_row(tmp_path / "run", "l3_adapt_s2", "stopped_at_cap", str(p))
    assert row["selected_version"] == spec["stop_versions"][0] and row["record_missing"] is True
    with pytest.raises(PL.StopAndAsk, match="not this run's"):
        PL.summary_row(tmp_path / "run", "l3_adapt_s3", "stopped_at_cap", str(p))
    with pytest.raises(PL.StopAndAsk, match="not one stopped at the cap"):
        PL.summary_row(tmp_path / "run", "l3_adapt_s2", "unreached", str(p))
    p.write_text(json.dumps(dict(spec, test=dict(lr_ref_constant=0.01))))
    with pytest.raises(PL.StopAndAsk, match="a test's"):
        PL.summary_row(tmp_path / "run", "l3_adapt_s2", "stopped_at_cap", str(p))
    p.write_text(json.dumps({k: v for k, v in spec.items() if k != "probe"}))
    with pytest.raises(PL.StopAndAsk, match="keys of config.json's spec"):
        PL.summary_row(tmp_path / "run", "l3_adapt_s2", "stopped_at_cap", str(p))


# ============================================================================= 2.3 (S2)

def test_19c_3_a_the_training_process_starts_with_one_thread(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="complete", stop_reason="token_cap"))
    sup = wait_ended(started())
    assert sup["status"] == "unreached" and sup["child"]["threads_at_start"] == 1
    led = ledger(ns, RID1)
    assert led["torchrun_pid"] is None and led["segments"][0]["child"]["pid"] == sup["child"]["pid"]


def test_19c_3_b_a_second_thread_refuses_to_start_the_child(monkeypatch, tmp_path):
    sv = object.__new__(R6.Supervisor)
    sv.pdir = tmp_path
    sv.child_command = lambda: [sys.executable, "-c", "pass"]
    popen = []
    monkeypatch.setattr(R6.subprocess, "Popen", lambda *a, **kw: popen.append(a))
    monkeypatch.setattr(R6.threading, "active_count", lambda: 2)
    with pytest.raises(C.ToolError, match="2 threads"):
        sv.start_child()
    assert popen == []


# ============================================================================= 2.4 (S3)

@pytest.mark.parametrize("alive, cmd, counted", [
    (False, "python todo6_train.py run", False),  # the pid is gone
    (True, "/usr/bin/some_other_program --flag", False),  # the pid was given to another program
    (True, "python -u /x/todo6_train.py run --spec s.json", True),
    (True, "python -u /x/todo6_estimate.py --spec s.json", True),
    (True, "python -u /x/todo6_gputest.py t2", True),
    (True, "python -u /x/whatever.py exp07-todo6-l3_adapt_s1_a100_a1", True),  # its run_id
    (True, "", True),  # the command line cannot be read: counted, never too little
])
def test_19c_4_a_counts_here(monkeypatch, alive, cmd, counted):
    monkeypatch.setattr(R6.C, "pid_alive", lambda pid: alive)
    monkeypatch.setattr(R6.C, "command_line", lambda pid: cmd)
    assert R6.counts_here(4242, RID1) is counted


def test_19c_4_b_gpu_time_leaves_out_a_live_pid_of_another_program(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    root = R6.processes_root(ns.t6)
    root.mkdir(parents=True, exist_ok=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 100))
        (root / "a.jsonl").write_text(json.dumps(dict(kind="process_start", process="p_other", at=at, role="estimate",
                                                      boot_id="boot-1", pid=other.pid, run_id=RID1)) + "\n")
        t = R6.gpu_time(ns.t6)
        assert t["running_here"] == [] and t["seconds"] == 0 and t["no_process_end"] == ["p_other"]
        monkeypatch.setattr(R6.C, "command_line", lambda pid: "")  # unreadable: counted until now
        t = R6.gpu_time(ns.t6)
        assert t["running_here"] == ["p_other"] and 98 <= t["seconds"] <= 115
    finally:
        other.kill()
        other.wait()


# ============================================================================= 2.5 (S4)

def test_19c_5_a_a_reopened_ledger_has_no_wandb_fields_and_goes_up_again(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    pid = started()
    rid = lose_runtime(monkeypatch, ns, pid, "boot-2")
    path = R6.runs_root(ns.t6) / rid / "supervisor" / "ledger.json"
    old = dict(wandb_status="ok", wandb_url="https://wandb.example/x", wandb_error=None, wandb_at="2026-12-28T00:00:00Z")
    led = C.read_json(path)
    C.write_checked(path, C.json_text(dict(led, **old)))
    monkeypatch.setenv("EXP07_TEST_TR_MODE", json.dumps(dict(end="complete", stop_reason="token_cap")))
    wait_ended(started())
    led = ledger(ns, rid)
    assert led["status"] == "unreached" and not set(R6.W_KEYS) & set(led)
    assert led["resumes"][0]["wandb_before_resume"] == old
    store = []
    fake_wandb(monkeypatch, store)
    monkeypatch.setattr(U6, "running", lambda t6: [])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        assert U6.main(["--only", "trial"]) == 0
    assert [r.kw["id"] for r in store] == [rid] and ledger(ns, rid)["wandb_status"] == "ok"


# ============================================================================= 2.7 (N5)

def running_ledger(ns, segments, tool_stops=None, cap=True):
    """A made-up trial whose ledger is still running, last seen from another runtime long ago."""
    rid = put_trial(ns, S1, 1, "running")
    path = R6.runs_root(ns.t6) / rid / "supervisor" / "ledger.json"
    led = C.read_json(path)
    led.update(segments=[dict(process_id=p) for p in segments], start_epoch=time.time() - 3600)
    if tool_stops is not None:
        led["tool_stops"] = tool_stops
    C.write_checked(path, C.json_text(led))
    if cap:
        d = R6.sub(ns.t6, "cap")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"cap_{C.compact()}.json").write_text(json.dumps(dict(made="up", test_mode=True)))
    return rid


def test_19c_7_a_a_supervisor_lost_while_stopping_at_the_cap(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120, ignore_int=True))
    monkeypatch.setenv("EXP07_TEST_CAP_S", "3")
    pid = started()
    path = R6.runs_root(ns.t6) / RID1 / "supervisor" / "ledger.json"
    t0 = time.time()
    while time.time() - t0 < 60:
        stopping = C.read_json(R6.local_pdir(pid) / "supervisor.json").get("stopping")
        if stopping is not None:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the supervisor did not stop at the cap")
    t1 = time.time()
    while time.time() - t1 < 5 and not C.read_json(path).get("tool_stops"):
        time.sleep(0.05)
    led = C.read_json(path)  # on Drive soon after the SIGINT, while the child still runs (it ignores SIGINT)
    assert led["status"] == "running" and led["tool_stops"] == [dict(kind="cap", at=stopping["sigint_at"],
                                                                      process_id=pid)]
    lose_at = C.read_json(R6.local_pdir(pid) / "supervisor.json")
    kill_tree(lose_at["supervisor_pid"])
    kill_tree(lose_at["child"]["pid"])
    time.sleep(0.5)
    new_runtime(monkeypatch, ns, "boot-2")
    assert quiet(R6.classify, ns.t6, S1, now=time.time() + 700) == ("stopped_at_cap", "stopped_at_cap")
    led = ledger(ns, RID1)
    assert led["status"] == "stopped_at_cap" and led["classify_evidence"]["tool_stop"]["kind"] == "cap"
    assert flags_of(ns) == []
    g = R6.gate_doc(R6.existing_gate(ns.t6))
    assert PL.next_action(g, R6.attempts(ns.t6, g, "a100"))["action"] == "done"
    assert run6("setup")[0] == 0
    assert "時間：上限に届いた（図Cのrunは終わり）" in run6("next")[1]


def test_19c_7_b_an_unreadable_time_while_stopping_is_ask_with_its_flag(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    running_ledger(ns, ["p1"], [dict(kind="time_unreadable", at=C.iso(), process_id="p1")], cap=False)
    assert quiet(R6.classify, ns.t6, S1) == ("time_unreadable", "ask")
    assert [f["kind"] for f in flags_of(ns)] == ["time_unreadable"]


def test_19c_7_c_the_cap_with_no_cap_record_is_ask(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    running_ledger(ns, ["p1"], [dict(kind="cap", at=C.iso(), process_id="p1")], cap=False)
    kind, status = quiet(R6.classify, ns.t6, S1)
    assert status == "ask" and [f["kind"] for f in flags_of(ns)] == ["supervisor_lost"]


@pytest.mark.parametrize("stops", [None, [], [dict(kind="cap", at="2026-12-28T00:00:00Z", process_id="p1")]])
def test_19c_7_d_no_stop_of_the_last_process_keeps_interrupted(monkeypatch, tmp_path, stops):
    ns = ready(monkeypatch, tmp_path)
    running_ledger(ns, ["p1", "p2"], stops)
    assert quiet(R6.classify, ns.t6, S1) == ("interrupted", "interrupted")
    assert flags_of(ns) == []
