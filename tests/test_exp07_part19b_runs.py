"""exp07 part 19b (commit 45, the request of 2026-12-27, sec. 8.1): tests 6 (start's checks), 7 (the supervisor), 8
(the cap), 9 (the resume), 10 (release), 11 (attempts) and 12 (the trash). CPU only, no GPU, no network, nothing
uploaded; made-up values only. The trials run the made-up training child (EXP07_TEST_FAKE_TODO6_TRAIN), except the
two slow tests that send SIGINT to part 19a's real small training.
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_exp07_part19b_env import (GB, PL, R6, SLOW, TC, W19, C, env6, exp07_full_float32_module,  # noqa: E402,F401
                                    exp07_full_float32_test, exp07_process_state_module, exp07_process_state_test,
                                    flags_of, gate_up, gpu_ready, items, kill_tree, ledger, new_runtime, pid_of,
                                    put_trial, quiet, run6, small_spec, wait_ended)

S1, S2 = "l3_adapt_s1", "l3_adapt_s2"
RID1 = "exp07-todo6-l3_adapt_s1_a100_a1"


def ready(mp, tmp_path, *, fake=True, mode=None, calls=None, token_cap=1300, **kw):
    """A GPU runtime with the gate (W&B ok), the setup and t1 to t4 passed; the small spec in place of run_spec."""
    ns = env6(mp, tmp_path, **kw)
    gate_up(ns)
    gpu_ready(ns)
    if fake:
        mp.setenv("EXP07_TEST_FAKE_TODO6_TRAIN", str(ns.fakes["train"]))
    if mode is not None:
        mp.setenv("EXP07_TEST_TR_MODE", json.dumps(mode))
    mp.setattr(PL, "run_spec", small_spec(ns, token_cap=token_cap, calls=calls))
    return ns


def started(name=S1):
    code, text = run6("start", name)
    assert code == 0, text
    return pid_of(text)


def reached_seed1(ns, *, blank=False):
    """A finished seed 1 that reached the made-up target (val rows below it), with its time-written slots and, with
    blank, the blank row of a complete run."""
    rid = put_trial(ns, S1, 1, "reached")
    folder = R6.runs_root(ns.t6) / rid
    rows = [dict(step=4, tokens=256, kinds=["grid"], versions={"raw": dict(loss=2.0), "ewa0.9:keep": dict(loss=2.1)}),
            dict(step=6, tokens=384, kinds=["grid"], versions={"raw": dict(loss=0.8), "ewa0.9:keep": dict(loss=1.5)}),
            dict(step=8, tokens=512, kinds=["grid"], versions={"raw": dict(loss=0.5), "ewa0.9:keep": dict(loss=0.4)}),
            dict(step=9, tokens=576, kinds=["grid", "extra"], versions={"raw": dict(loss=0.1)})]
    (folder / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "end.json").write_text(json.dumps(dict(status="complete", stop_reason="target_reached")))
    state = [dict(step=3, slot="a", trigger="minutes"), dict(step=6, slot="b", trigger="minutes")]
    if blank:
        state.append(dict(kind="blank", step=9, at=C.iso(), files=[dict(where="drive", file="resume/a", result="ok")]))
    (folder / "state_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in state))
    return rid


# ============================================================================= test 6: start's checks

def test_6_a_refusals_in_order_each_in_items(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    assert run6("setup")[0] == 0
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "gate"
    gate_up(ns)
    assert run6("setup")[0] == 0
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "4 tests"
    gpu_ready(ns)
    quiet(R6.write_flag, ns.t6, "trial_ask", "made up")
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "flags"
    assert run6("resolve", R6.flags(ns.t6)[-1][0].name, "--note", "talked")[0] == 0
    monkeypatch.setattr(PL, "run_spec", small_spec(ns))
    code, text = run6("start", S2)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "5" and "next is start l3_adapt_s1" in text
    cap = R6.sub(ns.t6, "cap")
    cap.mkdir(parents=True)
    (cap / "cap_20261227T000000Z.json").write_text("{}")
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "6" and "時間：上限に届いた" in text
    assert "seconds" in [i for i in items(ns) if "time" in i][-1]["time"]
    (cap / "cap_20261227T000000Z.json").unlink()
    trash = R6.sub(ns.t6, "trash")
    trash.mkdir(parents=True)
    (trash / "trash_20261227T000000Z.json").write_text(json.dumps(dict(found=1)))
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "7" and "止める条件 5" in text
    (trash / "trash_20261227T000000Z.json").unlink()
    ns.usage = 400 * GB
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "8"
    ns.usage = 2000
    monkeypatch.setattr(R6, "free_disk_bytes", lambda: 0)
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "9" and "DISK_MIN_BYTES" in text
    assert not R6.runs_root(ns.t6).exists()


def test_6_b_a_running_ledger_refuses_until_classify(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    put_trial(ns, S1, 1, "running")
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and "classify" in text
    led = ledger(ns, RID1)
    led.update(runtime_id="rt-gone", boot_id="boot-gone", heartbeats=[dict(at=C.iso(), epoch=time.time() - 700)],
               start_epoch=time.time() - 700)
    TC.drive_write(TC.ledger_path(R6.runs_root(ns.t6), RID1), C.json_text(led))
    code, text = run6("classify", "--run", S1)
    assert code == 0 and "classified interrupted" in text
    assert ledger(ns, RID1)["status"] == "interrupted"
    code, text = run6("next")
    assert "試行 1 の再開" in text


def test_6_c_the_spec_is_run_specs_and_its_inputs_are_recorded(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    gate_up(ns)
    gpu_ready(ns)
    got = {}

    def launch(root, t6, sess, pid, spec, inputs, setup_rec, dec, t, trash, select):
        got.update(pid=pid, spec=spec, inputs=inputs, select=select, setup=setup_rec)
        return 0
    monkeypatch.setattr(R6, "launch", launch)
    assert run6("start", S1)[0] == 0
    gate = R6.existing_gate(ns.t6)
    rec = got["setup"]
    want = PL.run_spec(gate / "out", R6.IN().read_inputs(ns.root), PL.fixed_values(ns.root), arm="adapt", seed=1,
                       attempt=1, gpu_kind="a100", selected_version=None, data_dir=rec["data_dir"],
                       reserved_files=rec["reserved_files"], probe=dict(probe_seqs=rec["probe_seqs"],
                                                                         reserved_dir=rec["reserved_dir"],
                                                                         reserved_json=rec["reserved_json"]))
    assert got["spec"] == want and got["select"] is None
    pdir = R6.local_pdir(got["pid"])
    assert C.read_json(pdir / "spec.json") == want
    assert C.read_json(R6.drive_pdir(ns.t6, got["pid"]) / "spec.json") == want
    inputs = C.read_json(pdir / "inputs.json")
    assert inputs["gate_json"]["sha256"] == C.sha256_file(gate / "out" / "gate.json")
    assert inputs["read_inputs"] == R6.IN().read_inputs(ns.root)["inputs"]
    assert set(inputs["fixed_values"]) == set(PL.FIXED_FILES)


# ============================================================================= test 7: the supervisor

def test_7_a_a_rule_end_closes_the_trial_with_the_records(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="complete", stop_reason="target_reached"))
    pid = started()
    sup = wait_ended(pid)
    led = ledger(ns, RID1)
    assert sup["status"] == led["status"] == "reached" and led["closing"]["kind"] == "end_json"
    args = sup["child"]["args"]
    for bad in ("--deterministic", "--no-compile", "--state-at-steps", "--die-at", "--resume-from-slots"):
        assert bad not in args
    assert args[args.index("--state-every-minutes") + 1] == "30"
    assert args[0] == "run" and args[args.index("--mirror-dir") + 1] == str(R6.runs_root(ns.t6))
    assert sup["child"]["exit_code"] == 0 and sup["child"]["end_status"] == "complete"
    assert sup["training_process"].endswith(f"_train_{sup['child']['pid']}")
    assert sup["boot_id"] == "boot-1" and sup["runtime_id"] == C.runtime_id() and sup["commit"] == TC.commit()
    assert sup["heartbeats"] and led["heartbeats"] and led["segments"][0]["process_id"] == pid
    copy = R6.runs_root(ns.t6) / RID1 / "supervisor" / f"mirror_log_{pid}.jsonl"
    assert copy.is_file() and copy.read_bytes() == (R6.local_runs_root() / RID1 / "mirror_log.jsonl").read_bytes()
    assert C.read_json(R6.drive_pdir(ns.t6, pid) / "supervisor.json")["status"] == "reached"
    assert f"start {RID1}" in [r.get("item") for r in R6.current_session(ns.t6)["readings"]]
    assert flags_of(ns) == []
    assert quiet(R6.finish_check, ns.t6) == 0


def test_7_b_outcomes():
    sup = R6.Supervisor.__new__(R6.Supervisor)
    sup.spec = dict(resume=False)
    sup.stop_kind = None
    ends = {("complete", "target_reached"): "reached", ("complete", "token_cap"): "unreached",
            ("nonfinite", None): "diverged", ("estimate_failed", None): "estimate_failed"}
    for (st, why), status in ends.items():
        assert sup.outcome(0, dict(status=st, stop_reason=why))[0] == status
    for code, end in ((6, dict(status="tool_error")), (1, dict(status="exception")), (4, dict(status="oom")),
                      (3, dict(status="data_exhausted")), (130, dict(status="stopped_by_user")), (1, None),
                      (1, dict(status="complete", stop_reason="token_cap"))):
        status, note, closing, flag = sup.outcome(code, end)
        assert status == "ask" and flag[0] == "trial_ask", (code, end)
    sup.stop_kind = "cap"
    assert sup.outcome(130, dict(status="stopped_by_user"))[0] == "stopped_at_cap"
    assert sup.outcome(0, dict(status="complete", stop_reason="token_cap"))[0] == "unreached"  # a rule end kept
    sup.stop_kind = "user"
    assert sup.outcome(130, dict(status="stopped_by_user"))[0:2] == ("ask", "stopped_by_user")
    sup.stop_kind = "time_unreadable"
    assert sup.outcome(130, None)[3][0] == "time_unreadable"
    sup.stop_kind, sup.spec = None, dict(resume=True)
    assert sup.outcome(8, None)[3][0] == "resume_mismatch" and sup.outcome(7, None)[3][0] == "trial_ask"


def test_7_c_a_tool_error_is_ask_with_no_retry(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="tool_error", stop_reason=None, exit=6))
    sup = wait_ended(started())
    assert sup["status"] == "ask" and sup["child"]["end_status"] == "tool_error"
    assert [f["kind"] for f in flags_of(ns)] == ["trial_ask"] and flags_of(ns)[0]["name"] == S1
    assert len(list(R6.processes_root(ns.t6).glob("*_train_*.jsonl"))) == 1  # one child: no retry
    code, text = run6("next")
    assert f"相談：{S1} 試行 1" in text


def test_7_d_stop_ends_the_trial_as_ask(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    pid = started()
    code, text = run6("stop", "--run", S1)
    assert code == 0 and "stopped_by_user" in text
    sup = wait_ended(pid)
    led = ledger(ns, RID1)
    assert led["status"] == "ask" and led["status_note"] == "stopped_by_user" and led["closing"]["kind"] == "stop"
    assert len(led["stop_requests_accepted"]) == 1
    end = C.read_json(R6.local_runs_root() / RID1 / "end.json")
    assert end["status"] == "stopped_by_user"  # the child took SIGINT as KeyboardInterrupt
    rows = [json.loads(x) for p in R6.processes_root(ns.t6).glob("*_train_*.jsonl") for x in p.read_text().splitlines()]
    assert rows[-1]["kind"] == "process_end" and rows[-1]["exit_code"] == 130
    assert sup["stopping"]["term"] is None  # SIGINT was enough
    assert flags_of(ns, "trial_ask")[0]["end_kind"] == "stopped_by_user"


def test_7_e_an_unreadable_time_stops_after_three_tries(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    pid = started()
    (R6.processes_root(ns.t6) / "zz_bad.jsonl").write_text("not json\n")
    sup = wait_ended(pid)
    assert sup["status"] == "ask" and sup["closing"]["kind"] == "time_unreadable"
    assert [c.get("error") for c in sup["time_checks"]][-3:] == ["StopAndAsk"] * 3
    assert [f["kind"] for f in flags_of(ns)] == ["time_unreadable"]


@SLOW
def test_7_f_the_real_training_takes_stop_as_keyboardinterrupt(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, fake=False, token_cap=100_000)
    pid = started()
    loss = R6.local_runs_root() / RID1 / "train_loss.jsonl"
    t0 = time.time()
    while not (loss.is_file() and loss.read_text().strip()) and time.time() - t0 < 300:
        time.sleep(0.2)  # the training is under way
    plog = next(R6.processes_root(ns.t6).glob("*_train_*.jsonl"))
    assert run6("stop", "--run", S1)[0] == 0
    sup = wait_ended(pid)
    assert ledger(ns, RID1)["status"] == "ask"
    assert C.read_json(R6.local_runs_root() / RID1 / "end.json")["status"] == "stopped_by_user"
    rows = [json.loads(x) for x in plog.read_text().splitlines()]
    assert rows[0]["kind"] == "process_start" and rows[0]["gpu_name"] == "NVIDIA A100-SXM4-40GB"
    assert rows[-1]["kind"] == "process_end" and rows[-1]["ended_by"] == "stopped_by_user"
    assert sup["stopping"]["term"] is None


# ============================================================================= test 8: the cap

def test_8_a_the_time_counts_running_processes_until_now_and_top_level_logs_only(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path)
    root = R6.processes_root(ns.t6)
    (root / "sub").mkdir(parents=True)
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 100))
    t_end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 40))
    (root / "a.jsonl").write_text(json.dumps(dict(kind="process_start", process="p_here", at=t_start, role="train",
                                                  boot_id="boot-1", pid=os.getpid(), run_id="x")) + "\n")
    (root / "b.jsonl").write_text(json.dumps(dict(kind="process_start", process="p_gone", at=t_start,
                                                  role="estimate", boot_id="boot-other", pid=os.getpid())) + "\n" +
                                  json.dumps(dict(kind="alive", process="p_gone", at=t_end)) + "\n")
    (root / "sub" / "c.jsonl").write_text(json.dumps(dict(kind="process_start", process="p_sub", at="2026-01-01T00:00:00Z",
                                                          role="train")) + "\n")
    t = R6.gpu_time(ns.t6)
    assert t["running_here"] == ["p_here"] and 98 <= t["seconds"] <= 115
    assert set(t["no_process_end"]) == {"p_here", "p_gone"}
    assert (root / "a.jsonl").read_text().count("\n") == 1  # the logs on Drive are not changed


def test_8_b_start_at_the_cap_refuses_and_next_says_so(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    monkeypatch.setenv("EXP07_TEST_CAP_S", "50")
    (R6.processes_root(ns.t6) / "old_train.jsonl").write_text(
        json.dumps(dict(kind="process_start", process="p", at="2026-12-27T10:00:00Z", role="train")) + "\n" +
        json.dumps(dict(kind="process_end", process="p", at="2026-12-27T10:01:00Z")) + "\n")
    code, text = run6("next")  # next writes the cap record
    assert "時間：上限に届いた（図Cのrunは終わり）" in text and "start" not in text and "60" not in text
    caps = R6.cap_files(ns.t6)
    assert len(caps) == 1 and C.read_json(caps[0])["seconds"] == 60 and C.read_json(caps[0])["written_by"] == "next"
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and "時間：上限に届いた" in text and items(ns)[-1]["refused"] == "6"
    assert "60" not in text and len(R6.cap_files(ns.t6)) == 1  # written once


def test_8_b2_an_interrupted_trial_is_not_resumed_after_the_cap(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    put_trial(ns, S1, 1, "interrupted")
    assert "試行 1 の再開" in run6("next")[1]
    monkeypatch.setenv("EXP07_TEST_CAP_S", "50")
    (R6.processes_root(ns.t6) / "old_train.jsonl").write_text(
        json.dumps(dict(kind="process_start", process="p", at="2026-12-27T10:00:00Z", role="train")) + "\n" +
        json.dumps(dict(kind="process_end", process="p", at="2026-12-27T10:01:00Z")) + "\n")
    code, text = run6("next")
    assert "上限" in text and "再開" not in text
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED and ledger(ns, RID1)["status"] == "interrupted"


def test_8_c_the_supervisor_stops_at_the_cap(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    monkeypatch.setenv("EXP07_TEST_CAP_S", "3")
    pid = started()
    sup = wait_ended(pid)
    led = ledger(ns, RID1)
    assert led["status"] == sup["status"] == "stopped_at_cap" and led["closing"]["kind"] == "cap"
    cap = C.read_json(R6.cap_files(ns.t6)[0])
    assert cap["written_by"] == f"supervisor {pid}" and cap["trials_running"] == [RID1]
    assert C.read_json(R6.local_runs_root() / RID1 / "end.json")["status"] == "stopped_by_user"
    assert flags_of(ns) == []
    code, text = run6("next")
    assert "時間：上限に届いた（図Cのrunは終わり）" in text
    code, text = run6("start", S1)
    assert code == R6.EXIT_REFUSED


@SLOW
def test_8_d_the_real_training_stopped_at_the_cap(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, fake=False, token_cap=100_000)
    monkeypatch.setenv("EXP07_TEST_CAP_S", "12")
    sup = wait_ended(started())
    assert ledger(ns, RID1)["status"] == sup["status"] == "stopped_at_cap"
    assert C.read_json(R6.local_runs_root() / RID1 / "end.json")["status"] == "stopped_by_user"
    plog = next(R6.processes_root(ns.t6).glob("*_train_*.jsonl"))
    assert json.loads(plog.read_text().splitlines()[-1])["kind"] == "process_end"
    assert "時間：上限に届いた（図Cのrunは終わり）" in run6("next")[1]
    # the analysis on the CPU: its summary takes stopped_at_cap and the GPU names from the records
    monkeypatch.setenv("EXP07_FAKE_GPU", "")
    ns.gpu = ""
    new_runtime(monkeypatch, ns, "boot-2")
    caps = len(R6.cap_files(ns.t6))
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("analyze")
    assert code == 0, text
    doc = C.read_json(R6.newest_analysis(ns.t6) / "runs.json")
    assert doc["stopped_at_cap"] is True and doc["gpu_names"] == ["NVIDIA A100-SXM4-40GB"]
    assert [r["status"] for r in doc["runs"]] == ["stopped_at_cap"]
    assert len(R6.cap_files(ns.t6)) == caps == 1  # the supervisor's: one cap record


def test_8_e_analyze_writes_the_cap_record(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="complete", stop_reason="token_cap", sleep=2.5))
    wait_ended(started())
    assert R6.cap_files(ns.t6) == []
    monkeypatch.setenv("EXP07_TEST_CAP_S", "1")
    assert run6("setup", "--cpu")[0] == 0
    code, text = run6("analyze")
    assert code == 0 and "時間：上限に届いた" in text and "seconds" not in text
    caps = R6.cap_files(ns.t6)
    assert len(caps) == 1 and C.read_json(caps[0])["written_by"] == "analyze"
    doc = C.read_json(R6.newest_analysis(ns.t6) / "runs.json")
    assert doc["stopped_at_cap"] is True  # the cap record is there: the summary says so


# ============================================================================= test 9: the resume

def lose_runtime(mp, ns, pid, boot):
    """The VM is lost while the trial runs: its supervisor and child killed, the ledger closed as interrupted from a new
    runtime."""
    sup = C.read_json(R6.local_pdir(pid) / "supervisor.json")
    kill_tree(sup["supervisor_pid"])
    kill_tree(sup["child"]["pid"])
    time.sleep(0.5)
    new_runtime(mp, ns, boot)
    rid = sup["run_id"]
    assert quiet(R6.classify, ns.t6, R6.name_of(rid), now=time.time() + 700) == ("interrupted", "interrupted")
    assert run6("setup")[0] == 0
    return rid


def test_9_a_an_interrupted_trial_resumes_through_select(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    pid = started()
    rid = lose_runtime(monkeypatch, ns, pid, "boot-2")
    code, text = run6("next")
    assert f"start {S1}（試行 1 の再開）" in text
    monkeypatch.setenv("EXP07_TEST_TR_MODE", json.dumps(dict(end="complete", stop_reason="token_cap")))
    pid2 = started()
    sup = wait_ended(pid2)
    led = ledger(ns, rid)
    assert led["status"] == "unreached" and len(led["segments"]) == 2 and len(led["resumes"]) == 1
    assert led["resumes"][0]["reopened_from"] == "interrupted" and led["first_process_id"] == pid
    args = sup["child"]["args"]
    assert args[args.index("--resume-from-slots") + 1] == str(R6.runs_root(ns.t6) / rid / "resume")
    proc = C.read_json(R6.local_pdir(pid2) / "process.json")
    assert proc["resume"] is True and proc["select"]["exit_code"] == 0
    assert (R6.local_pdir(pid2) / "select.stdout.txt").is_file()
    assert C.read_json(R6.local_pdir(pid2) / "spec.json") == C.read_json(R6.drive_pdir(ns.t6, pid) / "spec.json")


@pytest.mark.parametrize("select_exit", [7, 8, 2])
def test_9_b_select_7_8_and_2(monkeypatch, tmp_path, select_exit):
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120))
    pid = started()
    rid = lose_runtime(monkeypatch, ns, pid, "boot-2")
    before = ledger(ns, rid)
    monkeypatch.setenv("EXP07_TEST_TR_MODE", json.dumps(dict(select_exit=select_exit)))
    code, text = run6("start", S1)
    led = ledger(ns, rid)
    if select_exit == 7:
        assert code == 1 and led["status"] == "resume_refused" and len(led["resume_refused"]) == 1
        assert flags_of(ns) == []
        assert f"start {S1}（試行 2）" in run6("next")[1]
    elif select_exit == 8:
        assert code == 1 and led["status"] == "ask" and [f["kind"] for f in flags_of(ns)] == ["resume_mismatch"]
    else:
        assert code == R6.EXIT_REFUSED and "exit code 2" in text and led == before
        assert items(ns)[-1]["refused"] == "select"


def test_9_c_a_later_seed_resumes_with_its_first_spec_or_not_at_all(monkeypatch, tmp_path):
    calls = []
    ns = ready(monkeypatch, tmp_path, mode=dict(sleep=120), calls=calls)
    reached_seed1(ns)
    pid = started(S2)
    assert calls[-1]["selected_version"] == "raw"
    rid = lose_runtime(monkeypatch, ns, pid, "boot-2")
    monkeypatch.setattr(PL, "run_spec", small_spec(ns, token_cap=999, calls=calls))  # rebuilt: another spec
    code, text = run6("start", S2)
    assert code == R6.EXIT_REFUSED and "not the trial's first spec.json" in text
    assert ledger(ns, rid)["status"] == "interrupted"
    monkeypatch.setattr(PL, "run_spec", small_spec(ns, calls=calls))
    monkeypatch.setenv("EXP07_TEST_TR_MODE", json.dumps(dict(end="complete", stop_reason="token_cap")))
    wait_ended(started(S2))
    assert calls[-1]["selected_version"] == "raw" and ledger(ns, rid)["status"] == "unreached"


# ============================================================================= tests 10 and 11: release and attempts

def test_10_release(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="tool_error", stop_reason=None, exit=6))
    wait_ended(started())
    code, text = run6("release", S1, "--note", "talked")
    assert code == R6.EXIT_REFUSED and "unresolved flags" in text
    assert run6("resolve", R6.flags(ns.t6)[0][0].name, "--note", "talked")[0] == 0
    code, text = run6("release", S1, "--note", "talked")
    assert code == 0 and f"decisions/release_{RID1}_" in text
    assert R6.released(ns.t6, RID1)
    assert f"start {S1}（試行 2）" in run6("next")[1]
    code, text = run6("release", S1, "--note", "again")
    assert code == R6.EXIT_REFUSED and "released already" in text


def test_11_attempts(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    put_trial(ns, S1, 1, "ask", released=True)
    folder2 = R6.runs_root(ns.t6) / put_trial(ns, S1, 2, "reached")
    rows = [dict(step=8, tokens=512, kinds=["grid"], versions={"raw": dict(loss=0.5)}),
            dict(step=9, tokens=576, kinds=["grid", "extra"], versions={"raw": dict(loss=0.1)})]
    (folder2 / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    put_trial(ns, S2, 1, "interrupted")
    g = R6.gate_doc(R6.existing_gate(ns.t6))
    att = R6.attempts(ns.t6, g, "a100")
    PL._check_trials(PL.run_order(g), att)
    assert [t["attempt"] for t in att[S1]] == [1, 2] and att[S1][0]["released"] is True
    t = att[S1][1]
    assert t["run_id"] == "exp07-todo6-l3_adapt_s1_a100_a2" and t["status"] == "reached"
    assert t["val_rows"] == rows[:1] and t["stop_versions"] == W19.VERSIONS and t["target_loss"] == W19.TARGET
    assert "val_rows" not in att[S2][0] and att[S2][0]["status"] == "interrupted"


# ============================================================================= test 12: the trash

def test_12_the_trash_is_read_once_after_the_slots_are_blanked(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path, mode=dict(end="complete", stop_reason="token_cap"))
    reached_seed1(ns)
    assert R6.blank_candidates(ns.t6) == []  # no blank row yet: nothing to read
    folder = R6.runs_root(ns.t6) / "exp07-todo6-l3_adapt_s1_a100_a1"
    with open(folder / "state_index.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="blank", step=9, at=C.iso(), files=[dict(where="drive", file="resume/a",
                                                                                   result="ok")])) + "\n")
    wait_ended(started(S2))
    assert ns.trash_calls == ["exp07-todo6-l3_adapt_s1_a100_a1"]
    rec = C.read_json(R6.trash_readings(ns.t6)[0])
    assert rec["found"] == 0 and rec["waited_s"] >= 0
    ns.trash.append(dict(id="x", name="made up"))  # a later file is not looked for again
    assert R6.trash_step(ns.t6, "again")["skipped"] == "read already" and len(ns.trash_calls) == 1


def test_12_b_a_trashed_file_refuses_now_and_later(monkeypatch, tmp_path):
    ns = ready(monkeypatch, tmp_path)
    reached_seed1(ns, blank=True)
    ns.trash.append(dict(id="x", name="made up"))
    code, text = run6("start", S2)
    assert code == R6.EXIT_REFUSED and "止める条件 5" in text and items(ns)[-1]["refused"] == "7"
    assert [f["kind"] for f in flags_of(ns)] == ["trash_found"]
    assert run6("resolve", R6.flags(ns.t6)[0][0].name, "--note", "talked")[0] == 0
    code, text = run6("start", S2)
    assert code == R6.EXIT_REFUSED and items(ns)[-1]["refused"] == "7"
    assert len(ns.trash_calls) == 1
