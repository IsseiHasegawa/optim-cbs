"""exp07 part 14b (commit 31, the request of 2026-12-25, sec. 9.1 items 12 and 13): line 3/524,288 from
`todo4_run.py start` through the detached supervisor and the (fake) torchrun, which runs exp07_group.py with small CPU
runs (EXP07_TEST_TODO4_SHRINK: B = 64 tokens, a token cap of 3 steps, common_step 2, seq_len 64). The 8 LR points are
recorded and finished by hand (the planner's decisions, S chosen so that the first check passes); seed 2 and the two
auxiliary runs train. Target 3.91234 is not reached in 3 steps, so seed 2 has no S and the group ends ask (todo4.md
"runの組み立て"). Item 13 loses the VM in seed 2 (the supervisor and torchrun killed once slot b of step 2 is on Drive)
and goes on from another runtime: the lost session closed, the run classified, a new session, setup and start, and
seed 2 resumes from slot b. Slow: EXP07_QUICK=1 skips both.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part14b import (C, FC_PASS, G, I4, M, S_REF, SEQ, SLOW, TC, VCS, drop_big_pt, fake_env,  # noqa: E402
                                finish, pid_of, run_tool, session_now, values_now, wait_ended)

S_POINTS = {1: 6, 2: 5, 3: 4, 4: 2.5, 5: 3, 6: 3.5, 7: 4.5, 8: 5.5}  # the first check: S_min 2.5 = S_ref, ratio 1


def faked_points(env):
    """Line 3/524,288's group.json on Drive (todo4_items' group, made small) and its 8 LR points recorded and finished
    by hand, as the planner decides them (process "hand", before any start). Returns the checked group."""
    text = C.json_text(M.shrink_group(I4.group_json(3, 524288, values_now(), aux_worked=False, point_rule=None,
                                                    data_dir=TC.data_dir(), reserved_files=TC.reserved_json_local())))
    gid = I4.group_id(3, 524288)
    gdir = M.group_dir(env.drive, gid)
    gdir.mkdir(parents=True)
    (gdir / "group.json").write_text(text)
    gc = G.check_group(json.loads(text), SEQ, VCS)
    for _ in range(8):
        d = G.plan(gc, G.rebuild(gc, env.drive))
        assert d["kind"] == "run" and d["role"] == "point", d
        G.record_decision(gc, env.drive, d, process="hand", drive_estimate=None, seq_len=SEQ, val_class_seqs=VCS)
        finish(env.drive, d["run"], S_POINTS[d["point"]], seq=SEQ, vcs=VCS)
    d = G.plan(gc, G.rebuild(gc, env.drive))
    assert d["kind"] == "run" and d["role"] == "seed2" and d["point"] == 4
    return gc, text


def seed2_and_aux_ids(gc, version_attempt=1):
    lr = G.point_lr(gc, 4)
    return (G.run_id(gc, lr=lr, seed=2, aux=1.0, attempt=version_attempt),
            [G.run_id(gc, lr=lr, seed=2, aux=gc["run_template"]["aux_mult"] * m, attempt=1) for m in (0.5, 2.0)])


def plan_rows(env):
    return C.read_jsonl(M.group_dir(env.drive, I4.group_id(3, 524288)) / "plan.jsonl")


def state_now(env):
    return json.loads((M.group_dir(env.drive, I4.group_id(3, 524288)) / "state.json").read_text())


def ledger(env, rid):
    return json.loads(TC.ledger_path(env.drive, rid).read_text())


def check_trained_group(env, gc, seed2, aux, pids):
    """What items 12 and 13 share once the group has ended: the first check, seed 2's common step, the auxiliary
    runs' keys, state.json's result, the ledgers and the process's end."""
    rows = plan_rows(env)
    fc = [r for r in rows if r["kind"] == "first_check"]
    # S_min is the crossing's interpolation (2.5 up to float rounding), so the ratio is 1 up to that rounding
    assert len(fc) >= 1 and all(r["first_check"]["passed"] is True and abs(float(r["first_check"]["ratio"]) - 1) < 1e-12
                                for r in fc)
    assert fc[0]["first_check"]["S_ref"] == S_REF and fc[0]["first_check"]["source"]["sha256"] == \
        env.inputs["stage3_summary"]["sha256"]
    version = state_now(env)["result"]["selected"]["version"]
    # seed 2: its config's run stops at common_step 2 (rule 8, rule X), fine from the start; its end.json has common
    cfg = json.loads((env.drive / seed2 / "config.json").read_text())["run"]
    assert (cfg["seed"], cfg["common_step"], cfg["stop_at_target"], cfg["fine_from_start"], cfg["ckpt_grid"],
            cfg["stop_versions"], cfg["max_steps"]) == (2, 2, False, True, 4, [version], 3)
    end2 = json.loads((env.drive / seed2 / "end.json").read_text())
    assert end2["status"] == "complete" and end2["common"] == dict(step=2, reached=True, crossed_by_common_step=False,
                                                                   extended=True)
    # the auxiliary runs: seed 2, x0.5 and x2, the selected version, ckpt_grid 8, no common_step
    for rid, m in zip(aux, (0.5, 2.0)):
        run = json.loads((env.drive / rid / "config.json").read_text())["run"]
        assert (run["seed"], run["aux_mult"], run["stop_versions"], run["stop_at_target"], run["ckpt_grid"]) == (
            2, gc["run_template"]["aux_mult"] * m, [version], True, 8), rid
        assert "common_step" not in run and run["max_steps"] == 3
        assert json.loads((env.drive / rid / "end.json").read_text())["status"] == "complete"
    # state.json: ask (no S_2 for the 5% rule), with the first check, seed 2's common and the auxiliary runs
    st = state_now(env)
    res = st["result"]
    assert st["state"] == "ask" and "the 5% rule" in st["reason"]
    assert res["first_check"]["passed"] is True and res["first_check"]["S_min"] == pytest.approx(2.5, abs=1e-12)
    assert res["selected"]["point"] == 4 and res["seed2"]["S"] is None and res["seed2"]["run_id"] == seed2
    assert res["seed2"]["common"] == end2["common"] and res["seed2"]["common_step"] == 2
    assert [(a["run_id"], a["status"], a["mult"]) for a in res["aux"]] == [(aux[0], "complete", 0.5),
                                                                          (aux[1], "complete", 2.0)]
    # the ledgers: opened from the run rows, heartbeats, closed at end.json (Drive's is the local one)
    for rid in [seed2] + aux:
        led = ledger(env, rid)
        TC.check_required(led)
        assert led["status"] == "complete" and led["group_id"] == I4.group_id(3, 524288) and led["line"] == 3
        assert led["batch"] == 524288 and led["batch_tokens"] == SEQ and len(led["heartbeats"]) >= 1
        assert led["settings_sha256_matches"] is True and led["end"]["status"] == "complete"
        assert led["group_process"] in [r["process"] for r in rows if r["kind"] == "process_start"]
    # the last process: ended_by trained, its process_end the last row
    assert rows[-1]["kind"] == "process_end" and rows[-1]["ended_by"] == "trained" and rows[-1]["exit_code"] == 0
    spec = json.loads((C.supervisor_root() / f"process_{pids[-1]}" / "process.json").read_text())
    assert spec["process_end"]["ended_by"] == "trained" and spec["error"] is None
    return rows


@SLOW
def test_12_line_3_524288_from_start_through_the_supervisor_and_torchrun(tmp_path, monkeypatch):
    t0 = time.time()
    env = fake_env(monkeypatch, tmp_path)
    try:
        gc, text = faked_points(env)
        seed2, aux = seed2_and_aux_ids(gc)
        code, out = run_tool("next")
        assert "next: start l3_b524288 (exp07-todo4-l3_b524288): it goes on (continue)" in out
        code, text_start = run_tool("start", "l3_b524288", "--units-now", "300")
        assert code == 0, text_start
        pid = pid_of(text_start)
        assert f"process: {pid} (exp07-todo4-l3_b524288, continue)" in text_start
        spec = wait_ended(pid, timeout=1500)
        assert spec["group_json_source"] == "drive"
        assert (C.supervisor_root() / f"process_{pid}" / "group.json").read_text() == text
        rows = check_trained_group(env, gc, seed2, aux, [pid])
        starts = [r for r in rows if r["kind"] == "process_start"]
        assert len(starts) == 1 and starts[0]["inputs"]["first_check"]["S_ref"] == S_REF
        assert [r["run_id"] for r in rows if r["kind"] == "run" and r["process"] == starts[0]["process"]] == \
            [seed2] + aux
        assert sorted(spec["run_ids"]) == sorted([seed2] + aux)
        for rid in [seed2] + aux:
            led = ledger(env, rid)
            assert len(led["segments"]) == 1 and led["segments"][0]["process_id"] == pid
            assert TC.ledger_path(env.drive, rid).read_bytes() == (C.supervisor_root() / rid /
                                                                   "ledger.json").read_bytes()
        # the session: the units reading and the group_start reading of this start
        sess = session_now(env)
        assert [r["kind"] for r in sess["readings"]][-2:] == ["units", "group_start"]
        # next and decide: first_check is written, then a talk (the group ended ask)
        code, out = run_tool("next")
        assert code == 0 and "next: decide first_check" in out
        code, out = run_tool("decide")
        assert code == 0 and "first_check: written: " in out
        assert "next: talk" in out and "l3_b524288 ended ask: todo4.md runの組み立て (the 5% rule)" in out
        dec = json.loads(M.decision_path(env.drive, "first_check").read_text())
        assert dec["value"]["passed"] is True and dec["value"] == state_now(env)["result"]["first_check"]
        assert {k: dec["value"][k] for k in ("lo", "hi")} == {k: FC_PASS[k] for k in ("lo", "hi")}
        assert run_tool("finish-check") == (0, "OK\n")
        code, out = run_tool("watch", "--process", pid)
        assert code == 0 and "group process end: ended_by trained, exit code 0" in out and "loss" not in out
    finally:
        drop_big_pt(tmp_path)
    print(f"\nitem 12 (end to end) took {time.time() - t0:.1f} s")


@SLOW
def test_13_the_vm_is_lost_in_seed_2_and_the_group_resumes_from_the_slots(tmp_path, monkeypatch):
    t0 = time.time()
    env = fake_env(monkeypatch, tmp_path)
    try:
        gc, text = faked_points(env)
        seed2, aux = seed2_and_aux_ids(gc)
        marker = tmp_path / "killed.json"
        monkeypatch.setenv("EXP07_TEST_STATE_EVERY_STEP", "1")
        monkeypatch.setenv("EXP07_TEST_KILL", json.dumps(dict(stop_run=seed2, stop_after=3, state_step=2, slot="b",
                                                              marker=str(marker))))
        code, out = run_tool("start", "l3_b524288", "--units-now", "300")
        assert code == 0, out
        pid1 = pid_of(out)
        deadline = time.time() + 1500
        while not marker.exists():
            assert time.time() < deadline, "the VM was not lost"
            time.sleep(0.5)
        time.sleep(1.0)
        killed = json.loads(marker.read_text())
        assert killed["run_id"] == seed2 and killed["mirror_row"]["result"] == "ok"
        spec1 = json.loads((C.supervisor_root() / f"process_{pid1}" / "process.json").read_text())
        while C.pid_alive(spec1["supervisor_pid"]) or C.pid_alive(spec1.get("torchrun_pid")):
            assert time.time() < deadline
            time.sleep(0.2)
        assert spec1["status"] != "ended" and killed["supervisor_pid"] == spec1["supervisor_pid"]
        lost = ledger(env, seed2)
        assert lost["status"] == "running" and (env.drive / seed2 / "resume" / "state_b.pt").exists()
        assert not (env.drive / seed2 / "end.json").exists()
        rows = plan_rows(env)
        assert rows[-1]["kind"] != "process_end"  # the group process was killed
        # another VM: the local disk is gone, another boot id, the old runtime's session closed from here
        for name in ("exp07_runs", "exp07_supervisor", "exp07_tmp"):
            if (env.content / name).exists():
                shutil.move(str(env.content / name), str(tmp_path / f"lost_{name}"))
        env.boot.write_text("boot-a100-2\n")
        assert C.runtime_id() is None
        old = env.session["session_id"]
        code, out = run_tool("session", "end", "--units", "297.5", "--session", old, "--from-other-runtime")
        assert code == 0, out
        assert M.classify(seed2, env.drive, now=time.time() + 700) == "interrupted"
        cev = ledger(env, seed2)["classify_evidence"]
        assert cev["runtime_id"] == lost["runtime_id"] and cev["current_runtime_id"] is None
        monkeypatch.delenv("EXP07_TEST_STATE_EVERY_STEP")
        monkeypatch.delenv("EXP07_TEST_KILL")
        code, out = run_tool("session", "begin", "--units", "297.5", "--read-at", "2026-12-26T11:00:00-05:00")
        assert code == 0, out
        code, out = run_tool("setup")
        assert code == 0, out
        code, out = run_tool("next")
        assert "next: start l3_b524288 (exp07-todo4-l3_b524288): it goes on (continue)" in out
        code, out = run_tool("start", "l3_b524288", "--units-now", "297.5")
        assert code == 0, out
        pid2 = pid_of(out)
        spec2 = wait_ended(pid2, timeout=1500)
        rows = check_trained_group(env, gc, seed2, aux, [pid1, pid2])
        # the group process of the second start classified seed 2 interrupted and resumed it from slot b
        p2 = [r for r in rows if r["kind"] == "process_start"][-1]["process"]
        cl = [r for r in rows if r["kind"] == "classified" and r["process"] == p2]
        assert [(r["run_id"], r["status"]) for r in cl] == [(seed2, "interrupted")]
        res = [r for r in rows if r["kind"] == "resume" and r["process"] == p2]
        assert [r["run_id"] for r in res] == [seed2]
        assert [r["run_id"] for r in rows if r["kind"] == "run" and r["process"] == p2] == aux
        led = ledger(env, seed2)
        assert led["status"] == "complete" and len(led["segments"]) == 2
        # the lost VM's segment was never closed (its supervisor was killed); the second one ended complete
        assert led["segments"][0]["process_id"] == pid1 and "status" not in led["segments"][0]
        assert led["segments"][1]["process_id"] == pid2 and led["segments"][1]["status"] == "complete"
        assert len(led["resumes"]) == 1 and led["resumes"][0]["select"]["chosen"] == "b"
        assert led["resumes"][0]["reopened_from"] == "interrupted"
        assert led["classify_evidence"] == cev  # the classify command's, kept when the ledger is opened again
        end2 = json.loads((env.drive / seed2 / "end.json").read_text())
        assert end2["resume"]["n"] == 1 and end2["resume"]["step"] == 2 and end2["steps"] == 3
        assert spec2["continues"] is True and spec2["group_json_source"] == "drive"
        assert sorted(spec2["run_ids"]) == sorted([seed2] + aux)
        # the sessions: the lost one closed from this runtime, this one with its group_start reading
        lost_sess = json.loads(TC.session_path(env.drive, old).read_text())
        assert lost_sess["closed"] is True and lost_sess["readings"][-1]["from_other_runtime"] is True
        assert [r["kind"] for r in lost_sess["readings"]][-2:] == ["group_start", "end"]
        new = M.current_session(env.drive)
        assert new["session_id"] != old and [r["kind"] for r in new["readings"]] == ["start", "units", "group_start"]
        code, out = run_tool("decide")
        assert code == 0 and "first_check: written: " in out and "next: talk" in out
    finally:
        drop_big_pt(tmp_path)
    print(f"\nitem 13 (the VM lost and the resume) took {time.time() - t0:.1f} s")
