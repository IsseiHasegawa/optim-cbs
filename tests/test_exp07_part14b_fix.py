"""exp07 part 14b's fixes (commit 32, the request of 2026-12-25, sec. 4.1 items 1 to 4): a resume whose run has no
config.json on the mirror (exp07_group.py), resume_refused and a still running old ledger (todo4_run.py's supervisor),
the notebook's unattended section and the summary's three points (exp07_todo4_check.py). CPU only, no GPU, no network;
the Drive API is test_exp07_part14b.py's stand-in, wandb is not imported, nothing is uploaded, and every number is made
up.

This file imports tests/test_exp07_part14b.py's helpers (as tests/test_exp07_part14b_flow.py does) and no other test
file.
"""
import ast
import json
import re
import subprocess
import sys
import types
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part14b import (C, EXP, FAKE_HEAD, G, GB, GPU_A100, I4, K, LIMIT, M, T, TC, U,  # noqa: E402
                                check_now, entry_argv, entry_env, fake_env, fake_group, finish, hand_group,
                                inputs_file, plan_of, points_by_hand, put_ledger, rid_of, run_on_drive, run_tool,
                                session_now, start_ok, summary_records)

NOTEBOOK = EXP / "notebooks" / "todo4_colab.ipynb"
TOOL4 = "/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py"


# ============================================================================= item 1 (sec. 2.1): no config.json

def stale_ledger(mirror, rid):
    """A supervisor ledger still running from another runtime, its last heartbeat at epoch 2000 (old at now 2601)."""
    path = C.ledger_path(mirror, rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(run_id=rid, status="running", runtime_id="other", start_epoch=1000.0,
                                    heartbeats=[dict(at="t", epoch=2000.0)], stop_requests_accepted=[],
                                    supervisor_pid=None, torchrun_pid=None)))
    return path


def interrupted_point3(tmp_path, *, config=None):
    """Points 4 and 5 recorded and finished by hand; point 3 decided (its run row), its old heartbeat's ledger still
    running and no end.json. config: None (no config.json on the mirror), "same" (the decided settings) or "other"
    (another settings_sha256)."""
    g = hand_group(on_interrupted="resume")
    mirror = tmp_path / "m"
    gc, _ = points_by_hand(mirror, g, {4: 150, 5: 120}, 2)
    d = G.plan(gc, G.rebuild(gc, mirror))
    assert d["kind"] == "run" and d["point"] == 3
    G.record_decision(gc, mirror, d, process="hand", drive_estimate=None)
    rid = d["run"]["run_id"]
    if config is not None:
        run = T.validate_run(d["run"])
        (mirror / rid).mkdir()
        sha = T.run_settings_sha256(run) if config == "same" else "0" * 64
        (mirror / rid / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=sha)))
    led = stale_ledger(mirror, rid)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    return SimpleNamespace(g=g, gc=gc, mirror=mirror, rid=rid, js=js, ledger=led)


def trainer(mirror, seen, S=130):
    """train_exp07.main's stand-in: the process's first run (next_run) "runs" and ends complete with S."""
    def stub(targv, *, next_run, **kw):
        run = next_run([])
        seen.append(dict(argv=list(targv), run=run))
        if run is not None:
            finish(mirror, run, S)
        return SimpleNamespace(stopped=None)
    return stub


def tail_of(mirror, g):
    log = plan_of(mirror, g)
    start = max(i for i, r in enumerate(log) if r["kind"] == "process_start")
    return log, log[start:]


def test_01_a_without_config_json_the_resume_is_refused_and_attempt_2_runs_and_the_next_process_goes_on(
        tmp_path, monkeypatch, capsys):
    entry_env(monkeypatch, tmp_path)
    x = interrupted_point3(tmp_path)
    ledger_before = x.ledger.read_bytes()
    seen = []
    monkeypatch.setattr(T, "main", trainer(x.mirror, seen))
    assert G.main(entry_argv(x.js, tmp_path / "out", x.mirror, inputs_file(tmp_path, "i1")), gpu=GPU_A100,
                  now=2601.0) == 0
    log, tail = tail_of(x.mirror, x.g)
    assert [r["kind"] for r in tail] == ["process_start", "classified", "resume_refused", "run", "process_end"]
    cl, ref, run, end = tail[1:]
    assert cl["run_id"] == x.rid and cl["status"] == "interrupted" and cl["mirror_has_config"] is False
    # the row: run_id, dir, slots null, the reason (todo4.md 止める条件 2), process and at
    assert sorted(ref) == ["at", "dir", "kind", "process", "reason", "run_id", "slots"]
    assert ref["run_id"] == x.rid and ref["dir"] == str(x.mirror / x.rid / "resume") and ref["slots"] is None
    assert ref["process"] == tail[0]["process"] and ref["at"]
    assert ref["reason"].startswith("todo4.md 止める条件 2: ") and str(x.mirror / x.rid / "config.json") in ref["reason"]
    # the next attempt from the start, with no --resume-from-slots
    assert run["point"] == 3 and run["attempt"] == 2 and run["run_id"] == x.rid[:-len("_a1")] + "_a2"
    assert "its resume was refused (no usable slot): attempt 2 from the start" in run["reason"]
    assert run["drive_estimate"] == dict(usage=0, copied=0, estimate=0, limit=LIMIT, run_ids=[])
    assert len(seen) == 1 and seen[0]["run"]["run_id"] == run["run_id"]
    assert "--resume-from-slots" not in seen[0]["argv"] and "--resume-from" not in seen[0]["argv"]
    assert end["ended_by"] == "trained" and end["exit_code"] == 0 and end["error"] is None and "state_error" not in end
    assert "no config.json on the mirror; the next attempt starts from the start" in capsys.readouterr().out
    # rebuild reads the row: the old attempt is refused and interrupted; nothing of the old run's was written
    att = {a["run_id"]: a for a in G.rebuild(x.gc, x.mirror)}
    assert att[x.rid]["refused"] is True and att[x.rid]["status"] == "interrupted"
    assert att[run["run_id"]]["status"] == "complete"
    assert x.ledger.read_bytes() == ledger_before
    assert sorted(p.name for p in (x.mirror / x.rid).iterdir()) == ["supervisor"]
    # the next process does not stop there: rule 1's next point (6), nothing about the old run again
    assert G.main(entry_argv(x.js, tmp_path / "out", x.mirror, inputs_file(tmp_path, "i2")), gpu=GPU_A100,
                  now=2700.0) == 0
    log2, tail2 = tail_of(x.mirror, x.g)
    assert [r["kind"] for r in tail2] == ["process_start", "run", "process_end"]
    assert tail2[1]["point"] == 6 and tail2[1]["attempt"] == 1 and tail2[2]["ended_by"] == "trained"
    assert len(seen) == 2 and log2[:len(log)] == log
    assert [r["kind"] for r in log2].count("resume_refused") == 1


def test_01_b_a_config_json_of_other_settings_is_still_refused(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    x = interrupted_point3(tmp_path, config="other")
    monkeypatch.setattr(T, "main", lambda *a, **k: pytest.fail("no run starts"))
    assert G.main(entry_argv(x.js, tmp_path / "out", x.mirror, inputs_file(tmp_path)), gpu=GPU_A100,
                  now=2601.0) == 2
    log, tail = tail_of(x.mirror, x.g)
    assert [r["kind"] for r in tail] == ["process_start", "classified", "refused", "process_end"]
    assert tail[1]["mirror_has_config"] is True
    assert tail[2]["reason"] == f"{x.rid}: the mirror's config.json is not the decided run"
    assert tail[3]["ended_by"] == "refused" and tail[3]["exit_code"] == 2
    assert "resume_refused" not in [r["kind"] for r in log]


def test_01_c_with_its_config_json_and_no_slot_the_refusal_row_is_as_before(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    x = interrupted_point3(tmp_path, config="same")
    seen = []
    monkeypatch.setattr(T, "main", trainer(x.mirror, seen))
    assert G.main(entry_argv(x.js, tmp_path / "out", x.mirror, inputs_file(tmp_path)), gpu=GPU_A100,
                  now=2601.0) == 0
    log, tail = tail_of(x.mirror, x.g)
    assert [r["kind"] for r in tail] == ["process_start", "classified", "resume_refused", "run", "process_end"]
    ref = tail[2]
    assert sorted(ref) == ["at", "dir", "kind", "process", "run_id", "slots"]  # part 14a's row: no reason
    assert ref["slots"] == [] and ref["dir"] == str(x.mirror / x.rid / "resume")
    assert tail[3]["attempt"] == 2 and tail[4]["ended_by"] == "trained"


# ============================================================================= item 2 (sec. 2.2): the old ledger

FAKE_REFUSED = FAKE_HEAD + r'''
R0, R9 = os.environ["EXP07_TEST_RID_R0"], os.environ["EXP07_TEST_RID_R9"]
row(kind="classified", run_id=R0, status="interrupted",
    evidence=dict(rule="another runtime; the last heartbeat was 700 s old (a test)"))
row(kind="resume_refused", run_id=R0, dir="d0", slots=None, reason="todo4.md 止める条件 2: no config.json (a test)")
row(kind="resume_refused", run_id=R9, dir="d9", slots=[])
time.sleep(0.5)
row(kind="process_end", exit_code=0, ended_by="trained", stopped=None, error=None)
'''

FAKE_UNCLASSIFIED = FAKE_HEAD + r'''
R8 = os.environ["EXP07_TEST_RID_R8"]
row(kind="resume_refused", run_id=R8, dir="d8", slots=None, reason="todo4.md 止める条件 2: no config.json (a test)")
time.sleep(0.5)
row(kind="process_end", exit_code=0, ended_by="trained", stopped=None, error=None)
'''


def test_02_a_resume_refused_closes_a_still_running_old_ledger_as_interrupted_without_classify(tmp_path,
                                                                                               monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    r0, r9 = rid_of(3, 524288, 3), rid_of(3, 524288, 6)
    monkeypatch.setenv("EXP07_TEST_RID_R0", r0)
    monkeypatch.setenv("EXP07_TEST_RID_R9", r9)
    put_ledger(env.drive, r0, "running", runtime_id="lost", heartbeats=[dict(at="t", epoch=1.0)])
    old9 = put_ledger(env.drive, r9, "interrupted")
    assert U.running(env.drive) == [r0]  # before the start: classify was not run
    fake_group(monkeypatch, tmp_path, FAKE_REFUSED)
    pid, spec, text = start_ok()
    led0 = json.loads(TC.ledger_path(env.drive, r0).read_text())
    led9 = json.loads(TC.ledger_path(env.drive, r9).read_text())
    for rid in (r0, r9):  # Drive's ledger is the local one
        assert TC.ledger_path(env.drive, rid).read_bytes() == (C.supervisor_root() / rid / "ledger.json").read_bytes()
    # r0: closed as interrupted with the classify fields of a resume, then the refusal added
    assert led0["status"] == "interrupted"
    assert led0["classify_evidence"] == dict(rule="another runtime; the last heartbeat was 700 s old (a test)")
    assert led0["status_note"] == (f"classified by the group process {spec['group_process']}: another runtime; the "
                                   "last heartbeat was 700 s old (a test)")
    assert led0["classified_at"] == "2026-12-26T00:00:00Z" and led0["classified_by_boot_id"] == env.boot_name
    assert led0["classified_by_runtime_id"] == C.runtime_id()
    assert len(led0["resume_refused"]) == 1 and led0["resume_refused"][0]["process_id"] == pid
    assert led0["resume_refused"][0]["row"]["slots"] is None and led0["resume_refused"][0]["row"]["kind"] == \
        "resume_refused"
    assert "segments" in led0 and led0["segments"] == [dict(process_id="p0", boot_id="boot-lost")]  # not reopened
    # r9: interrupted from the start, as before (the refusal added, nothing else)
    assert {k: v for k, v in led9.items() if k != "resume_refused"} == old9 and len(led9["resume_refused"]) == 1
    assert not spec.get("errors")
    log = (C.supervisor_root() / f"process_{pid}" / "supervisor.log").read_text()
    assert f"{r0}: the resume was refused (no config.json on the mirror); its ledger is interrupted" in log
    assert f"{r9}: the resume was refused (no usable slot); its ledger is interrupted" in log
    # nothing running is left: the upload goes on, and next names no running ledger
    assert U.running(env.drive) == [] and M.running_ledgers(env.drive) == []
    code, out = run_tool("next")
    assert code == 0 and "Drive ledgers still running" not in out


def test_02_b_without_this_processs_classified_row_a_running_ledger_stays_running_and_is_an_error(tmp_path,
                                                                                                  monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    r8 = rid_of(3, 524288, 2)
    monkeypatch.setenv("EXP07_TEST_RID_R8", r8)
    old8 = put_ledger(env.drive, r8, "running", runtime_id="lost", heartbeats=[dict(at="t", epoch=1.0)])
    fake_group(monkeypatch, tmp_path, FAKE_UNCLASSIFIED)
    pid, spec, text = start_ok()
    led8 = json.loads(TC.ledger_path(env.drive, r8).read_text())
    assert {k: v for k, v in led8.items() if k != "resume_refused"} == old8 and len(led8["resume_refused"]) == 1
    assert spec["errors"] == [f"{r8}: resume_refused while its Drive ledger is running and this process has no "
                              "classified row interrupted for it; the ledger stays running"]
    assert f"{r8}: the resume was refused (no config.json on the mirror); its ledger is running" in (
        C.supervisor_root() / f"process_{pid}" / "supervisor.log").read_text()
    assert U.running(env.drive) == [r8]
    code, out = run_tool("next")
    assert f"Drive ledgers still running: {[r8]}" in out


# ============================================================================= item 3 (sec. 2.3): the notebook

def unattended_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    at = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# 見ていなくてよいとき")]
    need = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# 必要なときだけ")]
    c_at = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# C.")]
    assert len(at) == 1 and len(need) == 1 and len(c_at) == 1
    i = at[0]
    # right before "# 必要なときだけ": one markdown cell and one code cell, after section C
    assert c_at[0] < i and need[0] == i + 2 and cells[i + 1]["cell_type"] == "code"
    assert cells[i + 1]["outputs"] == [] and cells[i + 1]["execution_count"] is None
    return src[i], src[i + 1]


def test_03_a_the_unattended_section_says_when_and_what_follows():
    md, _ = unattended_cells()
    assert md.splitlines()[0] == "# 見ていなくてよいとき（任意）"
    for phrase in ("S-6で`start`した後に、S-7の`watch`のセルの代わりに実行してよい。",
                   "組のprocessが終わるまで`watch`を出し、終わったら`finish-check`を行い、`OK`ならDriveのmountを外してランタイムを切る。"
                   "`OK`でなければ何もしない。",
                   "次の組は始めない（次の`start`は、人が`next`を見てから）。",
                   "セッションの最後のユニットの読みはない",
                   "次のランタイムで0節を行った後、「必要なときだけ」の「失われたランタイムから続ける手順」のセル"
                   "（`session end --from-other-runtime`）でこのセッションを閉じてから、S-1を行う",
                   "そのセッションの1時間あたりのユニットは、接続の時間が分からないので書かれない",
                   "理由：組のprocessが終わった後も接続が続くと、A100のユニットが減り続け、その分がその組の実績に入るため。"):
        assert phrase in md, phrase
    assert "\u2014" not in md


def test_03_b_the_unattended_cell_runs_watch_and_finish_check_only_and_ends_the_runtime_only_on_ok():
    _, code = unattended_cells()
    tree = ast.parse(code)  # plain Python: no ! line
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.run"]
    assert [[ast.unparse(e) for e in c.args[0].elts] for c in calls] == [
        ["sys.executable", "'-u'", repr(TOOL4), "'watch'"], ["sys.executable", "'-u'", repr(TOOL4), "'finish-check'"]]
    assert "!" not in "".join(line[:1] for line in code.splitlines()) and code.count("todo4_run.py") == 2
    ifs = [n for n in tree.body if isinstance(n, ast.If)]
    assert len(ifs) == 1 and ast.unparse(ifs[0].test) == "FINISH_OK"
    body = ast.unparse(ast.Module(ifs[0].body, []))
    assert "drive.flush_and_unmount()" in body and "runtime.unassign()" in body
    others = [ast.unparse(n) for n in tree.body if n is not ifs[0]] + [ast.unparse(ast.Module(ifs[0].orelse, []))]
    assert not any("unmount" in t or "unassign" in t for t in others)
    ok = [n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "FINISH_OK"]
    assert len(ok) == 1 and ast.unparse(ok[0].value) == "r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == " \
                                                        "['OK']"
    order = [ast.unparse(n) for n in tree.body]
    assert order.index(ast.unparse(ok[0])) > max(i for i, t in enumerate(order) if "'finish-check'" in t)


@pytest.mark.parametrize("finish, done", [(("OK\n", 0), True), (("NOT OK: a ledger differs\n", 1), False),
                                          (("NOTE: x\nOK\n", 0), True), (("OK\nlater\n", 0), False),
                                          (("OK\n", 1), False)])
def test_03_c_the_unattended_cell_run_with_stand_ins(monkeypatch, capsys, finish, done):
    _, code = unattended_cells()
    asked, ended = [], []

    def run(args, **kw):
        asked.append(list(args[1:]))
        out, rc = ("the process has ended\n", 0) if args[-1] == "watch" else finish
        return SimpleNamespace(stdout=out, stderr="", returncode=rc)
    monkeypatch.setattr(subprocess, "run", run)
    colab = types.ModuleType("google.colab")
    colab.drive = SimpleNamespace(flush_and_unmount=lambda: ended.append("unmount"))
    colab.runtime = SimpleNamespace(unassign=lambda: ended.append("unassign"))
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    exec(compile(code, "unattended_cell", "exec"), {})
    assert asked == [["-u", TOOL4, "watch"], ["-u", TOOL4, "finish-check"]]
    assert ended == (["unmount", "unassign"] if done else [])
    if not done:
        assert "finish-check が OK でないので、mountを外さず、ランタイムも切らない" in capsys.readouterr().out


# ============================================================================= item 4 (sec. 2.4): the summary

def continue_last_group(env, counted, after):
    """summary_records' last group started again (a second start, process p12, counted units at its start) after the
    units reading, and `after` units used after that start."""
    sess = session_now(env)
    last = sess["items"][-1]
    gid = last["group_id"]
    t = sess["readings"][-1]["epoch"]
    units = Decimal(sess["readings"][-1]["units"])
    sess["readings"].append(dict(kind="group_start", units=str(units), at="t-continue", epoch=t + 1, group_id=gid,
                                 process_id="p12"))
    row = dict(last["cost_check"]["rows"][0], counted=counted)
    sess["items"].append(dict(item=f"start {gid}", group_id=gid, process_id="p12", at="2026-12-26T200",
                              cost_check=dict(rows=[row]), drive=dict(usage=2000, read_at="t-continue")))
    sess["readings"].append(dict(kind="units", units=str(units - after), at="t-end", epoch=t + 2))
    TC.save_session(env.drive, sess)
    return gid


def test_04_a_criterion_4_compares_the_last_start_with_the_units_after_it(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    summary_records(env)
    # 24 units before (2 a group, the last group's first start 2 of them), 330 after the second start: used 354, 14
    # over; the last start counted 316, its units after it 330: 330 - 316 = 14, which passes
    gid = continue_last_group(env, "316", 330)
    res, md, _ = check_now(env.drive)
    u = res["units"]
    assert u["used"] == "354" and u["limit"] == "340" and u["last_group"] == gid
    assert u["last_start"] == dict(group_id=gid, process_id="p12", at="2026-12-26T200", estimate_at_start="316",
                                   actual_after_start="330")
    assert u["last_actual_over_estimate"] == "14" and u["passed"] is True
    assert u["groups"][gid] == dict(estimate_at_first_start="2", first_start_at="2026-12-26T111", starts=2,
                                    actual="332")
    assert [x["units"] for x in u["intervals"] if x["group_id"] == gid] == ["2", "330"]
    assert res["criteria"]["4"]["passed"] is True
    assert f"| {gid} | 2 | 2 | 332 |" in md
    assert (f"最後のstart: {gid}（process p12, 2026-12-26T200）、見込み 316、そのstartの後の実績 330、差 14") in md
    # counted 317: 13 < 14 does not pass, though the group's actual over all its intervals (332 - 317 = 15) would
    sess = session_now(env)
    sess["items"][-1]["cost_check"]["rows"][0]["counted"] = "317"
    TC.save_session(env.drive, sess)
    res, md, _ = check_now(env.drive)
    assert res["units"]["last_actual_over_estimate"] == "13" and res["units"]["passed"] is False
    assert res["criteria"]["4"]["passed"] is False and res["all_passed"] is False
    assert [k for k, v in res["criteria"].items() if not v["passed"]] == ["4"]


def test_04_b_each_runs_resume_states_written_by_time(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = summary_records(env)
    rows = [dict(step=3, file="resume/state_a.pt", slot="a", trigger="minutes"),
            dict(step=5, file="resume/state_b.pt", slot="b", trigger="minutes"),
            dict(step=6, file="resume/state.pt"),  # no slot
            dict(kind="blank", step=9, files=[]),
            dict(step=7, file="resume/state_a.pt", slot="a", trigger="minutes")]
    (Path(env.drive) / rid / "state_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rid2, rid3 = rid_of(3, 524288, 5), rid_of(3, 524288, 6)
    run_on_drive(env.drive, rid2, gid=I4.group_id(3, 524288), point=5)
    run_on_drive(env.drive, rid3, gid=I4.group_id(3, 524288), point=6)
    (Path(env.drive) / rid3 / "state_index.jsonl").write_text(json.dumps(rows[0]) + "\n")
    res, md, _ = check_now(env.drive)
    assert res["runs"][rid]["time_states"] == 3
    assert res["runs"][rid2]["time_states"] == 0  # no state_index.jsonl
    assert res["runs"][rid3]["time_states"] == 1
    assert "| 時間で書いた状態 |" in md.splitlines()[next(i for i, x in enumerate(md.splitlines())
                                                     if x.startswith("| run |"))]
    line = next(x for x in md.splitlines() if x.startswith(f"| `{rid}` |"))
    assert line.split(" | ")[6] == "3"
    # a file that cannot be read: 読めない in the run's row (the whole summary stops earlier, at blank_failures)
    (Path(env.drive) / rid3 / "state_index.jsonl").write_text('{"slot": "a"}\nnot json\n')
    assert K.run_rows(env.drive)[rid3]["time_states"] == K.UNREADABLE


def test_04_c_an_in_group_drive_estimate_at_the_limit_fails_criterion_4(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    summary_records(env)
    res, md, _ = check_now(env.drive)
    c4 = res["criteria"]["4"]
    assert c4["passed"] is True and c4["in_group_estimates"] == 1 and c4["in_group_estimates_over"] == []
    assert res["in_group_estimates"] == [dict(group_id=I4.group_id(3, 524288), kind="run",
                                              run_id=rid_of(3, 524288, 4), run_ids=None, process="g3524288",
                                              estimate=0)]
    assert "- 組の中のDriveの見積もり: 1 件、上限以上 ない" in md
    # an earlier process of line 2/65,536: a resume row just below the limit, a run row at it, then its drive_stop
    gdir = M.group_dir(env.drive, I4.group_id(2, 65536))
    old = (gdir / "plan.jsonl").read_text()
    lim = 350 * GB
    est = dict(usage=lim - 10, copied=0, limit=lim, run_ids=[])
    rows = [dict(kind="process_start", process="g0", at="t0", runtime_id="r"),
            dict(kind="resume", run_id="ra", process="g0", drive_estimate=dict(est, estimate=lim - 1)),
            dict(kind="run", run_id="rb", process="g0", drive_estimate=dict(est, estimate=lim)),
            dict(kind="run", run_id="rc", process="g0", drive_estimate=None),
            dict(kind="drive_stop", process="g0", usage=lim - 10, copied=20, estimate=lim + 10, limit=lim,
                 run_ids=["rb"], reason="r"),
            dict(kind="process_end", process="g0", ended_by="drive_stop", exit_code=0)]
    (gdir / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + old)
    res, md, _ = check_now(env.drive)
    c4 = res["criteria"]["4"]
    assert c4["passed"] is False and c4["in_group_estimates"] == 4
    assert c4["in_group_estimates_over"] == [
        dict(group_id=I4.group_id(2, 65536), kind="run", run_id="rb", run_ids=None, estimate=lim),
        dict(group_id=I4.group_id(2, 65536), kind="drive_stop", run_id=None, run_ids=["rb"], estimate=lim + 10)]
    assert [k for k, v in res["criteria"].items() if not v["passed"]] == ["4"]
    assert "- 組の中のDriveの見積もり: 4 件、上限以上 [" in md and '"run_id": "rb"' in md
    # an estimate that is not an integer does not pass either
    rows[1]["drive_estimate"]["estimate"] = "1"
    (gdir / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2] + rows[-1:]) + old)
    res, _, _ = check_now(env.drive)
    assert res["criteria"]["4"]["in_group_estimates_over"] == [
        dict(group_id=I4.group_id(2, 65536), kind="resume", run_id="ra", run_ids=None, estimate="1")]
    assert res["criteria"]["4"]["passed"] is False
