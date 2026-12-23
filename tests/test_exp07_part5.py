"""exp07 part 5 (the request of 2026-12-23, sec. 3, tests 1 to 11): the summary's criteria 1 and 3 as todo1.md says
(mbfit's sizes, detprobe's exception, 測ること 6, 8 and 9), test 4 on both setups, the checks before a start (a failed
test 4, every attempt's warmup), 測ること 2 on each process's first run, the notebook's revision and a test of setup.
CPU only, no GPU, no network, nothing trained.

Tests 1 to 10 read records written here in the form todo1_run writes them. Test 11 runs todo1_run.setup with a fake
exp04 fetch_data.py (21 small shards with real headers and a manifest of its own), a fake probe, the manifest's SHA-256
and the 17 files' minimum moved to the fake data's; test 4's own process (todo1_gputests.py data) is run as on Colab.
"""
import hashlib
import importlib.util
import inspect
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
NOTEBOOK_BEFORE_SHA256 = "911c7c69b224f6912928cd871380bf3a2265638e5c7fa12b0f2a632f8d35a0da"  # f8e7df6 (part 4b)


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("todo1_run", "exp07_todo1_run_tool")
TC, C, I = R.TC, R.C, R.I
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")

A100_SID, L4_SID = "20261223T140000Z", "20261224T020000Z"
BOOT = dict(a100="boot-a100", l4="boot-l4")
NAMES = dict(a100="NVIDIA A100-SXM4-40GB", l4="NVIDIA L4")
C1, C3 = "1 測ること1〜9", "3 oom・nonfinite・exception・tool_errorなし"
TRAIN17 = [f"fineweb_train_{i:06d}.bin" for i in range(1, 18)]
MB = {m: I.unit_name("mbfit", 3, I.B_BIG, 1, "l4", f"m{m}") for m in (64, 32, 16)}
DET = I.unit_name("detprobe", 3, I.B_SMALL, 1, "a100")
NO_M_STAR = "。入った大きさがない（m*がない）"


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def fake_env(monkeypatch, tmp_path, gpu="a100"):
    """EXP07_TEST mode under tmp_path/content, a mounted Drive, this machine's boot id, a short Drive limit; probe()
    answers the GPU with no failures and makes the temp folder, as the real one does."""
    content = tmp_path / "content"
    (content / "drive").mkdir(parents=True, exist_ok=True)
    (content / "drive" / ".exp07_test_mounted").write_text("")
    bootf = tmp_path / "boot_id"
    bootf.write_text(BOOT[gpu] + "\n")
    for k, v in dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf),
                     EXP07_TEST_DRIVE_TIMEOUT_S="30").items():
        monkeypatch.setenv(k, v)
    probes = []

    def probe():
        probes.append(1)
        C.tmp_dir().mkdir(parents=True, exist_ok=True)
        return dict(failures=[], gpu_kind=gpu, gpu_name=NAMES[gpu], test_mode=True)
    monkeypatch.setattr(R, "probe", probe)
    monkeypatch.setattr(K, "safe_commit", lambda: "test")
    return SimpleNamespace(content=content, drive=TC.default_drive(), probes=probes, boot=BOOT[gpu])


# ----------------------------------------------------------------------------- records as todo1_run writes them

def write(path, obj):
    TC.drive_write(path, C.json_text(obj))


def put_session(drive, sid, gpu, *, closed=True, start="100", end="90", start_reading=True):
    readings = ([dict(kind="start", units=start, at="2026-12-23T14:00:00Z", epoch=1.0)] if start_reading else []) + (
        [dict(kind="end", units=end, at="2026-12-23T16:00:00Z", epoch=2.0)] if closed else [])
    sess = dict(session_id=sid, runtime_id=f"rt-{sid}", boot_id=BOOT[gpu], opened_at="2026-12-23T14:00:00Z",
                opened_epoch=1.0, readings=readings, purchases=[], drops=[], items=[], closed=closed)
    if closed:
        sess.update(closed_at="2026-12-23T16:00:00Z", connected_s=7200.0)
    write(TC.session_path(drive, sid), sess)


def put_setup(drive, gpu, sid, *, status="complete", test4=True, boot=None):
    folder, k = TC.new_record_folder(drive, "setup", gpu)
    rec = dict(record_id=folder.name, role="setup", gpu=gpu, attempt=k, experiment="exp07", status=status,
               session_id=sid, boot_id=boot or BOOT[gpu], probe=dict(gpu_kind=gpu, gpu_name=NAMES[gpu]), test_mode=True)
    if status == "complete":
        rec.update(tokens={n: 100_000_000 for n in TC.DATA_FILES}, train_tokens=1_700_000_000, train_tokens_ok=True,
                   reserved=dict(train_files=TRAIN17, reserved=[dict(name=n, sha256="0" * 64) for n in TC.RESERVED]),
                   test4=dict(passed=test4, tests=dict(a=dict(passed=test4), b=dict(passed=True),
                                                       c=dict(passed=True))))
    write(folder / "record.json", rec)
    return folder


def put_usage(drive, gpu, whens):
    folder, k = TC.new_record_folder(drive, "drivecheck", gpu)
    write(folder / "record.json", dict(
        record_id=folder.name, role="drivecheck", gpu=gpu, attempt=k, experiment="exp07", parts={}, status="running",
        drive_usage=[dict(when=w, at="2026-12-23T14:10:00Z", storage_quota=dict(usage="10", usageInDrive="8",
                                                                                usageInDriveTrash="1"),
                          trashed=dict(count=0, bytes=0, files=[])) for w in whens]))
    return folder


def put_run(drive, unit, status, *, attempt=1, index=0, sid=A100_SID, phase=None, since=30.0, segments=None,
            end=True, **led):
    """A run's Drive folder: end.json (unless end is False: a run with no end, as an interrupted one) and its
    supervisor ledger with its segments."""
    rid = I.run_id(unit, attempt)
    folder = Path(drive) / rid
    folder.mkdir(parents=True, exist_ok=True)
    if end:  # train_exp07's end.json keys (those the supervisor keeps in the ledger)
        (folder / "end.json").write_text(json.dumps(dict(
            run_id=rid, status=status, stop_reason=None, steps=5, tokens=320, S=None, train_time_s=7.5,
            first_step_s=1.5, first_step_since_process_start_s=since, max_memory_allocated=2 ** 30,
            max_memory_reserved=2 ** 31, compiles=1, final_params_sha256="f" * 64, ended_at="2026-12-23T15:00:00Z",
            wall_s=60.0)))
    ledger = dict(run_id=rid, status=status, batch_tokens=64, heartbeats=[], wandb_status="ok",
                  segments=segments or [dict(index=index, session_id=sid,
                                             drive_process_dir=str(folder / "supervisor" / "process_x"))], **led)
    if phase is not None:
        ledger["mbfit_oom_phase"] = phase
    write(TC.ledger_path(drive, rid), ledger)
    return rid


def put_esttime(drive, p, status="complete"):
    folder, _ = TC.new_record_folder(drive, "esttime", p)
    rec = dict.fromkeys(R.ESTTIME_KEYS)
    rec.update(record_id=folder.name, role="esttime", gpu=p, status=status, time=dict(
        stages=dict(first_microbatch=2.0), seconds_total=30.0, gpu_memory=dict(max_allocated=2 ** 30)))
    write(folder / "record.json", rec)


def stage1(drive):
    """Stage 1 ended as todo1.md says: every planned run complete, except mbfit (m64 an oom in training, m32 complete,
    m16 never run), detprobe (exception) and r (killed_for_test3 after step 109, then complete by resume2); both
    esttime records complete; an A100 session and an L4 session, closed, each with its complete setup record; the
    three drive --when records. Returns {unit: run_id} of the runs."""
    rid = {}
    for i, unit in enumerate(I.item_units("gpucheck_a100")):
        rid[unit] = put_run(drive, unit, "complete", index=i)
    for i, unit in enumerate(I.item_units("timing65k")):
        rid[unit] = put_run(drive, unit, "complete", index=i)
    rid[DET] = put_run(drive, DET, "exception")
    u1, u2, r = I.item_units("resume1")
    rid[u1], rid[u2] = put_run(drive, u1, "complete", index=0), put_run(drive, u2, "complete", index=1)
    folder = Path(drive) / I.run_id(r, 1)
    rid[r] = put_run(drive, r, "complete", since=25.0, kill=dict(after_step=109, state_step=108),
                     segments=[dict(index=2, session_id=A100_SID, drive_process_dir=str(folder / "p1")),
                               dict(index=0, session_id=A100_SID, drive_process_dir=str(folder / "p2"))])
    rid[MB[64]] = put_run(drive, MB[64], "oom", sid=L4_SID, phase="train")
    rid[MB[32]] = put_run(drive, MB[32], "complete", sid=L4_SID)
    gl4, tl4 = I.unit_name("gpucheck", 3, I.B_BIG, 1, "l4"), I.unit_name("timing", 1, I.B_BIG, 1, "l4")
    rid[gl4] = put_run(drive, gl4, "complete", sid=L4_SID, index=0)
    rid[tl4] = put_run(drive, tl4, "complete", sid=L4_SID, index=1)
    for p in K.ESTTIME_PROBES:
        put_esttime(drive, p)
    put_session(drive, A100_SID, "a100", start="100", end="86")
    put_setup(drive, "a100", A100_SID)
    put_usage(drive, "a100", ("gpucheck_before", "gpucheck_after"))
    put_session(drive, L4_SID, "l4", start="50", end="45")
    put_setup(drive, "l4", L4_SID)
    put_usage(drive, "l4", ("l4_start",))
    return rid


def criteria(drive):
    res = K.summarize(drive)
    return res, res["criteria"][C1], res["criteria"][C3]


def criteria_md(md):
    return md[md.index("## 合格基準"):]


# ----------------------------------------------------------------------------- test 1: stage 1 as todo1.md says

def test_01_stage_1_as_todo1_meets_criteria_1_and_3_with_the_reasons(tmp_path, monkeypatch, capsys):
    env = fake_env(monkeypatch, tmp_path)
    rid = stage1(env.drive)
    res, c1, c3 = criteria(env.drive)
    assert c1["passed"] is True and c1["missing_runs"] == [] and c1["why"] == {} and c1["not_yet"] == []
    assert c1["met_with_reason"] == {DET: "決定的なモードは使えない（改定2）", MB[64]: "学習中のoom（入らない）"}
    assert c1["not_needed"] == [MB[16]]
    assert c3 == dict(passed=True, runs=[])
    assert res["planned_units"] == [u for item in I.ITEMS if item != "resume2" for u in I.item_units(item)]
    assert res["measures_6_8_9"]["m6"] == dict(passed=True, problems=[], kinds={A100_SID: ["a100"], L4_SID: ["l4"]})
    assert res["units_used"] == "19" and res["mbfit"] == dict(microbatch=32, why="m32 complete")
    md = K.markdown(res)
    part = criteria_md(md)
    assert "- 1 測ること1〜9: 満たした\n" in part
    assert f"  - 理由を記録して満たした: `{MB[64]}`（学習中のoom（入らない））\n" in part
    assert f"  - 理由を記録して満たした: `{DET}`（決定的なモードは使えない（改定2））\n" in part
    assert f"  - 要らない（入った大きさより小さい）: `{MB[16]}`\n" in part
    assert "足りないrun" not in part and "まだない:" not in part
    assert "- 3 oom・nonfinite・exception・tool_errorなし: 満たした " in part
    # the same records with r stopped and not yet resumed: r's killed_for_test3 still counts (as before)
    r = I.item_units("resume1")[2]
    (Path(env.drive) / rid[r] / "end.json").unlink()
    led = TC.read_ledger(env.drive, rid[r])
    write(TC.ledger_path(env.drive, rid[r]), dict(led, status=I.KILLED, segments=led["segments"][:1]))
    assert criteria(env.drive)[1]["passed"] is True
    with capsys.disabled():
        measured("test 1 the summary's criteria (stage 1 as todo1.md)", "\n" + part)


# ----------------------------------------------------------------------------- test 2: detprobe

def test_02_detprobe_complete_meets_criterion_1_and_tool_error_meets_neither(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    put_run(env.drive, DET, "complete")
    _, c1, c3 = criteria(env.drive)
    assert c1["passed"] is True and c1["met_with_reason"] == {MB[64]: "学習中のoom（入らない）"} and c3["passed"]
    rid = put_run(env.drive, DET, "tool_error")
    res, c1, c3 = criteria(env.drive)
    assert c1["passed"] is False and c1["missing_runs"] == [DET] and c1["why"] == {DET: "tool_error"}
    assert c1["not_yet"] == [] and DET not in c1["met_with_reason"]
    assert c3 == dict(passed=False, runs=[dict(run_id=rid, status="tool_error")])
    part = criteria_md(K.markdown(res))
    assert "- 1 測ること1〜9: 満たしていない\n" in part and f"  - 足りないrun: `{DET}`（tool_error）\n" in part
    # not run yet
    shutil.rmtree(Path(env.drive) / rid)
    _, c1, _ = criteria(env.drive)
    assert c1["why"] == {DET: K.NOT_YET}


# ----------------------------------------------------------------------------- test 3: mbfit's oom in a val

def test_03_an_mbfit_oom_in_a_val_meets_neither_criterion(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    # m32 complete (m* is 32) and m64 an oom in a val: m64 is missing, by its own status
    rid = put_run(env.drive, MB[64], "oom", sid=L4_SID, phase="val")
    res, c1, c3 = criteria(env.drive)
    assert c1["passed"] is False and c1["missing_runs"] == [MB[64]] and c1["not_needed"] == [MB[16]]
    assert c1["why"] == {MB[64]: "oom（mbfit_oom_phase val）"} and MB[64] not in c1["met_with_reason"]
    assert c3 == dict(passed=False, runs=[dict(run_id=rid, status="oom", mbfit_oom_phase="val")])
    assert res["mbfit"] == dict(microbatch=None, why="m64 ended oom")
    shutil.rmtree(Path(env.drive) / I.run_id(MB[32], 1))
    for phase in ("val", None):
        rid = put_run(env.drive, MB[64], "oom", sid=L4_SID, phase=phase)
        res, c1, c3 = criteria(env.drive)
        assert c3 == dict(passed=False, runs=[dict(run_id=rid, status="oom", mbfit_oom_phase=phase)])
        assert c1["passed"] is False and c1["missing_runs"] == [MB[64], MB[32], MB[16]]
        assert c1["why"] == {MB[64]: f"oom（mbfit_oom_phase {phase}）{NO_M_STAR}",
                             MB[32]: f"まだない{NO_M_STAR}", MB[16]: f"まだない{NO_M_STAR}"}
        assert c1["met_with_reason"] == {DET: "決定的なモードは使えない（改定2）"} and c1["not_needed"] == []
        # the same rule as the checks before a start
        assert f"{rid} ended oom" in R.ask_problems(env.drive)


# ----------------------------------------------------------------------------- test 4: no size fits

def test_04_no_mbfit_size_fits_criterion_1_with_the_reason(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    for m in (32, 16):
        put_run(env.drive, MB[m], "oom", sid=L4_SID, phase="train")
    res, c1, c3 = criteria(env.drive)
    assert c1["passed"] is False and c1["missing_runs"] == [MB[64], MB[32], MB[16]]
    assert c1["why"] == {MB[m]: f"学習中のoom（入らない）{NO_M_STAR}" for m in (64, 32, 16)}
    assert MB[64] not in c1["met_with_reason"] and c3 == dict(passed=True, runs=[])
    assert res["mbfit"] == dict(microbatch=None, why="none of 64, 32 and 16 fits")
    part = criteria_md(K.markdown(res))
    for m in (64, 32, 16):
        assert f"  - 足りないrun: `{MB[m]}`（学習中のoom（入らない）{NO_M_STAR}）\n" in part
    assert "mbfit: none of 64, 32 and 16 fits" in R.ask_problems(env.drive)
    # m64 not run yet: none is met
    for m in (64, 32, 16):
        shutil.rmtree(Path(env.drive) / I.run_id(MB[m], 1))
    _, c1, _ = criteria(env.drive)
    assert c1["why"] == {MB[m]: f"まだない{NO_M_STAR}" for m in (64, 32, 16)}


# ----------------------------------------------------------------------------- test 5: 測ること 6, 8 and 9

def l4_records(drive, kind):
    return [f for f in TC.record_folders(drive, kind, "l4")]


def test_05_measures_6_8_and_9_each_named_until_they_hold(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    # no drive --when l4_start
    for f in l4_records(env.drive, "drivecheck"):
        shutil.rmtree(f)
    put_usage(env.drive, "l4", ())
    _, c1, _ = criteria(env.drive)
    assert c1["passed"] is False and c1["not_yet"] == ["測ること9 (drive --when l4_start)"] and c1["missing_runs"] == []
    put_usage(env.drive, "l4", ("l4_start",))
    assert criteria(env.drive)[1]["passed"] is True
    # the L4's setup failed: no complete setup of the L4 (its session's kind is still read from the record's probe)
    for f in l4_records(env.drive, "setup"):
        shutil.rmtree(f)
    put_setup(env.drive, "l4", L4_SID, status="failed")
    res, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == ["測ること8 (l4: completeのsetupがない)"] and res["tests"]["test4"]["l4"] == K.NOT_YET
    # no setup record of the L4 at all: the L4 session's kind is not known either
    for f in l4_records(env.drive, "setup"):
        shutil.rmtree(f)
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == ["測ること6 (l4のセッションがない)", "測ること8 (l4: completeのsetupがない)"]
    put_setup(env.drive, "l4", L4_SID)
    # a complete setup without the 21 token counts
    folder = l4_records(env.drive, "setup")[-1]
    rec = C.read_json(folder / "record.json")
    write(folder / "record.json", dict(rec, tokens={n: 1 for n in TC.DATA_FILES[:20]}))
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == [f"測ること8 (l4: {folder.name} に21個のtoken数がない)"]
    write(folder / "record.json", rec)
    # a session not closed, and one with no start reading
    put_session(env.drive, L4_SID, "l4", closed=False)
    res, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == [f"測ること6 (セッション {L4_SID} が閉じていない; セッション {L4_SID} に終わりの読みがない)"]
    part = criteria_md(K.markdown(res))
    assert f"  - まだない: 測ること6 (セッション {L4_SID} が閉じていない; セッション {L4_SID} に終わりの読みがない)\n" in part
    put_session(env.drive, L4_SID, "l4", start_reading=False)
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == [f"測ること6 (セッション {L4_SID} に初めの読みがない)"]
    put_session(env.drive, L4_SID, "l4")
    assert criteria(env.drive)[1]["passed"] is True
    # several at once, in the order 6, 7, 8, 9
    for f in l4_records(env.drive, "setup") + l4_records(env.drive, "drivecheck"):
        shutil.rmtree(f)
    for f in TC.record_folders(env.drive, "esttime", "p32"):
        shutil.rmtree(f)
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == ["測ること6 (l4のセッションがない)", "測ること7 (esttime_p32)",
                             "測ること8 (l4: completeのsetupがない)", "測ること9 (drive --when l4_start)"]


def test_05_measures_6_8_and_9_need_both_sessions_whatever_was_dropped(tmp_path, monkeypatch):
    """The drop order takes out timing_l4, timing65k_line2 and gpucheck_l4 only: the L4 session (setup, drivecheck,
    mbfit) stays, so 6, 8 and 9 need it."""
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    for name in I.DROP_ORDER:
        C.append_checked(Path(env.drive) / "drops.jsonl", dict(name=name, unit=I.drop_unit(name)))
        shutil.rmtree(Path(env.drive) / I.run_id(I.drop_unit(name), 1))
    res, c1, _ = criteria(env.drive)
    assert res["dropped"] == sorted(I.drop_unit(n) for n in I.DROP_ORDER)
    assert c1["passed"] is True and not set(res["dropped"]) & set(res["planned_units"])
    for f in l4_records(env.drive, "setup") + l4_records(env.drive, "drivecheck"):
        shutil.rmtree(f)
    (TC.session_path(env.drive, L4_SID)).unlink()
    for m in (64, 32):
        shutil.rmtree(Path(env.drive) / I.run_id(MB[m], 1))
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == ["測ること6 (l4のセッションがない)", "測ること8 (l4: completeのsetupがない)",
                             "測ること9 (drive --when l4_start)"]
    assert c1["missing_runs"] == [MB[64], MB[32], MB[16]]


def test_05_a_session_with_no_setup_record_needs_no_kind(tmp_path, monkeypatch):
    """The answer of 2026-12-23 (1.2's supplement): a session with no setup record (the second L4 VM's when the L4
    session comes first) needs no kind, and holds when closed with both readings; that there is a session of the A100
    and one of the L4 is decided by the setup records."""
    env = fake_env(monkeypatch, tmp_path)
    stage1(env.drive)
    other = "20261225T020000Z"
    monkeypatch.setitem(BOOT, "other", "boot-other-vm")
    put_session(env.drive, other, "other")
    res, c1, _ = criteria(env.drive)
    assert c1["passed"] is True and res["measures_6_8_9"]["m6"]["kinds"][other] == []
    put_session(env.drive, other, "other", closed=False)
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == [f"測ること6 (セッション {other} が閉じていない; セッション {other} に終わりの読みがない)"]
    # the L4's session known only by its setup record: with none, the sessions alone do not make an L4 session
    put_session(env.drive, other, "other")
    for f in l4_records(env.drive, "setup"):
        shutil.rmtree(f)
    _, c1, _ = criteria(env.drive)
    assert c1["not_yet"] == ["測ること6 (l4のセッションがない)", "測ること8 (l4: completeのsetupがない)"]


# ----------------------------------------------------------------------------- test 6: test 4 on both setups

def test_06_test_4_passes_only_on_both_setups(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    put_setup(env.drive, "a100", A100_SID)
    t4 = K.test4(env.drive)
    assert t4["l4"] == K.NOT_YET and t4["passed"] is False and t4["a100"]["passed"] is True
    put_setup(env.drive, "l4", L4_SID, test4=False)
    t4 = K.test4(env.drive)
    assert t4["l4"] == dict(record="exp07-todo1-setup_l4_a1", passed=False, tests=dict(a=False, b=True, c=True))
    assert t4["passed"] is False
    put_setup(env.drive, "l4", L4_SID)
    assert K.test4(env.drive)["passed"] is True
    # the latest complete record counts: a later one that failed, and a failed setup in between that is not read
    put_setup(env.drive, "a100", A100_SID, status="failed")
    assert K.test4(env.drive)["passed"] is True
    put_setup(env.drive, "a100", A100_SID, test4=False)
    t4 = K.test4(env.drive)
    assert t4["a100"]["record"] == "exp07-todo1-setup_a100_a3" and t4["passed"] is False
    # setup's record when test 4's process wrote nothing: dict(passed=False, error=...)
    folder = TC.record_folders(env.drive, "setup", "a100")[-1]
    rec = C.read_json(folder / "record.json")
    write(folder / "record.json", dict(rec, test4=dict(passed=False, error="exit 1: DataExhausted")))
    assert K.test4(env.drive)["a100"] == dict(record=rec["record_id"], passed=False, tests={})
    res = K.summarize(env.drive)
    assert res["tests"]["test4"]["passed"] is False and res["criteria"]["2 テスト1〜5"]["passed"] is False


# ----------------------------------------------------------------------------- test 7: a failed test 4 stops a start

def setup_files(env, train=("fineweb_train_000001.bin", "fineweb_train_000002.bin")):
    """setup's files in this runtime: the training folder with its files, reserved_files.json here and on Drive."""
    TC.data_dir().mkdir(parents=True)
    for n in train:
        (TC.data_dir() / n).write_bytes(b"x")
    text = C.json_text(dict(train_files=list(train), reserved=[dict(name=n, sha256="0" * 64) for n in TC.RESERVED]))
    C.write_checked(TC.reserved_json_local(), text)
    TC.drive_write(TC.data_drive() / "reserved_files.json", text)


def no_starts(env):
    return not C.supervisor_root().exists() and not list(Path(env.drive).glob("exp07-todo1-momtest_*")) and not list(
        Path(env.drive).glob("exp07-todo1-esttime_*"))


def test_07_a_failed_test_4_stops_start_momtest_and_esttime(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    R.session_begin(env.drive, "25", "2026-12-23T09:00:00-05:00")
    setup_files(env)
    put_setup(env.drive, "a100", A100_SID, test4=False, boot=env.boot)
    why = ["test 4 did not pass in this machine's last complete setup record (exp07-todo1-setup_a100_a1): nothing "
           "starts until a setup here passes it (todo1.md テスト4)"]
    assert R.setup_problems(env.drive) == why
    calls = (lambda: R.start(SimpleNamespace(drive=None, item="gpucheck_a100", units_now="24", drop=None)),
             lambda: R.momtest(env.drive, "24"), lambda: R.esttime(env.drive, 8, "24"),
             lambda: R.esttime(env.drive, 32, "24"))
    for call in calls:
        with pytest.raises(C.Refused, match=r"^setup: test 4 did not pass in this machine's last complete setup"):
            call()
    assert env.probes == [1] * 4 and no_starts(env)
    # test 4's process wrote nothing (setup records dict(passed=False, error=...)): the same
    folder = TC.record_folders(env.drive, "setup", "a100")[-1]
    write(folder / "record.json", dict(C.read_json(folder / "record.json"), test4=dict(passed=False, error="exit 1")))
    assert R.setup_problems(env.drive) == why
    # another machine's passing setup does not count; a later passing setup of this machine does
    put_setup(env.drive, "a100", A100_SID, boot="boot-other")
    assert R.setup_problems(env.drive) == why
    put_setup(env.drive, "a100", A100_SID, boot=env.boot)
    assert R.setup_problems(env.drive) == []
    # and a later failing one of this machine stops it again (the last complete record counts; a failed setup is not)
    put_setup(env.drive, "a100", A100_SID, boot=env.boot, status="failed")
    assert R.setup_problems(env.drive) == []
    put_setup(env.drive, "a100", A100_SID, boot=env.boot, test4=False)
    assert R.setup_problems(env.drive) == [why[0].replace("setup_a100_a1", "setup_a100_a5")]
    with pytest.raises(C.Refused, match="test 4 did not pass"):
        R.momtest(env.drive, "24")
    assert no_starts(env)


# ----------------------------------------------------------------------------- test 8: every attempt's warmup

def loss_rows(bad):
    rows = [dict(step=k, train_loss=10.0 - 0.01 * k) for k in range(1, 51)]
    if bad:
        rows[29]["train_loss"] = 10.0 - 0.01 * 30 + 1.0  # the 5-step average of 26-30 is 0.19 above that of 25-29
    return "".join(json.dumps(r) + "\n" for r in rows)


def test_08_the_warmup_check_reads_every_attempt(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    # part 7 (todo1.md revision 5): the rise is put in a 524,288 run, where the check is revision 4's (5 steps up to
    # step 50); in a 65,536 run (40 steps up to step 400) the same rise does not stop stage 1 (checked at the end)
    unit = I.unit_name("timing", 1, I.B_BIG, 1, "a100")
    a1 = put_run(env.drive, unit, "interrupted", end=False)
    a2 = put_run(env.drive, unit, "complete", attempt=2)
    (Path(env.drive) / a1 / "train_loss.jsonl").write_text(loss_rows(bad=True))
    (Path(env.drive) / a2 / "train_loss.jsonl").write_text(loss_rows(bad=False))
    assert TC.unit_state(env.drive, unit)[:3] == ("complete", 2, a2)
    probs = R.ask_problems(env.drive)
    assert len(probs) == 1 and probs[0].startswith(f"{a1}: the warmup check fails at step 30")
    # the summary's decide4 reads the same range
    d4 = K.decide4(env.drive, K.last_attempts(env.drive))
    assert d4["passed"] is False and [v["run_id"] for v in d4["violations"]] == [a1]
    # start stops for a talk on it
    R.session_begin(env.drive, "25", "2026-12-23T09:00:00-05:00")
    with pytest.raises(C.Refused, match=f"stage 1 stops for a talk .*{a1}: the warmup check fails at step 30"):
        R.start(SimpleNamespace(drive=None, item="timing65k", units_now="24", drop=None))
    assert env.probes == [] and no_starts(env)
    (Path(env.drive) / a1 / "train_loss.jsonl").write_text(loss_rows(bad=False))
    assert R.ask_problems(env.drive) == []
    # part 7: the same rise in every attempt of a 65,536 run stops nothing, in start's check and in decide4
    small = I.unit_name("timing", 1, I.B_SMALL, 1, "a100")
    s1 = put_run(env.drive, small, "interrupted", end=False)
    s2 = put_run(env.drive, small, "complete", attempt=2)
    for rid in (s1, s2):
        (Path(env.drive) / rid / "train_loss.jsonl").write_text(loss_rows(bad=True))
    assert R.ask_problems(env.drive) == []
    d4 = K.decide4(env.drive, K.last_attempts(env.drive))
    assert d4["passed"] is True and d4["violations"] == [] and d4["runs"] == 4


# ----------------------------------------------------------------------------- test 9: 測ること 2

def test_09_compile_s_on_each_process_first_run_only(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    t1, t2 = (I.unit_name("timing", k, I.B_SMALL, 1, "a100") for k in (1, 2))
    r1 = put_run(env.drive, t1, "complete", index=0, since=41.25)
    r2 = put_run(env.drive, t2, "complete", index=1, since=97.5)
    r = I.item_units("resume1")[2]
    folder = Path(env.drive) / I.run_id(r, 1)
    rr = put_run(env.drive, r, "complete", since=33.0,
                 segments=[dict(index=2, session_id=A100_SID, drive_process_dir=str(folder / "p1")),
                           dict(index=0, session_id=A100_SID, drive_process_dir=str(folder / "p2"))])
    res = K.summarize(env.drive)
    run = res["runs"]
    assert (run[r1]["compile_s"], run[r1]["since_process_start_s"], run[r1]["process_index"]) == (41.25, 41.25, 0)
    assert (run[r2]["compile_s"], run[r2]["since_process_start_s"], run[r2]["process_index"]) == (None, 97.5, 1)
    assert (run[rr]["compile_s"], run[rr]["since_process_start_s"]) == (33.0, 33.0)  # resume2's process: index 0
    md = K.markdown(res)
    assert f"| `{r1}` | complete | - | - | - | 41.25 | 1 |" in md and f"| `{r2}` | complete | - | - | - | - | 1 |" in md
    assert "compile s（測ること2）は process の最初のrunだけに出す" in md
    # a ledger with no segments: not known to be a process's first run
    write(TC.ledger_path(env.drive, r1), dict(TC.read_ledger(env.drive, r1), segments=[]))
    assert K.summarize(env.drive)["runs"][r1]["compile_s"] is None


# ----------------------------------------------------------------------------- test 10: the notebook

CHECK_CELL = ["!python -u /content/optim-cbs/experiments/exp07_colab_abcd/exp07_todo1_check.py"]
# The answer of 2026-12-23 to the question on 測ること 6 and the notebook's order, (a) to (d), word for word
L4_FIRST_ADDED = (
    "そのときは、最初のL4のセッションのL1-4（drivecheck）を飛ばす（A100のrunがまだないので passed False になる）。"
    "A100のセッションの後に、L4のランタイムでもう1つのセッションを開き（0とL1-1）、L1-4、L3-2、L3-3、L3-3b、L3-4の順に"
    "実行して、L3-3bのまとめを段1の判定にする。まとめのテスト5はL4の drivecheck の記録だけを読む"
    "（exp07_todo1_check.test5）ので、このVMはL4のランタイムにする。")
L31_ADDED = ("この時点ではL4のセッションが開いていて、W&Bへの記録の前なので、合格基準1（測ること6）と合格基準6は満たさないと"
             "出る。段1の判定はL3-3bのまとめで行う。")
L33B_SOURCE = ["### L3-3b. まとめ（W&Bへの記録とセッションを閉じた後）\n",
               "A5-1と同じ道具を、W&Bへの記録とセッションを閉じた後にもう一度走らせる。段1が終わっていれば、このまとめが段1の"
               "判定（合格基準1〜6）になる。正常なら Markdown のまとめと `written: ...` が出る。"]
L34_BEFORE, L34_AFTER = "まとめ（`todo1_<時刻>.md`）", "L3-3bのまとめ（`todo1_<時刻>.md`のうち、時刻が最も新しいもの）"


def heading(nb, head):
    return next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and any(
        line.startswith(head) for line in c["source"]))


# Part 6 (todo1.md revision 4): 0-2b's two cells added, cell 0's (改定4) and 別のVMで行う, A1-4's sentence on the
# account's permission; tests/test_exp07_part6.py test 3 checks them and that nothing else changed since 4153e31
PART6_CHANGES = ((None, "（改定4）", "（改定3）"), (None, "別のVMで行う）", "別のVMでもう一度行う）"),
                 ("### A1-4. ", "許可は0-2bで済ませてある。`WARNING ... httplib2 ...` の行が出ても正常。",
                  "初めてのときは Google のアカウントの許可を求める画面が出る。"))


# Part 7 (todo1.md revision 5): cell 0's (改定5); tests/test_exp07_part7.py test 7 checks that nothing else changed
# since c8eead7
PART7_CHANGES = ((None, "（改定5）", "（改定4）"),)


def undo_part7(nb):
    """The notebook of c8eead7 (part 6) from today's: part 7's change undone, found exactly once."""
    for head, now, before in PART7_CHANGES:
        src = nb["cells"][0 if head is None else heading(nb, head)]["source"]
        hits = [i for i, line in enumerate(src) if now in line]
        assert len(hits) == 1 and src[hits[0]].count(now) == 1, now
        src[hits[0]] = src[hits[0]].replace(now, before)


def undo_part6(nb):
    """The notebook of 4153e31 (part 5) from today's: part 6's changes undone, each found exactly once."""
    k = heading(nb, "### 0-2b. ")
    assert nb["cells"][k + 1]["source"][1] == "auth.authenticate_user()\n"
    del nb["cells"][k:k + 2]
    for head, now, before in PART6_CHANGES:
        src = nb["cells"][0 if head is None else heading(nb, head)]["source"]
        hits = [i for i, line in enumerate(src) if now in line]
        assert len(hits) == 1 and src[hits[0]].count(now) == 1, now
        src[hits[0]] = src[hits[0]].replace(now, before)


def test_10_the_notebook_changed_only_in_revision_3_and_the_summary_after_the_l4_session():
    text = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    undo_part7(nb)  # part 7's change first (c8eead7's notebook), then part 6's
    undo_part6(nb)  # the checks below are part 5's, on its notebook (4153e31)
    cells = nb["cells"]
    first = "".join(cells[0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定3）。") == 1
    assert sum("".join(c["source"]).count("（改定2）") for c in cells) == 0
    assert first.count("別のVMでもう一度行う）。" + L4_FIRST_ADDED + "\n") == 1
    # L3-3b between L3-3 and L3-4, its code the same line as A5-1's and L3-1's
    a51, l31, l33, l33b, l34 = (heading(nb, h) for h in ("### A5-1. ", "### L3-1. ", "### L3-3. ", "### L3-3b. ",
                                                         "### L3-4. "))
    assert (l33b, l34) == (l33 + 2, l33 + 4) and "session end" in "".join(cells[l33 + 1]["source"])
    assert cells[l33b] == dict(cell_type="markdown", metadata={}, source=L33B_SOURCE)
    assert cells[l33b + 1] == dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CHECK_CELL)
    assert cells[a51 + 1]["source"] == cells[l31 + 1]["source"] == CHECK_CELL
    assert cells[l31]["source"][-1].endswith("が出る。" + L31_ADDED)
    assert cells[l34]["source"][-1].count(L34_AFTER) == 1
    # with those changes undone, every byte is the notebook of part 4b: no other cell changed or moved
    del cells[l33b:l33b + 2]
    src = cells[0]["source"]
    k = next(i for i, line in enumerate(src) if L4_FIRST_ADDED in line)
    src[k] = src[k].replace(L4_FIRST_ADDED, "")
    k = next(i for i, line in enumerate(src) if "（改定3）" in line)
    src[k] = src[k].replace("（改定3）", "（改定2）")
    cells[l31]["source"][-1] = cells[l31]["source"][-1].replace(L31_ADDED, "")
    cells[l33b]["source"][-1] = cells[l33b]["source"][-1].replace(L34_AFTER, L34_BEFORE)  # L3-4, two cells up now
    before = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == NOTEBOOK_BEFORE_SHA256


# ----------------------------------------------------------------------------- test 11: setup

def shard(n, name):
    """A shard of n tokens with exp04's header (int32 x 256: magic 20240520, version 1, n), the tokens from a fixed
    seed per name (its source is also the fake fetch_data.py's)."""
    import random
    rng = random.Random(name)
    head = (20240520).to_bytes(4, "little") + (1).to_bytes(4, "little") + n.to_bytes(4, "little") + bytes(1012)
    return head + b"".join(rng.randrange(50257).to_bytes(2, "little") for _ in range(n))


FAKE_FETCH = '''import json, os, sys
from pathlib import Path
data = Path(sys.argv[sys.argv.index("--data") + 1])
data.mkdir(parents=True, exist_ok=True)
sizes = json.loads(os.environ["EXP07_TEST_FETCH_SIZES"])
present = sorted(p.name for p in data.glob("*.bin"))
made = []
for name, n in sizes.items():
    if not (data / name).exists():
        (data / name).write_bytes(shard(n, name))
        made.append(name)
(data.parent / "manifest.json").write_text(os.environ["EXP07_TEST_FETCH_MANIFEST"])
with open(os.environ["EXP07_TEST_FETCH_LOG"], "a") as f:
    f.write(json.dumps(dict(present=present, made=made)) + "\\n")
print(f"fake fetch_data: {len(made)} files made")
'''


def fake_fetch(monkeypatch, tmp_path, train_tokens):
    """exp04's fetch_data.py in place: the 21 files (val 2,000 tokens, the 17 training files train_tokens each, the
    reserved 3,000 to 3,002) made when missing, kept when there (as a download that finds them), and a manifest whose
    SHA-256 becomes TC.MANIFEST_SHA256; each call logs the files it found and made."""
    sizes = {"fineweb_val_000000.bin": 2000}
    sizes.update({n: train_tokens for n in TRAIN17})
    sizes.update({n: 3000 + i for i, n in enumerate(TC.RESERVED)})
    manifest = json.dumps(dict(fake=True, files={n: 1024 + 2 * k for n, k in sizes.items()}), sort_keys=True) + "\n"
    script = tmp_path / "fake_fetch_data.py"
    script.write_text(inspect.getsource(shard) + FAKE_FETCH)  # the same shard() as the test's
    log = tmp_path / "fetch_log.jsonl"
    for k, v in dict(EXP07_TEST_FETCH_SIZES=json.dumps(sizes), EXP07_TEST_FETCH_MANIFEST=manifest,
                     EXP07_TEST_FETCH_LOG=str(log)).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(R, "FETCH_DATA", script)
    monkeypatch.setattr(TC, "MANIFEST_SHA256", hashlib.sha256(manifest.encode()).hexdigest())
    monkeypatch.setattr(TC, "MIN_TRAIN_TOKENS", 17 * train_tokens)
    return SimpleNamespace(sizes=sizes, log=log)


def fetch_calls(fetch):
    return C.read_jsonl(fetch.log)


ALL21 = sorted(TC.DATA_FILES)
BIG = 61_681  # 17 x 61,681 = 1,048,577 tokens: test 4 (a) reads 2 x 524,288 + 1 of seed 1's stream


def test_11_setup_records_tokens_reserved_files_and_test_4_and_runs_again(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    fetch = fake_fetch(monkeypatch, tmp_path, BIG)
    R.session_begin(env.drive, "25", "2026-12-23T09:00:00-05:00")
    rec = R.setup(env.drive)
    assert rec["status"] == "complete" and rec["record_id"] == "exp07-todo1-setup_a100_a1", rec.get("traceback")
    assert C.read_json(Path(env.drive) / rec["record_id"] / "record.json") == rec
    # (a) the 21 token counts are the headers'
    assert rec["tokens"] == fetch.sizes and sorted(rec["tokens"]) == ALL21
    assert rec["train_tokens"] == 17 * BIG and rec["train_tokens_ok"] is True
    # (b) reserved_files.json: the 17 training files by name, the 3 reserved with their SHA-256
    spec = json.loads(TC.reserved_json_local().read_text())
    assert spec["train_files"] == TRAIN17
    assert spec["reserved"] == [dict(name=n, sha256=C.sha256_file(TC.reserved_dir() / n)) for n in TC.RESERVED]
    assert [r["sha256"] for r in spec["reserved"]] == [hashlib.sha256(shard(fetch.sizes[n], n)).hexdigest()
                                                       for n in TC.RESERVED]
    assert rec["reserved"] == spec and rec["reserved_files_sha256"] == C.sha256_file(TC.reserved_json_local())
    # (c) the 3 reserved files out of the training folder; Drive's reserved_files.json is the local one
    assert sorted(p.name for p in TC.reserved_dir().iterdir()) == TC.RESERVED
    assert sorted(p.name for p in TC.data_dir().iterdir()) == sorted(["fineweb_val_000000.bin"] + TRAIN17)
    shared = TC.data_drive() / "reserved_files.json"
    assert shared.read_bytes() == TC.reserved_json_local().read_bytes()
    # test 4 ran in its own process on these files; its result is the record's test4
    t4 = rec["test4"]
    assert t4["passed"] is True and {k: v["passed"] for k, v in t4["tests"].items()} == dict(a=True, b=True, c=True)
    assert t4["tests"]["a"]["tokens"] == 2 * 524288 and t4["tests"]["c"]["train_files"] == TRAIN17
    assert t4["tests"]["b"]["first_file"] == "fineweb_train_000009.bin"
    assert t4["tests"]["b"]["first_token"] == int.from_bytes(shard(BIG, "fineweb_train_000009.bin")[1024:1026],
                                                             "little")
    assert fetch_calls(fetch) == [dict(present=[], made=list(fetch.sizes))]
    assert R.setup_problems(env.drive) == []
    # (e) setup again in the same runtime: the reserved files go back before the fetch, then the same file
    first = TC.reserved_json_local().read_bytes()
    rec2 = R.setup(env.drive)
    assert rec2["status"] == "complete" and rec2["record_id"] == "exp07-todo1-setup_a100_a2", rec2.get("traceback")
    assert rec2["steps"][0] == dict(step="reserved files moved back for the fetch", files=TC.RESERVED)
    assert fetch_calls(fetch)[1] == dict(present=ALL21, made=[])
    assert TC.reserved_json_local().read_bytes() == first == shared.read_bytes()
    assert rec2["reserved_files_sha256"] == rec["reserved_files_sha256"] and rec2["test4"]["passed"] is True
    assert sorted(p.name for p in TC.reserved_dir().iterdir()) == TC.RESERVED
    assert R.setup_problems(env.drive) == []
    # (f) Drive's reserved_files.json with other bytes: failed, and nothing starts on it
    shared.write_text(first.decode() + " ")
    rec3 = R.setup(env.drive)
    assert rec3["status"] == "failed" and rec3["error"] == f"ToolError: {shared} differs from this runtime's " \
                                                          "reserved_files.json"
    assert "test4" not in rec3 and C.read_json(Path(env.drive) / rec3["record_id"] / "record.json") == rec3
    assert R.setup_problems(env.drive)


def test_11_setup_fails_below_the_minimum(tmp_path, monkeypatch):
    """(d): the 17 files' sum below the minimum."""
    env = fake_env(monkeypatch, tmp_path)
    fake_fetch(monkeypatch, tmp_path, 2000)
    monkeypatch.setattr(TC, "MIN_TRAIN_TOKENS", 17 * 2000 + 1)
    R.session_begin(env.drive, "25", "2026-12-23T09:00:00-05:00")
    rec = R.setup(env.drive)
    assert rec["status"] == "failed" and rec["train_tokens"] == 34000 and rec["train_tokens_ok"] is False
    assert rec["error"] == "ToolError: the 17 training files hold 34000 tokens, fewer than 34001"
    assert not (TC.data_drive() / "reserved_files.json").exists() and not TC.reserved_dir().exists()
    assert R.setup_problems(env.drive) == [f"{TC.reserved_json_local()} does not exist: run setup in this runtime"]


def test_11_setup_whose_test_4_fails_is_complete_and_start_refuses(tmp_path, monkeypatch):
    """Files too short for test 4 (a): its process ends with DataExhausted and writes nothing, so setup records
    passed False with the error (status complete as before) and the check before start refuses (sec. 1.5)."""
    env = fake_env(monkeypatch, tmp_path)
    fake_fetch(monkeypatch, tmp_path, 2000)
    R.session_begin(env.drive, "25", "2026-12-23T09:00:00-05:00")
    rec = R.setup(env.drive)
    assert rec["status"] == "complete" and rec["test4"]["passed"] is False
    assert set(rec["test4"]) == {"passed", "error"} and "DataExhausted" in rec["test4"]["error"]
    assert R.setup_problems(env.drive) == [
        f"test 4 did not pass in this machine's last complete setup record ({rec['record_id']}): nothing starts until "
        "a setup here passes it (todo1.md テスト4)"]
    with pytest.raises(C.Refused, match=r"^setup: test 4 did not pass"):
        R.start(SimpleNamespace(drive=None, item="gpucheck_a100", units_now="24", drop=None))
    assert no_starts(env)
    assert R.main(["setup"]) == 1  # its command line says so too
