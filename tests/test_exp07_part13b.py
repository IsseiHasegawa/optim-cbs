"""exp07 part 13b (the part 13 request of 2026-12-24, sec. 3.5): todo3's summary (exp07_todo3_check.py), the W&B upload
(todo3_upload_wandb.py, the upload function replaced: nothing is uploaded), the notebook and the README. CPU only, no
GPU, no network, nothing trained.

The README's part-13 texts are kept here once, as written in the request (sec. 3.4): undo_part13_readme gives back
commit 24's README byte for byte. The README tests of parts 6, 7, 9, 10 and 11b and test 3 of
tests/test_exp07_stage2_results.py import it and undo part 13 first. This file imports no other part's test file but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme, tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme, tests/test_exp07_todo5.py's undo_todo5_readme, tests/test_exp07_part14b_docs.py's undo_part14b_readme,
tests/test_exp07_todo4.py's undo_todo4_readme and tests/test_exp07_stage3_results.py's undo_stage3_readme, which test
4 applies first, in that order (the helpers it shares with part 13a are copied).

文書のテストは部分17で test_exp07_docs.py に移した
"""
import contextlib
import importlib.util
import io
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("todo3_run", "exp07_todo3_run_tool")
K = _load("exp07_todo3_check", "exp07_todo3_check_tool")
U = _load("todo3_upload_wandb", "exp07_todo3_upload_tool")
TC, C, I, RU = M.TC, M.C, M.I, M.RU


# ----------------------------------------------------------------------------- the environment (copied from part 13a)

V3 = ["raw", "ewa0.9:keep", "ewa0.9995:keep"]
CENTERS = {3: 0.02546, 2: 0.036, 1: 0.05091}
REQ = {k: "x" for k in TC.REQUIRED_AT_START}


def summary(*, passed=True, units_used="30"):
    """A made-up stage-2 summary of exp07_todo2_check.summarize's form (tests/test_exp07_part12b.py's, copied)."""
    return dict(made_at="2026-12-25T01:00:00Z", all_passed=passed, units_used=units_used,
                done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]),
                after_sweeps=dict(
                    rule_E=dict(deltas={}, mean="0.001", radius="keep"),
                    recentered={str(line): dict(center=c, mark=None, parabola=None, best=c)
                                for line, c in CENTERS.items()},
                    rule_G=dict(radius="keep", runs=[], top_version="ewa0.9:keep", add_09995=True)),
                rule_F=dict(value=dict(mult=0.5)), rule_H=dict(value=dict(mode="deterministic")),
                polar=dict(record="exp07-todo2-polar_a100_a1", chosen=None, reason="fastest"),
                postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", passed=True)])


def put_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def put_session(folder, sid, start, end, **extra):
    put_json(TC.sessions_dir(folder) / f"{sid}.json", dict(
        session_id=sid, closed=True, purchases=[], items=[], gpu_kind=extra.pop("gpu_kind", "a100"),
        readings=[dict(kind="start", units=start, epoch=1.0), dict(kind="end", units=end, epoch=2.0)], **extra))


def put_ledger(drive, rid, status, **extra):
    led = dict(REQ, run_id=rid, status=status, heartbeats=[], segments=[dict(process_id="p0")],
               wandb_status="ok", wandb_url=f"https://wandb.ai/x/y/runs/{rid}", wandb_error=None)
    led.update(extra)
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(led))
    return led


def put_end(drive, rid, status="complete"):
    put_json(Path(drive) / rid / "end.json", dict(run_id=rid, status=status))


def target_rid(line, att=1):
    return I.run_id(I.unit_name("target", line, CENTERS[line]), att)


def sc_rid(tag, att=1):
    return I.run_id(M.sc_unit(tag), att)


def loss_at(step, line, i):
    return 3.4 + 0.05 * (3 - line) + 6.5 * math.exp(-step / 90) + 0.002 * i


def put_target_records(drive):
    for line in (3, 2, 1):
        rid = target_rid(line)
        folder = drive / rid
        rows = []
        for s in (0,) + I.COARSE_STEPS + (I.STEPS,):
            kinds = ["final"] if s == I.STEPS else (["initial"] if s == 0 else ["grid"])
            rows.append(dict(step=s, kinds=kinds, subset_m=4, train_time_s=0.5 * s * (1.2 if line == 1 else 1),
                             versions={v: dict(loss=loss_at(s, line, i)) for i, v in enumerate(V3)}))
        for s in I.FULL_RAW_STEPS + (I.STEPS,):
            vs = V3 if s == I.STEPS else ["raw"]
            rows.append(dict(step=s, kinds=["extra"], subset_m=1, versions={v: dict(
                loss=loss_at(s, line, i), class_sums=[(loss_at(s, line, i) + 0.0001 * r) * 1280 * 1024
                                                      for r in range(8)]) for i, v in enumerate(vs)}))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        put_json(folder / "config.json", dict(ewa=dict(versions=V3), val=dict(class_seqs=1280),
                                              model=dict(seq_len=1024)))
        put_end(drive, rid)
        put_ledger(drive, rid, "complete", role="target", stage2_summary=dict(file="todo2_20261224T213000Z.json",
                                                                              sha256="s"))


def put_record(drive, role, gpu, k, **fields):
    rid = f"{I.PREFIX}{role}_{gpu}_a{k}"
    rec = dict(record_id=rid, role=role, gpu=gpu, attempt=k, experiment="exp07", status="complete",
               at=f"2026-12-25T1{k}:00:00Z", wandb_status="ok", wandb_url=f"https://wandb.ai/x/y/runs/{rid}")
    rec.update(fields)
    put_json(Path(drive) / rid / "record.json", rec)
    return rec


def fake_env(mp, tmp_path, boot="boot-cpu"):
    content = tmp_path / "content"
    (content / "drive" / "MyDrive").mkdir(parents=True)
    (content / "drive" / ".exp07_test_mounted").write_text("")
    bootf = tmp_path / "boot_id"
    bootf.write_text(boot + "\n")
    mp.setenv("EXP07_TEST", "1")
    mp.setenv("EXP07_CONTENT", str(content))
    mp.setenv("EXP07_BOOT_ID_FILE", str(bootf))
    mp.setenv("EXP07_NVIDIA_SMI", str(tmp_path / "no-nvidia-smi"))
    mp.setattr(I, "EWA_TAUS_BASE", [0.9])
    drive = M.default_drive()
    drive.mkdir(parents=True)
    return SimpleNamespace(content=content, drive=drive)


def passing_records(env, *, stage2="52.5", stage3_end="82.5"):
    """Every record of a stage 3 that passes: the summary, the units (stage 2's and stage 3's together exactly 70 with
    the defaults), the target runs and the decisions, statecheck's two runs, its wait and records, setup and the
    drivecheck, all on W&B."""
    drive = env.drive
    put_json(M.todo2_drive() / "check" / "todo2_20261224T213000Z.json", summary())
    put_session(M.todo2_drive(), "20261224T235053Z", "200", str(Decimal("200") - Decimal(stage2)))
    put_session(drive, "20261225T140000Z", "100", stage3_end)
    put_target_records(drive)
    for tag in I.STATECHECK_TAGS:
        put_end(drive, sc_rid(tag))
        put_ledger(drive, sc_rid(tag), "complete", role="statecheck")
    put_json(M.statecheck_dir(drive) / f"wait_{sc_rid('r')}_20261225T143000Z.json",
             dict(run_id=sc_rid("r"), matched=True, seconds=42.0, reads=5, file=f"wait_{sc_rid('r')}_20261225T143000Z.json",
                  epoch=1.0))
    all5 = {str(n): True for n in range(1, 6)}
    put_record(drive, "setup", "a100", 1, stage2=dict(file="todo2_20261224T213000Z.json", sha256="s"))
    put_record(drive, "statecheck", "a100", 1, kind="judge", criteria=dict(all5, **{"5": None}))
    put_record(drive, "statecheck", "a100", 2, kind="trash", criteria=all5,
               usage_in_drive_trash=dict(diff=0))
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert M.decisions_command(drive) == 0, err.getvalue()
    assert "decisions/target.json: written" in out.getvalue()
    runs = M.stage3_runs(drive)
    assert len(runs) == 5
    put_record(drive, "drivecheck", "cpu", 1, runs=runs, runs_checked=runs, runs_not_checkable=[],
               per_run={r: dict(files=3, match=True) for r in runs}, checked_all_match=True, every_run_checked=True,
               files=[dict(run_id=r, file="end.json", result="match") for r in runs])
    return runs


def write_check(drive):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert K.main(["--drive", str(drive)]) == 0
    text = out.getvalue()
    base = re.search(r"written: (\S+)\.json and", text).group(1)
    return json.loads(Path(base + ".json").read_text()), Path(base + ".md").read_text(), base


# ----------------------------------------------------------------------------- test 1: the summary

def test_01_a_the_summary_passes_every_criterion_with_units_exactly_70(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    runs = passing_records(env)
    res, md, base = write_check(env.drive)
    assert res["all_passed"] is True, json.dumps(res["criteria"], indent=1, default=str)
    assert [res["criteria"][str(n)]["passed"] for n in range(1, 7)] == [True] * 6
    assert res["units_used"] == dict(stage2="52.5", stage3="17.5", total="70.0", limit="70", passed=True)
    assert res["criteria"]["2"]["target_file"] and res["criteria"]["2"]["common_tokens_file"]
    assert res["decisions"]["target_same"] is True and res["decisions"]["common_tokens_same"] is True
    assert res["criteria"]["3"] == dict(passed=True, rule_F_1=True, rule_F_2=True)
    assert res["criteria"]["4"]["record"] == "exp07-todo3-statecheck_a100_a2"
    assert res["statecheck"]["waits"][0]["matched"] is True and res["blank_failures"] == []
    assert sorted(res["wandb"]) == sorted(runs + ["exp07-todo3-setup_a100_a1", "exp07-todo3-statecheck_a100_a1",
                                                  "exp07-todo3-statecheck_a100_a2", "exp07-todo3-drivecheck_cpu_a1"])
    assert base.startswith(str(env.drive / "check" / "todo3_")) and "すべて満たす: True" in md
    assert "$L^*$" in md and "$T_c$" in md
    # a second summary is a new file
    res2, _, base2 = write_check(env.drive)
    assert base2 != base and Path(base + ".json").exists()


def test_01_b_units_over_70_fail_criterion_5(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    passing_records(env, stage3_end="82.49")  # 52.5 + 17.51 = 70.01
    res, md, _ = write_check(env.drive)
    assert res["criteria"]["5"] == dict(passed=False, used="70.01", limit="70") and res["all_passed"] is False
    assert [res["criteria"][str(n)]["passed"] for n in (1, 2, 3, 4, 6)] == [True] * 5


def test_01_c_one_record_without_wandb_fails_criterion_6(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    passing_records(env)
    rec_path = env.drive / "exp07-todo3-setup_a100_a1" / "record.json"
    rec = json.loads(rec_path.read_text())
    rec.pop("wandb_status")
    put_json(rec_path, rec)
    res, _, _ = write_check(env.drive)
    c6 = res["criteria"]["6"]
    assert c6["passed"] is False and c6["wandb_missing"] == ["exp07-todo3-setup_a100_a1"] and c6["drive"]["passed"]
    assert res["all_passed"] is False
    # an interrupted training run counts too
    put_ledger(env.drive, target_rid(3, 2), "interrupted", wandb_status="not_attempted")
    rec["wandb_status"] = "ok"
    put_json(rec_path, rec)
    res, _, _ = write_check(env.drive)
    assert res["criteria"]["6"]["wandb_missing"] == [target_rid(3, 2)]


def test_01_d_one_run_not_checkable_fails_criterion_6(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    runs = passing_records(env)
    put_record(env.drive, "drivecheck", "a100", 1, runs=runs, runs_checked=runs[1:], runs_not_checkable=runs[:1],
               per_run={r: dict(files=3, match=True) for r in runs[1:]}, checked_all_match=True,
               every_run_checked=False, files=[dict(run_id=r, file="end.json", result="match") for r in runs[1:]],
               at="2026-12-25T20:00:00Z")
    res, _, _ = write_check(env.drive)
    d = res["criteria"]["6"]["drive"]
    assert res["criteria"]["6"]["passed"] is False and d["record"] == "exp07-todo3-drivecheck_a100_a1"
    assert d["not_checked"] == runs[:1] and d["not_checkable"] == runs[:1]
    # a mismatching file in the last record fails it too
    put_record(env.drive, "drivecheck", "cpu", 2, runs=runs, runs_checked=runs, runs_not_checkable=[],
               per_run={r: dict(files=3, match=r != runs[0]) for r in runs}, checked_all_match=False,
               files=[dict(run_id=r, file="end.json", result="match" if r != runs[0] else "mismatch") for r in runs],
               at="2026-12-25T21:00:00Z")
    res, _, _ = write_check(env.drive)
    assert res["criteria"]["6"]["passed"] is False and res["criteria"]["6"]["drive"]["bad"] == [
        f"{runs[0]}/end.json: mismatch"]


def test_01_e_criteria_1_to_4_fail_as_they_should(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    passing_records(env)
    # 4: the last statecheck record lacks criterion 5
    put_record(env.drive, "statecheck", "a100", 3, kind="trash", criteria={**{str(n): True for n in range(1, 5)},
                                                                            "5": False})
    # 2: a decisions file that the records do not give
    path = M.decision_path(env.drive, "target")
    t = json.loads(path.read_text())
    t["value"]["L_star"] = "9.99"
    put_json(path, t)
    # 1: statecheck (r)'s last attempt is not complete
    put_ledger(env.drive, sc_rid("r", 2), "interrupted")
    res, md, _ = write_check(env.drive)
    c = res["criteria"]
    assert c["1"]["passed"] is False and c["1"]["not_complete"] == [f"statecheck (r): {sc_rid('r', 2)} interrupted"]
    assert c["2"]["passed"] is False and c["2"]["target_file"] is False and c["2"]["common_tokens_file"] is True
    assert c["3"]["passed"] is True and c["4"]["passed"] is False and c["4"]["criteria"]["5"] is False
    # 1, 2 and 3: a target run not complete leaves nothing to compute
    (env.drive / target_rid(1) / "end.json").unlink()
    put_ledger(env.drive, target_rid(1), "interrupted")
    res, _, _ = write_check(env.drive)
    assert res["criteria"]["2"]["passed"] is False and res["criteria"]["3"]["passed"] is False
    assert res["decisions"]["computed"] is None and f"target1: {target_rid(1)} interrupted" in \
        res["criteria"]["1"]["not_complete"]


def test_01_f_blank_failures_and_resume_refused_are_shown(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    passing_records(env)
    rid = target_rid(3)
    (env.drive / rid / "state_index.jsonl").write_text(json.dumps(dict(
        kind="blank", step=763, files=[dict(where="mirror", file="resume/state_a.pt", result="ok"),
                                       dict(where="mirror", file="resume/state_b.pt", result="error: OSError()")])) + "\n")
    led = json.loads(TC.ledger_path(env.drive, rid).read_text())
    led["resume_refused"] = [dict(select=dict(chosen=None, slots=[dict(slot="a", ok=False)]), exit_code=2,
                                  process_id="p1")]
    led["resumes"] = [dict(reopened_from="interrupted", select=dict(chosen="b"), process_id="p2")]
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(led))
    res, md, _ = write_check(env.drive)
    assert res["blank_failures"] == [dict(run_id=rid, step=763, files=[
        dict(where="mirror", file="resume/state_b.pt", result="error: OSError()")])]
    att = res["units"][I.unit_name("target", 3, CENTERS[3])]["attempts"][0]
    assert att["resume_refused"][0]["chosen"] is None and att["resumes"][0]["chosen"] == "b"
    assert res["all_passed"] is True  # a blank failure does not change a run's end
    assert "resume/state_b.pt" in md


# ----------------------------------------------------------------------------- test 2: W&B

class FakeRun:
    def __init__(self, kw):
        self.kw, self.step, self.logged = kw, 0, []
        self.summary = {}
        self.url = f"https://wandb.ai/{kw['entity']}/{kw['project']}/runs/{kw['id']}"

    def log(self, row, step):
        self.logged.append((step, row))

    def finish(self):
        pass


def test_02_a_the_upload_writes_the_same_text_to_drives_and_the_local_ledger(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)
    inits = []
    monkeypatch.setattr(U, "wandb_init", lambda **kw: inits.append(FakeRun(kw)) or inits[-1])
    rid = target_rid(3)
    led = dict(REQ, run_id=rid, role="target", status="complete", wandb_status="not_attempted", wandb_url=None,
               test_mode=True)
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(led))
    local = C.supervisor_root() / rid / "ledger.json"
    C.write_checked(local, C.json_text(led))
    (env.drive / rid / "train_loss.jsonl").write_text(json.dumps(dict(step=1, train_loss=9.0, lr_mult=1.0)) + "\n")
    (env.drive / rid / "val.jsonl").write_text(json.dumps(dict(step=0, subset_m=4, kinds=["initial"], seconds=1.0,
                                                              versions={"raw": dict(loss=10.0)})) + "\n")
    rid2 = sc_rid("u")  # no local ledger in this runtime
    TC.drive_write(TC.ledger_path(env.drive, rid2), C.json_text(dict(led, run_id=rid2, role="statecheck")))
    put_record(env.drive, "setup", "a100", 1, wandb_status="not_attempted", wandb_url=None, test_mode=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert U.main(["--drive", str(env.drive)]) == 0
    assert [(r.kw["id"], r.kw["job_type"], r.kw["group"]) for r in inits] == [
        (sc_rid("u"), "statecheck", "exp07-todo3"), (rid, "target", "exp07-todo3"),
        ("exp07-todo3-setup_a100_a1", "setup", "exp07-todo3")]
    assert all(r.kw["entity"] == "hasegawa01-allegheny-college" and r.kw["project"] == "soap-cbs" for r in inits)
    drive_led = TC.ledger_path(env.drive, rid)
    assert drive_led.read_bytes() == local.read_bytes()
    assert json.loads(local.read_text())["wandb_status"] == "ok" and json.loads(local.read_text())["wandb_url"] == \
        inits[1].url
    assert not (C.supervisor_root() / rid2).exists()
    assert json.loads(TC.ledger_path(env.drive, rid2).read_text())["wandb_status"] == "ok"
    assert f"{rid}: the local ledger" in out.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert M.finish_check(env.drive) == 0
    assert out.getvalue().strip() == "OK"
    # a second run skips what is on W&B
    inits.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        assert U.main(["--drive", str(env.drive)]) == 0
    assert inits == []


def test_02_b_a_failed_upload_and_a_running_run(monkeypatch, tmp_path):
    env = fake_env(monkeypatch, tmp_path)

    def fail(**kw):
        raise RuntimeError("no network")
    monkeypatch.setattr(U, "wandb_init", fail)
    rid = target_rid(2)
    led = dict(REQ, run_id=rid, role="target", status="complete", wandb_status="not_attempted", wandb_url=None,
               test_mode=True)
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(led))
    local = C.supervisor_root() / rid / "ledger.json"
    C.write_checked(local, C.json_text(led))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert U.main(["--drive", str(env.drive)]) == 1
    assert json.loads(local.read_text())["wandb_error"] == "RuntimeError: no network"
    assert TC.ledger_path(env.drive, rid).read_bytes() == local.read_bytes()
    TC.drive_write(TC.ledger_path(env.drive, target_rid(1)), C.json_text(dict(led, run_id=target_rid(1),
                                                                              status="running")))
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        assert U.main(["--drive", str(env.drive)]) == 2
    assert "nothing is uploaded until none runs" in err.getvalue()
