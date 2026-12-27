"""exp07 part 15b (commit 35, the request of 2026-12-26, sec. 8.1 items 3 and 7): todo5_run's figa and figb.
Figure A's child is a stand-in that copies todo5_figa's real output on the part 15a world (made once per session);
Figure B's child is todo5_figb itself, on the part 15a world's made-up estimates. Every number is made up.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part15b_env import (A100, C, GB, R5, SLOW, TC, appendix, env5, figa_template, finish,  # noqa: E402,F401
                                    flags_of, items, put_setup, required, run5, write_estimates, write_json)
from test_exp07_part15a_world import fake_materials, write_estimate, FE, I5  # noqa: E402


def cpu_env(monkeypatch, tmp_path, figa_template, **kw):
    ns = env5(monkeypatch, tmp_path, figa_template=figa_template, **kw)
    put_setup(ns, "cpu")
    return ns


def figa_folders(ns):
    return R5.analysis_folders(ns.t5, "figA")


def assert_refused(ns, code, out, text, step):
    assert code == R5.EXIT_REFUSED and text in out, out
    it = items(ns)[-1]
    assert it["refused"] == step and text in it["reason"], it


# ----------------------------------------------------------------------------- 3. figa

@SLOW
def test_3_figa_refuses_without_productions_passed_summary_or_with_its_session_open(monkeypatch, tmp_path,
                                                                                     figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template, prod_summary=False)
    code, out = run5("figa", "--units-now", "299")
    assert_refused(ns, code, out, "production's summary todo4/check/todo4_<UTC>.json is not there", "session")
    write_json(ns.todo4 / "check" / "todo4_20261226T000000Z.json", dict(all_passed=True))
    write_json(ns.todo4 / "check" / "todo4_20261226T000001Z.json", dict(all_passed=False))  # the newest one counts
    code, out = run5("figa", "--units-now", "298")
    assert_refused(ns, code, out, "all_passed is not true", "session")
    (ns.todo4 / "check" / "todo4_20261226T000001Z.json").unlink()
    sid = "20261226T000000Z"
    TC.drive_write(TC.session_path(ns.todo4, sid), C.json_text(dict(session_id=sid, readings=[], purchases=[],
                                                                     closed=False)), create=True)
    code, out = run5("figa", "--units-now", "297")
    assert_refused(ns, code, out, "a production (todo4) session is open", "session")
    assert figa_folders(ns) == []


@SLOW
def test_3_figa_refuses_when_drives_usage_is_at_the_limit_or_unreadable(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    ns.usage = 350 * GB
    code, out = run5("figa", "--units-now", "299")
    assert_refused(ns, code, out, "is 350000000000 bytes or more", "drive")
    assert "Driveの使用量：上限以上" in out
    ns.usage, ns.quota_error = 2000, "made-up quota failure"
    code, out = run5("figa", "--units-now", "298")
    assert_refused(ns, code, out, "could not be read", "drive")
    assert "Driveの使用量：読めない" in out and "made-up quota failure" not in out
    assert figa_folders(ns) == [] and not R5.figa_root(ns.t5).exists()


@SLOW
def test_3_figa_runs_twice_compares_and_is_refused_a_second_time(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    code, out = run5("figa", "--units-now", "299")
    assert code == 0, out
    (folder,) = figa_folders(ns)
    rr = json.loads((folder / "run_record.json").read_text())
    man = json.loads((folder / "out" / "manifest.json").read_text())
    assert rr["exit_code"] == 0 and rr["comparison"]["same"] is True and rr["comparison"]["n_outputs"] == \
        len(man["outputs"])
    assert rr["manifest_sha256"] == C.sha256_file(folder / "out" / "manifest.json")
    assert rr["second_run"]["exit_code"] == 0 and not Path(rr["second_run"]["out"]).exists()  # the rerun is removed
    assert sorted(p.name for p in folder.iterdir()) == ["out", "run1.stderr.txt", "run1.stdout.txt", "run2.stderr.txt",
                                                        "run2.stdout.txt", "run_record.json"]
    assert rr["boot_id"] == "boot-1" and rr["runtime_id"] == C.runtime_id() and rr["versions"]["torch"]
    assert rr["tool_sha256"]["todo5_figa.py"] == C.sha256_file(R5.FIGA_PY)
    sess = R5.current_session(ns.t5)
    cut = [r for r in sess["readings"] if r["kind"] == "analysis_start"]
    assert len(cut) == 1 and cut[0]["folder"] == f"figA/{folder.name}" and cut[0]["cost_record"] == rr["cost_record"]
    cost = json.loads((R5.cost_root(ns.t5) / rr["cost_record"]).read_text())
    assert cost["starts"] == dict(folder=f"figA/{folder.name}") and cost["passed"] is True
    code, out = run5("figa", "--units-now", "298")
    assert_refused(ns, code, out, "Figure A's analysis exists already", "session")
    assert len(figa_folders(ns)) == 1


@SLOW
def test_3_a_failing_child_is_figa_failed(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    monkeypatch.setenv("EXP07_TEST_FIGA_MODE", "fail")
    code, out = run5("figa", "--units-now", "299")
    assert code == 1 and "相談の印" in out and "失敗" in out
    (folder,) = figa_folders(ns)
    rr = json.loads((folder / "run_record.json").read_text())
    assert rr["exit_code"] == 1 and rr["second_run"] is None
    assert [f["kind"] for f in flags_of(ns)] == ["figa_failed"]
    assert "made-up failure" in (folder / "run1.stderr.txt").read_text() and "made-up failure" not in out
    assert R5.newest_analysis(ns.t5, "figA") is None


@SLOW
def test_3_two_runs_that_differ_are_figa_not_reproducible(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    monkeypatch.setenv("EXP07_TEST_FIGA_MODE", "differ")
    code, out = run5("figa", "--units-now", "299")
    assert code == 1 and "2回の走らせが同じでない" in out
    (folder,) = figa_folders(ns)
    rr = json.loads((folder / "run_record.json").read_text())
    assert rr["exit_code"] == 0 and rr["comparison"]["same"] is False and len(rr["comparison"]["differ"]) == 1
    assert [f["kind"] for f in flags_of(ns)] == ["figa_not_reproducible"]
    assert R5.newest_analysis(ns.t5, "figA") is None  # not an analysis that exists (2.5)


# ----------------------------------------------------------------------------- 7. figb

def put_figa(ns, template):
    """An existing Figure A analysis made of todo5_figa's real output (its run_record as figa writes it)."""
    folder = R5.new_folder(R5.figa_root(ns.t5))
    shutil.copytree(template, folder / "out")
    write_json(folder / "run_record.json", dict(format=R5.RUN_RECORD_FORMAT, exit_code=0, comparison=dict(same=True),
                                                manifest_sha256=C.sha256_file(folder / "out" / "manifest.json"),
                                                started_at=C.iso(), boot_id="boot-other", versions={}))
    return folder


def figb_folders(ns):
    return R5.analysis_folders(ns.t5, "figB")


@SLOW
def test_7_figb_waits_for_its_runs_and_refuses_on_drives_usage(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    code, out = run5("figb", "--scope", "line3", "--units-now", "299")
    assert_refused(ns, code, out, "Figure A's analysis is not there yet", "session")
    put_figa(ns, figa_template)
    req = required(ns)
    finish(ns, [req[0]])
    code, out = run5("figb", "--scope", "line3", "--units-now", "298")
    assert_refused(ns, code, out, "waits for the required runs (1) and (2)", "session")
    finish(ns, [req[1]])
    code, out = run5("figb", "--scope", "all", "--units-now", "297")
    assert_refused(ns, code, out, "waits for the required runs (1) to (5)", "session")
    ns.usage = 351 * GB
    code, out = run5("figb", "--scope", "line3", "--units-now", "296")
    assert_refused(ns, code, out, "bytes or more", "drive")
    ns.usage, ns.quota_error = 2000, "made-up"
    code, out = run5("figb", "--scope", "line3", "--units-now", "295")
    assert_refused(ns, code, out, "could not be read", "drive")
    assert figb_folders(ns) == []
    ns.quota_error = None
    code, out = run5("figb", "--scope", "line3", "--units-now", "294")
    assert code == 0, out
    (folder,) = figb_folders(ns)
    rr = json.loads((folder / "run_record.json").read_text())
    assert rr["scope"] == "line3" and rr["comparison"]["same"] is True and "compare_line3" not in rr
    assert R5.newest_analysis(ns.t5, "figB", "line3") == folder


@SLOW
def test_7_all_runs_compare_line3_and_records_it(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    put_figa(ns, figa_template)
    req = required(ns)
    finish(ns, req[:2])
    assert run5("figb", "--scope", "line3", "--units-now", "299")[0] == 0
    finish(ns, req[2:])
    code, out = run5("figb", "--scope", "all", "--units-now", "298")
    assert code == 0, out
    assert "線3の分との比べ：合格" in out
    folder = R5.newest_analysis(ns.t5, "figB", "all")
    rr = json.loads((folder / "run_record.json").read_text())
    c3 = json.loads((folder / "compare_line3.json").read_text())
    assert c3["passed"] is True and rr["compare_line3"]["passed"] is True and rr["compare_line3"]["result"] == "合格"
    assert rr["compare_line3"]["sha256"] == C.sha256_file(folder / "compare_line3.json")
    assert rr["compare_line3"]["line3"] == R5.newest_analysis(ns.t5, "figB", "line3").name
    assert flags_of(ns) == []
    man = json.loads((folder / "out" / "manifest.json").read_text())
    assert R5.figb_current(ns.t5, folder) == [] and man["scope"] == "all"


@SLOW
def test_7_a_line3_part_that_differs_is_figb_line3_differs(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    put_figa(ns, figa_template)
    req = required(ns)
    finish(ns, req[:2])
    assert run5("figb", "--scope", "line3", "--units-now", "299")[0] == 0
    finish(ns, req[2:])
    # run (2)'s first point estimated again with other made-up numbers: the line 3 part of all is not line3's
    rid = req[1]["run_id"]
    rd = I5.run_dir(ns.root, rid)
    cfg = json.loads((rd / "config.json").read_text())["run"]
    c = I5.run_checkpoints(rd)["included"][0]
    prefix = R5.estimates_root(ns.t5) / rid / f"step{c['step']:07d}"
    for p in prefix.parent.glob(prefix.name + ".*"):
        p.unlink()
    write_estimate(prefix, fake_materials(cfg["polar"], cfg["mu"], c["step"], cfg["batch_tokens"], rid, seed=99),
                   dict(run_id=rid, step=c["step"], tokens=c["tokens"], ckpt_sha256=c["sha256"], K=c["step"] + 1,
                        kappa_w=FE.kappa_w(cfg["mu"], c["step"] + 1), val_raw=FE.val_losses(rd / "val.jsonl", c["step"]),
                        role="required", kinds=c["kinds"]))
    code, out = run5("figb", "--scope", "all", "--units-now", "298")
    assert code == 1 and "線3の分との比べ：合わない" in out, out
    folder = sorted(figb_folders(ns))[-1]
    c3 = json.loads((folder / "compare_line3.json").read_text())
    assert c3["passed"] is False and c3["differ"]
    assert [f["kind"] for f in flags_of(ns)] == ["figb_line3_differs"]
    assert json.loads((folder / "run_record.json").read_text())["compare_line3"]["passed"] is False


@SLOW
def test_7_a_line3_output_of_another_tool_is_a_flag_without_comparison(monkeypatch, tmp_path, figa_template):
    ns = cpu_env(monkeypatch, tmp_path, figa_template)
    put_figa(ns, figa_template)
    req = required(ns)
    finish(ns, req[:2])
    assert run5("figb", "--scope", "line3", "--units-now", "299")[0] == 0
    line3 = R5.newest_analysis(ns.t5, "figB", "line3")
    man = json.loads((line3 / "out" / "manifest.json").read_text())
    man["tool"]["todo5_figb_sha256"] = "0" * 64  # as if made by an earlier todo5_figb
    C.write_checked(line3 / "out" / "manifest.json", C.json_text(man))
    rr = json.loads((line3 / "run_record.json").read_text())
    rr["manifest_sha256"] = C.sha256_file(line3 / "out" / "manifest.json")
    C.write_checked(line3 / "run_record.json", C.json_text(rr))
    finish(ns, req[2:])
    code, out = run5("figb", "--scope", "all", "--units-now", "298")
    assert code == 1 and "道具が違う（比べない）" in out
    folder = R5.newest_analysis(ns.t5, "figB", "all")
    assert not (folder / "compare_line3.json").exists()
    assert json.loads((folder / "run_record.json").read_text())["compare_line3"]["compared"] is False
    assert [f["kind"] for f in flags_of(ns)] == ["figb_line3_differs"]
