"""exp07 part 19b (commit 45, the request of 2026-12-27, sec. 8.1): test 18 (end to end in a small world: adaptive
only, n 1), and on the world it leaves tests 13 (the analysis), 14 (the summary's criteria 1 to 7), 16 (the screen)
and 17 (drivecheck and finish-check). CPU only, no GPU, no network, nothing uploaded (a made-up wandb module); the
training is part 19a's real small training, the numbers made up.

The world, built once for the module: session and `setup --cpu` on runtime 1, the gate, the gate to W&B, `setup` and
the GPU tests t1 to t4, `next`, `start l3_adapt_s1` and `watch`; when a time-written state is on Drive the runtime is
lost (its supervisor and child killed, its local files set aside), and on runtime 2 the trial is classified
interrupted, resumed through select and watched to its end, which ends the runs (seed 1 unreached: `next` says done);
on runtime 3 (CPU) `analyze`; W&B; on runtime 4 drivecheck, W&B again, and the summary.
"""
import contextlib
import io
import json
import re
import shutil
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_exp07_part19b_env import (CK, PL, R6, SLOW, TC, U6, W18, W19, C, env6,  # noqa: E402,F401
                                    exp07_full_float32_module, exp07_full_float32_test, exp07_process_state_module,
                                    exp07_process_state_test, flags_of, kill_tree, ledger, new_runtime, pid_of, run6,
                                    small_spec, wait_ended)
from test_exp07_part19b_gate import SILENT, FakeArtifact, FakeRun, FakeSettings  # noqa: E402

pytestmark = SLOW
S1 = "l3_adapt_s1"
RID = "exp07-todo6-l3_adapt_s1_a100_a1"
TOKEN_CAP = 3_000
B_CAP = 128
SPEED = "300"  # --state-every-minutes 30 is a time-written state every 6 seconds


def fake_wandb(mp, store):
    mod = types.ModuleType("wandb")
    mod.init = lambda **kw: FakeRun(store, **kw)
    mod.Artifact = FakeArtifact
    mod.Settings = FakeSettings
    mp.setitem(sys.modules, "wandb", mod)


def upload(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = U6.main(list(args))
    return code, out.getvalue()


def check():
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), W19.small_sizes():
        code = CK.main([])
    folder = R6.sub(W.ns.t6, "check")
    return code, out.getvalue(), C.read_json(sorted(folder.glob("todo6_*.json"))[-1])


def summary():
    """In part 19a's sizes, as the training ran (criterion 4 recomputes the decisions with todo6_rules)."""
    with W19.small_sizes():
        return CK.summarize(W.ns.root, W.ns.t6)


def failing(res):
    return sorted(k for k, v in res["criteria"].items() if v["passed"] is False)


W = types.SimpleNamespace()


@pytest.fixture(scope="module")
def world(tmp_path_factory, exp07_full_float32_module, exp07_process_state_module):  # noqa: F811
    tmp = tmp_path_factory.mktemp("e2e")
    screen = []

    def go(*args):
        code, text = run6(*args)
        screen.append(text)
        return code, text

    with pytest.MonkeyPatch.context() as mp:
        ns = env6(mp, tmp, gpu="")
        W.ns, W.mp, W.screen = ns, mp, screen
        store = []
        fake_wandb(mp, store)
        mp.setenv("EXP07_TEST_STATE_SPEED", SPEED)
        mp.setattr(PL, "run_spec", small_spec(ns, token_cap=TOKEN_CAP, b_cap=B_CAP))
        # runtime 1: the gate on the CPU, then the GPU
        assert go("setup", "--cpu")[0] == 0
        code, text = go("gate")
        assert code == 0, text
        code, text = upload("--only", "gate")
        assert code == 0, text
        screen.append(text)
        mp.setenv("EXP07_FAKE_GPU", "NVIDIA A100-SXM4-40GB")
        ns.gpu = "NVIDIA A100-SXM4-40GB"
        assert go("setup")[0] == 0
        for t in R6.TESTS:
            code, text = go("gputest", t)
            assert code == 0, text
        W.next1 = go("next")[1]
        code, text = go("start", S1)
        assert code == 0, text
        W.pid1 = pid = pid_of(text)
        drive_run = R6.runs_root(ns.t6) / RID
        t0 = time.time()
        while time.time() - t0 < 600:
            rows = C.read_jsonl(drive_run / "state_index.jsonl") if (drive_run / "state_index.jsonl").is_file() else []
            if any(r.get("slot") and r.get("trigger") == "minutes" for r in rows) and \
                    (drive_run / "resume").is_dir() and any((drive_run / "resume").iterdir()):
                break
            if C.read_json(R6.local_pdir(pid) / "process.json")["status"] == "ended":
                raise AssertionError("the trial ended before a time-written state: TOKEN_CAP too small")
            time.sleep(0.2)
        else:
            raise AssertionError("no time-written state on Drive")
        time.sleep(1.0)
        sup = C.read_json(R6.local_pdir(pid) / "supervisor.json")
        kill_tree(sup["supervisor_pid"])
        kill_tree(sup["child"]["pid"])
        time.sleep(0.5)
        # runtime 2: classify, resume, watch to the end
        new_runtime(mp, ns, "boot-2")
        code, text = go("classify", "--run", S1)
        assert code == R6.EXIT_REFUSED  # the heartbeat is too recent: classify waits
        W.classified = R6.classify(ns.t6, S1, now=time.time() + 700)
        assert go("setup")[0] == 0
        W.next2 = go("next")[1]
        code, text = go("start", S1)
        assert code == 0, text
        W.pid2 = pid_of(text)
        code, text = go("watch", "--run", S1)
        assert code == 0, text
        W.sup2 = wait_ended(W.pid2)
        W.next3 = go("next")[1]
        W.finish2 = go("finish-check")
        # runtime 3, CPU: the analysis and W&B
        mp.setenv("EXP07_FAKE_GPU", "")
        ns.gpu = ""
        new_runtime(mp, ns, "boot-3")
        assert go("setup", "--cpu")[0] == 0
        W.analyze = go("analyze")
        code, text = upload()
        assert code == 0, text
        screen.append(text)
        # runtime 4, CPU: drivecheck, W&B, the summary
        new_runtime(mp, ns, "boot-4")
        W.drivecheck = go("drivecheck")
        code, text = upload()
        assert code == 0, text
        screen.append(text)
        W.check = check()
        screen.append(W.check[1])
        W.store = store
        yield W


# ============================================================================= test 18: end to end

def test_18_end_to_end(world):
    ns = W.ns
    assert f"次のrun：start {S1}（試行 1）" in W.next1
    assert W.classified == ("interrupted", "interrupted")
    assert f"start {S1}（試行 1 の再開）" in W.next2
    led = ledger(ns, RID)
    assert led["status"] == "unreached" and len(led["segments"]) == 2 and led["resumes"][0]["reopened_from"] == \
        "interrupted"
    assert W.sup2["status"] == "unreached"
    args = W.sup2["child"]["args"]
    assert "--resume-from-slots" in args and args[args.index("--state-every-minutes") + 1] == "30"
    rows = C.read_jsonl(R6.runs_root(ns.t6) / RID / "state_index.jsonl")
    assert any(r.get("trigger") == "minutes" for r in rows) and any(r.get("kind") == "blank" for r in rows)
    assert (R6.runs_root(ns.t6) / RID / "config.resume1.json").is_file()
    assert "図Cのrunは全部終わった" in W.next3 and "analyze" in W.next3
    assert W.finish2[0] == 0 and W.finish2[1].strip().splitlines()[-1] == "OK"
    assert W.analyze[0] == 0, W.analyze[1]
    assert W.drivecheck[0] == 0, W.drivecheck[1]
    assert "drivecheck: 全部合う" in W.drivecheck[1]
    code, text, res = W.check
    assert code == 0 and res["all_passed"] is True, json.dumps(res["criteria"], default=str)[:3000]
    assert [k for k, v in res["criteria"].items() if v["passed"] is not True] == []
    assert flags_of(ns) == []
    assert len(R6.trash_readings(ns.t6)) == 1 and ns.trash_calls == [RID]
    names = [r.kw["name"] for r in W.store]
    assert RID in names and len(names) == len(set(names))


# ============================================================================= test 13: the analysis

def test_13_the_analysis_from_the_records(world):
    ns = W.ns
    folder = R6.newest_analysis(ns.t6)
    rr = C.read_json(folder / "run_record.json")
    assert rr["exit_code"] == 0 and rr["comparison"]["same"] is True and rr["runs_sha256"] == C.sha256_file(
        folder / "runs.json")
    doc = C.read_json(folder / "runs.json")
    assert doc["gpu_names"] == {RID: ["NVIDIA A100-SXM4-40GB"]} or "NVIDIA A100-SXM4-40GB" in json.dumps(doc)
    assert doc["stopped_at_cap"] is False
    assert (folder / "out" / "manifest.json").is_file() and (folder / "out" / "figC_runs_copy.json").read_bytes() == \
        (folder / "runs.json").read_bytes()
    assert f"図Cの解析：完了、2回の走らせは同じ（analysis/{folder.name}/）" in W.analyze[1]


# ============================================================================= test 16: the screen

def test_16_the_screen_shows_no_value_and_no_file_of_a_run(world):
    text = re.sub(r"[0-9a-f]{16,}", "<hex>", "\n".join(W.screen))  # SHA-256s, commits and ids
    spec = W19.spec(W.ns.data, arm="adapt", seed=1, attempt=1, token_cap=TOKEN_CAP, B_cap=B_CAP)
    for word in ("loss", "target", "batch", "estimate:", "scale", "branch", "tokens", "step0", "B_cap", "c3",
                 "run_adaptive_only", "action", "n=", "seconds", "units"):
        assert not re.search(rf"(?<![a-z0-9_]){re.escape(word)}", text.lower()), word
    for v in (str(W18.L_STAR), str(TOKEN_CAP), f"{TOKEN_CAP:,}", str(spec["B_cap"]), str(spec["c3"])):
        assert not re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", text), v
    assert not re.search(rf"runs/{RID}/\S", text)  # no file name under a run's folder
    assert "step" not in re.sub(r"[0-9a-f]{64}", "", text).lower()
    assert "時間：ok" in text
    assert W.store and all(r.kw["settings"].kw == SILENT for r in W.store)  # wandb's own lines stay off the screen


# ============================================================================= test 14: the summary

@contextlib.contextmanager
def changed(path, new_bytes):
    path = Path(path)
    old = path.read_bytes()
    path.write_bytes(new_bytes)
    try:
        yield
    finally:
        path.write_bytes(old)


@contextlib.contextmanager
def moved_in(src_text, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src_text)
    try:
        yield
    finally:
        dst.unlink()


def test_14_a_the_full_world_meets_1_to_7(world):
    res = summary()
    assert failing(res) == [] and res["all_passed"] is True
    assert res["criteria"]["1"]["rerun_same"] is True and res["criteria"]["6"]["rerun_same"] is True
    assert res["criteria"]["5"]["trash"].startswith("trash_")


def test_14_b_breaking_each_condition_fails_only_its_criterion(world):
    ns = W.ns
    gate = R6.existing_gate(ns.t6)
    rr_path = gate / "run_record.json"
    rr = C.read_json(rr_path)
    # 1: the gate went to W&B after the first training process
    late = dict(rr, wandb_at="2099-01-01T00:00:00Z")
    with changed(rr_path, C.json_text(late).encode()):
        assert failing(summary()) == ["1"]
    # 2: a GPU test record taken away (its passed made false)
    gt_folder, gt = R6.gputest_records(ns.t6)[0]
    with changed(gt_folder / "run_record.json", C.json_text(dict(gt, passed=False)).encode()):
        assert failing(summary()) == ["2"]
    # 3: a GPU-kind decision after the first training process
    dfolder = R6.sub(ns.t6, "decisions")
    with moved_in(C.json_text(dict(kind="a100", at="2099-01-01T00:00:00Z", gpu_name="x", wandb_status="ok")),
                  dfolder / "gpu_kind_29990101T000000Z.json"):
        res = summary()
        assert "3" in failing(res) and set(failing(res)) <= {"2", "3"}
    # 4: a decision row changed (near_border: recomputed by criterion 4, not one of the summary's keys)
    dec = R6.runs_root(ns.t6) / RID / "decisions.jsonl"
    rows = C.read_jsonl(dec)
    rows[0]["near_border"] = not rows[0]["near_border"]
    with changed(dec, "".join(json.dumps(r) + "\n" for r in rows).encode()):
        assert failing(summary()) == ["4"]
    # 5: a record not on W&B
    led_path = TC.ledger_path(R6.runs_root(ns.t6), RID)
    led = C.read_json(led_path)
    with changed(led_path, C.json_text(dict(led, wandb_status="failed")).encode()):
        assert failing(summary()) == ["5"]
    # 6: runs.json not today's summary
    an = R6.newest_analysis(ns.t6)
    with changed(an / "runs.json", b"{}\n"):
        assert failing(summary()) == ["6"]
    # 7: the time over the cap
    W.mp.setenv("EXP07_TEST_CAP_S", "1")
    try:
        assert failing(summary()) == ["7"]
    finally:
        W.mp.delenv("EXP07_TEST_CAP_S")
    assert failing(summary()) == []


def test_14_c_a_different_tool_is_not_run_again(world, monkeypatch):
    real = CK.tool_now

    def other():
        t = real()
        return dict(t, numpy="0.0.0", sha256=dict(t["sha256"], **{"todo6_rules.py": "0" * 64}))
    monkeypatch.setattr(CK, "tool_now", other)
    res = summary()
    c1 = res["criteria"]["1"]
    assert c1["rerun"] == "版か道具が違うので、もう一度は走らせない" and c1["rerun_same"] is None
    assert {d["item"] for d in c1["differences"]} == {"numpy", "sha256 todo6_rules.py"}
    assert c1["passed"] is True  # reported, not failed


def test_14_d_not_checkable_here_fails_5_and_a_start_after_the_cap_fails_7(world):
    ns = W.ns
    setup = R6.sub(ns.t6, "setup")
    dcs = sorted((r for r in R6.setup_records(ns.t6) if r.get("role") == "drivecheck"), key=lambda r: r["record_id"])
    last = setup / dcs[-1]["record_id"] / "record.json"
    rec = C.read_json(last)
    counts = dict(rec["counts"], not_checkable_here=1)
    with changed(last, C.json_text(dict(rec, counts=counts)).encode()):
        assert failing(summary()) == ["5"]
    cap = R6.sub(ns.t6, "cap")
    with moved_in(C.json_text(dict(at="2000-01-01T00:00:00Z", trials_running=[], wandb_status="ok")),
                  cap / "cap_20000101T000000Z.json"):
        res = summary()
        assert "7" in failing(res) and res["criteria"]["7"]["training_after_cap"]


def test_14_e_do_not_run_judges_only_1_and_5(monkeypatch, tmp_path):
    ns = env6(monkeypatch, tmp_path, statement=None)
    store = []
    fake_wandb(monkeypatch, store)
    assert run6("setup", "--cpu")[0] == 0
    assert run6("gate")[0] == 0
    assert upload()[0] == 0
    res = CK.summarize(ns.root, ns.t6)
    for k in ("2", "3", "4", "6", "7"):
        assert res["criteria"][k] == dict(passed=None, verdict=CK.NOT_RUN)
    assert res["criteria"]["1"]["passed"] is True and res["criteria"]["1"]["time_condition"] == CK.NOT_APPLICABLE
    assert res["criteria"]["5"]["passed"] is False and res["criteria"]["5"]["drivecheck"] == CK.NOT_YET
    new_runtime(monkeypatch, ns, "boot-9")
    assert run6("drivecheck")[0] == 0
    assert upload()[0] == 0
    res = CK.summarize(ns.root, ns.t6)
    assert res["criteria"]["5"]["passed"] is True and res["all_passed"] is True
    assert "走らせない（(d)）" in CK.markdown(res)


# ============================================================================= test 17: drivecheck and finish-check

def test_17_drivecheck_and_finish_check(world):
    ns = W.ns
    targets = R6.drivecheck_targets(ns.root, ns.t6)
    f = next(t for t in targets if t["part"] == "run")
    path = ns.t6 / f["file"]
    with changed(path, path.read_bytes() + b"x"):
        code, text = run6("drivecheck")
        assert code == 1 and f"drivecheck: {S1}: 合わない" in text and "合わないものがある" in text
    rec = sorted(R6.setup_records(ns.t6), key=lambda r: r["record_id"])[-1]
    assert rec["role"] == "drivecheck" and rec["counts"]["mismatch"] == 1
    # the analysis was written from boot-3: there it is not checkable
    keep = ns.boot.read_text()
    ns.boot.write_text("boot-3\n")
    try:
        code, text = run6("drivecheck")
        an = R6.newest_analysis(ns.t6).name
        assert code == 1 and f"drivecheck: analysis/{an}: ここでは確かめられないものがある" in text
        ns.boot.write_text("")
        code, text = run6("drivecheck")
        assert code == R6.EXIT_REFUSED and "boot id cannot be read" in text
    finally:
        ns.boot.write_text(keep)
    # finish-check here: the runtime-4 records have no supervisor; a made-up local supervisor record that differs
    pdir = C.supervisor_root() / "todo6_process_20261227T000000Z"
    pdir.mkdir(parents=True)
    (pdir / "supervisor.json").write_text(C.json_text(dict(status="reached", made="up")))
    try:
        code, text = run6("finish-check")
        assert code == 1 and text.strip().splitlines()[-1] != "OK"
    finally:
        shutil.rmtree(pdir)
    code, text = run6("finish-check")
    assert code == 0 and text.strip().splitlines()[-1] == "OK"


# ============================================================================= test 13 (cont.): failed and differing

def test_13_b_a_failing_and_a_differing_analysis_are_flagged(world):
    ns = W.ns
    assert run6("setup", "--cpu")[0] == 0
    for mode, kind in (("fail", "analysis_failed"), ("differ", "analysis_not_reproducible")):
        W.mp.setenv("EXP07_TEST_AN_MODE", mode)
        time.sleep(1.05)
        code, text = run6("analyze")
        assert code == 1 and "相談の印：" in text
        assert flags_of(ns)[-1]["kind"] == kind
        code, text = run6("analyze")
        assert code == R6.EXIT_REFUSED and "unresolved consult flags" in text
        assert run6("resolve", R6.flags(ns.t6)[-1][0].name, "--note", "talked")[0] == 0
    W.mp.delenv("EXP07_TEST_AN_MODE")
