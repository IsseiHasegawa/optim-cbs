"""exp07 part 19a (the request of 2026-12-27, sec. 8.1 items 4 and 8): the decision-point estimator process. A real
todo6_estimate.py serve child estimates two decision points in one process (the second after the batch switch), bit
for bit as figb_estimate.run(); made-up children give the failure paths of sec. 2.5 (a failure after ready retried
once in a new process, estimate_failed after two, an end before ready and refused as tool errors, skipped_done at the
second attempt, nonfinite_weights keeping the batch, the time limit). serve's own paths are run in this process.
CPU only, compile off, made-up values. Tests that train are SLOW.
"""
import io
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part19a_world as W  # noqa: E402

T, C, FE, ES, TE, TR = W.T, W.C, W.FE, W.ES, W.TE, W.TR
SLOW = W.SLOW
ANSWER_KEYS = {"kind", "status", "seconds", "gpu_memory", "files", "row_sha256", "reason", "exception_type",
               "exception_where"}

# A made-up estimator: the protocol of todo6_estimate.py serve, its answers from a plan (process number -> the
# actions of its rows); "estimated" writes <prefix>.json with the composites of a real estimate and its
# sha256.json
FAKE_CHILD = r'''
import hashlib, json, os, sys, time
from pathlib import Path
plan = json.loads(Path(os.environ["P19A_PLAN"]).read_text())
counter = Path(os.environ["P19A_PLAN"]).with_suffix(".count")
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
acts = plan["processes"][n - 1]
if acts == "exit_before_ready":
    sys.exit(1)
def say(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(prefix, name, doc):
    f = prefix.with_name(prefix.name + name)
    f.write_text(json.dumps(doc))
    shas = {f.name: sha(f)}
    s = prefix.with_name(prefix.name + ".sha256.json")
    s.write_text(json.dumps(shas))
    return dict(shas, **{s.name: sha(s)})
say(dict(kind="ready", seconds=0.0, gpu_memory=None))
for i, line in enumerate(sys.stdin):
    row = json.loads(line)
    prefix = Path(row["out_prefix"])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    act = acts[i]
    base = dict(kind="answer", seconds=0.0, gpu_memory=None, files={}, row_sha256="0" * 64)
    if act == "estimated":
        files = write(prefix, ".json", dict(point=dict(run_id=row["run_id"], step=row["step"]),
                                            composites=plan["composites"]))
        say(dict(base, status="estimated", files=files))
    elif act == "failed_after_files":
        write(prefix, ".json", dict(point=dict(run_id=row["run_id"], step=row["step"]),
                                    composites=plan["composites"]))
        say(dict(base, status="failed", exception_type="RuntimeError", exception_where=["x.py:1 f"]))
    elif act == "skipped_done":
        say(dict(base, status="skipped_done"))
    elif act == "nonfinite":
        files = write(prefix, ".nonfinite.json", dict(run_id=row["run_id"], step=row["step"]))
        say(dict(base, status="nonfinite_weights", files=files))
    elif act in ("failed", "refused"):
        say(dict(base, status=act))
    elif act == "hang":
        time.sleep(60)
    elif act == "exit":
        sys.exit(1)
'''


def fake_cmd(spec, log, compile_on):
    return [sys.executable, "-c", FAKE_CHILD]


def args_of(root, spec, *extra):
    sp = W.write_spec(root / f"{spec['run_id']}.spec.json", spec)
    return W.run_args(sp, root / "out", root / "mirror", root / "plog" / "p.jsonl", *extra)


# ----------------------------------------------------------------------------- the real child

@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The adaptive arm (c3 1e12, B_cap 128): two decisions estimated by one serve child, the second after the
    switch to 128."""
    root = tmp_path_factory.mktemp("p19a_est")
    data = W.make_data(root / "data")
    spec = W.spec(data, c3=1e12, B_cap=128, test=dict(stop_after_decision=2))
    code, screen = W.screen_of(W.run_here, args_of(root, spec))
    yield dict(root=root, data=data, spec=spec, code=code, screen=screen, rd=root / "out" / spec["run_id"])
    W.drop_pt(root)


@SLOW
def test_4_a_serve_estimates_in_a_row_as_figb_estimate_run(real):
    assert real["code"] == 0
    rd = real["rd"]
    decs = W.rows(rd / "decisions.jsonl")
    assert [(d["batch_before"], d["batch_after"]) for d in decs] == [(64, 128), (128, 128)]
    procs = {a["process"] for d in decs for a in d["estimate"]["attempts"]}
    assert len(procs) == 1 and all(len(d["estimate"]["attempts"]) == 1 for d in decs)
    p = real["spec"]["probe"]
    with W.small_sizes(), W.full_float32():
        for i, d in enumerate(decs):
            prefix = rd / d["estimate"]["prefix"]
            js = json.loads(prefix.with_name(prefix.name + ".json").read_text())
            assert (js["point"]["index_in_process"], js["point"]["model_reused"]) == (i + 1, i > 0)
            assert js["point"]["plan_sha256"] is None
            m, c, _ = FE.run(str(rd / d["ckpt"]["file"]), p["probe_seqs"], p["reserved_dir"], p["reserved_json"],
                             b_mb=1, device=W.CPU, compile_on=False, n=W.N_PROBE, seq_len=W.SEQ)
            W.same(torch.load(prefix.with_name(prefix.name + ".pt"), map_location="cpu", weights_only=True), m)
            assert js["composites"] == json.loads(C.json_text(FE.jsonable(c)))
            assert d["estimate"]["files"] == TR.estimate_files(prefix)
    # the child's process records: start (role estimate), a request row per row, end; no value
    logs = [f for f in (real["root"] / "plog").glob("*_estimate_*.jsonl")]
    assert len(logs) == 1
    rows = W.plog_rows(logs[0])
    assert rows[0]["kind"] == "process_start" and rows[0]["role"] == "estimate"
    assert [r["status"] for r in rows if r["kind"] == "request"] == ["estimated", "estimated"]
    assert rows[-1]["kind"] == "process_end" and rows[-1]["exit_code"] == 0
    for r in rows:
        assert not ({"tokens", "step", "values", "loss", "batch"} & set(r))


# ----------------------------------------------------------------------------- the made-up children

@pytest.fixture(scope="module")
def composites(real):
    d = W.rows(real["rd"] / "decisions.jsonl")[0]
    prefix = real["rd"] / d["estimate"]["prefix"]
    return json.loads(prefix.with_name(prefix.name + ".json").read_text())["composites"]


def fake_run(tmp_path, composites, processes, monkeypatch, *, test=None, timeout=None):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(processes=processes, composites=composites)))
    monkeypatch.setenv("P19A_PLAN", str(plan))
    if timeout is not None:
        monkeypatch.setattr(TR, "ESTIMATE_TIMEOUT_S", timeout)
        monkeypatch.setattr(TR, "STOP_WAIT_S", 1.0)
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data, c3=1e12, test=test or dict(stop_after_decision=1))
    code, screen = W.screen_of(W.run_here, args_of(tmp_path, spec), estimator=fake_cmd)
    rd = tmp_path / "out" / spec["run_id"]
    end = json.loads((rd / "end.json").read_text()) if (rd / "end.json").exists() else None
    decs = W.rows(rd / "decisions.jsonl") if (rd / "decisions.jsonl").exists() else []
    W.drop_pt(tmp_path)
    return code, end, decs, screen


@SLOW
def test_4_b_a_failure_after_ready_is_retried_once_in_a_new_process(tmp_path, composites, monkeypatch):
    code, end, decs, _ = fake_run(tmp_path, composites, [["failed"], ["estimated"]], monkeypatch)
    assert code == 0 and (end["status"], end["stop_reason"]) == ("complete", "test_stop")
    att = decs[0]["estimate"]["attempts"]
    assert [a["status"] for a in att] == ["failed", "estimated"] and att[0]["process"] != att[1]["process"]
    assert decs[0]["batch_after"] == 3 * W.B0 and decs[0]["kept_nonfinite"] is False  # B_cap


@SLOW
def test_4_c_two_failures_end_the_run_as_estimate_failed(tmp_path, composites, monkeypatch):
    code, end, decs, _ = fake_run(tmp_path, composites, [["failed"], ["exit"]], monkeypatch)
    assert code == 0 and end["status"] == "estimate_failed"
    assert [a["status"] for a in end["estimate_failed"]["attempts"]] == ["failed", "ended"]
    assert decs == []


@SLOW
@pytest.mark.parametrize("processes", [["exit_before_ready"], [["refused"]]])
def test_4_d_an_end_before_ready_and_refused_are_tool_errors(tmp_path, composites, monkeypatch, processes):
    code, end, decs, screen = fake_run(tmp_path, composites, processes, monkeypatch)
    assert code == T.EXIT_CODES["tool_error"] and end["status"] == "tool_error" and decs == []
    rows = W.plog_rows(tmp_path / "plog" / "p.jsonl")
    assert (rows[-1]["kind"], rows[-1]["ended_by"]) == ("process_end", "tool_error")


@SLOW
def test_4_e_skipped_done_at_the_second_attempt_takes_the_first_attempts_files(tmp_path, composites, monkeypatch):
    code, end, decs, _ = fake_run(tmp_path, composites, [["failed_after_files"], ["skipped_done"]], monkeypatch)
    assert code == 0 and end["status"] == "complete"
    d = decs[0]
    assert [a["status"] for a in d["estimate"]["attempts"]] == ["failed", "skipped_done"]
    assert sorted(d["estimate"]["files"]) == ["step0000009.json", "step0000009.sha256.json"]
    assert d["batch_after"] == 3 * W.B0 and d["values"]["main_A_U"]["token"] is not None  # B_cap


@SLOW
def test_4_f_skipped_done_at_the_first_attempt_is_a_tool_error(tmp_path, composites, monkeypatch):
    code, end, _, _ = fake_run(tmp_path, composites, [["skipped_done"]], monkeypatch)
    assert code == T.EXIT_CODES["tool_error"] and end["status"] == "tool_error"


@SLOW
def test_4_g_nonfinite_weights_keep_the_batch(tmp_path, composites, monkeypatch):
    code, end, decs, _ = fake_run(tmp_path, composites, [["nonfinite"]], monkeypatch)
    assert code == 0 and end["status"] == "complete"
    d = decs[0]
    assert (d["batch_before"], d["batch_after"], d["kept_nonfinite"]) == (64, 64, True)
    assert all(v["token"] is None for v in d["values"].values())
    assert d["settings_after"] is None


@SLOW
def test_4_h_the_time_limit_is_a_failure_retried_once(tmp_path, composites, monkeypatch):
    code, end, decs, _ = fake_run(tmp_path, composites, [["hang"], ["estimated"]], monkeypatch, timeout=3.0)
    assert code == 0 and end["status"] == "complete"
    assert [a["status"] for a in decs[0]["estimate"]["attempts"]] == ["timeout", "estimated"]


# ----------------------------------------------------------------------------- serve itself, in this process

def serve(real, lines, **kw):
    p = real["spec"]["probe"]
    argv = ["serve", "--probe-seqs", kw.get("probe_seqs", p["probe_seqs"]), "--reserved-dir", p["reserved_dir"],
            "--reserved-json", p["reserved_json"], "--probe-mbs", "1", "--process-log", str(kw["log"])]
    out = io.StringIO()
    with W.small_sizes(), W.full_float32():
        code = ES.main(argv, n=W.N_PROBE, seq_len=W.SEQ, compile_on=False, device=W.CPU,
                       stdin=io.StringIO("".join(json.dumps(x) + "\n" for x in lines)), stdout=out)
    return code, [json.loads(x) for x in out.getvalue().splitlines()]


@SLOW
def test_4_i_serve_refuses_a_wrong_checkpoint_and_fails_on_a_bad_row(real, tmp_path):
    rd = real["rd"]
    d = W.rows(rd / "decisions.jsonl")[0]
    row = dict(run_id=real["spec"]["run_id"], step=d["step"], tokens=d["tokens"], role="figC_decision",
               kinds=["decision"], ckpt=str(rd / d["ckpt"]["file"]), ckpt_sha256="0" * 64,
               out_prefix=str(tmp_path / "est" / "x"), val_jsonl=str(rd / "val.jsonl"))
    meta_bad = dict(row, ckpt_sha256=d["ckpt"]["sha256"], tokens=d["tokens"] + 1)
    code, ans = serve(real, [row, meta_bad, {"run_id": "x"}, row], log=tmp_path / "s.jsonl")
    assert code == 1
    assert [a["kind"] for a in ans] == ["ready", "answer", "answer", "answer"]
    assert [a.get("status") for a in ans[1:]] == ["refused", "refused", "failed"]
    assert [a.get("reason") for a in ans[1:3]] == ["ckpt_sha256", "ckpt_meta"]
    assert ans[3]["exception_type"] == "ValueError" and isinstance(ans[3]["exception_where"], list)
    for a in ans[1:]:
        assert set(a) <= ANSWER_KEYS
    rows = W.plog_rows(tmp_path / "s.jsonl")
    assert [r["kind"] for r in rows if r["kind"] != "alive"] == ["process_start", "request", "request", "request",
                                                                 "process_end"]
    assert (rows[-1]["exit_code"], rows[-1]["ended_by"]) == (1, "row_failed")
    assert not (tmp_path / "est").exists()  # nothing was written for refused or failed rows


@SLOW
def test_4_j_serve_without_a_preparation_has_no_ready_and_eof_ends_with_0(real, tmp_path):
    code, ans = serve(real, [], log=tmp_path / "a.jsonl", probe_seqs=str(tmp_path / "missing.json"))
    assert code == 1 and ans == []
    end = W.plog_rows(tmp_path / "a.jsonl")[-1]
    assert (end["kind"], end["exit_code"], end["ended_by"]) == ("process_end", 1, "prepare_failed")
    code, ans = serve(real, [], log=tmp_path / "b.jsonl")
    assert code == 0 and [a["kind"] for a in ans] == ["ready"]
    end = W.plog_rows(tmp_path / "b.jsonl")[-1]
    assert (end["kind"], end["exit_code"], end["ended_by"]) == ("process_end", 0, "stdin_closed")


@SLOW
def test_8_b_the_run_and_serve_screens_have_no_value(real):
    lines = real["screen"].strip().splitlines()
    assert lines[0] == "todo6_train run: start l3_adapt_s1 attempt 1" and len(lines) == 4
    assert real["spec"]["run_id"] not in real["screen"]
    rd = real["rd"]
    for d in W.rows(rd / "decisions.jsonl"):
        assert str(d["values"]["main_A_U"]["token"]) not in real["screen"] and str(d["x"]) not in real["screen"]
    for f in rd.glob("estimator/*.stderr.txt"):  # the child's prints went to its file, not to the screen
        assert f.is_file()
