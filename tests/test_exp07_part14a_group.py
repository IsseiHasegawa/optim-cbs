"""exp07 part 14a, commit 30 (the request of 2026-12-25, sec. 7.1 items 4 and 7): the group planner exp07_group.py.
CPU only, no GPU, no network, compile off.

Most tests run the planner on records written by hand (the helpers of test_exp07_part3.py, copied and extended:
end.json also has stop_reason, steps and, for a run with common_step, common). The entry's tests stub train_exp07.main
where no run needs to train. Two tests train #37's model and are marked SLOW (skipped with EXP07_QUICK=1):

- the resume after a SIGKILL (sec. 4.5): a line 3 group of 3-step runs at seq_len 64. Its first process runs in a
  subprocess with a clock that makes a state at every step; at step 3 of the second run, once slot b of step 2 is on
  the mirror, it kills itself (as todo3_statecheck_entry.py does). The next process runs in another runtime (another
  EXP07_CONTENT and out_dir) with a supervisor ledger written by hand whose heartbeat is old.
- one group made by todo4_items.group_json, run in one process (sec. 7.1 item 7): line 1 at 65,536 with its batch made
  1,024 tokens, its token cap 2 steps and its data paths the test's; everything else is group_json's. The process
  runs at seq_len 16 with 64 val sequences a class (main's test arguments, not keys of the group), so the batch is 64
  sequences and the group's microbatch 64 and val microbatch 64 hold. A training step of 1,024 tokens takes about
  22 s on the Mac's CPU (4,096 tokens at seq_len 64: about 90 s, nearly all forward and backward).

The .pt files are deleted when the tests end. This file imports no other part's test file.
"""
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("exp07_group", "exp07_part14a_group_group")
T, C = G.T, G.C
I4 = _load("todo4_items", "exp07_part14a_group_todo4_items")
INF = math.inf
B = 524288
CAP = 800_000_000
CAP_STEPS = CAP // B  # 1525
TARGET = 3.5
VERSIONS = ["raw", "ewa0.9:restore", "ewa0.99:restore"]
TEMPLATE = dict(aux_mult=1.0, warmup_steps=0, data_dir="/content/track3data/fineweb10B",
                reserved_files="/content/track3data/reserved_files.json", ewa_taus=[0.9, 0.99], ewa_radius=["restore"],
                val_subset_m=8, val_microbatch_seqs=64, val_grid="grid", target_loss=TARGET, fine_margin=0.1)
FORMAT = "t14-{polar}_mu{mu4}_b{batch}_lr{lr}_s{seed}_{gpu}_x{aux}_a{attempt}"
LR = [0.018 * 2 ** ((k - 3.5) / 2) for k in range(8)]
LIMIT = 350 * 10**9
A100 = ("NVIDIA A100-SXM4-40GB", "a100")


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def group(**kw):
    g = dict(group_id="l3_b524288", polar="ns5", mu=0.95, batch_tokens=B, microbatch_seqs=64, gpu_kind="a100",
             lr_points=list(LR), point_rule="all", select_versions=list(VERSIONS), token_cap=CAP, seed1=1, seed2=2,
             seed2_common_tokens=None, after_selection=[], cap_after_selection=True, on_interrupted="restart",
             run_template=dict(TEMPLATE), run_id_format=FORMAT)
    if kw.get("polar") == "svd" or kw.get("mu") == 0:
        g["line3_groups"] = ["l3_b65536", "l3_b131072", "l3_b262144", "l3_b524288"]
        g.update(point_rule="adaptive", group_id="l2_b524288")
    g.update(kw)
    return g


def checked(g, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    return G.check_group(copy.deepcopy(g), seq, vcs)


def strict(text):
    def refuse(c):
        raise ValueError(f"not strict JSON: {c}")
    return json.loads(text, parse_constant=refuse)


# ----------------------------------------------------------------------------- records written by hand

def version_rows(versions_s, target, last_step):
    """val.jsonl rows that give each version its S (test_exp07_part3.version_rows): the loss target + 1 at step 0,
    target + 0.25 at s1 and target - 0.25 at s2, S = s1 + (s2 - s1) / 2."""
    rows = []
    for v, s in versions_s.items():
        def row(step, loss):
            versions = {name: None for name in versions_s}
            versions[v] = dict(loss=loss)
            return dict(step=step, kinds=["coarse"], versions=versions)
        rows.append(row(0, target + 1))
        if s is None:
            rows.append(row(last_step, target + 1))
            continue
        assert (2 * s) == int(2 * s) and s >= 1
        s1 = math.floor(s) if s != int(s) else int(s) - 1
        s2 = int(2 * s - s1)
        rows += [row(s1, target + 0.25), row(s2, target - 0.25)]
    return rows


def finish(mirror, run, outcome, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    """The records of a run that ended: outcome is its S (None: not reached), "nonfinite" (before the target),
    ("nonfinite", S) (nonfinite after reaching the target at S), or another status (a string)."""
    run = T.validate_run(run, seq, vcs)
    d = Path(mirror) / run["run_id"]
    d.mkdir(parents=True)
    versions = run["stop_versions"]
    status = "complete"
    if isinstance(outcome, tuple):
        status, per = outcome[0], {v: outcome[1] for v in versions}
    elif isinstance(outcome, str):
        status, per = outcome, {v: None for v in versions}
    else:
        per = {v: outcome for v in versions}
    rows = version_rows(per, run["target_loss"], run["max_steps"])
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    S = T.crossing_steps(rows, run["target_loss"], versions)
    steps = max(r["step"] for r in rows)
    reached = any(x is not None for x in S.values())
    end = dict(run_id=run["run_id"], status=status, S=S, steps=steps,
               stop_reason=None if status != "complete" else ("target_reached" if reached else "max_steps"))
    if "common_step" in run:
        c = run["common_step"]
        end["common"] = dict(step=c, reached=steps >= c, crossed_by_common_step=False if steps >= c else None,
                             extended=steps > c)
        if status == "complete" and reached:
            end["stop_reason"] = "target_reached"
    (d / "end.json").write_text(json.dumps(end))


def start_group(mirror, g):
    gdir = G.group_dir(mirror, g["group_id"])
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "group.json").write_text(json.dumps(g))
    return gdir


def drive(mirror, g, outcome, *, limit=40, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS, first_check=None):
    """The planner on records written by hand until it stops: outcome(decision) gives each run's end. state.json is
    written at the stop with its result, as the entry does. Returns (decisions, the stop)."""
    gc = checked(g, seq, vcs)
    gdir = start_group(mirror, g)
    out = []
    for _ in range(limit):
        att = G.rebuild(gc, mirror)
        d = G.plan(gc, att, first_check=first_check)
        if d["kind"] != "run":
            G.write_state(gdir, gc, d["state"], d["reason"], marks=d["marks"], selected=d["selected"],
                          result=G.result_of(gc, att, d))
            return out, d
        G.record_decision(gc, mirror, d, process="test", seq_len=seq, val_class_seqs=vcs)
        out.append(d)
        finish(mirror, d["run"], outcome(d), seq, vcs)
    raise AssertionError("the planner did not stop")


def by_point(table):
    """S by point; "seed2" and "after0", "after1" for the runs after the selection (default 100)."""
    def outcome(d):
        if d["role"] == "point":
            return table[d["point"]]
        key = d["role"] if d["role"] == "seed2" else f"after{d['index']}"
        return table.get(key, 100)
    return outcome


def ledger(mirror, run_id, **kw):
    path = C.ledger_path(mirror, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(run_id=run_id, status="running", runtime_id="other", start_epoch=1000.0,
               heartbeats=[dict(at="t", epoch=2000.0)], stop_requests_accepted=[], supervisor_pid=None,
               torchrun_pid=None)
    rec.update(kw)
    path.write_text(json.dumps(rec))


def entry_env(monkeypatch, tmp_path, name="content"):
    monkeypatch.setenv("EXP07_TEST", "1")
    monkeypatch.setenv("EXP07_CONTENT", str(tmp_path / name))
    boot = tmp_path / f"{name}_boot_id"
    boot.write_text(f"boot-{name}\n")
    monkeypatch.setenv("EXP07_BOOT_ID_FILE", str(boot))


def inputs_file(tmp_path, name="inputs", **kw):
    js = tmp_path / f"{name}.json"
    js.write_text(json.dumps(dict(dict(drive_usage_bytes=0, drive_read_at="2026-12-25T18:00:00Z", first_check=None),
                                  **kw)))
    return js


def entry_argv(js, out, mirror, inputs, minutes="30"):
    return ["--group", str(js), "--out-dir", str(out), "--mirror-dir", str(mirror), "--on-nonfinite", "stop_process",
            "--state-every-minutes", minutes, "--inputs", str(inputs)]


def log_of(mirror, g):
    return C.read_jsonl(G.group_dir(mirror, g["group_id"]) / "plan.jsonl")


def state_of(mirror, g):
    return strict((G.group_dir(mirror, g["group_id"]) / "state.json").read_text())


# ----------------------------------------------------------------------------- 4.1 (a): polar_impl

def test_a_polar_impl_goes_into_line_1s_runs_and_lines_2_and_3_refuse_it(tmp_path):
    g = group(polar="svd", mu=0.0, group_id="l1_b524288", run_template=dict(TEMPLATE, polar_impl="ns_converged"))
    decisions, stop = drive(tmp_path, g, by_point({4: 100, 5: 120, 3: 110, "seed2": 101}))
    assert [d["role"] for d in decisions] == ["point"] * 3 + ["seed2"] and stop["state"] == "done"
    assert all(d["run"]["polar_impl"] == "ns_converged" for d in decisions)
    assert all(T.validate_run(d["run"])["polar_impl"] == "ns_converged" for d in decisions)
    for row in [r for r in log_of(tmp_path, g) if r["kind"] == "run"]:
        assert row["run"]["polar_impl"] == "ns_converged"
    for kw in (dict(polar="ns5", mu=0.0), dict()):
        with pytest.raises(ValueError, match="polar_impl 'ns_converged' is given with polar 'ns5'"):
            checked(group(**kw, run_template=dict(TEMPLATE, polar_impl="ns_converged")))
    with pytest.raises(ValueError, match=r"run_template must hold .* not the template's \['common_step'\] "
                                         r"\(\['common_step'\]: the planner sets them\)"):
        checked(group(run_template=dict(TEMPLATE, common_step=5)))
    assert "common_step" in G.PLANNER_KEYS and G.TEMPLATE_IF_GIVEN == ("polar_impl",)


# ----------------------------------------------------------------------------- 4.1 (g): run_id_format

@pytest.mark.parametrize("field", G.FORMAT_FIELDS)
def test_g_a_run_id_format_without_a_field_is_refused(field):
    assert G.FORMAT_NEEDED == ("polar", "mu4", "lr", "batch", "seed", "gpu", "aux", "attempt")
    with pytest.raises(ValueError, match=rf"run_id_format .* lacks \['{field}'\]: a run_id names all of"):
        checked(group(run_id_format=FORMAT.replace("{" + field + "}", "")))
    checked(group())


# ----------------------------------------------------------------------------- 4.1 (d) and (i): seed 2 and the auxiliary runs

S_ALL = {4: 1100, 5: 900.5, 3: None, 6: 950, 2: None, 7: 800, 1: None, 8: None}


def test_d_i_seed2_with_common_tokens_and_the_auxiliary_runs(tmp_path):
    g = group(seed2_common_tokens=300_000_000, after_selection=[0.5, 2.0])
    decisions, stop = drive(tmp_path, g, by_point(dict(S_ALL, seed2=810, after0=850, after1=1000)))
    assert [d["role"] for d in decisions] == ["point"] * 8 + ["seed2", "after", "after"]
    assert stop["state"] == "done" and stop["selected"]["point"] == 7
    s2, a0, a1 = decisions[8:]
    r = s2["run"]
    assert (r["seed"], r["lr_ref"], r["aux_mult"], r["max_steps"], r["common_step"]) == (2, LR[6], 1.0, 1525, 573)
    assert math.ceil(300_000_000 / B) == 573
    assert r["stop_at_target"] is False and r["fine_from_start"] is True and r["stop_versions"] == ["raw"]
    assert r["ckpt_grid"] == 4
    assert s2["cap"] == dict(rule_applied=False, max_steps=1525, decided_by="token_cap", common_step=573)
    for d, mult in ((a0, 0.5), (a1, 2.0)):
        r = d["run"]
        assert (d["index"], r["seed"], r["lr_ref"], r["aux_mult"]) == ((0 if mult == 0.5 else 1), 2, LR[6], mult)
        assert r["stop_versions"] == ["raw"] and r["stop_at_target"] is True and r["fine_from_start"] is False
        assert r["ckpt_grid"] == 8 and "common_step" not in r
        assert r["max_steps"] == 1200 and d["cap"]["decided_by"] == "1.5_S_min" and d["cap"]["S_min"] == 800
    ids = [d["run"]["run_id"] for d in decisions[8:]]
    assert G.num4(LR[6]) == "0p04281"
    assert ids == ["t14-ns5_mu0950_b524288_lr0p04281_s2_a100_x1p000_a1",
                   "t14-ns5_mu0950_b524288_lr0p04281_s2_a100_x0p5000_a1",
                   "t14-ns5_mu0950_b524288_lr0p04281_s2_a100_x2p000_a1"]
    assert len(set(d["run"]["run_id"] for d in decisions)) == len(decisions)


def test_d_seed2_without_common_tokens(tmp_path):
    decisions, stop = drive(tmp_path, group(), by_point(dict(S_ALL, seed2=810)))
    s2 = decisions[8]
    r = s2["run"]
    assert s2["role"] == "seed2" and "common_step" not in r and r["max_steps"] == 1525
    assert r["stop_at_target"] is True and r["fine_from_start"] is False and r["stop_versions"] == ["raw"]
    assert r["ckpt_grid"] == 4
    assert s2["cap"] == dict(rule_applied=False, max_steps=1525, decided_by="token_cap", common_step=None)


def test_d_check_group_validates_seed2_with_its_common_step():
    with pytest.raises(ValueError, match=r"common_step 1525 is not an integer in \[1, max_steps 1525\)"):
        checked(group(seed2_common_tokens=1525 * B))  # within the cap's tokens, but C would be the last step
    assert G.seed2_common_step(checked(group(seed2_common_tokens=1523 * B + 1))) == 1524
    with pytest.raises(ValueError, match="needs more than token_cap"):
        checked(group(seed2_common_tokens=1525 * B + 1))


# ----------------------------------------------------------------------------- 4.7: S_2 missing

@pytest.mark.parametrize("seed2", [None, "nonfinite"])
def test_4_7_without_S2_a_group_with_auxiliary_runs_asks_after_them(tmp_path, seed2):
    g = group(after_selection=[0.5, 2.0])
    decisions, stop = drive(tmp_path, g, by_point(dict(S_ALL, seed2=seed2, after0=850, after1=1000)))
    assert [d["role"] for d in decisions][-3:] == ["seed2", "after", "after"]
    assert stop["state"] == "ask" and "the 5% rule" in stop["reason"] and "cannot be compared with S_2" in stop["reason"]
    res = state_of(tmp_path, g)["result"]
    assert res["seed2"]["S"] is None and [a["S"] for a in res["aux"]] == [850, 1000]


def test_4_7_without_S2_a_group_without_auxiliary_runs_is_done(tmp_path):
    decisions, stop = drive(tmp_path, group(), by_point(dict(S_ALL, seed2=None)))
    assert decisions[-1]["role"] == "seed2" and stop["state"] == "done"


# ----------------------------------------------------------------------------- 4.6: nonfinite after the target

def test_4_6_a_nonfinite_run_after_the_target_keeps_its_S(tmp_path):
    g = group(polar="ns5", mu=0.0)
    decisions, stop = drive(tmp_path, g, by_point({4: ("nonfinite", 100), 5: 120, 3: "nonfinite",
                                                   "seed2": ("nonfinite", 95)}))
    assert [d["point"] for d in decisions if d["role"] == "point"] == [4, 5, 3]
    assert stop["state"] == "done" and stop["selected"]["point"] == 4 and stop["selected"]["S"] == 100
    table = {e["point"]: e for e in stop["table"]}
    assert table[4]["status"] == "nonfinite" and table[4]["S"] == 100 and table[4]["after_target_nonfinite"] is True
    assert table[3]["status"] == "nonfinite" and table[3]["S"] is None and table[3]["reached"] is False
    assert table[3]["after_target_nonfinite"] is False and table[5]["after_target_nonfinite"] is False
    # the mark in the decision rows' tables and in the result
    s2_row = [r for r in log_of(tmp_path, g) if r["kind"] == "run" and r["role"] == "seed2"][0]
    assert {e["point"]: e["after_target_nonfinite"] for e in s2_row["table"]} == {3: False, 4: True, 5: False}
    res = state_of(tmp_path, g)["result"]
    assert {p["point"]: (p["S"], p["after_target_nonfinite"]) for p in res["points"]} == {
        3: (None, False), 4: (100, True), 5: (120, False)}
    assert res["seed2"]["status"] == "nonfinite" and res["seed2"]["S"] == 95
    assert res["seed2"]["after_target_nonfinite"] is True


# ----------------------------------------------------------------------------- 4.3: the first check

def source(file, path):
    """A value's source as the tools record it: {"file": ..., "key": ...}. Built here so that no line of the tests
    reads key="<a long dotted path>", which the pre-commit secret scan takes for a key."""
    return dict(file=file, key=path)


FC = dict(S_ref=1000.0, source=source("todo3/check/todo3_20261225T071523Z.json", "decisions.computed.e.3.S"))


def test_4_3_a_passing_first_check_goes_on_to_point_3(tmp_path):
    g = group()
    decisions, stop = drive(tmp_path, g, by_point({4: 900, 5: 1100, 3: None, 6: None, 2: None, 7: None, 1: None,
                                                   8: None, "seed2": 901}), first_check=FC)
    assert [d["point"] for d in decisions[:3]] == [4, 5, 3]
    assert decisions[0]["first_check"] is None and decisions[1]["first_check"] is None
    fc = decisions[2]["first_check"]
    assert fc == dict(points={"4": 900, "5": 1100}, run_ids={"4": decisions[0]["run"]["run_id"],
                                                            "5": decisions[1]["run"]["run_id"]},
                      S_min=900, S_ref=1000.0, ratio="0.9", lo="0.85", hi="1.15", passed=True, source=FC["source"])
    rows = [r for r in log_of(tmp_path, g) if r["kind"] == "run"]
    assert rows[2]["first_check"] == fc and stop["first_check"] == fc and stop["state"] == "done"


def test_4_3_a_failing_first_check_asks(tmp_path):
    g = group()
    decisions, stop = drive(tmp_path, g, by_point({4: 800, 5: None}), first_check=FC)
    assert [d["point"] for d in decisions] == [4, 5]
    assert stop["state"] == "ask" and stop["reason"].startswith(
        "todo4.md 順番 1: the first check's ratio S_min / S_ref = 0.8 (points 4 and 5: {'4': 800.0, '5': None}, S_ref "
        "1000.0) is not within [0.85, 1.15]")
    assert stop["first_check"]["passed"] is False and stop["first_check"]["ratio"] == "0.8"
    assert state_of(tmp_path, g)["result"]["first_check"] == stop["first_check"]
    # without a first check the planner goes on to point 3
    gc = checked(g)
    d = G.plan(gc, G.rebuild(gc, tmp_path))
    assert d["kind"] == "run" and d["point"] == 3 and d["first_check"] is None


def test_4_3_the_entry_asks_again_in_the_next_process(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = group()
    mirror = tmp_path / "m"
    drive(mirror, g, by_point({4: 800, 5: None}), first_check=FC)  # the records: points 4 and 5
    js = tmp_path / "group.json"
    js.write_text((G.group_dir(mirror, g["group_id"]) / "group.json").read_text())
    called = []
    monkeypatch.setattr(T, "main", lambda *a, **k: called.append(1))
    inputs = inputs_file(tmp_path, first_check=FC)
    for k in range(2):
        assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs), gpu=A100) == 0
        state = state_of(mirror, g)
        assert state["state"] == "ask" and state["reason"].startswith("todo4.md 順番 1")
        assert state["result"]["first_check"]["passed"] is False
        log = log_of(mirror, g)
        start = max(i for i, r in enumerate(log) if r["kind"] == "process_start")
        tail = log[start:]
        assert [r["kind"] for r in tail] == ["process_start", "first_check", "stop", "process_end"]  # F3 (part 14b)
        assert tail[3]["ended_by"] == "stop" and tail[3]["exit_code"] == 0
        assert tail[0]["inputs"]["first_check"] == FC and tail[0]["inputs_sha256"] == hashlib.sha256(
            inputs.read_bytes()).hexdigest() and tail[0]["state_every_minutes"] == 30.0
        assert tail[1]["first_check"] == tail[2]["first_check"] == state["result"]["first_check"]
        assert tail[2]["state"] == "ask" and tail[2]["result"] == state["result"]
    assert called == []
    # a null first check does not compute it: the group goes on (point 3)
    seen = []

    def stub(targv, *, next_run, **kw):
        seen.append(next_run([]))
        return SimpleNamespace(stopped=None)
    monkeypatch.setattr(T, "main", stub)
    assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path, name="null")), gpu=A100) == 0
    assert seen[0]["run_id"].startswith("t14-ns5_mu0950_b524288_lr") and "first_check" not in [
        r["kind"] for r in log_of(mirror, g)[-4:]]
    run_row = [r for r in log_of(mirror, g) if r["kind"] == "run"][-1]
    assert run_row["point"] == 3 and run_row["first_check"] is None


# ----------------------------------------------------------------------------- 4.4: the Drive estimate

def mirror_log(out, rid, sizes):
    d = Path(out) / rid
    d.mkdir(parents=True, exist_ok=True)
    rows = [dict(file=f"f{i}", step=i, result="ok", **({} if s is None else dict(size=s))) for i, s in enumerate(sizes)]
    (d / "mirror_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_4_4_an_estimate_at_the_limit_starts_no_run_and_asks(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = group()
    mirror, out = tmp_path / "m", tmp_path / "out"
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    seen = []

    def stub(targv, *, next_run, **kw):
        got = [next_run([])]
        if got[0] is not None:  # the run "runs": its local mirror_log and its records on the mirror
            mirror_log(out, got[0]["run_id"], [100, None, 200, "x"])
            finish(mirror, got[0], 150)
            got.append(next_run([]))
        seen.append(got)
        return SimpleNamespace(stopped=None)
    monkeypatch.setattr(T, "main", stub)
    # process 1: usage limit - 300: point 4 starts (estimate limit - 300); after its 300 bytes, point 5 does not
    assert G.main(entry_argv(js, out, mirror, inputs_file(tmp_path, "i1", drive_usage_bytes=LIMIT - 300)),
                  gpu=A100) == 0
    rid4 = seen[0][0]["run_id"]
    assert seen[0][1] is None
    log = log_of(mirror, g)
    run4 = [r for r in log if r["kind"] == "run"]
    assert len(run4) == 1 and run4[0]["point"] == 4
    assert run4[0]["drive_estimate"] == dict(usage=LIMIT - 300, copied=0, estimate=LIMIT - 300, limit=LIMIT,
                                             run_ids=[])
    stop = [r for r in log if r["kind"] == "drive_stop"]
    assert len(stop) == 1 and {k: stop[0][k] for k in ("usage", "copied", "estimate", "limit", "run_ids")} == dict(
        usage=LIMIT - 300, copied=300, estimate=LIMIT, limit=LIMIT, run_ids=[rid4])
    assert "todo4.md 止める条件 5: the Drive estimate 350000000000 bytes" in stop[0]["reason"]
    assert log[-1]["kind"] == "process_end" and log[-1]["exit_code"] == 0
    state = state_of(mirror, g)
    assert state["state"] == "ask" and state["reason"] == stop[0]["reason"]  # the process's end keeps it
    assert [p["point"] for p in state["result"]["points"]] == [4]
    # process 2: usage at the limit: nothing starts
    assert G.main(entry_argv(js, out, mirror, inputs_file(tmp_path, "i2", drive_usage_bytes=LIMIT)), gpu=A100) == 0
    assert seen[1] == [None] and state_of(mirror, g)["state"] == "ask"
    assert [r for r in log_of(mirror, g) if r["kind"] == "drive_stop"][-1]["estimate"] == LIMIT
    # process 3: new inputs: point 5 starts (this process's copies only), then point 3 after its 300 bytes
    assert G.main(entry_argv(js, out, mirror, inputs_file(tmp_path, "i3", drive_usage_bytes=0)), gpu=A100) == 0
    runs = [r for r in log_of(mirror, g) if r["kind"] == "run"]
    assert [r["point"] for r in runs] == [4, 5, 3]
    assert runs[1]["drive_estimate"] == dict(usage=0, copied=0, estimate=0, limit=LIMIT, run_ids=[])
    assert runs[2]["drive_estimate"] == dict(usage=0, copied=300, estimate=300, limit=LIMIT,
                                             run_ids=[runs[1]["run_id"]])


def test_4_4_the_estimate_before_a_resume(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = group(on_interrupted="resume")
    mirror = tmp_path / "m"
    gc = checked(g)
    start_group(mirror, g)
    for _ in range(3):  # points 4 and 5 finished, point 3 decided and its config.json on the mirror
        d = G.plan(gc, G.rebuild(gc, mirror))
        G.record_decision(gc, mirror, d, process="p1", drive_estimate=None)
        if d["point"] in (4, 5):
            finish(mirror, d["run"], {4: 150, 5: 120}[d["point"]])
    rid = d["run"]["run_id"]
    run = T.validate_run(d["run"])
    (mirror / rid).mkdir()
    (mirror / rid / "config.json").write_text(json.dumps(dict(run=run, settings_sha256=T.run_settings_sha256(run))))
    ledger(mirror, rid)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    called = []
    monkeypatch.setattr(T, "main", lambda *a, **k: called.append(1))
    assert G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path, drive_usage_bytes=LIMIT)),
                  gpu=A100, now=2601.0) == 0
    log = log_of(mirror, g)
    assert [r["kind"] for r in log][-4:] == ["process_start", "classified", "drive_stop", "process_end"]  # F3
    assert called == [] and log[-1]["ended_by"] == "drive_stop" and log[-1]["exit_code"] == 0
    assert log[-2]["estimate"] == LIMIT and log[-2]["run_ids"] == [] and "resume" not in [r["kind"] for r in log]
    assert state_of(mirror, g)["state"] == "ask"


# ----------------------------------------------------------------------------- 4.2: the inputs and the arguments

GOOD = '"drive_usage_bytes": 0, "drive_read_at": "t"'


@pytest.mark.parametrize("text, why", [
    ('{' + GOOD + '}', "must be a JSON object of exactly"),
    ('{' + GOOD + ', "first_check": null, "x": 1}', "must be a JSON object of exactly"),
    ('{"drive_usage_bytes": -1, "drive_read_at": "t", "first_check": null}', "drive_usage_bytes -1 is not an integer"),
    ('{"drive_usage_bytes": true, "drive_read_at": "t", "first_check": null}', "drive_usage_bytes True is not"),
    ('{"drive_usage_bytes": 1.5, "drive_read_at": "t", "first_check": null}', "drive_usage_bytes 1.5 is not"),
    ('{"drive_usage_bytes": 0, "drive_read_at": "", "first_check": null}', "drive_read_at '' is not a non-empty"),
    ('{"drive_usage_bytes": 0, "drive_read_at": 5, "first_check": null}', "drive_read_at 5 is not a non-empty"),
    ('{' + GOOD + ', "first_check": {"S_ref": 0, "source": {}}}', "first_check's S_ref 0 is not a positive finite"),
    ('{' + GOOD + ', "first_check": {"S_ref": Infinity, "source": {}}}', "S_ref inf is not a positive finite"),
    ('{' + GOOD + ', "first_check": {"S_ref": 600, "source": "x"}}', "first_check's source 'x' is not an object"),
    ('{' + GOOD + ', "first_check": {"S_ref": 600}}', "is not null or an object of exactly S_ref and source"),
    ('{' + GOOD + ', "first_check": 600}', "is not null or an object of exactly S_ref and source"),
    ('[1, 2]', "must be a JSON object of exactly"),
    ('not json', "JSONDecodeError"),
])
def test_4_2_the_inputs_are_refused(tmp_path, monkeypatch, text, why):
    entry_env(monkeypatch, tmp_path)
    g = group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    inputs = tmp_path / "inputs.json"
    inputs.write_text(text)
    assert G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", inputs), gpu=A100) == 2
    log = log_of(tmp_path / "m", g)
    assert [r["kind"] for r in log] == ["process_start", "refused", "process_end"]  # F3 (part 14b)
    assert log[2]["ended_by"] == "refused" and log[2]["exit_code"] == 2
    assert log[0]["inputs"] is None and log[0]["inputs_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert log[1]["reason"].startswith(f"--inputs {inputs}: ") and why in log[1]["reason"]
    assert not (G.group_dir(tmp_path / "m", g["group_id"]) / "state.json").exists()


def test_4_2_a_missing_inputs_file_and_the_arguments(tmp_path, monkeypatch):
    entry_env(monkeypatch, tmp_path)
    g = group()
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    assert G.main(entry_argv(js, tmp_path / "out", tmp_path / "m", tmp_path / "none.json"), gpu=A100) == 2
    log = log_of(tmp_path / "m", g)
    assert log[0]["inputs_sha256"] is None and "FileNotFoundError" in log[1]["reason"]
    good = inputs_file(tmp_path)
    for argv in (entry_argv(js, tmp_path / "o", tmp_path / "m", good, minutes="0"),
                 entry_argv(js, tmp_path / "o", tmp_path / "m", good, minutes="-1"),
                 entry_argv(js, tmp_path / "o", tmp_path / "m", good, minutes="x"),
                 entry_argv(js, tmp_path / "o", tmp_path / "m", good)[:-2],
                 entry_argv(js, tmp_path / "o", tmp_path / "m", good)[:-4] + ["--inputs", str(good)],
                 entry_argv(js, tmp_path / "o", tmp_path / "m", good) + ["--resume-every", "none"]):
        with pytest.raises(SystemExit) as e:
            G.main(argv, gpu=A100)
        assert e.value.code == 2


# ----------------------------------------------------------------------------- 4.8: the added groups of lines 1 and 2

def stage2_summary(*, chosen="svd_batched", radius="restore", add=False):
    centers = {3: 0.0123, 2: 0.0456, 1: 0.0789}
    return dict(made_at="2026-12-25T01:00:00Z", all_passed=True, units_used="30",
                done=sorted(["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]),
                after_sweeps=dict(rule_E=dict(deltas={}, mean="0.001", radius=radius),
                                  recentered={str(line): dict(center=c, mark=None, parabola=None, best=c)
                                              for line, c in centers.items()},
                                  rule_G=dict(radius=radius, runs=[], top_version="ewa0.9:restore", add_09995=add)),
                rule_F=dict(value=dict(mult=1.0)), rule_H=dict(value=dict(mode="normal")),
                polar=dict(record="exp07-todo2-polar_a100_a1", chosen=chosen, reason="fastest"),
                postcheck=[dict(record="exp07-todo2-postcheck_a100_a1", status="complete", passed=True)])


def production_values(**kw):
    s3 = dict(all_passed=True, decisions=dict(computed=dict(e={"3": dict(S=612.25)})))
    target = dict(name="target", value=dict(L_star="3.91234", L_star_float=3.91234))
    common = dict(name="common_tokens", value=dict(C=dict(T_c=524288 * 700, steps=700), E={"3": dict(S=612.25)}))
    return I4.production_values(stage2_summary(**kw), s3, target, common)


S_WALK = {1: 1300, 2: 950, 3: 900, 4: 1000, 5: 1200, 6: 1250, 7: 1400, 8: 1500}  # the walk and the least: point 3


def line3_by_hand(mirror, v, seq=T.SEQ_LEN, vcs=T.VAL_CLASS_SEQS):
    for b in I4.LINE3_GROUP_ORDER:
        g3 = I4.group_json(3, b, v, aux_worked=False, point_rule=None, data_dir="/d", reserved_files="/r.json")
        decisions, stop = drive(mirror, g3, by_point(dict(S_WALK, seed2=901, after0=950, after1=990)), seq=seq,
                                vcs=vcs)
        assert stop["state"] == "done", stop["reason"]


def test_4_8_lines_1_and_2_added_groups_pass_the_stopping_check_with_line_3s_base_groups(tmp_path):
    v = production_values()
    line3_by_hand(tmp_path, v)
    for line in (1, 2):
        for b in (1048576, 32768):
            g = checked(I4.group_json(line, b, v, aux_worked=False, point_rule="adaptive", data_dir="/d",
                                      reserved_files="/r.json"))
            rec = G.line3_check(g, tmp_path)
            assert rec["result"]["matches"] is True and rec["point_rule_from_result"] == "adaptive"
            assert rec["line3_groups"] == [f"exp07-todo4-l3_b{x}" for x in (65536, 131072, 262144, 524288)]
            with pytest.raises(C.Refused, match="so lines 1 and 2 run adaptive, but group.json's point_rule is all"):
                G.line3_check(checked(I4.group_json(line, b, v, aux_worked=False, point_rule="all", data_dir="/d",
                                                    reserved_files="/r.json")), tmp_path)


# ----------------------------------------------------------------------------- 4.9: the result

def test_4_9_the_result_record(tmp_path):
    g = group(seed2_common_tokens=300_000_000, after_selection=[0.5, 2.0])
    decisions, stop = drive(tmp_path, g, by_point(dict(S_ALL, seed2=810, after0=850, after1=None)))
    state = state_of(tmp_path, g)
    res = state["result"]
    assert sorted(res) == ["aux", "first_check", "points", "seed2", "selected"] and res["first_check"] is None
    ids = {(d["role"], d["point"], d["index"]): d["run"]["run_id"] for d in decisions}
    assert res["points"] == [dict(point=p, lr_ref=LR[p - 1], run_id=ids[("point", p, None)], status="complete",
                                  S=S_ALL[p], version=None if S_ALL[p] is None else "raw",
                                  after_target_nonfinite=False) for p in range(1, 9)]
    assert res["selected"] == stop["selected"] == dict(point=7, lr_ref=LR[6], version="raw", S=800,
                                                       run_id=ids[("point", 7, None)])
    assert res["seed2"] == dict(point=7, run_id=ids[("seed2", 7, None)], status="complete", S=810, version="raw",
                                stop_reason="target_reached", steps=811, max_steps=1525, common_step=573,
                                common=dict(step=573, reached=True, crossed_by_common_step=False, extended=True),
                                after_target_nonfinite=False)
    assert res["aux"] == [dict(index=0, mult=0.5, aux_mult=0.5, run_id=ids[("after", 7, 0)], status="complete",
                               S=850, stop_reason="target_reached", steps=851, max_steps=1200,
                               after_target_nonfinite=False),
                          dict(index=1, mult=2.0, aux_mult=2.0, run_id=ids[("after", 7, 1)], status="complete",
                               S=None, stop_reason="max_steps", steps=1200, max_steps=1200,
                               after_target_nonfinite=False)]
    # strict JSON in plan.jsonl's stop row too (the planner's stop: drive writes the state only)
    gc = checked(g)
    att = G.rebuild(gc, tmp_path)
    text = C.json_text(G.result_of(gc, att, G.plan(gc, att)))
    assert strict(text) == res
    # a running state has no result
    G.write_state(G.group_dir(tmp_path, g["group_id"]), gc, "running", "x")
    assert state_of(tmp_path, g)["result"] is None


# ----------------------------------------------------------------------------- 4.5: the resume after a SIGKILL

SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0, val_tokens=VAL_FILE_TOKENS):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=val_tokens))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=root, json=js, names=names)


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


KILL_MAIN = r'''
import importlib.util, json, os, signal, sys, time
from pathlib import Path
exp, cfg = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
spec = importlib.util.spec_from_file_location("exp07_part14a_kill_group", exp / "exp07_group.py")
G = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = G
spec.loader.exec_module(G)
T = G.T
T.GRID_T0 = cfg["grid_t0"]
clock = [0.0]


def fake_clock():  # 61 s a call: a minute state at every step after a run's first pass
    clock[0] += 61.0
    return clock[0]


T._state_clock = fake_clock


def state_row(log, step, slot):
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("file") == f"resume/state_{slot}.pt" and row.get("step") == step and row.get("mode") == "inplace":
            return row
    return None


def hook(event, step):  # todo3_statecheck_entry.make_hook's shape
    if event != "step" or step != cfg["stop_after"] or T._logfile is None:
        return
    run_dir = Path(T._logfile).parent
    if run_dir.name != cfg["stop_run"]:
        return
    deadline = time.monotonic() + 600
    row = None
    while row is None:
        row = state_row(run_dir / "mirror_log.jsonl", cfg["state_step"], cfg["slot"])
        if row is None:
            if time.monotonic() > deadline:
                raise T.ToolError("no copy of the slot within 600 s")
            time.sleep(0.2)
    if row.get("result") != "ok":
        raise T.ToolError(f"the slot's copy is {row}")
    with open(cfg["marker"], "w") as f:
        f.write(json.dumps(dict(run_id=cfg["stop_run"], after_step=step, mirror_row=row)) + "\n")
        f.flush()
        os.fsync(f.fileno())
    sys.stdout.flush()
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGKILL)


sys.exit(G.main(cfg["argv"], seq_len=cfg["seq"], val_class_seqs=cfg["vcs"], restore_check="always",
                gpu=("cpu (test)", "a100"), hook=hook))
'''


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def killed(tmp_path_factory):
    """A line 3 group of 3-step runs (B = 64 tokens, a target no run reaches, on_interrupted resume). Process 1 (a
    subprocess) runs point 4 to its end and is killed at step 3 of point 5, once slot b of step 2 is on the mirror;
    copies of the mirror then (without the .pt files) are kept for the refused resumes. Process 2 (this process,
    another EXP07_CONTENT and out_dir, no minute state) resumes point 5 from the slots and runs the group to its end."""
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07p14akill")
    ns = SimpleNamespace(root=root, seconds={})
    try:
        data = make_data(root / "data", [800, 800])
        tpl = dict(TEMPLATE, data_dir=str(data.dir), reserved_files=str(data.json), ewa_taus=[0.9],
                   val_microbatch_seqs=1, target_loss=0.0)
        g = group(group_id="kill_l3", batch_tokens=SEQ, microbatch_seqs=1, token_cap=3 * SEQ, select_versions=["raw"],
                  on_interrupted="resume", run_template=tpl)
        gc = checked(g, SEQ, VCS)
        ns.g, ns.gc = g, gc
        ns.rid = {p: G.run_id(gc, lr=G.point_lr(gc, p), seed=1, aux=1.0, attempt=1) for p in range(1, 9)}
        js = root / "group.json"
        js.write_text(json.dumps(g))
        mirror = ns.mirror = root / "mirror"
        boot1 = root / "boot1"
        boot1.write_text("boot-1\n")
        cfg = dict(grid_t0=64, stop_run=ns.rid[5], stop_after=3, state_step=2, slot="b", marker=str(root / "marker"),
                   seq=SEQ, vcs=VCS, argv=entry_argv(js, root / "out1", mirror, inputs_file(root, "in1"), minutes="1")
                   + ["--no-compile"])
        (root / "kill.json").write_text(json.dumps(cfg))
        (root / "kill_main.py").write_text(KILL_MAIN)
        env = dict(os.environ, EXP07_TEST="1", EXP07_CONTENT=str(root / "content1"), EXP07_BOOT_ID_FILE=str(boot1),
                   PYTHONDONTWRITEBYTECODE="1")
        t = time.time()
        ns.p1 = subprocess.run([sys.executable, str(root / "kill_main.py"), str(EXP), str(root / "kill.json")],
                               cwd=root, env=env, capture_output=True, text=True, timeout=1800)
        ns.seconds["process 1"] = round(time.time() - t, 1)
        ns.marker = json.loads((root / "marker").read_text()) if (root / "marker").exists() else None
        ns.log1 = log_of(mirror, g)
        ns.end4_sha = {name: file_sha(mirror / ns.rid[4] / name) for name in ("end.json", "val.jsonl")}
        ns.at_kill = sorted(str(f.relative_to(mirror / ns.rid[5])) for f in (mirror / ns.rid[5]).rglob("*")
                            if f.is_file())
        ns.state_index = C.read_jsonl(mirror / ns.rid[5] / "state_index.jsonl")
        ledger(mirror, ns.rid[5])  # the supervisor's ledger with an old heartbeat, from another runtime
        for name in ("noslot", "blank"):
            shutil.copytree(mirror, root / f"mirror_{name}", ignore=shutil.ignore_patterns("*.pt", "*.pt.tmp"))
        shutil.rmtree(root / "mirror_noslot" / ns.rid[5] / "resume")
        for slot in ("a", "b"):
            (root / "mirror_blank" / ns.rid[5] / "resume" / f"state_{slot}.pt").write_bytes(T.SLOT_BLANK)
        # process 2, here
        calls = []
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("EXP07_TEST", "1")
            mp.setenv("EXP07_CONTENT", str(root / "content2"))
            boot2 = root / "boot2"
            boot2.write_text("boot-2\n")
            mp.setenv("EXP07_BOOT_ID_FILE", str(boot2))
            mp.setattr(T, "GRID_T0", 64)
            mp.setattr(T, "_state_clock", lambda: 0.0)  # no minute state in process 2
            real = T.main

            def watched(targv, **kw):
                calls.append(list(targv))
                return real(targv, **kw)
            mp.setattr(T, "main", watched)
            buf = io.StringIO()
            t = time.time()
            with redirect_stdout(buf):
                ns.code2 = G.main(entry_argv(js, root / "out2", mirror, inputs_file(root, "in2"), minutes="2.5")
                                  + ["--no-compile"], seq_len=SEQ, val_class_seqs=VCS, restore_check="always",
                                  gpu=("cpu (test)", "a100"))
            ns.seconds["process 2"] = round(time.time() - t, 1)
        ns.stdout2 = buf.getvalue()
        ns.argv2 = calls
        ns.log = log_of(mirror, g)
        ns.resume_cfg = json.loads((root / "out2" / ns.rid[5] / "config.resume1.json").read_text())
        ns.end5 = json.loads((mirror / ns.rid[5] / "end.json").read_text())
        ns.cfg3 = json.loads((root / "out2" / ns.rid[3] / "config.json").read_text())
        ns.cfg4 = json.loads((root / "out1" / ns.rid[4] / "config.json").read_text())
        drop_pt(root / "out1")
        drop_pt(root / "out2")
        drop_pt(mirror)
        measured("the SIGKILL test's seconds", ns.seconds)
        yield ns
    finally:
        drop_pt(root)


@SLOW
def test_4_5_process_1_was_killed_after_slots_a_and_b(killed):
    k = killed
    assert k.p1.returncode == -signal.SIGKILL, k.p1.stderr[-3000:]
    assert k.marker["run_id"] == k.rid[5] and k.marker["after_step"] == 3 and k.marker["mirror_row"]["result"] == "ok"
    assert [r["kind"] for r in k.log1] == ["process_start", "run", "run"]
    assert [r["point"] for r in k.log1 if r["kind"] == "run"] == [4, 5]
    assert "end.json" not in k.at_kill and "config.json" in k.at_kill
    assert "resume/state_a.pt" in k.at_kill and "resume/state_b.pt" in k.at_kill
    assert [(r["step"], r["slot"]) for r in k.state_index if r.get("kind") != "blank"] == [(1, "a"), (2, "b")]
    p = k.cfg4["process"]
    assert p["resume_every"] == "none" and p["state_every_minutes"] == 1.0 and p["resume_from_slots"] is None


@SLOW
def test_4_5_the_next_process_resumes_from_the_newer_slot_and_goes_on(killed):
    k = killed
    assert k.code2 == 0
    start = max(i for i, r in enumerate(k.log) if r["kind"] == "process_start")
    tail = k.log[start:]
    kinds = [r["kind"] for r in tail]
    assert kinds[:4] == ["process_start", "classified", "resume", "run"]
    assert tail[1]["run_id"] == k.rid[5] and tail[1]["status"] == "interrupted"
    resume = tail[2]
    assert resume["run_id"] == k.rid[5] and resume["slot"] == "b" and resume["slots_dir"] == str(
        k.mirror / k.rid[5] / "resume")
    assert [(s["slot"], s["step"], s["ok"]) for s in resume["slots"]] == [("a", 1, True), ("b", 2, True)]
    assert resume["drive_estimate"] == dict(usage=0, copied=0, estimate=0, limit=LIMIT, run_ids=[])
    assert "exp07_resume_select: " in k.stdout2
    # the finished run is not run again; the resumed one ended; the group went on to point 3 and to its end
    runs = [r for r in k.log if r["kind"] == "run"]
    assert [r["point"] for r in runs] == [4, 5, 3, 6, 2, 7, 1, 8]
    assert all(r["attempt"] == 1 for r in runs)
    assert {name: file_sha(k.mirror / k.rid[4] / name) for name in ("end.json", "val.jsonl")} == k.end4_sha
    rc = k.resume_cfg["resume"]
    assert rc["slot"] == "b" and rc["step"] == 2 and rc["n"] == 1
    assert rc["records_from"] == dict(kind="mirror", path=str((k.mirror / k.rid[5]).resolve()))
    assert k.end5["status"] == "complete" and k.end5["steps"] == 3 and k.end5["resume"] == dict(n=1, step=2)
    # train_exp07.main had --resume-every none, --state-every-minutes and the slots
    assert len(k.argv2) == 1
    a = k.argv2[0]
    assert a[a.index("--resume-every") + 1] == "none" and a[a.index("--state-every-minutes") + 1] == "2.5"
    assert a[a.index("--resume-from-slots") + 1] == str(k.mirror / k.rid[5] / "resume") and "--resume-from" not in a
    p = k.cfg3["process"]
    assert p["resume_every"] == "none" and p["state_every_minutes"] == 2.5
    state = strict((G.group_dir(k.mirror, k.g["group_id"]) / "state.json").read_text())
    assert state["state"] == "unreached" and "rule 5" in state["reason"]
    assert [x["point"] for x in state["result"]["points"]] == list(range(1, 9))
    assert tail[-1]["kind"] == "process_end" and tail[-1]["exit_code"] == 0


@SLOW
@pytest.mark.parametrize("which", ["noslot", "blank"])
def test_4_5_without_a_usable_slot_the_next_attempt_starts_from_the_start(killed, tmp_path, monkeypatch, which):
    k = killed
    mirror = k.root / f"mirror_{which}"
    entry_env(monkeypatch, tmp_path, name=f"content_{which}")
    seen = {}

    def stub(targv, *, next_run, **kw):
        seen.update(argv=list(targv), run=next_run([]))
        return SimpleNamespace(stopped=None)
    monkeypatch.setattr(T, "main", stub)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(k.g))
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = G.main(entry_argv(js, tmp_path / "out", mirror, inputs_file(tmp_path), minutes="30"), seq_len=SEQ,
                      val_class_seqs=VCS, gpu=("cpu (test)", "a100"))
    assert code == 0 and "exp07_resume_select: " in buf.getvalue()
    log = log_of(mirror, k.g)
    start = max(i for i, r in enumerate(log) if r["kind"] == "process_start")
    tail = log[start:]
    assert [r["kind"] for r in tail][:4] == ["process_start", "classified", "resume_refused", "run"]
    refused = tail[2]
    assert refused["run_id"] == k.rid[5] and refused["dir"] == str(mirror / k.rid[5] / "resume")
    if which == "noslot":
        assert refused["slots"] == []
    else:
        assert [(s["slot"], s["ok"], s["reason"]) for s in refused["slots"]] == [("a", False, T.SLOT_BLANK_REASON),
                                                                                ("b", False, T.SLOT_BLANK_REASON)]
    run = tail[3]
    assert run["point"] == 5 and run["attempt"] == 2 and run["run_id"] == k.rid[5][:-len("_a1")] + "_a2"
    assert "its resume was refused (no usable slot): attempt 2 from the start" in run["reason"]
    assert seen["run"]["run_id"] == run["run_id"]
    a = seen["argv"]
    assert a[a.index("--resume-every") + 1] == "none" and a[a.index("--state-every-minutes") + 1] == "30.0"
    assert "--resume-from-slots" not in a and "--resume-from" not in a


# ----------------------------------------------------------------------------- 7.1 item 7: a group of todo4_items

@SLOW
def test_7_a_group_made_by_todo4_items_runs_in_one_process(tmp_path, monkeypatch):
    """Line 1 at 65,536 (point_rule adaptive, polar_impl svd_batched from the made-up stage 2), its batch 1,024
    tokens and its token cap 2 steps: the target 3.91234 is not reached, so points 4 and 5 run and rule 3 asks. Line
    3's four base groups are records written by hand (seq_len 16 and 64 sequences a val class, the sizes this test
    runs with)."""
    seq, vcs = 16, 64  # 64 sequences a step for the group's microbatch 64; val_microbatch_seqs 64 must divide vcs
    entry_env(monkeypatch, tmp_path)
    v = production_values()
    mirror = tmp_path / "mirror"
    line3_by_hand(mirror, v, seq=seq, vcs=vcs)
    data = make_data(tmp_path / "data", [3000, 3000], val_tokens=8 * vcs * seq + 2 + 30)
    g = I4.group_json(1, 65536, v, aux_worked=False, point_rule="adaptive", data_dir=data.dir,
                      reserved_files=data.json)
    assert g["run_template"]["polar_impl"] == "svd_batched" and g["seed2_common_tokens"] is None
    g.update(batch_tokens=64 * seq, token_cap=2 * 64 * seq)  # the CPU's sizes (the request's sec. 7.1 item 7)
    js = tmp_path / "group.json"
    js.write_text(json.dumps(g))
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(I4.process_inputs(1, 65536, drive_usage_bytes=0, drive_read_at="2026-12-25T18:00Z")))
    t = time.time()
    try:
        code = G.main(entry_argv(js, tmp_path / "out", mirror, inputs, minutes="30") + ["--no-compile"],
                      seq_len=seq, val_class_seqs=vcs, gpu=("cpu (test)", "a100"))
        measured("test 7 seconds", round(time.time() - t, 1))
        assert code == 0
        log = log_of(mirror, g)
        assert [r["kind"] for r in log] == ["process_start", "line3_check", "run", "run", "stop", "process_end"]
        assert log[1]["result"]["matches"] is True and log[1]["point_rule_from_result"] == "adaptive"
        runs = [r for r in log if r["kind"] == "run"]
        assert [r["point"] for r in runs] == [4, 5]
        assert runs[0]["run_id"] == G.run_id(G.check_group(copy.deepcopy(g), seq, vcs), lr=I4.lr_points(0.0789)[3],
                                             seed=1, aux=1.0, attempt=1)
        assert runs[0]["run_id"].startswith("exp07-todo4-svd_mu0000_b1024_lr") and I4.parse_run_id(runs[0]["run_id"])
        copied = sum(r.get("size", 0) for r in C.read_jsonl(tmp_path / "out" / runs[0]["run_id"] / "mirror_log.jsonl")
                     if isinstance(r.get("size"), int))
        assert runs[0]["drive_estimate"]["copied"] == 0 and runs[1]["drive_estimate"]["copied"] == copied > 0
        for r in runs:
            end = json.loads((mirror / r["run_id"] / "end.json").read_text())
            assert end["status"] == "complete" and end["steps"] == 2 and end["stop_reason"] == "max_steps"
            assert set(end["S"].values()) == {None} and "common" not in end
            cfg = json.loads((mirror / r["run_id"] / "config.json").read_text())
            assert cfg["run"]["polar_impl"] == "svd_batched" and cfg["run"]["batch_tokens"] == 1024
            assert cfg["run"]["microbatch_seqs"] == 64 and cfg["run"]["val_microbatch_seqs"] == 64
            assert cfg["run"]["ewa_taus"] == v["ewa_taus"] and cfg["run"]["target_loss"] == 3.91234
        state = strict((G.group_dir(mirror, g["group_id"]) / "state.json").read_text())
        assert state["state"] == "ask" and "rule 3" in state["reason"]
        assert [p["point"] for p in state["result"]["points"]] == [4, 5] and state["result"]["first_check"] is None
        assert log[-2]["result"] == state["result"]
    finally:
        drop_pt(tmp_path)
