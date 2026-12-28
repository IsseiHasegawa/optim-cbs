"""exp07 part 19a (the request of 2026-12-27, sec. 8.1 item 9): todo6_plan's fixed values, run specs, run order and
trials, the runs' summary (through todo6_analysis.check_runs and run_shape) and the GPU work time. The gate folders,
inputs and most run folders are made up here; one run folder is a real CPU run of todo6_train (the ramp arm, which
needs no estimator). Made-up values only.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part19a_world as W  # noqa: E402

T, C, RU, TR = W.T, W.C, W.RU, W.TR
PL = W._load("todo6_plan", "exp07_todo6_plan")
I4, R5, AN, FA = PL.I4, PL.R5, PL.AN, PL.FA
SLOW = W.SLOW
StopAndAsk = PL.StopAndAsk
VERSIONS = T.version_names([0.9], ["keep"])
FIXED = dict(aux_mult=1.25, ewa_taus=[0.9], radius="keep", versions=list(VERSIONS), target_loss=3.4, mode="normal")
INPUTS = {"todo5_summary": "a" * 64, "figa_refit": "b" * 64}  # made-up names and SHA-256
PROBE = dict(probe_seqs="/x/probe.json", reserved_dir="/x/reserved", reserved_json="/x/reserved_files.json")


def make_gate(d, **changes):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    g = dict(format=RU.GATE_FORMAT, inputs=dict(files=dict(INPUTS)), action="run_both", n=2, B_cap=1048576,
             lr_fit=dict(alpha=-3.1, gamma=-0.62, n_points=4), scales=dict(c3=0.5, c_r=0.125))
    g.update(changes)
    (d / "gate.json").write_text(json.dumps(g))
    (d / "manifest.json").write_text(json.dumps(dict(outputs={"gate.json": C.sha256_file(d / "gate.json")})))
    return d


def inp_of(L_star=3.4, inputs=None):
    return dict(inputs=dict(inputs or INPUTS), L_star=L_star)


def spec_of(gate, **kw):
    a = dict(arm="adapt", seed=1, attempt=1, gpu_kind="a100", selected_version=None, data_dir="/x/data",
             reserved_files="/x/reserved_files.json", probe=dict(PROBE))
    a.update(kw)
    return PL.run_spec(gate, inp_of(), dict(FIXED), **a)


# ----------------------------------------------------------------------------- fixed_values

def test_9_a_fixed_values_checks_the_sha256(tmp_path, monkeypatch):
    with pytest.raises(StopAndAsk, match="is not there"):
        PL.fixed_values(tmp_path)  # no file
    for name in PL.FIXED_FILES:
        f = tmp_path / I4.INPUT_FILES[name]["path"]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"made_up": name}))
    with pytest.raises(StopAndAsk, match="SHA-256"):
        PL.fixed_values(tmp_path)  # made-up files: other SHA-256
    for name in PL.FIXED_FILES:
        monkeypatch.setitem(I4.INPUT_FILES, name, dict(I4.INPUT_FILES[name],
                                                       sha256=C.sha256_file(tmp_path / I4.INPUT_FILES[name]["path"])))
    seen = []

    def values(s2, s3, target, common):
        seen.append((s2, s3, target, common))
        return dict(FIXED, extra_key=1)
    monkeypatch.setattr(I4, "production_values", values)
    assert PL.fixed_values(tmp_path) == FIXED
    assert seen == [tuple({"made_up": n} for n in PL.FIXED_FILES)]
    monkeypatch.setattr(I4, "production_values", lambda *a: dict(FIXED, mode="fallback"))
    with pytest.raises(StopAndAsk, match="mode is not normal"):
        PL.fixed_values(tmp_path)

    def refuse(*a):
        raise ValueError("made up")
    monkeypatch.setattr(I4, "production_values", refuse)
    with pytest.raises(StopAndAsk, match="refused"):
        PL.fixed_values(tmp_path)
    # one file changed after its SHA-256 was taken: stops again
    f = tmp_path / I4.INPUT_FILES["target"]["path"]
    f.write_text(f.read_text() + " ")
    with pytest.raises(StopAndAsk, match="SHA-256"):
        PL.fixed_values(tmp_path)


# ----------------------------------------------------------------------------- run_spec

def test_9_b_run_spec_keys_and_sources(tmp_path):
    gate = make_gate(tmp_path / "gate")
    s = spec_of(gate)
    assert list(s) == list(TR.SPEC_KEYS)
    assert TR.validate_spec(s) is not None
    polar, mu = I4.LINES[3]
    assert (s["run_id"], s["name"], s["arm"], s["seed"], s["attempt"]) == \
        ("exp07-todo6-l3_adapt_s1_a100_a1", "l3_adapt_s1", "adapt", 1, 1)
    assert (s["B0"], s["batch_step"], s["token_cap"]) == (RU.B0, RU.STEP_BATCH, RU.TOKEN_CAP)
    assert (s["B_cap"], s["lr_fit"], s["c3"], s["c_r"]) == (1048576, dict(alpha=-3.1, gamma=-0.62), 0.5, None)
    assert (s["mu"], s["polar"], s["microbatch_seqs"]) == (mu, polar, I4.MBS)
    assert (s["warmup_steps"], s["val_subset_m"], s["val_microbatch_seqs"], s["fine_margin"]) == \
        (I4.WARMUP_STEPS, I4.VAL_SUBSET_M, I4.VAL_MBS, I4.FINE_MARGIN)
    assert (s["aux_mult"], s["ewa_taus"], s["ewa_radius"], s["target_loss"]) == (1.25, [0.9], ["keep"], 3.4)
    assert s["stop_versions"] == list(VERSIONS) and s["test"] is None
    assert s["probe"] == dict(PROBE, probe_mbs=R5.PROBE_MBS)
    assert (s["data_dir"], s["reserved_files"]) == ("/x/data", "/x/reserved_files.json")
    r = spec_of(gate, arm="ramp", seed=3, attempt=2, gpu_kind="h100", selected_version=VERSIONS[1])
    assert (r["run_id"], r["c3"], r["c_r"], r["stop_versions"]) == \
        ("exp07-todo6-l3_ramp_s3_h100_a2", None, 0.125, [VERSIONS[1]])
    assert "0.0" not in r["run_id"] and "lr" not in r["run_id"]  # no learning rate in the run_id


@pytest.mark.parametrize("change, kw, match", [
    (dict(action="do_not_run"), {}, "do_not_run"),
    (dict(action="run_adaptive_only"), dict(arm="ramp"), "does not run the ramp"),
    ({}, dict(arm="fixed"), "arm is not adapt or ramp"),
    ({}, dict(seed=4), "seed is not 1 to n"),
    ({}, dict(seed=0), "seed is not 1 to n"),
    ({}, dict(attempt=0), "attempt"),
    ({}, dict(gpu_kind="l4"), "gpu_kind"),
    ({}, dict(seed=2, selected_version="ewa0.5:keep"), "selected version"),
    ({}, dict(probe=dict(PROBE, probe_mbs=1)), "probe is not"),
    (dict(B_cap=1048576 + 65536), {}, "the spec built is not valid"),
    (dict(format="other"), {}, "format"),
    (dict(inputs=dict(files=dict(INPUTS, figa_refit="c" * 64))), {}, "inputs read now"),
])
def test_9_c_run_spec_stops(tmp_path, change, kw, match):
    gate = make_gate(tmp_path / "gate", **change)
    with pytest.raises(StopAndAsk, match=match):
        spec_of(gate, **kw)


def test_9_d_run_spec_stops_for_lstar_and_the_manifest(tmp_path):
    gate = make_gate(tmp_path / "gate")
    with pytest.raises(StopAndAsk, match="L\\* is not stage 3's target_loss"):
        PL.run_spec(gate, inp_of(L_star=3.41), dict(FIXED), arm="adapt", seed=1, attempt=1, gpu_kind="a100",
                    selected_version=None, data_dir="/x", reserved_files="/x", probe=dict(PROBE))
    g = json.loads((gate / "gate.json").read_text())
    (gate / "gate.json").write_text(json.dumps(dict(g, n=3)))  # the manifest's SHA-256 is now another file's
    with pytest.raises(StopAndAsk, match="manifest"):
        spec_of(gate)


# ----------------------------------------------------------------------------- run_order and next_action

G2 = dict(action="run_both", n=2)
G1A = dict(action="run_adaptive_only", n=1)


def tr(*statuses, released=None, **kw):
    out = []
    for i, st in enumerate(statuses, start=1):
        t = dict(attempt=i, status=st)
        if st == "ask" and released is not None and i == len(statuses):
            t["released"] = released
        out.append(t)
    if out:
        out[-1].update(kw)
    return out


def val_rows(cross):
    """Rows whose version v reaches 1.0 first at step cross[v] (made up), every 10 steps to 60."""
    rows = []
    for s in range(0, 70, 10):
        rows.append(dict(step=s, tokens=s * 65536, kinds=["coarse"],
                         versions={v: dict(loss=0.5 if s >= cross[v] else 2.0) for v in VERSIONS}))
    rows.append(dict(step=35, tokens=35 * 65536, kinds=["extra"], versions={v: dict(loss=0.1) for v in VERSIONS}))
    return rows


SEED1 = dict(val_rows=val_rows({"raw": 40, "ewa0.9:keep": 30}), target_loss=1.0, stop_versions=list(VERSIONS))


def test_9_e_run_order():
    assert PL.run_order(G2) == ["l3_adapt_s1", "l3_ramp_s1", "l3_adapt_s2", "l3_ramp_s2", "l3_adapt_s3",
                                "l3_ramp_s3"]
    assert PL.run_order(G1A) == ["l3_adapt_s1", "l3_adapt_s2"]


def test_9_f_selected_version_is_best_S():
    t = dict(SEED1)
    assert PL.selected_version(t) == "ewa0.9:keep"
    rows = [r for r in t["val_rows"] if "extra" not in r["kinds"]]
    S, v = FA.best_S(rows, 1.0, list(VERSIONS))
    assert v == "ewa0.9:keep" and 20 < S <= 30  # crossing_steps interpolates between the rows
    # the extra row (step 35, below the target for both) is left out; a tie goes to the first of stop_versions
    assert PL.selected_version(dict(t, val_rows=val_rows({"raw": 30, "ewa0.9:keep": 30}))) == "raw"
    assert PL.selected_version(dict(t, stop_versions=["raw"])) == "raw"
    with pytest.raises(StopAndAsk, match="no version below"):
        PL.selected_version(dict(t, target_loss=0.1))


@pytest.mark.parametrize("attempts, expected", [
    ({}, ("start", "l3_adapt_s1", 1, None)),
    ({"l3_adapt_s1": tr("interrupted")}, ("resume", "l3_adapt_s1", 1, None)),
    ({"l3_adapt_s1": tr("resume_refused")}, ("start", "l3_adapt_s1", 2, None)),
    ({"l3_adapt_s1": tr("ask")}, ("ask", "l3_adapt_s1", 1, None)),
    ({"l3_adapt_s1": tr("ask", released=False)}, ("ask", "l3_adapt_s1", 1, None)),
    ({"l3_adapt_s1": tr("ask", released=True)}, ("start", "l3_adapt_s1", 2, None)),
    ({"l3_adapt_s1": tr("resume_refused", "ask", "ask", released=True)}, ("start", "l3_adapt_s1", 4, None)),
    ({"l3_adapt_s1": tr("reached", **SEED1)}, ("start", "l3_ramp_s1", 1, None)),
    ({"l3_adapt_s1": tr("reached", **SEED1), "l3_ramp_s1": tr("reached", **SEED1)},
     ("start", "l3_adapt_s2", 1, "ewa0.9:keep")),
    ({"l3_adapt_s1": tr("reached", **SEED1),
      "l3_ramp_s1": tr("reached", **dict(SEED1, val_rows=val_rows({"raw": 20, "ewa0.9:keep": 30}))),
      "l3_adapt_s2": tr("reached")},
     ("start", "l3_ramp_s2", 1, "raw")),
    # the adaptive seed 1 did not reach: nothing else runs
    ({"l3_adapt_s1": tr("unreached")}, ("done", None, None, None)),
    ({"l3_adapt_s1": tr("diverged")}, ("done", None, None, None)),
    ({"l3_adapt_s1": tr("resume_refused", "estimate_failed")},
     ("done", None, None, None)),
    # the ramp's seed 1 did not reach: the ramp's later seeds are left out, the adaptive arm goes on
    ({"l3_adapt_s1": tr("reached", **SEED1), "l3_ramp_s1": tr("diverged")}, ("start", "l3_adapt_s2", 1,
                                                                             "ewa0.9:keep")),
    ({"l3_adapt_s1": tr("reached", **SEED1), "l3_ramp_s1": tr("unreached"), "l3_adapt_s2": tr("reached"),
      "l3_adapt_s3": tr("unreached")}, ("done", None, None, None)),
    # a later seed that ends unreached does not stop the others
    ({"l3_adapt_s1": tr("reached", **SEED1), "l3_ramp_s1": tr("reached", **SEED1), "l3_adapt_s2": tr("unreached")},
     ("start", "l3_ramp_s2", 1, "ewa0.9:keep")),
    # stopped at the cap: done, whatever is left
    ({"l3_adapt_s1": tr("reached", **SEED1), "l3_ramp_s1": tr("stopped_at_cap")}, ("done", None, None, None)),
    ({"l3_adapt_s1": tr("resume_refused", "stopped_at_cap")},
     ("done", None, None, None)),
])
def test_9_g_next_action(attempts, expected):
    a = PL.next_action(G2, attempts)
    assert set(a) == {"action", "name", "attempt", "selected_version", "reason"}
    assert (a["action"], a["name"], a["attempt"], a["selected_version"]) == expected
    if expected[0] == "done":
        last = [t[-1]["status"] for t in attempts.values()]
        assert a["reason"] == ("stopped_at_cap" if "stopped_at_cap" in last else "all runs are over")


def test_9_h_next_action_all_over_and_adaptive_only():
    done = {n: tr("reached", **SEED1) for n in PL.run_order(G2)}
    assert PL.next_action(G2, done)["action"] == "done"
    a = PL.next_action(G1A, {"l3_adapt_s1": tr("reached", **SEED1)})
    assert (a["action"], a["name"], a["selected_version"]) == ("start", "l3_adapt_s2", "ewa0.9:keep")


@pytest.mark.parametrize("attempts, match", [
    ({"l3_fixed_s1": tr("reached")}, "is not a run"),
    ({"l3_ramp_s1": tr("reached")}, "is not a run"),  # run_adaptive_only has no ramp
    ({"l3_adapt_s1": [dict(attempt=2, status="reached")]}, "attempt or status"),
    ({"l3_adapt_s1": [dict(attempt=1, status="complete")]}, "attempt or status"),
    ({"l3_adapt_s1": tr("reached", "reached")}, "follows a finished"),
    ({"l3_adapt_s1": tr("interrupted", "reached")}, "follows a finished or interrupted"),
    ({"l3_adapt_s1": tr("unreached"), "l3_adapt_s2": tr("reached")}, "the rules leave it out"),
])
def test_9_i_next_action_stops(attempts, match):
    with pytest.raises(StopAndAsk, match=match):
        PL.next_action(G1A, attempts)


def test_9_j_a_later_seed_needs_seed_1_reached():
    # the order cannot get there otherwise; a made-up seed-1 trial without val rows below the target stops
    with pytest.raises(StopAndAsk, match="no version below"):
        PL.next_action(G2, {"l3_adapt_s1": tr("reached", **dict(SEED1, target_loss=0.1)),
                            "l3_ramp_s1": tr("reached", **SEED1)})


# ----------------------------------------------------------------------------- runs_summary

def fake_run(root, name, *, status, stop_versions, batches=((1, 9, 65536), (10, 12, 131072)), with_end=True):
    """A run folder as todo6_train writes it (the keys runs_summary reads), with made-up values."""
    arm, seed = name.split("_")[1], int(name.split("_s")[-1])
    rid = f"exp07-todo6-{name}_a100_a1"
    d = Path(root) / rid
    d.mkdir(parents=True)
    spec = dict(name=name, arm=arm, seed=seed, test=None, ewa_taus=[0.9], ewa_radius=["keep"], warmup_steps=0,
                stop_versions=list(stop_versions))
    (d / "config.json").write_text(json.dumps(dict(spec=spec)))
    loss, tok = [], 0
    for a, b, B in batches:
        for s in range(a, b + 1):
            tok += B
            loss.append(dict(step=s, tokens=tok, batch=B, train_loss=5.0))
    (d / "train_loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in loss))
    vals = [dict(step=s, tokens=s * 65536, kinds=["coarse"], versions={v: dict(loss=4.0) for v in VERSIONS},
                 train_time_s=float(s)) for s in (0, 7, 9)]
    vals.append(dict(step=9, tokens=9 * 65536, kinds=["extra"], versions={}, train_time_s=9.5))
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in vals))
    values = {v: dict(token=1e5) for v in AN.VALUE_NAMES} if arm == "adapt" else None
    dec = dict(j=1, step=9, tokens=9 * 65536, arm=arm, batch_before=65536, batch_after=131072, x=2.0, m=None,
               marks=[], kept_nonfinite=False, near_border=False, values=values, diagnostics=None, estimate=None,
               estimate_seconds=12.5 if arm == "adapt" else 0.0, steps_since_switch=9, ckpt=None,
               settings_after=None, written_at="2026-12-27T00:00:00Z")
    (d / "decisions.jsonl").write_text(json.dumps(dec) + "\n")
    if with_end:
        end = dict(status="complete", stop_reason="target_reached", train_time_s=33.0, estimate_seconds_total=12.5)
        if status == "unreached":
            end["stop_reason"] = "token_cap"
        if status in ("diverged", "estimate_failed"):
            end = dict(end, status="nonfinite" if status == "diverged" else status, stop_reason=None)
        (d / "end.json").write_text(json.dumps(end))
    return rid


@pytest.fixture(scope="module")
def ramp_run(tmp_path_factory):
    """A real CPU run of the ramp arm (test null), ended by its token cap: status unreached."""
    root = tmp_path_factory.mktemp("p19a_plan")
    data = W.make_data(root / "data")
    spec = W.spec(data, arm="ramp", token_cap=1300)
    sp = W.write_spec(root / "ramp.json", spec)
    assert W.run_here(W.run_args(sp, root / "runs", root / "mirror", root / "plog" / "p.jsonl")) == 0
    yield dict(root=root, rid=spec["run_id"])
    W.drop_pt(root)


@SLOW
def test_9_k_runs_summary_passes_check_runs_and_run_shape(ramp_run, tmp_path):
    runs = ramp_run["root"] / "runs"
    a1 = fake_run(runs, "l3_adapt_s1", status="reached", stop_versions=VERSIONS)
    a2 = fake_run(runs, "l3_adapt_s2", status="reached", stop_versions=["ewa0.9:keep"])
    a3 = fake_run(runs, "l3_adapt_s3", status="unreached", stop_versions=["ewa0.9:keep"])
    attempts = {"l3_adapt_s1": tr("reached", run_id=a1), "l3_ramp_s1": tr("unreached", run_id=ramp_run["rid"]),
                "l3_adapt_s2": tr("resume_refused", "reached", run_id=a2), "l3_adapt_s3": tr("unreached", run_id=a3)}
    doc = PL.runs_summary(runs, attempts, G2, "a100", ["NVIDIA A100-SXM4-40GB"], False)
    assert doc["format"] == AN.RUNS_FORMAT and [r["name"] for r in doc["runs"]] == \
        ["l3_adapt_s1", "l3_ramp_s1", "l3_adapt_s2", "l3_adapt_s3"]
    rs = AN.check_runs(json.loads(json.dumps(doc)))
    assert AN.run_shape(rs["runs"], "run_both", 2, False) is not None
    by = {r["name"]: r for r in doc["runs"]}
    for r in doc["runs"]:
        assert list(r) == list(AN.RUN_KEYS) and list(r["config"]) == list(AN.CONFIG_KEYS)
        for d in r["decisions"]:
            assert list(d) == list(AN.DECISION_KEYS)
        assert all("extra" not in v["kinds"] and list(v) == ["step", "tokens", "kinds", "versions"]
                   for v in r["val_rows"])
    assert (by["l3_adapt_s1"]["selected_version"], by["l3_adapt_s2"]["selected_version"]) == (None, "ewa0.9:keep")
    assert by["l3_adapt_s2"]["batches"] == [dict(from_step=1, to_step=9, batch=65536),
                                            dict(from_step=10, to_step=12, batch=131072)]
    assert (by["l3_adapt_s1"]["train_time_s"], by["l3_adapt_s1"]["estimate_seconds_total"]) == (33.0, 12.5)
    # the real ramp run: read from what todo6_train wrote
    rd = runs / ramp_run["rid"]
    end = json.loads((rd / "end.json").read_text())
    assert (end["status"], end["stop_reason"]) == ("complete", "token_cap")
    r = by["l3_ramp_s1"]
    assert r["status"] == "unreached" and r["train_time_s"] == end["train_time_s"]
    assert r["estimate_seconds_total"] == 0.0 and all(d["values"] is None for d in r["decisions"])
    assert [b["batch"] for b in r["batches"]] == sorted({x["batch"] for x in W.rows(rd / "train_loss.jsonl")})
    assert len(r["val_rows"]) == len([x for x in W.rows(rd / "val.jsonl") if "extra" not in x["kinds"]])
    assert r["batches"][-1]["to_step"] == end["steps"]


def test_9_l_runs_summary_at_the_cap_without_end_json(tmp_path):
    runs = tmp_path / "runs"
    a1 = fake_run(runs, "l3_adapt_s1", status="reached", stop_versions=VERSIONS)
    r1 = fake_run(runs, "l3_ramp_s1", status="stopped_at_cap", stop_versions=VERSIONS, with_end=False)
    attempts = {"l3_adapt_s1": tr("reached", run_id=a1), "l3_ramp_s1": tr("stopped_at_cap", run_id=r1)}
    doc = PL.runs_summary(runs, attempts, G2, "h100", [], True)
    rs = AN.check_runs(json.loads(json.dumps(doc)))
    AN.run_shape(rs["runs"], "run_both", 2, True)
    r = doc["runs"][1]
    assert r["status"] == "stopped_at_cap"
    assert (r["train_time_s"], r["estimate_seconds_total"]) == (9.5, 0.0)  # the last val row's (extra too)
    a = PL.next_action(G2, attempts)
    assert (a["action"], a["reason"]) == ("done", "stopped_at_cap")
    # stopped_at_cap false with a run stopped at the cap: run_shape stops
    with pytest.raises(StopAndAsk):
        PL.runs_summary(runs, attempts, G2, "h100", [], False)


def test_9_m_runs_summary_stops(tmp_path):
    runs = tmp_path / "runs"
    a1 = fake_run(runs, "l3_adapt_s1", status="reached", stop_versions=VERSIONS)
    # end.json of another end than the trial's status
    with pytest.raises(StopAndAsk, match="is not that of a unreached trial"):
        PL.runs_summary(runs, {"l3_adapt_s1": tr("unreached", run_id=a1)}, G1A, "a100", [], False)
    # a missing run with nothing to explain it
    with pytest.raises(StopAndAsk, match="missing"):
        PL.runs_summary(runs, {"l3_adapt_s1": tr("reached", run_id=a1)}, G1A, "a100", [], False)
    # a test's run folder (spec test not null)
    cfg = json.loads((runs / a1 / "config.json").read_text())
    cfg["spec"]["test"] = dict(stop_after_decision=1)
    (runs / a1 / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(StopAndAsk, match="a test's"):
        PL.runs_summary(runs, {"l3_adapt_s1": tr("reached", run_id=a1)}, G1A, "a100", [], False)
    # train_loss steps with a gap
    a2 = fake_run(tmp_path / "r2", "l3_adapt_s1", status="reached", stop_versions=VERSIONS,
                  batches=((1, 3, 65536), (5, 6, 65536)))
    with pytest.raises(StopAndAsk, match="not 1, 2, 3"):
        PL.runs_summary(tmp_path / "r2", {"l3_adapt_s1": tr("reached", run_id=a2)}, G1A, "a100", [], True)


# ----------------------------------------------------------------------------- gpu_work_seconds

def plog(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def at(m, s):
    return f"2026-12-27T10:{m:02d}:{s:02d}Z"


def test_9_n_gpu_work_seconds(tmp_path):
    a = plog(tmp_path / "a.jsonl", [
        dict(kind="process_start", process="A", role="train", at=at(0, 0)),
        dict(kind="alive", process="A", at=at(0, 5)),
        dict(kind="process_end", process="A", at=at(0, 10))])
    b = plog(tmp_path / "b.jsonl", [  # overlaps A: counted once
        dict(kind="process_start", process="B", role="estimate", at=at(0, 5)),
        dict(kind="process_end", process="B", at=at(0, 20))])
    c = plog(tmp_path / "c.jsonl", [  # no process_end: to its last row
        dict(kind="process_start", process="C", role="gputest", at=at(1, 0)),
        dict(kind="alive", process="C", at=at(1, 3))])
    d = plog(tmp_path / "d.jsonl", [  # another role: not counted
        dict(kind="process_start", process="D", role="check", at=at(2, 0)),
        dict(kind="process_end", process="D", at=at(3, 0))])
    r = PL.gpu_work_seconds([a, b, c, d])
    assert r == dict(seconds=23.0, no_process_end=["C"], intervals=3)
    assert PL.gpu_work_seconds([]) == dict(seconds=0.0, no_process_end=[], intervals=0)
    # inside another: still counted once
    e = plog(tmp_path / "e.jsonl", [dict(kind="process_start", process="E", role="train", at=at(0, 2)),
                                    dict(kind="process_end", process="E", at=at(0, 4))])
    assert PL.gpu_work_seconds([a, e])["seconds"] == 10.0
    for bad in ("not json", json.dumps(dict(kind="alive", process="A")),
                json.dumps(dict(kind="alive", process="A", at="2026-12-27 10:00:00"))):
        f = tmp_path / "bad.jsonl"
        f.write_text(a.read_text() + bad + "\n")
        with pytest.raises(StopAndAsk, match="bad.jsonl"):
            PL.gpu_work_seconds([f])


def test_9_o_gpu_work_seconds_reads_todo6_trains_process_log(tmp_path):
    log = TR.ProcessLog(tmp_path / "p.jsonl", "proc")
    log.start("train", ["run"], {})
    log.end(0, "complete", None)
    r = PL.gpu_work_seconds([tmp_path / "p.jsonl"])
    assert r["intervals"] == 1 and r["no_process_end"] == [] and 0.0 <= r["seconds"] <= 2.0
