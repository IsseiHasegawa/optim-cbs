"""exp07 part 19a (the request of 2026-12-27, sec. 8.1 items 1, 2, 3, 6, 7 and 8): todo6_train's new path against
train_exp07's at a constant batch, the variable batch with fake estimates, the order at a decision point, the ways a
run stops, the process records and the screen. CPU only, compile off, made-up values (the world of
test_exp07_part19a_world.py). Tests that train are SLOW.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part19a_world as W  # noqa: E402

T, C, RU, TR = W.T, W.C, W.RU, W.TR
SLOW = W.SLOW
FAKE = {"1": 128.0, "2": 192.0, "3": 192.0}  # c3 = 1: x = 2, 3, 3 at B0 = 64
BATCHES = (128, 192, 192)
SCREEN_LINE = re.compile(r"^(todo6_train run: start l3_(adapt|ramp|fixed)_s[0-9]+ attempt [0-9]+"
                         r"|decision j=[0-9]+: done \([0-9]+\.[0-9] s since the run's start; this decision "
                         r"[0-9]+\.[0-9] s\)"
                         r"|todo6_train run: end l3_(adapt|ramp|fixed)_s[0-9]+ attempt [0-9]+: status [a-z_]+, "
                         r"stop_reason [a-z_A-Z]+(, max_gpu_memory_allocated_bytes [0-9]+)?"
                         r"|todo6_train run: resume from slot [ab]"
                         r"|todo6_train run: (resume_mismatch|no_usable_slot) \(nothing changed\)"
                         r"|todo6_train run: stopped \([A-Za-z]+\))$")


def args_of(root, spec, *extra, plog="p.jsonl"):
    sp = W.write_spec(root / f"{spec['run_id']}.spec.json", spec)
    return W.run_args(sp, root / "out", root / "mirror", root / "plog" / plog, *extra)


def run_dir(root, spec):
    return root / "out" / spec["run_id"]


def no_numbers_but_steps(text, values):
    """None of the made-up values (losses, estimates, batches, LRs) is in the text."""
    for v in values:
        assert repr(v) not in text and f"{v}" not in text, v


# ----------------------------------------------------------------------------- item 1: the new path and the present one

@pytest.fixture(scope="module")
def constant(tmp_path_factory):
    root = tmp_path_factory.mktemp("p19a_const")
    data = W.make_data(root / "data")
    s1 = 9  # T_4 = 566 tokens: ceil(566 / 64)
    present = dict(run_id="present", polar="ns5", mu=0.95, batch_tokens=W.B0, lr_ref=0.018, aux_mult=1.0,
                   warmup_steps=0, seed=1, microbatch_seqs=1, max_steps=s1, data_dir=str(data.dir),
                   reserved_files=str(data.json), ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8,
                   val_microbatch_seqs=1, val_grid="grid", target_loss=W.TARGET, fine_margin=0.3,
                   fine_from_start=False, stop_at_target=True, stop_versions=list(W.VERSIONS), ckpt_grid=4)
    with W.small_sizes(), W.full_float32(), W.process_state():
        res = T.run_all([T.validate_run(present, W.SEQ, W.VCS)], root / "present", device=W.CPU, compile_on=False,
                        process=dict(test=True), code="", on_nonfinite="stop_process", resume_every="none",
                        seq_len=W.SEQ, val_class_seqs=W.VCS, restore_check="always")
    assert res.exit_code == 0
    spec = W.spec(data, arm="fixed", test=dict(lr_ref_constant=0.018, stop_after_decision=1))
    assert W.run_here(args_of(root, spec)) == 0
    yield dict(root=root, s1=s1, present=root / "present" / "present", new=run_dir(root, spec))
    W.drop_pt(root)


@SLOW
def test_1_a_a_constant_batch_is_train_exp07_bit_for_bit(constant):
    s1 = constant["s1"]
    with W.small_sizes():
        assert s1 in T.grid_steps(W.B0, s1, 4) and RU.decision_crossed((s1 - 1) * W.B0, s1 * W.B0) == 1
    a = torch.load(constant["present"] / "ckpt" / T.ckpt_name(s1), map_location="cpu", weights_only=False)
    b = torch.load(constant["new"] / "ckpt" / T.ckpt_name(s1), map_location="cpu", weights_only=False)
    W.same(a["params"], b["params"])
    W.same(a["momentum"], b["momentum"])
    assert b["meta"]["grad_scale"] == 1.0 and b["meta"]["momentum_scale"] == 1.0

    def vals(d):
        return [(r["step"], r["tokens"], {v: e["loss"] for v, e in r["versions"].items()})
                for r in W.rows(d / "val.jsonl")]
    assert vals(constant["present"]) == vals(constant["new"]) and len(vals(constant["new"])) >= 3
    la = [(r["step"], r["tokens"], r["train_loss"], r["lr_mult"]) for r in W.rows(constant["present"] / "train_loss.jsonl")]
    lb = [(r["step"], r["tokens"], r["train_loss"], r["lr_mult"]) for r in W.rows(constant["new"] / "train_loss.jsonl")]
    assert la == lb and len(la) == s1
    end = json.loads((constant["new"] / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["decisions"], end["switches"]) == ("complete", "test_stop", 0, 0)


def test_1_b_the_grid_steps_are_train_exp07s():
    with W.small_sizes():
        for B in (64, 128, 192, 320):
            for every in (1, 4):
                assert TR.grid_steps_of(B, 60, every) == T.grid_steps(B, 60, every)
    for B in (65536, 131072, 524288):
        for every in (1, 4):
            assert TR.grid_steps_of(B, 200, every) == T.grid_steps(B, 200, every)


# ----------------------------------------------------------------------------- items 2, 6, 7, 8: the adaptive run

@pytest.fixture(scope="module")
def adapt(tmp_path_factory):
    """The adaptive arm with fake estimates (128, 192, 192 at c3 = 1), stop_after_decision 3 (the run ends after the
    decision at step 13, before its state), states at 9, 11 and 12; apply_batch and the gradient scale watched; the
    screen captured; alive rows every 0.05 s."""
    root = tmp_path_factory.mktemp("p19a_adapt")
    data = W.make_data(root / "data")
    spec = W.spec(data, test=dict(fake_estimates=dict(FAKE), stop_after_decision=3))
    switches, scales, metas, moms = [], [], [], {}
    real_apply, real_mul = TR.apply_batch, torch._foreach_mul_
    rd = run_dir(root, spec)

    def apply_spy(optimizers, hp, old_beta2):
        before = {id(p): (st["exp_avg_sq"].clone(), float(st["step"])) for g in optimizers[0].param_groups
                  for p in g["params"] if (st := optimizers[0].state[p])}
        out = real_apply(optimizers, hp, old_beta2)
        after = {id(p): optimizers[0].state[p]["exp_avg_sq"].clone() for g in optimizers[0].param_groups
                 for p in g["params"] if optimizers[0].state[p]}
        switches.append(dict(hp=dict(hp), old_beta2=old_beta2, out=out, before=before, after=after,
                             betas=[g["betas"] for g in optimizers[0].param_groups],
                             adam_lr=[(g["lr"], g["initial_lr"]) for g in optimizers[0].param_groups],
                             muon_lr=[(g["lr"], g["initial_lr"]) for g in optimizers[1].param_groups]))
        return out

    def mul_spy(tensors, scalar, *a, **k):
        if isinstance(scalar, float) and scalar in (0.5, 1 / 3):  # B0 / B at 128 and 192
            scales.append((len(tensors), scalar))
        return real_mul(tensors, scalar, *a, **k)

    def hook(event, step):
        if event == "state":
            last = W.rows(rd / "state_index.jsonl")[-1]
            metas.append((step, W.state_meta(rd / last["file"])))
            if step in (9, 11):
                st = torch.load(rd / last["file"], map_location="cpu", weights_only=True)
                moms[step] = [v["momentum"].clone() for _, v in sorted(st["optim_muonh"]["state"].items())]
    TR.apply_batch, torch._foreach_mul_ = apply_spy, mul_spy
    old_alive = TR.ALIVE_S
    TR.ALIVE_S = 0.05
    try:
        code, screen = W.screen_of(W.run_here, args_of(root, spec, "--state-at-steps", "9,11,12"), hook=hook)
    finally:
        TR.apply_batch, torch._foreach_mul_, TR.ALIVE_S = real_apply, real_mul, old_alive
    yield dict(root=root, data=data, spec=spec, rd=rd, code=code, screen=screen, switches=switches, scales=scales,
               metas=metas, moms=moms)
    W.drop_pt(root)


@SLOW
def test_2_a_decision_points_batches_tokens_and_data_position(adapt):
    assert adapt["code"] == 0
    rd = adapt["rd"]
    loss = W.rows(rd / "train_loss.jsonl")
    decs = W.rows(rd / "decisions.jsonl")
    with W.small_sizes():
        tok, B, at = 0, W.B0, []
        for r in loss:
            before, tok = tok, tok + B
            assert (r["batch"], r["tokens"]) == (B, tok)
            j = RU.decision_crossed(before, tok)
            if j is not None:
                at.append((j, r["step"], tok))
                B = BATCHES[j - 1]
    assert [(d["j"], d["step"], d["tokens"]) for d in decs] == at == [(1, 9, 576), (2, 11, 832), (3, 13, 1216)]
    assert [(d["batch_before"], d["batch_after"]) for d in decs] == [(64, 128), (128, 192), (192, 192)]
    assert [d["steps_since_switch"] for d in decs] == [9, 2, 2]
    # the stream's position is the cumulative tokens at every state (sec. 2.4)
    assert [s for s, _ in adapt["metas"]] == [9, 11, 12]
    for s, meta in adapt["metas"]:
        assert meta["data_position"] == meta["tokens"] == next(r["tokens"] for r in loss if r["step"] == s)
    # every val row's tokens are the cumulative tokens of its step
    tokens = {0: 0, **{r["step"]: r["tokens"] for r in loss}}
    for r in W.rows(rd / "val.jsonl"):
        assert r["tokens"] == tokens[r["step"]]
    end = json.loads((rd / "end.json").read_text())
    assert (end["tokens"], end["final_batch"], end["decisions"], end["switches"]) == (1216, 192, 3, 2)


@SLOW
def test_2_b_lr_betas_exp_avg_sq_and_the_gradient_scale(adapt):
    with W.small_sizes():
        spec = TR.validate_spec(adapt["spec"], W.SEQ, W.VCS)
        hp = {B: TR.hparams(spec, B) for B in (64, 128, 192)}
    loss = W.rows(adapt["rd"] / "train_loss.jsonl")
    for r in loss:
        h = hp[r["batch"]]
        assert r["matrix_lr"] == h["muon_lr"] * r["lr_mult"] and r["adam_beta2"] == h["adam_beta2"]
    # two switches (j = 1 and 2), each by sec. 2.3's formula, read from the optimizer as it was changed
    sw = adapt["switches"]
    assert [s["hp"]["kappa"] for s in sw] == [128 / 524288, 192 / 524288]
    for s, (Bo, Bn, step) in zip(sw, ((64, 128, 9), (128, 192, 11))):
        b2o, b2n = hp[Bo]["adam_beta2"], hp[Bn]["adam_beta2"]
        assert s["old_beta2"] == b2o and s["out"] == ((1 - b2n ** step) / (1 - b2o ** step), float(step))
        for pid, (v, t) in s["before"].items():
            assert t == float(step)
            assert torch.equal(s["after"][pid], v * s["out"][0])
        assert all(b == (hp[Bn]["adam_beta1"], b2n) for b in s["betas"])
        assert s["adam_lr"] == [(hp[Bn][k], hp[Bn][k]) for k in ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")]
        assert all(m == (hp[Bn]["muon_lr"], hp[Bn]["muon_lr"]) for m in s["muon_lr"])
    decs = W.rows(adapt["rd"] / "decisions.jsonl")
    for d, s in zip(decs[:2], sw):
        sa = d["settings_after"]
        assert (sa["exp_avg_sq_factor"], sa["exp_avg_sq_t"]) == s["out"]
        assert sa["grad_scale"] == W.B0 / d["batch_after"]
        assert sa["muon_lr"] == hp[d["batch_after"]]["muon_lr"] and sa["adam_beta2"] == hp[d["batch_after"]]["adam_beta2"]
    assert decs[2]["settings_after"] is None
    # the gradient scale B0 / B on every step at a batch above B0: steps 10 and 11 at 128, 12 and 13 at 192
    n = len(torch.load(adapt["rd"] / "ckpt" / T.ckpt_name(9), map_location="cpu", weights_only=False)["params"])
    assert adapt["scales"] == [(n, 0.5), (n, 0.5), (n, 1 / 3), (n, 1 / 3)]


@SLOW
def test_2_c_the_checkpoints_momentum_scale_and_meta(adapt):
    rd = adapt["rd"]
    decs = W.rows(rd / "decisions.jsonl")
    assert sorted(p.name for p in (rd / "ckpt").glob("*.pt")) == [T.ckpt_name(s) for s in (9, 11, 13)]
    for d in decs:
        ck = torch.load(rd / d["ckpt"]["file"], map_location="cpu", weights_only=False)
        m = ck["meta"]
        B = d["batch_before"]
        assert (m["step"], m["tokens"], m["batch_tokens"], m["kappa"]) == (d["step"], d["tokens"], B, B / 524288)
        assert (m["grad_scale"], m["momentum_scale"], m["momentum_unit"]) == (W.B0 / B, B / W.B0, TR.MOMENTUM_UNIT)
        assert C.sha256_file(rd / d["ckpt"]["file"]) == d["ckpt"]["sha256"]
    # the checkpoint's momentum is the optimizer's (kept in B0 units) times B / B0: the states written after the
    # decisions at steps 9 and 11 (read in the hook, before the run's end blanked the slots) hold the optimizer's
    # momentum, which a switch does not change
    for step, factor in ((9, 1.0), (11, 2.0)):
        ck = torch.load(rd / "ckpt" / T.ckpt_name(step), map_location="cpu", weights_only=False)
        moms = adapt["moms"][step]
        assert len(moms) == len(ck["momentum"]) > 0
        # MuonH keeps its parameters sorted by size (largest first, a stable sort): the state's order
        order = sorted(ck["momentum"].items(), key=lambda kv: kv[1].size(), reverse=True)
        for (_, a), b in zip(order, moms):
            assert torch.equal(a, b * factor)


@SLOW
def test_6_a_stop_after_decision_end_keys_and_blank_slots(adapt):
    rd = adapt["rd"]
    end = json.loads((rd / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["steps"]) == ("complete", "test_stop", 13)
    for k in ("tokens", "final_batch", "decisions", "estimate_seconds_total", "switches"):
        assert k in end
    for slot in ("a", "b"):
        assert (rd / "resume" / f"state_{slot}.pt").read_bytes() == T.SLOT_BLANK


@SLOW
def test_7_a_process_records_of_a_rule_end(adapt):
    rows = W.plog_rows(adapt["root"] / "plog" / "p.jsonl")
    assert rows[0]["kind"] == "process_start" and rows[-1]["kind"] == "process_end"
    assert rows[-1]["exit_code"] == 0 and rows[-1]["ended_by"] == "complete" and rows[-1]["error"] is None
    s = rows[0]
    assert (s["role"], s["run_id"], s["pid"]) == ("train", adapt["spec"]["run_id"], s["pid"])
    for k in ("kind", "process", "role", "at", "runtime_id", "boot_id", "pid", "gpu_name", "argv", "code_sha256",
              "run_id", "spec_sha256"):
        assert k in s
    alive = [r for r in rows if r["kind"] == "alive"]
    assert len(alive) >= 5 and all(r["process"] == s["process"] for r in rows)
    assert [r["kind"] for r in rows].count("process_start") == 1 and [r["kind"] for r in rows].count("process_end") == 1


@SLOW
def test_8_a_the_screen_has_no_value(adapt):
    lines = adapt["screen"].strip().splitlines()
    assert all(SCREEN_LINE.match(x) for x in lines), [x for x in lines if not SCREEN_LINE.match(x)]
    assert adapt["spec"]["run_id"] not in adapt["screen"]
    loss = W.rows(adapt["rd"] / "train_loss.jsonl")
    vals = [e["loss"] for r in W.rows(adapt["rd"] / "val.jsonl") for e in r["versions"].values()]
    no_numbers_but_steps(adapt["screen"], [r["train_loss"] for r in loss] + vals + [r["matrix_lr"] for r in loss]
                         + [128, 192, 576, 832, 1216, 0.018] + list(FAKE.values()))
    # the process records hold no value either: no loss, token, batch or LR
    text = (adapt["root"] / "plog" / "p.jsonl").read_text()
    no_numbers_but_steps(text, [r["train_loss"] for r in loss] + vals + [r["matrix_lr"] for r in loss])
    for k in ("loss", "tokens", "batch", "lr", "estimate"):
        assert f'"{k}"' not in text


# ----------------------------------------------------------------------------- item 3: the order at a decision point

@pytest.fixture(scope="module")
def falling(tmp_path_factory):
    """Data on which the val loss falls (5 symbols in training and val): the ramp arm with the fine grid from the
    start (fine_margin 100, target 0) gives the raw losses; then the adaptive arm with a target between the raw
    losses of steps 8 and 9 reaches it at step 9, a decision step."""
    root = tmp_path_factory.mktemp("p19a_fall")
    d = root / "data"
    (d / "train").mkdir(parents=True)
    rng = np.random.default_rng(0)
    W.write_shard(d / "train" / "fineweb_train_000001.bin", rng.integers(0, 5, size=6000))
    W.write_shard(d / "train" / "fineweb_train_000002.bin", rng.integers(0, 5, size=6000))
    W.write_shard(d / "train" / "fineweb_val_000000.bin", rng.integers(0, 5, size=W.VAL_FILE_TOKENS))
    data = W.make_data(root / "probe")  # the probe files (the ramp and the target run use no estimator)
    data.dir = d / "train"
    js = json.loads(data.json.read_text())
    js["train_files"] = ["fineweb_train_000001.bin", "fineweb_train_000002.bin"]
    data.json.write_text(json.dumps(js))
    ramp = W.spec(data, arm="ramp", target_loss=0.0, fine_margin=100.0, stop_versions=["raw"],
                  test=dict(stop_after_decision=2))
    assert W.run_here(args_of(root, ramp)) == 0
    raw = {r["step"]: r["versions"]["raw"]["loss"] for r in W.rows(run_dir(root, ramp) / "val.jsonl")}
    yield dict(root=root, data=data, ramp=ramp, raw=raw)
    W.drop_pt(root)


@SLOW
def test_3_a_the_ramp_has_no_checkpoint_and_no_estimate(falling):
    rd = run_dir(falling["root"], falling["ramp"])
    assert not (rd / "ckpt").exists() and not (rd / "estimates").exists() and not (rd / "estimator").exists()
    decs = W.rows(rd / "decisions.jsonl")
    assert [d["j"] for d in decs] == [1, 2]
    for d in decs:
        assert list(d) == list(TR.DECISION_ROW_KEYS)
        assert d["values"] is None and d["estimate"] is None and d["ckpt"] is None and d["m"] is None
        assert d["marks"] == [] and d["near_border"] is False and d["arm"] == "ramp"
        with W.small_sizes():
            exp = RU.next_batch_ramp(d["batch_before"], d["tokens"], 0.05, 3 * W.B0)
        assert d["batch_after"] == exp["batch"] and d["x"] == exp["x"]


@SLOW
def test_3_b_the_target_reached_at_a_decision_step_has_no_checkpoint_estimate_or_decision(falling):
    raw = falling["raw"]
    assert raw[9] < min(v for s, v in raw.items() if s < 9), raw  # the made-up data's val loss falls
    target = (raw[9] + min(v for s, v in raw.items() if s < 9)) / 2
    root = falling["root"]
    spec = W.spec(falling["data"], run_id="exp07-todo6-l3_adapt_s1_a100_a2", attempt=2, target_loss=target,
                  fine_margin=100.0, stop_versions=["raw"], test=dict(fake_estimates=dict(FAKE)))
    assert W.run_here(args_of(root, spec, plog="t.jsonl")) == 0
    rd = run_dir(root, spec)
    end = json.loads((rd / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["steps"], end["decisions"]) == ("complete", "target_reached", 9, 0)
    assert not (rd / "ckpt").exists() or not any((rd / "ckpt").iterdir())
    assert not (rd / "decisions.jsonl").exists() or W.rows(rd / "decisions.jsonl") == []
    last = W.rows(rd / "val.jsonl")[-1]
    assert last["step"] == 9 and "ckpt" not in last["kinds"]


# ----------------------------------------------------------------------------- item 6: the other ways to stop

@SLOW
def test_6_b_token_cap_the_last_step_within_the_cap(tmp_path):
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data, token_cap=500, test=dict(fake_estimates=dict(FAKE)))
    assert W.run_here(args_of(tmp_path, spec)) == 0
    rd = run_dir(tmp_path, spec)
    end = json.loads((rd / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["steps"], end["tokens"]) == ("complete", "token_cap", 7, 448)
    assert "final" in W.rows(rd / "val.jsonl")[-1]["kinds"] and W.rows(rd / "val.jsonl")[-1]["step"] == 7
    for slot in ("a", "b"):
        p = rd / "resume" / f"state_{slot}.pt"
        assert not p.exists() or p.read_bytes() == T.SLOT_BLANK
    W.drop_pt(tmp_path)


@SLOW
def test_6_c_token_cap_after_a_decision_that_raises_the_batch(tmp_path):
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data, token_cap=650, test=dict(fake_estimates=dict(FAKE)))
    assert W.run_here(args_of(tmp_path, spec)) == 0
    rd = run_dir(tmp_path, spec)
    end = json.loads((rd / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["steps"], end["tokens"]) == ("complete", "token_cap", 9, 576)
    decs = W.rows(rd / "decisions.jsonl")
    assert [(d["j"], d["batch_after"]) for d in decs] == [(1, 128)] and end["final_batch"] == 128
    W.drop_pt(tmp_path)


@SLOW
def test_6_d_nonfinite_ends_the_run(tmp_path):
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data, aux_mult=1e30, test=dict(fake_estimates=dict(FAKE)))
    assert W.run_here(args_of(tmp_path, spec)) == 0  # a rule's end: exit code 0
    rd = run_dir(tmp_path, spec)
    end = json.loads((rd / "end.json").read_text())
    assert end["status"] == "nonfinite" and end["steps"] < 9
    for slot in ("a", "b"):
        assert not (rd / "resume" / f"state_{slot}.pt").exists()
    rows = W.plog_rows(tmp_path / "plog" / "p.jsonl")
    assert (rows[-1]["kind"], rows[-1]["exit_code"], rows[-1]["ended_by"]) == ("process_end", 0, "nonfinite")
    W.drop_pt(tmp_path)


# ----------------------------------------------------------------------------- item 7: every exit has its process_end

@SLOW
@pytest.mark.parametrize("exc, ended_by", [(RuntimeError, "exception"), (KeyboardInterrupt, "stopped_by_user")])
def test_7_b_an_exception_and_a_keyboard_interrupt_end_with_process_end(tmp_path, exc, ended_by):
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data, test=dict(fake_estimates=dict(FAKE)))

    def hook(event, step):
        if event == "step" and step == 2:
            raise exc("made up")
    code, screen = W.screen_of(W.run_here, args_of(tmp_path, spec, "--state-at-steps", "1"), hook=hook)
    rows = W.plog_rows(tmp_path / "plog" / "p.jsonl")
    assert rows[0]["kind"] == "process_start" and rows[-1]["kind"] == "process_end"
    rd = run_dir(tmp_path, spec)
    end = json.loads((rd / "end.json").read_text())
    assert end["status"] == ended_by
    # not complete: the state of step 1 stays in its slot (blank_slots only for complete)
    slots = [rd / "resume" / f"state_{x}.pt" for x in ("a", "b")]
    assert any(f.exists() and f.read_bytes() != T.SLOT_BLANK for f in slots)
    assert W.state_meta(next(f for f in slots if f.exists() and f.read_bytes() != T.SLOT_BLANK))["step"] == 1
    assert rows[-1]["exit_code"] == code == T.EXIT_CODES[ended_by] and rows[-1]["ended_by"] == ended_by
    assert "made up" not in screen and all(SCREEN_LINE.match(x) for x in screen.strip().splitlines())
    W.drop_pt(tmp_path)


def test_7_c_alive_rows_and_body_rows_are_not_lost(tmp_path):
    log = TR.ProcessLog(tmp_path / "x.jsonl", "proc")
    old = TR.ALIVE_S
    TR.ALIVE_S = 0.001
    try:
        log.start("train", ["run"], {"a.py": "0" * 64})
        for i in range(300):
            log.row("request", index=i)
        log.end(0, "complete", None)
    finally:
        TR.ALIVE_S = old
    rows = W.plog_rows(tmp_path / "x.jsonl")  # every line parses: no two rows were written into one another
    assert [r["index"] for r in rows if r["kind"] == "request"] == list(range(300))
    assert rows[0]["kind"] == "process_start" and rows[-1]["kind"] == "process_end"
    assert any(r["kind"] == "alive" for r in rows)
    n = len(rows)
    import time
    time.sleep(0.05)
    assert len(W.plog_rows(tmp_path / "x.jsonl")) == n  # the alive thread stopped with the end


def test_7_d_a_spec_error_writes_no_process_record(tmp_path):
    data = W.make_data(tmp_path / "data")
    spec = W.spec(data)
    spec["c_r"] = 0.1  # not null for the adaptive arm
    code, screen = W.screen_of(W.run_here, args_of(tmp_path, spec))
    assert code == TR.EXIT_SPEC and not (tmp_path / "plog" / "p.jsonl").exists()
    assert screen.strip() == "todo6_train run: stopped (SpecError: spec key c_r: is not null (arm is not ramp))"
