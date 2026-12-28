"""exp07 part 19a (the request of 2026-12-27, sec. 8.1 items 10 and 8): todo6_gputest's CPU versions. t1 to t3 at
the tests' sizes (the children run the modules' mains at those sizes; the setup is made up: the base spec is the
tests' adaptive spec and gate.json's line-3 group of batch B0 has a made-up lr_ref), each passing, and failing with a
made-up difference put into a child; t4 (not fused on the CPU) passing (a) and (b), and failing (b) for a switch
without the exp_avg_sq factor and for a made-up AdamW whose bias correction keeps the old beta2. The screens and the
process records carry no value. CPU only, compile off. Tests that train are SLOW.
"""
import json
import re
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part19a_world as W  # noqa: E402

T, TR = W.T, W.TR
GT = W._load("todo6_gputest", "exp07_todo6_gputest")
SLOW = W.SLOW
LR = 0.018  # made up
SCREEN = re.compile(r"^(todo6_gputest t[1-4]: (passed|not passed)|written: (record|manifest)\.json sha256 [0-9a-f]{64})$")

# the made-up differences, run in a child before its main
T1_LR = """
_hp = TR.hparams
def _hp_off(spec_, B):
    h = dict(_hp(spec_, B))
    h["muon_lr"] *= 1.0 + 2.0 ** -10
    return h
TR.hparams = _hp_off
"""
T2_WEIGHTS = """
_lc = FE.load_ckpt
def _lc_off(path):
    obj = _lc(path)
    obj["params"] = {n: v * 1.5 for n, v in obj["params"].items()}
    return obj
FE.load_ckpt = _lc_off
"""
T3_SWITCH = """
if "--resume-from-slots" in sys.argv:
    _ab = TR.apply_batch
    def _ab_off(optimizers, hp, old_beta2):
        out = _ab(optimizers, hp, old_beta2)
        for g in optimizers[0].param_groups:
            for p in g["params"]:
                if optimizers[0].state[p]:
                    optimizers[0].state[p]["exp_avg_sq"].mul_(1.01)
        return out
    TR.apply_batch = _ab_off
"""


def gt_run(tmp_path, monkeypatch, test, extra=None, **patch):
    """todo6_gputest.main for t1 to t3 at the tests' sizes; returns the exit code, the record, the screen and the
    process records."""
    data = W.make_data(tmp_path / "data")
    with W.small_sizes():
        base = TR.validate_spec(W.spec(data), W.SEQ, W.VCS)
    monkeypatch.setattr(GT, "setup", lambda args: dict(gate=dict(groups=[dict(batch=W.B0, lr_ref=LR)]), base=base,
                                                       fixed=None))
    monkeypatch.setattr(GT, "child_command", lambda kind, argv, compile_on: W.gputest_child(kind, argv, compile_on,
                                                                                         extra))
    monkeypatch.setattr(GT, "T_SEQ", [W.SEQ])
    monkeypatch.setattr(GT, "T_VCS", [W.VCS])
    monkeypatch.setattr(GT, "T2_B_CAP", 2 * W.B0)
    monkeypatch.setattr(GT, "T3_FAKE", {"1": 128.0, "2": 192.0, "3": 192.0})
    monkeypatch.setattr(GT, "T3_BATCHES", (128, 192, 192))
    for k, v in patch.items():
        monkeypatch.setattr(GT, k, v)
    args = [test, "--out", str(tmp_path / "out"), "--process-log", str(tmp_path / "p" / "g.jsonl"), "--gpu-kind",
            "a100", "--root", str(tmp_path / "root"), "--gate", str(tmp_path / "gate")]
    for a in ("--data-dir", "--reserved-files", "--probe-seqs", "--reserved-dir", "--reserved-json"):
        args += [a, "made-up"]  # the made-up setup does not read them
    with W.small_sizes(), W.full_float32(), W.process_state():
        code, screen = W.screen_of(GT.main, args, compile_on=False, device=W.CPU)
    rec = json.loads((tmp_path / "out" / "record.json").read_text())
    W.drop_pt(tmp_path)
    return code, rec, screen, W.plog_rows(tmp_path / "p" / "g.jsonl")


def check_screen_and_records(code, rec, screen, plog, out):
    lines = screen.strip().splitlines()
    assert all(SCREEN.match(x) for x in lines), lines
    assert lines[0].endswith("not passed" if code else "passed") and len(lines) == 3
    man = json.loads((out / "manifest.json").read_text())
    assert man["files"]["record.json"] == T.sha256_file(out / "record.json")
    assert lines[1] == f"written: record.json sha256 {T.sha256_file(out / 'record.json')}"
    for k in ("format", "test", "passed", "compared", "differences", "checks", "gpu_kind", "gpu_name", "torch",
              "deterministic", "compile", "code_sha256", "started_at", "seconds", "stopped", "gpu_memory"):
        assert k in rec
    assert rec["passed"] is (code == 0) and rec["format"] == GT.RECORD_FORMAT
    p = [r for r in plog if r["process"] == plog[0]["process"]]
    assert (p[0]["kind"], p[0]["role"]) == ("process_start", "gputest")
    assert (p[-1]["kind"], p[-1]["exit_code"], p[-1]["ended_by"]) == \
        ("process_end", code, "not_passed" if code else "passed")
    for r in plog:  # no value in any process record of the test or its children
        assert not ({"loss", "tokens", "batch", "lr", "values", "estimate"} & set(r))
    assert str(LR) not in screen and "0.018" not in json.dumps(plog)


# ----------------------------------------------------------------------------- t1

@SLOW
def test_10_a_t1_passes(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t1")
    assert code == 0 and rec["passed"] and rec["stopped"] is None, rec["stopped"]
    d = rec["differences"]
    assert d["ckpt_params"]["differing"] == 0 and d["ckpt_params"]["tensors"] > 0
    assert d["ckpt_momentum"]["differing"] == 0 and d["val_losses"]["differing"] == 0
    assert rec["checks"]["decision_step_on_the_ckpt_grid"] is True and rec["deterministic"] is True
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


@SLOW
def test_10_b_t1_fails_with_a_made_up_difference(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t1", extra=dict(todo6_train=T1_LR))
    assert code == 1 and rec["passed"] is False and rec["stopped"] is None
    assert rec["differences"]["ckpt_params"]["differing"] > 0
    assert rec["differences"]["ckpt_params"]["max_abs_difference"] > 0
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


# ----------------------------------------------------------------------------- t2

@SLOW
def test_10_c_t2_passes(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t2")
    assert code == 0 and rec["passed"] and rec["stopped"] is None, rec["stopped"]
    assert rec["checks"]["first_decision_changed_the_batch"] is True
    d = rec["differences"]
    assert len(d["relative_differences"]) == 15 and d["max_relative_difference"] <= d["allowed"] == GT.T2_REL
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


@SLOW
def test_10_d_t2_fails_with_a_made_up_difference(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t2", extra=dict(figb_estimate=T2_WEIGHTS))
    assert code == 1 and rec["passed"] is False and rec["stopped"] is None
    assert rec["differences"]["max_relative_difference"] > GT.T2_REL
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


def test_10_e_t2_fails_when_the_first_decision_keeps_the_batch(tmp_path, monkeypatch):
    # c3 so small that x < 2 at j = 1: the batch is kept, and t2 is not passed whatever the estimates say
    rec = dict(checks={})
    seen = {}

    def run_child(kind, argv, out, label, compile_on):
        seen.setdefault("kinds", []).append(kind)
        if kind == "todo6_train":
            spec = json.loads(Path(argv[argv.index("--spec") + 1]).read_text())
            seen["c3"] = spec["c3"]
            rd = Path(argv[argv.index("--out-dir") + 1]) / spec["run_id"]
            rd.mkdir(parents=True)
            (rd / "end.json").write_text(json.dumps(dict(status="complete", stop_reason="test_stop")))
            (rd / "decisions.jsonl").write_text("".join(json.dumps(dict(
                j=j, batch_before=W.B0, batch_after=W.B0, estimate=None)) + "\n" for j in (1, 2, 3)))
        return 0
    monkeypatch.setattr(GT, "run_child", run_child)
    monkeypatch.setattr(GT, "T2_C3", 1e-12)
    monkeypatch.setattr(GT, "T_SEQ", [W.SEQ])
    monkeypatch.setattr(GT, "T_VCS", [W.VCS])
    monkeypatch.setattr(GT, "T2_B_CAP", 2 * W.B0)
    data = W.make_data(tmp_path / "data")
    with W.small_sizes():
        base = TR.validate_spec(W.spec(data), W.SEQ, W.VCS)
        args = GT.parse(["t2", "--out", "o", "--process-log", "p", "--gpu-kind", "a100", "--root", "r", "--gate",
                         "g"] + sum([[a, "x"] for a in ("--data-dir", "--reserved-files", "--probe-seqs",
                                                       "--reserved-dir", "--reserved-json")], []))
        args.compile_on, args.process, args.plog_dir = False, "proc", tmp_path / "p"
        with pytest.raises(GT.TestStop, match="no estimate files"):
            GT.t2(args, dict(base=base), tmp_path, tmp_path, rec)
    assert seen["c3"] == 1e-12 and rec["checks"]["first_decision_changed_the_batch"] is False


# ----------------------------------------------------------------------------- t3

@SLOW
def test_10_f_t3_passes(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t3")
    assert code == 0 and rec["passed"] and rec["stopped"] is None, rec["stopped"]
    assert rec["children"] == dict(whole=0, cut1=TR.EXIT_DIE, cut1_resume=0, cut2=TR.EXIT_DIE, cut2_resume=0,
                                   cut3=TR.EXIT_DIE, cut3_resume=0)
    assert set(rec["checks"]) == {"steps_batch_and_tokens", "decisions_batches", "settings_after_switch",
                                  "ckpt_grad_and_momentum_scale"} and all(rec["checks"].values())
    for label in ("cut1", "cut2", "cut3"):
        assert all(x["differing"] == 0 for k, x in rec["differences"][label].items() if k != "allowed")
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


@SLOW
def test_10_g_t3_fails_with_a_made_up_difference(tmp_path, monkeypatch):
    code, rec, screen, plog = gt_run(tmp_path, monkeypatch, "t3", extra=dict(todo6_train=T3_SWITCH),
                                     T3_CUTS=(("cut2", "after_ckpt", 2),))
    assert code == 1 and rec["passed"] is False and rec["stopped"] is None
    assert all(rec["checks"].values())  # the unbroken run keeps the rules; its resumed copy differs
    assert rec["differences"]["cut2"]["ckpt_params"]["differing"] > 0
    check_screen_and_records(code, rec, screen, plog, tmp_path / "out")


def test_10_h_t3_rules_fail_for_a_wrong_factor(tmp_path):
    # t3_check_rules on made-up records: a decision whose exp_avg_sq factor is not sec. 2.3's is caught
    with W.small_sizes():
        spec = TR.validate_spec(W.spec(W.make_data(tmp_path / "data")), W.SEQ, W.VCS)
        hp1, hp2 = TR.hparams(spec, W.B0), TR.hparams(spec, 2 * W.B0)
    rd = tmp_path / "rd"
    (rd / "ckpt").mkdir(parents=True)
    torch.save(dict(params={}, meta=dict(grad_scale=1.0, momentum_scale=1.0)), rd / "ckpt" / "c.pt")
    rows = [dict(step=s, batch=W.B0 if s <= 9 else 2 * W.B0, tokens=64 * min(s, 9) + 128 * max(s - 9, 0))
            for s in range(1, 12)]
    (rd / "train_loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    f = (1 - hp2["adam_beta2"] ** 9) / (1 - hp1["adam_beta2"] ** 9)
    sa = dict(muon_lr=hp2["muon_lr"], adam_lr_embed=hp2["adam_lr_embed"], adam_lr_head=hp2["adam_lr_head"],
              adam_lr_scalar=hp2["adam_lr_scalar"], adam_beta2=hp2["adam_beta2"], grad_scale=0.5,
              exp_avg_sq_factor=f, exp_avg_sq_t=9.0)
    dec = dict(j=1, step=9, batch_before=W.B0, batch_after=2 * W.B0, settings_after=sa, ckpt=dict(file="ckpt/c.pt"))
    old = GT.T3_BATCHES
    GT.T3_BATCHES = (2 * W.B0,)
    try:
        (rd / "decisions.jsonl").write_text(json.dumps(dec) + "\n")
        good = GT.t3_check_rules(spec, rd, [9])
        (rd / "decisions.jsonl").write_text(json.dumps(dict(dec, settings_after=dict(sa, exp_avg_sq_factor=1.0)))
                                            + "\n")
        bad = GT.t3_check_rules(spec, rd, [9])
    finally:
        GT.T3_BATCHES = old
    assert all(good.values()) and bad["settings_after_switch"] is False


# ----------------------------------------------------------------------------- t4

class OldBeta2AdamW(torch.optim.AdamW):
    """A made-up AdamW (single tensor, not fused) whose bias correction keeps the beta2 it started with."""

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            b2c = g.setdefault("first_beta2", b2)
            for p in g["params"]:
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                t = float(st["step"])
                p.mul_(1 - g["lr"] * g["weight_decay"])
                st["exp_avg"].lerp_(p.grad, 1 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                den = (st["exp_avg_sq"] / (1 - b2c ** t)).sqrt().add_(g["eps"])
                p.addcdiv_(st["exp_avg"], den, value=-g["lr"] / (1 - b1 ** t))


def no_factor(optimizers, hp, old_beta2):
    """The switch without the exp_avg_sq factor (the betas, LRs and the rest as sec. 2.3)."""
    adamw = optimizers[0]
    saved = {id(p): adamw.state[p]["exp_avg_sq"].clone() for g in adamw.param_groups for p in g["params"]
             if adamw.state[p]}
    out = TR.apply_batch(optimizers, hp, old_beta2)
    for g in adamw.param_groups:
        for p in g["params"]:
            if id(p) in saved:
                adamw.state[p]["exp_avg_sq"].copy_(saved[id(p)])
    return out


def t4(tmp_path, monkeypatch, **patch):
    for k, v in patch.items():
        monkeypatch.setattr(GT, k, v)
    out = tmp_path / "out"
    with W.full_float32(), W.process_state():
        code, screen = W.screen_of(GT.main, ["t4", "--out", str(out), "--process-log", str(tmp_path / "g.jsonl"),
                                             "--gpu-kind", "a100"], compile_on=False, device=W.CPU)
    rec = json.loads((out / "record.json").read_text())
    check_screen_and_records(code, rec, screen, W.plog_rows(tmp_path / "g.jsonl"), out)
    return code, rec


def test_10_i_t4_passes_on_the_cpu(tmp_path, monkeypatch):
    code, rec = t4(tmp_path, monkeypatch)
    assert code == 0 and rec["passed"] and rec["checks"]["fused"] is False
    g = rec["differences"]
    assert set(g) == {"embed", "head", "scalars"} and g["embed"]["state_dtype"] == "bfloat16"
    for name, x in g.items():
        tol = 2.0 ** -8 if name == "embed" else 1e-6
        assert x["allowed"] == tol and x["a"] <= tol and x["b"] <= tol and x["passed"]


def test_10_j_t4_fails_for_a_switch_without_the_factor(tmp_path, monkeypatch):
    code, rec = t4(tmp_path, monkeypatch, SWITCH=no_factor)
    assert code == 1 and rec["passed"] is False
    for x in rec["differences"].values():
        assert x["a"] > x["allowed"] and x["b"] > x["allowed"] and not x["passed"]


def test_10_k_t4_fails_for_an_adamw_with_the_old_beta2_in_its_bias_correction(tmp_path, monkeypatch):
    code, rec = t4(tmp_path, monkeypatch, ADAMW=OldBeta2AdamW)
    assert code == 1 and rec["passed"] is False
    for x in rec["differences"].values():
        assert x["a"] <= x["allowed"]  # the factor itself is right
        assert x["b"] > x["allowed"] and not x["passed"]


def test_10_l_the_record_folder_must_be_new_and_a_stop_writes_process_end(tmp_path, monkeypatch):
    (tmp_path / "out").mkdir()
    code, screen = W.screen_of(GT.main, ["t4", "--out", str(tmp_path / "out"), "--process-log",
                                         str(tmp_path / "g.jsonl"), "--gpu-kind", "a100"], compile_on=False,
                               device=W.CPU)
    assert code == 2 and screen.strip() == "todo6_gputest t4: stopped (the record folder exists)"
    assert not (tmp_path / "g.jsonl").exists()

    def boom(*a, **k):
        raise RuntimeError("made up 0.123")
    monkeypatch.setattr(GT, "t4", boom)
    code, screen = W.screen_of(GT.main, ["t4", "--out", str(tmp_path / "o2"), "--process-log",
                                         str(tmp_path / "g.jsonl"), "--gpu-kind", "a100"], compile_on=False,
                               device=W.CPU)
    assert code == 1 and screen.strip() == "todo6_gputest t4: stopped (RuntimeError)"
    rows = W.plog_rows(tmp_path / "g.jsonl")
    assert (rows[-1]["kind"], rows[-1]["exit_code"], rows[-1]["ended_by"]) == ("process_end", 1, "exception")
    assert rows[-1]["error"]["type"] == "RuntimeError" and "0.123" not in json.dumps(rows)
    assert "0.123" not in screen and not (tmp_path / "o2" / "record.json").exists()
