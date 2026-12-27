"""exp07 part 7 (the request of 2026-12-23, sec. 3, tests 1 to 7): todo1.md revision 5, the warmup check's mean and
range in tokens (2,621,440 tokens up to 26,214,400 tokens: 5 steps up to step 50 at 524,288, as up to revision 4, and
40 steps up to step 400 at 65,536), the run's batch from its run id checked against its config.json, start's check
and the summary's decision 4, todo1.md, the README and the notebook. CPU only, no GPU, no network, nothing trained.

LINE1 to LINE3 are the training losses of stage 1's three 65,536 timing runs of 2026-12-23 (steps 1 to 60, 3 decimals),
as the user read them on Colab with a read-only cell: line 1 svd_mu0000, line 2 ns5_mu0000, line 3 ns5_mu0950.

文書のテストは部分17で test_exp07_docs.py に移した
"""
import importlib.util
import json
import random
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 5's fake VM and records in todo1_run's form; its loss rows with the one-step rise; part 7's notebook undone
from test_exp07_part5 import fake_env, loss_rows, put_run  # noqa: E402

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


R = _load("todo1_run", "exp07_todo1_run_tool")
TC, C, I = R.TC, R.C, R.I
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")

LINE1 = [  # steps 1-60
    10.979, 10.184, 9.456, 8.705, 8.465, 7.773, 7.535, 7.355, 7.164, 7.004,
    6.831, 7.069, 6.887, 6.727, 6.784, 6.931, 6.798, 6.717, 6.673, 6.580,
    6.719, 6.666, 6.681, 6.713, 6.490, 6.461, 6.630, 6.461, 6.425, 6.377,
    6.686, 6.699, 6.506, 6.618, 6.418, 6.599, 6.424, 6.322, 6.427, 6.423,
    6.287, 6.406, 6.254, 6.355, 6.283, 6.301, 6.397, 6.498, 6.634, 6.329,
    6.331, 6.616, 6.489, 6.355, 6.284, 6.363, 6.398, 6.306, 6.277, 6.180]
LINE2 = [  # steps 1-60
    10.979, 10.186, 9.461, 8.711, 8.469, 7.776, 7.536, 7.357, 7.166, 7.007,
    6.834, 7.072, 6.890, 6.729, 6.786, 6.932, 6.799, 6.718, 6.674, 6.581,
    6.720, 6.667, 6.681, 6.713, 6.490, 6.460, 6.629, 6.461, 6.425, 6.376,
    6.685, 6.698, 6.506, 6.615, 6.416, 6.596, 6.420, 6.318, 6.424, 6.420,
    6.284, 6.402, 6.251, 6.350, 6.278, 6.296, 6.392, 6.492, 6.629, 6.324,
    6.326, 6.609, 6.480, 6.347, 6.276, 6.357, 6.388, 6.297, 6.268, 6.167]
LINE3 = [  # steps 1-60
    10.979, 10.186, 9.464, 8.717, 8.470, 7.780, 7.555, 7.397, 7.240, 7.104,
    6.943, 7.184, 6.984, 6.823, 6.874, 6.995, 6.866, 6.785, 6.736, 6.637,
    6.768, 6.711, 6.728, 6.760, 6.532, 6.504, 6.674, 6.500, 6.461, 6.412,
    6.723, 6.737, 6.542, 6.654, 6.445, 6.631, 6.453, 6.356, 6.463, 6.456,
    6.313, 6.432, 6.272, 6.375, 6.308, 6.322, 6.414, 6.524, 6.661, 6.344,
    6.352, 6.611, 6.491, 6.364, 6.300, 6.379, 6.416, 6.319, 6.281, 6.187]
LINES = dict(svd_mu0000=LINE1, ns5_mu0000=LINE2, ns5_mu0950=LINE3)
RULE5 = ("revision 5: the mean of the training loss over 2,621,440 tokens (2,621,440 / B steps), up to 26,214,400 "
         "tokens (step 26,214,400 / B), never 0.1 or more above its least before")


def losses_of(values):
    return {k: v for k, v in enumerate(values, 1)}


def measured(capsys, label, value):
    with capsys.disabled():  # shown with -q too (pytest keeps no output of a passing test otherwise)
        print(f"\nMEASURED {label}: {value}")


# ----------------------------------------------------------------------------- test 1: at 524,288 as up to revision 4

def same(losses):
    """The new check at 524,288 and revision 4's (ma5_violation, unchanged since c8eead7) give the same result, to the
    Decimal's digits."""
    new, old = I.warmup_violation(losses, I.B_BIG), I.ma5_violation(losses)
    assert repr(new) == repr(old) and new == old, (losses, new, old)
    return new


def test_01_a_part3bs_inputs_the_same_at_524288():
    assert I.warmup_window(I.B_BIG) == (5, 50)
    base = {k: 5.0 for k in range(1, 51)}
    assert same(base) is None
    up = dict(base)
    up[20] = 5.5  # part 3b test 9: the 5-step average of steps 16-20 is 5.1, 0.1 above the least (5.0)
    v = same(up)
    assert v[0] == 20 and v[1] - v[2] == Decimal("0.1")
    up[20] = 5.4999999
    assert same(up) is None


def test_01_b_line1_the_same_at_524288():
    assert same(losses_of(LINE1)) == (34, Decimal("6.5772"), Decimal("6.4708"))


def random_losses(rng):
    """A run of 1 to 80 steps, values to 3 decimals: a flat run with one step about 0.5 up (the 0.1 edge of a 5-step
    average), or a falling run with noise and now and then a large rise; some steps left out."""
    n = rng.randint(1, 80)
    if rng.random() < 0.25:
        base = round(rng.uniform(3.0, 11.0), 3)
        vals = [base] * n
        vals[rng.randrange(n)] = round(base + rng.choice((0.499, 0.5, 0.501)), 3)
    else:
        v, vals = rng.uniform(6.0, 11.0), []
        for _ in range(n):
            v += rng.gauss(-0.04, 0.08)
            if rng.random() < 0.04:
                v += rng.uniform(0.3, 1.5)
            vals.append(round(v, 3))
    losses = losses_of(vals)
    for s in rng.sample(range(1, n + 1), k=min(n, rng.choice((0, 0, 0, 1, 2, 3)))):
        del losses[s]
    return losses


def test_01_c_random_runs_the_same_at_524288(capsys):
    rng = random.Random(20261223)
    counts = dict(runs=0, violations=0, none=0, with_missing=0, at_the_edge=0, past_step_50=0)
    for _ in range(3000):
        losses = random_losses(rng)
        v = same(losses)
        counts["runs"] += 1
        counts["violations" if v is not None else "none"] += 1
        counts["with_missing"] += max(losses, default=0) != len(losses)
        counts["at_the_edge"] += v is not None and v[1] - v[2] == Decimal("0.1")
        counts["past_step_50"] += max(losses, default=0) > 50
    measured(capsys, "test 1 (c) random runs", counts)
    assert counts["runs"] >= 2000 and min(counts.values()) >= 100


# ----------------------------------------------------------------------------- test 2: at 65,536 (w 40, T 400)

def rises(losses, batch):
    """[(t, A_t - least A_u before t)] of the new rule's averages, for the report."""
    w, last = I.warmup_window(batch)
    out, least = [], None
    for t in range(w, min(last, max(losses)) + 1):
        avg = sum((Decimal(repr(float(losses[s]))) for s in range(t - w + 1, t + 1)), Decimal(0)) / w
        if least is not None:
            out.append((t, avg - least))
        least = avg if least is None else min(least, avg)
    return out


def test_02_a_stage1s_65536_timing_runs_pass_and_hit_revision_4(capsys):
    assert I.warmup_window(I.B_SMALL) == (40, 400)
    worst = {}
    for name, values in LINES.items():
        losses = losses_of(values)
        assert sorted(losses) == list(range(1, 61))
        assert I.warmup_violation(losses, I.B_SMALL) is None
        assert I.ma5_violation(losses)[0] == 34  # revision 4's rule stopped stage 1 there (todo1.md 改定5 (1))
        r = rises(losses, I.B_SMALL)
        assert [t for t, _ in r] == list(range(41, 61))  # step 40's average has no least before it
        worst[name] = max(x for _, x in r)
        assert worst[name] < Decimal("0.1")
    assert I.ma5_violation(losses_of(LINE1)) == (34, Decimal("6.5772"), Decimal("6.4708"))
    measured(capsys, "test 2 (a) largest rise of the 40-step average, steps 40-60",
             {k: str(v.quantize(Decimal("0.00001"))) for k, v in worst.items()})


def flat_then(n1, v1, n2, v2):
    return {k: (v1 if k <= n1 else v2) for k in range(1, n2 + 1)}


def test_02_b_a_step_up_at_101():
    assert I.warmup_violation(flat_then(100, 6.0, 200, 6.3), I.B_SMALL) == (114, Decimal("6.105"), Decimal("6.0"))


def test_02_c_the_range_ends_at_step_400():
    assert I.warmup_violation(flat_then(380, 6.0, 450, 6.5), I.B_SMALL) == (388, Decimal("6.1"), Decimal("6.0"))
    assert I.warmup_violation(flat_then(400, 6.0, 450, 6.5), I.B_SMALL) is None
    # the edge itself: one step 4.0 up lifts its first window's average by exactly 0.1, seen at step 400, not at 401
    for spike, want in ((400, (400, Decimal("6.1"), Decimal("6.0"))), (401, None)):
        run = flat_then(450, 6.0, 450, 6.0)
        run[spike] = 10.0
        assert I.warmup_violation(run, I.B_SMALL) == want


def test_02_d_a_run_shorter_than_40_steps_is_not_seen():
    run = flat_then(10, 6.0, 30, 9.0)  # a rise of 3.0 that a 5-step average would catch
    assert I.warmup_violation(run, I.B_SMALL) is None
    assert I.ma5_violation(run) is not None


def test_02_e_a_window_with_a_step_missing_is_skipped():
    run = flat_then(100, 6.0, 200, 6.3)
    del run[110]
    assert I.warmup_violation(run, I.B_SMALL) == (150, Decimal("6.3"), Decimal("6.0"))


# ----------------------------------------------------------------------------- test 3: the run's batch

def put_config(drive, rid, run):
    (Path(drive) / rid).mkdir(parents=True, exist_ok=True)
    (Path(drive) / rid / "config.json").write_text(json.dumps(dict(run=run, settings_sha256="s")))


def test_03_the_batch_from_the_run_id_checked_against_config_json(tmp_path):
    drive = tmp_path / "drive"
    small, big = (I.run_id(I.unit_name("timing", 1, b, 1, "a100"), 1) for b in (I.B_SMALL, I.B_BIG))
    assert "_b65536_" in small and "_b524288_" in big
    assert I.run_batch(drive, small) == 65536 and I.run_batch(drive, big) == 524288  # no config.json: the run id's
    put_config(drive, small, dict(batch_tokens=65536))
    assert I.run_batch(drive, small) == 65536
    for rid in ("exp07-todo1-timing_svd_mu0000_s1_a100_a1", "exp07-todo1-timing_svd_mu0000_b_s1_a100_a1",
                "exp07-todo1-timing_svd_mu0000_b065536_s1_a100_a1"):
        with pytest.raises(C.ToolError, match=rf"^{re.escape(rid)}: the run id has no single _b<tokens>_"):
            I.run_batch(drive, rid)
    # a batch that divides 2,621,440 or 26,214,400 tokens unevenly
    odd = I.run_id(I.unit_name("timing", 1, 1048576, 1, "a100"), 1)
    assert I.run_batch(drive, odd) == 1048576
    with pytest.raises(C.ToolError, match=r"^the warmup check needs a batch that divides 2,621,440 and 26,214,400 "
                                          r"tokens, not 1048576$"):
        I.warmup_violation(losses_of(LINE1), I.run_batch(drive, odd))
    for b in (0, -65536, 65536.0, True, None, 3 * 65536):
        with pytest.raises(C.ToolError, match="the warmup check needs a batch"):
            I.warmup_window(b)
    # config.json's run.batch_tokens not the run id's: neither is taken
    put_config(drive, big, dict(batch_tokens=65536))
    with pytest.raises(C.ToolError) as e:
        I.run_batch(drive, big)
    assert str(e.value) == f"{big}: the run id's batch is 524288, config.json's run.batch_tokens is 65536"
    for run in (dict(batch_tokens="524288"), dict(batch_tokens=524288.0), dict(batch_tokens=True)):
        put_config(drive, big, run)
        with pytest.raises(C.ToolError, match=rf"^{re.escape(big)}: the run id's batch is 524288, config.json's "):
            I.run_batch(drive, big)
    for cfg in ("{}", json.dumps(dict(run=dict(seed=1))), "not json", json.dumps(dict(run=None))):
        (drive / big / "config.json").write_text(cfg)
        with pytest.raises(C.ToolError, match=rf"^{re.escape(big)}: run.batch_tokens of .*config.json cannot be read"):
            I.run_batch(drive, big)
    put_config(drive, big, dict(batch_tokens=524288))
    assert I.run_batch(drive, big) == 524288


def test_03_start_and_the_summary_stop_on_a_batch_that_differs(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = put_run(env.drive, I.unit_name("timing", 1, I.B_SMALL, 1, "a100"), "complete")
    put_config(env.drive, rid, dict(batch_tokens=I.B_BIG))
    why = f"^{re.escape(rid)}: the run id's batch is 65536, config.json's run.batch_tokens is 524288$"
    with pytest.raises(C.ToolError, match=why):
        R.ask_problems(env.drive)
    with pytest.raises(C.ToolError, match=why):
        K.decide4(env.drive, K.last_attempts(env.drive))


# ----------------------------------------------------------------------------- tests 4 and 5: start's check, decide4

def stage1_drive(tmp_path, monkeypatch):
    """A fake Drive with stage 1's three 65,536 timing runs (LINE1 to LINE3, their config.json with the batch) and a
    524,288 timing run with the one-step rise of the earlier tests (step 30 + 1.0, no config.json: the run id's)."""
    env = fake_env(monkeypatch, tmp_path)
    smalls = []
    for k, (name, values) in zip((1, 2, 3), LINES.items()):
        unit = I.unit_name("timing", k, I.B_SMALL, 1, "a100")
        assert f"_{name}_b65536_" in unit
        rid = put_run(env.drive, unit, "complete", index=k - 1)
        put_config(env.drive, rid, dict(batch_tokens=I.B_SMALL))
        (Path(env.drive) / rid / "train_loss.jsonl").write_text(
            "".join(json.dumps(dict(step=s, train_loss=x)) + "\n" for s, x in losses_of(values).items()))
        smalls.append(rid)
    return env, smalls


def put_big(env):
    rid = put_run(env.drive, I.unit_name("timing", 1, I.B_BIG, 1, "a100"), "complete")
    (Path(env.drive) / rid / "train_loss.jsonl").write_text(loss_rows(bad=True))
    rows = [json.loads(x) for x in loss_rows(bad=True).splitlines()]
    return rid, I.ma5_violation({r["step"]: r["train_loss"] for r in rows})


def test_04_start_check_passes_the_65536_runs_and_stops_on_the_524288_rise(tmp_path, monkeypatch):
    env, smalls = stage1_drive(tmp_path, monkeypatch)
    assert R.ask_problems(env.drive) == []
    big, v = put_big(env)
    assert v[0] == 30 and v[1] - v[2] == Decimal("0.19")
    # revision 4's sentence, character for character, at w = 5
    why = [f"{big}: the warmup check fails at step 30 (5-step average {v[1]}, least before {v[2]})"]
    assert R.ask_problems(env.drive) == why
    # the same rise in a 65,536 run does not stop stage 1 (every 40-step window from step 40 on holds step 30)
    (Path(env.drive) / smalls[0] / "train_loss.jsonl").write_text(loss_rows(bad=True))
    assert R.ask_problems(env.drive) == why
    # a rise that the 40-step average catches (test 2 (b)) is named with its window (units in sorted order: ns5 first)
    (Path(env.drive) / smalls[1] / "train_loss.jsonl").write_text(
        "".join(json.dumps(dict(step=s, train_loss=x)) + "\n" for s, x in flat_then(100, 6.0, 200, 6.3).items()))
    assert R.ask_problems(env.drive) == [
        f"{smalls[1]}: the warmup check fails at step 114 (40-step average 6.105, least before 6.0)"] + why


def test_05_decide4_reads_the_same(tmp_path, monkeypatch):
    env, smalls = stage1_drive(tmp_path, monkeypatch)
    d4 = K.decide4(env.drive, K.last_attempts(env.drive))
    assert d4 == dict(runs=3, violations=[], passed=True, rule=RULE5)
    big, v = put_big(env)
    d4 = K.decide4(env.drive, K.last_attempts(env.drive))
    assert d4 == dict(runs=4, passed=False, rule=RULE5, violations=[dict(
        run_id=big, step=30, average=str(v[1]), least_before=str(v[2]), batch_tokens=524288, window_steps=5)])
    # a 65,536 run that the 40-step average catches (test 2 (b)), listed with its batch and window
    (Path(env.drive) / smalls[1] / "train_loss.jsonl").write_text(
        "".join(json.dumps(dict(step=s, train_loss=x)) + "\n" for s, x in flat_then(100, 6.0, 200, 6.3).items()))
    d4 = K.decide4(env.drive, K.last_attempts(env.drive))
    assert d4["passed"] is False and d4["violations"] == [
        dict(run_id=smalls[1], step=114, average="6.105", least_before="6.0", batch_tokens=65536, window_steps=40),
        dict(run_id=big, step=30, average=str(v[1]), least_before=str(v[2]), batch_tokens=524288, window_steps=5)]
