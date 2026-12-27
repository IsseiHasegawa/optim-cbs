"""exp07 part 7 (the request of 2026-12-23, sec. 3, tests 1 to 7): todo1.md revision 5, the warmup check's mean and
range in tokens (2,621,440 tokens up to 26,214,400 tokens: 5 steps up to step 50 at 524,288, as up to revision 4, and
40 steps up to step 400 at 65,536), the run's batch from its run id checked against its config.json, start's check
and the summary's decision 4, todo1.md, the README and the notebook. CPU only, no GPU, no network, nothing trained.

LINE1 to LINE3 are the training losses of stage 1's three 65,536 timing runs of 2026-12-23 (steps 1 to 60, 3 decimals),
as the user read them on Colab with a read-only cell: line 1 svd_mu0000, line 2 ns5_mu0000, line 3 ns5_mu0950.
"""
import hashlib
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
from test_exp07_part5 import fake_env, loss_rows, put_run, undo_part7  # noqa: E402
# part 9 (stage 1's results in todo1.md, the README's status, todo1 line and Data section) undone first in test 6
from test_exp07_part9 import undo_part9_readme, undo_part9_todo1  # noqa: E402
# part 10 (the README's status, todo2 line and part 10 tools) undone before part 9 in test 6
from test_exp07_part10 import undo_part10_readme  # noqa: E402
# part 11 (the README's part 11 tools) undone first in the README's test
from test_exp07_part11b import undo_part11_readme  # noqa: E402
# stage 2's results (the README's status and todo2 line) undone first in the README's test
from test_exp07_stage2_results import undo_stage2_readme  # noqa: E402
# part 13 (the README's status, todo3 line and part 12 and 13 tools) undone first in the README's test
from test_exp07_part13b import undo_part13_readme  # noqa: E402
# stage 3's results (the README's status line and todo3 line) undone first in the README's test
from test_exp07_stage3_results import undo_stage3_readme  # noqa: E402
# todo4 (the README's precedence note and todo4 line) undone first in the README's test
from test_exp07_todo4 import undo_todo4_readme  # noqa: E402
# part 14b (README line 8 and the tools of parts 14a and 14b) undone first in the README's test
from test_exp07_part14b_docs import undo_part14b_readme  # noqa: E402
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TODO1 = EXP / "todo" / "todo1.md"
README = EXP / "README.md"
NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
TODO1_BEFORE_SHA256 = "fec410951f73cc26b12798a00c7ad7e5ebfdcdb5238aaf30bc016a1b26e5ca92"  # revision 4 (c8eead7)
README_BEFORE_SHA256 = "4ebd11b3dfba1b31a66d184c646421dcde34e575db8e46476fc3672cc3a2089b"  # c8eead7
NOTEBOOK_BEFORE_SHA256 = "56215840896e53a0e3d8f9637b6b045b171a402191298826b8f570ebf7efb4aa"  # c8eead7 (part 6)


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

# todo1.md revision 5: the three places, as the request of 2026-12-23 gives them
A_OLD = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）**。runの前にcommitする"
         "（CLAUDE.md 4.1）。\n")
A_NEW = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）。改定5も承認済み"
         "（2026-12-23 13:20 EST）**。runの前にcommitする（CLAUDE.md 4.1）。\n")
REV4_4 = ("  (4) やり直し：直しを確かめた後、段1をA100のセッションの初めから（0、A1-1から）やり直す。`setup`とテスト1もやり"
          "直す。まとめのテスト1は、部分（乱数の行列、実際の入力）ごとに最新の記録で判定し、前の試行の記録も並べて出す。\n")
B_NEW = r"""- 改定5（2026-12-23、段1のやり直しの途中。65,536の時間のrunの値を見た後）【承認済み（ユーザー、2026-12-23 13:20 EST）】：
  (1) 経過：段1のやり直し（2026-12-23 12:05〜13:01 EST、A100-SXM4-40GB、セッション`20261223T171217Z`）で、0、A1-1〜A1-4、A2（gpucheck 2本と524,288の時間のrun 2本、Driveの使用量の後）、A3-1（65,536の時間のrun 3本）は正常に終わった（runはすべて`complete`）。A3-2の`start`が、65,536の時間のrun 3本について「決めること」の4の確かめで止まった（3本ともstep 34。5 step平均とそれより前の最小は、線1が6.5773と6.4708、線2が6.5761と6.4703、線3が6.6134と6.5099）。止める規則のとおり止め、セッションを閉じた（このセッションで8.38ユニット、段1の合計10.40ユニット）。
  (2) 原因の分析（チャットのClaude、`claude/exp07_stage1_warmup_check_cause_2026-12-23.md`）：学習のloss $L_t$は、batch $t$の更新の前に、batch $t$の上で測る。step 30→31の上がりは、更新のしかたが違う3本で+0.309・+0.309・+0.311とほぼ同じで、stepごとの増減の分散の99.93%が3本に共通だった。線3の更新でbatch 30の勾配が占める割合は$1-\beta^2=0.0975$で、線1・線2では1なので【計算】、上がりは更新ではなくbatchの中身による【解釈】。上がりは続かず（隣り合うstepのずれの相関は−0.006〜+0.011）、同じtokenの上で65,536のrunは524,288のrunより低いlossだった。stepごとの揺れ（増減の標準偏差÷$\sqrt2$、step 22〜60）は65,536で0.098、524,288で0.040〜0.045。学習が安定していると仮定したシミュレーションでは、改定4までの規則は65,536で約22〜27%、524,288で0%の確率で当たる【計算：仮定に基づく値】。改定4までの規則は、どのバッチでも5 stepの移動平均と0.1をstep 1〜50に当てていた。0.1と5 stepの根拠は書いておらず、65,536での揺れは確かめていなかった。
  (3) 規則の変更：「決めること」の4の確かめの移動平均と範囲を、step数でなくtoken数で決める。平均は2,621,440 token分（524,288の5 step）、範囲は26,214,400 tokenまで（524,288のstep 50まで）。閾値0.1は変えない。バッチ$B$のrunでは、平均は$w=2{,}621{,}440/B$ step、範囲はstep $26{,}214{,}400/B$まで（65,536では40 stepとstep 400、524,288では5 stepとstep 50で改定4までと同じ。段1のrunのバッチは65,536と524,288だけ）。runの長さが範囲より短ければ、最後のstepまでを見る。$w$ stepより短いrunは見ない（改定4までと同じ）。揺れが独立と仮定すると、平均の揺れは、65,536の40 stepで0.0154〜0.0155、524,288の5 stepで0.0179〜0.0200【計算】。
  (4) 限界：規則を変えたのは、65,536の時間のrunの値を見た後である。新しい規則をその3本に当てると、step 40〜60の21点で、上がりの最大は−0.0093〜−0.0112で当たらない【計算】。ただし、この3本は60 stepしかなく、40 stepの平均には始まりの急な下がりが入るので、この3本での確かめは弱い。まだ走らせていない65,536のrun（中断と再開のu1・u2・r）には、前もって決めた規則として当てる。上がりがbatchの中身によることを、学習に使っていない固定の模型で直接は確かめていない。$W=0$は変えない。
  (5) 続き：段1の記録はすべて残す。新しいA100のセッションで0、A1-1、A1-2（`setup`）を行い、A3-2（`detprobe`）から続ける。終わった項目は行い直さない。
"""
C_OLD = ("   - 段1での確かめ：全部のrunで、step 1〜50の学習のloss（5 stepの移動平均）が、それまでの最小値より0.1以上高くならない"
         "こと。なったら止めて相談する。\n")
C_NEW = ("   - 段1での確かめ【改定5】：全部のrunで、学習のlossの移動平均（2,621,440 token分。バッチ$B$では"
         "$w=2{,}621{,}440/B$ step、524,288では5 step、65,536では40 step）が、それまでの最小値より0.1以上高くならないこと。"
         "見る範囲は26,214,400 tokenまで（step $26{,}214{,}400/B$まで。524,288ではstep 50、65,536ではstep 400。runがそれより"
         "短ければ最後のstepまで）。なったら止めて相談する。改定4までは、どのバッチでも5 stepの移動平均をstep 1〜50で見て"
         "いた。\n")
README_OLD = "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 4)."
README_NEW = "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 5)."
RULE5 = ("revision 5: the mean of the training loss over 2,621,440 tokens (2,621,440 / B steps), up to 26,214,400 "
         "tokens (step 26,214,400 / B), never 0.1 or more above its least before")


def undo_part7_todo1(text):
    """todo1.md of c8eead7 (revision 4) from today's: part 7's three places undone, each found exactly once."""
    for now, before in ((A_NEW, A_OLD), (B_NEW, ""), (C_NEW, C_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def undo_part7_readme(text):
    """The README of c8eead7 from today's: todo1.md's revision 5 -> 4 in its one line."""
    assert text.count(README_NEW) == 1
    return text.replace(README_NEW, README_OLD)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


# ----------------------------------------------------------------------------- tests 6 and 7: todo1.md, README, notebook

def test_06_todo1_md_has_revision_5_in_its_three_places_only():
    text = undo_part9_todo1(TODO1.read_text(encoding="utf-8"))  # the checks below are part 7's, on c8410c7's file
    lines = text.splitlines(keepends=True)
    assert lines[2] == A_NEW
    b = B_NEW.splitlines(keepends=True)
    b0 = lines.index(b[0])
    assert len(b) == 6 and lines[b0 - 1] == REV4_4 and lines[b0:b0 + 6] == b
    assert all(x.startswith(f"  ({k}) ") for k, x in enumerate(b[1:], 1))
    c0 = lines.index(C_NEW)
    assert lines[c0 - 1].startswith("   - 注：大きい$\\tau_{\\mathrm{EWA}}$の写し") and lines[c0 + 1].startswith(
        "   - ほかの候補：$W=20$ step")
    # the formulas as written (the user's rule: LaTeX, checked not garbled): $ paired on each line, the commands whole
    for line in [A_NEW, C_NEW] + b:
        assert line.count("$") % 2 == 0, line[:40]
    for f in ("$L_t$", "$1-\\beta^2=0.0975$", "÷$\\sqrt2$", "$w=2{,}621{,}440/B$", "$26{,}214{,}400/B$", "$W=0$"):
        assert B_NEW.count(f) >= 1, f
    assert "\\b" not in B_NEW.replace("\\beta", "")  # no backspace or other escape slipped in
    # the three undone: every byte is revision 4's file
    assert sha(undo_part7_todo1(text)) == TODO1_BEFORE_SHA256
    readme = undo_part9_readme(undo_part10_readme(undo_part11_readme(undo_stage2_readme(
        undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
            undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
                README.read_text(encoding="utf-8")))))))))))))
    assert readme.count(README_NEW) == 1 and "revision 4" not in readme
    assert sha(undo_part7_readme(readme)) == README_BEFORE_SHA256


def test_07_the_notebook_changes_cell_0s_revision_only():
    text = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    first = "".join(nb["cells"][0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定5）。") == 1
    assert "（改定4）" not in first
    assert sum("".join(c["source"]).count("（改定5）") for c in nb["cells"]) == 1
    undo_part7(nb)
    assert sha(json.dumps(nb, indent=1, ensure_ascii=False) + "\n") == NOTEBOOK_BEFORE_SHA256
