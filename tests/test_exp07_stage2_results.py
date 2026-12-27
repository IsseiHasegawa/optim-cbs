"""exp07 stage 2's results (commit 24, the request of 2026-12-24, sec. 1.3): todo2.md's last section (stage 2 passed
on 2026-12-24 21:35 EST) and the README's status and todo2 lines. Text only: no GPU, no network, nothing run.

The request's texts are kept here once, as written: undo_stage2_todo2 gives back the todo2.md the user approved and
undo_stage2_readme part 11's README, byte for byte. tests/test_exp07_part10.py, test_exp07_part11b.py,
test_exp07_part9.py, test_exp07_part7.py and test_exp07_part6.py undo these first. This file imports no other test
file but tests/test_exp07_todo4_results.py's undo_todo4_results_readme,
tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme, tests/test_exp07_todo5.py's undo_todo5_readme, tests/test_exp07_part14b_docs.py's undo_part14b_readme,
tests/test_exp07_todo4.py's undo_todo4_readme, tests/test_exp07_stage3_results.py's undo_stage3_readme and
tests/test_exp07_part13b.py's undo_part13_readme, which test 3 applies first, in that order (the others import this
file).
"""
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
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
TODO2 = EXP / "todo" / "todo2.md"
README = EXP / "README.md"
TODO2_SHA256 = "5a4333edd4b0db35e73600127b0ec07778cac4f05e2001f99b04d09089a324da"  # commit 24
TODO2_BYTES, TODO2_LINES = 37_846, 282
TODO2_BEFORE_SHA256 = "d2f8b0f6b78edbd4ffafdc8ba02482778039d420b023beb72366583f1f3fb88d"  # the bytes the user approved
TODO2_BEFORE_BYTES, TODO2_BEFORE_LINES = 28_955, 228
# the text alone, its last \n included
RESULTS_SHA256 = "e9f9970af05f083aa72325a680923f193f0e072e77818eaa91abedaafd91de29"
RESULTS_LINES = 55
README_SHA256 = "dbf4b799e2a66c766cb3d1789fb86cb776a75c006adb877be464be1b5d0f3462"  # commit 24
README_BEFORE_SHA256 = "a41a202789b4b6ccbced2b1de5be5521ef642929a4399af3f5a28ca2eae78699"  # part 11
README_LINES = 46
SUMMARY_SHA256 = "55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39"  # the summary's JSON
DUMP_SHA256 = "9d1f311a754f6756c8c4d8b489d01c6131160601c3f3dffc27cf7dd21c037a69"  # stage 1's dump, the polar's input

# ----------------------------------------------------------------------------- the request's texts (sec. 1.1, 1.2)

NOT_YET = "（run後に書く）\n"  # todo2.md's last line as approved
RESULTS = r"""- 判定（2026-12-24 21:35 EST）：合格基準1〜5をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo2/check/todo2_20261225T023521Z.json`と`.md`（JSONのSHA-256は`55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39`。まとめを作ったコードはcommit `e791d43`）。下の値は、断りがなければ、このまとめのJSONの値である。記録は、プロジェクトの`claude/exp07_stage2_result_2026-12-24.md`にある。
- 経過：A100-SXM4-40GBのセッション1つ（`20261224T235053Z`、2026-12-24 18:50〜21:24 EST、接続153.7分）で、`polar`、`det`、`sweep3`、`aux`、`sweep2`、`sweep1`、`ewa65k`、`postcheck`をこの順に行った。どのprocessもcommit `e791d43`（コードは`b835095`と同じ）。合格基準5の`drivecheck`は、runを書いたVMでは確かめられないので、続けてCPUのランタイム（セッションの記録なし）で行い、同じランタイムで`close-todo1-drivecheck`、W&Bへの記録、このまとめを行った。
- 終わり方：学習のrun 17本（掃引12、補助2、決定的なモードの時間2、65,536のrun 1）はすべて`complete`で、どれも試行は1回。`nonfinite`はなく、規則B・Cで足したrunはない。費用の確かめで止まったprocessはない。
- ユニット（合格基準4）：23.97（上限48.9）。1時間あたり9.3589。項目ごとの目安（各`start`の時点の読みの差）は、準備0.77、`polar`と`det`で1.58、`sweep3` 5.63、`aux` 2.37、`sweep2` 4.81、`sweep1` 5.57、`ewa65k` 2.41、`postcheck`から終わりまで0.83。ほかに、セッションの記録の外で1.59減った（セッションを閉じてからA100のランタイムを切るまで0.77、CPUのランタイムにつなぐまで0.80、CPUのランタイムで0.02）。最初の読みは287.87、最後の読みは262.31。
- W&B：学習のrun 17本と、学習でない記録4件（`setup`、`polar`、`postcheck`、`drivecheck`）を上げた（group `exp07-todo2`）。段1の記録`exp07-todo1-drivecheck_a100_a1`を閉じて、group `exp07-todo1`に上げた（`todo1.md`の「残っていること」の1つ目）。

### 線1のpolar（「何をするか」の1）
| 方法 | 受け入れ2 | 受け入れ3 | 48行列の時間の中央値（秒） | 決定的なモードでの例外 |
|---|---|---|---|---|
| 今の方法（float64のSVDを1つずつ） | 満たす | 満たす | 1.62916 | なし |
| `svd_batched`（B1a） | 満たす | 満たす | 1.61058 | なし |
| `svd_cpu`（B1b） | 満たす | 満たす | 0.868199 | なし |
| `eigh_gram`（B2） | 満たさない | 満たさない | 0.0566893 | 呼んでいない |
| `ns_converged`（B3a） | 満たす | 満たす | 0.0799427 | なし |
| `qdwh`（B3b） | 満たす | 満たす | 0.316457 | なし |
| `gesvda`（B4） | 満たさない | 満たさない | 0.0456135 | 呼んでいない |

- 表の行は方法、列は受け入れの2と3（99行列すべて）、時間（`G_raw`の48行列、準備1回の後の5回の中央値、A100）、決定的なモードで1回呼んだときの例外。入力の段1のdumpのSHA-256は`9d1f311a754f6756c8c4d8b489d01c6131160601c3f3dffc27cf7dd21c037a69`。
- 採った方法：`ns_converged`（2と3を満たす候補のうち、中央値が最も短い）。線1の掃引の4本は、この方法で走らせた。
- 後の確かめ（記録`exp07-todo2-postcheck_a100_a1`）：線1の掃引の4本（step 382まで走ったものすべて）の`dump_step382.pt`で、受け入れの2と3を外れた行列は0。線1の掃引のやり直し（`sweep1cur`）は要らない。
- 図A v3の1節は線1を「SVDの$UV^\top$」と書くが、`ns_converged`は計算の手順が違う（float64の、収束するまでのNewton–Schulz）。線の定義（厳密なpolar $UV^\top$）は変えていない。数学の上では同じ量で、受け入れの2と3がその量を直接確かめた。設計のファイルは変えず、変更の記録（プロジェクトの`claude/exp07_change_log.md`の3節の4）に書いた。

### 決め方の結果
| 規則 | 値 | 決まったこと |
|---|---|---|
| H（モード） | step 12〜60の1 stepの中央値は、$t_{\mathrm{norm}}=0.99167$秒、$t_{\mathrm{det}}=1.06640$秒、比1.0754。線1の方法は、決定的なモードで例外を出さなかった | 比が1.03を超えたので、段2の残り、段3、本番は通常のモード |
| A〜D（線3） | Aの値：0.009が4.16174、0.018が4.10575、0.036が4.15614、0.072が4.29211 | 最良は0.018、中心は0.01833、印なし |
| F（補助の倍率） | Aの値：×0.5が4.12887、×1（掃引のrun）が4.10575、×2が4.11189 | ×1。線3の中心は×1の掃引から出したので、線1・線2と出し方がそろっている |
| A〜D（線2） | Aの値：0.018が4.38049、0.036が4.31217、0.072が4.34124、0.144が4.56813 | 最良は0.036、中心は0.0414、印なし |
| A〜D（線1） | Aの値：0.018が4.37717、0.036が4.30162、0.072が4.31095、0.144が4.43819 | 最良は0.036、中心は0.04718、印なし |
| E（半径） | $\Delta$は、線3の最良のrunが−0.000932、線2が−0.000945、線1が−0.000937、65,536のrunが+0.000873。平均は−0.000485 | restore |
| Eの後の中心 | 生の重みとrestoreの7版で、規則Dを当て直した | 線1が0.04718、線2が0.0414、線3が0.01833（どれも当て直しの前と同じ）。印なし |
| G（上端） | 最小を与えた版は、524,288の3本が`ewa0.95:restore`、65,536のrunが`ewa0.995:restore` | 0.999でないので、0.9995は足さない |

- 表の行は規則、列は値と決まったこと。Aは最後のstepのval loss（1/4の一部）の15版の最小。学習率はLR_ref。
- テスト2：通った。`norm`のrunの初期parameterのSHA-256（`a4a4d1ab…`）とデータのmanifest（`4dfef810…`）が、段1のgpucheck seed 1（A100）と同じ。データの順、token数、予約ファイルのSHA-256も同じ。
- 報告だけ（規則に使わない）：約1億token（step 191）で最良の点は、線1が0.072、線2が0.036、線3が0.036で、線1と線3では最後のstepの最良（0.036、0.018）より大きい学習率だった。

### 合格基準の読み
- 合格基準1：決めたrun 17本がすべて`complete`。
- 合格基準5：W&Bに学習のrun 17本と記録4件があり、`drivecheck`（記録`exp07-todo2-drivecheck_cpu_a1`）で17本・91ファイルがすべて一致（不一致0、欠け0、確かめられないrun 0）。
- 道具の不具合：W&Bへの記録（`todo2_upload_wandb.py`）はDriveのledgerだけにW&Bの欄を書くので、その後の`finish-check`は、17本すべてで「Drive's ledger is not the local one」になった。表示の勧め（`watch`で写し直す）に従うと、Driveのledgerが手元のもので上書きされ、W&Bの欄が消える。段2では`watch`を実行せず、読むだけのセルで、W&Bの3つの欄を除けば17本すべてでDriveと手元のledgerが同じことを確かめてから、Driveのmountを外してランタイムを切った。合格基準の判定には影響しない。段3と本番の道具で直す。

### この結果から言えること・言えないこと
- 言える：バッチ524,288、200,278,016 token、seed 1、学習率一定の条件で、試した4点のうち、決まったvalの一部で最もlossが低い点と、規則が出した中心。規則で決まった補助の倍率、半径、上端、モード、線1のpolarの方法。
- 言えない：
  1. 3本の線の優劣（4点と1 seed）。
  2. restoreがkeepより良いこと。4つの$\Delta$の大きさ（約0.0009）は、段1のseedの差$d_{\mathrm{seed}}=0.035$よりずっと小さく、向きもそろっていない（3本が負、1本が正）。restoreは規則の結果である。
  3. 約1億tokenと2億tokenで最良の点が変わったことの一般化（1 seed）。
  4. 中心の細かい値（「言えること・言えないこと」の節の4のとおり。本番が中心の周りを8点探して吸収する）。
  5. `ns_converged`の学習の時間。1 stepの時間は測っていない（`watch`の表示では、1分に約58 stepで、線2・線3とほぼ同じだった）。

### 残っていること
- `finish-check`とW&Bへの記録の順の不具合を、段3と本番の道具で直す（実行のチャット①が、部分13の依頼で直す）。
- 段1のDriveのファイル：ゴミ箱の古い状態、終わったrunの再開用の状態（6本）、解析用の保存点、テスト2の書き出し（dump）の扱いは、本番の前に使用量を読んで決める（「再開用の状態の置き方とDriveに残ったもの」のとおり）。線1のpolarの候補の測定は終わった。
"""
RESULTS_COMMANDS = {"Delta", "mathrm", "top"}
RESULTS_FORMULAS = {"$UV^\\top$": 2, "$\\Delta$": 2, "$t_{\\mathrm{norm}}=0.99167$": 1,
                    "$t_{\\mathrm{det}}=1.06640$": 1, "$d_{\\mathrm{seed}}=0.035$": 1}

STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 (todo2) was approved on 2026-12-24 and its tools"
              " are being built.\n")
STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; pilot stage 2 (todo2) was run on Colab Pro+ (an A100)"
              " and passed on 2026-12-24; stage 3 (todo3) was approved on 2026-12-24 and its tools are being built.\n")
TODO2_LINE_OLD = ("- todo2: pilot stage 2 (the three lines' LR centers, the auxiliary AdamW's multiplier, the EWA"
                  " radius, the top tau, line 1's polar method and the deterministic mode):"
                  " [todo/todo2.md](todo/todo2.md) (approved 2026-12-24).\n")
TODO2_LINE_NEW = ("- todo2: pilot stage 2 (the three lines' LR centers, the auxiliary AdamW's multiplier, the EWA"
                  " radius, the top tau, line 1's polar method and the deterministic mode):"
                  " [todo/todo2.md](todo/todo2.md) (approved 2026-12-24). Passed on 2026-12-24 (the results are in"
                  " its last section).\n")


def undo_stage2_todo2(text):
    """The approved todo2.md from today's: the results back to （run後に書く）, found exactly once."""
    assert text.count(RESULTS) == 1
    return text.replace(RESULTS, NOT_YET)


def undo_stage2_readme(text):
    """Part 11's README from today's: the status line and the todo2 line put back, each found exactly once."""
    for now, before in ((STATUS_NEW, STATUS_OLD), (TODO2_LINE_NEW, TODO2_LINE_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo2.md

def test_01_todo2_md_has_the_results_in_its_last_section_only():
    data = TODO2.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO2_SHA256
    assert len(data) == TODO2_BYTES and data.count(b"\n") == TODO2_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file
    assert sha(RESULTS) == RESULTS_SHA256 and RESULTS.count("\n") == RESULTS_LINES
    assert text.count(RESULTS) == 1 and text.endswith("\n## 結果\n" + RESULTS) and text.count("\n## 結果\n") == 1
    assert "（run後に書く）" not in text
    lines = RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-24 21:35 EST）：") and lines[-1].endswith("線1のpolarの候補の測定は終わった。")
    assert RESULTS.endswith("。\n") and not RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （run後に書く）
    before = undo_stage2_todo2(text).encode("utf-8")
    assert hashlib.sha256(before).hexdigest() == TODO2_BEFORE_SHA256
    assert len(before) == TODO2_BEFORE_BYTES and before.count(b"\n") == TODO2_BEFORE_LINES
    assert before.decode("utf-8").endswith("\n## 結果\n" + NOT_YET)


def test_02_the_results_lines_and_formulas_as_written():
    # the user's rule (LaTeX, checked not garbled): $ paired on each line, no trailing space, no tab
    for line in RESULTS.splitlines():
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # no control character from a backslash escape, every command whole
    assert not [ch for ch in RESULTS if ord(ch) < 32 and ch != "\n"]
    assert set(re.findall(r"\\([A-Za-z]+)", RESULTS)) == RESULTS_COMMANDS
    for f, n in RESULTS_FORMULAS.items():
        assert RESULTS.count(f) == n, f
    # the summary's JSON, stage 1's dump and the method chosen for line 1
    assert SUMMARY_SHA256 in RESULTS and DUMP_SHA256 in RESULTS and "ns_converged" in RESULTS


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_stage_2_in_its_two_places_only():
    data = undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
        undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
            README.read_bytes().decode("utf-8"))))))))).encode("utf-8")
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256 and len(text.splitlines()) == README_LINES
    for part in (STATUS_NEW, TODO2_LINE_NEW):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == STATUS_NEW  # (a): the third line
    i = lines.index(TODO2_LINE_NEW)  # (b): right after the todo1 line
    assert lines[i - 1].startswith("- todo1:")
    # (b) is part 11's line with one sentence added at its end
    assert TODO2_LINE_NEW == TODO2_LINE_OLD[:-1] + " Passed on 2026-12-24 (the results are in its last section).\n"
    # undone: every byte is part 11's README
    before = undo_stage2_readme(text)
    assert sha(before) == README_BEFORE_SHA256 and len(before.splitlines()) == README_LINES
    assert before.count(STATUS_OLD) == 1 and before.count(TODO2_LINE_OLD) == 1 and "pilot stage 2 (todo2)" not in before
