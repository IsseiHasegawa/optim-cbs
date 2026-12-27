"""exp07 stage 3's results (commit 28, the request of 2026-12-25, sec. 1.4): todo3.md's last section (stage 3 passed
on 2026-12-25 02:15 EST), the README's status and todo3 lines, and the notebook's S-5 and S-6 texts on the first wait
of statecheck-wait. Text only: no GPU, no network, nothing run.

The request's texts are kept here once, as written: undo_stage3_todo3 gives back the todo3.md the user approved,
undo_stage3_readme the README of commits 26 and 27, and undo_stage3_notebook commit 27's notebook, byte for byte. The
README tests of parts 6, 7, 9, 10, 11b and 13b and test 3 of tests/test_exp07_stage2_results.py import
undo_stage3_readme and apply it before their other undos. This file imports no test file but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme, tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme, tests/test_exp07_todo5.py's undo_todo5_readme, tests/test_exp07_part14b_docs.py's undo_part14b_readme and
tests/test_exp07_todo4.py's undo_todo4_readme, which test 3 applies first, in that order (the others import this file).
"""
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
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
TODO3 = EXP / "todo" / "todo3.md"
README = EXP / "README.md"
NOTEBOOK = EXP / "notebooks" / "todo3_colab.ipynb"
TODO3_SHA256 = "3196cd6c3ccce6b25c9ccc447b5fa5db809263fa756a107a288b385e17f195f7"  # commit 28
TODO3_BYTES, TODO3_LINES = 64_265, 360
TODO3_BEFORE_SHA256 = "d0eca9ee06276c1451de7729d136269dbd25c33e6baef684391b169c4e3ce2b8"  # the bytes the user approved
TODO3_BEFORE_BYTES, TODO3_BEFORE_LINES = 54_174, 300
# the text alone, its last \n included
RESULTS_SHA256 = "9c814a599c5eab941b6ec50cf2aa42733beef4183fb114b7401e7638b176edbb"
RESULTS_BYTES, RESULTS_LINES = 10_113, 61
README_SHA256 = "797a78c596948568f2747409f92d0b9630300fb6810e5cb7b544947c17cc7eee"  # commit 28
README_BYTES = 6_934
README_BEFORE_SHA256 = "d1880fe356835176d06cbed5bf6d3ec645e2b6dd568abcf7863e393874881663"  # commits 26 and 27
README_BEFORE_BYTES = 6_881
README_LINES = 59  # before and after
NOTEBOOK_SHA256 = "772c7e5cf33755c41efa56e79ad50f08bffbd0dbb0d3bad0f07d281e382c0ad3"  # commit 28
NOTEBOOK_BYTES = 44_617
NOTEBOOK_BEFORE_SHA256 = "21d936797fbcc9e5d733beeae39034ff5bd83898baca5b444199aa118a02db62"  # commit 27
NOTEBOOK_BEFORE_BYTES = 44_543
SUMMARY_SHA256 = "8259d46175d5d17fbbae703fc0e23d931f5500c4d5b124f7c37d50a6a1f0ccae"  # todo3's summary JSON
TARGET_SHA256 = "c58747338af0d2f29ef1961145aabc56fdcb0f474f422457c95865e790d2c801"  # decisions/target.json
COMMON_SHA256 = "911e8d509baba99190b26c2d80180db4cfd5419fbb039439638ca43da5bb58cb"  # decisions/common_tokens.json
STAGE2_SUMMARY_SHA256 = "55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39"
COMMIT = "2ffcffe"  # every stage-3 process and the summary

# ----------------------------------------------------------------------------- the request's texts (sec. 1.1 to 1.3)

NOT_YET = "（run後に書く）\n"  # todo3.md's last line as approved
RESULTS = r"""- 判定（2026-12-25 02:15 EST）：合格基準1〜6をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo3/check/todo3_20261225T071523Z.json`と`.md`（JSONのSHA-256は`8259d46175d5d17fbbae703fc0e23d931f5500c4d5b124f7c37d50a6a1f0ccae`。まとめを作ったコードはcommit `2ffcffe`）。決めた値のファイルは`todo3/decisions/target.json`（SHA-256 `c58747338af0d2f29ef1961145aabc56fdcb0f474f422457c95865e790d2c801`）と`todo3/decisions/common_tokens.json`（SHA-256 `911e8d509baba99190b26c2d80180db4cfd5419fbb039439638ca43da5bb58cb`）。下の値は、断りがなければ、これらのファイルの値である。記録は、プロジェクトの`claude/exp07_stage3_result_2026-12-25.md`にある。
- 段3を始める条件：1〜7を、statecheckの最初のprocessの前に確かめた。段2のまとめは`todo2_20261225T023521Z.json`（SHA-256 `55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39`）で、3本の線の中心に印はない（条件6の知らせは要らなかった）。変更の記録の4節に要求はない。`setup`で読んだDriveの使用量は85,138,766,656 bytes。
- 経過：A100-SXM4-40GBのセッション1つ（`20261225T055009Z`、2026-12-25 00:47〜02:08 EST、接続77.8分）で、`setup`、statecheck（段階1、`statecheck-wait`、段階2、`statecheck-judge`）、線3のrun、`trash`、線2のrun、線1のrun、`decisions`をこの順に行った。どのprocessもcommit `2ffcffe`。合格基準6の`drivecheck`は、runを書いたVMでは確かめられないので、続けてCPUのランタイム（セッション`20261225T071244Z`）で行い、同じランタイムでW&Bへの記録とこのまとめを行った。
- 終わり方：段3のrun 3本とstatecheckのrun 2本はすべて`complete`で、どれも試行は1回。statecheckの(r)は、最初のprocessがstep 50の後に止まり（`killed_for_statecheck`）、Driveの置き場aから再開して`complete`になった。費用の確かめで止まったprocessはない。
- 時間：線3は約19分（06:05〜06:24 UTC）、線2は約19分（06:26〜06:45 UTC）、線1は約20分（06:46〜07:06 UTC）。3本とも30分より短く、30分の規則で状態を書いたことはない。
- ユニット（合格基準5）：段3は12.79（A100のセッション12.79、1時間あたり9.8612。CPUのセッション0.00）。段2の23.97と合わせて36.76（上限70）。項目ごとの目安（各`start`の時点の読みの差）は、準備0.80、statecheck 1.59、線3 3.20、線2 3.19、線1から終わりまで4.01。セッションの記録の外で減った分はない。最初の読みは262.31、最後の読みは249.52。見込み（16.81）より4.02少なく、うち2.43は線1から終わりまでの行（見込みは前のpolarの時間で置いた6.44）。
- W&B：学習のrun 5本と、学習でない記録4件（`setup`、statecheckの`a1`と`a2`、`drivecheck`）を上げた（group `exp07-todo3`）。

### statecheck（「再開用の状態」）
- (u)の状態は`a@15, b@30, a@45`で、`complete`の後に置き場を短い中身にした。(r)は`a@15, b@30, a@45`の後、step 45の置き場aのDriveへの写しが`ok`になってから、step 50の後にSIGKILLで止まり、手元のフォルダは`/content/exp07_runs_killed/`へ移った。
- `statecheck-wait`（(r)の試行につき1回）：Driveの2つの置き場の`size`と`md5Checksum`が、待ちを始めてから15.2秒（読み2回）で手元と同じになった。報告だけ：(r)を止めてから待ちを始めるまで97.6秒。

| 合格 | 結果 | 読んだ値 |
|---|---|---|
| 1 | 真 | step 60の8版のval lossが(u)と(r)で`==`、`final_params_sha256`も同じ（`13dabb58f45030c52e77085d85f17257a6d286e9df7184700787476f077c93f9`） |
| 2 | 真 | `config.resume1.json`：置き場a（step 45）から、記録をDriveの写しから読んで再開した。置き場b（step 30）も確かめを通った。2つとも`state_index.jsonl`の最後の行と一致（`index`が`match`） |
| 3 | 真 | 待ちの結果は1つで、`matched`が真、15.25秒（上限600秒） |
| 4 | 真 | Drive APIで、(u)と(r)の置き場4つの`size`が26。その上書きは`end.json`の写しの`ok`の後 |
| 5 | 真 | statecheckの`resume/`を親に持つゴミ箱のファイルは0件。`usageInDriveTrash`の`setup`からの差は0 |

- 表の行は合格の番号、列は結果と読んだ値。記録は`exp07-todo3-statecheck_a100_a1`（1〜4）と`exp07-todo3-statecheck_a100_a2`（1〜4の写しと5）。
- 報告だけ：(u)の`final_params_sha256`は、段2の`det`のrun（`exp07-todo2-det_ns5_mu0950_b524288_lr0p018_s1_a100_det_a1`）と同じ。別のセッション・別のVMで、決定的なモードの結果がbitで再現した。
- Driveの使用量は、(r)の置き場2つが中身のある間に約3.9 GB増え、短い中身にした後で戻った（85,138,766,656、89,024,757,854、85,139,434,661 bytesの順）。

### 決め方の結果
| 線 | $L_\ell$（step 763、版の最小） | 最小の版 | $S_\ell$ | $E_\ell$（token） | $S_\ell$の最小の版 |
|---|---|---|---|---|---|
| 線3 | 3.9118008494377134 | `ewa0.98:restore` | 405.0979367516745 | 212387987.06366193 | `ewa0.95:restore` |
| 線2 | 4.083032965660095 | `ewa0.98:restore` | 738.3554154486778 | 387110884.0547564 | `ewa0.98:restore` |
| 線1 | 4.083002024888993 | `ewa0.98:restore` | 736.4607788400627 | 386117548.8164988 | `ewa0.98:restore` |

- 表の行は線、列は規則Tの値（最後のstepのval（1/4の一部）の8版の最小と、その版）と規則Eの値（目標を初めて下回るstepを補間した$S_\ell$、$E_\ell=524{,}288\,S_\ell$、$S_\ell$の最小を与えた版）。学習率は、線3が0.01833、線2が0.0414、線1が0.04718（段2の中心）。
- 規則T：$L^*=4.093032965660095$（文字列。目標を決めた線は線2）。
- 規則C：$T_c=483{,}917{,}824$（923 step。最も遅い線は線2で、$1.25\times738.3554154486778$を切り上げて923）。上限の954 step以下。
- 規則F：参考の値（全体のvalの最小の最大＋0.01）は4.09155250847339630126953125。生の重みの$\Delta$（6点）の平均と標準偏差は、線3が0.000828と0.000597、線2が0.001886と0.000393、線1が0.002110と0.000505。18点をまとめた標準偏差は0.000746で、0.001を超えていない。
- 報告だけ：線1の1 stepの時間は1.0314秒（step 108と763の`train_time_s`から）。0.9995の版はない（段2で足さないと決まった）。切り替えの幅は3本とも範囲内（線1と線2はstep 611、線3はstep 306で、どれかの版が$L^*+0.65$以下）。
- 目標を決めた線2は、粗い格子の最後の区間（step 611と763の間）で目標を下回った。この区間を直線で補間した誤差は0.6%以下で、規則Cの倍率1.25に入る（承認の表の3の根拠1）。

### 合格基準の読み
- 合格基準1：段3のrun 3本とstatecheckのrun 2本がすべて`complete`。
- 合格基準2：$L^*$、3本の$E_\ell$（どれも`None`でない）、$T_c$が出て、`decisions/`の2つのファイルが、計算し直した値と同じ。
- 合格基準3：規則Fの1と2を記録した。
- 合格基準4：上の表のとおり。
- 合格基準6：W&Bに9件すべてがあり、`drivecheck`（記録`exp07-todo3-drivecheck_cpu_a1`）で5本・32ファイルがすべて一致（不一致0、欠け0、確かめられないrun 0）。
- 段2の道具の不具合（W&Bに上げた後の`finish-check`）は起きなかった：A100のランタイムの`finish-check`も、CPUのランタイムの`finish-check`も`OK`。

### この結果から言えること・言えないこと
- 言える：段3の条件（524,288、seed 1、段2で決めた中心の学習率、学習率一定、通常のモード）で、3本の線の最後のstepのval loss（1/4の一部）から、前もって決めた式で出した目標loss、各線の目標までのtoken数、共通のtoken数。再開用の状態の置き場2つの書き方とDriveからの再開が、A100とDriveで、中断しないrunとbitで同じ結果を出したこと。
- 言えない：
  1. 3本の線の優劣（1 seed・1つの学習率）。線3が少ないtokenで目標に届いたことも、線1と線2の$L_\ell$の差（約0.00003）も、このseedの結果である。
  2. ほかのバッチで、目標に届くtoken数が524,288より少ないこと（双曲線の式を仮定した推測）。
  3. 倍率1.25が、seedの違いに十分な余裕であること。4億tokenでのseedの差の大きさ。
  4. 粗い格子で読んだ$E_\ell$が、本番の細かい格子で読む$S$と同じ細かさであること。
  5. 全体のvalで定義した目標と、1/4の一部で定義した目標が、同じ設定を選ぶこと（揺れは1本6点の粗い見積もり）。
  6. Driveへ送っている途中でVMが切れたときの動きと、30分の規則による実際の書き込み（「この確かめで言えないこと」のとおり。段3では30分の書き込みは1回も起きなかった）。

### 残っていること
- 本番の費用を、$E_\ell$、線1の1 stepの時間、$T_c$で計算し直し、本番の上限を決める（「費用と上限」）。
- 本番の事前登録：規則Xと$T_c$を本番の道具に入れる。承認の前に、図C・図Dの設計と、変更の記録の4節の要求を読む。
- notebook（`notebooks/todo3_colab.ipynb`）のS-5とS-6の説明文を、道具の動き（その試行の最初の、ただ1つの待ちの結果）に合わせた（この結果と同じcommit）。段3で使ったnotebookはcommit `2ffcffe`のもので、コードのセルは変えていない。
- CPUのランタイムで`wandb==0.30.0`を入れたとき、Colabにあった`google-adk`とopentelemetryの版の食い違いを、pipが`ERROR`の行で知らせた。exp07の道具はどちらもimportせず、W&Bへの記録は9件とも通った。
"""
RESULTS_COMMANDS = {"Delta", "ell", "times"}
RESULTS_FORMULAS = {"$L^*=4.093032965660095$": 1, "$T_c=483{,}917{,}824$": 1,
                    "$E_\\ell=524{,}288\\,S_\\ell$": 1, "$1.25\\times738.3554154486778$": 1}

# sec. 1.2 (a): the end of the README's third line, each with its one leading space
STATUS_OLD = " stage 3 (todo3) was approved on 2026-12-24 and its tools were built (parts 12 and 13)."
STATUS_NEW = " pilot stage 3 (todo3) was run on Colab Pro+ (an A100) and passed on 2026-12-25."
# sec. 1.2 (b): one space and this sentence after the todo3 line's end
TODO3_ADDED = "Passed on 2026-12-25 (the results are in its last section)."
TODO3_LINE_OLD = ("- todo3: pilot stage 3 (the target loss and the common token count, from one run of each line "
                  "at 524,288 for 763 steps): [todo/todo3.md](todo/todo3.md) (approved 2026-12-24).\n")
TODO3_LINE_NEW = TODO3_LINE_OLD[:-1] + " " + TODO3_ADDED + "\n"

# sec. 1.3: twice in the notebook, once in each of the markdown cells S-5 and S-6
NB_OLD = "S-4の最後の結果が`matched True`"
NB_NEW = "S-4の最初の結果（(r)の試行につき1つだけ）が`matched True`"
NB_CELLS = ("## S-5. ", "## S-6. ")


def undo_stage3_todo3(text):
    """The approved todo3.md from today's: the results back to （run後に書く）, found exactly once."""
    assert text.count(RESULTS) == 1
    return text.replace(RESULTS, NOT_YET)


def undo_stage3_readme(text):
    """The README of commits 26 and 27 from today's: the status line's end and the todo3 line put back, each found
    exactly once."""
    for now, before in ((STATUS_NEW + "\n", STATUS_OLD + "\n"), (TODO3_LINE_NEW, TODO3_LINE_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def undo_stage3_notebook(text):
    """Commit 27's notebook from today's, as text: S-5's and S-6's phrase put back, found exactly twice."""
    assert text.count(NB_NEW) == 2
    return text.replace(NB_NEW, NB_OLD)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo3.md

def test_01_todo3_md_has_the_results_in_its_last_section_only():
    data = TODO3.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO3_SHA256
    assert len(data) == TODO3_BYTES and data.count(b"\n") == TODO3_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file
    assert sha(RESULTS) == RESULTS_SHA256
    assert len(RESULTS.encode("utf-8")) == RESULTS_BYTES and RESULTS.count("\n") == RESULTS_LINES
    assert text.count(RESULTS) == 1 and text.endswith("\n## 結果\n" + RESULTS) and text.count("\n## 結果\n") == 1
    assert "（run後に書く）" not in text
    lines = RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-25 02:15 EST）：") and lines[-1].endswith("W&Bへの記録は9件とも通った。")
    assert RESULTS.endswith("。\n") and not RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （run後に書く）
    before = undo_stage3_todo3(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO3_BEFORE_SHA256
    assert len(data0) == TODO3_BEFORE_BYTES and data0.count(b"\n") == TODO3_BEFORE_LINES
    assert before.endswith("\n## 結果\n" + NOT_YET)
    # the pre-registration (every line up to 「## 結果」) is the approved one
    assert text[:-len(RESULTS)] == before[:-len(NOT_YET)]
    with pytest.raises(AssertionError):
        undo_stage3_todo3(before)


def test_02_the_results_lines_and_formulas_as_written():
    # the user's rule (LaTeX, checked not garbled): $ paired on each line, no trailing space, no tab
    for line in RESULTS.splitlines():
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # no control character from a backslash escape, no em dash, every command whole
    assert not [ch for ch in RESULTS if unicodedata.category(ch) == "Cc" and ch != "\n"]
    assert "\u2014" not in RESULTS
    assert set(re.findall(r"\\([A-Za-z]+)", RESULTS)) == RESULTS_COMMANDS
    for f, n in RESULTS_FORMULAS.items():
        assert RESULTS.count(f) == n, f
    # the summary's JSON, the two decision files, stage 2's summary and the commit of the code
    for s in (SUMMARY_SHA256, TARGET_SHA256, COMMON_SHA256, STAGE2_SUMMARY_SHA256, COMMIT):
        assert s in RESULTS, s


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_stage_3_in_its_two_places_only():
    data = undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
        undo_todo4_results_readme(README.read_bytes().decode("utf-8"))))))).encode("utf-8")
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256
    assert len(data) == README_BYTES and len(text.splitlines()) == README_LINES
    for part in (STATUS_NEW, TODO3_LINE_NEW):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2].startswith("Status: ") and lines[2].endswith(STATUS_NEW + "\n")  # (a): the third line's end
    i = lines.index(TODO3_LINE_NEW)  # (b): right after the todo2 line
    assert lines[i - 1].startswith("- todo2:")
    # undone: every byte is the README of commits 26 and 27
    before = undo_stage3_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == README_BEFORE_SHA256
    assert len(data0) == README_BEFORE_BYTES and len(before.splitlines()) == README_LINES
    assert before.count(STATUS_OLD + "\n") == 1 and before.count(TODO3_LINE_OLD) == 1
    assert STATUS_NEW not in before and TODO3_ADDED not in before
    with pytest.raises(AssertionError):
        undo_stage3_readme(before)


# ----------------------------------------------------------------------------- test 4: the notebook

def test_04_the_notebook_has_the_first_wait_in_s5_and_s6_only():
    data = NOTEBOOK.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == NOTEBOOK_SHA256 and len(data) == NOTEBOOK_BYTES
    assert text.count(NB_NEW) == 2 and text.count(NB_OLD) == 0
    # undone: every byte is commit 27's notebook
    before = undo_stage3_notebook(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == NOTEBOOK_BEFORE_SHA256 and len(data0) == NOTEBOOK_BEFORE_BYTES
    assert before.count(NB_OLD) == 2 and NB_NEW not in before
    with pytest.raises(AssertionError):
        undo_stage3_notebook(before)
    # both read as JSON; the code cells' sources are the same, and only the markdown cells S-5 and S-6 differ
    nb, nb0 = json.loads(text), json.loads(before)
    assert {k: v for k, v in nb.items() if k != "cells"} == {k: v for k, v in nb0.items() if k != "cells"}
    assert len(nb["cells"]) == len(nb0["cells"])
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and code == [c["source"] for c in nb0["cells"] if c["cell_type"] == "code"]
    changed = [(c, c0) for c, c0 in zip(nb["cells"], nb0["cells"]) if c != c0]
    assert len(changed) == 2
    for (c, c0), head in zip(changed, NB_CELLS):
        src, src0 = "".join(c["source"]), "".join(c0["source"])
        assert c["cell_type"] == c0["cell_type"] == "markdown" and src.startswith(head) and src0.startswith(head)
        assert {k: v for k, v in c.items() if k != "source"} == {k: v for k, v in c0.items() if k != "source"}
        assert src.count(NB_NEW) == 1 and src.replace(NB_NEW, NB_OLD) == src0
