"""exp07 part 9 (the request of 2026-12-24, sec. 3, tests 1 to 4): stage 1's results in todo1.md's last section
(passed on 2026-12-24, with the user's five decisions after it), the README's status, its todo1 line and its Data
section, CLAUDE.md sec. 5's paragraph of exp07 TODO1, and data/reserved_files.json (the bytes on Drive). Text and JSON
only: no GPU, no network, nothing run.

The request's texts are kept here once, as written: undo_part9_todo1 and undo_part9_readme give back c8410c7's files
(part 8c) byte for byte, and tests/test_exp07_part6.py and tests/test_exp07_part7.py undo part 9 first. This file
imports neither of them (they import it). Part 10 (the README's status, todo2 line and part 10 tools) is undone first
in test 2, by tests/test_exp07_part10.py's undo_part10_readme.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 10 (the README's status, todo2 line and part 10 tools) undone first in test 2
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
CLAUDE_MD = REPO / "CLAUDE.md"
RESERVED = EXP / "data" / "reserved_files.json"
TODO1_SHA256 = "bef96520fd5d59574804d677901aaeb739f78ca324badc05d33f06673472bf60"  # part 9
TODO1_BEFORE_SHA256 = "d26a146b1892af5b139dffd366ccd1f01ae8befd419c76c5f8d244c5e1d5fa06"  # c8410c7 (part 8c)
README_SHA256 = "f8f94de611cd448d8cde1b9207eafc99097d68e9a8cbcee40af04d09c90b9313"  # part 9
README_BEFORE_SHA256 = "13aecd90119f2789d71589d9f1b44cfb64ba2d54c109810da702e1a82b18afcd"  # c8410c7
RESERVED_SHA256 = "637e34c65b4e0674c76d04183d1d56b36a4ffb64392cbbaf47f3b8c61e08defd"  # MyDrive/optim-cbs/exp07/data/'s
RESERVED_BYTES = 936


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


# under the aliases the tools give them (todo1_common, todo1_run, the check), so no second copy is made
C = _load("exp07_common", "exp07_common")
I = _load("todo1_items", "exp07_todo1_items")
TC = _load("todo1_common", "exp07_todo1_common")

# ----------------------------------------------------------------------------- the request's texts (sec. 1.1 to 1.3)

NOT_YET = "（まだない）\n"  # todo1.md's last line up to part 8c
RESULTS = r"""- 判定（2026-12-24 00:18 EST）：合格基準1〜6をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo1/check/todo1_20261224T051824Z.json`と`.md`（JSONのSHA-256は`71b617f919a04f00d18690954236ee9939d40d7fa1c85d6d2fa4cfc71b5daaf8`。まとめを作ったコードはcommit `c8410c7`）。下の値は、断りがなければ、このまとめのJSONの値である。分析は、プロジェクトの`claude/exp07_stage1_analysis_2026-12-24.md`にある。
- 経過：セッションは5つ（A100-SXM4-40GBが4つ、L4が1つ）。最初のセッションを開いたのは2026-12-23 10:05 EST、最後のセッションを閉じたのは12-24 00:17 EST。接続の合計は184.3分。
  - 試行1（改定4の(1)）とやり直し（改定5の(1)）の後、A100のセッション`20261223T230626Z`（12-23 18:06〜18:37 EST）で、`detprobe`、中断と再開、テスト2、テスト1の実際の入力の部分を行った。
  - 同じセッションの`esttime`（8系列）が0.17秒で失敗した（`RuntimeError: Invalid device argument`、記録`exp07-todo1-esttime_p8_a1`、status `failed`）。ユーザーの判断で、32系列の`esttime`を始めずにセッションを閉じた。原因は、推定の道具がCUDAの初期化の前に`torch.cuda.reset_peak_memory_stats`を呼んでいたこと（プロジェクトの`claude/exp07_stage1_esttime_failure_cause_2026-12-23.md`）。道具を直した（commit `8d5fab5`・`0120e5e`・`c8410c7`。変えたのは`figb_estimate.py`と`todo1_run.py`で、GPUメモリの最大値の測り方と、例外の場所の記録）。事前登録は変えていない。
  - A100のセッション`20261224T032806Z`（12-23 22:28〜22:37 EST）で`esttime`の2つを、L4のセッション`20261224T035158Z`（12-23 22:51〜12-24 00:17 EST）で「何をするか」の5の項目とW&Bへの記録を行った。
  - 学習のrunを走らせたセッションは3つで、commitは`c8eead7`（gpucheckとA100の時間のrun）、`fbb5ed2`（`detprobe`と中断と再開）、`c8410c7`（L4）。学習のコード`train_exp07.py`は、この3つのcommitで同じである。
- 終わり方：学習のrun 14本はすべて`complete`で、どれも試行は1回（gpucheck 3本、timing 6本、resume 3本、detprobe 1本、mbfit 1本）。`interrupted`はなかった。外した項目はない。mbfitは64系列で入ったので、32系列と16系列は走らせていない。
- ユニット（合格基準5）：20.46（上限30）。セッションの順に2.02、8.38、4.76、1.43（ここまでA100）、3.87（L4）。ほかに、セッションの記録の外で2.42減った（最初の読み311.03、最後の読み288.15）。セッションの最後の読みと、次のセッションの最初の読みの差で、順に0.80、0.00、0.80、0.82【計算】。セッションの記録を閉じてからランタイムを切るまでと、次のランタイムにつないでから読むまでの分と考えられる【解釈】。
- W&B：学習のrun 14本と、学習でない記録12件を上げた（group `exp07-todo1`。2026-12-24 00:11〜00:13 ESTに上げたときの出力）。

### 測ることの値
| # | 値 |
|---|---|
| 1 | A100の時間のrun（stepごとに同期。step 12〜60の49 stepの中央値。かっこの中は、MuonHのstepとAdamWのstep）：線2・524,288は1.001秒（0.0596秒、0.0012秒）、線2・65,536は0.179秒（0.0584秒、0.0012秒）、線3・65,536は0.180秒（0.0592秒、0.0012秒）、線1・524,288は2.619秒（1.687秒、0.0012秒）、線1・65,536は1.736秒（1.616秒、0.0012秒）。A100のgpucheck（線3・524,288、合計だけ。画面の行の差の中央値、187 step）：seed 1は0.979秒、seed 2は0.981秒。L4：gpucheck（線3・524,288）は4.96秒、時間のrun（線1・524,288）は15.588秒（10.679秒、0.0041秒） |
| 2 | processの開始から最初のstepの終わりまで。A100：83.1秒（gpucheckと524,288の時間のrunのprocess）、81.8秒（65,536の時間のrunのprocess）、56.7秒（`detprobe`）、54.9秒（中断と再開のu1・u2のprocess）、44.0秒（rの再開の後のprocess）。L4：118.2秒（mbfit）、115.0秒（gpucheckと時間のrunのprocess）。rを途中で止めたprocessは`end.json`を書かないので、値がない |
| 3 | gpucheckの最後のstep（step 200）、生の重みと写し7つ。全体、1/2、1/4、1/8の順に、A100のseed 1は53.8秒、27.0秒、13.5秒、6.8秒。A100のseed 2は53.9秒、27.0秒、13.5秒、6.8秒。L4は269.8秒、134.9秒、67.6秒、33.6秒 |
| 4 | 解析用の保存点：229,537,954 bytes、手元への書き込み0.92〜1.00秒、Driveへの写し2.0〜2.3秒。再開用の全状態：1,942,773,725 bytes（A100のgpucheck。L4のgpucheckは1,942,773,661 bytes）、手元への書き込み8.3〜14.8秒、SHA-256は5.8〜6.3秒、Driveへの写し17.9〜20.5秒。時間は、gpucheck 3本と中断と再開の3本の、runごとの中央値の幅（u2だけは書き込み55.0秒、写し64.5秒で、この幅に入れていない）。1回ごとの最大は、書き込み94.5秒、写し108.1秒（A100のseed 2のgpucheck）。写しの確かめ（`mirror_log.jsonl`）は、すべて`ok` |
| 5 | `torch.cuda.max_memory_allocated`は15,600〜15,772 MiB、`nvidia-smi`の最大は22,406〜22,776 MiB（14本）。L4（全体23,034 MiB）は、学習の小分け64系列で入った |
| 6 | ユニットは上のとおり。学習したtokenは、セッションの順に0、284,426,240、39,583,744、0、138,936,320。接続の時間は、順に10.2分、48.1分、31.0分、9.6分、85.3分。ユニット÷接続の時間は、A100の4つのセッションの合計で1時間あたり10.1（セッションごとには8.9〜11.8）、L4で2.7【計算】。Colabの画面の表示は、A100で1時間あたり約9.59だった（2026-12-23、ユーザーの読み） |
| 7 | 推定1回（A100、線3・seed 1のgpucheckの最後の保存点）：8系列は94.0秒で最大allocated 4,002 MiB、32系列は84.2秒で9,006 MiB。そのうち最初の小分けが、46.2秒と43.4秒。$\mathfrak B$とその材料の値は、書き出していない |
| 8 | 21個のファイル（val 1個とtrain 20個）は、どれも100,000,000 token。学習用の17個で1,700,000,000 token（下限は1,600,000,000） |
| 9 | 使用量：gpucheckのprocessの前は19,233,363,266 bytes（うちゴミ箱2,757）、後は59,078,063,563 bytes（ゴミ箱31,084,382,357）、L4のセッションの初めは79,319,452,802 bytes（ゴミ箱42,741,024,707）。`exp07/`の下でゴミ箱にあったのは、gpucheckの後が16件、L4のセッションの初めが22件で、どれもrunの`resume/`の`state.pt`か`state.pt.tmp`（1,942,773,725 bytes）。数は、状態を置き換えた回数と同じ（gpucheckは1本につき9回書いて8件、中断と再開は1本につき2件）。置き換えた古い状態はゴミ箱に入り、容量に数えられる（「測ること」の9の【未確認】への答え）。上限（`limit`）は429,496,729,600 bytes |

### テストの結果
| テスト | 結果 |
|---|---|
| 1 | 通った（記録`exp07-todo1-ns5gpu_a2`）。乱数の行列で、NS5の差の最大は$3.5\times10^{-7}$、compileした経路のNS5は$2.9\times10^{-7}$、線1の$P$の特異値と1の差は$3.6\times10^{-8}$、$\langle C,P\rangle$と$\lVert C\rVert_{\mathcal S_1}$の相対差は$4.3\times10^{-11}$。実際の入力48行列で、同じ順に$5.0\times10^{-7}$、$4.7\times10^{-7}$、$3.6\times10^{-8}$、$4.4\times10^{-10}$。基準はどれも$10^{-5}$。行列積の精度は`highest`。試行1（`exp07-todo1-ns5gpu_a1`、float32のSVD）は、$P$の特異値と1の差が$8.9\times10^{-5}$で通らなかった（改定4） |
| 2 | 通った（記録`exp07-todo1-momtest_a1`）。(a) 相対差0.000737（同じbatchの勾配を2回計算したときの相対差は0.000732）。(b) $M_k$は0、$C_k$は$1.4\times10^{-7}$。(c) 0.3135 |
| 3 | 通った（決定的なモード。`detprobe`は`complete`）。u1とu2、u1とrは、全部のval loss、毎stepの学習のloss、最後の全parameterが1 bitも違わない。rがstep 108で読み込んだ状態のSHA-256は、書いたときと同じ |
| 4 | 通った（A100は記録`exp07-todo1-setup_a100_a4`、L4は`exp07-todo1-setup_l4_a1`） |
| 5 | 通った（記録`exp07-todo1-drivecheck_l4_a1`）。A100のrun 11本の109ファイルで、一致109、不一致0、欠け0 |

### 決めることの結果
| 決めること | 値 | 決まったこと |
|---|---|---|
| 1 | $d_{\mathrm{seed}}=0.03498$、$d_{\mathrm{GPU}}=0.00333$ | $d_{\mathrm{GPU}}\le d_{\mathrm{seed}}$なので、組（線×バッチ）ごとにGPUの種類が違ってよい。1つの組の中は同じ種類 |
| 2 | 標準偏差は、1/8が0.001637、1/4が0.000841、1/2が0.000341（18点、17で割る） | 0.001以下で最も小さい1/4（2,560系列）を使う |
| 3 | $\delta$は0.3150、0.2870、0.3035（A100のseed 1、A100のseed 2、L4のseed 1）。$2\delta_{\max}=0.630$【計算】 | 幅は0.65 |
| 4 | 改定5の確かめで、14本とも当たらなかった | $W=0$のまま |
| 5 | 予約は000018・000019・000020。学習用の17個で1,700,000,000 token。`reserved_files.json`のSHA-256は`637e34c65b4e0674c76d04183d1d56b36a4ffb64392cbbaf47f3b8c61e08defd` | 同じファイルを、repoの`experiments/exp07_colab_abcd/data/reserved_files.json`にも置いた |

### 合格基準の読み
- 合格基準3：まとめの道具は、学習のrunの最後の試行の終わり方で判定する（commit `4153e31`。段1の前に決めた）。`esttime`の1回目の失敗は、学習のrunでない記録なので、この判定に入っていない。「測ること」の7は、最新の記録（`exp07-todo1-esttime_p8_a2`と`exp07-todo1-esttime_p32_a1`。どちらも`complete`）で判定した（commit `f8e7df6`。段1の前に決めた）。事前登録の文（「どのrunも」）は、学習のrunでない記録の失敗をどう数えるかを決めていない。
- 合格基準6：まとめの道具は、W&Bへの記録を学習のrun 14本について確かめ、Driveの写しのchecksumをテスト5で確かめる。学習でない記録13件のうち、12件はW&Bにあり、1件はない（下の「残っていること」）。

### 段1の後にユーザーが決めたこと（2026-12-24 00:54 EST）
材料は、プロジェクトの`claude/exp07_after_stage1_decisions_2026-12-24.md`（費用の計算し直しと、候補）。
1. 線1のSVDの対策：線の定義（厳密なpolar $UV^\top$）は変えない。計算を速くする候補を段2のセッションの初めに測り、前もって決めた基準を満たす最も速いものに替える。満たす候補がないか、今より速くなければ、今のままにする。候補と基準は`todo2.md`に前もって書く。
2. 図A＋図Bの上限：段ごとに決める。段2＋段3（線1のpolarの測定を含む）は70ユニット。本番（図Aの本番と図B）の上限は、段3の後に費用を計算し直してから決める。これは、図A v3の7節の「図A＋図Bの上限は、段1の後にユーザーが決める」（3節の1にも同じ決まりがある）を変える（本番の上限を決める時期を、段3の後に移す）。設計のファイルは変えていない。この変更は`todo2.md`にも書く。
3. L4とG4：A100だけで走らせる。A100が取れないときに限り、L4で線2・線3の組をまるごと走らせてよい（線1はL4で走らせない）。G4は使わない（測っていない）。
4. probeの小分け：8系列。
5. 再開用の全状態：時間で決める。runの始まり、または前に書いたときから30分以上たったら、次のstepの後に書く（30分より短いrunでは書かない）。終わったrunの状態は残さない。Driveのゴミ箱の扱いは、本番の前に確かめてから決める。350 GBの規則は、道具で確かめる。

### この結果から言えること・言えないこと
- 言える：段1のColabの環境（A100-SXM4-40GBとL4、PyTorch 2.14.0+cu130）での、1 step・val・保存点・推定1回の時間、保存点の大きさ、GPUメモリ、ユニット。テスト1〜5が基準を満たしたこと。規則で決まる5つの値。
- 言えない：
  - 学習率、$\tau_{\mathrm{EWA}}$、目標loss、CBSについて（「言えること・言えないこと」の節のとおり。段1の値を、これらの選択に使わない）。
  - 時間のばらつき。時間のrunは条件ごとに1本（seed 1、60 step）で、runの間の差は測っていない。再開用の全状態の書き込みと写しは、1回ごとの差が大きい（中央値の数倍の回がある）。
  - ユニットの正確な率。Colabの表示の読みは飛び飛びに下がるので（A100では約0.8ずつが多い）、短いセッションの使用量は粗い【解釈】。
  - GPUの種類の差とseedの差の確かな大きさ（1組からの目安）。
  - A100のほかの型（80GB、PCIe）とG4での時間とユニット。段1のA100のセッションは、4つともA100-SXM4-40GBだった。

### 残っていること
- A100のセッションで測ったDriveの使用量の記録（`exp07-todo1-drivecheck_a100_a1`）は、statusが`running`のままで、W&Bに上がっていない。道具が、使用量だけの記録を`complete`にしない作りのため。値はDriveの記録とまとめにある（「測ること」の9）。段2の道具を作るときに直して上げる。
- 段1のDriveのファイル：L4のセッションの後の使用量は測っていない。ゴミ箱の中の古い状態と、終わったrunの再開用の状態（6本）の扱いは、まだ決めていない（消すのは取り消せない操作で、決めるのはユーザー）。解析用の保存点とテスト2の書き出し（dump）は、線1のpolarの候補を測り終えるまで残す予定。
"""
# the LaTeX commands the results use (the user's rule: formulas in LaTeX, checked not garbled)
RESULTS_COMMANDS = {"mathfrak", "times", "langle", "rangle", "lVert", "rVert", "mathcal", "mathrm", "le", "delta",
                    "max", "top", "tau"}

STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; implementation in progress; nothing has been "
              "run.\n")
STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+ "
              "(an A100 and an L4) and passed on 2026-12-24; stage 2 is not pre-registered yet.\n")
TODO1_LINE_OLD = ("- todo1: pilot stage 1 (timing, sizes, GPU types and implementation tests): "
                  "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 5).\n")
TODO1_LINE_NEW = ("- todo1: pilot stage 1 (timing, sizes, GPU types and implementation tests): "
                  "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 5). Passed on 2026-12-24 (the results "
                  "are in its last section).\n")
DATA = ("## Data\n"
        "- `data/reserved_files.json`: the 17 training files and the 3 reserved files (names and SHA-256) that stage 1's "
        "`setup` fixed (todo1.md 決めること 5), the same bytes as `MyDrive/optim-cbs/exp07/data/reserved_files.json` "
        "(SHA-256 `637e34c65b4e0674c76d04183d1d56b36a4ffb64392cbbaf47f3b8c61e08defd`).\n"
        "\n")
TOOLS3 = "## Tools (part 3)\n"

CLAUDE_EXP07 = (
    "Exception for exp07 TODO1 (pilot stage 1 of the mentor's four-panel figure on Colab Pro+: times, sizes, GPU kinds "
    "and the implementation's tests on an A100 and an L4, decided 2026-12-22, "
    "`experiments/exp07_colab_abcd/todo/todo1.md` revision 5): the W&B group is `exp07-todo1`; one trial is one W&B "
    "run named by its run_id, "
    "`exp07-todo1-<role>_<polar>_mu<β x 1000, 4 digits>_b<batch tokens>_s<seed>_<gpu>[_<tag>]_a<attempt>` "
    "(`<role>`: gpucheck, timing, resume, mbfit, detprobe; `<polar>` and β name the line: `svd_mu0000` line 1, "
    "`ns5_mu0000` line 2, `ns5_mu0950` line 3; `<gpu>`: a100, l4; `<tag>`: u1, u2, r for resume and m64, m32, m16 "
    "for mbfit; `<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; "
    "the records that are not training runs are named `exp07-todo1-setup_<gpu>_a<attempt>`, "
    "`exp07-todo1-ns5gpu_a<attempt>`, `exp07-todo1-momtest_a<attempt>`, `exp07-todo1-esttime_p<8 or 32>_a<attempt>` "
    "and `exp07-todo1-drivecheck_<gpu>_a<attempt>`; `job_type` and the ledger role are the `<role>` (setup, ns5gpu, "
    "momtest, esttime and drivecheck for the records); the ledger has `experiment=exp07` and "
    "`method=muonh_l8_d384_<polar>_mu<β x 1000, 4 digits>`; a run's training folder is `/content/exp07_runs/<run_id>/` "
    "on the Colab disk and `<run_id>/` in the Drive folder `MyDrive/optim-cbs/exp07/todo1/`, and its ledger is "
    "`/content/exp07_supervisor/<run_id>/ledger.json` on the Colab disk and `<run_id>/supervisor/ledger.json` in that "
    "Drive folder; the check writes `check/todo1_<UTC time>.json` and `.md` there; `reserved_files.json` is in "
    "`MyDrive/optim-cbs/exp07/data/` and in `experiments/exp07_colab_abcd/data/`; the branch is "
    "`feat/exp07-colab-abcd`. The later stages fix their names in their own pre-registrations.")
RUN_ID_FORM = "<role>_<polar>_mu<β x 1000, 4 digits>_b<batch tokens>_s<seed>_<gpu>[_<tag>]_a<attempt>"
RESUME_TAGS = ("u1", "u2", "r")  # the paragraph's words; test 4 b checks them against todo1_items


def undo_part9_todo1(text):
    """todo1.md of c8410c7 (part 8c) from today's: part 9's results back to （まだない）, found exactly once."""
    assert text.count(RESULTS) == 1
    return text.replace(RESULTS, NOT_YET)


def undo_part9_readme(text):
    """The README of c8410c7 from today's: part 9's three places undone, each found exactly once."""
    for now, before in ((STATUS_NEW, STATUS_OLD), (TODO1_LINE_NEW, TODO1_LINE_OLD), (DATA, "")):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo1.md

def test_01_todo1_md_has_the_results_in_its_last_section_only():
    text = TODO1.read_text(encoding="utf-8")
    assert sha(text) == TODO1_SHA256
    # the results take everything from the line after 「## 結果」 to the end of the file
    assert text.count(RESULTS) == 1 and text.endswith("\n## 結果\n" + RESULTS) and text.count("\n## 結果\n") == 1
    assert "（まだない）" not in text
    lines = RESULTS.splitlines()
    assert len(lines) == 65 and len(text.splitlines()) == 291
    assert lines[0].startswith("- 判定（2026-12-24 00:18 EST）：") and lines[-1].endswith("測り終えるまで残す予定。")
    assert RESULTS.endswith("。\n") and not RESULTS.endswith("\n\n")
    for line in lines:
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # the formulas as written: no control character from a backslash escape, every command whole
    assert not [ch for ch in RESULTS if ord(ch) < 32 and ch != "\n"]
    assert set(re.findall(r"\\([A-Za-z]+)", RESULTS)) == RESULTS_COMMANDS
    for f in ("$\\mathfrak B$", "$\\langle C,P\\rangle$", "$\\lVert C\\rVert_{\\mathcal S_1}$", "$4.3\\times10^{-11}$",
              "$d_{\\mathrm{GPU}}\\le d_{\\mathrm{seed}}$", "$2\\delta_{\\max}=0.630$", "$UV^\\top$",
              "$\\tau_{\\mathrm{EWA}}$", "$W=0$"):
        assert RESULTS.count(f) == 1, f
    # undone: every byte is part 8c's file, whose last section was （まだない）
    before = undo_part9_todo1(text)
    assert sha(before) == TODO1_BEFORE_SHA256
    assert before.endswith("\n## 結果\n" + NOT_YET) and len(before.splitlines()) == 227


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_part_9_in_its_three_places_only():
    # the checks below are part 9's, on 1e4afdb's file
    text = undo_part10_readme(undo_part11_readme(undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(README.read_text(encoding="utf-8"))))))))))))
    assert sha(text) == README_SHA256
    for part in (STATUS_NEW, TODO1_LINE_NEW, DATA + TOOLS3):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == STATUS_NEW
    # (b) is today's line with one sentence added at its end
    assert TODO1_LINE_NEW == TODO1_LINE_OLD[:-1] + " Passed on 2026-12-24 (the results are in its last section).\n"
    assert RESERVED_SHA256 in DATA
    # undone: every byte is c8410c7's README
    before = undo_part9_readme(text)
    assert sha(before) == README_BEFORE_SHA256
    assert "## Data" not in before and before.count(STATUS_OLD) == 1 and before.count(TODO1_LINE_OLD) == 1


# ----------------------------------------------------------------------------- test 3: data/reserved_files.json

def test_03_reserved_files_json_is_drives_bytes():
    data = RESERVED.read_bytes()
    assert len(data) == RESERVED_BYTES and hashlib.sha256(data).hexdigest() == RESERVED_SHA256
    obj = json.loads(data.decode("utf-8"))
    assert list(obj) == ["train_files", "reserved"]
    assert obj["train_files"] == [f"fineweb_train_{k:06d}.bin" for k in range(1, 18)]
    assert [r["name"] for r in obj["reserved"]] == [f"fineweb_train_{k:06d}.bin" for k in (18, 19, 20)]
    for r in obj["reserved"]:
        assert list(r) == ["name", "sha256"] and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), r
    # the form todo1_run.reserved_text writes (the tools' json_text) and the names it takes from todo1_common
    assert C.json_text(obj).encode("utf-8") == data
    assert [r["name"] for r in obj["reserved"]] == TC.RESERVED
    assert obj["train_files"] == [n for n in TC.DATA_FILES if n.startswith("fineweb_train_") and n not in TC.RESERVED]
    # todo1.md's results name these bytes
    results = TODO1.read_text(encoding="utf-8").split("\n## 結果\n", 1)[1]
    assert results.count(RESERVED_SHA256) == 1


# ----------------------------------------------------------------------------- test 4: CLAUDE.md sec. 5

def test_04_claude_md_has_the_exp07_todo1_paragraph_after_exp04_todo5():
    lines = CLAUDE_MD.read_text(encoding="utf-8").splitlines()
    assert lines.count(CLAUDE_EXP07) == 1
    i = lines.index(CLAUDE_EXP07)
    todo5 = [k for k, line in enumerate(lines) if line.startswith("Exception for exp04 TODO5")]
    assert len(todo5) == 1
    assert lines.index("## 5. Naming") < todo5[0] < i < lines.index("## 6. Files and folders")
    assert lines[i - 1] == "" and lines[i + 1] == ""


def test_04_b_the_paragraphs_words_are_todo1_items():
    p = CLAUDE_EXP07
    assert f"the W&B group is `{I.GROUP}`;" in p
    assert f"`experiment={I.EXPERIMENT}`" in p
    assert f"`{I.PREFIX}{RUN_ID_FORM}`" in p
    assert f"(`<role>`: {', '.join(I.ROLES)};" in p
    records = p[p.index("the records that are not training runs are named"):p.index("; `job_type`")]
    assert re.findall(rf"`{re.escape(I.PREFIX)}([a-z0-9]+)_", records) == list(I.RECORD_ROLES)
    assert f"({', '.join(I.RECORD_ROLES[:-1])} and {I.RECORD_ROLES[-1]} for the records)" in p
    names = [f"{polar}_mu{I.mu4(mu)}" for polar, mu in I.LINES.values()]
    assert names == ["svd_mu0000", "ns5_mu0000", "ns5_mu0950"] and list(I.LINES) == [1, 2, 3]
    assert ", ".join(f"`{n}` line {k}" for n, k in zip(names, I.LINES)) + ";" in p
    assert f"`<gpu>`: {', '.join(I.GPU_KINDS)};" in p and I.GPU_KINDS == ("a100", "l4")
    mbfit = [f"m{n}" for n in I.MBFIT_SIZES]
    assert mbfit == ["m64", "m32", "m16"]
    assert tuple(u.rsplit("_", 1)[1] for u in I.item_units("resume1")) == RESUME_TAGS
    assert f"`<tag>`: {', '.join(RESUME_TAGS)} for resume and {', '.join(mbfit)} for mbfit;" in p
    head = "muonh_l8_d384_"
    assert f"`method={head}<polar>_mu<β x 1000, 4 digits>`" in p
    assert all(I.method(polar, mu) == f"{head}{polar}_mu{I.mu4(mu)}" for polar, mu in I.LINES.values())


def test_04_c_the_run_id_form_gives_every_unit_of_stage_1():
    """The form, filled with each unit's words, is todo1_items' run id: every unit of the eight items, attempt 1."""
    def from_form(role, line, batch, seed, gpu, tag, attempt):
        polar, mu = I.LINES[line]
        words = {"<role>": role, "<polar>": polar, "<β x 1000, 4 digits>": I.mu4(mu), "<batch tokens>": str(batch),
                 "<seed>": str(seed), "<gpu>": gpu, "[_<tag>]": f"_{tag}" if tag else "", "<attempt>": str(attempt)}
        out = I.PREFIX + RUN_ID_FORM
        for w, v in words.items():
            out = out.replace(w, v)
        return out

    B, b = I.B_BIG, I.B_SMALL
    units = ([("gpucheck", 3, B, s, "a100", None) for s in (1, 2)] + [("gpucheck", 3, B, 1, "l4", None)]
             + [("timing", k, B, 1, "a100", None) for k in (1, 2)]
             + [("timing", k, b, 1, "a100", None) for k in (1, 2, 3)]
             + [("timing", 1, B, 1, "l4", None), ("detprobe", 3, b, 1, "a100", None)]
             + [("resume", 3, b, 1, "a100", t) for t in RESUME_TAGS]
             + [("mbfit", 3, B, 1, "l4", f"m{n}") for n in I.MBFIT_SIZES])
    made = {from_form(*u, 1) for u in units}
    tools = {I.run_id(unit, 1) for item in I.ITEMS for unit in I.item_units(item)}
    assert len(made) == len(units) == 16 and made == tools  # resume1 and resume2 share their three units
    assert all(I.parse_run_id(rid) is not None and I.role_of(rid) in I.ROLES for rid in made)
