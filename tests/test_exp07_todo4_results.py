"""exp07 todo4's results (commit 37, the request of 2026-12-27): todo4.md's last section (production passed criteria 1
to 5 on 2026-12-27 09:24 EST; summary todo4_20261227T142443Z) and the README's todo4 line. Text only: no GPU, no
network, nothing run.

The request's texts are kept here once, as written: undo_todo4_results_todo4 gives back the todo4.md the user
approved and undo_todo4_results_readme commit 36's README, byte for byte. Test 1 of tests/test_exp07_todo4.py applies
undo_todo4_results_todo4 before its checks, and the README tests of parts 6, 7, 9, 10, 11b, 13b, 14b, 15b and 16, of
tests/test_exp07_stage2_results.py, tests/test_exp07_stage3_results.py, tests/test_exp07_todo4.py and
tests/test_exp07_todo5.py apply undo_todo4_results_readme first, before their other undos. This file imports no other
test file, so those imports cannot loop.
"""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TODO4 = EXP / "todo" / "todo4.md"
README = EXP / "README.md"
TODO4_SHA256 = "6c941a968e66a4b80ac71deff5923d5614fe12c5c59457b2df87d3a0408c3316"  # commit 37
TODO4_BYTES, TODO4_LINES = 87_053, 437
TODO4_BEFORE_SHA256 = "7325775f5296418e07410eef626e882a8e73f37654616d3f8ea2ca6f115f9db7"  # the bytes the user approved
TODO4_BEFORE_BYTES, TODO4_BEFORE_LINES = 72_939, 341
# the approved file up to and including 「## 結果\n」 (everything but its last line)
HEADING = "\n## 結果\n"
PRE_SHA256 = "b0c889ca3609fc56dba4aeb6daa9175f9102b23f8800f0473525c37213fa5983"
PRE_BYTES, PRE_LINES = 72_909, 340
# the text alone, its last \n included
RESULTS_SHA256 = "1e198b0d4fbc5e91ab457c0e4c4e38f1c39a076e0de9a144708845b4a489e9cf"
RESULTS_BYTES, RESULTS_LINES = 14_144, 97
README_SHA256 = "ac5971a1b8ea20725da13f85f6bd91fdd14027fa4a872211b254304c0523af80"  # commit 37
README_BYTES = 11_979
README_BEFORE_SHA256 = "fc597292cd12868453f75dfd86bd9fe1892d0f806082feb3b324f9fd6ea80f08"  # commit 36
README_BEFORE_BYTES = 11_932
README_LINES = 88  # before and after

# ----------------------------------------------------------------------------- the request's texts (sec. 2.1, 2.2, 3)

NOT_YET = "- （本番の後に書く）\n"  # todo4.md's last line as approved
RESULTS = r"""- 判定（2026-12-27 09:24 EST）：合格基準1〜5をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo4/check/todo4_20261227T142443Z.json`と`.md`（JSONは130,460 bytes、SHA-256 `f0ef97fb3cd76d8083c579bf803a95778215f598382fd98f281fa4a4037bebcf`。まとめを作ったコードはcommit 36 `35e6d95`）。下の値は、断りがなければ、このファイルの値である。セッションごとの出力は、プロジェクトの`claude/exp07_prod_log_2026-12-26.md`にある。
- 1回目のまとめ（`todo4_20261227T071856Z.json`、130,068 bytes、SHA-256 `67a31dbaa0cd44453de9263ab4e8fbf07b885371d3a0881b1c1dc67fa24ff856`、commit 32）は、基準1〜4を満たし、基準5を満たさなかった（`all_passed: false`）。欠けたのは、setupの記録`exp07-todo4-setup_a100_a2`がW&Bに無いことだけだった。a2は、セッション2の初めに`setup`をCtrl+C（`KeyboardInterrupt`）で止めた試行で、記録が`running`のまま残り、W&Bの道具は`running`の記録を上げない。学習とデータの準備は行っていない（同じランタイムで直後のsetup `a3`が`complete`）。部分16（commit 36）で足した`todo4_run.py close-setup`で、別のVM（CPUのランタイム）からa2を`interrupted`で閉じ（閉じた理由は記録の`closed`の欄）、W&Bに上げ、まとめを作り直した。2つのまとめのJSONの違いは、`made_at`、`commit`、`sessions`、`units.used`、`lost_outside_sessions`、`wandb`のa2、`criteria`の4の`units_used`と5、`all_passed`だけで、組・判定・run・Drive・ゴミ箱・手元の保存点・drivecheckは同じ。経緯は変更の記録の行33（取り消し）と行34。
- 本番を始める条件：1〜6を、最初の`start`の前に確かめた（条件3の費用の表のSHA-256 `ed340d73b9471330f4803fa489014da7bc1e0870f02a064f741675621ed16226`、条件6のゴミ箱の32件の削除と、最初の`setup`の`storageQuota.usage` 41,968,657,886 bytes）。
- 経過：A100のセッション3つ（2026-12-26 01:58 〜 2026-12-27 00:27 EST）で、13組を順番どおりに走らせた。どの組のprocessもcommit 32 `fe5cde5`。drivecheck、W&B、まとめはCPUのランタイムで行った（セッション2つ。2つ目はcommit 36）。
  - セッション1（`20261226T065916Z`、A100-SXM4-40GB）：組1〜3。08:20 EST頃にブラウザとランタイムのつながりが切れ、「Reconnect」は「Too many sessions」で拒まれた。VMは動き続け、組3はDriveの`plan.jsonl`で`done`、`process_end`（exit code 0、`trained`）、13:56:45 UTC。ユーザーがColabの「Manage sessions」でセッションを終え、次のランタイムから`session end --from-other-runtime`で閉じた（接続の時間は記録されない）。組3の終わりから終了までの約6分は、組3の実績に入る。
  - セッション2（`20261226T142400Z`、A100-SXM4-80GB、Colabの表示で約13.1/時間）：組4。A100の型はどれも同じ種類として扱う（`todo1.md`の68行目）。組4の実績は見込みの約1.4倍になり、ユーザーの決定で、組5の前にHigh-RAMを切った設定でつなぎ直した（この1回の観察では、High-RAMを切ると40GBの型になった）。
  - セッション3（`20261226T163614Z`、A100-SXM4-40GB）：組5〜13。
- 終わり方：13組すべて`done`（`the LR points, seed 2 and after_selection have finished`）、印なし、`unreached`なし、groupのprocessはすべて`trained`・exit code 0。runは86本すべて`complete`、試行は1回、再開なし、再開を拒まれたrunなし、通常のモード（決定的なモードのrunなし）。止める条件に当たった組はない。確認（ack）はない。

### ユニット（合格基準4）
| セッション | ランタイム | 時刻（EST） | 読み | ユニット | 項目 |
|---|---|---|---|---|---|
| `20261226T065916Z` | A100-SXM4-40GB | 12-26 01:58〜09:0x | 749.04 → 681.88 | 67.16 | 組1〜3 |
| `20261226T142400Z` | A100-SXM4-80GB | 12-26 09:24〜11:2x | 680.01 → 652.74 | 27.27 | 組4 |
| `20261226T163614Z` | A100-SXM4-40GB | 12-26 11:36〜12-27 00:27 | 652.74 → 529.67 | 123.07 | 組5〜13 |
| `20261227T054926Z` | CPU | 12-27 00:49〜02:21 | 528.88 → 528.76 | 0.12 | drivecheck、W&B、1回目のまとめ |
| `20261227T141702Z` | CPU | 12-27 09:17〜09:25 | 528.75 → 528.74 | 0.01 | `close-setup`、W&B、2回目のまとめ |

- 表の行はセッション、列はランタイム、時刻、ユニットの読み（始め → 終わり）、ユニット、行った項目。
- 本番の累計は217.63（上限340）。まとめの217.62は、2つ目のCPUのセッションを閉じる前の値。最後の`start`（l1_b131072、process `20261227T043045Z`）の見込みは11.035、その`start`の後の実績は8.77（差 −2.265）。セッションの外で減った分は2.67（数えない）。
- 組ごとの実績（各`start`の読みの差。組の終わりから次の読みまでの空きを含む）：

| 組 | 最初の`start`での見込み（数えた値） | 実績 |
|---|---|---|
| l3_b524288 | 26.528 | 24.77 |
| l3_b65536 | 22.849 | 23.20 |
| l3_b262144 | 19.375 | 19.19 |
| l3_b131072（80GBの型） | 18.502 | 26.18 |
| l3_b1048576 | 33.346 | 30.38 |
| l2_b524288 | 14.647 | 12.77 |
| l2_b65536 | 11.170 | 9.59 |
| l2_b262144 | 12.205 | 11.98 |
| l2_b131072 | 9.625 | 10.40 |
| l1_b524288 | 15.733 | 13.59 |
| l1_b65536 | 13.736 | 11.98 |
| l1_b262144 | 13.164 | 12.81 |
| l1_b131072 | 11.035 | 8.77 |

- 表の行は組（`l<線>_b<バッチ>`）、列は最初の`start`で道具が数えた見込み（その時点の比を掛けた値。小数第3位で丸めた）と実績。
- 組の時間（`start`から組のprocessの終わりまで）：l3_b524288 約2時間31分、l3_b65536 約2時間19分、l3_b262144 約1時間56分、l3_b131072 約1時間53分、l3_b1048576 約3時間9分、l2_b524288 約1時間12分、l2_b65536 約1時間、l2_b262144 約1時間12分、l2_b131072 約1時間2分、l1_b524288 約1時間13分、l1_b65536 約1時間10分、l1_b262144 約1時間17分、l1_b131072 約54分。

### 組の結果
| 組 | 選んだ点 | LR_ref | 版 | $S$（seed 1） | $S_2$ | seed 2の共通の長さ（step） |
|---|---|---|---|---|---|---|
| l3_b524288 | 5 | 0.021798166417999875 | `ewa0.95:restore` | 400.2758178367582 | 409.7842518912452 | 923 |
| l3_b65536 | 5 | 0.021798166417999875 | `ewa0.995:restore` | 1844.0906584133986 | 1879.2134699328635 | 7384 |
| l3_b262144 | 5 | 0.021798166417999875 | `ewa0.98:restore` | 580.528794170189 | 597.6417226321394 | 1846 |
| l3_b131072 | 5 | 0.021798166417999875 | `ewa0.99:restore` | 1001.7033964457922 | 1026.8383990604013 | 3692 |
| l3_b1048576 | 4 | 0.015413631291600586 | `ewa0.95:restore` | 297.55107543450237 | 305.6763958073152 | 462 |
| l2_b524288 | 4 | 0.03481311159150378 | `ewa0.98:restore` | 725.1652763156089 | 737.959444761232 | - |
| l2_b65536 | 6 | 0.06962622318300755 | `ewa0.995:restore` | 2424.8299836644155 | 2521.5179965895104 | - |
| l2_b262144 | 5 | 0.04923317456111265 | `ewa0.99:restore` | 987.2739492802115 | 1007.7418415854121 | 1846 |
| l2_b131072 | 6 | 0.06962622318300755 | `ewa0.99:restore` | 1497.0044272420082 | 1477.408421502047 | - |
| l1_b524288 | 4 | 0.03967349287167025 | `ewa0.98:restore` | 724.5537711006257 | 715.1869437396069 | - |
| l1_b65536 | 6 | 0.0793469857433405 | `ewa0.995:restore` | 2393.3086624338007 | 2445.636451421238 | - |
| l1_b262144 | 5 | 0.056106791685828376 | `ewa0.99:restore` | 979.487401617403 | 994.6506803001291 | 1846 |
| l1_b131072 | 5 | 0.056106791685828376 | `ewa0.99:restore` | 1461.7510437576348 | 1497.1070952246562 | - |

- 表の行は組、列は止め方（線3は8点全部）で選んだ点、その点の学習率（LR_ref。runの学習率は$\sqrt{\kappa}$を掛けた値）、$S$を与えた版、選んだ点のseed 1の$S$、同じ点・同じ版のseed 2の$S_2$、seed 2を共通のtoken数（$T_c=483{,}917{,}824$）まで走らせた組の、そのstep（$\lceil T_c/B\rceil$）。共通の長さのseed 2は、どれもそのstepまでに目標を下回り（`reached`、`crossed_by_common_step`）、規則Xで延ばしたrunはない。
- 線3は8点全部を走らせた（`point_rule: all`）。線1・線2は止め方（`adaptive`）で走らせた点だけ。
- 補助のrun（線3の524,288、65,536、1,048,576。seed 2、×0.5と×2）は6本とも`complete`。$S$は、524,288が429.6256061274107（×0.5）と427.4923887027287（×2）、65,536が2063.755416937112と1839.9318129018989、1,048,576が319.5480096144462と318.3393111644887。

### 判定（合格基準2）
- 7つの判定（first_check、aux_rule、stopping_check、rule13_l3、rule13_l2、rule13_l1、aux_rule_l3_b1048576）は、どれも期限の後に1回だけ書かれ、まとめで計算し直した値と同じ。
- 最初の確かめ：$S_{\min}=400.2758178367582$（l3_b524288の点5）、段3の$S_{\mathrm{ref}}=405.0979367516745$、比0.9880964120588146455377065430（幅0.85〜1.15の中）。
- 補助の5%の規則（aux_rule）：働かない（`worked: false`、factor 0.95）。4本の比（$S/S_2$）は、524,288の×0.5が1.048419025730230603052764661、×2が1.043213317080284372803088858、65,536の×0.5が1.098201694462546300320146566、×2が0.9790967563507471183583746523。比べられない・決まらない比はない。
- aux_rule_l3_b1048576：働かない。比は×0.5が1.045380062044028575169870942、×2が1.041425885448988473590094455。
- 止め方の確かめ（stopping_check）：`matches: true`（factor 1.03）。線3の4バッチ（524,288、65,536、262,144、131,072）で、止め方の点[4, 5, 6]から点5を選び、8点全部の最小（点5）と同じ（比1）。線1・線2は止め方のまま（`point_rule: adaptive`）。
- 規則13：
  - 線3：1,048,576を足した（$\bar S(524{,}288)/\bar S(262{,}144)=0.6875827485667420459947987185<1/\sqrt2$）。32,768は足さない（$\bar S(131{,}072)/\bar S(65{,}536)=0.5448054348366233143638487767$）。
  - 線2：足さない（上の側0.7334006044491812570097611932、下の側0.6014370035197944656818859897）。
  - 線1：足さない（上の側0.7293069968709354985249783148、下の側0.6114596943237969834022456018）。

### Drive・ゴミ箱・手元の保存点・記録（合格基準4・5）
- Driveの`storageQuota.usage`は、最初の`setup`で41,968,657,886 bytes、最後の`start`で177,980,326,100 bytes。組の中のDriveの見積もりは86件で、最大は181,617,130,122 bytes。どれも$350\times10^9$ bytes未満。
- ゴミ箱の読み（止める条件6、1回）：`trash_20261226T120024Z.json`で0件（l3_b65536のseed 2の`resume/`。`usageInDriveTrash`の差0）。
- 手元の保存点は、写しが`ok`のものだけを10回の`start`で消した（記録`deleted_*.json`）。Driveの保存点と`resume/`は消していない。
- 時間で書いた状態（30分の規則）：l3_b65536のseed 2で1回書いた。ほかのrunは0回。置き場を短い中身にする処理の失敗はない。写しの`ok`でない行はない。
- drivecheck（CPUのランタイム、記録`exp07-todo4-drivecheck_cpu_a1`）：86本・1,209ファイルがすべて一致（不一致0、欠け0、確かめられないrun 0）。
- W&B：学習のrun 86本と、学習でない記録5件（setupの`a1`〜`a4`、drivecheckの`a1`）を上げた（group `exp07-todo4`、project `soap-cbs`）。`a2`は`interrupted`。

### この結果から言えること・言えないこと
- 言える：本番の条件（この小さいモデル、目標$L^*$、学習率一定、通常のモード、A100）で、3本の線の各バッチの組で、前もって決めた規則で選んだ点とその$S$・$S_2$。前もって決めた判定の結果（最初の確かめ、補助の5%の規則、止め方の確かめ、規則13）。どの組も、どの学習率でも届かない（`unreached`）ことはなかった。
- 言えない：
  1. 学習全体のCBS（$B_{\mathrm{crit}}$）と、3本の線の比べ。当てはめと区間は、todo5の図Aの解析で、前もって決めた規則で出す。この節の$S$の並びから線の優劣を読まない。
  2. l2_b131072とl1_b524288では$S_2$が$S$より小さい。2つのseedの差で、この節からは原因を言えない（$d$は図Aの解析で扱う）。
  3. 組4（l3_b131072）はA100-SXM4-80GBで走った。費用は高かったが、学習の値が40GBの型と同じになるかは確かめていない（通常のモードでは、同じ型でもbitは一致しない。todo4の「言えないこと」の3）。
  4. 組の道具を通した再開は、本番では一度も起きなかった（30分の規則の書き込みは1回起きた）。GPUでの再開の経路は、本番でも確かめられていない（todo4の「言えないこと」の4）。
  5. EWAの上端の印（行10の(b)）と、todo4の「言えないこと」の1・2・5〜8は、この節では変わらない。

### 残っていること
- todo5（図Bの推定と、図A・図Bの解析）：まとめが合格したので、始める条件を満たした。実行のチャット⑧が、commit 35のnotebookで行う。
- 図C・図Dの事前登録（費用の上限は本番の上限の外で、それぞれ決める）。
- 段1の終わったrunの再開用の状態（6本）の扱い（「後で決めること」）。
- `tests/test_figc_figures_v2.py`の既知の3件（変更の記録の行21）。図Cの道具が`scripts/track3_figc_*`を使うなら、そのrunの前に直す。
- todo5の道具の`setup`も、Ctrl+Cで止めると記録が`running`のまま残る（変更の記録の行31のK2）。起きたら、todo4と同じく別のVMから閉じる道具が要る。
- CPUのランタイムで`wandb==0.30.0`を入れたとき、`google-adk`とopentelemetryの版の食い違いを、pipが`ERROR`の行で知らせた（段3と同じ）。W&Bへの記録はすべて通った。
"""

# sec. 2.2: the todo4 line's end, each with its one leading space
NOT_STARTED = " Not started.\n"
PASSED = " Passed on 2026-12-27 (the results are in its last section).\n"
TODO4_LINE_OLD = ("- todo4: production (all groups of Figure A, the analysis checkpoints that Figure B uses, the auxiliary "
                  "AdamW check and rule 13's added batches): [todo/todo4.md](todo/todo4.md) (approved 2026-12-25, v4)."
                  + NOT_STARTED)
TODO4_LINE_NEW = TODO4_LINE_OLD[:-len(NOT_STARTED)] + PASSED


def undo_todo4_results_todo4(text):
    """The approved todo4.md from today's: the results back to the line （本番の後に書く）, found exactly once."""
    assert text.count(RESULTS) == 1
    return text.replace(RESULTS, NOT_YET)


def undo_todo4_results_readme(text):
    """Commit 36's README from today's: the todo4 line's end put back to Not started, found exactly once."""
    assert text.count(TODO4_LINE_NEW) == 1
    return text.replace(TODO4_LINE_NEW, TODO4_LINE_OLD)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo4.md

def test_01_todo4_md_has_the_results_in_its_last_section_only():
    data = TODO4.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_SHA256
    assert len(data) == TODO4_BYTES and data.count(b"\n") == TODO4_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file, which ends with one \n
    assert sha(RESULTS) == RESULTS_SHA256
    assert len(RESULTS.encode("utf-8")) == RESULTS_BYTES and RESULTS.count("\n") == RESULTS_LINES
    assert text.count(RESULTS) == 1 and text.endswith(HEADING + RESULTS) and text.count(HEADING) == 1
    assert "（本番の後に書く）" not in text
    lines = RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-27 09:24 EST）：") and lines[-1].endswith("W&Bへの記録はすべて通った。")
    assert RESULTS.endswith("。\n") and not RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （本番の後に書く）
    before = undo_todo4_results_todo4(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO4_BEFORE_SHA256
    assert len(data0) == TODO4_BEFORE_BYTES and data0.count(b"\n") == TODO4_BEFORE_LINES
    assert before.endswith(HEADING + NOT_YET)
    with pytest.raises(AssertionError):
        undo_todo4_results_todo4(before)


# ----------------------------------------------------------------------------- test 2: the approved part (sec. 2.3)

def test_02_todo4_md_up_to_the_results_heading_is_the_approved_bytes():
    data = TODO4.read_bytes()
    head = HEADING.encode("utf-8")
    assert data.count(head) == 1
    cut = data.index(head) + len(head)
    part = data[:cut]
    # the same part of the approved file: its SHA-256, and the approved file is this part and its one last line
    assert hashlib.sha256(part).hexdigest() == PRE_SHA256
    assert len(part) == PRE_BYTES and part.count(b"\n") == PRE_LINES
    assert hashlib.sha256(part + NOT_YET.encode("utf-8")).hexdigest() == TODO4_BEFORE_SHA256
    # and after it, only the results
    assert data[cut:] == RESULTS.encode("utf-8")


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_the_todo4_line_passed_and_undoes_to_commit_36():
    data = README.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256
    assert len(data) == README_BYTES and len(text.splitlines()) == README_LINES
    assert text.count(TODO4_LINE_NEW) == 1 and TODO4_LINE_OLD not in text
    lines = text.splitlines(keepends=True)
    i = lines.index(TODO4_LINE_NEW)
    assert lines[i - 1].startswith("- todo3: ") and lines[i + 1].startswith("- todo5: ")
    # the same form as the todo1 to todo3 lines
    for line in lines[i - 3:i]:
        assert line.endswith(" (the results are in its last section).\n") and " Passed on 2026-12-2" in line
    assert "\u2014" not in text  # no em dash
    # undone: every byte is commit 36's README, and the todo4 line is the only line that differs
    before = undo_todo4_results_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == README_BEFORE_SHA256
    assert len(data0) == README_BEFORE_BYTES and len(before.splitlines()) == README_LINES
    changed = [(a, b) for a, b in zip(lines, before.splitlines(keepends=True)) if a != b]
    assert changed == [(TODO4_LINE_NEW, TODO4_LINE_OLD)]
    with pytest.raises(AssertionError):
        undo_todo4_results_readme(before)
