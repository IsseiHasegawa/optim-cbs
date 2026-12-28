"""exp07's document tests (part 17, commit 38; change log row 37): the tests that check the bytes, SHA-256, lines or
words of README.md, todo/*.md and notebooks/*.ipynb, moved here unchanged from the files that the sections below name,
so that a change to a document runs this one fast file and not the heavy files the tests were in. No torch, no
training, no GPU, no network: the tools loaded here (todo2_run.py to todo5_run.py for their command lines, exp07_common.py,
todo1_common.py, todo4_rules.py and todo4_items.py) import the standard library only.

What the tests check is as it was, to the letter. A module-level name that several of the files had carries its file's
name in front (tests/test_exp07_part10.py's README_SHA256 is PART10_README_SHA256 here), and the names that were the
same in all of them (REPO, EXP, README, TODO1, TODO2, TODO4, TOOL, _load, sha) are here once. The comments and docstrings
moved with the tests still name the files of their time: "tests/test_exp07_part16.py's undo_part16_readme" is now the
function of that name in this file.

The undo chain: each undo_* function takes one commit's change out of a document's text, so each older test checks the
bytes of its own commit. A later change to the README, a todo or a notebook adds its own texts, undo function and test
at the end of this file, and every chain below on that document applies the new undo first (innermost).
"""
import ast
import hashlib
import importlib.util
import json
import re
import shlex
import subprocess
import sys
import types
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
README = EXP / "README.md"
TODO1 = EXP / "todo" / "todo1.md"
TODO2 = EXP / "todo" / "todo2.md"
TODO4 = EXP / "todo" / "todo4.md"
TOOL = "/content/optim-cbs/experiments/exp07_colab_abcd/"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================ from tests/test_exp07_part4b.py (part 4b: notebook todo1, section A4)

# ----------------------------------------------------------------------------- test 16: the notebook

def test_16_the_notebook_has_a4_in_order_and_a3_without_test_1():
    path = EXP / "notebooks" / "todo1_colab.ipynb"
    nb = json.loads(path.read_text())
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == path.read_text()
    src = ["".join(c["source"]) for c in nb["cells"]]
    kinds = [c["cell_type"] for c in nb["cells"]]
    a3 = src.index("## A3. 時間のrun（65,536）、detprobe、中断と再開")
    head = "## A4. 推定のテストと時間（momtest、テスト1の実際の入力、esttime）"
    a4 = next(i for i, s in enumerate(src) if s.startswith(head))
    a5 = next(i for i, s in enumerate(src) if s.startswith("## A5."))
    assert a3 < a4 < a5 and not any("部分4で足す" in s for s in src)
    run = "!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo1_run.py"
    want = [f'UNITS_NOW = ""\n{run} momtest --units-now {{UNITS_NOW}}', f"{run} ns5gpu --part real",
            f'UNITS_NOW = ""\n{run} esttime --probe 8 --units-now {{UNITS_NOW}}',
            f'UNITS_NOW = ""\n{run} esttime --probe 32 --units-now {{UNITS_NOW}}']
    code = [i for i in range(a4, a5) if kinds[i] == "code"]
    assert [src[i] for i in code] == want
    heads = ["### A4-1. テスト2（`momtest`）", "### A4-2. テスト1のうち実際の入力（`ns5gpu --part real`）",
             "### A4-3. 推定1回の時間（`esttime --probe 8`：測ること7）",
             "### A4-4. 推定1回の時間（`esttime --probe 32`：測ること7）"]
    for i, h in zip(code, heads):
        assert kinds[i - 1] == "markdown" and src[i - 1].startswith(h) and "正常なら" in src[i - 1]
    for i in code[2:]:
        assert "推定の値は表示も記録もしない（`todo1.md`）" in src[i - 1]
    # nothing of test 1's real input left in A3
    assert not any("ns5gpu" in s or "テスト1" in s for s in src[a3:a4])
    assert sum(s == f"{run} ns5gpu --part real" for s in src) == 1


# ============================================================ from tests/test_exp07_part5.py (part 5: notebook todo1 (revision 3))

PART5_NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
PART5_NOTEBOOK_BEFORE_SHA256 = "911c7c69b224f6912928cd871380bf3a2265638e5c7fa12b0f2a632f8d35a0da"  # f8e7df6 (part 4b)


# ----------------------------------------------------------------------------- test 10: the notebook

CHECK_CELL = ["!python -u /content/optim-cbs/experiments/exp07_colab_abcd/exp07_todo1_check.py"]
# The answer of 2026-12-23 to the question on 測ること 6 and the notebook's order, (a) to (d), word for word
L4_FIRST_ADDED = (
    "そのときは、最初のL4のセッションのL1-4（drivecheck）を飛ばす（A100のrunがまだないので passed False になる）。"
    "A100のセッションの後に、L4のランタイムでもう1つのセッションを開き（0とL1-1）、L1-4、L3-2、L3-3、L3-3b、L3-4の順に"
    "実行して、L3-3bのまとめを段1の判定にする。まとめのテスト5はL4の drivecheck の記録だけを読む"
    "（exp07_todo1_check.test5）ので、このVMはL4のランタイムにする。")
L31_ADDED = ("この時点ではL4のセッションが開いていて、W&Bへの記録の前なので、合格基準1（測ること6）と合格基準6は満たさないと"
             "出る。段1の判定はL3-3bのまとめで行う。")
L33B_SOURCE = ["### L3-3b. まとめ（W&Bへの記録とセッションを閉じた後）\n",
               "A5-1と同じ道具を、W&Bへの記録とセッションを閉じた後にもう一度走らせる。段1が終わっていれば、このまとめが段1の"
               "判定（合格基準1〜6）になる。正常なら Markdown のまとめと `written: ...` が出る。"]
L34_BEFORE, L34_AFTER = "まとめ（`todo1_<時刻>.md`）", "L3-3bのまとめ（`todo1_<時刻>.md`のうち、時刻が最も新しいもの）"


def part5_heading(nb, head):
    return next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and any(
        line.startswith(head) for line in c["source"]))


# Part 6 (todo1.md revision 4): 0-2b's two cells added, cell 0's (改定4) and 別のVMで行う, A1-4's sentence on the
# account's permission; tests/test_exp07_part6.py test 3 checks them and that nothing else changed since 4153e31
PART6_CHANGES = ((None, "（改定4）", "（改定3）"), (None, "別のVMで行う）", "別のVMでもう一度行う）"),
                 ("### A1-4. ", "許可は0-2bで済ませてある。`WARNING ... httplib2 ...` の行が出ても正常。",
                  "初めてのときは Google のアカウントの許可を求める画面が出る。"))
# Part 7 (todo1.md revision 5): cell 0's (改定5); tests/test_exp07_part7.py test 7 checks that nothing else changed
# since c8eead7
PART7_CHANGES = ((None, "（改定5）", "（改定4）"),)


def undo_part7(nb):
    """The notebook of c8eead7 (part 6) from today's: part 7's change undone, found exactly once."""
    for head, now, before in PART7_CHANGES:
        src = nb["cells"][0 if head is None else part5_heading(nb, head)]["source"]
        hits = [i for i, line in enumerate(src) if now in line]
        assert len(hits) == 1 and src[hits[0]].count(now) == 1, now
        src[hits[0]] = src[hits[0]].replace(now, before)


def undo_part6(nb):
    """The notebook of 4153e31 (part 5) from today's: part 6's changes undone, each found exactly once."""
    k = part5_heading(nb, "### 0-2b. ")
    assert nb["cells"][k + 1]["source"][1] == "auth.authenticate_user()\n"
    del nb["cells"][k:k + 2]
    for head, now, before in PART6_CHANGES:
        src = nb["cells"][0 if head is None else part5_heading(nb, head)]["source"]
        hits = [i for i, line in enumerate(src) if now in line]
        assert len(hits) == 1 and src[hits[0]].count(now) == 1, now
        src[hits[0]] = src[hits[0]].replace(now, before)


def test_10_the_notebook_changed_only_in_revision_3_and_the_summary_after_the_l4_session():
    text = PART5_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    undo_part7(nb)  # part 7's change first (c8eead7's notebook), then part 6's
    undo_part6(nb)  # the checks below are part 5's, on its notebook (4153e31)
    cells = nb["cells"]
    first = "".join(cells[0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定3）。") == 1
    assert sum("".join(c["source"]).count("（改定2）") for c in cells) == 0
    assert first.count("別のVMでもう一度行う）。" + L4_FIRST_ADDED + "\n") == 1
    # L3-3b between L3-3 and L3-4, its code the same line as A5-1's and L3-1's
    a51, l31, l33, l33b, l34 = (part5_heading(nb, h) for h in ("### A5-1. ", "### L3-1. ", "### L3-3. ", "### L3-3b. ",
                                                         "### L3-4. "))
    assert (l33b, l34) == (l33 + 2, l33 + 4) and "session end" in "".join(cells[l33 + 1]["source"])
    assert cells[l33b] == dict(cell_type="markdown", metadata={}, source=L33B_SOURCE)
    assert cells[l33b + 1] == dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CHECK_CELL)
    assert cells[a51 + 1]["source"] == cells[l31 + 1]["source"] == CHECK_CELL
    assert cells[l31]["source"][-1].endswith("が出る。" + L31_ADDED)
    assert cells[l34]["source"][-1].count(L34_AFTER) == 1
    # with those changes undone, every byte is the notebook of part 4b: no other cell changed or moved
    del cells[l33b:l33b + 2]
    src = cells[0]["source"]
    k = next(i for i, line in enumerate(src) if L4_FIRST_ADDED in line)
    src[k] = src[k].replace(L4_FIRST_ADDED, "")
    k = next(i for i, line in enumerate(src) if "（改定3）" in line)
    src[k] = src[k].replace("（改定3）", "（改定2）")
    cells[l31]["source"][-1] = cells[l31]["source"][-1].replace(L31_ADDED, "")
    cells[l33b]["source"][-1] = cells[l33b]["source"][-1].replace(L34_AFTER, L34_BEFORE)  # L3-4, two cells up now
    before = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == PART5_NOTEBOOK_BEFORE_SHA256


# ============================================================ from tests/test_exp07_part6.py (part 6: notebook todo1 (0-2b), todo1.md revision 4)

PART6_NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
PART6_NOTEBOOK_BEFORE_SHA256 = "aa88b583a4a06d768b7e45e938be52a2b7f68a349b20f9235b8865344d39135f"  # 4153e31 (part 5)
PART6_TODO1_BEFORE_SHA256 = "d8bbbaee75ac255dc5e3945de1ffc2489f05fc14a9daa8118e9f642f615b58bf"  # revision 3


# ----------------------------------------------------------------------------- test 3: the notebook

MD_02B = ["### 0-2b. Drive APIの認証（測ること9）\n",
          "`drive --when`（A1-4・A2-2・L1-3）が子processからDrive APIを読めるように、Googleのアカウントの許可をカーネルで"
          "先に済ませる（子processの中では許可を求められない。todo1.md 改定4）。許可の画面が出たら、0-2と同じアカウントを"
          "選ぶ。正常なら `auth ok` と出る。"]
CODE_02B = 'from google.colab import auth\nauth.authenticate_user()\nprint("auth ok")'
A14_BEFORE = "初めてのときは Google のアカウントの許可を求める画面が出る。"
A14_AFTER = "許可は0-2bで済ませてある。`WARNING ... httplib2 ...` の行が出ても正常。"


def part6_heading(cells, head):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and c["source"][0].startswith(head)]
    assert len(hits) == 1, head
    return hits[0]


def test_03_the_notebook_adds_0_2b_and_changes_cell_0_and_a1_4_only():
    text = PART6_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    undo_part7(nb)  # the checks below are part 6's, on its notebook (c8eead7)
    cells = nb["cells"]
    k02, k02b, k03 = part6_heading(cells, "### 0-2. "), part6_heading(cells, "### 0-2b. "), part6_heading(cells, "### 0-3. ")
    assert "".join(cells[k02 + 1]["source"]) == 'from google.colab import drive\ndrive.mount("/content/drive")'
    assert (k02b, k03) == (k02 + 2, k02 + 4)
    assert cells[k02b] == dict(cell_type="markdown", metadata={}, source=MD_02B)
    assert cells[k02b + 1] == dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                                   source=CODE_02B.splitlines(keepends=True))
    assert "".join(cells[k02b + 1]["source"]) == CODE_02B
    first = "".join(cells[0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定4）。") == 1
    assert "（改定3）" not in first and "もう一度" not in first
    assert first.count("（そのときテスト5の `drivecheck` は、A100のセッションの後に、別のVMで行う）。") == 1
    a14 = part6_heading(cells, "### A1-4. ")
    src14 = "".join(cells[a14]["source"])
    assert src14.count(A14_AFTER) == 1 and A14_BEFORE not in src14
    assert sum("authenticate_user" in "".join(c["source"]) for c in cells) == 1  # only 0-2b's cell calls it
    # with those changes undone, every byte is the notebook of 4153e31: no other cell changed or moved
    del cells[k02b:k02b + 2]
    for k, old, new in ((0, "（改定4）", "（改定3）"), (0, "別のVMで行う", "別のVMでもう一度行う"),
                        (a14 - 2, A14_AFTER, A14_BEFORE)):
        src = cells[k]["source"]
        hits = [i for i, line in enumerate(src) if old in line]
        assert len(hits) == 1 and src[hits[0]].count(old) == 1, (k, old)
        src[hits[0]] = src[hits[0]].replace(old, new)
    before = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == PART6_NOTEBOOK_BEFORE_SHA256


# ----------------------------------------------------------------------------- test 4: todo1.md

PART6_A_OLD = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）**。runの前にcommitする（CLAUDE.md 4.1）。\n")
PART6_A_NEW = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）**。runの前にcommitする"
         "（CLAUDE.md 4.1）。\n")
PART6_B_NEW = (
    "- 改定4（2026-12-23、段1の試行1の後。runは1本も走らせていない）【承認済み（ユーザー、2026-12-23 10:26 EST）】：\n"
    "  (1) 段1の試行1の経過：2026-12-23 09:59〜10:16 EST、Colab Pro+のA100-SXM4-40GB。準備、`setup`（テスト4は通った）"
    "の後、テスト1の乱数の行列の部分で、線1のSVDのpolarが基準を越えた（3つの行列とも、$P$の特異値と1の差の最大が$8.2$〜"
    "$8.9\\times10^{-5}$、$\\langle C,P\\rangle$と$\\lVert C\\rVert_{\\mathcal S_1}$の相対差が$5.2$〜$5.9\\times10^{-5}$。"
    "基準は$10^{-5}$）。NS5とcompileした経路のNS5は通った（最大$3.5\\times10^{-7}$）。行列積の精度は`highest`、TF32は"
    "offだった。測ること9の道具（`drive --when`）は、Colabの認証（`auth.authenticate_user()`）を子processの中で呼ぶ誤り"
    "で落ちた。止める規則のとおり止め、セッションを閉じた（使ったユニット2.02）。runは1本も走らせていない。試行1の記録"
    "（セッション、`setup`、`ns5gpu`の記録）はDriveに残し、使ったユニットは段1の上限（30）に数える。\n"
    "  (2) 線1の厳密なpolar（図A v3の1節「SVDの$UV^\\top$」）を、float64のthin SVDで計算し、$UV^\\top$をfloat32に戻して"
    "使う（試行1まではfloat32のthin SVD）。テスト1の(b)の基準（$10^{-5}$）は変えない。理由：A100のfloat32のSVD（既定。"
    "同じ値が出たことから、cuSOLVERのgesvdjが使われたと推測）は基準を越えた。試行1のセッションの中で、記録を変えない別の"
    "processで、同じ乱数の行列を測った：float64は$1.8$〜$3.6\\times10^{-8}$（1行列あたり約31 ms）、float32のgesvdは"
    "$4.0$〜$6.2\\times10^{-6}$（34〜45 ms）、float32のgesvdaは$1.3$〜$2.6\\times10^{-7}$（約5 ms）、float32の既定は"
    "$8.2$〜$8.9\\times10^{-5}$（19〜24 ms）。float64は精度が行列の条件に左右されにくく、時間は既定の約1.6倍【推測：1 "
    "stepの48行列で約1.5秒】。gesvdは余裕が約2倍しかなく、gesvdaは近似の手法を「厳密なpolar」の線に使う根拠が足りない"
    "ので採らない。決めたのはユーザー（2026-12-23）。限界：基準を越えた結果を見た後に、計算のしかたを変えた。基準は変えて"
    "いない。線1の1 stepの時間は、段1の時間のrunで測る。\n"
    "  (3) 測ること9の道具の直し：Colabの認証をnotebookのカーネルで先に行い（0の準備に足すセル）、道具の子processはその"
    "認証でDrive APIを読む。2026-12-23に、CPUのランタイムで、カーネルで認証した後に子processからDrive APIの`about.get`と"
    "`files.list`が読めることを確かめた。事前登録の中身（測ること9）は変えないコードの直しだが、試行1で止まった理由なので"
    "記録する。\n"
    "  (4) やり直し：直しを確かめた後、段1をA100のセッションの初めから（0、A1-1から）やり直す。`setup`とテスト1もやり直す。"
    "まとめのテスト1は、部分（乱数の行列、実際の入力）ごとに最新の記録で判定し、前の試行の記録も並べて出す。\n")
PART6_C_OLD = "- 線1のSVDは1 stepあたり0.3〜1秒（図A v3の7節の仮定。未確認）。\n"
PART6_C_NEW = ("- 線1のSVDは1 stepあたり0.3〜1秒（図A v3の7節の仮定。未確認）。【改定4】float64のSVDにしたので、1 stepあたり約1.5秒"
         "の見込み（48行列×約31 ms。試行1の測定からの推測。段1の時間のrunで測る）。\n")
D_NEW = "   - 【改定4】線1のpolarは、float64のthin SVDで計算した$UV^\\top$をfloat32に戻したもの。(b)の基準は同じ。\n"


def test_04_todo1_md_has_revision_4_in_its_four_places_only():
    # the checks below are part 6's, on c8eead7's file: part 9, then part 7, undone
    text = undo_part7_todo1(undo_part9_todo1(TODO1.read_text(encoding="utf-8")))
    lines = text.splitlines(keepends=True)
    for part in (PART6_A_NEW, PART6_B_NEW, PART6_C_NEW, D_NEW):
        assert text.count(part) == 1, part[:40]
    # (b) right after the line of 改定3, (d) right after the line of 【改定2】 in test 1, (a) the third line
    b0 = lines.index(PART6_B_NEW.splitlines(keepends=True)[0])
    assert lines[b0 - 1].startswith("- 改定3（") and lines[2] == PART6_A_NEW
    d0 = lines.index(D_NEW)
    assert lines[d0 - 1].startswith("   - 【改定2】同じ行列で、(a) compileした学習の経路")
    assert len(PART6_B_NEW.splitlines()) == 5 and all(x.startswith(f"  ({k}) ") for k, x in
                                                  enumerate(PART6_B_NEW.splitlines()[1:], 1))
    # the four undone: every byte is revision 3's file
    before = text.replace(PART6_A_NEW, PART6_A_OLD).replace(PART6_B_NEW, "").replace(PART6_C_NEW, PART6_C_OLD).replace(D_NEW, "")
    assert hashlib.sha256(before.encode("utf-8")).hexdigest() == PART6_TODO1_BEFORE_SHA256
    readme = undo_part7_readme(undo_part9_readme(undo_part10_readme(undo_part11_readme(undo_stage2_readme(
        undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
            undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
                undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(
                    undo_part19_readme((EXP / "README.md").read_text(encoding="utf-8"))))))))))))))))))
    assert readme.count("[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 4).") == 1
    assert "revision 3" not in readme


# ============================================================ from tests/test_exp07_part7.py (part 7: todo1.md revision 5, notebook todo1)

PART7_NOTEBOOK = EXP / "notebooks" / "todo1_colab.ipynb"
PART7_TODO1_BEFORE_SHA256 = "fec410951f73cc26b12798a00c7ad7e5ebfdcdb5238aaf30bc016a1b26e5ca92"  # revision 4 (c8eead7)
PART7_README_BEFORE_SHA256 = "4ebd11b3dfba1b31a66d184c646421dcde34e575db8e46476fc3672cc3a2089b"  # c8eead7
PART7_NOTEBOOK_BEFORE_SHA256 = "56215840896e53a0e3d8f9637b6b045b171a402191298826b8f570ebf7efb4aa"  # c8eead7 (part 6)
# todo1.md revision 5: the three places, as the request of 2026-12-23 gives them
PART7_A_OLD = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）**。runの前にcommitする"
         "（CLAUDE.md 4.1）。\n")
PART7_A_NEW = ("- 作成：2026-12-22（チャットのClaude）。状態：**承認済み（ユーザー、2026-12-22 01:08 EST）。改定2も承認済み（同日"
         "07:58 EST）。改定3も承認済み（同日10:53 EST）。改定4も承認済み（2026-12-23 10:26 EST）。改定5も承認済み"
         "（2026-12-23 13:20 EST）**。runの前にcommitする（CLAUDE.md 4.1）。\n")
REV4_4 = ("  (4) やり直し：直しを確かめた後、段1をA100のセッションの初めから（0、A1-1から）やり直す。`setup`とテスト1もやり"
          "直す。まとめのテスト1は、部分（乱数の行列、実際の入力）ごとに最新の記録で判定し、前の試行の記録も並べて出す。\n")
PART7_B_NEW = r"""- 改定5（2026-12-23、段1のやり直しの途中。65,536の時間のrunの値を見た後）【承認済み（ユーザー、2026-12-23 13:20 EST）】：
  (1) 経過：段1のやり直し（2026-12-23 12:05〜13:01 EST、A100-SXM4-40GB、セッション`20261223T171217Z`）で、0、A1-1〜A1-4、A2（gpucheck 2本と524,288の時間のrun 2本、Driveの使用量の後）、A3-1（65,536の時間のrun 3本）は正常に終わった（runはすべて`complete`）。A3-2の`start`が、65,536の時間のrun 3本について「決めること」の4の確かめで止まった（3本ともstep 34。5 step平均とそれより前の最小は、線1が6.5773と6.4708、線2が6.5761と6.4703、線3が6.6134と6.5099）。止める規則のとおり止め、セッションを閉じた（このセッションで8.38ユニット、段1の合計10.40ユニット）。
  (2) 原因の分析（チャットのClaude、`claude/exp07_stage1_warmup_check_cause_2026-12-23.md`）：学習のloss $L_t$は、batch $t$の更新の前に、batch $t$の上で測る。step 30→31の上がりは、更新のしかたが違う3本で+0.309・+0.309・+0.311とほぼ同じで、stepごとの増減の分散の99.93%が3本に共通だった。線3の更新でbatch 30の勾配が占める割合は$1-\beta^2=0.0975$で、線1・線2では1なので【計算】、上がりは更新ではなくbatchの中身による【解釈】。上がりは続かず（隣り合うstepのずれの相関は−0.006〜+0.011）、同じtokenの上で65,536のrunは524,288のrunより低いlossだった。stepごとの揺れ（増減の標準偏差÷$\sqrt2$、step 22〜60）は65,536で0.098、524,288で0.040〜0.045。学習が安定していると仮定したシミュレーションでは、改定4までの規則は65,536で約22〜27%、524,288で0%の確率で当たる【計算：仮定に基づく値】。改定4までの規則は、どのバッチでも5 stepの移動平均と0.1をstep 1〜50に当てていた。0.1と5 stepの根拠は書いておらず、65,536での揺れは確かめていなかった。
  (3) 規則の変更：「決めること」の4の確かめの移動平均と範囲を、step数でなくtoken数で決める。平均は2,621,440 token分（524,288の5 step）、範囲は26,214,400 tokenまで（524,288のstep 50まで）。閾値0.1は変えない。バッチ$B$のrunでは、平均は$w=2{,}621{,}440/B$ step、範囲はstep $26{,}214{,}400/B$まで（65,536では40 stepとstep 400、524,288では5 stepとstep 50で改定4までと同じ。段1のrunのバッチは65,536と524,288だけ）。runの長さが範囲より短ければ、最後のstepまでを見る。$w$ stepより短いrunは見ない（改定4までと同じ）。揺れが独立と仮定すると、平均の揺れは、65,536の40 stepで0.0154〜0.0155、524,288の5 stepで0.0179〜0.0200【計算】。
  (4) 限界：規則を変えたのは、65,536の時間のrunの値を見た後である。新しい規則をその3本に当てると、step 40〜60の21点で、上がりの最大は−0.0093〜−0.0112で当たらない【計算】。ただし、この3本は60 stepしかなく、40 stepの平均には始まりの急な下がりが入るので、この3本での確かめは弱い。まだ走らせていない65,536のrun（中断と再開のu1・u2・r）には、前もって決めた規則として当てる。上がりがbatchの中身によることを、学習に使っていない固定の模型で直接は確かめていない。$W=0$は変えない。
  (5) 続き：段1の記録はすべて残す。新しいA100のセッションで0、A1-1、A1-2（`setup`）を行い、A3-2（`detprobe`）から続ける。終わった項目は行い直さない。
"""
PART7_C_OLD = ("   - 段1での確かめ：全部のrunで、step 1〜50の学習のloss（5 stepの移動平均）が、それまでの最小値より0.1以上高くならない"
         "こと。なったら止めて相談する。\n")
PART7_C_NEW = ("   - 段1での確かめ【改定5】：全部のrunで、学習のlossの移動平均（2,621,440 token分。バッチ$B$では"
         "$w=2{,}621{,}440/B$ step、524,288では5 step、65,536では40 step）が、それまでの最小値より0.1以上高くならないこと。"
         "見る範囲は26,214,400 tokenまで（step $26{,}214{,}400/B$まで。524,288ではstep 50、65,536ではstep 400。runがそれより"
         "短ければ最後のstepまで）。なったら止めて相談する。改定4までは、どのバッチでも5 stepの移動平均をstep 1〜50で見て"
         "いた。\n")
README_OLD = "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 4)."
README_NEW = "[todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 5)."


def undo_part7_todo1(text):
    """todo1.md of c8eead7 (revision 4) from today's: part 7's three places undone, each found exactly once."""
    for now, before in ((PART7_A_NEW, PART7_A_OLD), (PART7_B_NEW, ""), (PART7_C_NEW, PART7_C_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def undo_part7_readme(text):
    """The README of c8eead7 from today's: todo1.md's revision 5 -> 4 in its one line."""
    assert text.count(README_NEW) == 1
    return text.replace(README_NEW, README_OLD)


# ----------------------------------------------------------------------------- tests 6 and 7: todo1.md, README, notebook

def test_06_todo1_md_has_revision_5_in_its_three_places_only():
    text = undo_part9_todo1(TODO1.read_text(encoding="utf-8"))  # the checks below are part 7's, on c8410c7's file
    lines = text.splitlines(keepends=True)
    assert lines[2] == PART7_A_NEW
    b = PART7_B_NEW.splitlines(keepends=True)
    b0 = lines.index(b[0])
    assert len(b) == 6 and lines[b0 - 1] == REV4_4 and lines[b0:b0 + 6] == b
    assert all(x.startswith(f"  ({k}) ") for k, x in enumerate(b[1:], 1))
    c0 = lines.index(PART7_C_NEW)
    assert lines[c0 - 1].startswith("   - 注：大きい$\\tau_{\\mathrm{EWA}}$の写し") and lines[c0 + 1].startswith(
        "   - ほかの候補：$W=20$ step")
    # the formulas as written (the user's rule: LaTeX, checked not garbled): $ paired on each line, the commands whole
    for line in [PART7_A_NEW, PART7_C_NEW] + b:
        assert line.count("$") % 2 == 0, line[:40]
    for f in ("$L_t$", "$1-\\beta^2=0.0975$", "÷$\\sqrt2$", "$w=2{,}621{,}440/B$", "$26{,}214{,}400/B$", "$W=0$"):
        assert PART7_B_NEW.count(f) >= 1, f
    assert "\\b" not in PART7_B_NEW.replace("\\beta", "")  # no backspace or other escape slipped in
    # the three undone: every byte is revision 4's file
    assert sha(undo_part7_todo1(text)) == PART7_TODO1_BEFORE_SHA256
    readme = undo_part9_readme(undo_part10_readme(undo_part11_readme(undo_stage2_readme(
        undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
            undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
                undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(
                    undo_part19_readme(README.read_text(encoding="utf-8")))))))))))))))))
    assert readme.count(README_NEW) == 1 and "revision 4" not in readme
    assert sha(undo_part7_readme(readme)) == PART7_README_BEFORE_SHA256


def test_07_the_notebook_changes_cell_0s_revision_only():
    text = PART7_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == text
    first = "".join(nb["cells"][0]["source"])
    assert first.count("事前登録：`experiments/exp07_colab_abcd/todo/todo1.md`（改定5）。") == 1
    assert "（改定4）" not in first
    assert sum("".join(c["source"]).count("（改定5）") for c in nb["cells"]) == 1
    undo_part7(nb)
    assert sha(json.dumps(nb, indent=1, ensure_ascii=False) + "\n") == PART7_NOTEBOOK_BEFORE_SHA256


# ============================================================ from tests/test_exp07_part9.py (part 9: todo1.md's results, the README, data/reserved_files.json with todo1.md's results)

RESERVED = EXP / "data" / "reserved_files.json"
TODO1_SHA256 = "bef96520fd5d59574804d677901aaeb739f78ca324badc05d33f06673472bf60"  # part 9
PART9_TODO1_BEFORE_SHA256 = "d26a146b1892af5b139dffd366ccd1f01ae8befd419c76c5f8d244c5e1d5fa06"  # c8410c7 (part 8c)
PART9_README_SHA256 = "f8f94de611cd448d8cde1b9207eafc99097d68e9a8cbcee40af04d09c90b9313"  # part 9
PART9_README_BEFORE_SHA256 = "13aecd90119f2789d71589d9f1b44cfb64ba2d54c109810da702e1a82b18afcd"  # c8410c7
RESERVED_SHA256 = "637e34c65b4e0674c76d04183d1d56b36a4ffb64392cbbaf47f3b8c61e08defd"  # MyDrive/optim-cbs/exp07/data/'s
RESERVED_BYTES = 936
# under the aliases the tools give them (todo1_common, todo1_run, the check), so no second copy is made
C = _load("exp07_common", "exp07_common")
TC = _load("todo1_common", "exp07_todo1_common")


# ----------------------------------------------------------------------------- the request's texts (sec. 1.1 to 1.3)

PART9_NOT_YET = "（まだない）\n"  # todo1.md's last line up to part 8c
PART9_RESULTS = r"""- 判定（2026-12-24 00:18 EST）：合格基準1〜6をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo1/check/todo1_20261224T051824Z.json`と`.md`（JSONのSHA-256は`71b617f919a04f00d18690954236ee9939d40d7fa1c85d6d2fa4cfc71b5daaf8`。まとめを作ったコードはcommit `c8410c7`）。下の値は、断りがなければ、このまとめのJSONの値である。分析は、プロジェクトの`claude/exp07_stage1_analysis_2026-12-24.md`にある。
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
PART9_RESULTS_COMMANDS = {"mathfrak", "times", "langle", "rangle", "lVert", "rVert", "mathcal", "mathrm", "le", "delta",
                    "max", "top", "tau"}
PART9_STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; implementation in progress; nothing has been "
              "run.\n")
PART9_STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+ "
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


def undo_part9_todo1(text):
    """todo1.md of c8410c7 (part 8c) from today's: part 9's results back to （まだない）, found exactly once."""
    assert text.count(PART9_RESULTS) == 1
    return text.replace(PART9_RESULTS, PART9_NOT_YET)


def undo_part9_readme(text):
    """The README of c8410c7 from today's: part 9's three places undone, each found exactly once."""
    for now, before in ((PART9_STATUS_NEW, PART9_STATUS_OLD), (TODO1_LINE_NEW, TODO1_LINE_OLD), (DATA, "")):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


# ----------------------------------------------------------------------------- test 1: todo1.md

def test_01_todo1_md_has_the_results_in_its_last_section_only():
    text = TODO1.read_text(encoding="utf-8")
    assert sha(text) == TODO1_SHA256
    # the results take everything from the line after 「## 結果」 to the end of the file
    assert text.count(PART9_RESULTS) == 1 and text.endswith("\n## 結果\n" + PART9_RESULTS) and text.count("\n## 結果\n") == 1
    assert "（まだない）" not in text
    lines = PART9_RESULTS.splitlines()
    assert len(lines) == 65 and len(text.splitlines()) == 291
    assert lines[0].startswith("- 判定（2026-12-24 00:18 EST）：") and lines[-1].endswith("測り終えるまで残す予定。")
    assert PART9_RESULTS.endswith("。\n") and not PART9_RESULTS.endswith("\n\n")
    for line in lines:
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # the formulas as written: no control character from a backslash escape, every command whole
    assert not [ch for ch in PART9_RESULTS if ord(ch) < 32 and ch != "\n"]
    assert set(re.findall(r"\\([A-Za-z]+)", PART9_RESULTS)) == PART9_RESULTS_COMMANDS
    for f in ("$\\mathfrak B$", "$\\langle C,P\\rangle$", "$\\lVert C\\rVert_{\\mathcal S_1}$", "$4.3\\times10^{-11}$",
              "$d_{\\mathrm{GPU}}\\le d_{\\mathrm{seed}}$", "$2\\delta_{\\max}=0.630$", "$UV^\\top$",
              "$\\tau_{\\mathrm{EWA}}$", "$W=0$"):
        assert PART9_RESULTS.count(f) == 1, f
    # undone: every byte is part 8c's file, whose last section was （まだない）
    before = undo_part9_todo1(text)
    assert sha(before) == PART9_TODO1_BEFORE_SHA256
    assert before.endswith("\n## 結果\n" + PART9_NOT_YET) and len(before.splitlines()) == 227


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_part_9_in_its_three_places_only():
    # the checks below are part 9's, on 1e4afdb's file
    text = undo_part10_readme(undo_part11_readme(undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
                undo_todo5_results_readme(undo_part19_readme(README.read_text(encoding="utf-8"))))))))))))))))
    assert sha(text) == PART9_README_SHA256
    for part in (PART9_STATUS_NEW, TODO1_LINE_NEW, DATA + TOOLS3):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == PART9_STATUS_NEW
    # (b) is today's line with one sentence added at its end
    assert TODO1_LINE_NEW == TODO1_LINE_OLD[:-1] + " Passed on 2026-12-24 (the results are in its last section).\n"
    assert RESERVED_SHA256 in DATA
    # undone: every byte is c8410c7's README
    before = undo_part9_readme(text)
    assert sha(before) == PART9_README_BEFORE_SHA256
    assert "## Data" not in before and before.count(PART9_STATUS_OLD) == 1 and before.count(TODO1_LINE_OLD) == 1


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


# ============================================================ from tests/test_exp07_part10.py (part 10: todo2.md as approved, the README)

PART10_TODO2_SHA256 = "d2f8b0f6b78edbd4ffafdc8ba02482778039d420b023beb72366583f1f3fb88d"  # the bytes the user approved
PART10_TODO2_BYTES, PART10_TODO2_LINES = 28_955, 228
PART10_README_SHA256 = "0d5126a46978b8747f34492728f09eeedccea307ccf3f2fdd1df5d366dac71bb"  # part 10 (commit 18)
README_COMMIT17_SHA256 = "c8d31ee71028ac004f9fd17cfebc4b4d881d9b81f29030495e69fdd2dc90f4b9"  # commit 17
PART10_README_BEFORE_SHA256 = "f8f94de611cd448d8cde1b9207eafc99097d68e9a8cbcee40af04d09c90b9313"  # 1e4afdb (part 9)


# ----------------------------------------------------------------------------- the README's texts (sec. 1.2, 2.7)

PART10_STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 is not pre-registered yet.\n")
PART10_STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 (todo2) was approved on 2026-12-24 and its tools"
              " are being built.\n")
TODO2_LINE = ("- todo2: pilot stage 2 (the three lines' LR centers, the auxiliary AdamW's multiplier, the EWA radius,"
              " the top tau, line 1's polar method and the deterministic mode): [todo/todo2.md](todo/todo2.md)"
              " (approved 2026-12-24).\n")
TOOLS10 = ("\n## Tools (part 10)\n"
           "- `train_exp07.py`: the optional run key `polar_impl` (line 1 only) picks one of todo2.md's six candidates"
           " for the exact polar factor U V^T; a run without the key is computed as before.\n"
           "- `todo2_polar.py`: todo2.md's line-1 polar candidates: `measure` (the accuracy on 99 matrices, the time of"
           " the 48 matrices and the rule's choice), `detcall` (one call of each in the deterministic mode) and"
           " `postcheck` (a line-1 run's last-step dump).\n")


def undo_part10_readme(text):
    """The README of 1e4afdb (part 9) from today's: part 10's three places undone, each found exactly once."""
    for now, before in ((PART10_STATUS_NEW, PART10_STATUS_OLD), (TODO2_LINE, ""), (TOOLS10, "")):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


# ----------------------------------------------------------------------------- test 1: todo2.md and the README

def test_01_todo2_md_is_the_approved_bytes():
    # stage 2's results undone first: the checks below are on the bytes the user approved
    data = undo_stage2_todo2(TODO2.read_bytes().decode("utf-8")).encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == PART10_TODO2_SHA256
    assert len(data) == PART10_TODO2_BYTES and data.count(b"\n") == PART10_TODO2_LINES and data.endswith(b"\n")


def test_01_b_readme_has_part_10_in_its_three_places_only():
    # the checks below are part 10's, on commit 18's file
    text = undo_part11_readme(undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(
                undo_part19_readme(README.read_text(encoding="utf-8")))))))))))))))
    assert sha(text) == PART10_README_SHA256 and len(text.splitlines()) == 38
    for part in (PART10_STATUS_NEW, TODO2_LINE, TOOLS10):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == PART10_STATUS_NEW  # (a): the third line
    i = lines.index(TODO2_LINE)  # (b): right after the todo1 line
    assert lines[i - 1].startswith("- todo1: pilot stage 1")
    assert text.endswith(TOOLS10)  # 2.7: after the last line, one blank line and three lines
    # commit 17's README is today's without 2.7; undone: every byte is 1e4afdb's
    assert sha(text[:-len(TOOLS10)]) == README_COMMIT17_SHA256
    before = undo_part10_readme(text)
    assert sha(before) == PART10_README_BEFORE_SHA256 and len(before.splitlines()) == 33
    assert before.count(PART10_STATUS_OLD) == 1 and "todo2" not in before and "part 10" not in before


# ============================================================ from tests/test_exp07_part11b.py (part 11b: notebook todo2, the README)

PART11B_M = _load("todo2_run", "exp07_todo2_run_tool")
PART11B_README_SHA256 = "a41a202789b4b6ccbced2b1de5be5521ef642929a4399af3f5a28ca2eae78699"  # the request, sec. 3.5
README_PART10_SHA256 = "0d5126a46978b8747f34492728f09eeedccea307ccf3f2fdd1df5d366dac71bb"  # commit 18
TOOLS11 = (
    "\n"
    "## Tools (part 11)\n"
    "- `todo2_items.py`: todo2's runs (keys, run ids, the LR grids, the process flags), items, prerequisites, GPU"
    " rules and cost rows.\n"
    "- `todo2_rules.py`: todo2's rules A to H as pure functions (scores, the edge and divergence runs, the parabola's"
    " center, the radius, the auxiliary multiplier, the top tau, the mode).\n"
    "- `todo2_run.py`: the Colab tool of todo2 (probe, session, setup, polar, start, watch, stop, classify, postcheck,"
    " drivecheck, decisions, finish-check, close-todo1-drivecheck) and its detached supervisor.\n"
    "- `exp07_todo2_check.py`: todo2's summary (runs, rules, decisions, tests, pass criteria, units) from the records on"
    " Drive.\n"
    "- `todo2_upload_wandb.py`: uploads todo2's runs and records to W&B (group `exp07-todo2`).\n"
    "- `notebooks/todo2_colab.ipynb`: the Colab notebook of todo2's sessions.\n"
)


def undo_part11_readme(text):
    """Part 10's README (commit 18) from today's: the blank line and the seven lines of part 11 taken off its end."""
    assert text.count(TOOLS11) == 1 and text.endswith(TOOLS11)
    return text[:-len(TOOLS11)]


# ----------------------------------------------------------------------------- test 7: the notebook and README

def notebook():
    return json.loads((EXP / "notebooks" / "todo2_colab.ipynb").read_text(encoding="utf-8"))


PART11B_SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-25T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", STOP_RUN_ID="exp07-todo2-x_a1", CLASSIFY_RUN_ID="exp07-todo2-x_a1",
              OLD_SESSION="20261225T140000Z", ITEM="sweep3")


def tool_commands(src):
    """The todo2_run.py arguments of a code cell: its `!python -u .../todo2_run.py ...` lines and its subprocess
    lists [..., ".../todo2_run.py", "<command>"]."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo2_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: PART11B_SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo2_run\.py", "([\w-]+)"\]', line)
        if m:
            out.append([m.group(1)])
    return out


def test_07_a_notebook_is_valid_and_its_commands_parse():
    nb = notebook()
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "A100"
    cmds = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        src = "".join(c["source"])
        assert "\u2014" not in src  # no em dash
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            for args in tool_commands(src):
                PART11B_M.parse(args)  # argparse exits on a bad command
                cmds.append(args)
    starts = [a[1] for a in cmds if a[0] == "start"]
    assert starts[:8] == ["polar", "det", "sweep3", "aux", "sweep2", "sweep1", "ewa65k", "postcheck"]
    assert "sweep1cur" in starts and ["start", "sweep3", "--units-now", "90", "--gpu-fallback-l4"] in cmds
    names = [a[0] for a in cmds]
    for want in ("probe", "session", "setup", "watch", "decisions", "finish-check", "stop", "classify", "drivecheck",
                 "close-todo1-drivecheck"):
        assert want in names, want
    sessions = [a[1] for a in cmds if a[0] == "session"]
    assert sessions == ["begin", "end", "units", "purchase", "end"]
    assert ["session", "end", "--units", "80", "--session", "20261225T140000Z", "--from-other-runtime"] not in cmds
    assert ["session", "end", "--units", "90", "--session", "20261225T140000Z", "--from-other-runtime"] in cmds
    text = ["".join(c["source"]) for c in nb["cells"]]
    code = [t for t, c in zip(text, nb["cells"]) if c["cell_type"] == "code"]
    # the unmount and the runtime's end only after finish-check says OK
    for t in code:
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            assert "if FINISH_OK:" in t or 'splitlines()[-1:] == ["OK"]:' in t, t
    assert any("auth.authenticate_user()" in t for t in code)
    assert any("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in code)
    assert any("wandb==0.30.0" in t for t in code)
    assert any("exp07_todo2_check.py" in t for t in code) and any("todo2_upload_wandb.py" in t for t in code)
    assert any("session end --from-other-runtime" in t for t in text if "見ていなくてよいとき" in t)


def test_07_b_readme_has_part_11_after_its_last_line():
    text = undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
                undo_todo5_results_readme(undo_part19_readme(README.read_text(encoding="utf-8"))))))))))))))  # part 11's checks below
    assert sha(text) == PART11B_README_SHA256 and len(text.splitlines()) == 46
    before = undo_part11_readme(text)
    assert sha(before) == README_PART10_SHA256 and len(before.splitlines()) == 38


# ============================================================ from tests/test_exp07_stage2_results.py (stage 2's results: todo2.md, the README)

STAGE2_RESULTS_TODO2_SHA256 = "5a4333edd4b0db35e73600127b0ec07778cac4f05e2001f99b04d09089a324da"  # commit 24
STAGE2_RESULTS_TODO2_BYTES, STAGE2_RESULTS_TODO2_LINES = 37_846, 282
TODO2_BEFORE_SHA256 = "d2f8b0f6b78edbd4ffafdc8ba02482778039d420b023beb72366583f1f3fb88d"  # the bytes the user approved
TODO2_BEFORE_BYTES, TODO2_BEFORE_LINES = 28_955, 228
# the text alone, its last \n included
STAGE2_RESULTS_RESULTS_SHA256 = "e9f9970af05f083aa72325a680923f193f0e072e77818eaa91abedaafd91de29"
STAGE2_RESULTS_RESULTS_LINES = 55
STAGE2_RESULTS_README_SHA256 = "dbf4b799e2a66c766cb3d1789fb86cb776a75c006adb877be464be1b5d0f3462"  # commit 24
STAGE2_RESULTS_README_BEFORE_SHA256 = "a41a202789b4b6ccbced2b1de5be5521ef642929a4399af3f5a28ca2eae78699"  # part 11
STAGE2_RESULTS_README_LINES = 46
STAGE2_RESULTS_SUMMARY_SHA256 = "55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39"  # the summary's JSON
DUMP_SHA256 = "9d1f311a754f6756c8c4d8b489d01c6131160601c3f3dffc27cf7dd21c037a69"  # stage 1's dump, the polar's input


# ----------------------------------------------------------------------------- the request's texts (sec. 1.1, 1.2)

STAGE2_RESULTS_NOT_YET = "（run後に書く）\n"  # todo2.md's last line as approved
STAGE2_RESULTS_RESULTS = r"""- 判定（2026-12-24 21:35 EST）：合格基準1〜5をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo2/check/todo2_20261225T023521Z.json`と`.md`（JSONのSHA-256は`55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39`。まとめを作ったコードはcommit `e791d43`）。下の値は、断りがなければ、このまとめのJSONの値である。記録は、プロジェクトの`claude/exp07_stage2_result_2026-12-24.md`にある。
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
STAGE2_RESULTS_RESULTS_COMMANDS = {"Delta", "mathrm", "top"}
STAGE2_RESULTS_RESULTS_FORMULAS = {"$UV^\\top$": 2, "$\\Delta$": 2, "$t_{\\mathrm{norm}}=0.99167$": 1,
                    "$t_{\\mathrm{det}}=1.06640$": 1, "$d_{\\mathrm{seed}}=0.035$": 1}
STAGE2_RESULTS_STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 (todo2) was approved on 2026-12-24 and its tools"
              " are being built.\n")
STAGE2_RESULTS_STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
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
    assert text.count(STAGE2_RESULTS_RESULTS) == 1
    return text.replace(STAGE2_RESULTS_RESULTS, STAGE2_RESULTS_NOT_YET)


def undo_stage2_readme(text):
    """Part 11's README from today's: the status line and the todo2 line put back, each found exactly once."""
    for now, before in ((STAGE2_RESULTS_STATUS_NEW, STAGE2_RESULTS_STATUS_OLD), (TODO2_LINE_NEW, TODO2_LINE_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


# ----------------------------------------------------------------------------- test 1: todo2.md

def test_01_todo2_md_has_the_results_in_its_last_section_only():
    data = TODO2.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == STAGE2_RESULTS_TODO2_SHA256
    assert len(data) == STAGE2_RESULTS_TODO2_BYTES and data.count(b"\n") == STAGE2_RESULTS_TODO2_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file
    assert sha(STAGE2_RESULTS_RESULTS) == STAGE2_RESULTS_RESULTS_SHA256 and STAGE2_RESULTS_RESULTS.count("\n") == STAGE2_RESULTS_RESULTS_LINES
    assert text.count(STAGE2_RESULTS_RESULTS) == 1 and text.endswith("\n## 結果\n" + STAGE2_RESULTS_RESULTS) and text.count("\n## 結果\n") == 1
    assert "（run後に書く）" not in text
    lines = STAGE2_RESULTS_RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-24 21:35 EST）：") and lines[-1].endswith("線1のpolarの候補の測定は終わった。")
    assert STAGE2_RESULTS_RESULTS.endswith("。\n") and not STAGE2_RESULTS_RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （run後に書く）
    before = undo_stage2_todo2(text).encode("utf-8")
    assert hashlib.sha256(before).hexdigest() == TODO2_BEFORE_SHA256
    assert len(before) == TODO2_BEFORE_BYTES and before.count(b"\n") == TODO2_BEFORE_LINES
    assert before.decode("utf-8").endswith("\n## 結果\n" + STAGE2_RESULTS_NOT_YET)


def test_stage2_results_02_the_results_lines_and_formulas_as_written():
    # the user's rule (LaTeX, checked not garbled): $ paired on each line, no trailing space, no tab
    for line in STAGE2_RESULTS_RESULTS.splitlines():
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # no control character from a backslash escape, every command whole
    assert not [ch for ch in STAGE2_RESULTS_RESULTS if ord(ch) < 32 and ch != "\n"]
    assert set(re.findall(r"\\([A-Za-z]+)", STAGE2_RESULTS_RESULTS)) == STAGE2_RESULTS_RESULTS_COMMANDS
    for f, n in STAGE2_RESULTS_RESULTS_FORMULAS.items():
        assert STAGE2_RESULTS_RESULTS.count(f) == n, f
    # the summary's JSON, stage 1's dump and the method chosen for line 1
    assert STAGE2_RESULTS_SUMMARY_SHA256 in STAGE2_RESULTS_RESULTS and DUMP_SHA256 in STAGE2_RESULTS_RESULTS and "ns_converged" in STAGE2_RESULTS_RESULTS


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_stage_2_in_its_two_places_only():
    data = undo_part13_readme(undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(
        undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
            undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(
                undo_part19_readme(README.read_bytes().decode("utf-8"))))))))))))).encode("utf-8")
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == STAGE2_RESULTS_README_SHA256 and len(text.splitlines()) == STAGE2_RESULTS_README_LINES
    for part in (STAGE2_RESULTS_STATUS_NEW, TODO2_LINE_NEW):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == STAGE2_RESULTS_STATUS_NEW  # (a): the third line
    i = lines.index(TODO2_LINE_NEW)  # (b): right after the todo1 line
    assert lines[i - 1].startswith("- todo1:")
    # (b) is part 11's line with one sentence added at its end
    assert TODO2_LINE_NEW == TODO2_LINE_OLD[:-1] + " Passed on 2026-12-24 (the results are in its last section).\n"
    # undone: every byte is part 11's README
    before = undo_stage2_readme(text)
    assert sha(before) == STAGE2_RESULTS_README_BEFORE_SHA256 and len(before.splitlines()) == STAGE2_RESULTS_README_LINES
    assert before.count(STAGE2_RESULTS_STATUS_OLD) == 1 and before.count(TODO2_LINE_OLD) == 1 and "pilot stage 2 (todo2)" not in before


# ============================================================ from tests/test_exp07_part13b.py (part 13b: notebook todo3, the README)

PART13B_NOTEBOOK = EXP / "notebooks" / "todo3_colab.ipynb"
PART13B_M = _load("todo3_run", "exp07_todo3_run_tool")


# ----------------------------------------------------------------------------- the README (sec. 3.4)

PART13B_README_SHA256 = "d1880fe356835176d06cbed5bf6d3ec645e2b6dd568abcf7863e393874881663"  # commit 26
PART13B_README_LINES, PART13B_README_BYTES = 59, 6_881
README_COMMIT24_SHA256 = "dbf4b799e2a66c766cb3d1789fb86cb776a75c006adb877be464be1b5d0f3462"
README_COMMIT24_LINES = 46
PART13B_STATUS_OLD, PART13B_STATUS_NEW = " and its tools are being built.", " and its tools were built (parts 12 and 13)."
TODO3_LINE = ("- todo3: pilot stage 3 (the target loss and the common token count, from one run of each line at 524,288 "
              "for 763 steps): [todo/todo3.md](todo/todo3.md) (approved 2026-12-24).\n")
TOOLS13 = """
## Tools (part 12)
- `train_exp07.py`: the resume slots (`resume/state_a.pt` and `resume/state_b.pt`, written in place on the mirror) by `--state-every-minutes` and `--state-at-steps`, the resume from them by `--resume-from-slots`, and the slots blanked after a complete run; a process without these flags runs as before.
- `todo3_items.py`: todo3's runs (keys, run ids, the whole-val rows, the process flags), the values read from stage 2's summary, items, prerequisites and cost rows.
- `todo3_rules.py`: todo3's rules T, E, C and F and the reported values as pure functions.

## Tools (part 13)
- `todo3_run.py`: the Colab tool of todo3 (probe, session, setup, start, watch, stop, classify, statecheck-wait, statecheck-judge, trash, decisions, drivecheck, finish-check) and its detached supervisor.
- `todo3_statecheck_entry.py`: the entry of statecheck r's first process, which stops it with SIGKILL after step 50 once step 45's slot is on Drive.
- `exp07_todo3_check.py`: todo3's summary (runs, stage 2's values used, rules T, E, C and F, the reported values, statecheck, pass criteria, units) from the records on Drive.
- `todo3_upload_wandb.py`: uploads todo3's runs and records to W&B (group `exp07-todo3`) and writes the W&B fields to the local ledger too.
- `notebooks/todo3_colab.ipynb`: the Colab notebook of todo3's A100 session and of the CPU runtime after it.
"""


def undo_part13_readme(text):
    """Commit 24's README from today's: part 13's twelve lines taken off its end, the todo3 line taken out and the
    status line's ending put back, each found exactly once."""
    assert text.endswith(TOOLS13) and text.count(TOOLS13) == 1
    text = text[:-len(TOOLS13)]
    assert text.count(TODO3_LINE) == 1
    text = text.replace(TODO3_LINE, "")
    assert text.count(PART13B_STATUS_NEW) == 1
    return text.replace(PART13B_STATUS_NEW, PART13B_STATUS_OLD)


# ----------------------------------------------------------------------------- test 3: the notebook

PART13B_SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-25T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", STOP_RUN_ID="exp07-todo3-x_a1", CLASSIFY_RUN_ID="exp07-todo3-x_a1",
              OLD_SESSION="20261225T140000Z")


def part13b_steps_of(src):
    """The steps of a code cell, in order: todo3_run.py's arguments (from its !python lines and its subprocess lists)
    and the summary's and W&B's scripts by name."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo3_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: PART13B_SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo3_run\.py", "([\w-]+)"\]', line)
        if m:
            out.append([m.group(1)])
        for script in ("exp07_todo3_check.py", "todo3_upload_wandb.py"):
            if TOOL + script in line:
                out.append([script])
    return out


def part13b_sections(nb):
    """{section: [steps]} by the notebook's top headings (0, S, C, the optional cells, the cells when needed)."""
    out, name = {}, None
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            for line in src.splitlines():
                if line.startswith("## 0.") or line.startswith("# S.") or line.startswith("# C.") \
                        or line.startswith("# 見ていなくてよいとき") or line.startswith("# 必要なときだけ"):
                    name = line.split()[1]
            out.setdefault(name, [])
            continue
        out.setdefault(name, []).extend(part13b_steps_of(src))
    return out


def test_03_the_notebook_is_valid_its_commands_parse_and_its_cells_are_in_order():
    text = PART13B_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "A100"
    assert "\u2014" not in text  # no em dash
    code = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            src = "".join(c["source"])
            code.append(src)
            for args in part13b_steps_of(src):
                if args[0].endswith(".py"):
                    continue
                PART13B_M.parse(args)  # argparse exits on a bad command
    sec = part13b_sections(nb)
    assert list(sec) == [None, "0.", "S.", "C.", "見ていなくてよいとき（任意）", "必要なときだけ"]
    assert sec["0."] == [["probe"]]
    assert sec["S."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-25T09:00:00-05:00"], ["setup"],
        ["start", "statecheck", "--units-now", "90"], ["watch"], ["statecheck-wait"],
        ["start", "statecheck", "--units-now", "90"], ["watch"], ["statecheck-judge"],
        ["start", "target3", "--units-now", "90"], ["watch"], ["trash"],
        ["start", "target2", "--units-now", "90"], ["watch"], ["start", "target1", "--units-now", "90"], ["watch"],
        ["decisions"], ["exp07_todo3_check.py"], ["session", "end", "--units", "80"], ["finish-check"]]
    assert sec["C."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-25T09:00:00-05:00"], ["drivecheck"],
        ["todo3_upload_wandb.py"], ["exp07_todo3_check.py"], ["session", "end", "--units", "80"], ["finish-check"]]
    assert sec["見ていなくてよいとき（任意）"] == [["watch"], ["finish-check"]]
    assert sec["必要なときだけ"] == [
        ["stop", "--run-id", "exp07-todo3-x_a1"], ["classify", "--run-id", "exp07-todo3-x_a1"],
        ["session", "units", "--units", "90"], ["session", "purchase", "--units-added", "10"],
        ["session", "end", "--units", "90", "--session", "20261225T140000Z", "--from-other-runtime"]]
    # section 0: the Drive API's permission, torch and wandb; section C: wandb only, no torch and no probe
    cells = nb["cells"]
    c_at = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# C."))
    before = ["".join(c["source"]) for c in cells[:c_at] if c["cell_type"] == "code"]
    after = ["".join(c["source"]) for c in cells[c_at:] if c["cell_type"] == "code"]
    assert any("auth.authenticate_user()" in t for t in before)
    assert any("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in before)
    assert not any("torch" in t for t in after) and any("wandb==0.30.0" in t for t in after)
    assert sum('COMMIT = ""' == t for t in before) == 1 and sum('COMMIT = ""' == t for t in after) == 1
    # the unmount and the runtime's end only after finish-check says OK
    for t in code:
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            assert "if FINISH_OK:" in t or 'splitlines()[-1:] == ["OK"]:' in t, t
    # the W&B key only in the child's environment
    wb = [t for t in code if "todo3_upload_wandb.py" in t]
    assert len(wb) == 1 and 'env["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")' in wb[0] and "env=env" in wb[0]
    assert ".replace(env[\"WANDB_API_KEY\"], \"<key>\")" in wb[0]
    assert not any("todo2_run.py" in t or "todo2_upload_wandb" in t for t in code)


# ----------------------------------------------------------------------------- test 4: the README

def test_04_the_readme_has_part_13_in_its_three_places_and_undoes_to_commit_24():
    data = undo_stage3_readme(undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(
        undo_part16_readme(undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
            undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8")))))))))))).encode("utf-8")
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == PART13B_README_SHA256
    assert len(text.splitlines()) == PART13B_README_LINES and len(data) == PART13B_README_BYTES
    lines = text.splitlines(keepends=True)
    assert lines[2].endswith(PART13B_STATUS_NEW + "\n") and text.count(PART13B_STATUS_NEW) == 1  # (1): the third line's end
    i = lines.index(TODO3_LINE)  # (2): right after the todo2 line
    assert lines[i - 1].startswith("- todo2:") and text.count(TODO3_LINE) == 1
    assert text.endswith(TOOLS13) and len(TOOLS13.splitlines()) == 12  # (3): the twelve lines at the end
    before = undo_part13_readme(text)
    assert sha(before) == README_COMMIT24_SHA256 and len(before.splitlines()) == README_COMMIT24_LINES
    assert before.count(PART13B_STATUS_OLD) == 1 and "- todo3:" not in before and "## Tools (part 12)" not in before \
        and "## Tools (part 13)" not in before
    with pytest.raises(AssertionError):
        undo_part13_readme(before)


# ============================================================ from tests/test_exp07_stage3_results.py (stage 3's results: todo3.md, the README, notebook todo3)

TODO3 = EXP / "todo" / "todo3.md"
STAGE3_RESULTS_NOTEBOOK = EXP / "notebooks" / "todo3_colab.ipynb"
TODO3_SHA256 = "3196cd6c3ccce6b25c9ccc447b5fa5db809263fa756a107a288b385e17f195f7"  # commit 28
TODO3_BYTES, TODO3_LINES = 64_265, 360
TODO3_BEFORE_SHA256 = "d0eca9ee06276c1451de7729d136269dbd25c33e6baef684391b169c4e3ce2b8"  # the bytes the user approved
TODO3_BEFORE_BYTES, TODO3_BEFORE_LINES = 54_174, 300
# the text alone, its last \n included
STAGE3_RESULTS_RESULTS_SHA256 = "9c814a599c5eab941b6ec50cf2aa42733beef4183fb114b7401e7638b176edbb"
STAGE3_RESULTS_RESULTS_BYTES, STAGE3_RESULTS_RESULTS_LINES = 10_113, 61
STAGE3_RESULTS_README_SHA256 = "797a78c596948568f2747409f92d0b9630300fb6810e5cb7b544947c17cc7eee"  # commit 28
STAGE3_RESULTS_README_BYTES = 6_934
STAGE3_RESULTS_README_BEFORE_SHA256 = "d1880fe356835176d06cbed5bf6d3ec645e2b6dd568abcf7863e393874881663"  # commits 26 and 27
STAGE3_RESULTS_README_BEFORE_BYTES = 6_881
STAGE3_RESULTS_README_LINES = 59  # before and after
NOTEBOOK_SHA256 = "772c7e5cf33755c41efa56e79ad50f08bffbd0dbb0d3bad0f07d281e382c0ad3"  # commit 28
NOTEBOOK_BYTES = 44_617
STAGE3_RESULTS_NOTEBOOK_BEFORE_SHA256 = "21d936797fbcc9e5d733beeae39034ff5bd83898baca5b444199aa118a02db62"  # commit 27
NOTEBOOK_BEFORE_BYTES = 44_543
STAGE3_RESULTS_SUMMARY_SHA256 = "8259d46175d5d17fbbae703fc0e23d931f5500c4d5b124f7c37d50a6a1f0ccae"  # todo3's summary JSON
TARGET_SHA256 = "c58747338af0d2f29ef1961145aabc56fdcb0f474f422457c95865e790d2c801"  # decisions/target.json
COMMON_SHA256 = "911e8d509baba99190b26c2d80180db4cfd5419fbb039439638ca43da5bb58cb"  # decisions/common_tokens.json
STAGE2_SUMMARY_SHA256 = "55dbbc6093e821e20641d1b47f266581ee924b770ea7cf9ea2ac1a5c7da8ac39"
COMMIT = "2ffcffe"  # every stage-3 process and the summary


# ----------------------------------------------------------------------------- the request's texts (sec. 1.1 to 1.3)

STAGE3_RESULTS_NOT_YET = "（run後に書く）\n"  # todo3.md's last line as approved
STAGE3_RESULTS_RESULTS = r"""- 判定（2026-12-25 02:15 EST）：合格基準1〜6をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo3/check/todo3_20261225T071523Z.json`と`.md`（JSONのSHA-256は`8259d46175d5d17fbbae703fc0e23d931f5500c4d5b124f7c37d50a6a1f0ccae`。まとめを作ったコードはcommit `2ffcffe`）。決めた値のファイルは`todo3/decisions/target.json`（SHA-256 `c58747338af0d2f29ef1961145aabc56fdcb0f474f422457c95865e790d2c801`）と`todo3/decisions/common_tokens.json`（SHA-256 `911e8d509baba99190b26c2d80180db4cfd5419fbb039439638ca43da5bb58cb`）。下の値は、断りがなければ、これらのファイルの値である。記録は、プロジェクトの`claude/exp07_stage3_result_2026-12-25.md`にある。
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
STAGE3_RESULTS_RESULTS_COMMANDS = {"Delta", "ell", "times"}
STAGE3_RESULTS_RESULTS_FORMULAS = {"$L^*=4.093032965660095$": 1, "$T_c=483{,}917{,}824$": 1,
                    "$E_\\ell=524{,}288\\,S_\\ell$": 1, "$1.25\\times738.3554154486778$": 1}
# sec. 1.2 (a): the end of the README's third line, each with its one leading space
STAGE3_RESULTS_STATUS_OLD = " stage 3 (todo3) was approved on 2026-12-24 and its tools were built (parts 12 and 13)."
STAGE3_RESULTS_STATUS_NEW = " pilot stage 3 (todo3) was run on Colab Pro+ (an A100) and passed on 2026-12-25."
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
    assert text.count(STAGE3_RESULTS_RESULTS) == 1
    return text.replace(STAGE3_RESULTS_RESULTS, STAGE3_RESULTS_NOT_YET)


def undo_stage3_readme(text):
    """The README of commits 26 and 27 from today's: the status line's end and the todo3 line put back, each found
    exactly once."""
    for now, before in ((STAGE3_RESULTS_STATUS_NEW + "\n", STAGE3_RESULTS_STATUS_OLD + "\n"), (TODO3_LINE_NEW, TODO3_LINE_OLD)):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


def undo_stage3_notebook(text):
    """Commit 27's notebook from today's, as text: S-5's and S-6's phrase put back, found exactly twice."""
    assert text.count(NB_NEW) == 2
    return text.replace(NB_NEW, NB_OLD)


# ----------------------------------------------------------------------------- test 1: todo3.md

def test_01_todo3_md_has_the_results_in_its_last_section_only():
    data = TODO3.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO3_SHA256
    assert len(data) == TODO3_BYTES and data.count(b"\n") == TODO3_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file
    assert sha(STAGE3_RESULTS_RESULTS) == STAGE3_RESULTS_RESULTS_SHA256
    assert len(STAGE3_RESULTS_RESULTS.encode("utf-8")) == STAGE3_RESULTS_RESULTS_BYTES and STAGE3_RESULTS_RESULTS.count("\n") == STAGE3_RESULTS_RESULTS_LINES
    assert text.count(STAGE3_RESULTS_RESULTS) == 1 and text.endswith("\n## 結果\n" + STAGE3_RESULTS_RESULTS) and text.count("\n## 結果\n") == 1
    assert "（run後に書く）" not in text
    lines = STAGE3_RESULTS_RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-25 02:15 EST）：") and lines[-1].endswith("W&Bへの記録は9件とも通った。")
    assert STAGE3_RESULTS_RESULTS.endswith("。\n") and not STAGE3_RESULTS_RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （run後に書く）
    before = undo_stage3_todo3(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO3_BEFORE_SHA256
    assert len(data0) == TODO3_BEFORE_BYTES and data0.count(b"\n") == TODO3_BEFORE_LINES
    assert before.endswith("\n## 結果\n" + STAGE3_RESULTS_NOT_YET)
    # the pre-registration (every line up to 「## 結果」) is the approved one
    assert text[:-len(STAGE3_RESULTS_RESULTS)] == before[:-len(STAGE3_RESULTS_NOT_YET)]
    with pytest.raises(AssertionError):
        undo_stage3_todo3(before)


def test_stage3_results_02_the_results_lines_and_formulas_as_written():
    # the user's rule (LaTeX, checked not garbled): $ paired on each line, no trailing space, no tab
    for line in STAGE3_RESULTS_RESULTS.splitlines():
        assert line.count("$") % 2 == 0, line[:40]
        assert line == line.rstrip(), line[:40]
        assert "\t" not in line, line[:40]
    # no control character from a backslash escape, no em dash, every command whole
    assert not [ch for ch in STAGE3_RESULTS_RESULTS if unicodedata.category(ch) == "Cc" and ch != "\n"]
    assert "\u2014" not in STAGE3_RESULTS_RESULTS
    assert set(re.findall(r"\\([A-Za-z]+)", STAGE3_RESULTS_RESULTS)) == STAGE3_RESULTS_RESULTS_COMMANDS
    for f, n in STAGE3_RESULTS_RESULTS_FORMULAS.items():
        assert STAGE3_RESULTS_RESULTS.count(f) == n, f
    # the summary's JSON, the two decision files, stage 2's summary and the commit of the code
    for s in (STAGE3_RESULTS_SUMMARY_SHA256, TARGET_SHA256, COMMON_SHA256, STAGE2_SUMMARY_SHA256, COMMIT):
        assert s in STAGE3_RESULTS_RESULTS, s


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_stage_3_in_its_two_places_only():
    data = undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
        undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
            undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8"))))))))))).encode("utf-8")
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == STAGE3_RESULTS_README_SHA256
    assert len(data) == STAGE3_RESULTS_README_BYTES and len(text.splitlines()) == STAGE3_RESULTS_README_LINES
    for part in (STAGE3_RESULTS_STATUS_NEW, TODO3_LINE_NEW):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2].startswith("Status: ") and lines[2].endswith(STAGE3_RESULTS_STATUS_NEW + "\n")  # (a): the third line's end
    i = lines.index(TODO3_LINE_NEW)  # (b): right after the todo2 line
    assert lines[i - 1].startswith("- todo2:")
    # undone: every byte is the README of commits 26 and 27
    before = undo_stage3_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == STAGE3_RESULTS_README_BEFORE_SHA256
    assert len(data0) == STAGE3_RESULTS_README_BEFORE_BYTES and len(before.splitlines()) == STAGE3_RESULTS_README_LINES
    assert before.count(STAGE3_RESULTS_STATUS_OLD + "\n") == 1 and before.count(TODO3_LINE_OLD) == 1
    assert STAGE3_RESULTS_STATUS_NEW not in before and TODO3_ADDED not in before
    with pytest.raises(AssertionError):
        undo_stage3_readme(before)


# ----------------------------------------------------------------------------- test 4: the notebook

def test_04_the_notebook_has_the_first_wait_in_s5_and_s6_only():
    data = STAGE3_RESULTS_NOTEBOOK.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == NOTEBOOK_SHA256 and len(data) == NOTEBOOK_BYTES
    assert text.count(NB_NEW) == 2 and text.count(NB_OLD) == 0
    # undone: every byte is commit 27's notebook
    before = undo_stage3_notebook(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == STAGE3_RESULTS_NOTEBOOK_BEFORE_SHA256 and len(data0) == NOTEBOOK_BEFORE_BYTES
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


# ============================================================ from tests/test_exp07_todo4.py (commit 29: todo4.md as approved, the README)

TODO4_TODO4_SHA256 = "7325775f5296418e07410eef626e882a8e73f37654616d3f8ea2ca6f115f9db7"  # the bytes the user approved
TODO4_TODO4_BYTES, TODO4_TODO4_LINES = 72_939, 341
TODO4_README_SHA256 = "a5605739dd8a31611a2705e27f5828a0ecb50b05273acee51a19f4140574ebe9"  # commit 29
TODO4_README_LINES = 61
TODO4_README_BEFORE_SHA256 = "797a78c596948568f2747409f92d0b9630300fb6810e5cb7b544947c17cc7eee"  # commit 28
TODO4_README_BEFORE_LINES = 59


# ----------------------------------------------------------------------------- the request's texts (sec. 1.2)

# right after the sixth line (the one that starts "- Designs: ")
PRECEDENCE_LINE = ("- Precedence: where they differ, `todo/todo4.md` and rows 8 onward of the change log (the Project "
                   "document `claude/exp07_change_log.md`, section 3) take precedence over the two design files "
                   "above, which are not edited (todo4.md's decision 9).\n")
# right after the line that starts "- todo3: "
TODO4_LINE = ("- todo4: production (all groups of Figure A, the analysis checkpoints that Figure B uses, the auxiliary "
              "AdamW check and rule 13's added batches): [todo/todo4.md](todo/todo4.md) (approved 2026-12-25, v4). "
              "Not started.\n")


def undo_todo4_readme(text):
    """Commit 28's README from today's: the precedence note and the todo4 line taken out, each found exactly once."""
    for line in (PRECEDENCE_LINE, TODO4_LINE):
        assert text.count(line) == 1, line[:40]
        text = text.replace(line, "")
    return text


# ----------------------------------------------------------------------------- test 1: todo4.md

def test_01_todo4_md_is_the_approved_bytes():
    # the checks below are commit 29's (commit 37's results section is checked in tests/test_exp07_todo4_results.py)
    data = undo_todo4_results_todo4(TODO4.read_bytes().decode("utf-8")).encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_TODO4_SHA256
    assert len(data) == TODO4_TODO4_BYTES and data.count(b"\n") == TODO4_TODO4_LINES


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_the_two_todo4_lines_and_undoes_to_commit_28():
    # the checks below are commit 29's
    text = undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
        undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8"))))))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_README_SHA256 and len(text.splitlines()) == TODO4_README_LINES
    for line in (PRECEDENCE_LINE, TODO4_LINE):
        assert text.count(line) == 1, line[:40]
    # undone: every byte is commit 28's README
    before = undo_todo4_readme(text)
    assert sha(before) == TODO4_README_BEFORE_SHA256 and len(before.splitlines()) == TODO4_README_BEFORE_LINES
    with pytest.raises(AssertionError):
        undo_todo4_readme(before)


# ============================================================ from tests/test_exp07_part14a_rules.py (part 14a: todo3.md's results name todo4_items' input files)

R4 = _load("todo4_rules", "exp07_part14a_rules_todo4_rules")
I4 = R4.I4


def test_05_the_input_files_of_stages_2_and_3_are_todo3_md_results():
    text = (EXP / "todo" / "todo3.md").read_text()
    results = text[text.index("\n## 結果"):]
    for name in ("stage2_summary", "stage3_summary", "target", "common_tokens"):
        assert I4.INPUT_FILES[name]["sha256"] in results, name
        assert Path(I4.INPUT_FILES[name]["path"]).name in results, name
    assert sorted(I4.INPUT_FILES) == ["common_tokens", "cost_table", "stage2_summary", "stage3_summary", "target"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", x["sha256"]) for x in I4.INPUT_FILES.values())


# ============================================================ from tests/test_exp07_part14b_docs.py (part 14b: the README, notebook todo4)

PART14B_DOCS_NOTEBOOK = EXP / "notebooks" / "todo4_colab.ipynb"
PART14B_DOCS_M = _load("todo4_run", "exp07_todo4_run_tool")


# ----------------------------------------------------------------------------- the README (sec. 8)

PART14B_DOCS_README_SHA256 = "e4e85a59f57b2d2901992aa150c96e202a85422b071782f86e303e214c1f8af5"  # commit 31
PART14B_DOCS_README_LINES, PART14B_DOCS_README_BYTES = 76, 10_070
README_COMMIT30_SHA256 = "a5605739dd8a31611a2705e27f5828a0ecb50b05273acee51a19f4140574ebe9"
README_COMMIT30_LINES = 61
LINE8_OLD = ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
             'polar factor (SVD); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.\n')
LINE8_NEW = ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
             'polar factor (legend "MuonH, exact polar"; computed by ns_converged, the method stage 2 adopted: '
             'todo2.md, change log row 4); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.\n')
TOOLS14 = """
## Tools (part 14a)
- `exp07_group_rules.py`: a group's LR-point rules as pure functions (moved from `exp07_group.py`), with the stopping check (the point the adaptive rule selects within 1.03 times the least S of every point the group ran) and the first check (points 4 and 5 against stage 3's S, 0.85 to 1.15).
- `todo4_items.py`: production's groups (their `group.json`), group and run ids, the five input files with their SHA-256, the values taken from stages 2 and 3, a group process's inputs and the cost table's form.
- `todo4_rules.py`: production's judgements (the stopping check, rule 13, the 5% rule of the auxiliary runs), the cost rule and the Drive and disk limits as pure functions.
- `train_exp07.py` (part 14a): a non-finite input to line 1's polar factor ends the run as nonfinite, and the optional run key `common_step` writes the val row and checkpoint of rule X's common length and lets seed 2 run on past it until a stop version is below the target (end.json's `common`).
- `exp07_group.py` (part 14a): `polar_impl` in the run template, the stopping check, the resume from the two slots, rule X, the Drive estimate before each run, the S of a run that went non-finite after the target, run ids with every field, the first check, the auxiliary runs on seed 2 and the result in `state.json`.

## Tools (part 14b)
- `todo4_run.py`: the Colab tool of production (probe, session, setup, next, decide, ack, start, watch, stop, classify, drivecheck, finish-check): start's ordered checks (cost, trash, Drive's storageQuota, the local checkpoints and free disk, the input files) and the detached supervisor of one group process, which opens and closes the run ledgers from the group's records.
- `todo4_rules.py` (part 14b): the decisions (when each is due and its value), `next_step` (what production does next) and `group_units` (each group's units from the sessions).
- `exp07_todo4_check.py`: production's summary (groups, decisions, runs, units, Drive and trash readings, local deletions, W&B, drivecheck, pass criteria 1 to 5) from the records on Drive.
- `todo4_upload_wandb.py`: uploads production's runs and records to W&B (group `exp07-todo4`) and writes the W&B fields to the local ledger too.
- `notebooks/todo4_colab.ipynb`: the Colab notebook of production's A100 sessions and of the CPU runtime after them.
- Part 14b's fixes: `todo4_items.read_cost_table` takes any finite number of runs of at least 0 in a group row, and `exp07_group.py` writes one `process_end` row (with `ended_by`) as the last row of every exit after `process_start`.
"""


def undo_part14b_readme(text):
    """Commit 30's README from today's: the Tools sections of parts 14a and 14b taken off its end and line 8 put back,
    each found exactly once."""
    assert text.endswith(TOOLS14) and text.count(TOOLS14) == 1
    text = text[:-len(TOOLS14)]
    assert text.count(LINE8_NEW) == 1 and text.splitlines(keepends=True)[7] == LINE8_NEW
    return text.replace(LINE8_NEW, LINE8_OLD)


def test_17_the_readme_has_part_14b_in_its_two_places_and_undoes_to_commit_30():
    # the checks below are commit 31's
    text = undo_todo5_readme(undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
        undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8")))))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == PART14B_DOCS_README_SHA256
    assert len(text.splitlines()) == PART14B_DOCS_README_LINES and len(data) == PART14B_DOCS_README_BYTES
    lines = text.splitlines(keepends=True)
    assert lines[7] == LINE8_NEW and text.count(LINE8_NEW) == 1  # (1) line 8, as the request writes it
    assert LINE8_NEW == ('- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact '
                         'polar factor (legend "MuonH, exact polar"; computed by ns_converged, the method stage 2 '
                         'adopted: todo2.md, change log row 4); line 2 = no momentum, NS5; line 3 = Nesterov beta '
                         '0.95, NS5.\n')
    assert text.endswith(TOOLS14)  # (2) after the last line: a blank line, part 14a's section, a blank line, 14b's
    assert TOOLS14.startswith("\n## Tools (part 14a)\n") and TOOLS14.endswith(".\n")
    parts = TOOLS14[1:-1].split("\n\n")
    assert len(parts) == 2 and "\n\n" not in TOOLS14[1:-1].replace("\n\n## Tools (part 14b)", "")
    assert parts[0].splitlines()[0] == "## Tools (part 14a)" and parts[1].splitlines()[0] == "## Tools (part 14b)"
    a, b = parts[0].splitlines()[1:], parts[1].splitlines()[1:]
    assert [x.split(":")[0] for x in a] == ["- `exp07_group_rules.py`", "- `todo4_items.py`", "- `todo4_rules.py`",
                                            "- `train_exp07.py` (part 14a)", "- `exp07_group.py` (part 14a)"]
    assert [x.split(":")[0] for x in b] == ["- `todo4_run.py`", "- `todo4_rules.py` (part 14b)",
                                            "- `exp07_todo4_check.py`", "- `todo4_upload_wandb.py`",
                                            "- `notebooks/todo4_colab.ipynb`", "- Part 14b's fixes"]
    assert "\u2014" not in text  # no em dash
    before = undo_part14b_readme(text)
    assert sha(before) == README_COMMIT30_SHA256 and len(before.splitlines()) == README_COMMIT30_LINES
    assert before.count(LINE8_OLD) == 1 and "## Tools (part 14a)" not in before
    with pytest.raises(AssertionError):
        undo_part14b_readme(before)


# ----------------------------------------------------------------------------- the notebook (sec. 7)

PART14B_DOCS_SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-26T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", GROUP="l3_b524288", STOP_RUN_ID="exp07-todo4-x_a1", CLASSIFY_RUN_ID="exp07-todo4-x_a1",
              OLD_SESSION="20261226T140000Z")


def part14b_docs_steps_of(src):
    """The steps of a code cell, in order: todo4_run.py's arguments (from its !python lines and its subprocess lists)
    and the summary's and W&B's scripts by name."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo4_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: PART14B_DOCS_SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run\.py", "([\w-]+)"', line)
        if m:
            out.append([m.group(1)] + (["stopping_check", "--note", "the user's words"] if m.group(1) == "ack"
                                       else []))
        for script in ("exp07_todo4_check.py", "todo4_upload_wandb.py"):
            if TOOL + script in line:
                out.append([script])
    return out


def part14b_docs_sections(nb):
    """{section: [steps]} by the notebook's top headings (0, S, C, the unattended end of commit 32, the cells when
    needed)."""
    out, name = {}, None
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            for line in src.splitlines():
                if line.startswith("## 0.") or line.startswith("# S.") or line.startswith("# C.") \
                        or line.startswith("# 見ていなくてよいとき") or line.startswith("# 必要なときだけ"):
                    name = line.split()[1]
            out.setdefault(name, [])
            continue
        out.setdefault(name, []).extend(part14b_docs_steps_of(src))
    return out


def test_16_the_notebook_is_valid_its_commands_parse_and_its_cells_are_in_order():
    # the checks below are commit 32's (part 16's two C-1b cells are checked in tests/test_exp07_part16.py)
    text = undo_part16_notebook(PART14B_DOCS_NOTEBOOK.read_text(encoding="utf-8"))
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "A100"
    assert text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert "\u2014" not in text  # no em dash
    code = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            src = "".join(c["source"])
            code.append(src)
            for args in part14b_docs_steps_of(src):
                if args[0].endswith(".py"):
                    continue
                PART14B_DOCS_M.parse(args)  # argparse exits on a bad command
    sec = part14b_docs_sections(nb)
    assert list(sec) == [None, "0.", "S.", "C.", "見ていなくてよいとき（任意）", "必要なときだけ"]
    assert sec["0."] == [["probe"]]
    assert sec["S."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"], ["setup"], ["next"],
        ["decide"], ["ack", "stopping_check", "--note", "the user's words"],
        ["start", "l3_b524288", "--units-now", "90"], ["watch"], ["session", "end", "--units", "80"],
        ["finish-check"]]
    assert sec["C."] == [
        ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"], ["drivecheck"],
        ["todo4_upload_wandb.py"], ["exp07_todo4_check.py"], ["session", "end", "--units", "80"], ["finish-check"]]
    assert sec["見ていなくてよいとき（任意）"] == [["watch"], ["finish-check"]]
    assert sec["必要なときだけ"] == [
        ["stop", "--run-id", "exp07-todo4-x_a1"], ["classify", "--run-id", "exp07-todo4-x_a1"],
        ["session", "units", "--units", "90"], ["session", "purchase", "--units-added", "10"],
        ["session", "end", "--units", "90", "--session", "20261226T140000Z", "--from-other-runtime"]]
    cells = nb["cells"]
    md = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    # section 0: COMMIT empty, the mount, the Drive API's permission, the clone checked against COMMIT, torch, wandb
    c_at = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# C."))
    before = ["".join(c["source"]) for c in cells[:c_at] if c["cell_type"] == "code"]
    after = ["".join(c["source"]) for c in cells[c_at:] if c["cell_type"] == "code"]
    assert sum('COMMIT = ""' == t for t in before) == 1 and sum('COMMIT = ""' == t for t in after) == 1
    assert any('drive.mount("/content/drive")' in t for t in before) and any("auth.authenticate_user()" in t
                                                                             for t in before)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in before) == 1
    assert any("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in before)
    assert any("wandb==0.30.0" in t for t in before)
    # section C: no torch, no probe, no Drive API permission
    assert not any("torch" in t or " probe" in t or "authenticate_user" in t for t in after)
    assert any("wandb==0.30.0" in t for t in after)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in after) == 1
    # the inputs are empty: no example numbers (the user reads the units from Colab)
    for t in code:
        for name in ("UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED", "READ_AT", "GROUP", "ACK_NAME",
                     "ACK_NOTE", "STOP_RUN_ID", "CLASSIFY_RUN_ID", "OLD_SESSION"):
            for m in re.finditer(rf"^{name} = (.*)$", t, re.M):
                assert m.group(1) == '""', (name, m.group(1))
    # ack takes the user's words as one argument (a list, no shell)
    ack = [t for t in code if '"ack", ACK_NAME, "--note", ACK_NOTE' in t]
    assert len(ack) == 1 and "subprocess.run([sys.executable" in ack[0]
    # the stop signs are named in the cells that can show them
    joined = "\n".join(md)
    for sign in ("REFUSED:", "next: talk", "differs", "NOT OK", "next: ack", "ended_by exception"):
        assert sign in joined, sign
    start_md = next(t for t in md if t.startswith("## S-6."))
    assert "REFUSED:" in start_md and "340" in start_md and "10分" in start_md
    assert "differs" in next(t for t in md if t.startswith("## S-4."))
    assert "next: talk" in next(t for t in md if t.startswith("## S-3."))
    assert "NOT OK" in next(t for t in md if t.startswith("## S-9."))
    # the lost-runtime procedure: session end --from-other-runtime and classify
    lost = next(t for t in md if t.startswith("### 失われたランタイムから続ける手順"))
    assert "classify" in lost and "0節" in lost
    # the unmount and the runtime's end only after finish-check says OK
    for t in code:
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            assert "if FINISH_OK:" in t, t
    # the W&B key only in the child's environment
    wb = [t for t in code if "todo4_upload_wandb.py" in t]
    assert len(wb) == 1 and 'env["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")' in wb[0] and "env=env" in wb[0]
    assert ".replace(env[\"WANDB_API_KEY\"], \"<key>\")" in wb[0]
    assert not any(re.search(r"todo[123]_run\.py|todo[123]_upload_wandb|exp07_todo[123]_check", t) for t in code)


# ============================================================ from tests/test_exp07_part14b_fix.py (commit 32: notebook todo4's unattended section)

PART14B_FIX_NOTEBOOK = EXP / "notebooks" / "todo4_colab.ipynb"
TOOL4 = "/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py"


# ============================================================================= item 3 (sec. 2.3): the notebook

def unattended_cells():
    nb = json.loads(PART14B_FIX_NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    at = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# 見ていなくてよいとき")]
    need = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# 必要なときだけ")]
    c_at = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src[i].startswith("# C.")]
    assert len(at) == 1 and len(need) == 1 and len(c_at) == 1
    i = at[0]
    # right before "# 必要なときだけ": one markdown cell and one code cell, after section C
    assert c_at[0] < i and need[0] == i + 2 and cells[i + 1]["cell_type"] == "code"
    assert cells[i + 1]["outputs"] == [] and cells[i + 1]["execution_count"] is None
    return src[i], src[i + 1]


def test_03_a_the_unattended_section_says_when_and_what_follows():
    md, _ = unattended_cells()
    assert md.splitlines()[0] == "# 見ていなくてよいとき（任意）"
    for phrase in ("S-6で`start`した後に、S-7の`watch`のセルの代わりに実行してよい。",
                   "組のprocessが終わるまで`watch`を出し、終わったら`finish-check`を行い、`OK`ならDriveのmountを外してランタイムを切る。"
                   "`OK`でなければ何もしない。",
                   "次の組は始めない（次の`start`は、人が`next`を見てから）。",
                   "セッションの最後のユニットの読みはない",
                   "次のランタイムで0節を行った後、「必要なときだけ」の「失われたランタイムから続ける手順」のセル"
                   "（`session end --from-other-runtime`）でこのセッションを閉じてから、S-1を行う",
                   "そのセッションの1時間あたりのユニットは、接続の時間が分からないので書かれない",
                   "理由：組のprocessが終わった後も接続が続くと、A100のユニットが減り続け、その分がその組の実績に入るため。"):
        assert phrase in md, phrase
    assert "\u2014" not in md


def test_03_b_the_unattended_cell_runs_watch_and_finish_check_only_and_ends_the_runtime_only_on_ok():
    _, code = unattended_cells()
    tree = ast.parse(code)  # plain Python: no ! line
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.run"]
    assert [[ast.unparse(e) for e in c.args[0].elts] for c in calls] == [
        ["sys.executable", "'-u'", repr(TOOL4), "'watch'"], ["sys.executable", "'-u'", repr(TOOL4), "'finish-check'"]]
    assert "!" not in "".join(line[:1] for line in code.splitlines()) and code.count("todo4_run.py") == 2
    ifs = [n for n in tree.body if isinstance(n, ast.If)]
    assert len(ifs) == 1 and ast.unparse(ifs[0].test) == "FINISH_OK"
    body = ast.unparse(ast.Module(ifs[0].body, []))
    assert "drive.flush_and_unmount()" in body and "runtime.unassign()" in body
    others = [ast.unparse(n) for n in tree.body if n is not ifs[0]] + [ast.unparse(ast.Module(ifs[0].orelse, []))]
    assert not any("unmount" in t or "unassign" in t for t in others)
    ok = [n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "FINISH_OK"]
    assert len(ok) == 1 and ast.unparse(ok[0].value) == "r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == " \
                                                        "['OK']"
    order = [ast.unparse(n) for n in tree.body]
    assert order.index(ast.unparse(ok[0])) > max(i for i, t in enumerate(order) if "'finish-check'" in t)


@pytest.mark.parametrize("finish, done", [(("OK\n", 0), True), (("NOT OK: a ledger differs\n", 1), False),
                                          (("NOTE: x\nOK\n", 0), True), (("OK\nlater\n", 0), False),
                                          (("OK\n", 1), False)])
def test_03_c_the_unattended_cell_run_with_stand_ins(monkeypatch, capsys, finish, done):
    _, code = unattended_cells()
    asked, ended = [], []

    def run(args, **kw):
        asked.append(list(args[1:]))
        out, rc = ("the process has ended\n", 0) if args[-1] == "watch" else finish
        return SimpleNamespace(stdout=out, stderr="", returncode=rc)
    monkeypatch.setattr(subprocess, "run", run)
    colab = types.ModuleType("google.colab")
    colab.drive = SimpleNamespace(flush_and_unmount=lambda: ended.append("unmount"))
    colab.runtime = SimpleNamespace(unassign=lambda: ended.append("unassign"))
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    exec(compile(code, "unattended_cell", "exec"), {})
    assert asked == [["-u", TOOL4, "watch"], ["-u", TOOL4, "finish-check"]]
    assert ended == (["unmount", "unassign"] if done else [])
    if not done:
        assert "finish-check が OK でないので、mountを外さず、ランタイムも切らない" in capsys.readouterr().out


# ============================================================ from tests/test_exp07_todo5.py (commit 33: todo5.md as approved, the README)

TODO5 = EXP / "todo" / "todo5.md"
TODO5_SHA256 = "c54e00b080a976cc054413fe9be71aa3285f6549e141a4116128644d12d50e0f"  # the bytes the user approved
TODO5_BYTES, TODO5_LINES = 84_247, 466
TODO5_README_SHA256 = "6abd29fd0f7e697f977605ded06216b2c7effa040c52322fd02fed88aeb3de11"  # commit 33
TODO5_README_LINES = 77
TODO5_README_BEFORE_SHA256 = "e4e85a59f57b2d2901992aa150c96e202a85422b071782f86e303e214c1f8af5"  # commits 31 and 32
TODO5_README_BEFORE_LINES = 76


# ----------------------------------------------------------------------------- the request's text (sec. 1.2)

# right after the line that starts "- todo4: "
TODO5_LINE = ("- todo5: Figure B's estimates and the analysis tools of Figures A and B (estimates at every analysis "
              "checkpoint of the three lines' 262,144 seed 2 and seed 1 runs and of line 3's 65,536 seed 2 run, the "
              "appendix runs, Figure A's and Figure B's analysis, the files that Figures C and D read, and the "
              "sub-figure's measurement plan): [todo/todo5.md](todo/todo5.md) (approved 2026-12-26). Not started.\n")


def undo_todo5_readme(text):
    """Commit 32's README from today's: the todo5 line taken out, found exactly once."""
    assert text.count(TODO5_LINE) == 1
    return text.replace(TODO5_LINE, "")


# ----------------------------------------------------------------------------- test 1: todo5.md

def test_01_todo5_md_is_the_approved_bytes():
    data = undo_todo5_results_todo5(TODO5.read_bytes())
    assert hashlib.sha256(data).hexdigest() == TODO5_SHA256
    assert len(data) == TODO5_BYTES and data.count(b"\n") == TODO5_LINES


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_the_todo5_line_and_undoes_to_commit_32():
    # the checks below are commit 33's
    text = undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
        undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8"))))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO5_README_SHA256 and len(text.splitlines()) == TODO5_README_LINES
    assert text.count(TODO5_LINE) == 1
    lines = text.splitlines(keepends=True)
    at = lines.index(TODO5_LINE)
    assert lines[at - 1].startswith("- todo4: ") and lines[at + 1] == "\n"
    # undone: every byte is commit 32's README
    before = undo_todo5_readme(text)
    assert sha(before) == TODO5_README_BEFORE_SHA256 and len(before.splitlines()) == TODO5_README_BEFORE_LINES
    with pytest.raises(AssertionError):
        undo_todo5_readme(before)
    with pytest.raises(AssertionError):
        undo_todo5_readme(text + TODO5_LINE)


# ============================================================ from tests/test_exp07_part15b_docs.py (part 15b: the README, notebook todo5)

PART15B_DOCS_NOTEBOOK = EXP / "notebooks" / "todo5_colab.ipynb"
TOOLS5 = ("todo5_run.py", "exp07_todo5_check.py", "todo5_upload_wandb.py")


# ----------------------------------------------------------------------------- item 14: the README (sec. 6)

PART15B_DOCS_README_SHA256 = "6c50bb8d14c412407cb43638f16094daca0f51c058a4748a8fa9f5fb2103b848"  # commit 35
PART15B_DOCS_README_LINES, PART15B_DOCS_README_BYTES = 87, 11_767
README_COMMIT34_SHA256 = "6abd29fd0f7e697f977605ded06216b2c7effa040c52322fd02fed88aeb3de11"
README_COMMIT34_LINES = 77
TOOLS15 = """
## Tools (part 15)
- `todo5_items.py` (part 15a): todo5's runs (the required and appendix runs in their order), each run's checkpoints and the estimate plan.
- `todo5_estimate.py` (part 15a): F16, figb_estimate's estimate at many checkpoints in one process with one model, and the first check's comparison.
- `todo5_figa.py` (part 15a): Figure A's analysis, figure, captions and the files Figures C and D read.
- `todo5_figb.py` (part 15a): Figure B's analysis (windows, P1 and P2), figures, captions and the files Figures C and D read.
- `todo5_run.py`: todo5's Colab tool (sessions, setup, next, Figure A's analysis, the first GPU check, estimate processes under a supervisor with one retry, the cost checks against 340 and 50, Figure B's analysis, watch, stop, classify, drivecheck, finish-check and consult flags).
- `todo5_upload_wandb.py`: uploads todo5's records to W&B (group `exp07-todo5`) without any estimate value and writes the W&B fields back into the records.
- `exp07_todo5_check.py`: todo5's summary (pass criteria 1 to 9) from the records on Drive, with no value in its Markdown.
- `notebooks/todo5_colab.ipynb`: the Colab notebook of todo5's CPU runtimes (Figure A's and Figure B's analyses, drivecheck, W&B and the summary) and A100 sessions (the first check and the estimates).
"""


def undo_part15_readme(text):
    """Commit 34's README from today's: the part 15 section (with its line breaks) found exactly once and taken out."""
    assert text.count(TOOLS15) == 1
    return text.replace(TOOLS15, "", 1)


def test_14_the_readme_has_the_part_15_section_once_and_undoes_to_commit_34():
    # the checks below are commit 35's
    text = undo_part16_readme(undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(
        undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8")))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == PART15B_DOCS_README_SHA256
    assert len(text.splitlines()) == PART15B_DOCS_README_LINES and len(data) == PART15B_DOCS_README_BYTES
    assert text.count(TOOLS15) == 1 and text.endswith(TOOLS15)  # after the last Tools section, nothing after it
    assert text.count("## Tools (part 15)") == 1
    before = text[:-len(TOOLS15)]
    assert before.rstrip("\n").split("\n## ")[-1].startswith("Tools (part 14b)\n")
    lines = TOOLS15[1:-1].split("\n")
    assert lines[0] == "## Tools (part 15)"
    assert [x.split(":")[0] for x in lines[1:]] == [
        "- `todo5_items.py` (part 15a)", "- `todo5_estimate.py` (part 15a)", "- `todo5_figa.py` (part 15a)",
        "- `todo5_figb.py` (part 15a)", "- `todo5_run.py`", "- `todo5_upload_wandb.py`", "- `exp07_todo5_check.py`",
        "- `notebooks/todo5_colab.ipynb`"]
    for x in lines[1:]:  # one sentence each
        assert x.endswith(".") and ". " not in x, x
    assert "\u2014" not in text  # no em dash
    undone = undo_part15_readme(text)
    assert sha(undone) == README_COMMIT34_SHA256 and len(undone.splitlines()) == README_COMMIT34_LINES
    assert undone == before
    with pytest.raises(AssertionError):
        undo_part15_readme(undone)
    with pytest.raises(AssertionError):
        undo_part15_readme(text + TOOLS15)


# ----------------------------------------------------------------------------- item 13: the notebook (sec. 5)

# Test-only inputs for argparse; the notebook's own cells stay empty strings
PART15B_DOCS_SAMPLE = dict(UNITS_START="100", READ_AT="2026-12-26T09:00:00-05:00", UNITS_NOW="90", UNITS_END="80",
              UNITS_ADDED="10", RUN="l3_b262144_s2", STOP_PROCESS="20261226T150000Z",
              CLASSIFY_PROCESS="20261226T150000Z", OLD_SESSION="20261226T140000Z")
EMPTY = ("COMMIT", "UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED", "READ_AT", "RUN", "STOP_PROCESS",
         "CLASSIFY_PROCESS", "FLAG", "NOTE", "OLD_SESSION")
UNIT_NAMES = ("UNITS_START", "UNITS_NOW", "UNITS_END", "UNITS_ADDED")
SECRET_NOTE = "新しく上げたnotebookでは、Colabのシークレット `WANDB_API_KEY` の「ノートブックからのアクセス」をもう一度オンにしてから実行する"


def part15b_docs_steps_of(src):
    """The steps of a code cell, in order: todo5_run.py's arguments (from its !python lines and its subprocess lists)
    and the summary's and W&B's scripts by name."""
    out = []
    for line in src.splitlines():
        m = re.match(r"!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo5_run\.py (.*)$", line)
        if m:
            out.append(re.sub(r"\{(\w+)\}", lambda g: PART15B_DOCS_SAMPLE[g.group(1)], m.group(1)).split())
        m = re.search(r'"/content/optim-cbs/experiments/exp07_colab_abcd/todo5_run\.py", "([\w-]+)"', line)
        if m:
            out.append([m.group(1)] + (["flag_x", "--note", "the user's words"] if m.group(1) == "resolve" else []))
        for script in ("exp07_todo5_check.py", "todo5_upload_wandb.py"):
            if TOOL + script in line:
                out.append([script])
    return out


HEADS = ("## 0.", "# A.", "# S.", "# B1.", "# B2.", "# 見ていなくてよいとき", "# 必要なときだけ")


def part15b_docs_sections(cells):
    """{section: [(cell index, cell)]} by the notebook's top headings."""
    out, name = {}, None
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown":
            for line in "".join(c["source"]).splitlines():
                if line.startswith(HEADS):
                    name = line.split()[1]
        out.setdefault(name, []).append((i, c))
    return out


def src(c):
    return "".join(c["source"])


def test_13_the_notebook_is_valid_and_uses_only_todo5s_three_tools_in_order():
    R5 = _load("todo5_run", "exp07_todo5_run_tool")
    text = PART15B_DOCS_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert nb["nbformat"] == 4 and text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert "\u2014" not in text  # no em dash
    cells = nb["cells"]
    code = []
    for c in cells:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            code.append(src(c))
    # every command is one of the three tools', and todo5_run.py's arguments parse
    for t in code:
        for line in t.splitlines():
            if line.startswith("!"):
                assert (line.startswith("!python -m pip install ") or line.startswith('!python -c "import torch;')
                        or any(line.startswith(f"!python -u {TOOL}{x}") for x in TOOLS5)), line
            for path in re.findall(r"/content/optim-cbs/experiments/[\w/.-]+\.py", line):
                assert path in {TOOL + x for x in TOOLS5}, path
        for args in part15b_docs_steps_of(t):
            if args[0].endswith(".py"):
                continue
            R5.parse(args)  # argparse exits on a bad command
        assert not re.search(r"todo[1-4]_run\.py|todo[1-4]_upload_wandb|exp07_todo[1-4]_check|exp07_group\.py|"
                             r"train_exp07\.py|figb_estimate\.py|todo5_estimate\.py|todo5_fig[ab]\.py", t), t
    sec = {k: [x for _, c in v if c["cell_type"] == "code" for x in part15b_docs_steps_of(src(c))]
           for k, v in part15b_docs_sections(cells).items()}
    begin = ["session", "begin", "--units", "100", "--read-at", "2026-12-26T09:00:00-05:00"]
    end = ["session", "end", "--units", "80"]
    assert list(sec) == [None, "0.", "A.", "S.", "B1.", "B2.", "見ていなくてよいとき（任意）", "必要なときだけ"]
    assert sec[None] == [] and sec["0."] == [["probe"]]
    assert sec["A."] == [begin, ["setup", "--cpu"], ["next"], ["figa", "--units-now", "90"], end, ["finish-check"]]
    assert sec["S."] == [begin, begin + ["--appendix"], ["setup"], ["next"], ["first-check", "--units-now", "90"],
                         ["start", "l3_b262144_s2", "--units-now", "90"], ["watch"], end, ["finish-check"]]
    assert sec["B1."] == [begin, ["setup", "--cpu"], ["next"], ["figb", "--scope", "line3", "--units-now", "90"],
                          ["figb", "--scope", "all", "--units-now", "90"], end, ["finish-check"]]
    # B2: drivecheck, W&B, the summary, W&B (the summary uploaded)
    assert sec["B2."] == [begin, ["setup", "--cpu"], ["drivecheck"], ["todo5_upload_wandb.py"],
                          ["exp07_todo5_check.py"], ["todo5_upload_wandb.py"], end, ["finish-check"]]
    assert sec["見ていなくてよいとき（任意）"] == [["watch"], ["finish-check"]]
    assert sec["必要なときだけ"] == [
        ["stop", "--process", "20261226T150000Z"], ["classify", "--process", "20261226T150000Z"],
        ["resolve", "flag_x", "--note", "the user's words"], ["session", "units", "--units", "90"],
        ["session", "purchase", "--units-added", "10"],
        ["session", "end", "--units", "90", "--session", "20261226T140000Z", "--from-other-runtime"]]
    # section 0: one COMMIT, the mount, the Drive API's permission, the clone checked against COMMIT, the packages
    assert sum(t == 'COMMIT = ""' for t in code) == 1
    assert any('drive.mount("/content/drive")' in t for t in code) and any("auth.authenticate_user()" in t
                                                                           for t in code)
    assert sum('print("HEAD == COMMIT:", r.stdout.strip() == COMMIT)' in t for t in code) == 1
    assert sum("torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130" in t for t in code) == 1
    assert sum(t.strip() == "!python -m pip install wandb==0.30.0" for t in code) == 2  # A100 and CPU
    assert not any(re.search(r"pip install .*(numpy|matplotlib)", t) for t in code)  # their versions not pinned


def test_13_unit_cells_are_empty_and_their_explanations_give_no_example_number():
    cells = json.loads(PART15B_DOCS_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    seen = set()
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        t = src(c)
        for name in EMPTY:
            for m in re.finditer(rf"^{name} = (.*)$", t, re.M):
                assert m.group(1) == '""', (i, name, m.group(1))
                seen.add(name)
        if any(re.search(rf"^{n} = ", t, re.M) for n in UNIT_NAMES + ("READ_AT",)):
            j = i - 1
            while cells[j]["cell_type"] != "markdown":
                j -= 1
            md = src(cells[j])
            assert "例" not in md and "e.g." not in md and "for example" not in md, (i, md)
            assert not re.search(r"\d\s*(ユニット|units?\b)", md), (i, md)  # no number of units
            assert not re.search(r"(UNITS_\w+|READ_AT)`?\s*(=|に|:|：)\s*[`\"]?\d", md), (i, md)
            assert not re.search(r"\d{4}-\d{2}-\d{2}", md), (i, md)  # no example date for READ_AT
    assert seen == set(EMPTY)


def test_13_the_unmount_and_the_runtimes_end_only_after_finish_check_says_ok():
    cells = json.loads(PART15B_DOCS_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sec_of = {i: k for k, v in part15b_docs_sections(cells).items() for i, _ in v}
    ok_line = 'FINISH_OK = r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == ["OK"]'
    setters = []
    ends = 0
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        t = src(c)
        if "FINISH_OK =" in t:
            assert ok_line in t and f'"{TOOL}todo5_run.py", "finish-check"]' in t, t
            assert t.index('"finish-check"') < t.index(ok_line)
            setters.append(i)
        if "runtime.unassign()" in t or "flush_and_unmount" in t:
            ends += 1
            lines = t.splitlines()
            at = lines.index("if FINISH_OK:")
            for k, line in enumerate(lines):
                if "runtime.unassign()" in line or "flush_and_unmount" in line:
                    assert k > at and line.startswith("    "), t  # inside the if
            if ok_line in t:  # the unattended cell runs finish-check itself
                assert t.index(ok_line) < t.index("if FINISH_OK:")
            last = max(s for s in setters if s <= i)  # FINISH_OK from this section's own finish-check
            assert sec_of[last] == sec_of[i], (i, last)
            assert 'print("finish-check が OK でないので、mountを外さず、ランタイムも切らない")' in t
    assert ends == 5  # A, S, B1, B2 and the unattended section


def test_13_the_secret_note_comes_before_every_cell_that_reads_the_wandb_key():
    cells = json.loads(PART15B_DOCS_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    users = 0
    for i, c in enumerate(cells):
        t = src(c)
        if c["cell_type"] != "code" or "WANDB_API_KEY" not in t:
            continue
        users += 1
        assert cells[i - 1]["cell_type"] == "markdown" and SECRET_NOTE in src(cells[i - 1]), i
        # the key goes only into the child's environment and never onto the screen
        assert 'env["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")' in t and "env=env" in t
        assert '.replace(env["WANDB_API_KEY"], "<key>")' in t and "del env" in t
        assert TOOL + "todo5_upload_wandb.py" in t
    assert users == 2


# ============================================================ from tests/test_exp07_part16.py (part 16: notebook todo4's C-1b cells, the README)

PART16_NOTEBOOK = EXP / "notebooks" / "todo4_colab.ipynb"


# ----------------------------------------------------------------------------- the README and the notebook (sec. 2.3, 2.4)

PART16_README_SHA256 = "fc597292cd12868453f75dfd86bd9fe1892d0f806082feb3b324f9fd6ea80f08"  # commit 36
PART16_README_LINES, PART16_README_BYTES = 88, 11_932
README_COMMIT35_SHA256 = "6c50bb8d14c412407cb43638f16094daca0f51c058a4748a8fa9f5fb2103b848"
README_LINE = ("- `todo4_run.py` (part 16): `close-setup` closes a setup record left `running` by an interrupted setup as "
               "`interrupted`, from another VM than the one that wrote it.\n")
NOTEBOOK_COMMIT35_SHA256 = "75939af12b7b15ca4e820361271cc547cd181a87eb9994efd3adea240f4cdff3"
C1B_MD = """### C-1b. 中断したsetupの記録を閉じる（`status`が`running`のsetupの記録があるときだけ）
setupをCtrl+Cなどで途中で止めると、そのsetupの記録は`running`のまま残り、W&Bに上がらず、まとめの合格基準5を満たせない。別のVM（このCPUのランタイム）から、その記録を`interrupted`として閉じる。`RECORD`に記録の名前（例 `exp07-todo4-setup_a100_a2`）、`NOTE`に理由を入れてから実行する。今のVMが書いた記録は閉じない。正常なら `<名前>: closed as interrupted (...)` と出る。閉じる記録がなければ、このセルは飛ばす。"""
C1B_CODE = '''RECORD = ""
NOTE = ""
!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py close-setup --record "{RECORD}" --note "{NOTE}"'''
C1B_CELLS = [dict(cell_type="markdown", metadata={}, source=C1B_MD.splitlines(keepends=True)),
             dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                  source=C1B_CODE.splitlines(keepends=True))]


def undo_part16_readme(text):
    """Commit 35's README from today's: the close-setup line found exactly once and taken out."""
    assert text.count(README_LINE) == 1
    return text.replace(README_LINE, "", 1)


def undo_part16_notebook(text):
    """Commit 35's notebook (its text) from today's: the two C-1b cells, found once and next to each other, taken
    out."""
    nb = json.loads(text)
    at = [i for i, c in enumerate(nb["cells"]) if c in C1B_CELLS]
    assert len(at) == 2 and nb["cells"][at[0]:at[0] + 2] == C1B_CELLS
    del nb["cells"][at[0]:at[0] + 2]
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def test_06_the_notebook_has_the_two_cells_after_c1_and_every_other_cell_is_commit_35s():
    text = PART16_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert text == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    c1 = [i for i, t in enumerate(src) if t.startswith("### C-1. ")]
    assert len(c1) == 1
    i = c1[0]
    assert cells[i + 1]["cell_type"] == "code" and "todo4_run.py session begin " in src[i + 1]
    assert cells[i + 2:i + 4] == C1B_CELLS and src[i + 2:i + 4] == [C1B_MD, C1B_CODE]
    assert src[i + 4].startswith("### C-2. ")
    # without the two cells: commit 35's notebook byte for byte, so every other cell's source is as it was
    undone = undo_part16_notebook(text)
    assert sha(undone) == NOTEBOOK_COMMIT35_SHA256
    assert json.loads(undone)["cells"] == cells[:i + 2] + cells[i + 4:]
    with pytest.raises(AssertionError):
        undo_part16_notebook(undone)
    # the cell's command as the shell reads it, with a record and a note of several words
    M = _load("todo4_run", "exp07_todo4_run_tool")
    line = C1B_CODE.splitlines()[-1].replace("{RECORD}", RECORD).replace("{NOTE}", "stopped with Ctrl+C, 理由")
    argv = shlex.split(line.lstrip("!"))
    assert argv[:3] == ["python", "-u", "/content/optim-cbs/experiments/exp07_colab_abcd/todo4_run.py"]
    args = M.parse(argv[3:])
    assert (args.cmd, args.record, args.note) == ("close-setup", RECORD, "stopped with Ctrl+C, 理由")


def test_07_the_readme_has_the_close_setup_line_once_and_undoes_to_commit_35():
    # the checks below are commit 36's (commit 37's todo4 line is checked in tests/test_exp07_todo4_results.py)
    text = undo_todo4_results_readme(undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(
        undo_part19_readme(README.read_bytes().decode("utf-8"))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == PART16_README_SHA256
    assert len(text.splitlines()) == PART16_README_LINES and len(data) == PART16_README_BYTES
    lines = text.splitlines(keepends=True)
    i = lines.index(README_LINE)
    assert lines.count(README_LINE) == 1
    assert lines[i - 1].startswith("- `todo4_run.py`: the Colab tool of production (probe, session, setup, ")
    assert lines[i + 1].startswith("- `todo4_rules.py` (part 14b): ")
    assert "\u2014" not in text  # no em dash
    undone = undo_part16_readme(text)
    assert sha(undone) == README_COMMIT35_SHA256 and undone == "".join(lines[:i] + lines[i + 1:])
    with pytest.raises(AssertionError):
        undo_part16_readme(undone)


RECORD = "exp07-todo4-setup_a100_a2"


# ============================================================ from tests/test_exp07_todo4_results.py (commit 37: todo4.md's results, the README)

TODO4_RESULTS_TODO4_SHA256 = "6c941a968e66a4b80ac71deff5923d5614fe12c5c59457b2df87d3a0408c3316"  # commit 37
TODO4_RESULTS_TODO4_BYTES, TODO4_RESULTS_TODO4_LINES = 87_053, 437
TODO4_BEFORE_SHA256 = "7325775f5296418e07410eef626e882a8e73f37654616d3f8ea2ca6f115f9db7"  # the bytes the user approved
TODO4_BEFORE_BYTES, TODO4_BEFORE_LINES = 72_939, 341
# the approved file up to and including 「## 結果\n」 (everything but its last line)
HEADING = "\n## 結果\n"
PRE_SHA256 = "b0c889ca3609fc56dba4aeb6daa9175f9102b23f8800f0473525c37213fa5983"
PRE_BYTES, PRE_LINES = 72_909, 340
# the text alone, its last \n included
TODO4_RESULTS_RESULTS_SHA256 = "1e198b0d4fbc5e91ab457c0e4c4e38f1c39a076e0de9a144708845b4a489e9cf"
TODO4_RESULTS_RESULTS_BYTES, TODO4_RESULTS_RESULTS_LINES = 14_144, 97
TODO4_RESULTS_README_SHA256 = "ac5971a1b8ea20725da13f85f6bd91fdd14027fa4a872211b254304c0523af80"  # commit 37
TODO4_RESULTS_README_BYTES = 11_979
TODO4_RESULTS_README_BEFORE_SHA256 = "fc597292cd12868453f75dfd86bd9fe1892d0f806082feb3b324f9fd6ea80f08"  # commit 36
TODO4_RESULTS_README_BEFORE_BYTES = 11_932
TODO4_RESULTS_README_LINES = 88  # before and after


# ----------------------------------------------------------------------------- the request's texts (sec. 2.1, 2.2, 3)

TODO4_RESULTS_NOT_YET = "- （本番の後に書く）\n"  # todo4.md's last line as approved
TODO4_RESULTS_RESULTS = r"""- 判定（2026-12-27 09:24 EST）：合格基準1〜5をすべて満たした。まとめは`MyDrive/optim-cbs/exp07/todo4/check/todo4_20261227T142443Z.json`と`.md`（JSONは130,460 bytes、SHA-256 `f0ef97fb3cd76d8083c579bf803a95778215f598382fd98f281fa4a4037bebcf`。まとめを作ったコードはcommit 36 `35e6d95`）。下の値は、断りがなければ、このファイルの値である。セッションごとの出力は、プロジェクトの`claude/exp07_prod_log_2026-12-26.md`にある。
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
    assert text.count(TODO4_RESULTS_RESULTS) == 1
    return text.replace(TODO4_RESULTS_RESULTS, TODO4_RESULTS_NOT_YET)


def undo_todo4_results_readme(text):
    """Commit 36's README from today's: the todo4 line's end put back to Not started, found exactly once."""
    assert text.count(TODO4_LINE_NEW) == 1
    return text.replace(TODO4_LINE_NEW, TODO4_LINE_OLD)


# ----------------------------------------------------------------------------- test 1: todo4.md

def test_01_todo4_md_has_the_results_in_its_last_section_only():
    data = TODO4.read_bytes()
    text = data.decode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_RESULTS_TODO4_SHA256
    assert len(data) == TODO4_RESULTS_TODO4_BYTES and data.count(b"\n") == TODO4_RESULTS_TODO4_LINES and data.endswith(b"\n")
    # the text alone is the request's bytes; it takes everything from the line after 「## 結果」 to the end of the
    # file, which ends with one \n
    assert sha(TODO4_RESULTS_RESULTS) == TODO4_RESULTS_RESULTS_SHA256
    assert len(TODO4_RESULTS_RESULTS.encode("utf-8")) == TODO4_RESULTS_RESULTS_BYTES and TODO4_RESULTS_RESULTS.count("\n") == TODO4_RESULTS_RESULTS_LINES
    assert text.count(TODO4_RESULTS_RESULTS) == 1 and text.endswith(HEADING + TODO4_RESULTS_RESULTS) and text.count(HEADING) == 1
    assert "（本番の後に書く）" not in text
    lines = TODO4_RESULTS_RESULTS.splitlines()
    assert lines[0].startswith("- 判定（2026-12-27 09:24 EST）：") and lines[-1].endswith("W&Bへの記録はすべて通った。")
    assert TODO4_RESULTS_RESULTS.endswith("。\n") and not TODO4_RESULTS_RESULTS.endswith("\n\n")
    # undone: every byte is the approved file, whose last line was （本番の後に書く）
    before = undo_todo4_results_todo4(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO4_BEFORE_SHA256
    assert len(data0) == TODO4_BEFORE_BYTES and data0.count(b"\n") == TODO4_BEFORE_LINES
    assert before.endswith(HEADING + TODO4_RESULTS_NOT_YET)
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
    assert hashlib.sha256(part + TODO4_RESULTS_NOT_YET.encode("utf-8")).hexdigest() == TODO4_BEFORE_SHA256
    # and after it, only the results
    assert data[cut:] == TODO4_RESULTS_RESULTS.encode("utf-8")


# ----------------------------------------------------------------------------- test 3: the README

def test_03_readme_has_the_todo4_line_passed_and_undoes_to_commit_36():
    # the checks below are commit 37's
    text = undo_todo6_readme(undo_todo7_readme(undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8")))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_RESULTS_README_SHA256
    assert len(data) == TODO4_RESULTS_README_BYTES and len(text.splitlines()) == TODO4_RESULTS_README_LINES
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
    assert hashlib.sha256(data0).hexdigest() == TODO4_RESULTS_README_BEFORE_SHA256
    assert len(data0) == TODO4_RESULTS_README_BEFORE_BYTES and len(before.splitlines()) == TODO4_RESULTS_README_LINES
    changed = [(a, b) for a, b in zip(lines, before.splitlines(keepends=True)) if a != b]
    assert changed == [(TODO4_LINE_NEW, TODO4_LINE_OLD)]
    with pytest.raises(AssertionError):
        undo_todo4_results_readme(before)


# ============================================================ commit 39: todo6.md as approved, the README

TODO6 = EXP / "todo" / "todo6.md"
TODO6_SHA256 = "690ddd36a11812cfcbf3c14ee1f594c599bdf66b0a2f771c2658611d74ce2bb1"  # the bytes the user approved
TODO6_BYTES, TODO6_LINES = 62_959, 248
TODO6_README_SHA256 = "eceaf7a0ec8f90af7cc3cd5b302e1d37608672d192d0816e078d2c3e8f9ff4f7"  # commit 39
TODO6_README_BYTES, TODO6_README_LINES = 12_693, 89
TODO6_README_BEFORE_SHA256 = "ac5971a1b8ea20725da13f85f6bd91fdd14027fa4a872211b254304c0523af80"  # commits 37 and 38
TODO6_README_BEFORE_BYTES, TODO6_README_BEFORE_LINES = 11_979, 88


# ----------------------------------------------------------------------------- the request's texts (sec. 2)

# (a) the end of the status line (line 3)
TODO6_STATUS_OLD = "pilot stage 3 (todo3) was run on Colab Pro+ (an A100) and passed on 2026-12-25.\n"
TODO6_STATUS_NEW = ("pilot stage 3 (todo3) was run on Colab Pro+ (an A100) and passed on 2026-12-25; production (todo4) "
                    "was run on Colab Pro+ (A100 only) and passed on 2026-12-27.\n")
# (b) the end of the Designs line (line 6)
TODO6_DESIGNS_OLD = "(Figure B). Figures C and D are not designed yet.\n"
TODO6_DESIGNS_NEW = ("(Figure B). Figures C and D: their designs v3.1 (approved 2026-12-26) are the Project documents "
                     "`claude/exp07_figC_design_v3_1_2026-12-26.md` and `claude/exp07_figD_design_v3_1_2026-12-26.md`, "
                     "not files of this repository; where Figure C's pre-registration `todo/todo6.md` differs from its "
                     "design, todo6.md takes precedence.\n")
# (c) right after the line that starts "- todo5: "
TODO6_LINE = ("- todo6: Figure C's pre-registration (line 3's adaptive and token-proportional ramp runs against Figure "
              "A's fixed-batch frontier: the branch table, the interval gate, the dry run, the GPU tests on one GPU type "
              "(A100 or H100), the resume rule, the analysis and a cap of 8.5 hours of GPU work): "
              "[todo/todo6.md](todo/todo6.md) (approved 2026-12-27). Not started.\n")


def undo_todo6_readme(text):
    """Commit 38's README from today's: the status line's and the Designs line's ends put back and the todo6 line taken
    out, each found exactly once."""
    for part in (TODO6_STATUS_NEW, TODO6_DESIGNS_NEW, TODO6_LINE):
        assert text.count(part) == 1, part[:40]
    return (text.replace(TODO6_STATUS_NEW, TODO6_STATUS_OLD).replace(TODO6_DESIGNS_NEW, TODO6_DESIGNS_OLD)
            .replace(TODO6_LINE, ""))


# ----------------------------------------------------------------------------- test 1: todo6.md

def test_01_todo6_md_is_the_approved_bytes():
    data = TODO6.read_bytes()
    assert hashlib.sha256(data).hexdigest() == TODO6_SHA256
    assert len(data) == TODO6_BYTES and data.count(b"\n") == TODO6_LINES and data.endswith(b"\n")


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_todo6_in_its_three_places_and_undoes_to_commit_38():
    # the checks below are commit 39's
    text = undo_todo7_readme(undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8"))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO6_README_SHA256
    assert len(data) == TODO6_README_BYTES and len(text.splitlines()) == TODO6_README_LINES
    assert TODO6_STATUS_OLD not in text and TODO6_DESIGNS_OLD not in text
    lines = text.splitlines(keepends=True)
    at = lines.index(TODO6_LINE)
    assert lines.count(TODO6_LINE) == 1
    assert lines[at - 1].startswith("- todo5: ") and lines[at + 1] == "\n"
    assert "\u2014" not in text  # no em dash
    # undone: every byte is commit 38's README, and only the three places differ
    before = undo_todo6_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO6_README_BEFORE_SHA256
    assert len(data0) == TODO6_README_BEFORE_BYTES and len(before.splitlines()) == TODO6_README_BEFORE_LINES
    old = before.splitlines(keepends=True)
    rest = lines[:at] + lines[at + 1:]
    assert len(rest) == len(old)
    assert [i for i, (a, b) in enumerate(zip(rest, old)) if a != b] == [2, 5]  # lines 3 (Status) and 6 (Designs)
    assert rest[2].startswith("Status: ") and rest[2] == old[2].replace(TODO6_STATUS_OLD, TODO6_STATUS_NEW)
    assert rest[5].startswith("- Designs: ") and rest[5] == old[5].replace(TODO6_DESIGNS_OLD, TODO6_DESIGNS_NEW)
    with pytest.raises(AssertionError):
        undo_todo6_readme(before)


# ============================================================ commit 40: todo7.md as approved, the README

TODO7 = EXP / "todo" / "todo7.md"
TODO7_SHA256 = "dfe0137727398c4378385fd4f6fab9541db25859c2a03bca4268ac6158a7d614"  # the bytes the user approved
TODO7_BYTES, TODO7_LINES = 68_690, 257
TODO7_README_SHA256 = "1dc9cbc6f8029526985734be148aa9a6f5ece100a83ede3f3f0ef5e9d5fe936c"  # commit 40
TODO7_README_BYTES, TODO7_README_LINES = 13_249, 90
TODO7_README_BEFORE_SHA256 = "eceaf7a0ec8f90af7cc3cd5b302e1d37608672d192d0816e078d2c3e8f9ff4f7"  # commit 39
TODO7_README_BEFORE_BYTES, TODO7_README_BEFORE_LINES = 12_693, 89


# ----------------------------------------------------------------------------- the request's texts (sec. 2)

# (a) the end of the Designs line (line 6)
TODO7_DESIGNS_OLD = ("where Figure C's pre-registration `todo/todo6.md` differs from its design, todo6.md takes "
                     "precedence.\n")
TODO7_DESIGNS_NEW = ("where Figure C's pre-registration `todo/todo6.md` and Figure D's pre-registration "
                     "`todo/todo7.md` differ from their designs, todo6.md and todo7.md take precedence.\n")
# (b) the end of the Precedence line (line 7)
TODO7_PRECEDENCE_OLD = ("take precedence over the two design files above, which are not edited (todo4.md's "
                        "decision 9).\n")
TODO7_PRECEDENCE_NEW = ("take precedence over the design files of Figures A and B (`design/`), which are not edited "
                        "(todo4.md's decision 9).\n")
# (c) right after the line that starts "- todo6: "
TODO7_LINE = ("- todo7: Figure D's pre-registration (the exact local critical batch size at two checkpoints of line "
              "3's 262,144 seed 2 run, with the weights frozen and the momentum state rebuilt from independent batches "
              "for each beta and a 31-batch control: one GPU type (A100 or H100), the step-size and batch grids, the "
              "priority order, the resume rule, the tool checks, the analysis and a cap of 34 hours of GPU work): "
              "[todo/todo7.md](todo/todo7.md) (approved 2026-12-27). Not started.\n")


def undo_todo7_readme(text):
    """Commit 39's README from today's: the Designs line's and the Precedence line's ends put back and the todo7 line
    taken out, each found exactly once."""
    for part in (TODO7_DESIGNS_NEW, TODO7_PRECEDENCE_NEW, TODO7_LINE):
        assert text.count(part) == 1, part[:40]
    return (text.replace(TODO7_DESIGNS_NEW, TODO7_DESIGNS_OLD).replace(TODO7_PRECEDENCE_NEW, TODO7_PRECEDENCE_OLD)
            .replace(TODO7_LINE, ""))


# ----------------------------------------------------------------------------- test 1: todo7.md

def test_01_todo7_md_is_the_approved_bytes():
    data = TODO7.read_bytes()
    assert hashlib.sha256(data).hexdigest() == TODO7_SHA256
    assert len(data) == TODO7_BYTES and data.count(b"\n") == TODO7_LINES and data.endswith(b"\n")


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_todo7_in_its_three_places_and_undoes_to_commit_39():
    # the checks below are commit 40's
    text = undo_todo5_results_readme(undo_part19_readme(README.read_bytes().decode("utf-8")))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO7_README_SHA256
    assert len(data) == TODO7_README_BYTES and len(text.splitlines()) == TODO7_README_LINES
    assert TODO7_DESIGNS_OLD not in text and TODO7_PRECEDENCE_OLD not in text
    lines = text.splitlines(keepends=True)
    at = lines.index(TODO7_LINE)
    assert lines.count(TODO7_LINE) == 1
    assert lines[at - 1].startswith("- todo6: ") and lines[at + 1] == "\n"
    assert "\u2014" not in text  # no em dash
    # undone: every byte is commit 39's README, and only the three places differ
    before = undo_todo7_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO7_README_BEFORE_SHA256
    assert len(data0) == TODO7_README_BEFORE_BYTES and len(before.splitlines()) == TODO7_README_BEFORE_LINES
    old = before.splitlines(keepends=True)
    rest = lines[:at] + lines[at + 1:]
    assert len(rest) == len(old)
    assert [i for i, (a, b) in enumerate(zip(rest, old)) if a != b] == [5, 6]  # lines 6 (Designs) and 7 (Precedence)
    assert rest[5].startswith("- Designs: ") and rest[5] == old[5].replace(TODO7_DESIGNS_OLD, TODO7_DESIGNS_NEW)
    assert rest[6].startswith("- Precedence: ")
    assert rest[6] == old[6].replace(TODO7_PRECEDENCE_OLD, TODO7_PRECEDENCE_NEW)
    with pytest.raises(AssertionError):
        undo_todo7_readme(before)


# ============================================================ commit 41: todo5.md's results, the README

# todo5.md is the approved version's bytes (TODO5_SHA256) with the results section appended. That section holds
# production's and todo5's values, so it is checked by its SHA-256, bytes and lines only and is not copied here.
TODO5_RESULTS_TODO5_SHA256 = "b0ea8aa21190eba5136f41936866b86e638eac6d259347d317be9b7d77df5df4"  # as approved
TODO5_RESULTS_TODO5_BYTES, TODO5_RESULTS_TODO5_LINES = 108_870, 635
TODO5_RESULTS_APPENDED_SHA256 = "64e2f825ba7cb96bc21ce2b8a9af331ae179bc86957e99de1c02af07282eab60"
TODO5_RESULTS_APPENDED_BYTES, TODO5_RESULTS_APPENDED_LINES = 24_623, 169
TODO5_RESULTS_HEADING = "\n## 結果\n".encode("utf-8")  # the appended part's start
TODO5_RESULTS_README_SHA256 = "0ba7b79e34057d9df6a4dc2460c09000a4c6b8aee776f9c074a21f4433360c36"  # commit 41
TODO5_RESULTS_README_BYTES, TODO5_RESULTS_README_LINES = 13_469, 90
TODO5_RESULTS_README_BEFORE_SHA256 = "1dc9cbc6f8029526985734be148aa9a6f5ece100a83ede3f3f0ef5e9d5fe936c"  # commit 40
TODO5_RESULTS_README_BEFORE_BYTES, TODO5_RESULTS_README_BEFORE_LINES = 13_249, 90


# ----------------------------------------------------------------------------- the request's texts (sec. 2)

# (a) the end of the status line (line 3)
TODO5_RESULTS_STATUS_OLD = "production (todo4) was run on Colab Pro+ (A100 only) and passed on 2026-12-27.\n"
TODO5_RESULTS_STATUS_NEW = ("production (todo4) was run on Colab Pro+ (A100 only) and passed on 2026-12-27; Figure B's "
                            "estimates and the analysis of Figures A and B (todo5) were run on Colab Pro+ (an A100 for "
                            "the estimates, CPU runtimes for the analysis) and passed on 2026-12-27.\n")
# (b) the end of the line that starts "- todo5: "
TODO5_RESULTS_LINE_OLD = "[todo/todo5.md](todo/todo5.md) (approved 2026-12-26). Not started.\n"
TODO5_RESULTS_LINE_NEW = ("[todo/todo5.md](todo/todo5.md) (approved 2026-12-26). Passed on 2026-12-27 (the results are "
                          "in its last section).\n")


def undo_todo5_results_todo5(data):
    """The approved todo5.md (commit 33's bytes) from today's: the results section after them taken off. The values are
    taken before the asserts: a failed assert prints its operands, and the section must not be printed."""
    size, appended = len(data), data[TODO5_BYTES:]
    digest, starts = hashlib.sha256(appended).hexdigest(), appended.startswith(TODO5_RESULTS_HEADING)
    assert size == TODO5_RESULTS_TODO5_BYTES
    assert digest == TODO5_RESULTS_APPENDED_SHA256
    assert starts
    return data[:TODO5_BYTES]


def undo_todo5_results_readme(text):
    """Commit 40's README from today's: the status line's and the todo5 line's ends put back, each found exactly
    once."""
    for part in (TODO5_RESULTS_STATUS_NEW, TODO5_RESULTS_LINE_NEW):
        assert text.count(part) == 1, part[:40]
    return (text.replace(TODO5_RESULTS_STATUS_NEW, TODO5_RESULTS_STATUS_OLD)
            .replace(TODO5_RESULTS_LINE_NEW, TODO5_RESULTS_LINE_OLD))


# ----------------------------------------------------------------------------- test 1: todo5.md

def test_01_todo5_md_is_the_approved_bytes_with_the_results_appended():
    # the values are taken before the asserts, as in undo_todo5_results_todo5
    data = TODO5.read_bytes()
    digest, size, newlines = hashlib.sha256(data).hexdigest(), len(data), data.count(b"\n")
    ends, headings = data.endswith(b"\n"), data.count(TODO5_RESULTS_HEADING)
    added, added_lines = len(data[TODO5_BYTES:]), data[TODO5_BYTES:].count(b"\n")
    assert digest == TODO5_RESULTS_TODO5_SHA256
    assert (size, newlines) == (TODO5_RESULTS_TODO5_BYTES, TODO5_RESULTS_TODO5_LINES)
    assert ends and headings == 1
    assert (added, added_lines) == (TODO5_RESULTS_APPENDED_BYTES, TODO5_RESULTS_APPENDED_LINES)
    # undone: every byte is the approved version's
    before = undo_todo5_results_todo5(data)
    digest, size, newlines = hashlib.sha256(before).hexdigest(), len(before), before.count(b"\n")
    assert (digest, size, newlines) == (TODO5_SHA256, TODO5_BYTES, TODO5_LINES)
    with pytest.raises(AssertionError):
        undo_todo5_results_todo5(before)


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_todo5_passed_in_its_two_places_and_undoes_to_commit_40():
    text = undo_part19_readme(README.read_bytes().decode("utf-8"))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO5_RESULTS_README_SHA256
    assert len(data) == TODO5_RESULTS_README_BYTES and len(text.splitlines()) == TODO5_RESULTS_README_LINES
    assert TODO5_RESULTS_STATUS_OLD not in text and TODO5_RESULTS_LINE_OLD not in text
    assert "\u2014" not in text  # no em dash
    # undone: every byte is commit 40's README, and only the two lines differ
    before = undo_todo5_results_readme(text)
    data0 = before.encode("utf-8")
    assert hashlib.sha256(data0).hexdigest() == TODO5_RESULTS_README_BEFORE_SHA256
    assert len(data0) == TODO5_RESULTS_README_BEFORE_BYTES
    assert len(before.splitlines()) == TODO5_RESULTS_README_BEFORE_LINES
    new, old = text.splitlines(keepends=True), before.splitlines(keepends=True)
    assert len(new) == len(old)
    at = old.index(TODO5_LINE)
    assert [i for i, (a, b) in enumerate(zip(new, old)) if a != b] == [2, at]  # line 3 (Status) and the todo5 line
    assert new[2].startswith("Status: ")
    assert new[2] == old[2].replace(TODO5_RESULTS_STATUS_OLD, TODO5_RESULTS_STATUS_NEW)
    assert new[at].startswith("- todo5: ")
    assert new[at] == old[at].replace(TODO5_RESULTS_LINE_OLD, TODO5_RESULTS_LINE_NEW)
    with pytest.raises(AssertionError):
        undo_todo5_results_readme(before)


# ============================================================ commit 45: part 19b, the README's tools of parts 18 and 19
# The block added after the README's last line (an empty line and the 12 lines of "## Tools (parts 18 and 19)").

PART19_README_ADDED = "".join((
    '\n'
    '## Tools (parts 18 and 19)\n'
    "- `todo6_inputs.py` (part 18): reads the todo5 outputs that Figure C uses, through todo5's passed summary, checked against their manifests.\n"
    "- `todo6_rules.py` (part 18): Figure C's rules before the runs (the branch table, the scales, the LR fit, the decision functions, the dry run, the frontier sets, the model and the interval gate); its command gate writes gate.json.\n"
    "- `todo6_analysis.py` (part 18): Figure C's analysis after the runs (M1, M2, M4, M3, the descriptions, the figures and the captions' draft); its command is analyze.\n"
    '- `todo6_train.py` (part 19a): one Figure C run with a variable batch, its decision points and the resume rule (run and select).\n'
    "- `todo6_estimate.py` (part 19a): the decision-point estimator process (serve), figb_estimate's functions in todo5_estimate's order.\n"
    "- `todo6_plan.py` (part 19a): the runs' specs, their order and trials, the runs' summary for the analysis and the GPU work time.\n"
    "- `todo6_gputest.py` (part 19a): the GPU tests t1 to t4 before Figure C's first run.\n"
    "- `todo6_run.py`: todo6's Colab tool (sessions, setup, the GPU kind, the gate, the GPU tests, runs under a supervisor with the cap of 8.5 hours of GPU work, watch, stop, classify, release, the analysis, drivecheck, finish-check and consult flags).\n"
    "- `todo6_upload_wandb.py`: uploads todo6's records and runs to W&B (group `exp07-todo6`) and writes the W&B fields back into the records.\n"
    "- `exp07_todo6_check.py`: todo6's summary (pass criteria 1 to 7) from the records on Drive, with no value in its Markdown.\n"
    "- `notebooks/todo6_colab.ipynb`: the Colab notebook of todo6's CPU runtimes (the gate, the analysis, drivecheck, W&B and the summary) and GPU sessions (the GPU tests and the runs).\n"
))
PART19_README_SHA256 = "81e7b9623ff8ad159734bfdd6333c17d3f519f319f110600d0aaf3ce754cb7a4"
PART19_README_BYTES = 15199
PART19_README_LINES = 103
PART19_README_ADDED_SHA256 = "885e5789e647df7f2a87bfe232f66c351e5310ca6d4bab0b2b2a8b59a186be7c"
PART19_README_ADDED_BYTES = 1730
PART19_README_ADDED_LINES = 13
PART19_README_BEFORE_SHA256 = "0ba7b79e34057d9df6a4dc2460c09000a4c6b8aee776f9c074a21f4433360c36"
PART19_README_BEFORE_BYTES = 13469
PART19_README_BEFORE_LINES = 90


def undo_part19_readme(text):
    """Commit 44's README from today's: the added block taken off its end, found exactly once (else AssertionError)."""
    found = text.count(PART19_README_ADDED)
    at_end = text.endswith(PART19_README_ADDED)
    assert found == 1
    assert at_end
    return text[:-len(PART19_README_ADDED)]


def test_01_part19_readme_has_the_tools_block_once_at_its_end_and_undoes_to_commit_44():
    # the values are taken before the asserts, so a failing assert prints no document bytes
    data = README.read_bytes()
    text = data.decode("utf-8")
    digest, size, n_lines = hashlib.sha256(data).hexdigest(), len(data), len(text.splitlines())
    added = PART19_README_ADDED.encode("utf-8")
    added_facts = (hashlib.sha256(added).hexdigest(), len(added), PART19_README_ADDED.count("\n"))
    found, at_end, em_dash = text.count(PART19_README_ADDED), text.endswith(PART19_README_ADDED), "\u2014" in text
    before = undo_part19_readme(text)
    data0 = before.encode("utf-8")
    facts0 = (hashlib.sha256(data0).hexdigest(), len(data0), len(before.splitlines()))
    assert (digest, size, n_lines) == (PART19_README_SHA256, PART19_README_BYTES, PART19_README_LINES)
    assert added_facts == (PART19_README_ADDED_SHA256, PART19_README_ADDED_BYTES, PART19_README_ADDED_LINES)
    assert (found, at_end, em_dash) == (1, True, False)
    assert facts0 == (PART19_README_BEFORE_SHA256, PART19_README_BEFORE_BYTES, PART19_README_BEFORE_LINES)
    with pytest.raises(AssertionError):
        undo_part19_readme(before)
