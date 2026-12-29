"""exp07 part 17 (commit 38; change log row 37): tests/exp07_select_tests.py, which chooses the exp07 test files that a
change can affect. Text only: no torch, no GPU, no network. The rules are checked on a small made-up tree and, for the
choice of each test file, on this repository; git runs only in a temporary repository.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp07_select_tests as S  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
E = S.EXP
ALWAYS = {"test_exp07_docs", "test_exp07_select_tests"}

FILES = {
    f"{E}/train_exp07.py": "X = 1\n",
    f"{E}/todo4_run.py": "X = 1\n",
    f"{E}/todo5_items.py": '"""Read by todo5_lonely.py, says this docstring."""\nX = 1\n',
    f"{E}/todo5_figa.py": 'I5 = _load("todo5_items", "alias")\nMESSAGE = "see todo5.md, sec. 2"\n',
    f"{E}/todo5_run.py": 'import json\nCMD = ["python", f"{json}/todo5_figa.py"]\n',
    f"{E}/todo5_named.py": "X = 1\n",
    f"{E}/todo5_check.py": 'TEXT = (HERE / "todo" / "todo5.md").read_text()\nNB = "notebooks/todo4_colab.ipynb"\n',
    f"{E}/todo5_lonely.py": "X = 1\n",
    f"{E}/README.md": "", f"{E}/todo/todo4.md": "", f"{E}/todo/todo5.md": "", f"{E}/design/figA_v3.md": "",
    f"{E}/notebooks/todo4_colab.ipynb": "", f"{E}/notebooks/todo5_colab.ipynb": "", f"{E}/data/files.json": "",
    "tests/conftest.py": "", "tests/exp07_helper.py": "X = 1\n", "tests/exp07_select_tests.py": "X = 1\n",
    "tests/test_other.py": "", "pytest.ini": "", "scripts/train.py": "",
    # the three ways to refer to a module
    "tests/test_exp07_import.py": "import todo5_items as I\n",
    "tests/test_exp07_from.py": "def test_a():\n    from todo5_items import X\n",
    "tests/test_exp07_load.py": 'M = W._load("todo5_figa", "alias")\n',
    "tests/test_exp07_string.py": 'CMD = "道具はtodo5_run.pyの中"\n',
    "tests/test_exp07_whole.py": 'NAMES = ("todo5_named", "todo5_items_2")\n',
    # docstrings and bare strings name modules, but they do not count for modules
    "tests/test_exp07_doc.py": '"""todo5_items.py"""\n\n\ndef test_a():\n    """todo5_figa.py"""\n    "todo5_run.py"\n\n\n'
                               'class A:\n    """todo5_named"""\n',
    # a test file that reads another, and the documents
    "tests/test_exp07_world.py": 'M = _load("todo5_named", "a")\nTEXT = EXP / "todo" / "todo4.md"\n',
    "tests/test_exp07_uses_world.py": "from test_exp07_world import M\n",
    "tests/test_exp07_paths.py": 'A = "design/figA_v3.md"\nB = "notebooks/todo5_colab.ipynb"\nC = "README.mdの行"\n',
    "tests/test_exp07_docstring.py": '"""The bytes of todo4.md."""\n',
    "tests/test_exp07_checks.py": 'K = _load("todo5_check", "a")\n',
    "tests/test_exp07_docs.py": 'README_LINE = "- `todo5_lonely.py`: a tool."\n',
    "tests/test_exp07_frozen.py": 'T = _load("train_exp07", "a")\n',
}


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    write(tmp_path, FILES)
    return tmp_path


def short(names):
    return {n.removeprefix("test_exp07_") for n in names}


def run(capsys, root, *argv):
    """(exit code, the output's lines, "ALL" or the set of the chosen test files' short names)."""
    code = S.main(list(argv), root=root)
    lines = capsys.readouterr().out.splitlines()
    if code == 0 and "ALL" in lines:
        assert lines[-2:] == ["ALL", "python -m pytest -q tests/test_exp07_*.py"]
        return code, lines, "ALL"
    chosen = [x.strip() for x in lines if x.startswith("  tests/")]
    if code == 0:
        assert lines[-1] == "python -m pytest -q " + " ".join(chosen)
        assert {Path(x).stem for x in chosen} >= ALWAYS
    return code, lines, short({Path(x).stem for x in chosen} - ALWAYS)


# ----------------------------------------------------------------------------- 1: the dependencies

def test_01_a_the_three_ways_to_refer_to_a_module_and_the_closure(root):
    tree = S.Tree(root)
    assert tree.refs["test_exp07_import"] == {"todo5_items"} == tree.refs["test_exp07_from"]
    assert tree.refs["test_exp07_load"] == {"todo5_figa"}
    assert tree.refs["test_exp07_string"] == {"todo5_run"}  # Japanese text on both sides
    assert tree.refs["test_exp07_whole"] == {"todo5_named"}  # the whole string, not a part of a longer name
    assert tree.refs["todo5_run"] == {"todo5_figa"}  # the constant part of an f-string
    assert tree.closures["test_exp07_string"] == {"test_exp07_string", "todo5_run", "todo5_figa", "todo5_items"}
    assert short(tree.tests_of_module("todo5_items")) == {"import", "from", "load", "string"}


def test_01_b_docstrings_and_bare_strings_do_not_refer_to_modules(root):
    tree = S.Tree(root)
    assert tree.refs["test_exp07_doc"] == set() == tree.refs["todo5_items"]
    assert tree.closures["test_exp07_doc"] == {"test_exp07_doc"}


def test_01_c_a_test_file_that_reads_another_takes_its_modules_and_documents(root):
    tree = S.Tree(root)
    assert tree.closures["test_exp07_uses_world"] == {"test_exp07_uses_world", "test_exp07_world", "todo5_named"}
    assert short(tree.tests_of_module("test_exp07_world")) == {"world", "uses_world"}
    assert short(tree.tests_of_document("todo/todo4.md")) == {"world", "uses_world", "docstring"}


def test_01_d_the_documents_of_a_test_file(root):
    tree = S.Tree(root)
    for rel in ("design/figA_v3.md", "README.md"):
        assert short(tree.tests_of_document(rel)) == {"paths"}, rel
    assert short(tree.tests_of_document("notebooks/todo5_colab.ipynb")) == {"paths"}
    # a tool's string that is the document's name or path counts; todo5_figa's message, which only mentions it, does not
    assert short(tree.tests_of_document("todo/todo5.md")) == {"checks"}
    assert short(tree.tests_of_document("notebooks/todo4_colab.ipynb")) == {"checks"}


# ----------------------------------------------------------------------------- 2: the classes

@pytest.mark.parametrize("path, words", [
    (f"{E}/train_exp07.py", "行37"),
    (f"{E}/todo4_run.py", "行37"),
    ("tests/conftest.py", S.WHOLE_SUITE),
    ("pytest.ini", S.WHOLE_SUITE),
    ("tests/exp07_helper.py", "補助"),
    ("tests/exp07_select_tests.py", "この道具自身"),
    (f"{E}/todo5_gone.py", "消された"),
    (f"{E}/todo/gone.md", "消された"),
    ("tests/test_exp07_gone.py", "消された"),
    ("scripts/train.py", S.WHOLE_SUITE),
    ("tests/test_other.py", S.WHOLE_SUITE),
    ("../elsewhere.py", S.WHOLE_SUITE),
    (f"{E}/data/files.json", "どの分類にも当たらない"),
])
def test_02_a_all_and_its_reasons(capsys, root, path, words):
    code, lines, chosen = run(capsys, root, "--files", path)
    assert code == 0 and chosen == "ALL"
    assert lines[0].startswith(f"[ALL] {path}: ") and words in lines[0]
    assert (S.WHOLE_SUITE in lines[0]) == (words == S.WHOLE_SUITE)


def test_02_b_a_module_a_test_and_a_document(capsys, root):
    assert run(capsys, root, "--files", f"{E}/todo5_figa.py")[2] == {"load", "string"}
    assert run(capsys, root, "--files", "tests/test_exp07_world.py")[2] == {"world", "uses_world"}
    code, lines, chosen = run(capsys, root, "--files", f"./{E}/README.md", str(root / E / "todo5_named.py"))
    assert chosen == {"paths", "whole", "world", "uses_world"}
    assert [x.split(":")[0] for x in lines[:2]] == [f"[文書] {E}/README.md", f"[モジュール] {E}/todo5_named.py"]
    # one ALL makes the whole answer ALL
    assert run(capsys, root, "--files", f"{E}/README.md", f"{E}/train_exp07.py")[2] == "ALL"


def test_02_c_a_module_without_a_test_is_a_warning_and_not_all(capsys, root):
    code, lines, chosen = run(capsys, root, "--files", f"{E}/todo5_lonely.py")
    assert code == 0 and chosen == set()
    assert lines[1] == "  警告: このモジュールを確かめるテストがない"  # test_exp07_docs.py only quotes its README line


def test_02_d_a_file_that_cannot_be_parsed_gives_all(capsys, root):
    (root / E / "todo5_items.py").write_text("def broken(:\n", encoding="utf-8")
    code, lines, chosen = run(capsys, root, "--files", f"{E}/README.md")
    assert code == 0 and chosen == "ALL" and "読めない" in lines[0]


def test_02_e_the_frozen_list_names_files_of_the_folder():
    names = {p.name for p in (REPO / E).glob("*.py")}
    assert set(S.FROZEN) <= names
    for prefix in S.FROZEN_PREFIXES:
        assert any(n.startswith(prefix) for n in names), prefix
    assert sorted(n for n in names if not S.frozen(n)) == sorted(
        ["exp07_todo5_check.py", "exp07_todo6_check.py", "todo6_analysis.py", "todo6_estimate.py",
         "todo6_gputest.py", "todo6_inputs.py", "todo6_plan.py", "todo6_rules.py", "todo6_run.py", "todo6_train.py",
         "todo6_upload_wandb.py", "todo7_analysis.py", "todo7_compute.py", "todo7_estimates.py", "todo7_inputs.py",
         "todo7_records.py", "todo7_rules.py"]
        + [n for n in names if n.startswith("todo5_")])


# ----------------------------------------------------------------------------- git: --base

def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True,
                   capture_output=True)


def test_02_f_base_takes_the_commits_the_working_tree_the_index_and_untracked_files(capsys, root):
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "tag", "base")
    assert run(capsys, root, "--base", "base")[1][0] == "変えたファイルはない。"
    write(root, {f"{E}/todo5_named.py": "X = 2\n"})
    git(root, "commit", "-q", "-a", "-m", "change")
    write(root, {f"{E}/README.md": "changed\n", f"{E}/todo/新しい.md": "", f"{E}/todo5_new/a.py": ""})
    write(root, {f"{E}/todo5_figa.py": "X = 1\n"})
    git(root, "add", f"{E}/todo5_figa.py")
    assert S.changed_files(root, "base") == sorted([f"{E}/todo5_named.py", f"{E}/README.md", f"{E}/todo/新しい.md",
                                                    f"{E}/todo5_new/a.py", f"{E}/todo5_figa.py"])
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "more")
    git(root, "tag", "more")
    git(root, "mv", f"{E}/todo5_lonely.py", f"{E}/todo5_moved.py")
    for committed in (False, True):  # a rename is its old path, now gone, and its new one
        if committed:
            git(root, "commit", "-q", "-m", "rename")
        code, lines, chosen = run(capsys, root, "--base", "more")
        assert chosen == "ALL" and len([x for x in lines if x.startswith("[")]) == 2
        assert f"[ALL] {E}/todo5_lonely.py: 消されたか、名前が変わったファイル" in lines


def test_02_g_a_git_failure_exits_2_and_says_to_run_everything(capsys, root):
    git(root, "init", "-q")
    code, lines, _ = run(capsys, root, "--base", "no-such-ref")
    assert code == 2 and lines[0].startswith("git が失敗した: ") and "no-such-ref" in lines[0]
    assert "全部を走らせる" in lines[1] and lines[-1] == "python -m pytest -q tests/test_exp07_*.py"


# ----------------------------------------------------------------------------- 3 and 4: this repository

@pytest.fixture(scope="module")
def repo_tree():
    return S.Tree(REPO)


def chosen_by(tree, path):
    kind, _, tests, _ = S.classify(tree, path)
    return set(tree.tests) if kind == "ALL" else set(tests)


def test_03_every_test_file_is_chosen_by_a_file_or_document_it_refers_to(repo_tree):
    docs = [p.relative_to(REPO).as_posix() for p in
            [REPO / E / "README.md", *(REPO / E).glob("todo/*.md"), *(REPO / E).glob("design/*"),
             *(REPO / E).glob("notebooks/*.ipynb")]]
    by_document = set().union(*(chosen_by(repo_tree, d) for d in docs))
    tools = {p.stem for p in (REPO / E).glob("*.py")}
    for t in repo_tree.tests:
        # its own tools: ALL would otherwise choose a file that depends on nothing
        own = [m for m in repo_tree.closures[t] & tools if t in chosen_by(repo_tree, f"{E}/{m}.py")]
        assert own or t in by_document, t


def test_04_a_tool_that_a_test_file_imports_or_loads_chooses_it(repo_tree):
    """The direct imports and _load calls are found here by a plain text search, not by the tool's own reading."""
    pairs = 0
    for t in repo_tree.tests:
        if t == "test_exp07_select_tests":  # its made-up files stand in strings
            continue
        text = (REPO / "tests" / f"{t}.py").read_text(encoding="utf-8")
        found = set(re.findall(r"load\(\s*[\"'](\w+)[\"']", text))
        found |= set(re.findall(r"^\s*(?:from|import) (\w+)", text, re.M))
        for m in found & set(repo_tree.modules):
            path = repo_tree.modules[m].relative_to(REPO).as_posix()
            if S.classify(repo_tree, path)[0] != "ALL":
                assert t in chosen_by(repo_tree, path), (t, m)
                pairs += 1
    assert pairs >= 20


# ----------------------------------------------------------------------------- 5: the test files that list the folder

LIST_ATTRS = {"glob", "rglob", "iterdir"}
OS_LISTS = {"listdir", "walk", "scandir"}


def names_of_the_folder(tree):
    """The names bound anywhere in a module to a path of the exp07 folder: an expression with a string that holds
    exp07_colab_abcd, an attribute EXP (the tool's constant and the worlds'), or another such name. A temporary
    folder's path never has them, so a listing of it is not counted."""
    bound, assigns = set(), [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value]
    while True:
        new = {t.id for n in assigns if of_the_folder(n.value, bound)
               for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)} - bound
        if not new:
            return bound
        bound |= new


def of_the_folder(expr, bound):
    return any((isinstance(x, ast.Constant) and isinstance(x.value, str) and "exp07_colab_abcd" in x.value)
               or (isinstance(x, ast.Attribute) and x.attr == "EXP") or (isinstance(x, ast.Name) and x.id in bound)
               for x in ast.walk(expr))


def folder_listings(text):
    """The calls of a test file that list the exp07 folder: <path>.glob/rglob/iterdir(), os.listdir/walk/scandir(<path>)
    with a path of names_of_the_folder, and any call with the string ls-files (git ls-files)."""
    tree = ast.parse(text)
    bound, out = names_of_the_folder(tree), []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f, target = n.func, None
        if isinstance(f, ast.Attribute) and f.attr in LIST_ATTRS:
            target = f.value
        elif isinstance(f, ast.Attribute) and f.attr in OS_LISTS and isinstance(f.value, ast.Name) and f.value.id == "os":
            target = n.args[0] if n.args else None
        if (target is not None and of_the_folder(target, bound)) or \
                any(isinstance(x, ast.Constant) and x.value == "ls-files" for x in ast.walk(n)):
            out.append(ast.unparse(n))
    return out


def test_05_a_the_listing_finder_tells_the_folder_from_a_temporary_one():
    text = ('EXP = REPO / "experiments" / "exp07_colab_abcd"\nE = S.EXP\nNB = EXP / "notebooks"\n'
            'def f(tmp_path, env):\n    d = EXP / "todo"\n    a = sorted(EXP.glob("*.py"))\n    b = list(d.iterdir())\n'
            '    c = (REPO / E).rglob("*")\n    e = os.listdir(NB)\n    g = subprocess.run(["git", "ls-files"])\n'
            '    h = tmp_path.glob("*.py")\n    i = list(env.drive.iterdir())\n    j = os.listdir(tmp_path)\n')
    assert sorted(folder_listings(text)) == sorted(["EXP.glob('*.py')", "d.iterdir()", "(REPO / E).rglob('*')",
                                                    "os.listdir(NB)", "subprocess.run(['git', 'ls-files'])"])


def test_05_b_every_test_file_that_lists_the_folder_is_in_listing():
    """test_exp07_docs.py is not read here (sec. 1.3 of the part 19c request); it runs at every change (ALWAYS)."""
    found = {}
    for p in sorted((REPO / "tests").glob("test_exp07_*.py")):
        if p.name != "test_exp07_docs.py":
            calls = folder_listings(p.read_text(encoding="utf-8"))
            if calls:
                found[f"tests/{p.name}"] = calls
    assert sorted(found) == sorted(t for t, _ in S.LISTING), found
    assert "tests/test_exp07_part8.py" in found  # test_8a_3, which commit 44 did not choose


def test_05_c_kinds():
    assert S.kind_matches("todo6_train.py", "*.py") and not S.kind_matches("todo/x.py", "*.py")
    assert S.kind_matches("notebooks/a.ipynb", "notebooks/*.ipynb") and not S.kind_matches("data/a.json", "design/*")
    assert S.listing_tests("todo6_new.py") == ["test_exp07_part8", "test_exp07_select_tests"]
    assert S.listing_tests("todo/todo9.md") == ["test_exp07_select_tests"]


def test_05_d_a_new_tool_chooses_the_files_that_list_the_folder(capsys, root):
    write(root, {"tests/test_exp07_part8.py": 'EXP = REPO / "experiments" / "exp07_colab_abcd"\n'
                                              'NAMES = sorted(EXP.glob("*.py"))\n'})
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "tag", "base")
    write(root, {f"{E}/todo6_new.py": "X = 1\n"})  # untracked: nothing imports it
    code, lines, chosen = run(capsys, root, "--base", "base")
    assert code == 0 and chosen == {"part8"}
    assert lines[0].startswith(f"[モジュール] {E}/todo6_new.py: ") and lines[1] == "  警告: このモジュールを確かめるテストがない"


def test_05_e_in_this_repository_a_tool_of_figure_c_chooses_part8(capsys):
    code, lines, chosen = run(capsys, REPO, "--files", f"{E}/todo6_train.py")
    assert code == 0 and chosen != "ALL" and "part8" in chosen
