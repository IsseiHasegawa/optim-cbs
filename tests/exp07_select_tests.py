"""Chooses the exp07 test files that a change can affect (part 17; change log row 37): the tests of the frozen code need
not run again while that code does not change. Standard library only; it reads the files' text and runs none of them.

From the repository's root:
    python tests/exp07_select_tests.py [--base <ref> | --files <path> ...]
--base takes `git diff --name-only <ref>...HEAD` together with the changes of the working tree and the index, untracked
files included; the default is --base origin/feat/exp07-colab-abcd. --files takes the paths given (from the root) and
does not use git.

It prints each changed file's class and reason, then ALL or the chosen files, then the pytest command to paste. Exit
code 0; 2 when git fails, and then every exp07 test has to run.

How the dependencies are read (statically). A file refers to a module of the exp07 folder or of tests/ (test_exp07_*.py,
exp07_*.py) by importing it, by a call of a function whose name ends in "load" with the module's name as the first
argument, or by a string, docstrings aside, that is the module's name or holds "<name>.py". A test file depends on
everything reached from it this way. It refers to a document (README.md, todo/*.md, design/*, notebooks/*.ipynb) when
the document's file name stands in one of its strings, docstrings included, or in those of a test file it depends on;
and when a tool it depends on has a string that is exactly the document's name or path (exp07_todo5_check.py reads
todo5.md so). A name put together at run time is not seen.

A test file that lists the exp07 folder (glob, rglob, iterdir, os.listdir, os.walk, git ls-files) reads files it does
not name, so the reading above cannot link them to it: LISTING names those test files with the kinds of file each
lists, and a file of such a kind added or changed chooses them (part 19c, sec. 3; commit 44 missed
tests/test_exp07_part8.py::test_8a_3 so). tests/test_exp07_select_tests.py checks that LISTING has every such test
file. A removed file gives ALL anyway.

When in doubt it chooses more: a file with no rule of its own gives ALL.
"""
import argparse
import ast
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = "experiments/exp07_colab_abcd"
DEFAULT_BASE = "origin/feat/exp07-colab-abcd"

# Change log row 37: the code that stays as it is, or that the finished stages ran with. A change to it needs every
# exp07 test.
FROZEN = ("train_exp07.py", "figb_estimate.py", "figb_probe.py", "exp07_common.py", "exp07_group.py",
          "exp07_group_rules.py", "exp07_todo1_check.py", "exp07_todo2_check.py", "exp07_todo3_check.py",
          "exp07_todo4_check.py")
FROZEN_PREFIXES = ("todo1_", "todo2_", "todo3_", "todo4_")

ALWAYS = ("tests/test_exp07_docs.py", "tests/test_exp07_select_tests.py")  # fast

# The test files that list the exp07 folder, with the kinds (paths in the folder, one "*" per name) of file they list.
LISTING = (
    ("tests/test_exp07_part8.py", ("*.py",)),  # test_8a_3: the torch.cuda.reset_ calls of every tool
    ("tests/test_exp07_select_tests.py", ("*.py", "README.md", "todo/*.md", "design/*", "notebooks/*.ipynb")),
)
RUN_ALL = "python -m pytest -q tests/test_exp07_*.py"
WHOLE_SUITE = "テスト全体も走らせる（行20の(c)の(1)）"

# ASCII word characters only: in Japanese text a name often stands with no space around it.
PY_NAME = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\.py(?![A-Za-z0-9_])")


class GitError(Exception):
    pass


# ----------------------------------------------------------------------------- the dependencies

class Source:
    """One file's strings, imports and *load calls."""

    def __init__(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bare = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
        self.imports, self.loads, self.strings, self.docstrings = set(), set(), [], []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                self.imports |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                self.imports.add((n.module or "").split(".")[0])
            elif isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant):
                func = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
                if func.endswith("load") and isinstance(n.args[0].value, str):
                    self.loads.add(n.args[0].value)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                (self.docstrings if id(n) in bare else self.strings).append(n.value)

    def names(self):
        named = {m for s in self.strings for m in PY_NAME.findall(s)}
        return self.imports | self.loads | named | set(self.strings)


class Tree:
    """The modules under `root` and what each test file depends on."""

    def __init__(self, root):
        self.root = Path(root)
        tests = sorted((self.root / "tests").glob("test_exp07_*.py"))
        paths = [*sorted((self.root / EXP).glob("*.py")), *tests, *sorted((self.root / "tests").glob("exp07_*.py"))]
        self.modules = {p.stem: p for p in paths}
        self.tests = [p.stem for p in tests]
        self.sources = {name: Source(p) for name, p in self.modules.items()}
        self.refs = {name: s.names() & set(self.modules) for name, s in self.sources.items()}
        self.closures = {t: self.closure(t) for t in self.tests}

    def closure(self, name):
        seen, todo = set(), [name]
        while todo:
            k = todo.pop()
            if k not in seen:
                seen.add(k)
                todo += self.refs[k]
        return seen

    def tests_of_module(self, name):
        return [t for t in self.tests if name in self.closures[t]]

    def listing(self, rel):
        """The test files of LISTING in this tree that list a file like `rel` (a path in the exp07 folder)."""
        return set(listing_tests(rel)) & set(self.tests)

    def tests_of_document(self, rel):
        """The test files that refer to the document `rel` (its path in the exp07 folder)."""
        base = rel.split("/")[-1]
        word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(base)}(?![A-Za-z0-9_])")
        names = {base, rel, f"{EXP}/{rel}"}
        hit = {k for k, s in self.sources.items()
               if (any(word.search(x) for x in s.strings + s.docstrings) if k in self.closures
                   else names & set(s.strings))}
        return [t for t in self.tests if self.closures[t] & hit]


# ----------------------------------------------------------------------------- the classes

def frozen(name):
    return name in FROZEN or (name.startswith(FROZEN_PREFIXES) and name.endswith(".py"))


def kind_matches(rel, kind):
    """`rel` (a path in the exp07 folder) is of `kind`: as many parts, each matching ("*" does not cross a "/")."""
    a, b = rel.split("/"), kind.split("/")
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def listing_tests(rel):
    """The test modules of LISTING that list a file like `rel`."""
    return [Path(t).stem for t, kinds in LISTING if any(kind_matches(rel, k) for k in kinds)]


def classify(tree, path):
    """(class, reason, chosen test modules, warning or None) of one changed file; class "ALL" has no list."""
    folder, _, name = path.rpartition("/")
    if path in ("tests/conftest.py", "pytest.ini"):
        return "ALL", f"どのテストにも効く設定。{WHOLE_SUITE}", [], None
    if folder == "tests" and name.startswith("exp07_") and name.endswith(".py"):
        return "ALL", "テストの共通の補助か、この道具自身", [], None
    in_exp, is_test = path.startswith(EXP + "/"), folder == "tests" and re.fullmatch(r"test_exp07_.*\.py", name)
    if not in_exp and not is_test:
        return "ALL", f"exp07 のフォルダとテストの外のファイル。{WHOLE_SUITE}", [], None
    if not (tree.root / path).is_file():
        return "ALL", "消されたか、名前が変わったファイル", [], None
    if is_test:
        return "テスト", "このファイルと、これを読むテスト", tree.tests_of_module(name[:-3]), None
    if folder == EXP and name.endswith(".py"):
        if frozen(name):
            return "ALL", "変えないと決まった、または過去の実験が使った共通のコード（行37）", [], None
        chosen = tree.tests_of_module(name[:-3])
        # the files that always run name tools as text (the README's lines, made-up trees) and check none of them;
        # a test that only lists the folder does not count either
        checked = {f"tests/{t}.py" for t in chosen} - set(ALWAYS)
        return "モジュール", "依存の閉包にこのモジュールを含むテストと、フォルダを並べるテスト", \
            sorted(set(chosen) | tree.listing(name)), None if checked else "このモジュールを確かめるテストがない"
    rel = path[len(EXP) + 1:]
    if rel == "README.md" or re.fullmatch(r"todo/[^/]+\.md|design/[^/]+|notebooks/[^/]+\.ipynb", rel):
        return "文書", "この文書の名前を持つテストと、フォルダを並べるテスト", \
            sorted(set(tree.tests_of_document(rel)) | tree.listing(rel)), None
    return "ALL", "exp07 のフォルダの中で、どの分類にも当たらないファイル", [], None


def git(root, *args):
    try:
        res = subprocess.run(["git", "--no-optional-locks", *args], cwd=root, capture_output=True, check=False)
    except OSError as e:
        raise GitError(f"git を起動できない: {e}") from e
    if res.returncode != 0:
        said = " ".join(res.stderr.decode("utf-8", "replace").split())
        raise GitError(f"git {' '.join(args)}: {said}")
    return [x for x in res.stdout.decode("utf-8", "surrogateescape").split("\0") if x]


def changed_files(root, base):
    """The paths changed since the merge base with `base`, committed or not. A rename counts as its two paths, so the
    old one is a file that is gone."""
    paths = git(root, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD")
    status = git(root, "status", "--porcelain", "--no-renames", "--untracked-files=all", "-z")
    return sorted(set(paths) | {x[3:] for x in status})


def given_files(root, files):
    out = []
    for f in files:
        rel = os.path.relpath(f, root) if os.path.isabs(f) else os.path.normpath(f)
        out.append(Path(rel).as_posix())
    return sorted(set(out))


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser(description="Choose the exp07 test files that a change can affect.")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--base", default=DEFAULT_BASE, help=f"a git ref (default: {DEFAULT_BASE})")
    how.add_argument("--files", nargs="+", metavar="PATH", help="the changed files, from the repository's root")
    args = ap.parse_args(argv)
    try:
        changed = given_files(root, args.files) if args.files else changed_files(root, args.base)
    except GitError as e:
        print(f"git が失敗した: {e}")
        print("変えたファイルが分からないので、全部を走らせる。")
        print(RUN_ALL)
        return 2
    run_all, chosen = False, set(ALWAYS)
    try:
        tree = Tree(root)
    except (SyntaxError, UnicodeDecodeError) as e:
        print(f"[ALL] 依存を読めないファイルがある: {e}")
        run_all, changed = True, []
    if not changed and not run_all:
        print("変えたファイルはない。")
    for path in changed:
        kind, reason, tests, warning = classify(tree, path)
        run_all = run_all or kind == "ALL"
        chosen |= {f"tests/{t}.py" for t in tests}
        print(f"[{kind}] {path}: {reason}" + ("" if kind == "ALL" else f"（{len(tests)}）"))
        if warning:
            print(f"  警告: {warning}")
    print()
    if run_all:
        print("ALL")
        print(RUN_ALL)
    else:
        print(f"選んだテストのファイル（{len(chosen)}）:")
        for x in sorted(chosen):
            print(f"  {x}")
        print("python -m pytest -q " + " ".join(sorted(chosen)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
