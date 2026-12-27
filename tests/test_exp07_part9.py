"""exp07 part 9 (the request of 2026-12-24, sec. 3, tests 1 to 4): stage 1's results in todo1.md's last section
(passed on 2026-12-24, with the user's five decisions after it), the README's status, its todo1 line and its Data
section, CLAUDE.md sec. 5's paragraph of exp07 TODO1, and data/reserved_files.json (the bytes on Drive). Text and JSON
only: no GPU, no network, nothing run.

The request's texts are kept here once, as written: undo_part9_todo1 and undo_part9_readme give back c8410c7's files
(part 8c) byte for byte, and tests/test_exp07_part6.py and tests/test_exp07_part7.py undo part 9 first. This file
imports neither of them (they import it). Part 10 (the README's status, todo2 line and part 10 tools) is undone first
in test 2, by tests/test_exp07_part10.py's undo_part10_readme.

文書のテストは部分17で test_exp07_docs.py に移した
"""
import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
CLAUDE_MD = REPO / "CLAUDE.md"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
I = _load("todo1_items", "exp07_todo1_items")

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
