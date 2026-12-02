"""exp03 TODO12 (MuonW, MuonH, Muon1, Muon2), spec 14-9: the figures and the appendix tables, drawn from the committed
outputs of 14-8 (and, in the part all, of aggregate) only.

    python scripts/track3_cmp_t12_figures.py <t12s33|all> --out-dir <dir> [--s33-run <n>] [--q2-run <n>]
        [--before-dir <dir>]

Implementation 1 (spec 14-9 sec. 12, step 2): the gate (sec. 1), the part t12s33 (t12_fig_A, F1-F4, T1-T6 and the
14-8 rows of T8), the strings (sec. 3, track3_cmp_t12_strings) and the overlap check (sec. 8, track3_fig_overlap).
Implementation 2 (revision 2, sec. 15): the part all, which also reads aggregate's six outputs (results/todo12_q2/,
again results/todo12_q2_r<n>/) and draws B, C and D (revision 3.2: four figures, no main figure), F5-F7 and
T7a-T7d with the Q2 rows of T8. aggregate is never imported (it needs torch): the constants it shares are kept here
and compared with its source read by ast.

The gate refuses with the one line "t12 figures: refused: <reason>" and exit 2 before the contents of an input are
used: the working tree is not clean, an input is not in HEAD, an input differs from HEAD, or the 14-8 output is a
check-inputs output; for all also aggregate's manifest names other 14-8 inputs or other outputs ("inputs disagree"),
and the constants of aggregate's source at the manifest's head differ from this tool's ("aggregate constants differ";
"aggregate constants unknown" if that commit is not in the clone). The out-dir must be outside the working tree and
absent or empty. Inputs whose form is not their tool's stop with "t12 figures: stopped: <what>" and exit 2. Each
figure is written as PDF (fonttype 42, no creation date), PNG (300 dpi), <name>_caption.tex and <name>.json (the
record); each table as CSV and LaTeX (booktabs; T7a longtable). A figure with an overlap (sec. 8) is written and the
run ends with exit 1. --s33-run <n> reads results/t12s33_r<n>/ and --q2-run <m> results/todo12_q2_r<m>/; the names
get _r<n> in t12s33, and _s33r<n>, _q2r<m> or both in all (revision 2.1). Only run()'s arguments replace the
repository (the tests); the command line and the environment never do.

Revision 3 and 3.1 (sec. 16, the mentor's request for plainer words): the words on the figures and in the captions
come from track3_cmp_t12_strings.FIG_WORDS and its word steps, never from the translation tables, which the tables
T1-T8 and the records' translated strings keep. A caption is the sentence of what the figure compares, the Terms on
it, and the disclosures. --before-dir <dir> writes the folder and the SHA-256 of the files drawn before revision 3
into the part's record (before_rev3).

Revisions 3.2 to 3.4 (sec. 16-11 to 16-13): every figure is 6.5 in wide (TMLR's text width) and its record has
page_fit; A, B, C and D are figures of their own; F1 is F1a (weight decay) and F1b (Hyperball); F4 has four rows by
three columns; the Terms are short phrases, their full definitions in the table T9 that both parts write; the
captions give the marks' counts and, from four items, the not-drawn count with a pointer to T8.

Revisions 4 and 4.1 (sec. 16-14, 16-15): D in three panels ((a) MuonH, (b) the four optimizers' measured ratios,
(c) MuonH's predicted ratio ÷ measured ratio) on a linear beta axis with fixed y ranges, widened only when a point
is outside; written as SVG too. F7 stays as in revision 3.4.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import platform
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_cmp_q2 as Q  # noqa: E402  (BETA_VALUE and the groups only)
import track3_cmp_t12_strings as S  # noqa: E402
import track3_cmp_t12s33_fit as FIT  # noqa: E402  (the words and columns of 14-8's outputs)
import track3_fig_overlap as OV  # noqa: E402
import track3_sweep_plan as SP  # noqa: E402  (SIGMA, the sigma of 14-8's main analysis: F7's caption)

import matplotlib  # noqa: E402
import numpy  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402

REPO = HERE.parent
TOOL = "scripts/track3_cmp_t12_figures.py"
SPEC = "14-9 revision 4.2"
VERSIONS = dict(python=platform.python_version(), matplotlib=matplotlib.__version__, numpy=numpy.__version__,
                platform=platform.platform())  # sec. 15-1 (4)
LINE = "t12 figures:"
RESULTS = Path("experiments", "exp03_track3_baseline", "results")
S33_FILES = FIT.OUT_FILES
TOOL_SHA256 = {f"scripts/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (HERE / "track3_cmp_t12_figures.py", HERE / "track3_cmp_t12_strings.py",
                         HERE / "track3_fig_overlap.py")}

PL = FIT.PL
METHODS, BETAS, BATCHES, X1, BASE_BETA = PL.METHODS, PL.BETAS, PL.BATCHES, PL.X1, PL.BASE_BETA
# The words of 14-8's outputs that 14-8 writes inline (track3_cmp_t12s33_fit.run, cbs and r14_rows)
PRODUCTION = "production"
CASE_C_MARK = "案Cの注記（Anvilで広げた）"
FROM_BETA_4X = "4×のLRがβから移した値"
CASE4 = "測った範囲（4×まで）で0.6を超えない"
DECIDED = "決まる"
DISTINGUISHABLE = "区別できる"
CHECK_DONE = ("not_needed", "done")

# Sec. 15-1 (1): what aggregate (scripts/track3_cmp_q2_aggregate.py) writes, kept here under its own top-level names;
# the gate (6) and test 20 compare them with its source read by ast, never imported (it needs torch)
AGG_SOURCE = "scripts/track3_cmp_q2_aggregate.py"
Q2_DIR = "todo12_q2"
AGG = dict(
    OUT_FILES=("q2_aggregate.json", "q2_points.csv", "q2_levels.csv", "q2_comparisons.csv", "q2_summary.txt",
               "manifest.json"),
    POINT_COLS=("group", "folder", "n", "job_id", "role", "reason", "marks", "j", "s", "progress", "lr_mult",
                "skipped", "invalid", "part", "form", "state", "b_seq", "b_tokens", "loss_mean", "measured_at",
                "cluster", "gpu_name"),
    LEVEL_COLS=("group", "used", "reason_not_used", "form", "aggregation", "value_seq", "value_tokens", "n",
                "n_below_eta_min", "n_invalid", "n_null", "reason", "max_share", "first_half_median", "first_half_n",
                "half_note", "second_half_median", "second_half_n"),
    COMP_COLS=("comparison", "method", "beta", "group", "base_group", "estimator", "measured", "aggregation", "value",
               "reason", "reference", "reference_interval", "includes_1", "factor", "verdict", "direction",
               "magnification", "reasons", "robust", "sigma_hat_direction", "sigma_hat_magnification",
               "sigma_hat_reasons", "marks", "marks_14_8"),
    BASE="95", LEVELS=("975", "929"), SEQ=1024, X1=524288, ETA_MIN=0.1,
    AGGS=("G0", "G1", "G2", "G3", "G4", "G5"), KAPPA="kappa", MEASURED=("rho_meas", "b_c_ratio"),
    NM_AT={"muonh_up": ("muonh_up",), "s1_d0": ("s1", "d0")},  # its keys are the main forms
    NA="出ない", OUT="範囲の外", INVALID="無効", NULL="null", VALUE="値あり", USED="使う", UNUSED="使わない",
    CHECK="確かめの組",
    AGREE="向きが合う", OPPOSITE="向きが逆", UNDETERMINED="実測の向きが決まらない",
    NO_INTERVAL="実測の向きが決まらない（区間がない）", NO_DIRECTION="推定の向きがない", WITHIN="2倍以内で合う",
    BEYOND="2倍を超えてずれる", ORDER_OK="桁が合う", ORDER_NG="桁が合わない", NO_PAIR="組がない",
    MAIN_DIRECTION="𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した", MAIN_FACTOR="倍率も2倍以内で予測した",
    BETTER={"muonh_up": "𝔅_MuonH（muonh_up）の方がβの変化をよく表した", "s1_d0": "S1（s1_d0）の方がβの変化をよく表した"},
    NOT_ROBUST="集め方によって判定が変わる（頑健でない）", SIGMA_CHANGES="σ̂で判定が変わる", SIGMA_NO_ROW="σ̂の表に行がない",
    COMMIT_MARK="測りのcommitが組で違う", NOT_IN_RECORD_MARK="投入の記録にないjobがあった（そのjobの測りは使わない）",
    NO_LR="LRの倍率が出せない点がある", HALF_NOTE="probeの大きさに敏感（偏りの恐れ）", LATE="期限の後の測り",
    UNKNOWN_END="終わりの時刻が期限の前と分からない測り（値を並べない）", CHECK_MARK="確かめの組（段階1のB6）",
)
MAIN_FORMS = tuple(AGG["NM_AT"])  # muonh_up, s1_d0
MARK_KEYS = ("marks", "mark", "failed_mark", "undefined_counted_as_1")  # sec. 15-3: the keys of marks_14_8 read


def main_forms(m):
    """Sec. 5 B: MuonH's groups have muonh_up and s1_d0, the others s1_d0 (aggregate's main_forms)."""
    return MAIN_FORMS if m == "muonh" else MAIN_FORMS[1:]


def agg_constants(source):
    """{name: value} of the top-level assignments of a source whose value is a literal (a name = literal, or names
    = literals of the same length). Raises SyntaxError if the source does not parse."""
    out = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            pairs = [(t, node.value)] if isinstance(t, ast.Name) else (
                list(zip(t.elts, node.value.elts)) if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple)
                and len(t.elts) == len(node.value.elts) else [])
            for name, value in pairs:
                if isinstance(name, ast.Name):
                    try:
                        out[name.id] = ast.literal_eval(value)
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        pass
    return out


def agg_differences(source):
    """The names of AGG whose value in the source differs or is not there (sec. 15-1 (2), (3))."""
    got = agg_constants(source)
    return [k for k, v in AGG.items() if k not in got or got[k] != v]

# Sec. 4-6: one meaning, one mark
NAME = {"muonw": "MuonW", "muon1": "Muon1", "muonh": "MuonH", "muon2": "Muon2"}
ORANGE, BLUE, GRAY, PURPLE, GREEN, BLACK = "#eb6834", "#2a78d6", "#9a9a9a", "#6250d6", "#1baf7a", "#111111"
PAIR_OF = {"muonw": "WD", "muon1": "WD", "muonh": "Hyperball", "muon2": "Hyperball"}
COLOR = {"muonw": ORANGE, "muon1": ORANGE, "muonh": BLUE, "muon2": BLUE}
MARKER = {"muonw": "o", "muonh": "o", "muon1": "s", "muon2": "s"}
DASH = {"muonw": "-", "muonh": "-", "muon1": "--", "muon2": "--"}
OFFSET_A = {"muonw": 0.955, "muon1": 0.985, "muonh": 1.015, "muon2": 1.045}
OFFSET_F3 = {"95": 1.0, "975": 1.03, "929": 0.97}  # revision 1: F3's points moved sideways by beta
SLOT_OFFSET = {"F": -0.12, "S2": 0.0, "S3": 0.12}  # revision 1: F2's runs placed by their slot
HEAD = {"A": BLUE, "B": ORANGE, "C": GREEN, "D": PURPLE}
BETA_TEXT = {b: f"{Q.BETA_VALUE[b]:g}" for b in BETAS}
BETA_STYLE = {"95": ("-", 1.4), "975": ("--", 0.7), "929": (":", 0.7)}  # F3: beta by the width and the form
COMPARE_MARKER = "D"  # F1: the ratio or difference of the two optimizers of a pair
HOWS = ("tested", "interpolated", "from_beta")  # the last is the weakest source
HOW_TEXT = {"tested": "LR tested", "interpolated": "LR interpolated", "from_beta": "LR from β"}
SYMBOL_TEXT = {"†": "extended on Anvil (case C)", "‡": "4× LR taken from another β", "¶": "other marks, see Table T8"}
CAPTION_NOTE = {
    "A": "Across-pair differences are not tested; WD/Hyperball states: Fig. F1.",
    "F1": "Effective LR not matched; band is an assumption, not a measurement. No multiple-comparison correction.",
    "LR": "Effects of β include the LR chosen for each β (same LR as β 0.95 only: MuonW, Muon1/2 β 0.929).",
    "dotted": "Dotted lines: perfect scaling through each optimizer's 1× K*.",
    "band": "Band: first pair (b, 2b) with K*(2b)/K*(b) > 0.6; band color is the pair color, gray when the pairs are "
            "mixed.",  # revision 1.1
    "kstar": "K*: fitted steps to reach val loss 3.28, with 95% Fieller CI.",
}
SEE_CSV, SEE_RECORD = "see CSV (Japanese text)", "see record (Japanese text)"  # revision 1, 19:38 EST
# Revision 3.1 (sec. 16-9 (1)): the sentence of what a figure compares, first in its caption (F7's is its sensitivity
# sentence, CAPTION_NOTE["F7"])
COMPARE = {
    "A": "Steps to reach validation loss 3.28 against batch size for four Muon variants at β = 0.95, with each "
         "optimizer's measured critical batch size where it is determined.",
    # revision 3.4 (sec. 16-13 (1)): revision 3.1's F1 sentence, one comparison each
    "F1a": "Weight decay (Muon1 vs MuonW) comparison at β = 0.95: the steps ratio at each batch size and the difference "
           "in the batch-doubling ratio r(b).",
    "F1b": "Hyperball (Muon2 vs MuonH) comparison at β = 0.95: the steps ratio at each batch size and the difference in "
           "the batch-doubling ratio r(b).",
    "F2": "Final validation loss of three repeated runs per optimizer at one setting (β = 0.95, 1× batch, 3,250 "
          "steps).",
    "F3": "Steps to reach validation loss 3.28 against batch size at β = 0.95, 0.975 and 0.929 for each optimizer, and "
          "the steps ratio to β = 0.95.",
    "F4": "Batch-doubling ratio r(b) for each optimizer and β, with the 0.6 threshold that defines the measured "
          "critical batch size.",
    "F5": "Noise-scale estimates at each checkpoint for each optimizer and β.",
    "F6": "Estimated noise scale against the two-point conversion B̂ for every optimizer and β (seed 1).",
    # revision 3.2 (sec. 16-11 (3)): B, C and D as figures of their own
    "B": "Noise-scale estimates at each checkpoint during training at β = 0.95: 𝔅_MuonH as implemented for MuonH, and "
         "the spectral noise scale for each of the four Muon variants.",
    "C": "Estimated noise scale, averaged over checkpoints, against the two-point conversion B̂ of the measured steps at "
         "β = 0.95: the spectral noise scale for each Muon variant and 𝔅_MuonH as implemented for MuonH.",
    "D": "How the estimates and the measured two-point conversion change with momentum β, as a ratio to β = 0.95, "
         "together with the draft formula's ratio of the momentum factor κ.",
}


class Words:
    """The words of one figure (sec. 16): the FIG_WORDS entries used (form full or short) and the word steps with
    their counts, written to the record as figure_words."""

    def __init__(self):
        self.table, self.steps = [], {}

    def w(self, old, short=False, **kw):
        new, sh = S.FIG_WORDS[old]
        form = "short" if short and sh is not None else "full"
        entry = dict(old=old, new=sh if form == "short" else new, form=form)
        if entry not in self.table:
            self.table.append(entry)
        return entry["new"].format(**kw) if kw else entry["new"]

    def sub(self, text, olds):
        """The FIG_WORDS entries olds replaced inside text, in this order."""
        for old in olds:
            if old in text:
                text = text.replace(old, self.w(old))
        return text

    def ws(self, text, item=False):
        """Sec. 16-9 (2): the word steps (rule 9 on an item name only)."""
        out, used = S.word_steps(text, item)
        for rule, old, new, n in used:
            self.steps[(rule, old, new)] = self.steps.get((rule, old, new), 0) + n
        return out

    def record(self):
        order = [s[:3] for s in S.WORD_STEPS]
        return dict(table=self.table, word_steps=[dict(rule=r, old=o, new=n, count=c) for (r, o, n), c in
                                                  sorted(self.steps.items(), key=lambda kv: order.index(kv[0]))])
QUESTION_A = "How much can we reduce the number of steps by increasing batch size? (β = 0.95)"
TITLE_A = "A. Observation of Critical Batch Size"
COMPARED = "Compared: WD pair (orange) and Hyperball pair (blue) only."
# Revision 1.1 (sec. 4-6, 4-7 and 5 A)
BAND_NAME = "first pair (b, 2b) with K*(2b)/K*(b) > 0.6"
YLABEL_K = "Steps to val loss 3.28, K*"
XLABEL_BATCH = "Batch size (tokens)"
GRAY_TEXT = "#6b6b6b"  # the name of a gray band only; the band's fill stays GRAY
LW_JOIN, LW_PERFECT = 1.0, 0.6

W_IN = 6.5  # revision 3.2 (sec. 16-11 (2)): every figure is TMLR's text width; the height follows the placement
# Sec. 4-5: 8 pt text, 9.5 pt headings, STIX; sizes in pt
FS, FS_HEAD, MS, DPI = 8, 9.5, 4.0, 300
LH, HB, TICK1, TICK2, XL = 10.5, 14.0, 16.0, 33.0, 13.0
RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS, "axes.titlesize": FS_HEAD,
      "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
      "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 3,
      "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.unicode_minus": True,
      "figure.dpi": DPI, "savefig.dpi": DPI}


class Refused(Exception):
    """Sec. 1: exit 2, one line, no number and no path."""


class Stopped(Exception):
    """An input is not in 14-8's form (sec. 2): exit 2, one line, no value."""


# ----------------------------------------------------------------------------- small helpers

def sha256(b):
    return hashlib.sha256(b).hexdigest()


def git(repo, *args, binary=False):
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True,
                          text=not binary)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def finite_pos(v):
    return v is not None and math.isfinite(v) and v > 0


def batch_label(b):
    return S.batch_label(Fraction(b, X1))


def pair_x(name):
    """The x of a pair r(b): between b and 2b on the log2 axis."""
    m = S.PAIR.fullmatch(name or "")
    if m is None:
        raise Stopped("a pair name is not r(<b>)")
    return float(Fraction(m["b"]) * X1) * math.sqrt(2)


def pair_batch(name):
    return int(Fraction(S.PAIR.fullmatch(name)["b"]) * X1)


def weakest(hows):
    return max(hows, key=HOWS.index)


def num(x, where):
    """A number of the 14-8 outputs: JSON number, "+inf", or its CSV text; None and "" are None."""
    if x is None or x == "":
        return None
    if isinstance(x, bool):
        raise Stopped(f"a number of {where} is a truth value")
    if isinstance(x, (int, float)):
        return float(x)
    if x in ("+inf", "-inf"):
        return math.inf if x == "+inf" else -math.inf
    if isinstance(x, str):
        try:
            v = float(x)
        except ValueError:
            v = None
        if v is not None and not math.isnan(v):
            return v
    raise Stopped(f"a number of {where} cannot be read")


def value_of(q, where):
    """(number or None, the word 出ない or 範囲の外 or None) of a quantity {value, ...} of 14-8."""
    v = (q or {}).get("value")
    if v in (FIT.NA, FIT.OUT_OF_RANGE):
        return None, v
    return num(v, where), None


def interval_of(q, where):
    iv = (q or {}).get("interval")
    if iv is None:
        return None, None
    if not (isinstance(iv, list) and len(iv) == 2):
        raise Stopped(f"an interval of {where} is not two numbers")
    return num(iv[0], where), num(iv[1], where)


def truth_s33(text, where):
    """14-8's CSV writes True and False (sec. 2); anything else stops."""
    if text == "True":
        return True
    if text == "False":
        return False
    raise Stopped(f"a truth value of {where} is neither True nor False")


def truth_q2(text, where):
    """aggregate's CSV writes true and false (sec. 2); anything else stops."""
    if text == "true":
        return True
    if text == "false":
        return False
    raise Stopped(f"a truth value of {where} is neither true nor false")


def how_of(text, where):
    """lr_how is 'tested（試した）': the word before the full-width bracket (sec. 2)."""
    word = (text or "").split("（")[0]
    if word not in HOWS:
        raise Stopped(f"the lr_how of {where} is not tested, interpolated or from_beta")
    return word


def beta_value(b):
    if b not in Q.BETA_VALUE:
        raise Stopped("a beta is not 95, 975 or 929")
    return Q.BETA_VALUE[b]


def pair_tokens(cbs, where):
    t = (cbs or {}).get("pair_tokens")
    if t is None:
        return None
    if not (isinstance(t, list) and len(t) == 2 and all(is_int(v) for v in t) and t[1] == 2 * t[0]):
        raise Stopped(f"the pair_tokens of {where} are not (b, 2b)")
    return tuple(t)


def load_json(b, name):
    try:
        return json.loads(b.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise Stopped(f"{name} is not JSON")


def read_csv(b, name, cols):
    try:
        rows = list(csv.reader(io.StringIO(b.decode("utf-8"), newline="")))
    except (UnicodeDecodeError, csv.Error):
        raise Stopped(f"{name} is not CSV")
    if not rows or tuple(rows[0]) != tuple(cols):
        raise Stopped(f"the columns of {name} are not its tool's")
    if any(len(r) != len(cols) for r in rows[1:]):
        raise Stopped(f"a row of {name} does not have its tool's columns")
    return [dict(zip(cols, r)) for r in rows[1:]]


# ----------------------------------------------------------------------------- sec. 1: the gate

def input_files(part, s33_run, results=RESULTS, q2_run=None):
    """[(what, path in the repository)] of the inputs the part reads (sec. 1): the four 14-8 outputs, and for all
    aggregate's six."""
    s33 = Path(results) / (f"t12s33_r{s33_run}" if s33_run else "")
    files = [(f"14-8 {n}", (s33 / n).as_posix()) for n in S33_FILES]
    if part == "all":
        q2 = Path(results) / (f"{Q2_DIR}_r{q2_run}" if q2_run else Q2_DIR)
        files += [(f"aggregate {n}", (q2 / n).as_posix()) for n in AGG["OUT_FILES"]]
    return files


def gate_manifest(files, data, repo):
    """Sec. 1, gates 5 and 6 (part all): aggregate's manifest names the two 14-8 files read here (path and SHA-256)
    and the five outputs read here; the constants of aggregate's source at the manifest's head are this tool's."""
    rel = {what: r for what, r in files}
    try:
        man = json.loads(data[rel["aggregate manifest.json"]].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise Refused("inputs disagree")
    ins = man.get("inputs") if isinstance(man, dict) else None
    outs = man.get("outputs") if isinstance(man, dict) else None
    if not isinstance(ins, list) or not isinstance(outs, dict):
        raise Refused("inputs disagree")
    for name in ("t12s33_q2_input.json", "t12s33_result.json"):
        mine = rel[f"14-8 {name}"]
        rows = [x for x in ins if isinstance(x, dict) and x.get("what") == f"14-8 {name}"]
        if len(rows) != 1 or rows[0].get("path") != mine or rows[0].get("sha256") != sha256(data[mine]):
            raise Refused("inputs disagree")
    for name in AGG["OUT_FILES"][:5]:
        if outs.get(name) != sha256(data[rel[f"aggregate {name}"]]):
            raise Refused("inputs disagree")
    head = man.get("head")
    if not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise Refused("aggregate constants unknown")
    shown = git(repo, "show", f"{head}:{AGG_SOURCE}", binary=True)
    if shown.returncode != 0:
        raise Refused("aggregate constants unknown")
    try:
        differ = agg_differences(shown.stdout.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError, ValueError):
        raise Refused("aggregate constants unknown")
    if differ:
        raise Refused("aggregate constants differ")
    return ["aggregate's manifest names these inputs", "aggregate constants at the manifest's head"]


def check_out_dir(out, repo):
    r, top = Path(out).resolve(), Path(repo).resolve()
    if r == top or top in r.parents:
        raise Refused("out-dir inside the working tree")
    if r.exists() and (not r.is_dir() or any(r.iterdir())):
        raise Refused("out-dir not empty")


def gate(part, out_dir, repo, s33_run, q2_run, results=RESULTS):
    """Sec. 1, before an input's contents are used: (HEAD, [(what, path)], {path: bytes}, [checks passed])."""
    check_out_dir(out_dir, repo)
    st = git(repo, "status", "--porcelain")
    if st.returncode != 0 or st.stdout.strip():
        raise Refused("not clean")
    res = git(repo, "rev-parse", "HEAD")
    if res.returncode != 0:
        raise Refused("not clean")
    head = res.stdout.strip()
    files = input_files(part, s33_run, results, q2_run)
    for _, rel in files:
        ls = git(repo, "ls-tree", "--name-only", "HEAD", "--", rel)
        if ls.returncode != 0 or ls.stdout.strip() != rel:
            raise Refused("input not committed")
    data = {}
    for _, rel in files:
        blob = git(repo, "cat-file", "blob", f"HEAD:{rel}", binary=True)
        try:
            work = (Path(repo) / rel).read_bytes()
        except OSError:
            raise Refused("input differs from HEAD")
        if blob.returncode != 0 or sha256(blob.stdout) != sha256(work):
            raise Refused("input differs from HEAD")
        data[rel] = work
    rel = next(r for _, r in files if r.endswith("t12s33_result.json"))
    result = load_json(data[rel], "t12s33_result.json")
    if not isinstance(result, dict) or result.get("mode") != PRODUCTION:
        raise Refused("check inputs output")
    checks = ["out-dir outside the working tree and empty", "clean", "inputs in HEAD", "inputs equal HEAD",
              "14-8 mode production"]
    if part == "all":
        checks += gate_manifest(files, data, repo)
    return head, files, data, checks


# ----------------------------------------------------------------------------- sec. 2: the inputs

class Inputs:
    """The four 14-8 outputs, read in their form (sec. 2)."""

    def __init__(self, files, data):
        self.files = files
        self.sha = {rel: sha256(data[rel]) for _, rel in files}
        by = {Path(rel).name: data[rel] for _, rel in files}
        self.result = load_json(by["t12s33_result.json"], "t12s33_result.json")
        self.q2 = load_json(by["t12s33_q2_input.json"], "t12s33_q2_input.json")
        if not isinstance(self.result, dict) or not isinstance(self.q2, dict):
            raise Stopped("t12s33_result.json or t12s33_q2_input.json is not an object")
        self.points = self._points(read_csv(by["t12s33_kstar.csv"], "t12s33_kstar.csv", FIT.KSTAR_COLS))
        self.runs = [self._run(r) for r in read_csv(by["t12s33_runs.csv"], "t12s33_runs.csv", FIT.RUN_COLS)]
        self.cond = self._by_condition(self.result.get("conditions"), "t12s33_result.json conditions")
        self.q2cond = self._by_condition(self.q2.get("conditions"), "t12s33_q2_input.json conditions")
        self.r14 = self._by_condition(self.result.get("r14"), "t12s33_result.json r14")
        for key in ("comparisons", "momentum", "s32", "sigma", "dang"):
            if not isinstance(self.result.get(key), dict):
                raise Stopped(f"t12s33_result.json has no {key}")
        for name in FIT.COMPARISONS:
            if not isinstance(self.result["comparisons"].get(name), dict):
                raise Stopped(f"t12s33_result.json has no comparison {name}")
        for m in METHODS:
            if not isinstance(self.result["momentum"].get(m), dict):
                raise Stopped("t12s33_result.json has no momentum of a method")
        for c in self.q2cond.values():
            beta_value(c["beta"])
            pair_tokens(c.get("cbs"), "t12s33_q2_input.json")

    def _points(self, rows):
        js = {p.get("point"): p for p in self.result.get("points") or [] if isinstance(p, dict)}
        out = {}
        for row in rows:
            name = row["point"]
            try:
                pt = PL.point_of(name)
            except PL.PlanError:
                raise Stopped("a point of t12s33_kstar.csv is not a point")
            if (row["method"], row["beta"], row["batch"]) != (pt.method, pt.beta, str(pt.batch)):
                raise Stopped("a point of t12s33_kstar.csv has another method, beta or batch")
            beta_value(pt.beta)
            j = js.get(name)
            if j is None or not isinstance(j.get("marks"), list):
                raise Stopped("t12s33_result.json has no marks of a point")
            marks = [str(m) for m in j["marks"]]
            if row["marks"] != "; ".join(marks):
                raise Stopped("the marks of t12s33_kstar.csv and t12s33_result.json differ")
            try:
                n = int(row["n"])
            except ValueError:
                raise Stopped("n of t12s33_kstar.csv is not a number")
            w = "t12s33_kstar.csv"
            out[name] = dict(name=name, method=pt.method, beta=pt.beta, batch=pt.batch, state=row["state"], n=n,
                             kstar=num(row["kstar"], w), low=num(row["kstar_low"], w), high=num(row["kstar_high"], w),
                             how=how_of(row["lr_how"], w), case_c=truth_s33(row["case_c"], w),
                             check_status=row["check_status"], marks=marks)
        want = {f"{m}_{b}_{x}" for m in METHODS for b in BETAS for x in BATCHES}
        if set(out) != want or len(rows) != len(want):
            raise Stopped("t12s33_kstar.csv does not have the 60 points")
        return out

    def _run(self, row):
        w = "t12s33_runs.csv"
        try:
            K, seed = int(row["K"]), int(row["seed"])
        except ValueError:
            raise Stopped("K or seed of t12s33_runs.csv is not a number")
        return dict(handle=row["handle"], point=row["point"], slot=row["slot"], K=K, seed=seed, L=row["L"],
                    counted=truth_s33(row["counted"], w), unused_reason=row["unused_reason"],
                    marks=[m for m in row["marks"].split("; ") if m])

    @staticmethod
    def _by_condition(rows, where):
        if not isinstance(rows, list):
            raise Stopped(f"{where} is not a list")
        out = {}
        for c in rows:
            key = (c.get("method"), c.get("beta")) if isinstance(c, dict) else (None, None)
            if key[0] not in METHODS or key[1] not in BETAS or key in out:
                raise Stopped(f"{where} has an unknown or a second condition")
            out[key] = c
        if len(out) != len(METHODS) * len(BETAS):
            raise Stopped(f"{where} does not have the 12 conditions")
        return out

    def point(self, m, b, x):
        return self.points[f"{m}_{b}_{x}"]


def truth_q2_opt(text, where):
    """aggregate's CSV: an empty cell is None, else true or false."""
    return None if text == "" else truth_q2(text, where)


def int_or_none(text, where):
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        raise Stopped(f"a count of {where} is not a whole number")


def split_marks(text):
    """Sec. 15-3: a marks cell of aggregate is its list joined by "; "; an empty cell has no mark."""
    return [m for m in text.split("; ") if m] if text else []


def marks_of_14_8(text, where):
    """Sec. 15-3: marks_14_8 is a dict written as JSON; the marks are the strings under the keys marks, mark,
    failed_mark and undefined_counted_as_1 (at any depth), each once; a key itself, and a string under another key
    (state among them), is not a mark. A cell that is not JSON stops. Revision 2.1: (a) a list of strings right under
    the key condition (comparison 2's form) is marks too; (b) failed_mark true is the mark "failed_mark: true";
    (c) undefined_counted_as_1 of 1 or more is "undefined_counted_as_1: <n>" (their English: TOOL_MARKS)."""
    if text == "":
        return []
    try:
        obj = json.loads(text)
    except ValueError:
        raise Stopped(f"marks_14_8 of {where} is not JSON")
    out = []

    def add(s):
        if s not in out:
            out.append(s)

    def strings(x):
        if isinstance(x, str):
            add(x)
        elif isinstance(x, (list, dict)):
            for v in (x.values() if isinstance(x, dict) else x):
                strings(v)

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "failed_mark" and isinstance(v, bool):
                    if v:
                        add("failed_mark: true")
                elif k == "undefined_counted_as_1" and is_int(v):
                    if v >= 1:
                        add(f"undefined_counted_as_1: {v}")
                elif k in MARK_KEYS or (k == "condition" and isinstance(v, list)):
                    strings(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return out


# Sec. 15-3 (revision 2.1 (b), (c)): the English the tool writes for the marks it makes of marks_14_8's values
TOOL_MARKS = ((re.compile(r"failed_mark: true"), "bootstrap failures above the limit (failed_mark)"),
              (re.compile(r"undefined_counted_as_1: (?P<n>[1-9][0-9]*)"), "undefined draws counted as 1: {n}"))


def mark_en(tr, text):
    """The English of a mark: the tool's fixed sentence for its own marks of marks_14_8, else the tables'."""
    for rx, en in TOOL_MARKS:
        m = rx.fullmatch(str(text or ""))
        if m:
            return en.format(**m.groupdict())
    return tr(text)


def symbols_of(texts):
    """Sec. 15-3: {symbol: [texts]}: the words of case C are †, 4×のLRがβから移した値 is ‡, any other mark ¶."""
    out = {}
    for t in texts:
        out.setdefault("†" if t == CASE_C_MARK else "‡" if t == FROM_BETA_4X else "¶", []).append(t)
    return out


class Q2Inputs:
    """aggregate's outputs read in their form (sec. 2): q2_points.csv, q2_levels.csv, q2_comparisons.csv and
    q2_aggregate.json (manifest.json is read by the gate only)."""

    def __init__(self, files, data):
        by = {Path(rel).name: data[rel] for what, rel in files if what.startswith("aggregate ")}
        self.doc = load_json(by["q2_aggregate.json"], "q2_aggregate.json")
        if not isinstance(self.doc, dict) or not all(isinstance(self.doc.get(k), dict)
                                                     for k in ("main_judgment", "seeds", "s1_comparison")):
            raise Stopped("q2_aggregate.json has no main_judgment, seeds or s1_comparison")
        self.points = [self._point(r) for r in read_csv(by["q2_points.csv"], "q2_points.csv", AGG["POINT_COLS"])]
        self.levels = [self._level(r) for r in read_csv(by["q2_levels.csv"], "q2_levels.csv", AGG["LEVEL_COLS"])]
        self.comps = [self._comp(r) for r in read_csv(by["q2_comparisons.csv"], "q2_comparisons.csv",
                                                      AGG["COMP_COLS"])]
        self._lv = {(r["group"], r["form"], r["aggregation"]): r for r in self.levels}
        self._unused = {r["group"]: r["reason_not_used"] for r in self.levels if r["used"] is False}
        for g in Q.GROUPS:
            if not any(r["group"] == g.name for r in self.levels):
                raise Stopped("q2_levels.csv lacks a group")

    @staticmethod
    def _point(r):
        w = "q2_points.csv"
        if r["group"] not in Q.BY_NAME or r["role"] not in (AGG["USED"], AGG["UNUSED"], AGG["CHECK"]):
            raise Stopped("a row of q2_points.csv has an unknown group or role")
        return dict(group=r["group"], folder=r["folder"], role=r["role"], reason=r["reason"],
                    marks=split_marks(r["marks"]), j=int_or_none(r["j"], w), progress=num(r["progress"], w),
                    lr_mult=num(r["lr_mult"], w), skipped=truth_q2_opt(r["skipped"], w),
                    invalid=truth_q2_opt(r["invalid"], w), part=r["part"], form=r["form"], state=r["state"],
                    b_tokens=num(r["b_tokens"], w))

    @staticmethod
    def _level(r):
        w = "q2_levels.csv"
        if r["group"] not in Q.BY_NAME:
            raise Stopped("a row of q2_levels.csv has an unknown group")
        return dict(group=r["group"], used=truth_q2(r["used"], w), reason_not_used=r["reason_not_used"],
                    form=r["form"], aggregation=r["aggregation"], value_tokens=num(r["value_tokens"], w),
                    n=int_or_none(r["n"], w), n_below_eta_min=int_or_none(r["n_below_eta_min"], w),
                    n_invalid=int_or_none(r["n_invalid"], w), n_null=int_or_none(r["n_null"], w), reason=r["reason"],
                    max_share=num(r["max_share"], w), half_note=r["half_note"], raw=r)

    @staticmethod
    def _comp(r):
        w = "q2_comparisons.csv"
        if r["comparison"] not in ("2", "3") or r["method"] not in METHODS or r["beta"] not in BETAS:
            raise Stopped("a row of q2_comparisons.csv has an unknown comparison, method or beta")
        ref = r["reference"]
        ref = ref if ref in (AGG["NA"], AGG["OUT"]) else num(ref, w)
        iv = [x for x in r["reference_interval"].split("; ")] if r["reference_interval"] else None
        if iv is not None and len(iv) != 2:
            raise Stopped("a reference interval of q2_comparisons.csv is not two numbers")
        return dict(comparison=int(r["comparison"]), method=r["method"], beta=r["beta"], group=r["group"],
                    base_group=r["base_group"], estimator=r["estimator"], measured=r["measured"],
                    aggregation=r["aggregation"], value=num(r["value"], w), reason=r["reason"], reference=ref,
                    reference_interval=None if iv is None else [num(x, w) for x in iv],
                    includes_1=truth_q2_opt(r["includes_1"], w), factor=num(r["factor"], w), verdict=r["verdict"],
                    direction=r["direction"], magnification=r["magnification"], reasons=split_marks(r["reasons"]),
                    robust=truth_q2_opt(r["robust"], w), sigma_hat_direction=r["sigma_hat_direction"],
                    sigma_hat_magnification=r["sigma_hat_magnification"],
                    sigma_hat_reasons=split_marks(r["sigma_hat_reasons"]), marks=split_marks(r["marks"]),
                    marks_14_8=marks_of_14_8(r["marks_14_8"], w), raw=r)

    def level(self, group, form, agg="G0"):
        return self._lv.get((group, form, agg))

    def unused_reason(self, group):
        """The reason a group is not used, or None if it is used."""
        return self._unused.get(group)

    def points_of(self, group, form):
        """{j: row} of the used measurement's whole part of a form."""
        return {r["j"]: r for r in self.points if r["group"] == group and r["role"] == AGG["USED"]
                and r["part"] == "whole" and r["form"] == form}

    def group_marks(self, group):
        """The marks of the rows of the group's used measurement, each once (sec. 15-3: B and F5)."""
        out = []
        for r in self.points:
            if r["group"] == group and r["role"] == AGG["USED"]:
                out += [m for m in r["marks"] if m not in out]
        return out

    def comp(self, n, m, b, est, measured=None, agg="G0"):
        for r in self.comps:
            if (r["comparison"], r["method"], r["beta"], r["estimator"], r["aggregation"]) == (n, m, b, est, agg) and (
                    measured is None or r["measured"] == measured):
                return r
        return None

    def section(self, r):
        """Sec. 4-9 §: the null points of the (group, form, G0) and (base_group, form, G0) levels of a row of
        comparison 3 at G0 with a main form; 0 if neither has one (no § then)."""
        if r["comparison"] != 3 or r["aggregation"] != "G0" or r["estimator"] not in MAIN_FORMS:
            return 0
        lvs = [self.level(g, r["estimator"], "G0") for g in (r["group"], r["base_group"])]
        nulls = [x["n_null"] for x in lvs if x is not None and x["n_null"]]
        return sum(nulls) if nulls else 0


def point_label(p):
    return f"{NAME[p['method']]} β {BETA_TEXT[p['beta']]} {batch_label(p['batch'])}"


def cond_label(key):
    return f"{NAME[key[0]]} β {BETA_TEXT[key[1]]}"


def point_symbols(p):
    """Sec. 4-9 on a K* point: † for case_c, ¶ for any other mark or a check not done."""
    syms = ["†"] if p["case_c"] else []
    if [m for m in p["marks"] if m != CASE_C_MARK] or p["check_status"] not in CHECK_DONE:
        syms.append("¶")
    return syms


def quantity_marks(q):
    """The mark fields of a quantity of 14-8 (failed_mark, mark, undefined_counted_as_1) as texts."""
    out = []
    if (q or {}).get("failed_mark") is True:
        out.append("failed_mark: True")
    if (q or {}).get("mark"):
        out.append(str(q["mark"]))
    if is_int((q or {}).get("undefined_counted_as_1")) and q["undefined_counted_as_1"] > 0:
        out.append(f"undefined_counted_as_1: {q['undefined_counted_as_1']}")
    return out


def sigma_changes(d):
    """{(comparison name, item)} whose state differs at sigma-hat (F1's ¶), and the effect sentences that do."""
    tab = d.result.get("sigma_hat_tables")
    out = set()
    for x in (tab or {}).get("differences") or []:
        if x.get("what") == "比べ方の状態":
            out.add(tuple(str(x.get("where")).split(" ", 1)))
        if x.get("what") == "効果の文":
            out.add((str(x.get("where")), "effect"))
    return out


# ----------------------------------------------------------------------------- one figure

HAT = {"σ": r"\sigma", "β": r"\beta"}


def math_text(s):
    """Revision 2.1 (sec. 4-3): in a figure, a letter with a combining mark (B̂, σ̂) and 𝔅 are drawn by mathtext
    ($\\hat{B}$, $\\hat{\\sigma}$, $\\mathfrak{B}$): matplotlib may leave the combining hat out."""
    s = str(s)
    if "̂" not in s and "𝔅" not in s:
        return s
    s = re.sub("(.)̂", lambda m: "$\\hat{" + HAT.get(m[1], m[1]) + "}$", s)
    return s.replace("𝔅_MuonH", MATH_B_MUONH).replace("𝔅", r"$\mathfrak{B}$")


MATH_B_MUONH = r"$\mathfrak{B}_{\mathrm{MuonH}}$"


def plain(s):
    """A figure's text back in the plain letters of math_text's input (to find the Terms' names, sec. 16-9 (8))."""
    s = str(s).replace(MATH_B_MUONH, "𝔅_MuonH").replace(r"$\mathfrak{B}$", "𝔅")
    return re.sub(r"\$\\hat\{\\?([A-Za-z]+)\}\$", lambda m: {"sigma": "σ", "beta": "β"}.get(m[1], m[1]) + "̂", s)


def latex(s, caption=False):
    """Text for the caption and the LaTeX tables (a letter with a combining hat becomes \\hat{}). In a caption
    (revision 3, sec. 16-5) B_noise is written with its subscript; the tables keep their bytes."""
    out, i, s = [], 0, str(s)
    while i < len(s):
        ch = s[i]
        if caption and s.startswith("B_noise", i):
            out.append(r"$B_{\mathrm{noise}}$")
            i += len("B_noise")
            continue
        if i + 1 < len(s) and s[i + 1] == "\u0302":
            out.append("$\\hat{" + HAT.get(ch, ch) + "}$")
            i += 2
            continue
        out.append(CAPTION_LATEX[ch] if caption and ch in CAPTION_LATEX else LATEX.get(ch, ch))
        i += 1
    return "".join(out)


LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
         "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$",
         "×": r"$\times$", "→": r"$\to$", "←": r"$\leftarrow$", "≤": r"$\leq$", "≥": r"$\geq$", "≠": r"$\neq$",
         "÷": r"$\div$", "−": r"$-$", "¼": r"$\frac{1}{4}$", "½": r"$\frac{1}{2}$", "β": r"$\beta$",
         "ρ": r"$\rho$", "σ": r"$\sigma$", "κ": r"$\kappa$", "∞": r"$\infty$", "∈": r"$\in$", "†": r"\dag{}",
         "‡": r"\ddag{}", "§": r"\S{}", "¶": r"\P{}", "·": r"$\cdot$", "–": "--", "𝔅": r"$\mathfrak{B}$",
         "η": r"$\eta$"}
# Revision 3: the signs of the Terms (sec. 16-4), in a caption only so that the tables keep their bytes
CAPTION_LATEX = {"α": r"$\alpha$", "τ": r"$\tau$", "√": r"$\surd$", "²": r"$^2$"}


def in_panel(name, panel):
    """panel None: every panel; a tuple: any of them; else that one."""
    return panel is None or (name in panel if isinstance(panel, tuple) else name == panel)


class Figure:
    """A figure being drawn and what it records (sec. 4-4): the drawn and the not drawn items, the rule results, the
    marks, the axis ranges and the caption's notes."""

    def __init__(self, name, width_in, height_pt, tr, wd=None):
        self.name, self.tr = name, tr
        self.wd = wd or Words()  # revision 3: the figure's words (figure_words)
        self.compare = None  # revision 3.1: the caption's first sentence (sec. 16-9 (1))
        self.terms_always = ()  # Terms put in whatever the figure shows (C's and D's average, 16-11 (3))
        self.W, self.H = width_in * 72.0, height_pt
        self.fig = plt.figure(figsize=(width_in, height_pt / 72.0), dpi=DPI)
        self.drawn, self.not_drawn, self.rules, self.marks, self.ranges, self.notes = [], [], [], [], {}, []
        self.unmapped, self.band_boxes, self.ratio_axes, self.note_lines = set(), {}, [], []
        self.caption, self.caption_japanese = [], 0
        self.symbol_places = []  # (axes, the symbols' text, the names of the points it belongs to)
        self.sections = []  # § (sec. 4-9): (row name, null points), in the caption
        self.layout = None  # A-D: the top legend's rows (and B-D: the axes' height), recorded
        self.q2_inputs = False  # the caption names aggregate's outputs too
        self.two = frozenset()  # the notes given two lines (sec. 4-5 (5), revision 2.1)
        self.wants_two = set()  # the notes that do not fit one line even without the symbols
        # Revision 4 and 4.2 (sec. 16-14 (10), 16-16 (4)), D only: its Terms are a fixed list, two of them with
        # phrases of its own, the sentences between the marks and the Inputs sentence, a function giving the sentence
        # of where the symbols present are drawn (a point drawn in two panels is then counted once), and an SVG file
        self.terms_fixed, self.term_phrase, self.parts_end, self.symbol_where, self.svg = None, {}, [], None, False

    # placing, in pt from the left and from the top of the figure
    def axes(self, left, top, width, height):
        return self.fig.add_axes([left / self.W, (self.H - top - height) / self.H, width / self.W, height / self.H])

    def text(self, left, top, s, size=FS, ha="left", **kw):
        return self.fig.text(left / self.W, 1 - top / self.H, math_text(s), va="top", ha=ha, fontsize=size, **kw)

    def heading(self, left, top, width, s, color=None, lines=1):
        """A heading; with color on a band, as high as lines lines of the heading (revision 3: a title on two)."""
        if color:
            hb = HB + extra_lines(lines, FS_HEAD)
            self.fig.patches.append(Rectangle((left / self.W, 1 - (top + hb) / self.H), width / self.W, hb / self.H,
                                              transform=self.fig.transFigure, color=color, lw=0, zorder=0))
            return self.text(left + 3, top + 2.2, s, size=FS_HEAD, color="white", gid=OV.HEADING)
        return self.text(left, top + 1, s, size=FS_HEAD, gid=OV.HEADING)

    # what is recorded
    def en(self, ja):
        got = mark_en(self.tr, ja)
        if got == S.OTHER:
            self.unmapped.add(str(ja))
        return got

    def miss(self, panel, item, state, reason=None, what="point", n=None):
        """An item not drawn; n, the points it stands for (B and F5 count points, sec. 15-5)."""
        x = dict(panel=panel, item=item, what=what, state=state, state_en=self.en(state), reason=reason,
                 reason_en=self.en(reason) if reason else None)
        if n is not None:
            x["points"] = n
        self.not_drawn.append(x)

    def rule(self, panel, item, text):
        self.rules.append(dict(panel=panel, item=item, text=text, text_en=self.en(text)))

    def mark(self, panel, item, symbol, texts, in_figure=True):
        """A mark of an item; in_figure False: its symbol is not put on the point (D and F7 but the main test's two
        rows, revision 2.1), it is in the caption's list and T8 only."""
        self.marks.append(dict(panel=panel, item=item, symbol=symbol, texts=list(texts),
                               texts_en=[self.en(t) for t in texts], **({} if in_figure else dict(in_figure=False))))

    def count(self, panel=None, points=False):
        """The not-drawn count; with points (B and F5, sec. 15-5) the points the items stand for ("1 point")."""
        nd = [x for x in self.not_drawn if in_panel(x["panel"], panel)]
        rr = [x for x in self.rules if in_panel(x["panel"], panel)]
        n = sum(x.get("points", 1) for x in nd) if points else len(nd)
        s = self.wd.w("Not drawn: {n} (caption)", n=f"{n}" + ((" point" if n == 1 else " points") if points else "")
                      ) if nd else "Not drawn: none"
        if rr:
            s += "; " + self.wd.w("Rule result: {n} (caption)", n=len(rr))
        return s

    SYMBOL_OLD = {"†": "† extended on Anvil (case C)", "‡": "‡ 4× LR taken from another β"}

    def symbol_words(self, s, record=False):
        """The words of a symbol on a figure (revision 3, sec. 16-3.1): † and ‡ in FIG_WORDS, ¶ as before; recorded
        in figure_words only when the note keeps them."""
        old = self.SYMBOL_OLD.get(s)
        if not old:
            return SYMBOL_TEXT[s]
        return (self.wd.w(old) if record else S.FIG_WORDS[old][0])[2:]

    def note_line(self, left, top, prefix="", panel=None, right=4.0, edge=None, points=False, key="note"):
        """Sec. 4-5 with revision 2.1: the note outside the frames, one line, in these steps until it fits: (1) the
        count of what is not drawn, the rule results and the symbols with their words and counts, (2) the symbols and
        counts only, "see caption" (revision 1), (3) the symbols only, "see caption", (4) no symbol (they are all in
        the caption), (5) the words of (4) on two lines, given to the notes in self.two (the figure is then drawn again
        with the room below the panel, sec. 8); a note that needs (5) and has not got it is added to self.wants_two.
        What always stays, in this order: prefix (D's "§ applies", revision 4), "Not drawn: n (caption)". edge: the x in pt the line must end before (else the figure's right side less right). Only the
        symbols put on points are counted here."""
        used = {}
        for m in self.marks:
            if m["symbol"] in SYMBOLS and m.get("in_figure", True) and in_panel(m["panel"], panel):
                used[m["symbol"]] = used.get(m["symbol"], 0) + 1
        syms = [s for s in SYMBOLS if s in used]
        head = prefix + self.count(panel, points)
        tries = [head + "".join(f" · {s} {self.symbol_words(s)} ({used[s]})" for s in syms)]
        if syms:
            tries += [head + " · " + " · ".join(f"{s} ({used[s]})" for s in syms) + ", see caption",
                      head + " · " + "".join(syms) + " see caption", head]
        t = self.text(left, top, tries[0])
        limit = (edge if edge is not None else self.W - right) * self.fig.dpi / 72.0
        rend = self.fig.canvas.get_renderer()
        fits = False
        for s in tries:
            t.set_text(s)
            if t.get_window_extent(renderer=rend).x1 <= limit:
                fits = True
                break
        lines = [t.get_text()]
        if not fits and key in self.two:  # (5): cut after a full stop or "; ", the first line as long as fits
            cuts = [m.end() for m in re.finditer(r"\. |; ", head)]
            first = next((c for c in reversed(cuts) if text_width(head[:c].rstrip()) * self.fig.dpi / 72.0
                          <= limit - t.get_window_extent(renderer=rend).x0), cuts[0] if cuts else len(head))
            lines = [head[:first].rstrip(), head[first:]]
            t.set_text(lines[0])
            self.text(left, top + LH, lines[1])
        elif not fits:
            self.wants_two.add(key)
        if syms and t.get_text() == tries[0]:
            for s in syms:
                self.symbol_words(s, record=True)
        self.note_lines.append(dict(panel=list(panel) if isinstance(panel, tuple) else panel, text=" ".join(lines),
                                    lines=len(lines)))
        return t



# ----------------------------------------------------------------------------- drawing

def fill_kw(how, color):
    """Sec. 4-6: tested filled, interpolated white, from_beta left half."""
    if how == "tested":
        return dict(fillstyle="full", markerfacecolor=color)
    if how == "interpolated":
        return dict(fillstyle="full", markerfacecolor="white")
    return dict(fillstyle="left", markerfacecolor=color, markerfacecoloralt="white")


def log_range(items, pad, default, extra=()):
    """Sec. 4-10: from the drawn points' estimates and the positive, finite ends of their intervals."""
    vals = [it["y"] for it in items] + [e for it in items for e in (it.get("lo"), it.get("hi")) if finite_pos(e)]
    vals = [v for v in vals + list(extra) if finite_pos(v)]
    if not items or not vals:
        return default, False
    return (min(vals) / pad, max(vals) * pad), True


def lin_range(items, extra=(), frac=0.15, least=0.01, default=(0.0, 1.0)):
    """Sec. 4-10 (revision 1): the points, their finite interval ends and the extra values (reference lines, band
    ends), with 15% of the width added on both sides; least only where the width is 0."""
    vals = [it["y"] for it in items] + [e for it in items for e in (it.get("lo"), it.get("hi"))
                                        if e is not None and math.isfinite(e)]
    vals += list(extra)
    if not items:
        return default, False
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * frac if hi > lo else least
    return (lo - pad, hi + pad), True


RATIO_TICKS = (0.25, 0.5, 2 / 3, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 4.0)


def set_ratio_ticks(ax, ticks):
    ax.yaxis.set_major_locator(FixedLocator(list(ticks)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.3g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def ratio_axis(F, ax, ylim):
    """Sec. 4-10 (revision 1, 20:00 EST): a log2 ratio axis with decimal ticks chosen from the candidates inside the
    range, in this order, each kept only if its label overlaps no label already kept: 1; the candidate nearest the
    lower end, then the one nearest the upper end; the others by their nearness to 1. Fewer than three may stay.
    Returns the ticks."""
    ax.set_yscale("log", base=2)
    ax.set_ylim(*ylim)
    inside = [v for v in RATIO_TICKS if ylim[0] <= v <= ylim[1]]
    set_ratio_ticks(ax, inside)
    F.fig.canvas.draw()
    r = F.fig.canvas.get_renderer()
    eps = OV.EPS_PT * F.fig.dpi / 72.0
    boxes = {v: lab.get_window_extent(renderer=r) for v, lab in zip(ax.yaxis.get_ticklocs(), ax.get_yticklabels())}
    order = ([1.0] if 1.0 in inside else []) + ([min(inside), max(inside)] if inside else [])
    order += sorted(inside, key=lambda v: abs(math.log(v)))
    kept = []
    for v in order:
        if v not in kept and not any(OV._overlap(boxes[v], boxes[k], eps) for k in kept):
            kept.append(v)
    ticks = sorted(kept)
    set_ratio_ticks(ax, ticks)
    F.ratio_axes.append((ax, ticks))
    return ticks


def gapped_bands(ax, spans, gap_pt=2.0):
    """F3 (revision 1): the bands (x0, x1) of one panel, each shortened by half the gap where it meets another, so
    that a white gap of gap_pt separates bands side by side. Returns the spans to draw."""
    lo, hi = ax.get_xlim()
    per_unit = ax.bbox.width / math.log2(hi / lo)  # display px per doubling
    f = 2 ** (gap_pt / 2 * ax.figure.dpi / 72.0 / per_unit)
    edges = [e for x0, x1 in spans for e in (x0, x1)]
    return [(x0 * f if edges.count(x0) > 1 else x0, x1 / f if edges.count(x1) > 1 else x1) for x0, x1 in spans]


def draw_items(F, ax, items, ylim, log=True, xlim=None):
    """The points with their intervals; an end at 0 (log axis) or +inf is an arrow to the frame's edge. An item with
    xlo and xhi has its interval across (C and F6: B-hat's), on a log x axis. A point that is not a K* point (how None:
    B-D, F5-F7) is filled whole: the white and the left-half fills mean the LR source only (sec. 4-6)."""
    for it in items:
        x, y, lo, hi, c = it["x"], it["y"], it.get("lo"), it.get("hi"), it["color"]
        z = it.get("z", 3)
        lw = it.get("lw", 0.7)
        a_ = it.get("alpha", 1.0)
        if lo is not None and hi is not None:
            down = lo <= 0 if log else False
            up = math.isinf(hi)
            a = ylim[0] if down else lo
            b = ylim[1] if up else hi
            ax.vlines([x], [y if down else a], [y if up else b], colors=c, lw=lw, zorder=z, label=it["name"],
                      alpha=a_)
            for flag, edge in ((down, ylim[0]), (up, ylim[1])):
                if flag:
                    ax.add_patch(FancyArrowPatch((x, y), (x, edge), arrowstyle="-|>", mutation_scale=5, lw=lw,
                                                 color=c, shrinkA=0, shrinkB=0, zorder=z, label=it["name"], alpha=a_))
        xlo, xhi = it.get("xlo"), it.get("xhi")
        if xlo is not None and xhi is not None:
            left, right = xlo <= 0, math.isinf(xhi)
            ax.hlines([y], [x if left else xlo], [x if right else xhi], colors=c, lw=lw, zorder=z, label=it["name"],
                      alpha=a_)
            for flag, edge in ((left, xlim[0]), (right, xlim[1])):
                if flag:
                    ax.add_patch(FancyArrowPatch((x, y), (edge, y), arrowstyle="-|>", mutation_scale=5, lw=lw,
                                                 color=c, shrinkA=0, shrinkB=0, zorder=z, label=it["name"], alpha=a_))
        if it.get("how"):
            kw = fill_kw(it["how"], c)
        else:
            kw = dict(fillstyle="full", markerfacecolor=c)
        ax.plot([x], [y], linestyle="none", marker=it["marker"], ms=it.get("ms", MS), mec=c, mew=it.get("mew", 0.7),
                zorder=z + 1, label=it["name"], alpha=a_, **kw)
        F.drawn.append(dict(panel=it["panel"], item=it["name"], what="point", x=x, y=y, low=lo, high=hi,
                            how=it.get("how"), marker=it["marker"], fillstyle=kw["fillstyle"],
                            facecolor=kw["markerfacecolor"], **({} if xlo is None else dict(x_low=xlo, x_high=xhi)),
                            **it.get("record", {})))


CANDIDATES = tuple([("top", 0, d, "center", "bottom") for d in (2.0, 11.0)]
                   + [("bottom", 0, -d, "center", "top") for d in (2.0, 11.0)]
                   + [("y", s * d, 0, "left" if s > 0 else "right", "center") for d in (4.0, 10.0) for s in (1, -1)]
                   + [("top", s * 7.0, 2.0, "left" if s > 0 else "right", "bottom") for s in (1, -1)]
                   + [("bottom", s * 7.0, -2.0, "left" if s > 0 else "right", "top") for s in (1, -1)]
                   + [("top", 0, 20.0, "center", "bottom"), ("bottom", 0, -20.0, "center", "top")]
                   + [("y", s * 16.0, 0, "left" if s > 0 else "right", "center") for s in (1, -1)])
SYMBOLS = ("†", "‡", "¶")
# With nearest (revision 1.1), after CANDIDATES: places on rings round the point itself (radius in pt, angle in
# degrees from the right, counter-clockwise), the nearer rings first
RING = tuple(("y", r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), "center", "center")
             for rs, step in (((7.0, 10.0, 13.0, 17.0, 22.0), 15), ([5.0 + 0.5 * i for i in range(60)], 3))
             for r in rs for a in range(0, 360, step))


def place_symbols(F, ax, items, ylim, log=True, nearest=True, extra=()):
    """Sec. 4-9: the symbols next to their points, at the first place among above the interval, below it, right and
    left that overlaps nothing; the first place if none is free (the overlap check then reports it). With nearest
    (revision 1.1 for A and F3; revision 2, sec. 15-3, every figure) a place must also have its centre nearer to its
    own point than to any other point of the panel (extra: [(name, x, y)] of points that are not items, D's star);
    if no free place is, the first such place is taken even if it overlaps (the overlap check then reports it), since
    a symbol read as another point's is worse than a reported overlap."""
    marked = [it for it in items if it.get("syms")]
    if not marked:
        return
    fig = F.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    shapes = OV.drawn_shapes(ax, px)
    taken = [t.get_window_extent(renderer=r) for t, _ in OV.texts_of(fig)]
    frame = ax.bbox
    centres = [(it["name"], ax.transData.transform((it["x"], it["y"]))) for it in items]
    centres += [(n, ax.transData.transform((x, y))) for n, x, y in extra]

    def near(b, names):
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        own = min(math.hypot(cx - x, cy - y) for n, (x, y) in centres if n in names)
        return all(own < math.hypot(cx - x, cy - y) for n, (x, y) in centres if n not in names)
    todo = []  # points drawn on the same place in the same colour carry one string of their symbols
    for it in marked:
        px_at = ax.transData.transform((it["x"], it["y"]))
        twin = next((g for g in todo if g["color"] == it["color"] and abs(g["at"][0] - px_at[0]) <= px
                     and abs(g["at"][1] - px_at[1]) <= px), None)
        if twin is None:
            todo.append(dict(it, at=px_at, members=[it]))
            continue
        twin["members"].append(it)
        twin["syms"] = [sm for sm in SYMBOLS if any(sm in m["syms"] for m in twin["members"])]
        his = [m["hi"] for m in twin["members"] if m.get("hi") is not None]
        los = [m["lo"] for m in twin["members"] if m.get("lo") is not None]
        twin["hi"], twin["lo"] = (max(his) if his else None), (min(los) if los else None)
    for it in todo:
        s = "".join(it["syms"])
        hi = it["hi"] if it.get("hi") is not None and math.isfinite(it["hi"]) else ylim[1]
        lo = it["lo"] if it.get("lo") is not None and (it["lo"] > 0 or not log) else ylim[0]
        tried, chosen, names = [], None, {m["name"] for m in it["members"]}
        for where, dx, dy, ha, va in CANDIDATES + (RING if nearest else ()):
            y = {"top": hi if it.get("hi") is not None else it["y"],
                 "bottom": lo if it.get("lo") is not None else it["y"], "y": it["y"]}[where]
            t = ax.annotate(s, xy=(it["x"], y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=FS, color=it["color"], annotation_clip=False, zorder=6)
            b = t.get_window_extent(renderer=r)
            free = (b.x0 >= frame.x0 and b.x1 <= frame.x1 and b.y0 >= frame.y0 and b.y1 <= frame.y1
                    and not any(OV._hits(k, g, b) for _, k, g in shapes)
                    and not any(OV._overlap(b, o, 0) for o in taken))
            if free and (not nearest or near(b, names)):
                chosen = (t, b)
                break
            tried.append((t, b))
        if chosen is None:
            first = next((i for i, (_, b) in enumerate(tried) if nearest and near(b, names)), 0)
            chosen = tried.pop(first)
        for t, _ in tried:
            t.remove()
        taken.append(chosen[1])
        F.symbol_places.append((ax, chosen[0], [m["name"] for m in it["members"]]))
        for m in it["members"]:
            for sym in m["syms"]:
                F.mark(m["panel"], m["name"], sym, m.get("sym_texts", {}).get(sym, []))


def batch_axis(ax, two_lines=True):
    ax.set_xscale("log", base=2)
    ax.set_xlim(BATCHES[0] / 1.3, BATCHES[-1] * 1.3)
    ax.set_xticks(list(BATCHES))
    ax.set_xticklabels([f"$2^{{{int(math.log2(b))}}}$" + ("\n" if two_lines else " ") + batch_label(b)
                        for b in BATCHES])
    ax.xaxis.set_minor_locator(NullLocator())


def pair_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xlim(BATCHES[0] / 1.3, BATCHES[-1] * 1.3)
    names = [FIT.SF.r_name(b) for b in BATCHES[:-1]]
    ax.set_xticks([pair_x(n) for n in names])
    ax.set_xticklabels([S.pair_label(n).replace("→", "→\n") for n in names])
    ax.xaxis.set_minor_locator(NullLocator())


def ref_line(ax, y, label):
    ax.axhline(y, color=GRAY, ls=":", lw=0.6, zorder=1, label=label)


def no_value(F, panel, left=None, top=None, width=None):
    """Sec. 4-10: a panel without a point to draw says so outside its frame (at the right end of the line given)."""
    F.notes.append(dict(panel=panel, text="No value to draw"))
    if left is not None:
        F.text(left + width, top, "No value to draw", ha="right")


def opt_handle(m, lines=True):
    return Line2D([], [], color=COLOR[m], marker=MARKER[m], linestyle=DASH[m] if lines else "none", lw=LW_JOIN, ms=MS,
                  mew=0.7)


def how_handle(h):
    return Line2D([], [], color=BLACK, marker="o", linestyle="none", ms=MS, mew=0.7, **fill_kw(h, BLACK))


LR_HEADING = "LR tested / LR interpolated / LR from β"  # FIG_WORDS's key of the heading "Learning rate:"
# pt: a legend row of one line, of two lines, each further line (measured: 9.6, 25.8 and 12.1 pt with 2.4 pt
# between rows); the gap after a row's heading
LEG_ROW, LEG_TWO, LEG_LINE, HEAD_GAP = 12.0, 28.2, 12.1, 4.0


def entry_width(lab):
    """The width in pt of a legend entry (handle 1.6 em, its pad 0.4 em, the column spacing 0.9 em at 8 pt)."""
    return 12.8 + 3.2 + max(text_width(x) for x in lab.split("\n")) + 7.2


def fit_label(lab, width):
    """A label whose entry is wider than width pt, broken between words (a placement only, sec. 8)."""
    if entry_width(lab) <= width:
        return lab
    return "\n".join(wrap_lines(lab, width - 23.2))


def plan_legend(width, groups):
    """Revision 3: the rows of the legend groups [(heading or None, [(handle, label)])], each group packed into rows
    that fit width pt after its heading (each entry in the first row with room for it), a label too wide for a row
    alone broken into lines. Returns [(heading or None, indent, [(handle, label)], height)]."""
    out = []
    for heading, entries in groups:
        hw = text_width(heading) + HEAD_GAP if heading else 0.0
        rows, used = [], []
        for h, lab in entries:
            lab = fit_label(lab, width - hw)
            w = entry_width(lab)
            i = next((i for i, u in enumerate(used) if u + w <= width - hw), None)
            if i is None:
                rows.append([])
                used.append(0.0)
                i = len(rows) - 1
            rows[i].append((h, lab))
            used[i] += w
        for k, row in enumerate(rows):
            lines = max(lab.count("\n") + 1 for _, lab in row)
            out.append((heading if k == 0 else None, hw, row, LEG_ROW if lines == 1 else LEG_TWO + LEG_LINE * (lines - 2)))
    return out


def legend_height(rows):
    return sum(r[3] for r in rows)


def draw_legend(F, left, top, rows, centre=None):
    """The rows of plan_legend from (left, top) in pt, left-aligned, or each row centred in a width of centre pt from
    left; a heading is a text before its row's entries. Returns the height used."""
    y = top
    for heading, hw, row, h in rows:
        x = left
        if centre is not None:
            x = left + (centre - hw - sum(entry_width(lab) for _, lab in row) + 7.2) / 2
        if heading:
            F.text(x, y + 0.8, heading)  # its top level with the entries' (0.8 pt below the legend's top)
        F.fig.legend(handles=[hh for hh, _ in row], labels=[math_text(lab) for _, lab in row], loc="upper left",
                     bbox_to_anchor=((x + hw) / F.W, 1 - y / F.H), ncol=len(row), frameon=False, handlelength=1.6,
                     handleheight=0.8, handletextpad=0.4, columnspacing=0.9, borderaxespad=0, borderpad=0.1,
                     handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
        y += h
    return y - top


def opt_entries(wd, methods=METHODS, lines=True):
    """The optimizers' legend entries in their long forms (revision 3, sec. 16-3.1 and P4)."""
    return [(opt_handle(m, lines), wd.w(NAME[m])) for m in methods]


def lr_group(wd, short=False):
    """The learning rate's sources under the heading "Learning rate:" (sec. 16-3.1)."""
    return (wd.w(LR_HEADING), [(how_handle(h), wd.w(HOW_TEXT[h], short=short)) for h in HOWS])


def top_legend(wd, width, lr=True):
    """Revision 3 (sec. 16-2 P4, P6; 16-9 (7)): the rows on top of A (and B-D, revision 3.2): the pair of weight
    decay (orange), the pair of Hyperball (blue), and with lr the learning rate's sources (sec. 16-11 (1): A only of
    these); a group that does not fit one row takes its short forms (recorded "short"). The "Pairs compared" line is
    not a legend row."""
    rows = []
    for which in (("muonw", "muon1"), ("muonh", "muon2")) + (("lr",) if lr else ()):
        for short in (False, True):
            probe = Words()
            group = lr_group(probe, short) if which == "lr" else (
                None, [(opt_handle(m), probe.w(NAME[m], short=short)) for m in which])
            got = plan_legend(width, [group])
            if len(got) == 1 or short:
                break
        if which == "lr":
            lr_group(wd, short)
        else:
            for m in which:
                wd.w(NAME[m], short=short)
        rows += got
    return rows


def band_label(F, ax, x0, x1, text, color):
    """The name of a band above the frame (two lines are kept there): centred on the band, or against the frame's
    end it would leave; on the second line if the first already holds a name it would touch."""
    r = F.fig.canvas.get_renderer()
    taken = F.band_boxes.setdefault(id(ax), [])
    first = None
    for level in range(2):
        kw = dict(xytext=(0, 2 + level * LH), textcoords="offset points", va="bottom", fontsize=FS, color=color,
                  annotation_clip=False)
        t = ax.annotate(text, xy=(math.sqrt(x0 * x1), 1), xycoords=("data", "axes fraction"), ha="center", **kw)
        b = t.get_window_extent(renderer=r)
        if b.x1 > ax.bbox.x1 or b.x0 < ax.bbox.x0:
            right = b.x1 > ax.bbox.x1
            t.remove()
            t = ax.annotate(text, xy=(1 if right else 0, 1), xycoords="axes fraction",
                            ha="right" if right else "left", **kw)
            b = t.get_window_extent(renderer=r)
        if not any(OV._overlap(b, o, 0) for o in taken):
            if first is not None:
                first[0].remove()
            taken.append(b)
            return t
        if first is None:
            first = (t, b)
        else:
            t.remove()
    taken.append(first[1])
    return first[0]


# ----------------------------------------------------------------------------- A (sec. 5)

def panel_A(F, d, ax, panel="A"):
    """K* of the four optimizers at beta 0.95 (state 同定 only), each optimizer's drawn points joined in batch order
    and broken at a point not drawn (revision 1.1), the perfect-scaling lines through the drawn 1x points, the
    measured CBS bands of the optimizers whose cbs.status is 決まる."""
    items, at = [], {}
    for m in METHODS:
        for b in BATCHES:
            p = d.point(m, BASE_BETA, b)
            if p["state"] != FIT.IDENT or not finite_pos(p["kstar"]):
                F.miss(panel, point_label(p), p["state"])
                continue
            syms = point_symbols(p)
            items.append(dict(panel=panel, name=point_label(p), x=b * OFFSET_A[m], y=p["kstar"], lo=p["low"],
                              hi=p["high"], color=COLOR[m], marker=MARKER[m], how=p["how"], syms=syms,
                              sym_texts={"†": [CASE_C_MARK], "¶": [x for x in p["marks"] if x != CASE_C_MARK]
                                         + ([f"check_status: {p['check_status']}"]
                                            if p["check_status"] not in CHECK_DONE else [])}))
            at[(m, b)] = items[-1]
    ylim, has = log_range(items, 1.5, (1e3, 1e7))
    ax.set_yscale("log")
    batch_axis(ax)
    ax.set_ylim(*ylim)
    F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), yscale="log", xscale="log2")
    if not has:
        no_value(F, panel)
    lo_x, hi_x = ax.get_xlim()
    xs = [lo_x * (hi_x / lo_x) ** (i / 200) for i in range(201)]
    for m in METHODS:
        p1 = d.point(m, BASE_BETA, X1)
        if (m, X1) in at:  # moved as its points are, so that it passes through the drawn 1x point
            k1, x1 = p1["kstar"], X1 * OFFSET_A[m]
            ax.plot(xs, [k1 * x1 / x for x in xs], linestyle=":", lw=LW_PERFECT, color=COLOR[m], zorder=2,
                    label=f"{NAME[m]} perfect scaling")
            F.drawn.append(dict(panel=panel, item=f"{NAME[m]} perfect scaling", what="line", through=k1, at_x=x1))
        else:
            F.miss(panel, f"{NAME[m]} perfect-scaling line (1× point)", p1["state"], what="line")
    for m in METHODS:
        runs, cur = [], []
        for b in BATCHES:  # a point not drawn ends a run; a run of one point is the point alone
            if (m, b) in at:
                cur.append(at[(m, b)])
            else:
                runs.append(cur)
                cur = []
        runs.append(cur)
        for run_ in (r for r in runs if len(r) >= 2):
            ax.plot([it["x"] for it in run_], [it["y"] for it in run_], linestyle=DASH[m], lw=LW_JOIN,
                    color=COLOR[m], zorder=2, label=f"{NAME[m]} joining line")
            F.drawn.append(dict(panel=panel, item=f"{NAME[m]} joining line", what="line",
                                points=[it["name"] for it in run_]))
    groups = {}
    for m in METHODS:
        c = d.q2cond[(m, BASE_BETA)]["cbs"]
        tokens = pair_tokens(c, "t12s33_q2_input.json")
        if c.get("status") == DECIDED and tokens:
            groups.setdefault(tokens, []).append(m)
        elif c.get("status") == CASE4:
            F.rule(panel, f"{NAME[m]} measured CBS", c["status"])
        else:
            F.miss(panel, f"{NAME[m]} measured CBS band", c.get("status"), what="band")
    for tokens, ms in groups.items():
        pairs = {PAIR_OF[m] for m in ms}
        color = ORANGE if pairs == {"WD"} else BLUE if pairs == {"Hyperball"} else GRAY
        ax.axvspan(tokens[0], tokens[1], color=color, alpha=0.15, lw=0, zorder=0)
        band_label(F, ax, tokens[0], tokens[1], ", ".join(NAME[m] for m in ms), GRAY_TEXT if color == GRAY else color)
        F.drawn.append(dict(panel=panel, item="measured CBS band", what="band", tokens=list(tokens),
                            members=[NAME[m] for m in ms], color=color))
    draw_items(F, ax, items, ylim)
    ax.set_xlabel(XLABEL_BATCH)
    ax.set_ylabel(F.wd.w(YLABEL_K))
    fit_ylabel(ax, ax.bbox.height * 72.0 / F.fig.dpi)
    place_symbols(F, ax, items, ylim, nearest=True)
    return items


def a_legend(wd):
    """Revision 1.1: the band's legend outside the frame (a white box with a gray edge, since a gray fill means a band
    of mixed pairs, and the band's name); revision 3 (sec. 16-3.2 A): the dotted perfect-scaling lines too."""
    return [(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRAY, lw=0.6), wd.w(BAND_NAME)),
            (Line2D([], [], color=BLACK, ls=":", lw=LW_PERFECT), wd.w("[A's dotted lines]"))]


def note_words(wd, *keys):
    """The caption sentences of CAPTION_NOTE in the words of revision 3 (16-5, 16-9 (3)); a sentence revision 3.1
    leaves out is dropped. The word steps are applied when the caption is written."""
    out = [wd.w(CAPTION_NOTE[k]) if CAPTION_NOTE[k] in S.FIG_WORDS else wd.sub(CAPTION_NOTE[k], NOTE_PHRASES)
           for k in keys]
    return [s for s in out if s]


def caption_note(key):
    """A note of CAPTION_NOTE as a caption writes it in revision 3 (the tests' reference; nothing recorded)."""
    return " ".join(S.word_steps(x)[0] for x in note_words(Words(), key))


def fig_A(d, tr, two=frozenset()):
    """Revision 3: the rows of the legends grow the figure (its axes keep revision 2.1's height)."""
    wd = Words()
    grow = LH if "note" in two else 0.0  # sec. 4-5 (5): a second note line below
    left, right = 44.0, 10.0
    W = W_IN * 72
    top_rows = top_legend(wd, W - 8)
    a_rows = plan_legend(W - 7 - 4, [(None, a_legend(wd))])
    a_h = legend_height(a_rows)
    F = Figure("t12_fig_A", W_IN, 3.75 * 72 + legend_height(top_rows) - LH + a_h - LH + grow, tr, wd)
    F.two = two
    top = 3.0
    top += draw_legend(F, 4, top, top_rows, centre=F.W - 8) + 2
    F.text(F.W / 2, top, wd.w(COMPARED), ha="center")
    top += LH + 3
    F.heading(4, top, F.W - 4 - right + 6, TITLE_A, HEAD["A"])
    top += HB + 2
    F.text(7, top, QUESTION_A)
    top += LH + 2 * LH + 1
    bottom = TICK2 + XL + a_h + LH + 4 + grow
    ax = F.axes(left, top, F.W - left - right, F.H - top - bottom)
    panel_A(F, d, ax)
    y = top + (F.H - top - bottom) + TICK2 + XL
    draw_legend(F, 7, y, a_rows)
    prefix = "No value to draw. " if any(n["panel"] == "A" for n in F.notes) else ""
    F.note_line(7, y + a_h, prefix, panel="A")
    F.compare = COMPARE["A"]
    F.caption = note_words(wd, "A", "dotted", "band", "kstar")
    F.layout = dict(top_legend_rows=len(top_rows))
    return F


# ----------------------------------------------------------------------------- F1 (sec. 6)

def text_width(s, size=FS):
    """The width in pt of a line of STIX text (for the line breaks of F1's table), mathtext read as matplotlib reads
    it (two $ or more)."""
    s = math_text(s)
    w, _, _ = TextToPath().get_text_width_height_descent(s, FontProperties(family="STIXGeneral", size=size),
                                                         s.count("$") >= 2)
    return w


def wrapped(s, width):
    """Lines of s broken between words so that each fits width pt (a placement only, sec. 8)."""
    out, line = [], ""
    for w in s.split(" "):
        cand = f"{line} {w}" if line else w
        if line and text_width(cand) > width:
            out.append(line)
            line = "  " + w
        else:
            line = cand
    return out + [line]


def compare_label(text, part):
    """F1 (revision 1): the y-axis name from 14-8's ratio_of or difference_of ("muon1÷muonw", "muon1−muonw")."""
    m = re.fullmatch(r"(muonw|muon1|muonh|muon2)([÷−])(muonw|muon1|muonh|muon2)", text or "")
    if m is None or m[2] != {"ratio": "÷", "diff": "−"}[part]:
        raise Stopped("a comparison's ratio_of or difference_of is not <method>÷<method> or <method>−<method>")
    a, b = NAME[m[1]], NAME[m[3]]
    return f"K*({a}) / K*({b})" if part == "ratio" else f"r({a}) − r({b})"


def heading_lines(text, width):
    """A heading broken between words into lines that fit width pt (a placement only, sec. 8)."""
    return "\n".join(wrap_lines(text, width, size=FS_HEAD))


def extra_lines(n, size=FS):
    """The height in pt that lines 2..n of one text of n lines add (measured with STIX: the second line 2.02 times
    the size, each further 1.51 times)."""
    return 0.0 if n <= 1 else size * (2.02 + 1.51 * (n - 2))


def face_state(wd, text):
    """A translated state on a figure (F1's table, F2's verdicts): FIG_WORDS's phrases, then the word steps."""
    return wd.ws(wd.sub(text, ("within LR-grid band", "not distinguishable (no CI)", "WD effect")))


def f1_items(d, name):
    """F1's items of a comparison by part ("ratio", "diff"): (items, bands, the items not drawn as (panel, item,
    state, reason)), read only (the ranges of F1a and F1b are made from both comparisons' items, sec. 16-13 (1))."""
    c = d.result["comparisons"][name]
    m1, m2 = FIT.COMPARISONS[name][:2]
    color = COLOR[m1]
    changes = sigma_changes(d)
    out = {}
    for part in ("ratio", "diff"):
        panel = f"F1 {name} {part}"
        items, bands, misses = [], [], []
        for row in (c["ratio"] if part == "ratio" else c["r_difference"]):
            if part == "ratio":
                b = row.get("batch")
                item, key, x = f"{name} K* ratio {batch_label(b)}", str(row.get("b")), b
                hows = [d.point(mm, BASE_BETA, b)["how"] for mm in (m1, m2)]
            else:
                item = f"{name} r(b) difference {S.pair_label(row.get('pair'))}"
                key, x, b = row.get("pair"), pair_x(row.get("pair")), pair_batch(row.get("pair"))
                hows = [d.point(mm, BASE_BETA, bb)["how"] for mm in (m1, m2) for bb in (b, 2 * b)]
            v, word = value_of(row, "t12s33_result.json comparisons")
            if v is None:
                misses.append((panel, item, row.get("state") or word, row.get("reason")))
                continue
            lo, hi = interval_of(row, "t12s33_result.json comparisons")
            texts = quantity_marks(row) + (["σ̂で判定が変わる"] if (name, key) in changes else [])
            items.append(dict(panel=panel, name=item, x=x, y=v, lo=lo, hi=hi, color=color, marker=COMPARE_MARKER,
                              how=weakest(hows), syms=["¶"] if texts else [], sym_texts={"¶": texts}))
            if isinstance(row.get("band"), list):
                bands.append((x, [num(e, "t12s33_result.json comparisons") for e in row["band"]]))
        out[part] = (items, bands, misses)
    return out


def fig_F1_one(d, tr, name, two=frozenset()):
    """WD or Hyperball (S3), revision 3.4 (sec. 16-13 (1)): one comparison per figure, its two panels side by side
    (per batch the K* ratio with the LR-grid band, per pair the difference of r(b) with its band), its legend with
    the learning rate's row, and below its states, effect, items compared and the chance of a false 区別できる. The y
    ranges are revision 2.1's F1's, made from both comparisons' items."""
    wd = Words()
    c = d.result["comparisons"][name]
    m1 = FIT.COMPARISONS[name][0]
    color = COLOR[m1]
    W = W_IN * 72
    rows = [wd.w("K* ratio {b}", b=batch_label(row.get("batch"))) + ": " + face_state(wd, tr(d_state(row)))
            for row in c["ratio"]]
    rows += [wd.w("r(b) difference {b}", b=S.pair_label(row.get("pair"))) + ": " + face_state(wd, tr(d_state(row)))
             for row in c["r_difference"]]
    rows.append(wd.w("Effect: ") + (face_state(wd, tr(c["effect"])) if c.get("effect") else "none")
                + (" ¶" if (name, "effect") in sigma_changes(d) else ""))
    rows.append(f"Items compared: {c.get('items_compared')} of {c.get('items')}")
    rows.append("Multiple comparisons: " + wd.ws(tr(c.get("multiple_comparison"))))
    table = [ln for r in rows for ln in wrapped(r, W - 8)]
    left, right = 44.0, 8.0
    colw = (W - 2 * left - right) / 2
    heads = {part: heading_lines(wd.w(f"{name}: " + ("K* ratio" if part == "ratio" else "r(b) difference")), colw)
             for part in ("ratio", "diff")}
    title_h = 13 + extra_lines(1 + max(h.count("\n") for h in heads.values()), FS_HEAD)
    block = title_h + LH + 100 + TICK2 + XL
    label = wd.w("WD: Muon1 vs MuonW") if name == "WD" else "Hyperball: Muon2 vs MuonH"
    leg = plan_legend(W - 8, [(None, [(Line2D([], [], color=color, marker=COMPARE_MARKER, linestyle="none", ms=MS,
                                              mew=0.7), label),
                                      (Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRAY, lw=0.6),
                                       wd.w("[F1's band]"))]), lr_group(wd)])
    H = 4 + 14 + legend_height(leg) + block + len(table) * LH + LH + 8 + (LH if "note" in two else 0.0)
    fig = "F1a" if name == "WD" else "F1b"
    F = Figure(f"t12_fig_{fig}", W_IN, H, tr, wd)
    F.two = two
    top = 4.0
    F.heading(4, top, 0, f"{fig}. " + wd.w(f"[{fig}'s title]"))
    top += 14
    top += draw_legend(F, 4, top, leg)
    both = {n: f1_items(d, n) for n in FIT.COMPARISONS}
    mine = both[name]
    made = []
    for col, part in enumerate(("ratio", "diff")):
        items, bands, misses = mine[part]
        for panel, item, state, reason in misses:
            F.miss(panel, item, state, reason)
        x0 = left + col * (colw + left)
        panel = f"F1 {name} {part}"
        F.heading(x0, top, 0, heads[part])
        if not items:
            no_value(F, panel, x0, top + title_h, colw)
        made.append((F.axes(x0, top + title_h + LH, colw, 100), part, items, bands, panel,
                     compare_label(c.get("ratio_of") if part == "ratio" else c.get("difference_of"), part)))
    for ax, part, items, bands, panel, ylabel in made:
        allitems = [it for n in FIT.COMPARISONS for it in both[n][part][0]]
        ends = [e for n in FIT.COMPARISONS for _, bb in both[n][part][1] for e in bb]
        if part == "ratio":
            ylim, _ = log_range(allitems, 1.2, (0.5, 2.0), extra=[1.0] + ends)
            ratio_axis(F, ax, ylim)
            batch_axis(ax)
            ax.set_xlabel(XLABEL_BATCH)
            ref_line(ax, 1.0, "1")
            if bands:
                ax.axhspan(bands[0][1][0], bands[0][1][1], color=color, alpha=0.15, lw=0, zorder=0)
        else:
            ylim, _ = lin_range(allitems, extra=[0.0] + ends)
            pair_axis(ax)
            ax.set_ylim(*ylim)
            ax.set_xlabel("Pair (b, 2b)")
            ref_line(ax, 0.0, "0")
            for x, (b0, b1) in bands:
                ax.add_patch(Rectangle((x / 2 ** 0.3, b0), x * 2 ** 0.3 - x / 2 ** 0.3, b1 - b0, color=color,
                                       alpha=0.15, lw=0, zorder=0))
        ax.set_ylabel(ylabel)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), xscale="log2",
                               yscale="log2" if part == "ratio" else "linear", ylabel=ylabel,
                               yticks=list(ax.get_yticks()) if part == "ratio" else None)
        draw_items(F, ax, items, ylim, log=part == "ratio")
        place_symbols(F, ax, items, ylim, log=part == "ratio")
    y = top + block
    for ja in [d_state(row) for row in c["ratio"] + c["r_difference"]] + [c.get("effect"), c.get("multiple_comparison")]:
        if ja:
            F.en(ja)  # the record's unmapped list
    for i, line in enumerate(table):
        F.text(4, y + i * LH, line)
    F.note_line(4, y + len(table) * LH)
    F.compare = COMPARE[fig]
    F.caption = note_words(wd, "F1") + [wd.w("Multiple comparisons: … (todo12.md 799)")]
    return F


def fig_F1a(d, tr, two=frozenset()):
    return fig_F1_one(d, tr, "WD", two)


def fig_F1b(d, tr, two=frozenset()):
    return fig_F1_one(d, tr, "Hyperball", two)


def d_state(row):
    """The Japanese state of a comparison row as the table names it (区別できる with its side)."""
    if row.get("state") == DISTINGUISHABLE and row.get("direction") in ("帯の上", "帯の下"):
        return f"{DISTINGUISHABLE}（{row['direction']}）"
    return row.get("state")


# ----------------------------------------------------------------------------- F2 (sec. 6)

def fig_F2(d, tr, two=frozenset()):
    """3-2's spread (S5): per method the final val loss of the counted runs of slots F, S2 and S3 at K = 3,250 (s32),
    placed by their slot (revision 1), their mean as a short line, and the WD and Hyperball verdicts."""
    wd = Words()
    K = f"{PL.K_BASE_1X:,}"
    leg = plan_legend(W_IN * 72 - 8, [(None, opt_entries(wd, lines=False) + [(Line2D([], [], color=BLACK, lw=1.2),
                                                                             "mean")])])
    H = 4 + 14 + legend_height(leg) + 150 + TICK1 + LH + LH + 10 + (LH if "note" in two else 0.0)
    F = Figure("t12_fig_F2", W_IN, H, tr, wd)
    F.two = two
    left, right = 52.0, 10.0
    top = 4.0
    F.heading(4, top, 0, "F2. " + wd.w("Spread of 3-2: final val loss at K = {K} (β = 0.95, 1×, slots F, S2, S3)",
                                       K=K))
    top += 14
    top += draw_legend(F, 4, top, leg)
    ax = F.axes(left, top, F.W - left - right, 150)
    s32 = d.result["s32"]
    runs = {r["handle"]: r for r in d.runs}
    items, means, notes = [], [], []
    for i, m in enumerate(METHODS):
        x = s32.get("methods", {}).get(m) or {}
        p = d.point(m, BASE_BETA, X1)
        Ls = [num(v, "t12s33_result.json s32") for v in x.get("L") or []]
        handles = x.get("handles") or []
        if not Ls:
            F.miss("F2", f"{NAME[m]} 3-2 runs", FIT.NA)
            continue
        if len(handles) != len(Ls):
            raise Stopped("the handles and the losses of s32 differ in number")
        per_slot = {}
        for L, h in zip(Ls, handles):
            r = runs.get(h)
            if r is None or r["slot"] not in SLOT_OFFSET:
                raise Stopped("a run of s32 is not in t12s33_runs.csv or not in slot F, S2 or S3")
            per_slot[r["slot"]] = per_slot.get(r["slot"], 0) + 1
            if r["seed"] not in (1, 2, 3):
                notes.append(f"{NAME[m]}: Slot {r['slot']}: seed {r['seed']} (rerun).")
            items.append(dict(panel="F2", name=f"{NAME[m]} 3-2 slot {r['slot']} seed {r['seed']}",
                              x=i + SLOT_OFFSET[r["slot"]], y=L, color=COLOR[m], marker=MARKER[m], how=p["how"],
                              syms=[], record=dict(slot=r["slot"], seed=r["seed"], handle=h)))
        notes += [f"{NAME[m]}: Slot {sl}: {k} counted runs." for sl, k in per_slot.items() if k >= 2]
        mean, _ = value_of(dict(value=x.get("mean")), "t12s33_result.json s32")
        if mean is not None:
            means.append((i, mean, COLOR[m], NAME[m]))
    ylim, has = lin_range(items, extra=[mv for _, mv, _, _ in means], least=0.002, default=(3.2, 3.4))
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.6, len(METHODS) - 0.4)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([NAME[m] for m in METHODS])
    ax.set_ylabel(wd.w("Final val loss at K = {K}", K=K))
    F.ranges["F2"] = dict(x=list(ax.get_xlim()), y=list(ylim), yscale="linear", xscale="methods")
    for i, mv, c, n in means:
        ax.hlines([mv], [i - 0.28], [i + 0.28], colors=c, lw=1.2, zorder=2, label=f"{n} mean")
        F.drawn.append(dict(panel="F2", item=f"{n} mean", what="line", y=mv))
    draw_items(F, ax, items, ylim, log=False)
    if not has:
        no_value(F, "F2")
    comps = s32.get("comparisons") or {}
    y = top + 150 + TICK1
    for name, (m1, m2, *_) in FIT.COMPARISONS.items():
        x = comps.get(name) or {}
        verdict = x.get("verdict") or x.get("value")
        if verdict in (None, FIT.NA):
            F.miss("F2", f"{name} 3-2 verdict", FIT.NA, x.get("reason"))
        xm = (METHODS.index(m1) + METHODS.index(m2)) / 2
        lo_x, hi_x = ax.get_xlim()
        words = face_state(wd, F.en(verdict))
        F.text(left + (xm - lo_x) / (hi_x - lo_x) * (F.W - left - right), y,
               wd.w("WD: {verdict}", verdict=words) if name == "WD" else f"{name}: {words}", ha="center")
    prefix = ("No value to draw. " if not has else "") + wd.w("Same tokens (K = 3,250); a different question from F1.") \
        + " "
    F.note_line(4, y + LH, prefix)
    F.compare = COMPARE["F2"]
    F.caption = notes
    return F


# ----------------------------------------------------------------------------- F3 (sec. 6)

def fig_F3(d, tr, two=frozenset()):
    """Momentum (S4): per method, above K* at the three betas (as A, moved sideways by beta; beta by the width and
    form of the line) with the measured CBS band of the betas whose status is 決まる, below the K* ratio to beta 0.95
    per batch with its interval and the line at 1. No perfect-scaling line (revision 1)."""
    wd = Words()
    up_h, lo_h, title_h = 110.0, 90.0, 13.0
    leg = plan_legend(W_IN * 72 - 8, [(None, [(Line2D([], [], color=BLACK, ls=BETA_STYLE[b][0], lw=BETA_STYLE[b][1]),
                                              f"β = {BETA_TEXT[b]}") for b in BETAS]), lr_group(wd)])
    y_up = 4 + 14 + legend_height(leg) + title_h + 2 * LH
    y_lo = y_up + up_h + TICK2 + XL + LH
    grow = LH if "note" in two else 0.0
    H = y_lo + lo_h + TICK2 + XL + LH + 8 + grow
    F = Figure("t12_fig_F3", W_IN, H, tr, wd)
    F.two = two
    left, right, gap = 44.0, 8.0, 5.0
    colw = (F.W - left - right - 3 * gap) / 4
    top = 4.0
    F.heading(4, top, 0, "F3. " + wd.w("Momentum: K* at β = 0.95, 0.975 and 0.929"))
    top += 14
    top += draw_legend(F, 4, top, leg)
    upper, lower = [], []
    for col, m in enumerate(METHODS):
        x0 = left + col * (colw + gap)
        F.heading(x0, top, 0, NAME[m])
        panel_u, panel_l = f"F3 {NAME[m]} K*", f"F3 {NAME[m]} ratio"
        items, lines = [], []
        r14m = {b: d.r14[(m, b)].get("marks") or [] for b in BETAS}
        for b in BETAS:
            xs, ys = [], []
            for x in BATCHES:
                p = d.point(m, b, x)
                xs.append(x * OFFSET_F3[b])
                if p["state"] != FIT.IDENT or not finite_pos(p["kstar"]):
                    F.miss(panel_u, point_label(p), p["state"])
                    ys.append(math.nan)
                    continue
                syms = point_symbols(p)
                texts = {"†": [CASE_C_MARK], "¶": [t for t in p["marks"] if t != CASE_C_MARK]
                         + ([f"check_status: {p['check_status']}"] if p["check_status"] not in CHECK_DONE else [])}
                if x == FIT.X4 and FROM_BETA_4X in r14m[b]:
                    syms = syms + ["‡"]
                    texts["‡"] = [FROM_BETA_4X]
                items.append(dict(panel=panel_u, name=point_label(p), x=x * OFFSET_F3[b], y=p["kstar"], lo=p["low"],
                                  hi=p["high"], color=COLOR[m], marker=MARKER[m], how=p["how"], syms=syms,
                                  sym_texts=texts, lw=BETA_STYLE[b][1] * 0.7))
                ys.append(p["kstar"])
            lines.append((b, xs, ys))
        bands = {}
        for b in BETAS:
            c = d.q2cond[(m, b)]["cbs"]
            tokens = pair_tokens(c, "t12s33_q2_input.json")
            if c.get("status") == DECIDED and tokens:
                bands.setdefault(tokens, []).append(b)
            elif c.get("status") == CASE4:
                F.rule(panel_u, f"{cond_label((m, b))} measured CBS", c["status"])
            else:
                F.miss(panel_u, f"{cond_label((m, b))} measured CBS band", c.get("status"), what="band")
        if not items:
            no_value(F, panel_u, x0, top + title_h, colw)
        upper.append((F.axes(x0, y_up, colw, up_h), items, lines, bands, m, panel_u))
        ritems, rlines = [], []
        for b in BETAS[1:]:
            xs, ys = [], []
            for row in d.result["momentum"][m].get("ratio", {}).get(b) or []:
                x = row.get("batch")
                item = f"{cond_label((m, b))} ÷ β 0.95 {batch_label(x)}"
                v, word = value_of(row, "t12s33_result.json momentum")
                xs.append(x * OFFSET_F3[b])
                if v is None:
                    F.miss(panel_l, item, word, row.get("reason"))
                    ys.append(math.nan)
                    continue
                lo, hi = interval_of(row, "t12s33_result.json momentum")
                texts = quantity_marks(row)
                ritems.append(dict(panel=panel_l, name=item, x=x * OFFSET_F3[b], y=v, lo=lo, hi=hi, color=COLOR[m],
                                   marker=MARKER[m],
                                   how=weakest([d.point(m, BASE_BETA, x)["how"], d.point(m, b, x)["how"]]),
                                   syms=["¶"] if texts else [], sym_texts={"¶": texts}, lw=BETA_STYLE[b][1] * 0.7))
                ys.append(v)
            rlines.append((b, xs, ys))
        if not ritems:
            no_value(F, panel_l, x0, y_lo - LH, colw)
        lower.append((F.axes(x0, y_lo, colw, lo_h), ritems, rlines, m, panel_l))
    ylim_u, _ = log_range([it for _, its, _, _, _, _ in upper for it in its], 1.5, (1e3, 1e7))
    ylim_l, _ = log_range([it for _, its, _, _, _ in lower for it in its], 1.2, (0.5, 2.0), extra=[1.0])
    for i, (ax, items, lines, bands, m, panel) in enumerate(upper):
        ax.set_yscale("log")
        batch_axis(ax)
        ax.set_ylim(*ylim_u)
        for b, xs, ys in lines:
            ax.plot(xs, ys, linestyle=BETA_STYLE[b][0], lw=BETA_STYLE[b][1], color=COLOR[m], zorder=2,
                    label=f"{NAME[m]} β {BETA_TEXT[b]}")
        spans = list(bands)
        for (tokens, bs), (g0, g1) in zip(bands.items(), gapped_bands(ax, spans)):
            ax.axvspan(g0, g1, color=COLOR[m], alpha=0.15, lw=0, zorder=0)
            band_label(F, ax, tokens[0], tokens[1], ", ".join(BETA_TEXT[b] for b in bs), COLOR[m])
            F.drawn.append(dict(panel=panel, item="measured CBS band", what="band", tokens=list(tokens),
                                drawn_span=[g0, g1], members=[f"β {BETA_TEXT[b]}" for b in bs], color=COLOR[m]))
        draw_items(F, ax, items, ylim_u)
        if i == 0:
            ax.set_ylabel(wd.w(YLABEL_K))
            fit_ylabel(ax, up_h)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(XLABEL_BATCH)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim_u), yscale="log", xscale="log2")
        place_symbols(F, ax, items, ylim_u, nearest=True)
    for i, (ax, items, lines, m, panel) in enumerate(lower):
        ratio_axis(F, ax, ylim_l)
        batch_axis(ax)
        ref_line(ax, 1.0, "1")
        for b, xs, ys in lines:
            ax.plot(xs, ys, linestyle=BETA_STYLE[b][0], lw=BETA_STYLE[b][1], color=COLOR[m], zorder=2,
                    label=f"{NAME[m]} β {BETA_TEXT[b]} ratio")
        draw_items(F, ax, items, ylim_l)
        if i == 0:
            ax.set_ylabel(wd.w("Ratio to β = 0.95"))
            fit_ylabel(ax, lo_h)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(XLABEL_BATCH)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim_l), yscale="log2", xscale="log2",
                               yticks=list(ax.get_yticks()))
        place_symbols(F, ax, items, ylim_l, nearest=True)
    F.note_line(4, H - LH - 6 - grow)
    F.compare = COMPARE["F3"]
    F.caption = note_words(wd, "LR", "band")
    return F


# ----------------------------------------------------------------------------- F4 (sec. 6)

def fig_F4(d, tr, two=frozenset()):
    """r(b) of the 12 conditions with their intervals, the lines at 0.5 and 0.6, the main result's words per panel;
    the S6 pairs (the whole interval below 0.5) marked ¶. Revision 3.3 (sec. 16-12 (5)): four rows by optimizer
    (MuonW, Muon1, MuonH, Muon2) and three columns by beta (0.95, 0.975, 0.929)."""
    wd = Words()
    order = [(m, b) for m in ("muonw", "muon1", "muonh", "muon2") for b in BETAS]
    left, right, gap = 44.0, 8.0, 12.0
    colw = (W_IN * 72 - left - right - 2 * gap) / 3
    lines = {}  # revision 3: the main result's line under each panel, broken to the panel's width
    for key in order:
        cbs = d.cond[key].get("cbs") or {}
        lines[key] = "\n".join(wrap_lines(f4_line(wd, cbs.get("status"), mark_en(tr, cbs.get("status")),
                                                   cbs.get("pair")), colw + 6))
    rows_n, ah, th = 4, 48.0, 13.0
    # revision 3.3: each row as high as its own longest main-result line (a placement only, sec. 8)
    row_hs = [th + ah + TICK2 + LH + extra_lines(max(lines[k].count("\n") + 1 for k in order[3 * i:3 * i + 3])) + 4
              for i in range(rows_n)]
    leg = plan_legend(W_IN * 72 - 8, [(None, opt_entries(wd, lines=False) + [
        (Line2D([], [], color=BLACK, ls="--", lw=0.6), wd.w("0.6")),
        (Line2D([], [], color=BLACK, ls=":", lw=0.6), wd.w("0.5"))]), lr_group(wd)])
    grow = LH if "note" in two else 0.0
    H = 4 + 14 + legend_height(leg) + sum(row_hs) + LH + 8 + grow
    F = Figure("t12_fig_F4", W_IN, H, tr, wd)
    F.two = two
    top = 4.0
    F.heading(4, top, 0, "F4. " + wd.w("r(b) = K*(2b) / K*(b) of the 12 conditions"))
    top += 14
    top += draw_legend(F, 4, top, leg)
    panels = []
    for i, key in enumerate(order):
        m, b = key
        row_i, col = divmod(i, 3)
        x0, y0 = left + col * (colw + gap), top + sum(row_hs[:row_i])
        c = d.cond[key]
        panel = f"F4 {cond_label(key)}"
        s6 = {x.get("pair") for x in c.get("s6") or []}
        items = []
        for row in c.get("r") or []:
            name = row.get("pair")
            item = f"{cond_label(key)} r {S.pair_label(name)}"
            if not row.get("out"):
                F.miss(panel, item, FIT.NA, row.get("reason"))
                continue
            v = num(row.get("r"), "t12s33_result.json conditions")
            lo, hi = interval_of(row, "t12s33_result.json conditions")
            texts = quantity_marks(row) + (["S6"] if name in s6 else [])
            bb = pair_batch(name)
            items.append(dict(panel=panel, name=item, x=pair_x(name), y=v, lo=lo, hi=hi, color=COLOR[m],
                              marker=MARKER[m], how=weakest([d.point(m, b, bb)["how"], d.point(m, b, 2 * bb)["how"]]),
                              syms=["¶"] if texts else [], sym_texts={"¶": texts}))
        F.en((c.get("cbs") or {}).get("status"))  # the record's unmapped list
        main = lines[key]
        F.heading(x0, y0, 0, cond_label(key))
        if not items:
            no_value(F, panel, x0, y0 + 2, colw)
        panels.append((F.axes(x0, y0 + th, colw, ah), x0, y0, items, main, panel))
    ylim, _ = lin_range([it for p in panels for it in p[3]], extra=[0.5, 0.6], least=0.05)
    for i, (ax, x0, y0, items, main, panel) in enumerate(panels):
        pair_axis(ax)
        ax.set_ylim(*ylim)
        ax.axhline(0.6, color=BLACK, ls="--", lw=0.6, zorder=1, label="0.6")
        ax.axhline(0.5, color=BLACK, ls=":", lw=0.6, zorder=1, label="0.5")
        draw_items(F, ax, items, ylim, log=False)
        if i % 3 == 0:
            ax.set_ylabel("r(b)")
        else:
            ax.tick_params(labelleft=False)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), yscale="linear", xscale="log2")
        place_symbols(F, ax, items, ylim, log=False)
        F.text(x0, y0 + th + ah + TICK2, main)
    F.note_line(4, H - LH - 6 - grow)
    F.compare = COMPARE["F4"]
    F.caption = note_words(wd, "LR") + [wd.w("Values of F4", sigma=SP.SIGMA)]
    return F


def f4_line(wd, status, en, pair):
    """Revision 3 (16-3.3 F4, 16-9 (4)): the main result under an F4 panel, "Measured critical batch size: " and the
    state ("undetermined" is "not determined", a CI an interval)."""
    if status == DECIDED and pair:
        return wd.w("Main: decided ({X})", X=S.pair_label(pair))
    if en == "undetermined within error (a CI crosses 0.6)":
        return wd.w("Main: undetermined within error (a CI crosses 0.6)")
    # revision 3.2 (sec. 16-11 (5)): the word steps first, so that rule 12 takes "undetermined within error" whole
    return wd.w("Main: ") + wd.sub(wd.ws(en), ("undetermined", "(a CI crosses 0.6)", "no CI"))


# ----------------------------------------------------------------------------- the tokens axes (sec. 15-6)

def token_label(v):
    """Sec. 15-6: below 1000 a whole number, then K, M, and from 10^9 the form c×10^k (B would read as a batch)."""
    if v < 1e3:
        return f"{round(v):d}"
    if v < 1e6:
        return f"{round(v / 1e3, 6):g}K"
    if v < 1e9:
        return f"{round(v / 1e6, 6):g}M"
    k = math.floor(math.log10(v) + 1e-9)
    return f"{round(v / 10 ** k, 6):g}×10$^{{{k}}}$"


def round2(v, up):
    """v to two significant digits, rounded up (up) or down, so that it stays inside the range."""
    m = 10.0 ** (math.floor(math.log10(v)) - 1)
    q = v / m
    return (math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)) * m


def token_candidates(lo, hi):
    """(the 10^k, the 3×10^k, the 2×10^k and 5×10^k inside [lo, hi], the two ends to two digits inside it)."""
    ks = range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 2)

    def of(*cs):
        return sorted(c * 10.0 ** k for k in ks for c in cs if lo <= c * 10.0 ** k <= hi)
    return of(1), of(3), of(2, 5), [round2(lo, True), round2(hi, False)]


def token_axis(F, ax, which, lim):
    """Sec. 15-6 on a log tokens axis (B's y, C's x and y, F5's y, F6's x and y): (1) the 10^k inside the range,
    (2) the 3×10^k, (3) if fewer than two have a label, the 2×10^k and 5×10^k, (4) if still fewer than two, the ends
    rounded to two digits at their rounded place; a label that overlaps one already kept is left out (so the 10^k stay
    most). The minor ticks without a label at 1-9×10^k. Returns the ticks."""
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")
    (ax.set_ylim if which == "y" else ax.set_xlim)(*lim)
    tens, threes, more, ends = token_candidates(*lim)
    every = sorted(set(tens + threes + more + ends))
    axis.set_major_locator(FixedLocator(every))
    axis.set_major_formatter(FuncFormatter(lambda v, pos: token_label(v)))
    axis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(1, 10)), numticks=100))
    axis.set_minor_formatter(NullFormatter())
    F.fig.canvas.draw()
    rend = F.fig.canvas.get_renderer()
    eps = OV.EPS_PT * F.fig.dpi / 72.0
    labels = ax.get_yticklabels() if which == "y" else ax.get_xticklabels()
    boxes = {v: lab.get_window_extent(renderer=rend) for v, lab in zip(axis.get_ticklocs(), labels)}
    kept = []

    def add(vals):
        for v in vals:
            if v not in kept and not any(OV._overlap(boxes[v], boxes[k], eps) for k in kept):
                kept.append(v)
    add(tens + threes)
    if len(kept) < 2:
        add(more)
    if len(kept) < 2:
        add(ends)
    axis.set_major_locator(FixedLocator(sorted(kept)))
    return sorted(kept)


# ----------------------------------------------------------------------------- B, C, D (sec. 5) and F5-F7 (sec. 15-5)

TITLE = {"A": TITLE_A, "B": "B. Evolution of Estimated Critical Batch Size",
         "C": "C. Estimated vs. Measured Critical Batch Size", "D": "D. Effect of Momentum Parameter (β)"}
QUESTION = {"A": QUESTION_A, "B": "How does the estimated noise scale change during training? (β = 0.95)",
            "C": "Is the estimate within an order of magnitude of the two-point conversion? (β = 0.95, secondary)",
            "D": "Does the estimate predict how the CBS changes with β? (ratio to β = 0.95)"}
EST_NAME = {"muonh_up": r"$\mathfrak{B}_{\mathrm{MuonH}}$ as implemented (muonh_up)",
            "s1_d0": "S1 GNS (baseline; no κ)"}  # sec. 4-7 (revision 2.1's words)
EST_OLD = {"muonh_up": "𝔅MuonH as implemented (muonh_up)", "s1_d0": "S1 GNS (baseline; no κ)"}  # FIG_WORDS's keys
XLABEL_PROGRESS = "Training progress (fraction of K)"
PROGRESS_TICKS = [Fraction(i, 8) for i in range(1, 9)]
XLABEL_BHAT_OLD = "B̂ (tokens): two-point conversion from K* at 1× and 4× (not a measurement of B_noise)"
XLABEL_BHAT = math_text(S.FIG_WORDS[XLABEL_BHAT_OLD][0])  # revision 3
YLABEL_B = "Estimated noise scale (tokens)"
YLABEL_C = "Estimated noise scale, level mean (tokens)"
YLABEL_D = "Ratio to β = 0.95"
XLABEL_D = "1 − β ← larger β"
D_TICKS = (0.0125, 0.025, 0.05, 0.071, 0.1)
OFFSET_D = {"muonw": 0.90, "muon1": 0.95, "muonh": 1.05, "muon2": 1.10}
BETA_COLOR = {"95": BLACK, "975": GREEN, "929": PURPLE}  # F5 and F6 (sec. 4-6's exception)
LW_MAIN, LW_LIGHT, ALPHA_LIGHT = 1.2, 0.6, 0.5
CAPTION_NOTE.update({
    "B": "Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.",
    "C": "Order-of-magnitude check only; chosen after 3-1 values were seen (todo12). B̂ is not a measurement of "
         "B_noise. S1 GNS has no κ factor.",
    "C_F6": "β = 0.975 / 0.929: Fig. F6.",
    "Q3": "Adaptive batch size (Q3): reported separately.",
    "seeds": "One seed per estimate (MuonH β 0.95: seeds 1–3).",
    "draft": "Draft: smaller CBS at larger β.",
    "F7": "Sensitivity figure: measured ratios recomputed with σ̂. The main test uses σ = {sigma:g} (Fig. D).",
})
# Revision 3 (sec. 16-5): the sentences of a caption note FIG_WORDS words otherwise
NOTE_PHRASES = ("Order-of-magnitude check only; chosen after 3-1 values were seen (todo12).", "S1 GNS has no κ factor.")


def kappa(beta):
    """Sec. 5 D: kappa^Nes_beta = (1 - beta^2)^2 + (1 - beta) beta^4 / (1 + beta) (aggregate's kappa)."""
    return (1 - beta ** 2) ** 2 + (1 - beta) * beta ** 4 / (1 + beta)


def kappa_ratio(one_minus_beta):
    return kappa(1 - one_minus_beta) / kappa(Q.BETA_VALUE[AGG["BASE"]])


def s1_sentence(q, tr):
    """Sec. 15-5: the result of 𝔅 against S1 (s1_comparison)."""
    s1 = q.doc["s1_comparison"]
    if s1.get("written") is not True:
        return "𝔅 vs S1: not compared (conditions not met)."
    if s1.get("text") is None:
        return "𝔅 vs S1: compared, no statement (rule not met)."
    return f"𝔅 vs S1: {tr(s1['text'])}."


def b_legend(wd):
    return [(Line2D([], [], color=BLACK, marker="^", ls="-", lw=1.6, ms=MS, mew=0.7), wd.w(EST_OLD["muonh_up"])),
            ((Line2D([], [], color=BLACK, marker="o", ls="none", ms=MS, mew=0.7),
              Line2D([], [], color=BLACK, marker="s", ls="none", ms=MS, mew=0.7)), wd.w(EST_OLD["s1_d0"])),
            (Line2D([], [], color=BLACK, marker="+", ls=":", lw=1.0, ms=MS, mew=0.9),
             wd.w("excluded from level mean (LR mult < 0.1)"))]


def c_legend(wd, n_seeds, seeds=True):
    """Revision 3 (sec. 16-3.2 C): B-hat's horizontal bar has a legend too (C and F6)."""
    out = [(Line2D([], [], color=GRAY, ls=":", lw=0.8), wd.w("y = x")),
           (Line2D([], [], color=GRAY, ls="--", lw=0.6), wd.w("×1/10 and ×10"))]
    if seeds:
        out.append((Line2D([], [], color=BLUE, marker="|", ls="none", ms=8, mew=3, alpha=0.35),
                    wd.w("MuonH seeds 1–3 range (n = {n})", n=n_seeds)))
    out.append((Line2D([], [], color=BLACK, lw=0.7), wd.w("[B̂'s horizontal bar]")))
    return out


def d_legend(wd):
    return [(Line2D([], [], color=PURPLE, lw=1.0), wd.w("Draft formula: κ ratio (other factors fixed)")),
            (Line2D([], [], color=GRAY, ls=":", lw=0.8), wd.w("1 (no change)")),
            (Line2D([], [], color=BLACK, marker="*", ls="none", ms=6), "β = 0.95 (reference)"),
            (Line2D([], [], color=BLACK, marker="_", ls="none", ms=8, mew=1.8), wd.w("Measured (95% CI)")),
            (Line2D([], [], color=BLACK, marker="^", ls="none", ms=MS, mew=0.7), wd.w(EST_OLD["muonh_up"])),
            (Line2D([], [], color=BLACK, marker="x", ls="none", ms=MS, mew=0.9), wd.w(EST_OLD["s1_d0"])),
            (Patch(facecolor=BLUE, alpha=0.15, lw=0), wd.w("Within 2× of MuonH measured"))]


def beta_handles(kind="line"):
    return [(Line2D([], [], color=BETA_COLOR[b], marker="o" if kind == "marker" else None,
                    ls="-" if kind == "line" else "none", lw=1.0, ms=MS), f"β = {BETA_TEXT[b]}") for b in BETAS]


def progress_axis(ax, wd, width=None):
    """width: the name broken into lines that fit width pt (F5's panels, a placement only)."""
    ax.set_xlim(1 / 16, 17 / 16)
    ax.set_xticks([float(f) for f in PROGRESS_TICKS])
    ax.set_xticklabels([str(f) for f in PROGRESS_TICKS])
    ax.xaxis.set_minor_locator(NullLocator())
    name = wd.w(XLABEL_PROGRESS)
    ax.set_xlabel("\n".join(wrap_lines(name, width)) if width else name)


def q2_series(F, q, panel, group, form, color, marker, ls, lw):
    """Sec. 5 B (and F5): one series (a group and a form), its points in the order of j: drawn when the state is 値あり
    with a positive tokens value, a progress and an LR multiplier; a point with LR multiplier < 0.1 is a small +; the
    drawn points next to each other in j are joined (dotted where a + is an end) and a point not drawn breaks the
    line. Not drawn: each of j1-j8 (sec. 15-5; a group not used, its 8 points). The group's marks go on the series'
    last drawn point. Returns (items, the line pieces [(xs, ys, style)])."""
    name = f"{S.group_label(group)} {form}"
    why = q.unused_reason(group)
    if why is not None:
        F.miss(panel, f"{name} j1–j8", AGG["UNUSED"], why, n=8)
        return [], []
    pts = q.points_of(group, form)
    if sorted(pts) != list(range(1, 9)):
        raise Stopped("q2_points.csv does not have the 8 points of a used group")
    items, at = [], {}
    for j in range(1, 9):
        r = pts[j]
        it = f"{name} j{j}"
        if r["state"] != AGG["VALUE"] or not finite_pos(r["b_tokens"]):
            F.miss(panel, it, r["state"])
            continue
        if r["lr_mult"] is None:
            F.miss(panel, it, r["state"], AGG["NO_LR"])
            continue
        if r["progress"] is None or not math.isfinite(r["progress"]):
            F.miss(panel, it, r["state"], "no progress")
            continue
        low = r["lr_mult"] < AGG["ETA_MIN"]
        items.append(dict(panel=panel, name=it, x=r["progress"], y=r["b_tokens"], color=color,
                          marker="+" if low else marker, ms=3.5 if low else MS, mew=0.9 if low else 0.7,
                          syms=[], record=dict(group=group, form=form, j=j, lr_mult=r["lr_mult"],
                                               excluded_from_level_mean=low)))
        at[j] = items[-1]
    pieces = []
    for j in range(1, 8):
        if j in at and j + 1 in at:
            a, b = at[j], at[j + 1]
            style = ":" if "+" in (a["marker"], b["marker"]) else ls
            if pieces and pieces[-1][2] == style and pieces[-1][0][-1] == a["x"]:
                pieces[-1][0].append(b["x"])
                pieces[-1][1].append(b["y"])
            else:
                pieces.append(([a["x"], b["x"]], [a["y"], b["y"]], style))
    marks = q.group_marks(group)
    if items and marks:
        syms = symbols_of(marks)
        items[-1]["syms"] = [s for s in SYMBOLS if s in syms]
        items[-1]["sym_texts"] = syms
    return items, [(xs, ys, st, lw, color, name) for xs, ys, st in pieces]


def draw_pieces(F, ax, panel, pieces):
    for xs, ys, st, lw, color, name in pieces:
        ax.plot(xs, ys, linestyle=st, lw=lw if st != ":" else LW_JOIN, color=color, zorder=2, label=f"{name} line")
        F.drawn.append(dict(panel=panel, item=f"{name} line", what="line", style=st, x=xs, y=ys))


def panel_B(F, q, ax, panel="B"):
    """Sec. 5 B: seed 1 at beta 0.95, the four optimizers' s1_d0 and MuonH's muonh_up (triangles, a thick line)."""
    items, pieces = [], []
    for m in METHODS:
        for form in main_forms(m):
            up = form == "muonh_up"
            its, ps = q2_series(F, q, panel, f"q2_{m}_{AGG['BASE']}_s1", form, COLOR[m], "^" if up else MARKER[m],
                                DASH[m], 1.6 if up else LW_JOIN)
            items += its
            pieces += ps
    ylim, has = log_range(items, 1.5, (1e3, 1e7))
    ticks = token_axis(F, ax, "y", ylim)
    progress_axis(ax, F.wd)
    ax.set_ylabel(YLABEL_B)
    F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), yscale="log", xscale="linear", yticks=ticks)
    if not has:
        no_value(F, panel)
    draw_pieces(F, ax, panel, pieces)
    draw_items(F, ax, items, ylim)
    place_symbols(F, ax, items, ylim)
    return items


def c_items(F, d, q, panel, conds, color_of):
    """Sec. 5 C (and F6): per condition and main form, x = B-hat (value × unit_tokens, its interval across) from the
    14-8 Q2 input, y = the G0 level of the seed-1 group (used); the marks of its row of comparison 2."""
    items = []
    for m, b in conds:
        bh = d.q2cond[(m, b)].get("b_hat") or {}
        v, word = value_of(bh, "t12s33_q2_input.json b_hat")
        unit = bh.get("unit_tokens")
        group = f"q2_{m}_{b}_s1"
        for form in main_forms(m):
            name = f"{cond_label((m, b))} {form}"
            if v is None:
                F.miss(panel, name, word, bh.get("reason"))
                continue
            if not finite_pos(v) or not is_int(unit):
                F.miss(panel, name, AGG["NA"], "B̂の値がない")
                continue
            why = q.unused_reason(group)
            lv = q.level(group, form, "G0")
            if why is not None or lv is None:
                F.miss(panel, name, AGG["UNUSED"], why)
                continue
            if not finite_pos(lv["value_tokens"]):
                F.miss(panel, name, AGG["NA"], lv["reason"] or None)
                continue
            lo, hi = interval_of(bh, "t12s33_q2_input.json b_hat")
            row = q.comp(2, m, b, form)
            texts = (row["marks"] + [t for t in row["marks_14_8"] if t not in row["marks"]]) if row else []
            syms = symbols_of(texts)
            items.append(dict(panel=panel, name=name, x=v * unit, y=lv["value_tokens"],
                              xlo=None if lo is None else lo * unit, xhi=None if hi is None else hi * unit,
                              color=color_of(m, b), marker="^" if form == "muonh_up" else MARKER[m],
                              syms=[s for s in SYMBOLS if s in syms], sym_texts=syms,
                              record=dict(group=group, form=form, b_hat_tokens=v * unit)))
    return items


def c_ranges(items, extra_y=()):
    """Sec. 4-10: x from the drawn points (and their positive, finite interval ends) ÷2 to ×2; y that range,
    widened to hold the estimates and the seeds' range ÷2 and ×2."""
    xs = [it["x"] for it in items] + [e for it in items for e in (it.get("xlo"), it.get("xhi")) if finite_pos(e)]
    if not items:
        return (1e5, 1e7), (1e5, 1e7), False
    xl = (min(xs) / 2, max(xs) * 2)
    ys = [it["y"] for it in items] + [e for e in extra_y if finite_pos(e)]
    return xl, (min(xl[0], min(ys) / 2), max(xl[1], max(ys) * 2)), True


def c_lines(F, ax, panel, xl, yl):
    lo, hi = min(xl[0], yl[0]), max(xl[1], yl[1])
    xs = [lo, hi]
    ax.plot(xs, xs, color=GRAY, ls=":", lw=0.8, zorder=1, label="y = x")
    for f, lab in ((0.1, "×1/10"), (10.0, "×10")):
        ax.plot(xs, [x * f for x in xs], color=GRAY, ls="--", lw=0.6, zorder=1, label=lab)
    F.drawn.append(dict(panel=panel, item="y = x, ×1/10 and ×10", what="line"))


def panel_C(F, d, q, ax, panel="C"):
    """Sec. 5 C: beta 0.95, the four s1_d0 and MuonH's muonh_up against B-hat; MuonH's muonh_up with the range of its
    seeds 1-3 (seeds.muonh_up.range_tokens) as a bar; y = x and ×1/10, ×10. Returns the number of seeds with a
    value."""
    items = c_items(F, d, q, panel, [(m, AGG["BASE"]) for m in METHODS], lambda m, b: COLOR[m])
    seeds = q.doc["seeds"].get("muonh_up") or {}
    rng = seeds.get("range_tokens")
    n = sum(1 for x in (seeds.get("seeds") or {}).values() if isinstance(x, dict) and x.get("value_tokens") is not None)
    rng = [num(e, "q2_aggregate.json seeds") for e in rng] if isinstance(rng, list) and len(rng) == 2 else None
    xl, yl, has = c_ranges(items, rng or ())
    xt = token_axis(F, ax, "x", xl)
    yt = token_axis(F, ax, "y", yl)
    F.ranges[panel] = dict(x=list(xl), y=list(yl), xscale="log", yscale="log", xticks=xt, yticks=yt)
    if not has:
        no_value(F, panel)
    c_lines(F, ax, panel, xl, yl)
    host = next((it for it in items if it["name"] == f"MuonH β 0.95 muonh_up"), None)
    if rng is not None and host is not None:
        ax.vlines([host["x"]], [rng[0]], [rng[1]], colors=BLUE, lw=3, alpha=0.35, zorder=2,
                  label="MuonH seeds 1–3 range")
        F.drawn.append(dict(panel=panel, item="MuonH seeds 1–3 range", what="bar", x=host["x"], low=rng[0],
                            high=rng[1], n=n))
    elif rng is not None:
        F.miss(panel, "MuonH seeds 1–3 range", AGG["NA"], "B̂の値がない" if host is None else None, what="bar")
    draw_items(F, ax, items, yl, xlim=xl)
    ax.set_xlabel(XLABEL_BHAT)
    F.wd.w(XLABEL_BHAT_OLD)
    ax.set_ylabel(F.wd.w(YLABEL_C))
    place_symbols(F, ax, items, yl)
    return n


def d_items(F, d, q, panel, measured_of, main=True):
    """Sec. 5 D (and F7): per optimizer and beta 0.975, 0.929 the measured ratio (a thick bar, its interval; from
    measured_of(m, b)) and the estimates of comparison 3 (rho_meas, G0, the main forms: triangle for muonh_up, × for
    s1_d0), moved sideways by optimizer. main: MuonH's muonh_up and MuonH's measured bold and in front, the others
    light. The estimates' marks (and §: an outer ring on every estimate it applies to) and the measured bar's marks
    of 14-8; revision 2.1: †, ‡ and ¶ are put on the main test's two rows only (MuonH's muonh_up and MuonH's
    measured, in F7 too), the other points' marks are in the caption's list and T8 only."""
    items, rings = [], []

    def symbols(it, syms, on_point):
        if on_point:
            it.update(syms=[s for s in SYMBOLS if s in syms], sym_texts=syms)
            return it
        for s in SYMBOLS:
            if s in syms:
                F.mark(panel, it["name"], s, syms[s], in_figure=False)
        it["syms"] = []
        return it
    for m in METHODS:
        bold = main and m == "muonh"
        for b in AGG["LEVELS"]:
            x = (1 - Q.BETA_VALUE[b]) * OFFSET_D[m]
            look = dict(lw=LW_MAIN, z=5) if bold else dict(lw=LW_LIGHT, alpha=ALPHA_LIGHT if main else 1.0)
            src = measured_of(m, b) or {}
            v, word = value_of(src, "rho_meas")
            name = f"{cond_label((m, b))} measured"
            rows = [r for f in main_forms(m) for r in [q.comp(3, m, b, f, "rho_meas")] if r]
            if v is None or not finite_pos(v):
                F.miss(panel, name, word or AGG["NA"], src.get("reason"))
            else:
                lo, hi = interval_of(src, "rho_meas")
                texts = []
                for r in rows:
                    texts += [t for t in r["marks_14_8"] if t not in texts]
                items.append(symbols(dict(panel=panel, name=name, x=x, y=v, lo=lo, hi=hi, color=COLOR[m], marker="_",
                                          ms=8 if bold else 7, mew=1.8 if bold else 1.4, record=dict(kind="measured"),
                                          **look), symbols_of(texts), m == "muonh"))
            for f in main_forms(m):
                r = q.comp(3, m, b, f, "rho_meas")
                ename = f"{cond_label((m, b))} {f}"
                if r is None or not finite_pos(r["value"]):
                    F.miss(panel, ename, AGG["NA"], (r or {}).get("reason") or None)
                    continue
                big = bold and f == "muonh_up"
                it = symbols(dict(panel=panel, name=ename, x=x, y=r["value"], color=COLOR[m],
                                  marker="^" if f == "muonh_up" else "x", ms=MS + 1 if big else MS,
                                  mew=1.0 if big else 0.8, record=dict(kind="estimate", estimator=f),
                                  **(dict(z=6) if big else dict(alpha=ALPHA_LIGHT) if main else {})),
                             symbols_of(r["marks"]), m == "muonh" and f == "muonh_up")
                n_null = q.section(r)
                if n_null:
                    rings.append(it)
                    F.sections.append((ename, n_null))
                    F.mark(panel, ename, "§", [f"n_null: {n_null}"])
                items.append(it)
    return items, rings


def d_range(items):
    """Sec. 4-10: min ÷1.2 to max ×1.2 of the points and their positive, finite interval ends, widened to powers of
    2, at least 1/4 to 4."""
    vals = [it["y"] for it in items] + [e for it in items for e in (it.get("lo"), it.get("hi")) if finite_pos(e)]
    if not vals:
        return (0.25, 4.0), False
    lo = 2.0 ** math.floor(math.log2(min(vals) / 1.2))
    hi = 2.0 ** math.ceil(math.log2(max(vals) * 1.2))
    return (min(lo, 0.25), max(hi, 4.0)), True


def power2_ticks(F, ax, ylim):
    """D's y ticks: the powers of 2 in the range, in the order of revision 1's ratio axis (1; the ends; the others by
    their nearness to 1), each kept only if its label overlaps no label already kept; written as decimals from 1/8
    to 8 and as 2^k beyond (a decimal of 2^-13 would be ten characters)."""
    inside = [2.0 ** k for k in range(round(math.log2(ylim[0])), round(math.log2(ylim[1])) + 1)]
    ax.yaxis.set_major_locator(FixedLocator(inside))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}" if 1 / 8 <= v <= 8
                                               else f"$2^{{{round(math.log2(v))}}}$"))
    F.fig.canvas.draw()
    rend = F.fig.canvas.get_renderer()
    eps = OV.EPS_PT * F.fig.dpi / 72.0
    boxes = {v: lab.get_window_extent(renderer=rend) for v, lab in zip(ax.yaxis.get_ticklocs(), ax.get_yticklabels())}
    order = [1.0, inside[0], inside[-1]] + sorted(inside, key=lambda v: abs(math.log2(v)))
    kept = []
    for v in order:
        if v not in kept and not any(OV._overlap(boxes[v], boxes[k], eps) for k in kept):
            kept.append(v)
    ax.yaxis.set_major_locator(FixedLocator(sorted(kept)))
    return sorted(kept)


def panel_D(F, d, q, ax, panel="D", measured_of=None, main=True):
    """Sec. 5 D (F7 with main False and the sigma-hat measured ratios)."""
    measured_of = measured_of or (lambda m, b: d.q2cond[(m, b)].get("rho_meas"))
    items, rings = d_items(F, d, q, panel, measured_of, main)
    ylim, has = d_range(items)
    ax.set_xscale("log", base=2)
    ax.set_xlim(D_TICKS[0], D_TICKS[-1])
    ax.set_xticks(list(D_TICKS))
    # beta under each tick; "β" only under the first (beside each the labels of 0.05 and 0.071 would touch)
    ax.set_xticklabels([f"{t:g}\n" + ("β " if i == 0 else "") + f"{1 - t:g}" for i, t in enumerate(D_TICKS)])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yscale("log", base=2)
    ax.set_ylim(*ylim)
    yt = power2_ticks(F, ax, ylim)
    ax.yaxis.set_minor_locator(NullLocator())
    F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), xscale="log2", yscale="log2", yticks=yt)
    if not has:
        no_value(F, panel)
    xs = [D_TICKS[0] * (D_TICKS[-1] / D_TICKS[0]) ** (i / 200) for i in range(201)]
    ax.plot(xs, [kappa_ratio(x) for x in xs], color=PURPLE, lw=1.0, zorder=2, label="Draft formula")
    F.drawn.append(dict(panel=panel, item="Draft formula: κ ratio", what="line",
                        at={BETA_TEXT[b]: kappa_ratio(1 - Q.BETA_VALUE[b]) for b in AGG["LEVELS"]}))
    ax.axhline(1.0, color=GRAY, ls=":", lw=0.8, zorder=1, label="1 (no change)")
    star = (1 - Q.BETA_VALUE[AGG["BASE"]], 1.0)
    ax.plot([star[0]], [star[1]], linestyle="none", marker="*", ms=6, color=BLACK, zorder=5, label="β = 0.95 reference")
    if main:
        for b in AGG["LEVELS"]:
            hm = next((it for it in items if it["name"] == f"MuonH β {BETA_TEXT[b]} measured"), None)
            if hm is not None:
                x0 = hm["x"]
                ax.add_patch(Rectangle((x0 / 1.025, hm["y"] / 2), x0 * 1.025 - x0 / 1.025, hm["y"] * 1.5,
                                       facecolor=BLUE, alpha=0.15, lw=0, zorder=0))
                F.drawn.append(dict(panel=panel, item=f"MuonH β {BETA_TEXT[b]} within 2×", what="band",
                                    low=hm["y"] / 2, high=hm["y"] * 2))
    draw_items(F, ax, items, ylim)
    for it in rings:
        ax.plot([it["x"]], [it["y"]], linestyle="none", marker="o", ms=it.get("ms", MS) * 2.2, mfc="none",
                mec=it["color"], mew=0.7, zorder=it.get("z", 3) + 1, label=it["name"], alpha=it.get("alpha", 1.0))
    ax.set_xlabel(F.wd.w(XLABEL_D))
    ax.set_ylabel(YLABEL_D)
    place_symbols(F, ax, items, ylim, extra=[("β = 0.95 reference", *star)])
    return items, rings


def fit_ylabel(ax, height):
    """An axis name longer than its frame is broken into lines, 2 pt from its tick labels (a placement only,
    sec. 8)."""
    lab = ax.get_ylabel().replace("\n", " ")
    if lab and text_width(lab) > height - 4:
        ax.set_ylabel("\n".join(wrap_lines(lab, height - 4)), labelpad=2.0)


def wrap_lines(text, width, size=FS):
    """Lines of text that fit width pt (a placement only, sec. 8)."""
    out, line = [], ""
    for w in text.split(" "):
        cand = f"{line} {w}" if line else w
        if line and text_width(cand, size) > width:
            out.append(line)
            line = w
        else:
            line = cand
    return out + [line]


AXES_A = 3.75 * 72 - 7 * LH - 15 - HB - TICK2 - XL  # pt: the height of A's frame (revision 2.1's t12_fig_A)


def fig_panel(d, q, tr, p, two=frozenset()):
    """Revision 3.2 (sec. 16-11 (1)): B or C as one figure of its own, its contents those of revision 2.1's main
    figure's panel: on top the optimizers' legend by pair and the "Pairs compared" line (no learning rate's row: these
    panels have no K* point), the panel's heading band and question, its frame as high as A's, its legend under the x
    axis and its note line. The height follows (sec. 16-11 (2)). D has its own figure since revision 4 (fig_D)."""
    wd = Words()
    W = W_IN * 72
    grow = LH if "note" in two else 0.0  # sec. 4-5 (5)
    left_in, right_in = 60.0, 10.0
    top_rows = top_legend(wd, W - 8, lr=False)
    title = wd.w(TITLE[p]) if TITLE[p] in S.FIG_WORDS else TITLE[p]
    qlines = wrap_lines(wd.w(QUESTION[p]) if QUESTION[p] in S.FIG_WORDS else QUESTION[p], W - 14)
    xlab = wrap_lines(XLABEL_BHAT, W - left_in - right_in) if p == "C" else []
    seeds_n = sum(1 for x in (q.doc["seeds"].get("muonh_up") or {}).get("seeds", {}).values()
                  if isinstance(x, dict) and x.get("value_tokens") is not None)
    plan = plan_legend(W - 8, [(None, b_legend(wd) if p == "B" else c_legend(wd, seeds_n))])
    head = 3.0 + legend_height(top_rows) + 2 + LH + 4  # where the heading band begins
    y = head + HB + 2 + len(qlines) * LH + 2 + 4
    h = AXES_A
    below = y + h + TICK2 + (max(len(xlab) * LH + 3, XL) if p == "C" else XL)
    H = below + legend_height(plan) + LH + 8 + grow
    F = Figure(f"t12_fig_{p}", W_IN, H, tr, wd)
    F.two = two
    F.layout = dict(top_legend_rows=len(top_rows), axes_height=h, height_in=round(H / 72, 4))
    top = 3.0 + draw_legend(F, 4, 3.0, top_rows, centre=W - 8) + 2
    F.text(W / 2, top, wd.w(COMPARED), ha="center")
    F.heading(4, head, W - 8, title, HEAD[p])
    for i, line in enumerate(qlines):
        F.text(7, head + HB + 2 + i * LH, line)
    ax = F.axes(left_in, y, W - left_in - right_in, h)
    if p == "B":
        panel_B(F, q, ax, panel="B")
    else:
        panel_C(F, d, q, ax, panel="C")
        ax.set_xlabel("\n".join(xlab))
    fit_ylabel(ax, h)
    draw_legend(F, 7, below, plan)
    prefix = "No value to draw. " if any(n["panel"] == p for n in F.notes) else ""
    F.note_line(4, below + legend_height(plan), prefix, panel=p, points=p == "B")
    F.compare = COMPARE[p]
    if p == "B":
        F.caption = note_words(wd, "B")
    else:
        F.terms_always = ("Average over checkpoints",)  # sec. 16-11 (3)
        F.caption = note_words(wd, "C_F6", "Q3", "C")
    return F


def fig_B(d, q, tr, two=frozenset()):
    return fig_panel(d, q, tr, "B", two)


def fig_C(d, q, tr, two=frozenset()):
    return fig_panel(d, q, tr, "C", two)


def fig_F5(d, q, tr, two=frozenset()):
    """Sec. 15-5: Q2's comparison 1 at the three betas, seed 1 only; panels MuonW, Muon1, Muon2 above and MuonH's
    muonh_up and s1_d0 below; drawn as B with the color = beta and every line solid; one y range for the five."""
    panels = [("muonw", "s1_d0"), ("muon1", "s1_d0"), ("muon2", "s1_d0"), ("muonh", "muonh_up"), ("muonh", "s1_d0")]
    wd = Words()
    left, right, gap, ah = 44.0, 8.0, 8.0, 118.0
    colw = (W_IN * 72 - left - right - 2 * gap) / 3
    heads = [heading_lines(wd.w("MuonH muonh_up") if form == "muonh_up" else wd.w("{m} s1_d0", m=NAME[m]),
                           colw + gap - 2) for m, form in panels]
    title_h = 13.0 + extra_lines(1 + max(h.count("\n") for h in heads), FS_HEAD)
    xlab_n = len(wrap_lines(S.FIG_WORDS[XLABEL_PROGRESS][0], colw + gap - 2))
    row_h = title_h + ah + TICK1 + XL + extra_lines(xlab_n) + 6
    leg = plan_legend(W_IN * 72 - 8, [(None, beta_handles() + b_legend(wd))])
    nl = legend_height(leg)
    H = 4 + 14 + 2 * row_h + nl + LH + 10
    H += LH if "note" in two else 0.0
    F = Figure("t12_fig_F5", W_IN, H, tr, wd)
    F.two = two
    top = 4.0
    F.heading(4, top, 0, "F5. Estimated noise scale during training at β = 0.95, 0.975 and 0.929 (seed 1)")
    top += 14
    made = []
    for i, (m, form) in enumerate(panels):
        r, c = divmod(i, 3)
        x0, y0 = left + c * (colw + gap), top + r * row_h
        panel = f"F5 {NAME[m]} {form}"
        F.heading(x0, y0, 0, heads[i])
        items, pieces = [], []
        for b in BETAS:
            up = form == "muonh_up"
            its, ps = q2_series(F, q, panel, f"q2_{m}_{b}_s1", form, BETA_COLOR[b], "^" if up else MARKER[m], "-",
                                1.6 if up else LW_JOIN)
            items += its
            pieces += ps
        made.append((F.axes(x0, y0 + title_h, colw, ah), items, pieces, panel, c, x0, y0))
    ylim, _ = log_range([it for _, its, *_ in made for it in its], 1.5, (1e3, 1e7))
    for ax, items, pieces, panel, c, x0, y0 in made:
        yt = token_axis(F, ax, "y", ylim)
        progress_axis(ax, wd, colw + gap - 2)
        if c == 0:
            ax.set_ylabel(YLABEL_B)
            fit_ylabel(ax, ah)
        else:
            ax.tick_params(labelleft=False)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), xscale="linear", yscale="log", yticks=yt)
        if not items:
            no_value(F, panel, x0, y0 + 1, colw)
        draw_pieces(F, ax, panel, pieces)
        draw_items(F, ax, items, ylim)
        place_symbols(F, ax, items, ylim)
    y = top + 2 * row_h
    draw_legend(F, 4, y, leg)
    F.note_line(4, y + nl, points=True)
    F.compare = COMPARE["F5"]
    F.caption = note_words(wd, "B", "LR")
    return F


def fig_F6(d, q, tr, two=frozenset()):
    """Sec. 15-5: Q2's comparison 2 at every condition, drawn as C, one panel per method (2 × 2), color = beta; no
    seeds bar; one range for the four panels."""
    wd = Words()
    left, right, gap, title_h, ah = 58.0, 10.0, 12.0, 13.0, 120.0
    colw = (W_IN * 72 - left - right - gap - left) / 2
    xlab = wrap_lines(XLABEL_BHAT, colw + 12)
    wd.w(XLABEL_BHAT_OLD)
    row_h = title_h + ah + TICK1 + len(xlab) * LH + 3 + 8
    entries = beta_handles("marker") + c_legend(wd, 0, seeds=False) + [
        (Line2D([], [], color=BLACK, marker="^", ls="none", ms=MS, mew=0.7), wd.w(EST_OLD["muonh_up"])),
        ((Line2D([], [], color=BLACK, marker="o", ls="none", ms=MS, mew=0.7),
          Line2D([], [], color=BLACK, marker="s", ls="none", ms=MS, mew=0.7)), wd.w(EST_OLD["s1_d0"]))]
    leg = plan_legend(W_IN * 72 - 8, [(None, entries)])
    nl = legend_height(leg)
    H = 4 + 14 + 2 * row_h + nl + LH + 10
    H += LH if "note" in two else 0.0
    F = Figure("t12_fig_F6", W_IN, H, tr, wd)
    F.two = two
    top = 4.0
    F.heading(4, top, 0, "F6. " + wd.w("Estimated vs. measured CBS at every condition (seed 1)"))
    top += 14
    made = []
    for i, m in enumerate(METHODS):
        r, c = divmod(i, 2)
        x0, y0 = left + c * (colw + gap + left), top + r * row_h
        panel = f"F6 {NAME[m]}"
        F.heading(x0, y0, 0, NAME[m])
        items = c_items(F, d, q, panel, [(m, b) for b in BETAS], lambda mm, b: BETA_COLOR[b])
        made.append((F.axes(x0, y0 + title_h, colw, ah), items, panel, x0, y0))
    allitems = [it for _, its, *_ in made for it in its]
    xl, yl, _ = c_ranges(allitems)
    for ax, items, panel, x0, y0 in made:
        xt = token_axis(F, ax, "x", xl)
        yt = token_axis(F, ax, "y", yl)
        F.ranges[panel] = dict(x=list(xl), y=list(yl), xscale="log", yscale="log", xticks=xt, yticks=yt)
        if not items:
            no_value(F, panel, x0, y0 + 1, colw)
        c_lines(F, ax, panel, xl, yl)
        draw_items(F, ax, items, yl, xlim=xl)
        ax.set_xlabel("\n".join(xlab))
        ax.set_ylabel(wd.w(YLABEL_C))
        fit_ylabel(ax, ah)
        place_symbols(F, ax, items, yl)
    y = top + 2 * row_h
    draw_legend(F, 4, y, leg)
    F.note_line(4, y + nl)
    F.compare = COMPARE["F6"]
    F.caption = note_words(wd, "C", "LR")
    return F


def sigma_rows(d):
    """{(method, beta): row} of the sigma-hat table's R14 (t12s33_result.json sigma_hat_tables.r14), or None."""
    tab = d.result.get("sigma_hat_tables")
    if tab is None:
        return None
    rows = tab.get("r14") if isinstance(tab, dict) else None
    if not isinstance(rows, list):
        raise Stopped("the sigma-hat table has no rows of R14")
    return {(r.get("method"), r.get("beta")): r for r in rows if isinstance(r, dict)}


def fig_F7(d, q, tr, two=frozenset()):
    """Sec. 15-5: only when sigma_hat_tables is not None: D drawn with the measured ratios of the sigma-hat table's
    R14 (the rows aggregate used); the estimates are D's. No "Bold: main test"; the main rows are not bold."""
    sig = sigma_rows(d)
    wd = Words()
    leg = plan_legend(W_IN * 72 - 8, [(None, d_legend(wd)[:-1])])  # no band of the main test
    wd.table = [e for e in wd.table if e["old"] != "Within 2× of MuonH measured"]
    nl = legend_height(leg)
    ah = 170.0
    H = 4 + 14 + 6 + ah + TICK2 + XL + nl + LH + 10
    H += LH if "note" in two else 0.0
    F = Figure("t12_fig_F7", W_IN, H, tr, wd)
    F.two = two
    top = 4.0
    F.heading(4, top, 0, "F7. Effect of β with the measured ratios recomputed at σ̂ (sensitivity)")
    top += 14 + 6
    ax = F.axes(52.0, top, W_IN * 72 - 52.0 - 14.0, ah)
    panel_D(F, d, q, ax, panel="F7", measured_of=lambda m, b: (sig.get((m, b)) or {}).get("rho_meas"), main=False)
    y = top + ah + TICK2 + XL
    draw_legend(F, 4, y, leg)
    F.note_line(4, y + nl, ("No value to draw. " if F.notes else "") + ("§ applies. " if F.sections else ""))
    F.compare = CAPTION_NOTE["F7"].format(sigma=SP.SIGMA)  # revision 3.1 (sec. 16-9 (1)): F7's first sentence
    F.caption = note_words(wd, "LR", "seeds") + [s1_sentence(q, tr)]
    return F


# ----------------------------------------------------------------------------- D, revision 4 (sec. 16-14, 16-15)

D_PANELS = ("D(a)", "D(b)", "D(c)")
# revision 4.2 (sec. 16-16 (1)): (b) on (c)'s range, so that its four marks in a column stand apart
D_XLIM = {"D(a)": (0.90, 0.99), "D(b)": (0.915, 0.99), "D(c)": (0.915, 0.99)}
D_XTICKS = {"D(a)": ("0.90", "0.929", "0.95", "0.975", "0.99"), "D(b)": ("0.929", "0.95", "0.975"),
            "D(c)": ("0.929", "0.975")}
D_YLIM = {"D(a)": (0.2, 4.5), "D(b)": (0.5, 2.0), "D(c)": (0.25, 4.0)}  # fixed unless a point is outside (16-15 (1))
D_YTICKS = {"D(a)": (0.25, 0.5, 1.0, 2.0, 4.0), "D(b)": (0.5, 1.0, 2.0), "D(c)": (0.25, 0.5, 1.0, 2.0, 4.0)}
D_SHIFT_B = {"muonw": -0.009, "muon1": -0.003, "muonh": 0.003, "muon2": 0.009}  # beta units, sec. 16-16 (1)
D_SHIFT_C = {"muonh_up": -0.003, "s1_d0": 0.003}  # sec. 16-16 (1)
D_KAPPA_BETA = (0.9, 0.9875)  # the draft formula's line, revision 3.4's beta range
D_BAND_C = (0.5, 2.0)
D_TITLE = "D. Effect of Momentum Parameter (β)"
D_PANEL_TITLE = {"D(a)": "(a) MuonH: measured change with β not resolved (95% intervals include 1)",
                 "D(b)": "(b) Measured ratio for the four Muon variants",
                 "D(c)": "(c) MuonH: predicted ratio ÷ measured ratio"}
D_TITLE_A_PLAIN = "(a) MuonH: measured and predicted change with β"  # any other main judgment (sec. 16-14 (1))
D_XLABEL = "Momentum parameter β"
D_YLABEL = {"D(a)": "Ratio to β = 0.95", "D(b)": "Ratio to β = 0.95", "D(c)": "Predicted ratio ÷ measured ratio"}
D_YLABEL_BREAK = {"Ratio to β = 0.95": "Ratio to\nβ = 0.95", "Predicted ratio ÷ measured ratio":
                  "Predicted ratio ÷\nmeasured ratio"}  # where a y name too long for its frame is broken
D_LABEL = dict(measured="measured: ratio of B̂ (two-point conversion), 95% interval",
               muonh_up="𝔅_MuonH as implemented: ratio of averages",
               kappa="draft formula: ratio of κ (other factors fixed)",
               s1_d0="spectral noise scale (baseline): ratio of averages",
               star="β = 0.95 (reference)", one="no change (ratio 1)",
               band="factor-of-2 range (pre-registered; not a confidence interval)",
               bar="measured-side 95% interval (estimate held fixed)")
D_CAPTION = dict(  # revision 4.2 (sec. 16-16 (2)-(7)): shorter, of the same meaning
    compare="How the estimates and the measured two-point conversion change with momentum β, as a ratio to β = 0.95 "
            "within each optimizer (1 at β = 0.95 by construction), together with the draft formula's ratio of the "
            "momentum factor κ.",
    panels="(a) MuonH, the pre-registered main test. (b) Points in a β column are offset horizontally (weight-decay "
           "pair left, Hyperball pair right). (c) 1 is perfect agreement; shaded: factor-of-2 range used by the "
           "pre-registered test (not a confidence interval); bars: measured-side 95% interval, estimate held fixed "
           "(excludes checkpoint-averaging and seed variation; the test used point values); absolute values: Fig. C.",
    spectral="in (c) it is a baseline, not part of the main test.",
    noise=("plotted as estimated (not converted to the bound-based critical batch size)",
           "not converted to the bound-based critical batch size"),  # (old, new) in the Noise scale phrase
    both="{word} at both β",
    undetermined=", so the test does not support the statement that 𝔅_MuonH predicted the direction of the change",
    s1="𝔅_MuonH vs spectral noise scale: compared, no statement (rule not met: direction undetermined).",
    pairs="Differences between optimizers and between pairs in the change with β are not tested.",
    reference="Marks on the β = 0.95 reference settings: Fig. A and Table T8.",
    drawn="Symbols are drawn only on MuonH's points in (a) and (c)",
    drawn_b=", and {syms} on all measured points in (b)",
)
D_TERMS = ("Noise scale", "𝔅_MuonH as implemented", "Spectral noise scale", "κ", "Average over checkpoints", "B̂")
D_SERIES = {"muonh_up": "𝔅_MuonH", "kappa": "the draft formula", "s1_d0": "the spectral noise scale"}
# pt: the figure's title line, a panel's title line, the gap from a frame to its names, (a)'s frame's left side,
# the width of (a)'s names, (b)'s and (c)'s frames' left sides (their y names; (c)'s on two lines), the width of
# their frames (wide enough for a gap between the tick labels 0.975 and 0.99), the least heights of the frames
D_HEAD, D_PHEAD, D_GAP, D_LEFT_A, D_NAMES_A, D_LEFT_B, D_LEFT_C, D_W_BC = 13.0, 11.0, 6.0, 56.0, 160.0, 38.0, 50.0, 106.0
D_MIN_H = {"D(a)": 44.0, "D(b)": 56.0, "D(c)": 56.0}
D_TICK_PAD = 2.0  # pt: the x tick labels' distance from their ticks (D's rows are low)
D_NAME_LINES = 1.0  # the line spacing of a name broken into lines (the names' column decides the frames' height)
D_HANDLE = 17.0  # pt: a name's marker sample and the space before its words
D_LW = dict(main=1.6, other=1.0)  # (a)'s measured point is the thickest (sec. 16-14 (4))
# the start of a panel's note line: no value in the panel, § on a point of it (D has no "Bold: main test", 16-14 (9))
D_NOTE = {"none": "No value to draw. ", "section": "§ applies. "}


def d_main_undetermined(q):
    """Sec. 16-15 (3) 1: the main judgment's direction is exactly 実測の向きが決まらない at both levels (the word with
    （区間がない） is another word)."""
    rows = q.doc["main_judgment"].get("rows") or {}
    return all((rows.get(BETA_TEXT[b]) or {}).get("direction") == AGG["UNDETERMINED"] for b in AGG["LEVELS"])


def d_s1_undetermined(q):
    """Sec. 16-15 (3) 2: s1_comparison written, without a text, and every direction at both levels is
    実測の向きが決まらない."""
    s1 = q.doc["s1_comparison"]
    dirs = {x.get("beta"): x.get("direction") or {} for x in s1.get("levels") or [] if isinstance(x, dict)}
    return s1.get("written") is True and s1.get("text") is None and all(
        dirs.get(b) and all(v == AGG["UNDETERMINED"] for v in dirs[b].values()) for b in AGG["LEVELS"])


def d_two(v):
    """Sec. 16-14 (10): a number with two decimals; an unbounded end +∞."""
    return "+∞" if math.isinf(v) else f"{v:.2f}"


def d_measured(F, d, q, panel, m, b, x, look, on):
    """The measured ratio of (m, b) at x as a circle or a square with its 95% interval (sec. 16-14 (7)); its marks
    are those of the measured bar of revision 3.4 (marks_14_8 of the main forms' rows of comparison 3), the symbols
    in on put on the point, the others in the caption and T8 only. None if it has no value (not drawn)."""
    src = d.q2cond[(m, b)].get("rho_meas") or {}
    v, word = value_of(src, "rho_meas")
    name = f"{cond_label((m, b))} measured"
    if v is None or not finite_pos(v):
        F.miss(panel, name, word or AGG["NA"], src.get("reason"))
        return None
    lo, hi = interval_of(src, "rho_meas")
    texts = []
    for f in main_forms(m):
        r = q.comp(3, m, b, f, "rho_meas")
        texts += [t for t in (r["marks_14_8"] if r else []) if t not in texts]
    syms = symbols_of(texts)
    for s in SYMBOLS:
        if s in syms and s not in on:
            F.mark(panel, name, s, syms[s], in_figure=False)
    return dict(panel=panel, name=name, x=x, y=v, lo=lo, hi=hi, color=COLOR[m], marker=MARKER[m],
                record=dict(kind="measured"), syms=[s for s in SYMBOLS if s in syms and s in on], sym_texts=syms,
                **look)


def d_section(F, q, panel, it, r, rings, row):
    """§ (sec. 4-9): a ring on the point; the row counted once in the caption however many panels draw it."""
    n_null = q.section(r)
    if not n_null:
        return
    rings.append(it)
    if row not in [x for x, _ in F.sections]:
        F.sections.append((row, n_null))
    F.mark(panel, it["name"], "§", [f"n_null: {n_null}"])


def d_items_a(F, d, q):
    """Sec. 16-14 (4): MuonH's measured ratio (the thickest) and 𝔅_MuonH's ratio (comparison 3, G0, muonh_up) at
    each beta, with the marks of revision 3.4's main-test points (16-15 (3) 4)."""
    items, rings = [], []
    for b in AGG["LEVELS"]:
        x = Q.BETA_VALUE[b]
        it = d_measured(F, d, q, "D(a)", "muonh", b, x, dict(lw=D_LW["main"], ms=5.0, mew=1.0, z=5), SYMBOLS)
        if it:
            items.append(it)
        r = q.comp(3, "muonh", b, "muonh_up", "rho_meas")
        name = f"MuonH β {BETA_TEXT[b]} muonh_up"
        if r is None or not finite_pos(r["value"]):
            F.miss("D(a)", name, AGG["NA"], (r or {}).get("reason") or None)
            continue
        syms = symbols_of(r["marks"])
        it = dict(panel="D(a)", name=name, x=x, y=r["value"], color=BLUE, marker="^", ms=MS + 1, mew=1.0, z=6,
                  record=dict(kind="estimate", estimator="muonh_up"), syms=[s for s in SYMBOLS if s in syms],
                  sym_texts=syms)
        d_section(F, q, "D(a)", it, r, rings, name)
        items.append(it)
    return items, rings


def d_items_b(F, d, q):
    """Sec. 16-14 (5): the four optimizers' measured ratios, offset by optimizer; † and ‡ on every point that has
    them, ¶ in the caption and T8 only (16-15 (3) 4)."""
    items = []
    for m in METHODS:
        for b in AGG["LEVELS"]:
            it = d_measured(F, d, q, "D(b)", m, b, Q.BETA_VALUE[b] + D_SHIFT_B[m],
                            dict(lw=D_LW["other"], ms=MS, mew=0.8, z=4), ("†", "‡"))
            if it:
                items.append(it)
    return items


def d_items_c(F, q):
    """Sec. 16-14 (6): MuonH's factor (comparison 3, measured rho_meas, G0) of muonh_up and s1_d0; the bar is the
    estimate's ratio divided by the ends of the measured ratio's 95% interval (an end +inf gives 0, an end 0 gives
    +inf: the arrows of sec. 4-10); the symbols of the row as in T7a (16-15 (3) 4)."""
    items, rings = [], []
    for b in AGG["LEVELS"]:
        for f in MAIN_FORMS:
            r = q.comp(3, "muonh", b, f, "rho_meas")
            name = f"MuonH β {BETA_TEXT[b]} {f} ÷ measured"
            if r is None or not finite_pos(r["factor"]):
                F.miss("D(c)", name, AGG["NA"], (r or {}).get("reason") or None)
                continue
            est, iv = r["value"], r["reference_interval"]
            lo = hi = None
            if finite_pos(est) and iv is not None and None not in iv:
                lo = est / iv[1]
                hi = math.inf if iv[0] == 0 else est / iv[0]
            syms = symbols_of(r["marks"] + [t for t in r["marks_14_8"] if t not in r["marks"]])
            it = dict(panel="D(c)", name=name, x=Q.BETA_VALUE[b] + D_SHIFT_C[f], y=r["factor"], lo=lo, hi=hi,
                      color=BLUE, marker="^" if f == "muonh_up" else "x", ms=MS + 0.5, mew=1.0, lw=1.0, z=5,
                      record=dict(kind="factor", estimator=f, estimate=est, measured_interval=iv),
                      syms=[s for s in SYMBOLS if s in syms], sym_texts=syms)
            d_section(F, q, "D(c)", it, r, rings, f"MuonH β {BETA_TEXT[b]} {f}")
            items.append(it)
    return items, rings


def d4_range(F, panel, items):
    """Sec. 16-15 (1): the fixed range if every point and every positive, finite interval end is inside it; else
    sec. 4-10's range (min ÷1.2 to max ×1.2 widened to powers of 2), never narrower than the fixed one, recorded in
    the layout as "range widened". Returns (range, widened)."""
    lo_f, hi_f = D_YLIM[panel]
    vals = [it["y"] for it in items] + [e for it in items for e in (it.get("lo"), it.get("hi")) if finite_pos(e)]
    if all(lo_f <= v <= hi_f for v in vals):
        return (lo_f, hi_f), False
    lo = 2.0 ** math.floor(math.log2(min(vals) / 1.2))
    hi = 2.0 ** math.ceil(math.log2(max(vals) * 1.2))
    got = (min(lo, lo_f), max(hi, hi_f))
    F.layout["range widened"][panel] = dict(fixed=[lo_f, hi_f], widened=list(got))
    return got, True


def d_axes(F, ax, panel, items):
    """Sec. 16-14 (2), (3): beta on a linear x axis, the ratio on a log y axis with its fixed ticks (×), or
    power2_ticks on a widened range; a white frame with a light grid at the y ticks only."""
    ylim, widened = d4_range(F, panel, items)
    ax.set_xlim(*D_XLIM[panel])
    ax.set_xticks([float(t) for t in D_XTICKS[panel]])
    ax.set_xticklabels(list(D_XTICKS[panel]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", pad=D_TICK_PAD)
    ax.set_yscale("log", base=2)
    ax.set_ylim(*ylim)
    if widened:
        yt = d_clear_ticks(F, ax, power2_ticks(F, ax, ylim))
    else:
        yt = list(D_YTICKS[panel])
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}×"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", which="major", color="#e6e6e6", lw=0.5)
    ax.set_xlabel(D_XLABEL, labelpad=2.0)
    ax.set_ylabel(D_YLABEL[panel])
    F.ranges[panel] = dict(x=list(D_XLIM[panel]), y=list(ylim), xscale="linear", yscale="log2",
                           xticks=[float(t) for t in D_XTICKS[panel]], yticks=yt, widened=widened)
    if not items:
        no_value(F, panel)
    return ylim


def d_clear_ticks(F, ax, yt):
    """A widened range's y ticks less those whose label overlaps an x tick label (an end of the range sits at the
    frame's corner; power2_ticks's rule, with the x labels counted as kept)."""
    F.fig.canvas.draw()
    rend = F.fig.canvas.get_renderer()
    eps = OV.EPS_PT * F.fig.dpi / 72.0
    xs = [lab.get_window_extent(renderer=rend) for lab in ax.get_xticklabels() if lab.get_text()]
    kept = [v for v, lab in zip(ax.yaxis.get_ticklocs(), ax.get_yticklabels())
            if not any(OV._overlap(lab.get_window_extent(renderer=rend), b, eps) for b in xs)]
    ax.yaxis.set_major_locator(FixedLocator(kept))
    return [float(v) for v in kept]


def d_rings(ax, rings):
    for it in rings:
        ax.plot([it["x"]], [it["y"]], linestyle="none", marker="o", ms=it.get("ms", MS) * 2.2, mfc="none",
                mec=it["color"], mew=0.7, zorder=it.get("z", 3) + 1, label=it["name"])


D_STAR = (Q.BETA_VALUE[AGG["BASE"]], 1.0)


def d_reference(F, ax, panel, star=True):
    """The thin gray dotted line at 1 and (a), (b) the star of beta = 0.95."""
    ax.axhline(1.0, color=GRAY, ls=":", lw=0.6, zorder=1, label="no change (ratio 1)")
    if star:
        ax.plot([D_STAR[0]], [D_STAR[1]], linestyle="none", marker="*", ms=6, color=BLACK, zorder=5,
                label="β = 0.95 reference")


def d_panel_a(F, d, q, ax):
    items, rings = d_items_a(F, d, q)
    ylim = d_axes(F, ax, "D(a)", items)
    xs = [D_KAPPA_BETA[0] + (D_KAPPA_BETA[1] - D_KAPPA_BETA[0]) * i / 200 for i in range(201)]
    ax.plot(xs, [kappa(x) / kappa(Q.BETA_VALUE[AGG["BASE"]]) for x in xs], color=PURPLE, lw=1.0, zorder=2,
            label="Draft formula")
    F.drawn.append(dict(panel="D(a)", item="Draft formula: κ ratio", what="line",
                        at={BETA_TEXT[b]: kappa_ratio(1 - Q.BETA_VALUE[b]) for b in AGG["LEVELS"]}))
    d_reference(F, ax, "D(a)")
    draw_items(F, ax, items, ylim)
    d_rings(ax, rings)
    place_symbols(F, ax, items, ylim, extra=[("β = 0.95 reference", *D_STAR)])
    return items, rings


def d_panel_b(F, d, q, ax):
    items = d_items_b(F, d, q)
    ylim = d_axes(F, ax, "D(b)", items)
    d_reference(F, ax, "D(b)")
    draw_items(F, ax, items, ylim)
    place_symbols(F, ax, items, ylim, extra=[("β = 0.95 reference", *D_STAR)])
    return items


def d_panel_c(F, q, ax):
    items, rings = d_items_c(F, q)
    ylim = d_axes(F, ax, "D(c)", items)
    ax.axhspan(*D_BAND_C, facecolor=GRAY, alpha=0.18, lw=0, zorder=0)
    F.drawn.append(dict(panel="D(c)", item="factor-of-2 range", what="band", low=D_BAND_C[0], high=D_BAND_C[1]))
    d_reference(F, ax, "D(c)", star=False)
    draw_items(F, ax, items, ylim)
    d_rings(ax, rings)
    place_symbols(F, ax, items, ylim)
    return items, rings


def d_marker(color, marker, bar=True, ms=MS):
    """A marker sample of a name: the marker, over a short vertical bar for a point with an interval."""
    dot = Line2D([], [], color=color, marker=marker, ls="none", ms=ms, mew=0.8)
    return (Line2D([], [], color=color, marker="|", ls="none", ms=9, mew=0.8), dot) if bar else dot


def d_names(wd, panel, width):
    """Sec. 16-14 (8): a panel's series names with their marker samples, in the panel's order ((b): MuonW, Muon1,
    MuonH, Muon2, the order of the offsets); an optimizer's long form, or its short form when the long one does not
    fit one line."""
    one = (Line2D([], [], color=GRAY, ls=":", lw=0.8), D_LABEL["one"])
    star = (Line2D([], [], color=BLACK, marker="*", ls="none", ms=6), D_LABEL["star"])
    tri = (d_marker(BLUE, "^", bar=False, ms=MS + 0.5), D_LABEL["muonh_up"])
    if panel == "D(a)":
        return [(d_marker(BLUE, "o", ms=5.0), D_LABEL["measured"]), tri,
                (Line2D([], [], color=PURPLE, lw=1.0), D_LABEL["kappa"]), star, one]
    if panel == "D(b)":
        out = []
        for m in METHODS:
            long = text_width(S.FIG_WORDS[NAME[m]][0]) + D_HANDLE <= width
            out.append((d_marker(COLOR[m], MARKER[m]), wd.w(NAME[m], short=not long)))
        return out + [star, one]
    return [tri, (d_marker(BLUE, "x", bar=False, ms=MS + 0.5), D_LABEL["s1_d0"]),
            (Line2D([], [], color=BLUE, marker="|", ls="none", ms=9, mew=1.0), D_LABEL["bar"]),
            (Patch(facecolor=GRAY, alpha=0.18, lw=0), D_LABEL["band"]), one]


def d_split(total):
    """The widths of (b)'s and (c)'s names out of total pt: the split, in steps of 2 pt, at which the taller of the
    two columns is the lowest (the first such; a placement only)."""
    probe = Words()
    best = None
    for nb in range(56, int(total) - 56 + 1, 2):
        nc = total - nb
        tall = max(d_names_height(d_names(probe, "D(b)", nb), nb), d_names_height(d_names(probe, "D(c)", nc), nc))
        if best is None or tall < best[0] - 1e-9:
            best = (tall, float(nb), nc)
    return best[1], best[2]


def d_draw_names(fig, left, top, W, H, entries, width):
    """The names in one column from (left, top) in pt, each broken into lines that fit width pt. Returns the
    legend."""
    labs = ["\n".join(wrap_lines(lab, width - D_HANDLE)) for _, lab in entries]
    leg = fig.legend(handles=[h for h, _ in entries], labels=[math_text(x) for x in labs], loc="upper left",
                     bbox_to_anchor=(left / W, 1 - top / H), ncol=1, frameon=False, handlelength=1.6,
                     handleheight=0.8, handletextpad=0.4, labelspacing=0.12, borderaxespad=0, borderpad=0,
                     handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    for t in leg.get_texts():
        t.set_linespacing(D_NAME_LINES)
    return leg


def d_names_height(entries, width):
    """The height in pt of d_draw_names's column, measured on a figure of its own."""
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_IN, 4.0), dpi=DPI)
        leg = d_draw_names(fig, 0.0, 0.0, W_IN * 72, 4.0 * 72, entries, width)
        fig.canvas.draw()
        h = float(leg.get_window_extent(renderer=fig.canvas.get_renderer()).height) * 72.0 / DPI
        plt.close(fig)
    return h


def d_caption(F, d, q, tr, wd):
    """Sec. 16-14 (10) with 16-15 (3): the caption's sentences after the Terms, in their order."""
    mj = q.doc["main_judgment"]
    rows = mj.get("rows") or {}
    factors = [(b, num((rows.get(BETA_TEXT[b]) or {}).get("factor"), "main_judgment")) for b in AGG["LEVELS"]]
    result = "Pre-registered result (MuonH): " + d_judgment(q, tr)
    got = [f"{d_two(v)} at β = {BETA_TEXT[b]}" for b, v in factors if v is not None]
    if got:
        result += "; predicted ÷ measured: " + ", ".join(got)
    out = [result + "."]
    main_notes = [tr(n) for n in mj.get("notes") or []]
    main_has = any(row.startswith("MuonH β") and "muonh_up" in row for row, _ in F.sections)
    if main_notes or main_has:
        out.append("Main-test notes: " + "; ".join(main_notes) + (" (§)" if main_has else "") + ".")
    kap = {b: q.comp(3, "muonh", b, AGG["KAPPA"], "rho_meas", agg=AGG["KAPPA"]) for b in AGG["LEVELS"]}
    out.append("Draft formula ÷ measured: " + ", ".join(
        f"{d_two(kap[b]['factor']) if kap[b] and finite_pos(kap[b]['factor']) else 'not available'} at β = "
        f"{BETA_TEXT[b]}" for b in AGG["LEVELS"]) + " (Table T7a).")
    clauses = []
    for b in AGG["LEVELS"]:
        iv = interval_of(d.q2cond[("muonh", b)].get("rho_meas"), "rho_meas")
        if None in iv:
            continue  # 16-15 (3) 5: no measured interval, nothing at this beta
        vals = {f: (q.comp(3, "muonh", b, f, "rho_meas") or {}).get("value") for f in MAIN_FORMS}
        vals["kappa"] = (kap[b] or {}).get("value")
        named = [(f"{D_SERIES[k]} ({d_two(vals[k])})", iv[0] <= vals[k] <= iv[1])
                 for k in ("muonh_up", "kappa", "s1_d0") if vals[k] is not None and finite_pos(vals[k])]
        if not named:
            continue
        span = f"[{d_two(iv[0])}, {d_two(iv[1])}]"
        where = f"the measured 95% interval {span}" if not clauses else f"it ({span})"  # the plan's form
        groups = [([n for n, inside in named if inside is side]) for side in (False, True)]
        said = [f"{d_and(g)} {'lies' if len(g) == 1 else 'lie'} {'inside' if side else 'outside'}"
                for g, side in zip(groups, (False, True)) if g]
        clauses.append(f"at β = {BETA_TEXT[b]}, {said[0]} {where}" + (f" and {said[1]}" if len(said) > 1 else ""))
    if clauses:
        out.append("Descriptive, not part of the pre-registered test: " + "; ".join(clauses) + ".")
    out.append(D_CAPTION["s1"] if d_s1_undetermined(q) else s1_sentence(q, tr))
    return out + note_words(wd, "draft", "LR") + [D_CAPTION["pairs"]] + note_words(wd, "seeds")


def d_judgment(q, tr):
    """Sec. 16-16 (5), (6): aggregate's judgment per level ("向き：β0.975 …（counts）。倍率：…") written from its rows
    without the counts, a word the same at both levels once, and after an undetermined direction at both levels what
    the test does not support (16-15 (3) 1). Its other forms (not judged; both directions agree) as translated."""
    mj = q.doc["main_judgment"]
    if mj.get("counts") is None:
        return tr(mj.get("text") or AGG["NA"])
    rows = mj.get("rows") or {}
    said = []
    for key, name in (("direction", "direction"), ("magnification", "factor")):
        words = [tr(rows[BETA_TEXT[b]][key]) for b in AGG["LEVELS"]]
        if len(set(words)) == 1:
            text = D_CAPTION["both"].format(word=words[0])
        else:
            text = ", ".join(f"β {BETA_TEXT[b]} {w}" for b, w in zip(AGG["LEVELS"], words))
        if key == "direction" and d_main_undetermined(q):
            text += D_CAPTION["undetermined"]
        said.append(f"{name}: {text}")
    return "; ".join(said)


def d_terms():
    """Sec. 16-14 (10), 16-16 (4): D's own phrases of two Terms (the others are revision 3.3's)."""
    phrase = {t: line for t, line, *_ in S.TERMS}
    old, new = D_CAPTION["noise"]
    if old not in phrase["Noise scale"]:
        raise ValueError("the Noise scale phrase lacks the words revision 4.2 shortens")
    return {"Noise scale": phrase["Noise scale"].replace(old, new),
            "Spectral noise scale": phrase["Spectral noise scale"].rstrip(".") + "; " + D_CAPTION["spectral"]}


def d_symbol_where(syms):
    """Sec. 16-14 (10) with 16-15 (3) 4: where D's symbols are drawn, once for all of them: (a) and (c) MuonH's points,
    (b) † and ‡ on every measured point."""
    shown = [s for s in syms if s in ("†", "‡")]
    return D_CAPTION["drawn"] + (D_CAPTION["drawn_b"].format(syms=d_and(shown)) if shown else "") + "."


def d_and(names):
    """"A", "A and B", "A, B and C"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def fig_D(d, q, tr, two=frozenset()):
    """Revision 4 (sec. 16-14, 16-15): D in three panels: (a) MuonH, the main test, the figure's width on top; (b) the
    four optimizers' measured ratios and (c) MuonH's predicted ratio ÷ measured ratio, side by side below, of one
    size; each with its title above, its names outside its frame on the right and its note line below; no heading
    band, no legend box, no top legend. The frames are as high as their names need (a placement only)."""
    wd = Words()
    W = W_IN * 72
    nb, nc = d_split(W - D_LEFT_B - D_LEFT_C - 2 * D_W_BC - 3 * D_GAP - 2.0)
    # per panel: the left side of its block (its y name), of its frame, the frame's width, the names' width; a gap
    # between (b)'s names and (c)'s y name
    c0 = D_LEFT_B + D_W_BC + 2 * D_GAP + nb
    place = {"D(a)": (0.0, D_LEFT_A, W - D_LEFT_A - D_GAP - D_NAMES_A - 2.0, D_NAMES_A),
             "D(b)": (0.0, D_LEFT_B, D_W_BC, nb), "D(c)": (c0, c0 + D_LEFT_C, D_W_BC, nc)}
    names = {p: d_names(wd, p, place[p][3]) for p in D_PANELS}
    grow = {p: LH if f"note {p}" in two else 0.0 for p in D_PANELS}
    below = TICK1 + XL - 2.0 - (3.5 - D_TICK_PAD)  # the tick labels and the axis name under a frame
    # the names may reach down to the end of a one-line note, which ends before them; a second line makes the figure
    # taller, not the frames lower (sec. 4-5 (5))
    room = {p: d_names_height(names[p], place[p][3]) - below - LH for p in D_PANELS}
    h = {"D(a)": max(D_MIN_H["D(a)"], room["D(a)"])}
    h["D(b)"] = h["D(c)"] = max(D_MIN_H["D(b)"], room["D(b)"], room["D(c)"])
    tops = {"D(a)": 3.0 + D_HEAD + D_PHEAD}
    tops["D(b)"] = tops["D(c)"] = tops["D(a)"] + h["D(a)"] + below + LH + grow["D(a)"] + 3.0 + D_PHEAD
    H = tops["D(b)"] + h["D(b)"] + below + LH + max(grow["D(b)"], grow["D(c)"]) + 2.0
    F = Figure("t12_fig_D", W_IN, H, tr, wd)
    F.two, F.svg = two, True
    F.layout = {"height_in": round(H / 72, 4), "axes_height": dict(h), "names_width": {p: place[p][3] for p in D_PANELS},
                "range widened": {}}
    F.heading(4, 3.0, 0, D_TITLE)
    title_a = D_PANEL_TITLE["D(a)"] if d_main_undetermined(q) else D_TITLE_A_PLAIN
    for p in D_PANELS:
        block, left, width, nw = place[p]
        F.text(left, tops[p] - D_PHEAD, title_a if p == "D(a)" else D_PANEL_TITLE[p])  # clear of the y ticks
        ax = F.axes(left, tops[p], width, h[p])
        if p == "D(a)":
            d_panel_a(F, d, q, ax)
        elif p == "D(b)":
            d_panel_b(F, d, q, ax)
        else:
            d_panel_c(F, q, ax)
        if text_width(D_YLABEL[p]) > h[p] - 4:
            ax.set_ylabel(D_YLABEL_BREAK[D_YLABEL[p]], labelpad=2.0)
        d_draw_names(F.fig, left + width + D_GAP, tops[p], F.W, F.H, names[p], nw)
        prefix = (D_NOTE["none"] if any(n["panel"] == p for n in F.notes) else "") + (
            D_NOTE["section"] if any(m["panel"] == p and m["symbol"] == "§" for m in F.marks) else "")
        F.note_line(block + 4, tops[p] + h[p] + below, prefix, panel=p, edge=left + width + D_GAP - 2.0,
                    key=f"note {p}")
    F.compare = D_CAPTION["compare"] + " " + D_CAPTION["panels"]
    F.terms_fixed, F.term_phrase = D_TERMS, d_terms()
    F.symbol_where = d_symbol_where
    F.parts_end = [D_CAPTION["reference"]]
    F.caption = d_caption(F, d, q, tr, wd)
    return F


# ----------------------------------------------------------------------------- the files of a figure (sec. 4-4)

def n_points(n):
    """Revision 2.1 (sec. 4-2): "1 point", "8 points"."""
    return f"{n} point" if n == 1 else f"{n} points"


def caption_parts(F, head, face):
    """Revision 3 to 3.3 (sec. 16-2 P5, 16-9, 16-12): (the sentence of what the figure compares, the names of the
    Terms, the notes, the disclosures after the notes) in the words of revision 3: the notes, the items not drawn
    with their reasons (from four items, their count and Table T8), the rule results, each symbol with its words, its
    count and Table T8, § likewise, and the one sentence of the inputs. face: the figure's texts, in which the Terms'
    names are looked for. An item whose English keeps Japanese (an inserted value kept as it is) is written "see
    record (Japanese text)"."""
    wd = F.wd

    def safe(text):
        if text and S.JAPANESE.search(text):
            F.caption_japanese += 1
            return SEE_RECORD
        return text

    def item(x):  # an item name: the word steps with rule 9
        return wd.ws(x, item=True)

    def why(x):  # revision 2.1 (sec. 4-2): a reason that begins with the state word is written without it
        st, re_ = x["state_en"], x.get("reason_en")
        if not re_:
            return wd.ws(safe(st))
        return wd.ws(safe(re_) if re_.startswith(st) else f"{safe(st)}: {safe(re_)}")
    compare = wd.ws(F.compare)
    notes = [wd.ws(safe(c)) for c in F.caption]
    parts = []
    nd = F.not_drawn
    if F.symbol_where:  # revision 4: D's panels (a) and (b) share MuonH's measured points; each is listed once
        seen = set()
        nd = [x for x in nd if not (x["item"] in seen or seen.add(x["item"]))]
    if len(nd) >= NOT_DRAWN_TO_T8:  # revision 3.3 (sec. 16-12 (4)): the list goes to T8
        parts.append(f"Not drawn: {sum(x.get('points', 1) for x in nd)} (list with reasons in Table T8).")
    elif nd:
        n = sum(x.get("points", 1) for x in nd)
        parts.append(f"Not drawn ({n}): " + "; ".join(
            f"{item(x['item'])}" + (f" [{n_points(x['points'])}]" if x.get("points", 1) != 1 else "")
            + f" ({why(x)})" for x in nd) + ".")
    else:
        parts.append("Not drawn: none.")
    if F.rules:
        parts.append("Rule result: " + "; ".join(f"{item(x['item'])}: {wd.ws(safe(x['text_en']))}"
                                                 for x in F.rules) + ".")
    by = {}
    for mk in F.marks:
        if mk["symbol"] in SYMBOLS:
            by.setdefault(mk["symbol"], []).append(f"{item(mk['item'])}")
    drawn = MARKS_DRAWN.get(F.name)  # F7: where the symbols are put (sec. 15-3); § is on every estimate
    for sym in ("†", "‡", "¶"):  # revision 3.3 (sec. 16-12 (3)): the count and where the list is
        if sym in by:
            if F.symbol_where:  # revision 4 (sec. 16-14 (10)): D counts a point drawn in two panels once
                n, where = len(set(by[sym])), ""
            else:
                n, where = len(by[sym]), f", {wd.w(drawn)}" if drawn else ""
            parts.append(f"{sym} {F.symbol_words(sym, record=True)} ({n}{where}; list in Table T8).")
    if F.symbol_where and any(sym in by for sym in SYMBOLS):
        parts.append(F.symbol_where([sym for sym in SYMBOLS if sym in by]))
    if F.sections:
        parts.append(f"§ null points (bound vacuous) excluded ({len(F.sections)}; list in Table T8).")
    parts += F.parts_end
    parts.append(wd.w("Inputs: …", head=head[:7]))
    if F.terms_fixed is not None:
        return compare, list(F.terms_fixed), notes, parts
    found = set(S.terms_in(list(face) + [compare] + notes + parts[:-1], F.name)) | set(F.terms_always)
    terms = [t for t, *_ in S.TERMS if t in found]
    return compare, terms, notes, parts


def caption_text(compare, terms, notes, parts, own=None):
    """The caption (.tex): (i) the sentence of what the figure compares, (ii) "Terms:", the short phrases of the
    Terms on the figure and "Full definitions: Table T9." (revision 3.3, sec. 16-12 (1)), (iii) the disclosures
    (sec. 16-2 P5). own: {Term: phrase} of a figure's own (D, revisions 4 and 4.2)."""
    phrase = {t: line for t, line, *_ in S.TERMS}
    phrase.update(own or {})
    # revision 3.4 (sec. 16-13 (4)): a figure without a Term has no "Terms:"
    terms_part = ("Terms: " + " ".join(phrase[t] for t in terms) + " " + S.TERMS_END) if terms else S.TERMS_NONE
    text = [compare, terms_part] + notes + parts
    return " ".join(latex(p, caption=True) for p in text) + "\n"


NOT_DRAWN_TO_T8 = 4  # revision 3.3 (sec. 16-12 (4)): from this many items the Not drawn list is in T8 only
MARKS_DRAWN = {"t12_fig_F7": "[F7's marks drawn]"}  # FIG_WORDS's keys (D says where its symbols are in its own way)


PAGE_IN, PAGE_CHARS, PAGE_LINE_PT, PAGE_GAP_IN = 9.0, 95, 12.0, 0.3  # sec. 16-11 (4): TMLR's text height


def page_fit(height_in, tex):
    """Revision 3.2 (sec. 16-11 (4)): does a figure with its caption fit a page? The caption's characters without
    the LaTeX commands, "$", "{" and "}" (a backslash before a sign is left out with them); its height estimated at
    95 characters a line (10 pt text over 6.5 in) and 12 pt a line, a line begun counting whole; the total with
    0.3 in between, against 9.0 in."""
    chars = len(re.sub(r"[${}\\]", "", re.sub(r"\\[A-Za-z]+", "", tex.rstrip("\n"))))
    cap_in = math.ceil(chars / PAGE_CHARS) * PAGE_LINE_PT / 72.0
    total = height_in + cap_in + PAGE_GAP_IN
    return dict(figure_height_in=round(height_in, 4), caption_chars=chars, caption_height_in=round(cap_in, 4),
                total_in=round(total, 4), fits=total <= PAGE_IN)


def write_bytes(path, data):
    with open(path, "xb") as f:
        f.write(data)


def save_figure(F, out, suffix, head, inputs, gate_checks, extra):
    overlaps = OV.find_overlaps(F.fig)
    base = f"{F.name}{suffix}"
    buf = io.BytesIO()
    F.fig.savefig(buf, format="pdf", metadata={"CreationDate": None})
    pdf = buf.getvalue()
    buf = io.BytesIO()
    F.fig.savefig(buf, format="png", dpi=DPI)
    png = buf.getvalue()
    svg = {}
    if F.svg:  # revision 4 (sec. 16-14 (11)): no date and fixed ids, so that the same input gives the same bytes
        buf = io.BytesIO()
        with plt.rc_context({"svg.hashsalt": F.name}):
            F.fig.savefig(buf, format="svg", metadata={"Date": None})
        svg = {f"{base}.svg": buf.getvalue()}
    face = [plain(t.get_text()) for t, _ in OV.texts_of(F.fig)]
    plt.close(F.fig)
    compare, terms, notes, parts = caption_parts(F, head, face)
    cap = caption_text(compare, terms, notes, parts, F.term_phrase).encode()
    fit = page_fit(F.H / 72.0, cap.decode())
    write_bytes(out / f"{base}.pdf", pdf)
    write_bytes(out / f"{base}.png", png)
    for name, data in svg.items():
        write_bytes(out / name, data)
    write_bytes(out / f"{base}_caption.tex", cap)
    rec = dict(figure=base, tool=TOOL, spec=SPEC, tool_sha256=TOOL_SHA256, head=head, inputs_sha256=inputs,
               gate=dict(result="passed", checks=gate_checks), **extra, drawn=F.drawn, not_drawn=F.not_drawn,
               rule_results=F.rules, marks=F.marks, axes=F.ranges, notes=F.notes, note_lines=F.note_lines,
               caption_notes=notes, figure_words=dict(F.wd.record(), compare=compare, terms=terms), page_fit=fit,
               overlaps=overlaps, unmapped=sorted(F.unmapped),
               caption_japanese_replaced=F.caption_japanese, **({"layout": F.layout} if F.layout else {}),
               files={f"{base}.pdf": sha256(pdf), f"{base}.png": sha256(png),
                      **{k: sha256(v) for k, v in svg.items()}, f"{base}_caption.tex": sha256(cap)})
    data = (json.dumps(clean(rec), indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    write_bytes(out / f"{base}.json", data)
    return base, overlaps, {f"{base}.pdf": pdf, f"{base}.png": png, **svg, f"{base}_caption.tex": cap,
                            f"{base}.json": data}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


# ----------------------------------------------------------------------------- tables (sec. 6)

def fmt(x, kind="g"):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return {"steps": f"{x:.0f}", "ratio": f"{x:.3f}", "loss": f"{x:.5f}", "tokens": f"{x:.4g}",
            "g": f"{x:.4g}"}[kind]


def yes_no(v):
    return "" if v is None else "yes" if v else "no"


class Table:
    """A table: CSV with every column; LaTeX without the columns of tex_omit, a cell that keeps Japanese written
    "see CSV (Japanese text)" (revision 1, 19:38 EST)."""

    def __init__(self, name, cols, rows, tex_omit=(), tex=None, longtable=False, signs=False):
        self.name, self.cols, self.rows, self.tex_omit = name, cols, rows, set(tex_omit)
        self.signs = signs  # T9 (revision 3.3): its LaTeX writes the signs as the captions do
        self.tex, self.longtable = tex, longtable  # tex: (cols, rows) of the LaTeX when they are not the CSV's
        self.tex_japanese = 0

    def csv_bytes(self):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.cols)
        w.writerows(self.rows)
        return buf.getvalue().encode()

    def tex_bytes(self):
        cols, rows = self.tex if self.tex else (self.cols, self.rows)
        keep = [i for i, c in enumerate(cols) if c not in self.tex_omit]
        self.tex_japanese = 0
        env = "longtable" if self.longtable else "tabular"

        def cell(c):
            if S.JAPANESE.search(str(c)):
                self.tex_japanese += 1
                return latex(SEE_CSV)
            return latex(c, caption=self.signs)
        out = [r"% needs \usepackage{longtable} in the preamble (sec. 15-5)"] if self.longtable else []
        out += [rf"\begin{{{env}}}{{" + "l" * len(keep) + "}", r"\toprule",
                " & ".join(cell(cols[i]) for i in keep) + r" \\", r"\midrule"]
        if self.longtable:
            out.append(r"\endhead")
        out += [" & ".join(cell(r[i]) for i in keep) + r" \\" for r in rows]
        out += [r"\bottomrule", rf"\end{{{env}}}"]
        return ("\n".join(out) + "\n").encode()


def table_T1(d, tr):
    rows = []
    for m in METHODS:
        for b in BETAS:
            for x in BATCHES:
                p = d.point(m, b, x)
                shown = p["state"] == FIT.IDENT and finite_pos(p["kstar"])
                rows.append([NAME[m], BETA_TEXT[b], batch_label(x), tr(p["state"]), str(p["n"]),
                             fmt(p["kstar"], "steps") if shown else "", fmt(p["low"], "steps") if shown else "",
                             fmt(p["high"], "steps") if shown else "", HOW_TEXT[p["how"]].replace("LR ", ""),
                             "†" if p["case_c"] else "", p["check_status"], "".join(s for s in point_symbols(p)
                                                                                     if s != "†")])
    return Table("t12_table_T1", ["Method", "β", "Batch", "State", "Runs", "K*", "CI low", "CI high", "LR",
                                  "Case C", "Check", "Marks"], rows)


def r_cell(row, tr):
    if not row.get("out"):
        return ""
    lo, hi = interval_of(row, "t12s33_result.json conditions")
    v = num(row.get("r"), "t12s33_result.json conditions")
    iv = f" [{fmt(lo, 'ratio')}, {fmt(hi, 'ratio')}]" if lo is not None else " [no CI]"
    return fmt(v, "ratio") + iv + (" ¶" if quantity_marks(row) else "")


def table_T2(d, tr):
    pairs = [FIT.SF.r_name(b) for b in BATCHES[:-1]]
    rows = []
    for key in [(m, b) for m in METHODS for b in BETAS]:
        c = d.cond[key]
        rs = {x.get("pair"): x for x in c.get("r") or []}
        cbs = c.get("cbs") or {}
        rows.append([NAME[key[0]], BETA_TEXT[key[1]]] + [r_cell(rs.get(p, {}), tr) for p in pairs]
                    + [str(cbs.get("case")), tr(cbs.get("status")), S.pair_label(cbs["pair"]) if cbs.get("pair")
                       else "", tr(cbs.get("text")), ", ".join(S.pair_label(p) for p in c.get("secondary") or []),
                       ", ".join(S.pair_label(x.get("pair")) for x in c.get("s6") or [])])
    return Table("t12_table_T2", ["Method", "β"] + [f"r {S.pair_label(p)}" for p in pairs]
                 + ["Case", "Status", "Pair", "Text", "Secondary (CI > 0.5)", "S6 (CI < 0.5)"], rows)


def table_T3(d, tr):
    rows = []
    for name in FIT.COMPARISONS:
        c = d.result["comparisons"][name]
        for row in c["ratio"]:
            v, word = value_of(row, "comparisons")
            lo, hi = interval_of(row, "comparisons") if v is not None else (None, None)
            band = row.get("band") if v is not None else None
            rows.append([name, f"K* ratio {batch_label(row.get('batch'))}", fmt(v, "ratio"), fmt(lo, "ratio"),
                         fmt(hi, "ratio"), "" if not band else f"[{band[0]}, {band[1]}]",
                         tr(d_state(row)), ""])
        for row in c["r_difference"]:
            v, word = value_of(row, "comparisons")
            lo, hi = interval_of(row, "comparisons") if v is not None else (None, None)
            band = row.get("band") if v is not None else None
            rows.append([name, f"r(b) difference {S.pair_label(row.get('pair'))}", fmt(v, "ratio"), fmt(lo, "ratio"),
                         fmt(hi, "ratio"), "" if not band else f"[{fmt(num(band[0], 'band'), 'ratio')}, "
                                                               f"{fmt(num(band[1], 'band'), 'ratio')}]",
                         tr(d_state(row)), ""])
        rows.append([name, "Effect", "", "", "", "", tr(c.get("effect")) if c.get("effect") else "none", ""])
        rows.append([name, "Items compared", f"{c.get('items_compared')} of {c.get('items')}", "", "", "", "",
                     tr(c.get("multiple_comparison"))])
    for m in METHODS:
        for b in BETAS[1:]:
            for row in d.result["momentum"][m].get("ratio", {}).get(b) or []:
                v, word = value_of(row, "momentum")
                lo, hi = interval_of(row, "momentum") if v is not None else (None, None)
                rows.append([f"Momentum {NAME[m]}", f"β {BETA_TEXT[b]} ÷ β 0.95 {batch_label(row.get('batch'))}",
                             fmt(v, "ratio"), fmt(lo, "ratio"), fmt(hi, "ratio"), "",
                             tr(word) if word else "", "CI includes 1: " + yes_no(row.get("includes_1"))
                             if v is not None else ""])
    return Table("t12_table_T3", ["Comparison", "Item", "Value", "CI low", "CI high", "Band", "State", "Note"], rows)


T4_Q = (("r14", "R14", "ratio", False), ("b_hat", "B̂", "g", False), ("rho_meas", "ρ_meas", "ratio", True),
        ("b_c", "b_c (tokens)", "tokens", False), ("b_c_ratio", "b_c ratio", "ratio", True))


def table_T4(d, tr):
    """Per method and beta: R14, B^, rho_meas, b_c and the ratio of b_c (value, interval, includes 1 for the two
    ratios); 出ない and 範囲の外 with their reasons instead of a value; ‡ and ¶."""
    cols = ["Method", "β"]
    for _, lab, _, inc in T4_Q:
        cols += [lab, f"{lab} CI"] + ([f"{lab} CI includes 1"] if inc else [])
    cols += ["Reason", "Marks"]
    rows = []
    for m in METHODS:
        for b in BETAS:
            row = d.r14[(m, b)]
            cells, reasons = [NAME[m], BETA_TEXT[b]], []
            for q, lab, kind, inc in T4_Q:
                x = row.get(q)
                if x is None:
                    cells += [""] * (3 if inc else 2)
                    continue
                v, word = value_of(x, "t12s33_result.json r14")
                lo, hi = interval_of(x, "t12s33_result.json r14") if v is not None else (None, None)
                cells += [fmt(v, kind) if v is not None else tr(word),
                          f"[{fmt(lo, kind)}, {fmt(hi, kind)}]" if lo is not None else ""]
                if inc:
                    cells.append(yes_no(x.get("includes_1")) if v is not None else "")
                if word:
                    reasons.append(f"{lab}: {tr(x.get('reason'))}")
            marks = row.get("marks") or []
            other = any(quantity_marks(row.get(q)) for q, *_ in T4_Q) or [t for t in marks if t != FROM_BETA_4X]
            rows.append(cells + ["; ".join(reasons), ("‡" if FROM_BETA_4X in marks else "") + ("¶" if other else "")])
    return Table("t12_table_T4", cols, rows)


def kv_table(name, entries):
    """T5 and T6 (revision 1): three columns, item, field and value."""
    return Table(name, ["Item", "Field", "Value"], [[str(a), str(b), "" if v is None else str(v)]
                                                    for a, b, v in entries])


def kv_quantity(e, item, q, kind, tr, where, ci=True):
    """A quantity's value (and interval); for one without a value (出ない, 範囲の外) the value and interval are empty and
    its state and reason are written (revision 1)."""
    v, word = value_of(q, where)
    if v is None:
        e += [(item, "value", "")] + ([(item, "CI", "")] if ci else [])
        e += [(item, "state", tr(word)), (item, "reason", tr(q.get("reason")) if q.get("reason") else "")]
        return
    e.append((item, "value", fmt(v, kind)))
    if ci:
        lo, hi = interval_of(q, where)
        e.append((item, "CI", f"[{fmt(lo, kind)}, {fmt(hi, kind)}]" if lo is not None else ""))


def table_T5(d, tr):
    s32, sig = d.result["s32"], d.result["sigma"]
    e = []
    for m in METHODS:
        x = (s32.get("methods") or {}).get(m) or {}
        it = f"3-2 {NAME[m]}"
        e.append((it, "n", x.get("n")))
        kv_quantity(e, it + " mean", dict(value=x.get("mean")), "loss", tr, "s32", ci=False)
        e += [(it, "sd", fmt(num(x.get("sd"), "s32"), "loss")), (it, "marks", "; ".join(tr(t) for t in
                                                                                       x.get("marks") or []))]
    for name in FIT.COMPARISONS:
        x = (s32.get("comparisons") or {}).get(name) or {}
        it = f"3-2 {name}"
        kv_quantity(e, it + " |difference| / sqrt(1/n1 + 1/n2)", x, "g", tr, "s32", ci=False)
        e += [(it, "difference", fmt(num(x.get("difference"), "s32"), "g")),
              (it, "verdict (limit 0.004)", tr(x.get("verdict")) if x.get("verdict") else ""),
              (it, "marks", "; ".join(tr(t) for t in x.get("marks") or []))]
    kv_quantity(e, "σ̂", sig, "g", tr, "sigma")
    e += [("σ̂", "dof", sig.get("dof")), ("σ̂", "tables at σ̂ made", yes_no(d.result.get("sigma_hat_tables") is not None))]
    return kv_table("t12_table_T5", e)


def table_T6(d, tr):
    e = []
    for row in (d.result.get("dang") or {}).get("rows") or []:
        it = f"Dang et al. (todo12 801) {point_label(d.points[row.get('point')])}"
        for k in ("dang_steps", "dang_val_loss", "line_at_dang_steps", "s32_mean", "s32_n", "s32_mean_difference",
                  "note"):
            if k in row:
                v = row[k]
                e.append((it, k, tr(v) if isinstance(v, str) else fmt(num(v, "dang"), "g") if v is not None else ""))
        for k, v in (row.get("first") or {}).items():
            e.append((it, f"first.{k}", "; ".join(tr(t) for t in v) if isinstance(v, list)
                      else str(v) if isinstance(v, (bool, str, int)) else fmt(num(v, "dang"), "g")))
    for row in d.result.get("khat") or []:
        it = f"K̂*/K (todo12 786) {row.get('condition')}"
        e += [(it, "K", row.get("K")), (it, "L", row.get("L_text"))]
        kv_quantity(e, it, row, "g", tr, "khat", ci=False)
        e.append((it, "outside [0.77, 1.3]", yes_no(row.get("outside"))))
    for key in [(m, b) for m in METHODS for b in BETAS]:
        br = d.cond[key].get("border") or {}
        it = f"Bcrit and B* {cond_label(key)}"
        if br.get("value") == FIT.NA:
            e += [(it, "value", ""), (it, "CI", ""), (it, "state", tr(FIT.NA)), (it, "reason", tr(br.get("reason")))]
            continue
        for k in ("bcrit_tokens", "bstar_tokens"):
            if k in br:
                e.append((it, k, fmt(num(br[k], "border"), "tokens")))
        for k in ("bcrit_interval", "bstar_interval"):
            iv = br.get(k)
            if iv:
                e.append((it, k, f"[{fmt(num(iv[0], 'border'), 'tokens')}, {fmt(num(iv[1], 'border'), 'tokens')}]"))
        if "fit" in br:
            e.append((it, "fit", tr(br["fit"])))
        e.append((it, "failed_fraction", fmt(num(br.get("failed_fraction"), "border"), "g")))
    return kv_table("t12_table_T6", e)


def opt_tr(tr, text):
    return tr(text) if text else ""


def group_en(name):
    return S.group_label(name) or name


def comp_label(r):
    return (f"comparison {r['comparison']} {NAME[r['method']]} β {BETA_TEXT[r['beta']]} {r['estimator']} "
            f"{r['measured']} {r['aggregation']}")


T7A_EN = ("reason", "reference", "verdict", "direction", "magnification", "reasons", "sigma_hat_direction",
          "sigma_hat_magnification", "sigma_hat_reasons", "marks")
T7A_TEX = ("Comparison", "Method", "β", "Estimator", "Measured", "Aggregation", "Value", "Reference", "Factor",
           "Verdict", "Direction", "Magnification", "Robust", "σ̂ direction", "Symbols")


def row_symbols(q, r):
    """†, ‡, § and ¶ of a row of the comparisons (the words are in T8)."""
    syms = symbols_of(r["marks"] + [t for t in r["marks_14_8"] if t not in r["marks"]])
    return "".join(s for s in ("†", "‡") if s in syms) + ("§" if q.section(r) else "") + ("¶" if "¶" in syms else "")


def table_T7a(d, q, tr):
    """Sec. 15-5: every row of comparisons 2 and 3; the CSV has every column of aggregate's and their English, the
    LaTeX (longtable) the columns of sec. 15-5 in English."""
    cols = list(AGG["COMP_COLS"]) + ["group_en", "base_group_en"] + [f"{c}_en" for c in T7A_EN] + [
        "marks_14_8_marks", "marks_14_8_en", "symbols"]
    rows, tex = [], []
    for r in q.comps:
        raw = r["raw"]
        en = dict(reason=opt_tr(tr, raw["reason"]), verdict=opt_tr(tr, raw["verdict"]),
                  reference=tr(raw["reference"]) if r["reference"] in (AGG["NA"], AGG["OUT"]) else raw["reference"],
                  direction=opt_tr(tr, raw["direction"]), magnification=opt_tr(tr, raw["magnification"]),
                  reasons="; ".join(tr(x) for x in r["reasons"]),
                  sigma_hat_direction=opt_tr(tr, raw["sigma_hat_direction"]),
                  sigma_hat_magnification=opt_tr(tr, raw["sigma_hat_magnification"]),
                  sigma_hat_reasons="; ".join(tr(x) for x in r["sigma_hat_reasons"]),
                  marks="; ".join(tr(x) for x in r["marks"]))
        sym = row_symbols(q, r)
        rows.append([raw[c] for c in AGG["COMP_COLS"]] + [group_en(raw["group"]),
                                                         group_en(raw["base_group"]) if raw["base_group"] else ""]
                    + [en[c] for c in T7A_EN] + ["; ".join(r["marks_14_8"]),
                                                 "; ".join(mark_en(tr, x) for x in r["marks_14_8"]), sym])
        ref = r["reference"]
        tex.append([str(r["comparison"]), NAME[r["method"]], BETA_TEXT[r["beta"]], r["estimator"], r["measured"],
                    r["aggregation"], fmt(r["value"]), en["reference"] if isinstance(ref, str) else fmt(ref),
                    fmt(r["factor"]), en["verdict"], en["direction"], en["magnification"], yes_no(r["robust"]),
                    en["sigma_hat_direction"], sym])
    return Table("t12_table_T7a", cols, rows, tex=(list(T7A_TEX), tex), longtable=True)


T7B = ("group", "used", "reason_not_used", "form", "aggregation", "value_tokens", "n", "n_below_eta_min", "n_invalid",
       "n_null", "reason", "max_share", "half_note")


def table_T7b(d, q, tr):
    """Sec. 15-5: the groups' levels (q2_levels.csv's columns of sec. 15-5, with the English)."""
    cols = ["group", "group_en", "used", "reason_not_used", "reason_not_used_en", "form", "aggregation",
            "value_tokens", "n", "n_below_eta_min", "n_invalid", "n_null", "reason", "reason_en", "max_share",
            "half_note", "half_note_en"]
    rows, tex = [], []
    for r in q.levels:
        raw = r["raw"]
        rows.append([raw["group"], group_en(raw["group"]), raw["used"], raw["reason_not_used"],
                     opt_tr(tr, raw["reason_not_used"]), raw["form"], raw["aggregation"], raw["value_tokens"],
                     raw["n"], raw["n_below_eta_min"], raw["n_invalid"], raw["n_null"], raw["reason"],
                     opt_tr(tr, raw["reason"]), raw["max_share"], raw["half_note"], opt_tr(tr, raw["half_note"])])
        tex.append([group_en(raw["group"]), yes_no(r["used"]), opt_tr(tr, raw["reason_not_used"]), raw["form"],
                    raw["aggregation"], fmt(r["value_tokens"], "tokens"), raw["n"], raw["n_below_eta_min"],
                    raw["n_invalid"], raw["n_null"], opt_tr(tr, raw["reason"]), fmt(r["max_share"], "ratio"),
                    opt_tr(tr, raw["half_note"])])
    return Table("t12_table_T7b", cols, rows, tex=(["Group", "Used", "Reason not used", "Form", "Aggregation",
                                                     "Value (tokens)", "n", "n below η_min", "n invalid", "n null",
                                                     "Reason", "Max share", "Half note"], tex))


def table_T7c(d, q, tr):
    """Sec. 15-5: the main judgment and 𝔅 against S1 (item, field, value)."""
    mj, s1 = q.doc["main_judgment"], q.doc["s1_comparison"]
    e = [("Main judgment", "text", opt_tr(tr, mj.get("text"))),
         ("Main judgment", "notes", "; ".join(tr(x) for x in mj.get("notes") or []))]
    for beta, x in (mj.get("rows") or {}).items():
        it = f"Main judgment β {beta}"
        e += [(it, "judged", yes_no(x.get("judged"))), (it, "direction", opt_tr(tr, x.get("direction"))),
              (it, "magnification", opt_tr(tr, x.get("magnification"))),
              (it, "factor", fmt(num(x.get("factor"), "main_judgment"))),
              (it, "reasons", "; ".join(tr(r) for r in x.get("reasons") or []))]
    for key in ("direction", "magnification"):
        counts = (mj.get("counts") or {}).get(key)
        if counts:
            e.append(("Main judgment", f"counts of the {key}", ", ".join(f"{tr(k)} {v}" for k, v in counts.items())))
    e += [("𝔅 vs S1", "written", yes_no(s1.get("written"))), ("𝔅 vs S1", "text", opt_tr(tr, s1.get("text"))),
          ("𝔅 vs S1", "reason", "; ".join(tr(r) for r in s1.get("reason") or []))]
    for lv in s1.get("levels") or []:
        it = f"𝔅 vs S1 β {BETA_TEXT.get(lv.get('beta'), lv.get('beta'))}"
        for k, v in (lv.get("abs_log2") or {}).items():
            e.append((it, f"|log2(ρ_est/ρ_meas)| {k}", fmt(num(v, "s1_comparison"))))
        e += [(it, "smaller", lv.get("smaller") or "none"),
              (it, "geometric mean", fmt(num(lv.get("geometric_mean"), "s1_comparison"))),
              (it, "CI holds the geometric mean", yes_no(lv.get("interval_has_geometric_mean")))]
        for k, v in (lv.get("direction") or {}).items():
            e.append((it, f"direction {k}", opt_tr(tr, v)))
    return kv_table("t12_table_T7c", e)


def table_T7d(d, q, tr):
    """Sec. 15-5: MuonH at beta 0.95, seeds 1-3: muonh_up's and s1_d0's values, their range and reasons."""
    rows = []
    for form in MAIN_FORMS:
        x = q.doc["seeds"].get(form) or {}
        for name, s in (x.get("seeds") or {}).items():
            rows.append([form, group_en(name), fmt(num((s or {}).get("value_tokens"), "seeds"), "tokens"),
                         opt_tr(tr, (s or {}).get("reason"))])
        rng = x.get("range_tokens")
        rows.append([form, "range of the values", "" if not rng else
                     f"[{fmt(num(rng[0], 'seeds'), 'tokens')}, {fmt(num(rng[1], 'seeds'), 'tokens')}]", ""])
    return Table("t12_table_T7d", ["Estimator", "Group", "Value (tokens)", "Reason"], rows)


def t8_q2_rows(q, add):
    """Sec. 15-5, T8's Q2 rows: the groups and measurements not used (role and reason, the measurements after the
    deadline among them), the points not drawn (state not 値あり, no LR multiplier), the points left out of the level
    mean (LR multiplier < 0.1; drawn), the rows of the comparisons without a value, and every mark."""
    for g in Q.GROUPS:
        why = q.unused_reason(g.name)
        if why is not None:
            add("not used", group_en(g.name), "reason_not_used", why)
    done = set()
    for r in q.points:
        key = (r["group"], r["folder"])
        it = f"{group_en(r['group'])} {r['folder']}"
        if key not in done:
            done.add(key)
            if r["role"] != AGG["USED"]:
                add("not used", it, "role", r["role"])
                add("not used", it, "reason", r["reason"])
            for t in r["marks"]:
                add("mark", it, "marks", t)
        g = Q.BY_NAME[r["group"]]
        if r["role"] != AGG["USED"] or r["part"] != "whole" or r["form"] not in main_forms(g.method):
            continue
        it = f"{group_en(r['group'])} {r['form']} j{r['j']}"
        if r["state"] != AGG["VALUE"]:
            add("not drawn", it, "state", r["state"])
        elif r["lr_mult"] is None:
            add("not drawn", it, "lr_mult", AGG["NO_LR"])
        elif r["lr_mult"] < AGG["ETA_MIN"]:
            add("excluded from level mean", it, "lr_mult", f"{r['lr_mult']:.4g} < {AGG['ETA_MIN']:g}")
    for r in q.levels:
        if r["half_note"]:
            add("mark", f"{group_en(r['group'])} {r['form']} {r['aggregation']}", "half_note", r["half_note"])
    for r in q.comps:
        it = comp_label(r)
        if r["value"] is None:
            add("no value", it, "reason", r["reason"])
            for t in r["reasons"]:
                add("no value", it, "reasons", t)
        for t in r["marks"]:
            add("mark", it, "marks", t)
        for t in r["marks_14_8"]:
            add("mark", it, "marks_14_8", t)
        if r["robust"] is False:
            add("mark", it, "robust", r["raw"]["robust"])
        for k in ("sigma_hat_direction", "sigma_hat_magnification"):
            add("mark", it, k, r[k])
        for t in r["sigma_hat_reasons"]:
            add("mark", it, "sigma_hat_reasons", t)
    for t in q.doc["main_judgment"].get("notes") or []:
        add("mark", "main judgment", "notes", t)


def table_T8(d, tr, q2=None):
    """The values not drawn and every mark of the 14-8 inputs (the original and the English); with q2 (part all, the
    Q2 inputs) also the Q2 rows of sec. 15-5."""
    rows, seen = [], set()

    def add(kind, item, field, text):
        key = (kind, item, field, str(text))
        if text in (None, "") or key in seen:
            return
        seen.add(key)
        rows.append([kind, item, field, str(text), mark_en(tr, text)])
    for m in METHODS:
        for b in BETAS:
            for x in BATCHES:
                p = d.point(m, b, x)
                if p["state"] != FIT.IDENT:
                    add("not drawn", point_label(p), "state", p["state"])
                for t in p["marks"]:
                    add("mark", point_label(p), "marks", t)
                if p["check_status"] not in CHECK_DONE:
                    add("mark", point_label(p), "check_status", p["check_status"])
    for r in d.runs:
        for t in r["marks"]:
            add("mark", r["handle"], "marks", t)
        if r["unused_reason"]:
            add("mark", r["handle"], "unused_reason", r["unused_reason"])
    for key in [(m, b) for m in METHODS for b in BETAS]:
        c, lab = d.cond[key], cond_label(key)
        for row in c.get("r") or []:
            it = f"{lab} r {S.pair_label(row.get('pair'))}"
            if not row.get("out"):
                add("not drawn", it, "reason", row.get("reason"))
            for t in quantity_marks(row):
                add("mark", it, "r", t)
        cbs = c.get("cbs") or {}
        if cbs.get("status") == CASE4:
            add("rule result", lab, "cbs.status", cbs.get("status"))
        elif cbs.get("status") != DECIDED:
            add("not drawn", lab, "cbs.status", cbs.get("status"))
        r14 = d.r14[key]
        for t in r14.get("marks") or []:
            add("mark", lab, "r14 marks", t)
        for q in ("r14", "b_hat", "b_c", "rho_meas", "b_c_ratio"):
            x = r14.get(q)
            if x is None:
                continue
            if x.get("value") in (FIT.NA, FIT.OUT_OF_RANGE):
                add("not drawn", lab, f"{q}", x.get("value"))
                add("not drawn", lab, f"{q}.reason", x.get("reason"))
            for t in quantity_marks(x):
                add("mark", lab, q, t)
        q2c = d.q2cond[key]
        for t in q2c.get("marks") or []:
            add("mark", lab, "r14 marks", t)
    for name in FIT.COMPARISONS:
        c = d.result["comparisons"][name]
        for row in c["ratio"] + c["r_difference"]:
            it = f"{name} " + (f"K* ratio {batch_label(row['batch'])}" if "batch" in row
                               else f"r(b) difference {S.pair_label(row.get('pair'))}")
            if row.get("value") == FIT.NA:
                add("not drawn", it, "reason", row.get("reason"))
            for t in quantity_marks(row):
                add("mark", it, "comparison", t)
    for m in METHODS:
        for b in BETAS[1:]:
            for row in d.result["momentum"][m].get("ratio", {}).get(b) or []:
                it = f"{cond_label((m, b))} ÷ β 0.95 {batch_label(row.get('batch'))}"
                if row.get("value") == FIT.NA:
                    add("not drawn", it, "reason", row.get("reason"))
                for t in quantity_marks(row):
                    add("mark", it, "momentum", t)
    s32 = d.result["s32"]
    for m, x in (s32.get("methods") or {}).items():
        if x.get("mean") == FIT.NA:
            add("not drawn", f"3-2 {NAME.get(m, m)}", "mean", FIT.NA)
        for t in x.get("marks") or []:
            add("mark", f"3-2 {NAME.get(m, m)}", "marks", t)
    for name, x in (s32.get("comparisons") or {}).items():
        if x.get("value") == FIT.NA:
            add("not drawn", f"3-2 {name}", "reason", x.get("reason"))
        for t in x.get("marks") or []:
            add("mark", f"3-2 {name}", "marks", t)
    if d.result["sigma"].get("value") == FIT.NA:
        add("not drawn", "σ̂", "reason", d.result["sigma"].get("reason"))
    for x in (d.result.get("sigma_hat_tables") or {}).get("differences") or []:
        add("mark", f"σ̂ {x.get('where')}", "differences", x.get("what"))
    for mk in d.result.get("marks_list") or []:
        if isinstance(mk, dict):
            add("mark", ", ".join(str(p) for p in mk.get("points") or []), "marks_list",
                f"{mk.get('kind')}：{mk.get('text')}（{mk.get('source')}）")
    for row in (d.result.get("dang") or {}).get("rows") or []:
        for t in (row.get("first") or {}).get("marks") or []:
            add("mark", row.get("point"), "dang first", t)
    if q2 is not None:
        t8_q2_rows(q2, add)
    return Table("t12_table_T8", ["Kind", "Item", "Field", "Original", "English"], rows, tex_omit=("Original",))


def table_T9():
    """Revision 3.3 (sec. 16-12 (2)): the Terms' full definitions (sec. 16-4's 15 one-liners as they are) and, last,
    the code names and the words of T8's item names. Both parts write it."""
    return Table("t12_table_T9", ["Term", "Definition"], [list(r) for r in S.LONG_TERMS] + [list(S.T9_LAST)],
                 signs=True)


TABLES_T12S33 = (table_T1, table_T2, table_T3, table_T4, table_T5, table_T6, table_T8)
FIGURES_T12S33 = (fig_A, fig_F1a, fig_F1b, fig_F2, fig_F3, fig_F4)  # revision 3.4: F1 in two
TABLES_Q2 = (table_T7a, table_T7b, table_T7c, table_T7d)
FIGURES_Q2 = (fig_B, fig_C, fig_D, fig_F5, fig_F6, fig_F7)  # revision 3.2: no main figure


def two_if_needed(draw):
    """Sec. 4-5 (5), revision 2.1: draw(two) is drawn with no two-line note; if a note does not fit one line even
    without its symbols, the figure is drawn again with those notes on two lines (the room below grows)."""
    F = draw(frozenset())
    if F.wants_two:
        plt.close(F.fig)
        F = draw(frozenset(F.wants_two))
    return F


def makers(part, d, q, tr):
    """[(name, a function drawing the figure or None if it is not made)] and [functions making the tables] of a
    part, in the order they are written. F7 is made only when the sigma-hat tables are not None (sec. 6)."""
    figs = [(f.__name__.replace("fig_", "t12_fig_"), lambda f=f: two_if_needed(lambda two: f(d, tr, two=two)))
            for f in FIGURES_T12S33]
    tabs = [lambda t=t: t(d, tr) for t in TABLES_T12S33[:-1]]
    if part != "all":
        return figs, tabs + [lambda: table_T8(d, tr), table_T9]
    for f in FIGURES_Q2:
        name = f.__name__.replace("fig_", "t12_fig_")
        made = f is not fig_F7 or d.result.get("sigma_hat_tables") is not None
        figs.append((name, (lambda f=f: two_if_needed(lambda two: f(d, q, tr, two=two))) if made else None))
    return figs, tabs + [lambda t=t: t(d, q, tr) for t in TABLES_Q2] + [lambda: table_T8(d, tr, q), table_T9]


# ----------------------------------------------------------------------------- the whole

def build(d, tr, q=None):
    """The figures (not saved) and the tables of the part t12s33, or with q of the part all."""
    figs, tabs = makers("all" if q is not None else "t12s33", d, q, tr)
    with plt.rc_context(RC):
        drawn = [f() for _, f in figs if f is not None]
    return drawn, [t() for t in tabs]


def suffix_of(part, s33_run, q2_run):
    """The names of the second outputs (sec. 10): t12s33 _r<n>; all (revision 2.1) _s33r<n> for --s33-run <n> and
    _q2r<m> for --q2-run <m>, both _s33r<n>_q2r<m>."""
    if part != "all":
        return f"_r{s33_run}" if s33_run else ""
    return (f"_s33r{s33_run}" if s33_run else "") + (f"_q2r{q2_run}" if q2_run else "")


def before_of(before_dir):
    """Revision 3 (sec. 16-7): the folder of the figures drawn before revision 3 as given, and the SHA-256 of each file
    in it; refused if it is not a folder."""
    b = Path(before_dir)
    if not b.is_dir():
        raise Refused("before-dir not a folder")
    files = {f.name: sha256(f.read_bytes()) for f in sorted(b.iterdir()) if f.is_file()}
    return dict(folder=str(before_dir), files=len(files), sha256=files)


def run(part, out_dir, s33_run=None, q2_run=None, repo=None, results=RESULTS, before_dir=None):
    """(lines to print, exit code). repo and results are replaced by the tests only (repo None: this repository).
    before_dir: written to the part's record as before_rev3 (revision 3); not written without it."""
    out_dir, repo = Path(out_dir), Path(repo or REPO)
    if part != "all":
        q2_run = None  # sec. 1 (revision 1): t12s33 does not use --q2-run and records null
    head, files, data, checks = gate(part, out_dir, repo, s33_run, q2_run, results)
    before = before_of(before_dir) if before_dir is not None else None
    d = Inputs(files, data)
    q = Q2Inputs(files, data) if part == "all" else None
    tr = S.Translator()
    suffix = suffix_of(part, s33_run, q2_run)
    inputs = {rel: sha256(data[rel]) for _, rel in files}
    extra = dict(part=part, s33_run=s33_run, q2_run=q2_run, versions=VERSIONS)
    out_dir.mkdir(parents=True, exist_ok=True)
    written, lines, code, replaced, not_made = {}, [], 0, {}, {}
    figs, tabs = makers(part, d, q, tr)
    with plt.rc_context(RC):
        for name, f in figs:
            if f is None:
                not_made[f"{name}{suffix}"] = "not drawn: sigma_hat_tables is None"
                lines.append(f"{name}{suffix}: not drawn (sigma_hat_tables is None)")
                continue
            F = f()
            F.q2_inputs = part == "all"
            base, overlaps, files_ = save_figure(F, out_dir, suffix, head, inputs, checks, extra)
            written.update(files_)
            replaced[f"{base}_caption.tex"] = F.caption_japanese
            lines.append(f"{base}: overlaps {len(overlaps)}")
            if overlaps:
                code = 1
    for t in tabs:
        tab = t()
        for ext, data_ in (("csv", tab.csv_bytes()), ("tex", tab.tex_bytes())):
            name = f"{tab.name}{suffix}.{ext}"
            write_bytes(out_dir / name, data_)
            written[name] = data_
        replaced[f"{tab.name}{suffix}.tex"] = tab.tex_japanese
    rec = dict(tool=TOOL, spec=SPEC, tool_sha256=TOOL_SHA256, head=head, inputs_sha256=inputs,
               gate=dict(result="passed", checks=checks), **extra,
               outputs={k: sha256(v) for k, v in sorted(written.items())}, unmapped=tr.unmapped_list(),
               tex_japanese_replaced=dict(sorted(replaced.items())), figures_not_drawn=not_made)
    if before is not None:
        rec["before_rev3"] = before
    if part == "all":
        rec["latex_packages"] = dict(longtable="t12_table_T7a needs \\usepackage{longtable} in the paper's preamble "
                                               "(whether it is there is not checked)")
    name = f"t12_record_{part}{suffix}.json"
    data_ = (json.dumps(clean(rec), indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    write_bytes(out_dir / name, data_)
    lines.append(f"unmapped strings: {len(tr.unmapped)}")
    lines.append(f"Japanese replaced in .tex: {sum(replaced.values())}")
    lines += [f"{k} {sha256(v)}" for k, v in sorted({**written, name: data_}.items())]
    return lines, code


def run_number(text):
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("a positive whole number")
    if n < 1:
        raise argparse.ArgumentTypeError("a positive whole number")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=("t12s33", "all"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--s33-run", type=run_number)
    ap.add_argument("--q2-run", type=run_number)
    ap.add_argument("--before-dir")
    args = ap.parse_args(argv)
    try:
        lines, code = run(args.part, Path(args.out_dir), s33_run=args.s33_run, q2_run=args.q2_run,
                          before_dir=args.before_dir)
    except Refused as e:
        print(f"{LINE} refused: {e}", file=sys.stderr)
        return 2
    except Stopped as e:
        print(f"{LINE} stopped: {e}", file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
