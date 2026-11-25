"""exp03 TODO12 (MuonW, MuonH, Muon1, Muon2), spec 14-9: the figures and the appendix tables, drawn from the committed
outputs of 14-8 (and, in the part all, of aggregate) only.

    python scripts/track3_cmp_t12_figures.py <t12s33|all> --out-dir <dir> [--s33-run <n>] [--q2-run <n>]

Implementation 1 (spec 14-9 sec. 12, step 2): the gate (sec. 1), the part t12s33 (t12_fig_A, F1-F4, T1-T6 and the
14-8 rows of T8), the strings (sec. 3, track3_cmp_t12_strings) and the overlap check (sec. 8, track3_fig_overlap).
The part all refuses with "not implemented" until implementation 2; aggregate is not imported here.

The gate refuses with the one line "t12 figures: refused: <reason>" and exit 2 before the contents of an input are
used: the working tree is not clean, an input is not in HEAD, an input differs from HEAD, or the 14-8 output is a
check-inputs output; the out-dir must be outside the working tree and absent or empty. Inputs whose form is not 14-8's
stop with "t12 figures: stopped: <what>" and exit 2. Each figure is written as PDF (fonttype 42, no creation date),
PNG (300 dpi), <name>_caption.tex and <name>.json (the record); each table as CSV and LaTeX (booktabs). A figure with
an overlap (sec. 8) is written and the run ends with exit 1. --s33-run <n> reads results/t12s33_r<n>/ and adds _r<n>
to every name. Only run()'s arguments replace the repository (the tests); the command line and the environment never
do.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_cmp_q2 as Q  # noqa: E402  (BETA_VALUE only)
import track3_cmp_t12_strings as S  # noqa: E402
import track3_cmp_t12s33_fit as FIT  # noqa: E402  (the words and columns of 14-8's outputs)
import track3_fig_overlap as OV  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

REPO = HERE.parent
TOOL = "scripts/track3_cmp_t12_figures.py"
SPEC = "14-9 revision 1.1, implementation 1"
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
QUESTION_A = "How much can we reduce the number of steps by increasing batch size? (β = 0.95)"
TITLE_A = "A. Observation of Critical Batch Size"
COMPARED = "Compared: WD pair (orange) and Hyperball pair (blue) only."
# Revision 1.1 (sec. 4-6, 4-7 and 5 A)
BAND_NAME = "first pair (b, 2b) with K*(2b)/K*(b) > 0.6"
YLABEL_K = "Steps to val loss 3.28, K*"
XLABEL_BATCH = "Batch size (tokens)"
GRAY_TEXT = "#6b6b6b"  # the name of a gray band only; the band's fill stays GRAY
LW_JOIN, LW_PERFECT = 1.0, 0.6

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
        raise Stopped(f"the columns of {name} are not 14-8's")
    if any(len(r) != len(cols) for r in rows[1:]):
        raise Stopped(f"a row of {name} does not have 14-8's columns")
    return [dict(zip(cols, r)) for r in rows[1:]]


# ----------------------------------------------------------------------------- sec. 1: the gate

def input_files(part, s33_run, results=RESULTS):
    """[(what, path in the repository)] of the inputs the part reads (sec. 1)."""
    s33 = Path(results) / (f"t12s33_r{s33_run}" if s33_run else "")
    return [(f"14-8 {n}", (s33 / n).as_posix()) for n in S33_FILES]


def check_out_dir(out, repo):
    r, top = Path(out).resolve(), Path(repo).resolve()
    if r == top or top in r.parents:
        raise Refused("out-dir inside the working tree")
    if r.exists() and (not r.is_dir() or any(r.iterdir())):
        raise Refused("out-dir not empty")


def gate(part, out_dir, repo, s33_run, q2_run, results=RESULTS):
    """Sec. 1, before an input's contents are used: (HEAD, [(what, path)], {path: bytes}, [checks passed])."""
    if part == "all":
        raise Refused("not implemented")
    check_out_dir(out_dir, repo)
    st = git(repo, "status", "--porcelain")
    if st.returncode != 0 or st.stdout.strip():
        raise Refused("not clean")
    res = git(repo, "rev-parse", "HEAD")
    if res.returncode != 0:
        raise Refused("not clean")
    head = res.stdout.strip()
    files = input_files(part, s33_run, results)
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


def latex(s):
    """Text for the caption and the LaTeX tables (a letter with a combining hat becomes \\hat{})."""
    out, i, s = [], 0, str(s)
    while i < len(s):
        ch = s[i]
        if i + 1 < len(s) and s[i + 1] == "\u0302":
            out.append("$\\hat{" + HAT.get(ch, ch) + "}$")
            i += 2
            continue
        out.append(LATEX.get(ch, ch))
        i += 1
    return "".join(out)


LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
         "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$",
         "×": r"$\times$", "→": r"$\to$", "←": r"$\leftarrow$", "≤": r"$\leq$", "≥": r"$\geq$", "≠": r"$\neq$",
         "÷": r"$\div$", "−": r"$-$", "¼": r"$\frac{1}{4}$", "½": r"$\frac{1}{2}$", "β": r"$\beta$",
         "ρ": r"$\rho$", "σ": r"$\sigma$", "κ": r"$\kappa$", "∞": r"$\infty$", "∈": r"$\in$", "†": r"\dag{}",
         "‡": r"\ddag{}", "§": r"\S{}", "¶": r"\P{}", "·": r"$\cdot$", "–": "--", "𝔅": r"$\mathfrak{B}$"}


class Figure:
    """A figure being drawn and what it records (sec. 4-4): the drawn and the not drawn items, the rule results, the
    marks, the axis ranges and the caption's notes."""

    def __init__(self, name, width_in, height_pt, tr):
        self.name, self.tr = name, tr
        self.W, self.H = width_in * 72.0, height_pt
        self.fig = plt.figure(figsize=(width_in, height_pt / 72.0), dpi=DPI)
        self.drawn, self.not_drawn, self.rules, self.marks, self.ranges, self.notes = [], [], [], [], {}, []
        self.unmapped, self.band_boxes, self.ratio_axes, self.note_lines = set(), {}, [], []
        self.caption, self.caption_japanese = [], 0
        self.symbol_places = []  # (axes, the symbols' text, the names of the points it belongs to)

    # placing, in pt from the left and from the top of the figure
    def axes(self, left, top, width, height):
        return self.fig.add_axes([left / self.W, (self.H - top - height) / self.H, width / self.W, height / self.H])

    def text(self, left, top, s, size=FS, ha="left", **kw):
        return self.fig.text(left / self.W, 1 - top / self.H, s, va="top", ha=ha, fontsize=size, **kw)

    def heading(self, left, top, width, s, color=None):
        if color:
            self.fig.patches.append(Rectangle((left / self.W, 1 - (top + HB) / self.H), width / self.W, HB / self.H,
                                              transform=self.fig.transFigure, color=color, lw=0, zorder=0))
            return self.text(left + 3, top + 2.2, s, size=FS_HEAD, color="white", gid=OV.HEADING)
        return self.text(left, top + 1, s, size=FS_HEAD, gid=OV.HEADING)

    # what is recorded
    def en(self, ja):
        got = self.tr(ja)
        if got == S.OTHER:
            self.unmapped.add(str(ja))
        return got

    def miss(self, panel, item, state, reason=None, what="point"):
        self.not_drawn.append(dict(panel=panel, item=item, what=what, state=state, state_en=self.en(state),
                                   reason=reason, reason_en=self.en(reason) if reason else None))

    def rule(self, panel, item, text):
        self.rules.append(dict(panel=panel, item=item, text=text, text_en=self.en(text)))

    def mark(self, panel, item, symbol, texts):
        self.marks.append(dict(panel=panel, item=item, symbol=symbol, texts=list(texts),
                               texts_en=[self.en(t) for t in texts]))

    def count(self, panel=None):
        nd = [x for x in self.not_drawn if panel is None or x["panel"] == panel]
        rr = [x for x in self.rules if panel is None or x["panel"] == panel]
        s = f"Not drawn: {len(nd) if nd else 'none'}" + (" (caption)" if nd else "")
        if rr:
            s += f"; Rule result: {len(rr)} (caption)"
        return s

    def note_line(self, left, top, prefix="", panel=None, right=4.0):
        """Sec. 4-5 (revision 1): the one line outside the frames: the not-drawn count, the rule results and the
        symbols with their words and counts; only the symbols and counts if that does not fit (the words are in the
        caption)."""
        used = {}
        for m in self.marks:
            if panel is None or m["panel"] == panel:
                used[m["symbol"]] = used.get(m["symbol"], 0) + 1
        syms = [s for s in SYMBOLS if s in used]
        head = prefix + self.count(panel)
        t = self.text(left, top, head + "".join(f" · {s} {SYMBOL_TEXT[s]} ({used[s]})" for s in syms))
        edge = (self.W - right) * self.fig.dpi / 72.0
        if syms and t.get_window_extent(renderer=self.fig.canvas.get_renderer()).x1 > edge:
            t.set_text(head + " · " + " · ".join(f"{s} ({used[s]})" for s in syms) + ", see caption")
        self.note_lines.append(dict(panel=panel, text=t.get_text()))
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


def draw_items(F, ax, items, ylim, log=True):
    """The points with their intervals; an end at 0 (log axis) or +inf is an arrow to the frame's edge."""
    for it in items:
        x, y, lo, hi, c = it["x"], it["y"], it.get("lo"), it.get("hi"), it["color"]
        z = it.get("z", 3)
        lw = it.get("lw", 0.7)
        if lo is not None and hi is not None:
            down = lo <= 0 if log else False
            up = math.isinf(hi)
            a = ylim[0] if down else lo
            b = ylim[1] if up else hi
            ax.vlines([x], [y if down else a], [y if up else b], colors=c, lw=lw, zorder=z, label=it["name"])
            for flag, edge in ((down, ylim[0]), (up, ylim[1])):
                if flag:
                    ax.add_patch(FancyArrowPatch((x, y), (x, edge), arrowstyle="-|>", mutation_scale=5, lw=lw,
                                                 color=c, shrinkA=0, shrinkB=0, zorder=z, label=it["name"]))
        kw = fill_kw(it["how"], c)
        ax.plot([x], [y], linestyle="none", marker=it["marker"], ms=it.get("ms", MS), mec=c, mew=0.7, zorder=z + 1,
                label=it["name"], **kw)
        F.drawn.append(dict(panel=it["panel"], item=it["name"], what="point", x=x, y=y, low=lo, high=hi,
                            how=it["how"], marker=it["marker"], fillstyle=kw["fillstyle"],
                            facecolor=kw["markerfacecolor"], **it.get("record", {})))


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


def place_symbols(F, ax, items, ylim, log=True, nearest=False):
    """Sec. 4-9: the symbols next to their points, at the first place among above the interval, below it, right and
    left that overlaps nothing; the first place if none is free (the overlap check then reports it). With nearest
    (A and F3, sec. 11-19 of revision 1.1) a place must also have its centre nearer to its own point than to any
    other point of the panel; if no free place is, the first such place is taken even if it overlaps (the overlap
    check then reports it), since a symbol read as another point's is worse than a reported overlap."""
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


def opt_handles(methods=METHODS, lines=True):
    return [Line2D([], [], color=COLOR[m], marker=MARKER[m], linestyle=DASH[m] if lines else "none", lw=LW_JOIN, ms=MS,
                   mew=0.7, label=NAME[m]) for m in methods]


def how_handles():
    return [Line2D([], [], color=BLACK, marker="o", linestyle="none", ms=MS, mew=0.7, label=HOW_TEXT[h],
                   **fill_kw(h, BLACK)) for h in HOWS]


def legend_line(F, top, handles):
    F.fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - top / F.H), ncol=len(handles),
                 frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=0.9, borderaxespad=0,
                 borderpad=0.1)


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
    ax.set_ylabel(YLABEL_K)
    place_symbols(F, ax, items, ylim, nearest=True)
    return items


def band_legend(F, left, top):
    """Revision 1.1: the band's legend, one line outside the frame (a white box with a gray edge, since a gray fill
    means a band of mixed pairs, and the band's name)."""
    F.fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRAY, lw=0.6, label=BAND_NAME)],
                 loc="upper left", bbox_to_anchor=(left / F.W, 1 - top / F.H), frameon=False, handlelength=1.6,
                 handleheight=0.8, handletextpad=0.4, borderaxespad=0, borderpad=0.1)


def fig_A(d, tr):
    F = Figure("t12_fig_A", 5.5, 3.75 * 72, tr)
    left, right = 44.0, 10.0
    top = 3.0
    legend_line(F, top, opt_handles() + how_handles())
    top += LH + 2
    F.text(F.W / 2, top, COMPARED, ha="center")
    top += LH + 3
    F.heading(left - 40, top, F.W - (left - 40) - right + 6, TITLE_A, HEAD["A"])
    top += HB + 2
    F.text(left - 37, top, QUESTION_A)
    top += LH + 2 * LH + 1
    bottom = TICK2 + XL + LH + LH + 4
    ax = F.axes(left, top, F.W - left - right, F.H - top - bottom)
    panel_A(F, d, ax)
    y = top + (F.H - top - bottom) + TICK2 + XL
    band_legend(F, left - 37, y)
    prefix = "No value to draw. " if any(n["panel"] == "A" for n in F.notes) else ""
    F.note_line(left - 37, y + LH, prefix, panel="A")
    F.caption = [CAPTION_NOTE["A"], CAPTION_NOTE["dotted"], CAPTION_NOTE["band"], CAPTION_NOTE["kstar"]]
    return F


# ----------------------------------------------------------------------------- F1 (sec. 6)

def text_width(s, size=FS):
    """The width in pt of a line of STIX text (for the line breaks of F1's table)."""
    w, _, _ = TextToPath().get_text_width_height_descent(s, FontProperties(family="STIXGeneral", size=size), False)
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


def fig_F1(d, tr):
    """WD and Hyperball (S3): per batch the K* ratio with the LR-grid band, per pair the difference of r(b) with its
    band; the states, the effect, the items compared and the chance of a false 区別できる in the table below."""
    tables = {}
    for name in FIT.COMPARISONS:
        c = d.result["comparisons"][name]
        rows = [f"K* ratio {batch_label(row.get('batch'))}: " + tr(d_state(row)) for row in c["ratio"]]
        rows += [f"r(b) difference {S.pair_label(row.get('pair'))}: " + tr(d_state(row)) for row in c["r_difference"]]
        rows.append("Effect: " + (tr(c["effect"]) if c.get("effect") else "none")
                    + (" ¶" if (name, "effect") in sigma_changes(d) else ""))
        rows.append(f"Items compared: {c.get('items_compared')} of {c.get('items')}")
        rows.append("Multiple comparisons: " + tr(c.get("multiple_comparison")))
        tables[name] = [ln for r in rows for ln in wrapped(r, 5.5 * 72 / 2 - 10)]
    n_lines = max(len(v) for v in tables.values())
    block = 13 + LH + 100 + TICK2 + XL
    H = 4 + 14 + 24 + 2 * block + n_lines * LH + LH + 8
    F = Figure("t12_fig_F1", 5.5, H, tr)
    left, right = 44.0, 8.0
    colw = (F.W - 2 * left - right) / 2
    top = 4.0
    F.heading(4, top, 0, "F1. WD and Hyperball comparisons (β = 0.95)")
    top += 14
    legend_line(F, top, [Line2D([], [], color=c, marker=COMPARE_MARKER, linestyle="none", ms=MS, mew=0.7, label=lab)
                         for c, lab in ((ORANGE, "WD: Muon1 vs MuonW"), (BLUE, "Hyperball: Muon2 vs MuonH"))])
    legend_line(F, top + 12, how_handles())
    top += 24
    changes = sigma_changes(d)
    rows_items = {"ratio": [], "diff": []}
    for col, name in enumerate(FIT.COMPARISONS):
        c = d.result["comparisons"][name]
        m1, m2 = FIT.COMPARISONS[name][:2]
        color = COLOR[m1]
        x0 = left + col * (colw + left)
        for k, part in enumerate(("ratio", "diff")):
            y = top + k * block
            panel = f"F1 {name} {part}"
            ylabel = compare_label(c.get("ratio_of") if part == "ratio" else c.get("difference_of"), part)
            items, bands = [], []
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
                    F.miss(panel, item, row.get("state") or word, row.get("reason"))
                    continue
                lo, hi = interval_of(row, "t12s33_result.json comparisons")
                texts = quantity_marks(row) + (["σ̂で判定が変わる"] if (name, key) in changes else [])
                items.append(dict(panel=panel, name=item, x=x, y=v, lo=lo, hi=hi, color=color,
                                  marker=COMPARE_MARKER, how=weakest(hows), syms=["¶"] if texts else [],
                                  sym_texts={"¶": texts}))
                if isinstance(row.get("band"), list):
                    bands.append((x, [num(e, "t12s33_result.json comparisons") for e in row["band"]]))
            F.heading(x0, y, 0, f"{name}: " + ("K* ratio" if part == "ratio" else "r(b) difference"))
            if not items:
                no_value(F, panel, x0, y + 13, colw)
            ax = F.axes(x0, y + 13 + LH, colw, 100)
            rows_items[part].append((ax, items, bands, color, panel, ylabel))
    for part in ("ratio", "diff"):
        allitems = [it for _, its, *_ in rows_items[part] for it in its]
        ends = [e for _, _, bs, *_ in rows_items[part] for _, bb in bs for e in bb]
        if part == "ratio":
            ylim, _ = log_range(allitems, 1.2, (0.5, 2.0), extra=[1.0] + ends)
        else:
            ylim, _ = lin_range(allitems, extra=[0.0] + ends)
        for ax, items, bands, color, panel, ylabel in rows_items[part]:
            if part == "ratio":
                ratio_axis(F, ax, ylim)
                batch_axis(ax)
                ax.set_xlabel(XLABEL_BATCH)
                ref_line(ax, 1.0, "1")
                if bands:
                    ax.axhspan(bands[0][1][0], bands[0][1][1], color=color, alpha=0.15, lw=0, zorder=0)
            else:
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
    y = top + 2 * block
    for col, name in enumerate(FIT.COMPARISONS):
        c = d.result["comparisons"][name]
        for ja in [d_state(row) for row in c["ratio"] + c["r_difference"]] + [c.get("effect"),
                                                                              c.get("multiple_comparison")]:
            if ja:
                F.en(ja)  # the record's unmapped list
        for i, s in enumerate(tables[name]):
            F.text(4 + col * F.W / 2, y + i * LH, s)
    F.note_line(4, y + n_lines * LH)
    F.caption = [CAPTION_NOTE["F1"]]
    return F


def d_state(row):
    """The Japanese state of a comparison row as the table names it (区別できる with its side)."""
    if row.get("state") == DISTINGUISHABLE and row.get("direction") in ("帯の上", "帯の下"):
        return f"{DISTINGUISHABLE}（{row['direction']}）"
    return row.get("state")


# ----------------------------------------------------------------------------- F2 (sec. 6)

def fig_F2(d, tr):
    """3-2's spread (S5): per method the final val loss of the counted runs of slots F, S2 and S3 at K = 3,250 (s32),
    placed by their slot (revision 1), their mean as a short line, and the WD and Hyperball verdicts."""
    H = 4 + 14 + 12 + 150 + TICK1 + LH + LH + 10
    F = Figure("t12_fig_F2", 5.5, H, tr)
    left, right = 52.0, 10.0
    top = 4.0
    F.heading(4, top, 0, f"F2. Spread of 3-2: final val loss at K = {PL.K_BASE_1X:,} (β = 0.95, 1×, slots F, S2, S3)")
    top += 14
    legend_line(F, top, opt_handles(lines=False) + [Line2D([], [], color=BLACK, lw=1.2, label="mean")])
    top += 12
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
    ax.set_ylabel(f"Final val loss at K = {PL.K_BASE_1X:,}")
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
        F.text(left + (xm - lo_x) / (hi_x - lo_x) * (F.W - left - right), y, f"{name}: " + F.en(verdict),
               ha="center")
    prefix = ("No value to draw. " if not has else "") + "Same tokens (K = 3,250); a different question from F1. "
    F.note_line(4, y + LH, prefix)
    F.caption = notes
    return F


# ----------------------------------------------------------------------------- F3 (sec. 6)

def fig_F3(d, tr):
    """Momentum (S4): per method, above K* at the three betas (as A, moved sideways by beta; beta by the width and
    form of the line) with the measured CBS band of the betas whose status is 決まる, below the K* ratio to beta 0.95
    per batch with its interval and the line at 1. No perfect-scaling line (revision 1)."""
    up_h, lo_h, title_h = 110.0, 90.0, 13.0
    y_up = 4 + 14 + 12 + title_h + 2 * LH
    y_lo = y_up + up_h + TICK2 + XL + LH
    H = y_lo + lo_h + TICK2 + XL + LH + 8
    F = Figure("t12_fig_F3", 5.5, H, tr)
    left, right, gap = 44.0, 8.0, 5.0
    colw = (F.W - left - right - 3 * gap) / 4
    top = 4.0
    F.heading(4, top, 0, "F3. Momentum: K* at β = 0.95, 0.975 and 0.929")
    top += 14
    legend_line(F, top, [Line2D([], [], color=BLACK, ls=BETA_STYLE[b][0], lw=BETA_STYLE[b][1],
                                label=f"β = {BETA_TEXT[b]}") for b in BETAS] + how_handles())
    top += 12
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
            ax.set_ylabel(YLABEL_K)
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
            ax.set_ylabel("Ratio to β = 0.95")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(XLABEL_BATCH)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim_l), yscale="log2", xscale="log2",
                               yticks=list(ax.get_yticks()))
        place_symbols(F, ax, items, ylim_l, nearest=True)
    F.note_line(4, H - LH - 6)
    F.caption = [CAPTION_NOTE["LR"], CAPTION_NOTE["band"]]
    return F


# ----------------------------------------------------------------------------- F4 (sec. 6)

def fig_F4(d, tr):
    """r(b) of the 12 conditions with their intervals, the lines at 0.5 and 0.6, the main result's words per panel;
    the S6 pairs (the whole interval below 0.5) marked ¶. Rows: MuonW | Muon1 at the three betas, then MuonH |
    Muon2."""
    order = [(m, b) for pair in (("muonw", "muon1"), ("muonh", "muon2")) for b in BETAS for m in pair]
    rows_n, ah, th = 6, 48.0, 13.0
    row_h = th + ah + TICK2 + LH + 4
    H = 4 + 14 + 24 + rows_n * row_h + LH + 8
    F = Figure("t12_fig_F4", 5.5, H, tr)
    left, right, gap = 44.0, 8.0, 12.0
    colw = (F.W - left - right - gap) / 2
    top = 4.0
    F.heading(4, top, 0, "F4. r(b) = K*(2b) / K*(b) of the 12 conditions")
    top += 14
    legend_line(F, top, opt_handles(lines=False) + [Line2D([], [], color=BLACK, ls="--", lw=0.6, label="0.6"),
                                                    Line2D([], [], color=BLACK, ls=":", lw=0.6, label="0.5")])
    legend_line(F, top + 12, how_handles())
    top += 24
    panels = []
    for i, key in enumerate(order):
        m, b = key
        row_i, col = divmod(i, 2)
        x0, y0 = left + col * (colw + gap), top + row_i * row_h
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
        cbs = c.get("cbs") or {}
        status = cbs.get("status")
        main = F.en(status) + (f" ({S.pair_label(cbs['pair'])})" if status == DECIDED and cbs.get("pair") else "")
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
        if i % 2 == 0:
            ax.set_ylabel("r(b)")
        else:
            ax.tick_params(labelleft=False)
        F.ranges[panel] = dict(x=list(ax.get_xlim()), y=list(ylim), yscale="linear", xscale="log2")
        place_symbols(F, ax, items, ylim, log=False)
        F.text(x0, y0 + th + ah + TICK2, "Main: " + main)
    F.note_line(4, H - LH - 6)
    F.caption = [CAPTION_NOTE["LR"]]
    return F


# ----------------------------------------------------------------------------- the files of a figure (sec. 4-4)

def caption_text(F, head, inputs):
    """The caption (sec. 4-4): the notes, the items not drawn, the rule results, the marks and the inputs. An item
    whose English keeps Japanese (an inserted value kept as it is) is written "see record (Japanese text)"."""
    def safe(text):
        if text and S.JAPANESE.search(text):
            F.caption_japanese += 1
            return SEE_RECORD
        return text
    parts = [safe(c) for c in F.caption]
    nd = F.not_drawn
    if nd:
        parts.append(f"Not drawn ({len(nd)}): " + "; ".join(
            f"{x['item']} ({safe(x['state_en'])}" + (f": {safe(x['reason_en'])}" if x.get("reason_en") else "") + ")"
            for x in nd) + ".")
    else:
        parts.append("Not drawn: none.")
    if F.rules:
        parts.append("Rule result: " + "; ".join(f"{x['item']}: {safe(x['text_en'])}" for x in F.rules) + ".")
    by = {}
    for mk in F.marks:
        by.setdefault(mk["symbol"], []).append(mk["item"])
    for sym in ("†", "‡", "¶"):
        if sym in by:
            parts.append(f"{sym} {SYMBOL_TEXT[sym]}: " + "; ".join(by[sym]) + ".")
    parts.append(f"Inputs: 14-8 outputs at commit {head[:12]}: "
                 + "; ".join(f"{Path(rel).name} (SHA-256 {sha[:12]})" for rel, sha in inputs.items()) + ".")
    return " ".join(latex(p) for p in parts) + "\n"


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
    plt.close(F.fig)
    cap = caption_text(F, head, inputs).encode()
    write_bytes(out / f"{base}.pdf", pdf)
    write_bytes(out / f"{base}.png", png)
    write_bytes(out / f"{base}_caption.tex", cap)
    rec = dict(figure=base, tool=TOOL, spec=SPEC, tool_sha256=TOOL_SHA256, head=head, inputs_sha256=inputs,
               gate=dict(result="passed", checks=gate_checks), **extra, drawn=F.drawn, not_drawn=F.not_drawn,
               rule_results=F.rules, marks=F.marks, axes=F.ranges, notes=F.notes, note_lines=F.note_lines,
               caption_notes=F.caption, overlaps=overlaps, unmapped=sorted(F.unmapped),
               caption_japanese_replaced=F.caption_japanese,
               files={f"{base}.pdf": sha256(pdf), f"{base}.png": sha256(png), f"{base}_caption.tex": sha256(cap)})
    data = (json.dumps(clean(rec), indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    write_bytes(out / f"{base}.json", data)
    return base, overlaps, {f"{base}.pdf": pdf, f"{base}.png": png, f"{base}_caption.tex": cap, f"{base}.json": data}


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

    def __init__(self, name, cols, rows, tex_omit=()):
        self.name, self.cols, self.rows, self.tex_omit = name, cols, rows, set(tex_omit)
        self.tex_japanese = 0

    def csv_bytes(self):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.cols)
        w.writerows(self.rows)
        return buf.getvalue().encode()

    def tex_bytes(self):
        keep = [i for i, c in enumerate(self.cols) if c not in self.tex_omit]
        self.tex_japanese = 0

        def cell(c):
            if S.JAPANESE.search(str(c)):
                self.tex_japanese += 1
                return latex(SEE_CSV)
            return latex(c)
        out = [r"\begin{tabular}{" + "l" * len(keep) + "}", r"\toprule",
               " & ".join(cell(self.cols[i]) for i in keep) + r" \\", r"\midrule"]
        out += [" & ".join(cell(r[i]) for i in keep) + r" \\" for r in self.rows]
        out += [r"\bottomrule", r"\end{tabular}"]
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


def table_T8(d, tr):
    """The values not drawn and every mark of the 14-8 inputs (the original and the English)."""
    rows, seen = [], set()

    def add(kind, item, field, text):
        key = (kind, item, field, str(text))
        if text in (None, "") or key in seen:
            return
        seen.add(key)
        rows.append([kind, item, field, str(text), tr(text)])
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
    return Table("t12_table_T8", ["Kind", "Item", "Field", "Original", "English"], rows, tex_omit=("Original",))


TABLES_T12S33 = (table_T1, table_T2, table_T3, table_T4, table_T5, table_T6, table_T8)
FIGURES_T12S33 = (fig_A, fig_F1, fig_F2, fig_F3, fig_F4)


# ----------------------------------------------------------------------------- the whole

def build(d, tr):
    """The figures (not saved) and the tables of the part t12s33."""
    with plt.rc_context(RC):
        figs = [f(d, tr) for f in FIGURES_T12S33]
    return figs, [t(d, tr) for t in TABLES_T12S33]


def run(part, out_dir, s33_run=None, q2_run=None, repo=None, results=RESULTS):
    """(lines to print, exit code). repo and results are replaced by the tests only (repo None: this repository)."""
    out_dir, repo = Path(out_dir), Path(repo or REPO)
    head, files, data, checks = gate(part, out_dir, repo, s33_run, q2_run, results)
    d = Inputs(files, data)
    tr = S.Translator()
    suffix = f"_r{s33_run}" if s33_run else ""
    inputs = {rel: d.sha[rel] for _, rel in files}
    extra = dict(part=part, s33_run=s33_run, q2_run=None)
    out_dir.mkdir(parents=True, exist_ok=True)
    written, lines, code, replaced = {}, [], 0, {}
    with plt.rc_context(RC):
        for f in FIGURES_T12S33:
            F = f(d, tr)
            base, overlaps, files_ = save_figure(F, out_dir, suffix, head, inputs, checks, extra)
            written.update(files_)
            replaced[f"{base}_caption.tex"] = F.caption_japanese
            lines.append(f"{base}: overlaps {len(overlaps)}")
            if overlaps:
                code = 1
    for t in TABLES_T12S33:
        tab = t(d, tr)
        for ext, data_ in (("csv", tab.csv_bytes()), ("tex", tab.tex_bytes())):
            name = f"{tab.name}{suffix}.{ext}"
            write_bytes(out_dir / name, data_)
            written[name] = data_
        replaced[f"{tab.name}{suffix}.tex"] = tab.tex_japanese
    rec = dict(tool=TOOL, spec=SPEC, tool_sha256=TOOL_SHA256, head=head, inputs_sha256=inputs,
               gate=dict(result="passed", checks=checks), **extra,
               outputs={k: sha256(v) for k, v in sorted(written.items())}, unmapped=tr.unmapped_list(),
               tex_japanese_replaced=dict(sorted(replaced.items())))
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
    args = ap.parse_args(argv)
    try:
        lines, code = run(args.part, Path(args.out_dir), s33_run=args.s33_run, q2_run=args.q2_run)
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
