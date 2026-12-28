"""exp07 part 18 (the request of 2026-12-27, sec. 5.1 items 1, 2 and 12): the made-up todo5 outputs Figure C's tools
read, a made-up runs' summary, and the tests of todo6_inputs. Every number here is made up (no value of production or
of todo5); no other part's test file is imported.

The world: <root>/todo5/check/todo5_<time>.json (passed), <root>/todo5/figA/<time>/ and <root>/todo5/figB/<time>/
with run_record.json and out/ (the files todo6 reads, each in out/manifest.json with its SHA-256; Figure A's seed-2
refit is written by todo5_figa.seed2_refit and todo5_figa.npz_bytes, so its shape is todo5's), and
<root>/todo4/<run_id>/val.jsonl of each line-3 group's seed-2 run (listed in Figure A's manifest inputs). Line 3's
S_2 follows S_min (1 + B_crit / B) with small made-up factors, S_1 a little above it.
"""
import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False
IN = _load("todo6_inputs", "exp07_todo6_inputs")
RU = _load("todo6_rules", "exp07_todo6_rules")
AN = _load("todo6_analysis", "exp07_todo6_analysis")

L_STAR = 3.4  # made up
SIGMA = 0.02
S_MIN, B_CRIT = 400.0, 250000.0
BATCHES = (65536, 131072, 262144, 524288, 1048576)
FACTORS = {65536: 1.0, 131072: 1.012, 262144: 0.99, 524288: 1.006, 1048576: 0.996}
SEED1_FACTOR = 1.015
LR0, LR_POW = 0.02, 0.3
VERSIONS = ("raw", "ewa0.9:keep")
VERSION = "ewa0.9:keep"
BBAR3, T_A = 100000.0, 26214400
FIGA_NAME, FIGB_NAME = "20261226T100000Z", "20261226T110000Z"
SUMMARY_NAME = "todo5_20261226T120000Z.json"
RID = "exp07-todo4-FAKERUNID-l3-b{B}-s{s}"
RID_MARK = "FAKERUNID"
VAL_EVERY = 16
REFIT_CACHE = {}
SCREEN_LINE = re.compile(r"((gate|analyze): (complete|stopped \(.*\))|[A-Za-z0-9_.]+ [0-9a-f]{64})")


def S2_of(B):
    return S_MIN * (1.0 + B_CRIT / B) * FACTORS.get(B, 1.0)


def value_of_tokens(tok):
    """main_A_U at tokens (made up: it grows as tokens^0.3 from 30,000 at T_4)."""
    return 30000.0 * (tok / T.grid_tokens(4)) ** 0.3


def loss_curve(S, slope=0.4):
    """A made-up loss that crosses L* at step S (L* + slope ln(S / step))."""
    return lambda step: L_STAR + slope * math.log(S / step)


def val_rows_fixed(B, S, length, every=VAL_EVERY, raw_factor=1.03):
    """Val rows of a fixed-batch run to a common length: the version crosses at S, raw a little later."""
    lv, lr = loss_curve(S), loss_curve(S * raw_factor)
    rows = []
    for step in range(every, length + 1, every):
        rows.append(dict(step=step, tokens=step * B, kinds=["val"],
                         versions={"raw": {"loss": lr(step)}, VERSION: {"loss": lv(step)}}))
    return rows


def point(step, B, value, status="estimated"):
    p = dict(step=step, tokens=step * B, kinds=["grid4"], status=status, drawn=step >= I5.STEP_MIN_DRAW,
             excluded_reasons=[])
    if status == "estimated":
        def ent(x):
            return {"token": x, "nonfinite": FB.nonfinite(x), "nonpositive": not (x > 0)}
        p["values"] = {"main_A_U": ent(value), "ceiling": ent(value * 3.0 if math.isfinite(value) else 1e6),
                       "main_A_L": ent(value * 0.7 if math.isfinite(value) else 1e4),
                       "B_U": ent(value * 1.2 if math.isfinite(value) else 1e5),
                       "naganuma_U": ent(value * 0.9 if math.isfinite(value) else 1e5)}
    return p


def points_of_run(B, end_tokens):
    """grid4 points (j = 0, 1, ...) of a run at batch B up to past end_tokens."""
    out, j = [], 0
    while True:
        step = -(-T.grid_tokens(4 * j) // B)
        if out and out[-1]["step"] == step:
            j += 1
            continue
        out.append(point(step, B, value_of_tokens(step * B)))
        if step * B > end_tokens:
            return out
        j += 1


def window_rec(mean, T_start, T_end, n_used=10, n_excl=0, status="computed", marks=()):
    return dict(status=status, mean=mean, T_start=T_start, T_end=T_end, n_used=n_used, n_excluded_nonfinite=n_excl,
                marks=list(marks))


class World:
    """The made-up todo5 outputs in memory (docs), written by write(); a test changes the docs between the two."""

    def __init__(self, tmp, batches=BATCHES, sigma=SIGMA):
        self.root = Path(tmp) / "root"
        self.sigma = sigma
        self.batches = tuple(batches)
        self.groups = []
        for B in self.batches:
            S2 = S2_of(B)
            S1 = S2 * SEED1_FACTOR
            self.groups.append(dict(
                line=3, batch=B, run_id_seed1=RID.format(B=B, s=1), run_id_seed2=RID.format(B=B, s=2),
                selected_point=1, lr_ref=LR0 * (B / 262144) ** LR_POW, version=VERSION,
                main=dict(S1=S1, S2=S2, E1=S1 * B, E2=S2 * B, Sbar=math.sqrt(S1 * S2), d=math.log(S1 / S2),
                          marks={"S2_missing": False}, E2_reason=None),
                sub_targets=[dict(k=k, delta=I5.TARGET_DELTAS[k - 1], S1=S1 * (1 - 0.1 * k), S2=S2 * (1 - 0.1 * k))
                             for k in (1, 2, 3)]))
        self.groups_doc = dict(target=dict(L_star=L_STAR), groups=self.groups)
        self.fit3 = dict(status="fitted", S_min=S_MIN, E_min=S_MIN * B_CRIT, B_crit=B_CRIT,
                         interval=[B_CRIT * 0.7, B_CRIT * 1.4], statement={"kind": "interval", "text": "made up"},
                         marks={})
        self.lines_doc = dict(
            sigma=[dict(k=0, main=dict(sigma=sigma, m=12), by_line={}, by_batch={})],
            lines=[dict(line=2, targets=[dict(k=0, fits=dict(main=dict(self.fit3)), marker=None,
                                              ewa_marked_batches=[])]),
                   dict(line=3, targets=[dict(k=0, fits=dict(main=self.fit3), marker=None, ewa_marked_batches=[])])])
        self.ratios_doc = dict(targets=[dict(k=0, ratios=[], sub_ratios=[])])
        self.refit_override = None  # (doc, arrays) to write in place of todo5_figa.seed2_refit's
        small_end = S2_of(65536) * 65536 * 1.3
        main_end = S2_of(262144) * 262144 * 1.3
        self.points_doc = dict(runs=[
            dict(line=3, batch=65536, seed=2, points=points_of_run(65536, small_end)),
            dict(line=3, batch=262144, seed=2, points=points_of_run(262144, main_end))])
        T_b = S2_of(262144) * 262144
        self.windows_doc = dict(common={}, lines=[
            dict(line=l, T_a=T_A, main=dict(status="computed", versions={
                "main_A_U": window_rec(BBAR3, T_A, T_b), "main_A_U_nokappa": window_rec(BBAR3 * 2, T_A, T_b),
                "naganuma_U": window_rec(BBAR3 * 0.8, T_A, T_b)})) for l in (2, 3)])
        self.divergence_doc = dict(runs=[])
        self.P_doc = dict(lines=[dict(line=3, P1=dict(items=[], copies=[]), P2=dict(items=[], copies=[]))])
        self.vals = {}
        for g in self.groups:
            length = int(S2_of(max(self.batches)) * 4) if g["batch"] == max(self.batches) else \
                int(S2_of(min(self.batches)) * 1.6)
            length = max(length, int(S2_of(g["batch"]) * 1.6))
            self.vals[g["run_id_seed2"]] = val_rows_fixed(g["batch"], g["main"]["S2"], length)
        self.summary = dict(all_passed=True, criteria={"6": dict(folder=FIGA_NAME), "7": dict(folder=FIGB_NAME),
                                                       "8": dict(figA=dict(folder=FIGA_NAME),
                                                                 figB_all=dict(folder=FIGB_NAME))})
        self.extra_val_inputs = []

    # --------------------------------------------------------------------- writing

    def line3(self, B):
        return next(g for g in self.groups if g["batch"] == B)

    def set_S2(self, B, S2):
        """S_2 missing (INF: seed 2 did not reach; None for the whole group unreached)."""
        g = self.line3(B)
        if S2 is None:
            g["main"].update(S1=None, S2=None, E1=None, E2=None, Sbar=None, d=None, E2_reason="the group is unreached")
            g["lr_ref"] = None
            g["version"] = None
            g["run_id_seed2"] = None
            for st in g["sub_targets"]:
                st.update(S1=None, S2=None)
        elif math.isinf(S2):
            g["main"].update(S2=INF, E2=None, Sbar=None, d=None, E2_reason="seed 2 did not reach the target")
            for st in g["sub_targets"]:
                st["S2"] = INF
        else:
            g["main"].update(S2=S2, E2=S2 * B)

    def refit(self):
        if self.refit_override is not None:
            return self.refit_override
        grecs = [dict(line=3, batch=g["batch"], main=dict(S2=g["main"]["S2"])) for g in self.groups]
        key = (tuple((g["batch"], g["main"]["S2"]) for g in grecs), self.sigma)
        if key not in REFIT_CACHE:  # the 10,000 fits take a second or two; the result depends on the key alone
            REFIT_CACHE[key] = FA.seed2_refit(grecs, self.sigma)
        doc, arrays = REFIT_CACHE[key]
        return copy.deepcopy(doc), {k: v.copy() for k, v in arrays.items()}

    def write(self):
        t5 = self.root / "todo5"
        fa, fb = t5 / "figA" / FIGA_NAME, t5 / "figB" / FIGB_NAME
        inputs = []
        for g in self.groups:
            rid = g["run_id_seed2"]
            if rid is None:
                continue
            p = self.root / "todo4" / rid / "val.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(r) + "\n" for r in self.vals[rid]))
            inputs.append(dict(path=f"todo4/{rid}/val.jsonl", sha256=C.sha256_file(p)))
        refit_doc, arrays = self.refit()
        self.write_out(fa, {"figA_groups.json": FA.json_str(self.groups_doc),
                            "figA_lines.json": FA.json_str(self.lines_doc),
                            "figA_ratios.json": FA.json_str(self.ratios_doc),
                            "figA_seed2_refit.json": FA.json_str(refit_doc),
                            "figA_seed2_refit.npz": FA.npz_bytes(arrays)},
                       dict(inputs=inputs + self.extra_val_inputs, tool=dict(todo5_figa_sha256="0" * 64),
                            FOR_CD=FA.FOR_CD), dict(exit_code=0, comparison=dict(same=True)))
        self.write_out(fb, {"figB_points.json": FA.json_str(self.points_doc),
                            "figB_windows.json": FA.json_str(self.windows_doc),
                            "figB_divergence.json": FA.json_str(self.divergence_doc),
                            "figB_P.json": FA.json_str(self.P_doc)},
                       dict(inputs=[], tool=dict(todo5_figb_sha256="1" * 64), FOR_CD=FB.FOR_CD_ALL),
                       dict(exit_code=0, comparison=dict(same=True), scope="all"))
        (t5 / "check").mkdir(parents=True, exist_ok=True)
        (t5 / "check" / SUMMARY_NAME).write_text(json.dumps(self.summary))
        return self

    @staticmethod
    def write_out(folder, files, man, run_record):
        out = folder / "out"
        out.mkdir(parents=True, exist_ok=True)
        shas = {name: FA.write_file(out / name, data) for name, data in files.items()}
        FA.write_file(out / "manifest.json", FA.json_str(dict(man, outputs=shas)))
        FA.write_file(folder / "run_record.json", json.dumps(run_record))


def world(tmp_path, **kw):
    return World(tmp_path, **kw).write()


# ----------------------------------------------------------------------------- the runs' summary (part 19's form)

def segments(batches_at):
    """[(from_step, to_step, batch)] -> batches rows."""
    return [dict(from_step=a, to_step=b, batch=B) for a, b, B in batches_at]


def tokens_at(batches, step):
    tok = 0
    for b in batches:
        if step < b["from_step"]:
            break
        tok += (min(step, b["to_step"]) - b["from_step"] + 1) * b["batch"]
    return tok


def run_row(arm, seed, batches, S, *, status="reached", extra_steps=0, every=VAL_EVERY, raw_factor=1.03,
            selected_version=None, decisions=None, stop_versions=VERSIONS):
    """One run of the summary: val rows every `every` steps and at each segment's end (so that no switch falls between
    two val points), the version crossing L* at step S (raw a little later); a reached run ends at the first val point
    below L* (plus extra_steps)."""
    last = batches[-1]["to_step"]
    steps = sorted(set(range(every, last + 1, every)) | {b["to_step"] for b in batches})
    lv, lr = loss_curve(S), loss_curve(S * raw_factor)
    rows = []
    for st in steps:
        rows.append(dict(step=st, tokens=tokens_at(batches, st), kinds=["val"],
                         versions={"raw": {"loss": lr(st)}, VERSION: {"loss": lv(st)}}))
    if decisions is None:
        decisions = []
        for i, b in enumerate(batches[1:], start=1):
            prev = batches[i - 1]
            st = prev["to_step"]
            vals = None if arm == "ramp" else {v: {"token": 50000.0 * (1 + i)} for v in AN.VALUE_NAMES}
            decisions.append(dict(j=i, step=st, tokens=tokens_at(batches, st), values=vals,
                                  batch_before=prev["batch"], batch_after=b["batch"], x=1.0 + i, m=1 + i, marks=[],
                                  estimate_seconds=12.5, steps_since_switch=st - prev["from_step"] + 1))
    if seed > 1 and selected_version is None:
        selected_version = VERSION
    return dict(name=f"l3_{arm}_s{seed}", arm=arm, seed=seed, status=status,
                config=dict(ewa_taus=[0.9, 0.99], ewa_radius=["keep"], warmup_steps=20,
                            stop_versions=list(stop_versions)),
                selected_version=selected_version if seed > 1 else None, val_rows=rows, batches=batches,
                decisions=decisions, train_time_s=1234.5, estimate_seconds_total=56.25)


def arm_batches(arm, S, scale=1.0):
    """Made-up batch sequences: the adaptive arm 65,536 -> 131,072 -> 262,144, the ramp 65,536 -> 131,072."""
    end = int(S * 1.05) + VAL_EVERY * 2
    if arm == "adapt":
        a, b = int(150 * scale), int(400 * scale)
        return segments([(1, a, 65536), (a + 1, b, 131072), (b + 1, end, 262144)])
    a = int(300 * scale)
    return segments([(1, a, 65536), (a + 1, end, 131072)])


def runs_doc(runs, gpu_kind="a100", stopped_at_cap=False):
    return dict(format=AN.RUNS_FORMAT, gpu_kind=gpu_kind, gpu_names=["NVIDIA A100-SXM4-40GB"],
                stopped_at_cap=stopped_at_cap, runs=runs)


def arm_S(arm, seed, base=None):
    """Made-up S of the arms near the world's frontier (r about 1): adaptive about 910 steps, ramp about 1,265 (seed
    factors small)."""
    b = base or {"adapt": 910.0, "ramp": 1265.0}[arm]
    return b * (1.0 + 0.01 * ((seed * 7) % 5 - 2))


def all_runs(n, arms=("adapt", "ramp"), S=None, **kw):
    out = []
    for s in range(1, n + 2):
        for a in arms:
            Sv = (S or {}).get((a, s), arm_S(a, s))
            out.append(run_row(a, s, arm_batches(a, Sv), Sv, **kw))
    return out


# ----------------------------------------------------------------------------- item 1: the inputs

def test_01_a_the_world_reads(tmp_path):
    w = world(tmp_path)
    inp = IN.read_inputs(w.root, with_vals=True)
    assert inp["L_star"] == L_STAR and inp["sigma"] == SIGMA and inp["B_cap"] == max(BATCHES)
    assert [g["batch"] for g in inp["groups"]] == list(BATCHES)
    assert inp["groups"][0]["S2"] == S2_of(65536) and inp["groups"][0]["E2"] == S2_of(65536) * 65536
    assert inp["refit"]["status"] == "fitted" and inp["refit"]["arrays"]["S_min"].shape == (I5.N_RESAMPLE,)
    assert inp["window"]["main_A_U"]["mean"] == BBAR3 and inp["window"]["T_a"] == T_A
    assert len(inp["points"][65536]) > 4 and inp["points"][65536][0]["values"]["main_A_U"]["token"] > 0
    assert sorted(inp["vals"]) == list(BATCHES) and len(inp["val_inputs"]) == len(BATCHES)
    paths = [i["path"] for i in inp["inputs"]]
    assert paths[0] == f"todo5/check/{SUMMARY_NAME}" and all(RID_MARK not in p for p in paths)
    assert f"todo5/figA/{FIGA_NAME}/out/figA_ratios.json" in paths and f"todo5/figB/{FIGB_NAME}/out/figB_P.json" in paths
    assert all(RID_MARK in i["path"] for i in inp["val_inputs"])


def stops(root, text, **kw):
    with pytest.raises(IN.StopAndAsk, match=text):
        IN.read_inputs(root, **kw)


def test_01_b_the_summary(tmp_path):
    w = world(tmp_path)
    check = w.root / "todo5" / "check"
    # an older failed summary is ignored; a later one (passed or not) stops
    (check / "todo5_20261225T000000Z.json").write_text(json.dumps(dict(all_passed=False)))
    IN.read_inputs(w.root)
    later = check / "todo5_20261227T000000Z.json"
    later.write_text(json.dumps(dict(all_passed=False)))
    stops(w.root, "has a summary after")
    later.write_text(json.dumps(dict(w.summary)))
    assert IN.read_inputs(w.root)["summary"]["name"] == later.name  # the later passed summary is chosen
    later.unlink()
    (check / SUMMARY_NAME).write_text(json.dumps(dict(all_passed=False)))
    stops(w.root, "no todo5_\\*.json with all_passed true|has no todo5_")


def test_01_c_later_folders_and_the_two_folder_names(tmp_path):
    w = world(tmp_path)
    late = w.root / "todo5" / "figB" / "20261226T130000Z"
    late.mkdir()
    stops(w.root, "is not older than")
    late.rmdir()
    odd = w.root / "todo5" / "figA" / "notatime"
    odd.mkdir()
    stops(w.root, "the name is not a time")
    odd.rmdir()
    for crit in (("8", "figA"), ("8", "figB_all")):
        w2 = World(tmp_path / crit[1])
        w2.summary["criteria"][crit[0]][crit[1]]["folder"] = "20261226T090000Z"
        w2.write()
        stops(w2.root, "name different Figure")


def test_01_d_analysis_ok_and_manifest_sha(tmp_path):
    w = world(tmp_path)
    rr = w.root / "todo5" / "figB" / FIGB_NAME / "run_record.json"
    rr.write_text(json.dumps(dict(exit_code=0, comparison=dict(same=True), scope="line3")))
    stops(w.root, "analysis_ok")
    rr.write_text(json.dumps(dict(exit_code=0, comparison=dict(same=True), scope="all")))
    IN.read_inputs(w.root)
    # a file changed after the manifest: analysis_ok refuses it
    f = w.root / "todo5" / "figA" / FIGA_NAME / "out" / "figA_lines.json"
    f.write_text(f.read_text() + " ")
    stops(w.root, "analysis_ok")
    # figA_ratios.json not in the manifest's outputs: todo6's own check stops
    w2 = World(tmp_path / "b").write()
    out = w2.root / "todo5" / "figA" / FIGA_NAME / "out"
    man = json.loads((out / "manifest.json").read_text())
    man["outputs"].pop("figA_ratios.json")
    (out / "manifest.json").write_text(json.dumps(man))
    stops(w2.root, "figA_ratios.json's SHA-256 is not")


def test_01_e_dagger_keys_missing_or_of_another_type(tmp_path):
    cases = [
        (lambda w: w.line3(65536)["main"].pop("E2_reason"), "E2_reason"),
        (lambda w: w.line3(65536).update(batch="65536"), "batch"),
        (lambda w: w.lines_doc["sigma"][0]["main"].pop("m"), "sigma/\\[k=0\\]/main"),
        (lambda w: w.fit3.pop("statement"), "statement|FOR_CD"),
        (lambda w: w.fit3.update(marks=[1]), "marks"),
        (lambda w: w.windows_doc["lines"][1]["main"]["versions"]["main_A_U"].pop("n_used"), "main_A_U|FOR_CD"),
        (lambda w: w.windows_doc["lines"][1].update(T_a=1.5), "T_a"),
        (lambda w: w.points_doc["runs"][0]["points"][3].update(step=3.0), "step"),
        (lambda w: w.points_doc["runs"][1]["points"][3]["values"].pop("B_U"), "B_U|FOR_CD"),
        (lambda w: w.divergence_doc.update(runs=[dict(line=3, batch=65536)]), "runs/\\*"),
        (lambda w: w.line3(131072).update(lr_ref="0.1"), "lr_ref"),
    ]
    for i, (change, text) in enumerate(cases):
        w = World(tmp_path / f"c{i}")
        w.refit_override = w.refit()  # todo5's refit of the unchanged groups
        change(w)
        w.write()
        with pytest.raises(IN.StopAndAsk, match=text):
            IN.read_inputs(w.root)


def test_01_f_the_npz_and_refit_keys(tmp_path):
    w = World(tmp_path / "a")
    doc, arrays = w.refit()
    arrays = dict(arrays)
    arrays["l3_main_S_min"] = arrays["l3_main_S_min"][:10]
    w.refit_override = (doc, arrays)
    w.write()
    stops(w.root, "l3_main_S_min")
    w = World(tmp_path / "b")
    doc, arrays = w.refit()
    arrays = dict(arrays, l3_seed=np.array(7101, dtype=np.int64))
    w.refit_override = (doc, arrays)
    w.write()
    stops(w.root, "l3_seed")


def test_01_g_the_val_records(tmp_path):
    w = world(tmp_path)
    p = w.root / "todo4" / RID.format(B=131072, s=2) / "val.jsonl"
    p.write_text(p.read_text() + "\n")
    IN.read_inputs(w.root)  # the gate does not read them
    with pytest.raises(IN.StopAndAsk, match="not in Figure A's manifest inputs") as e:
        IN.read_inputs(w.root, with_vals=True)
    assert RID_MARK not in str(e.value)
    p.unlink()
    with pytest.raises(IN.StopAndAsk, match="is not there") as e:
        IN.read_inputs(w.root, with_vals=True)
    assert RID_MARK not in str(e.value)


def test_01_h_texts_carry_no_value_or_run_id(tmp_path):
    """Every stop of item 1 names keys, files and shapes only: no decimal number, no run_id."""
    w = World(tmp_path)
    w.refit_override = w.refit()
    w.line3(65536)["main"]["S2"] = "x"
    w.write()
    with pytest.raises(IN.StopAndAsk) as e:
        IN.read_inputs(w.root)
    t = str(e.value)
    assert not re.search(r"\d\.\d", t) and RID_MARK not in t


# ----------------------------------------------------------------------------- items 2 and 12: the frontier's random numbers

def refit_inputs(tmp_path, change=None, **kw):
    w = World(tmp_path, **kw)
    if change:
        change(w)
    w.write()
    return w, IN.read_inputs(w.root)


def test_02_a_the_rebuilt_refit_is_todo5s_bit_for_bit_after_reading_back(tmp_path):
    w, inp = refit_inputs(tmp_path)
    noise = RU.frontier_noise(inp["sigma"], len(inp["groups"]))
    S_b, E_b = RU.check_refit(inp, noise)
    # read back from the files (item 12): the npz arrays and the JSON record are todo5's in memory
    doc, arrays = w.refit()
    assert np.array_equal(S_b, arrays["l3_main_S_min"]) and np.array_equal(E_b, arrays["l3_main_E_min"])
    rec = FA.json_str(doc)
    assert json.loads(rec) == json.loads(
        (w.root / "todo5" / "figA" / FIGA_NAME / "out" / "figA_seed2_refit.json").read_text())
    assert S_b.dtype == np.float64 and S_b.shape == (I5.N_RESAMPLE,)
    # the noise is todo5's: numpy.random.default_rng(7103).normal(0, sigma, (10000, G)) once
    ref = np.random.default_rng(7103).normal(0.0, SIGMA, size=(10000, len(BATCHES)))
    assert np.array_equal(noise, ref)


def test_02_b_missing_and_unreached_columns(tmp_path):
    def change(w):
        w.set_S2(131072, INF)  # seed 2 did not reach
        w.set_S2(524288, None)  # the whole group unreached
    w, inp = refit_inputs(tmp_path, change)
    assert RU.s2_columns(inp["groups"]) == [0, 2, 4]
    noise = RU.frontier_noise(inp["sigma"], len(inp["groups"]))
    assert noise.shape == (10000, 5)
    S_b, _ = RU.check_refit(inp, noise)
    assert np.array_equal(S_b, w.refit()[1]["l3_main_S_min"])


def test_02_c_a_changed_npz_element_stops(tmp_path):
    w = World(tmp_path)
    doc, arrays = w.refit()
    arrays = dict(arrays)
    E = arrays["l3_main_E_min"].copy()
    E[1234] = np.nextafter(E[1234], np.inf)
    arrays["l3_main_E_min"] = E
    w.refit_override = (doc, arrays)
    w.write()
    inp = IN.read_inputs(w.root)
    with pytest.raises(IN.StopAndAsk, match="not bit for bit"):
        RU.check_refit(inp, RU.frontier_noise(inp["sigma"], len(inp["groups"])))


def test_02_d_the_rng_record_and_missing_arrays(tmp_path):
    w = World(tmp_path / "a")
    doc, arrays = w.refit()
    doc = copy.deepcopy(doc)
    f = next(l for l in doc["lines"] if l["line"] == 3)["fits"]["main"]
    f["rng"]["columns"] = f["rng"]["columns"][1:]
    w.refit_override = (doc, arrays)
    w.write()
    inp = IN.read_inputs(w.root)
    with pytest.raises(IN.StopAndAsk, match="rng"):
        RU.check_refit(inp, RU.frontier_noise(inp["sigma"], len(inp["groups"])))
    w = World(tmp_path / "b")
    doc, arrays = w.refit()
    arrays = {k: v for k, v in arrays.items() if k != "l3_main_E_min"}
    w.refit_override = (doc, arrays)
    w.write()
    inp = IN.read_inputs(w.root)
    with pytest.raises(IN.StopAndAsk, match="missing for a fitted refit"):
        RU.check_refit(inp, RU.frontier_noise(inp["sigma"], len(inp["groups"])))
