"""exp03 TODO14 (Figure C), spec 16-5: the tool that checks the open records of the runs (verify), opens Figure C's
closed values once every planned run is done and writes the judgement, the tables and the bundle (open, open-fix),
and sends the runs to W&B afterwards (wandb). It runs on Anvil from ~/soap-cbs-figctools, through
experiments/exp03_track3_baseline/todo14_anvil_open.sh only.

    verify    --root R --ledger-dir L --data DATA
    open      --root R --ledger-dir L --closed-dir CD --data DATA          (DRY_RUN=1: the gates only)
    open-fix  --root R --ledger-dir L --closed-dir CD --data DATA --reason TEXT
    wandb     --root R --ledger-dir L [--limit N]
    (every command also takes --now <YYYY-MM-DDTHH:MM:SSZ>, for the tests; the wrapper refuses it)

Exit codes. verify: 0 every check passed, 1 a check failed, 2 refused (the wrapper, the clone, an input that cannot
be read). open and open-fix: 0 written, 1 a check of 4-3 failed after figc_open.json (or figc_open_fix.json) was
written (nothing else is), 2 a gate failed or the command was refused (nothing written, no closed file opened).
wandb: 0 sent, 1 a run failed (recorded in wandb_sent.jsonl), 2 refused.

verify opens only the records todo14.md sec. 10 lets be seen and the plan files (their SHA-256 and ramp's t0); it
prints counts, run_ids and the names of the checks, never a loss, an initial-weights hash or a plan file's SHA-256,
and writes nothing. open reads the closed records only after every gate of 4-1 passed and figc_open.json was written.
The judgement is judge(world), which reads no file; the gate of 4-1's 5 runs it on the reference worlds first. torch is
never imported; wandb only by the command wandb.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import track3_figc_common as F  # noqa: E402
import track3_figc_ledger as L  # noqa: E402
import track3_figc_submit as SUB  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_describe as D  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

TOOL = Path(__file__).resolve()
REPO = F.REPO
EXP = "experiments/exp03_track3_baseline"
WRAPPER_REL = f"{EXP}/todo14_anvil_open.sh"
WRAPPER_ENV = "FIGC_OPEN_WRAPPER_SHA256"

# 2-6: the fixed values; only a revision of spec 16-5 changes them
TODO14_REL = f"{EXP}/todo/todo14.md"
TODO14_SHA256 = "c5dcb1894a405e6a018e365cc068aea47b95ceaf58537bc0c54c739306ffc1e3"
TODO14_COMMIT = "25169e6"
INPUTS_SHA256 = "74be14ecd9f5839371d7256c1cf75292b9c56ada0e230245b70c1a50319012a5"
STAGE_SHA256 = "0513258f5ea13c4a1a5b43e58cddd61f7d56ace8eebb59e42b025177569933e1"
REF_REL = f"{EXP}/todo/todo14_design/16-5_reference_values_2026-12-07.json"
REF_SHA256 = "a8d1110c12f156fa7ac4d79b6bac5876d4a4232dcf4a1db59c6ea4424e0b34b6"
CANON_REL = f"{EXP}/results/todo9_s3_canon_sha256.txt"
CANON_SUMMARY, CANON_JUDGE = "out/summary.json", "out/judge.json"
S3_SUMMARY_FILE, S3_JUDGE_FILE = "s3_out_summary.json", "s3_out_judge.json"

OPEN_SCHEMA, FIX_SCHEMA = "figc-open/1", "figc-open-fix/1"
BUNDLE_SCHEMA, SENT_SCHEMA = "figc-open-bundle/1", "figc-wandb-sent/1"
OPEN_DIR, OPEN_FILE, FIX_FILE = "open", "figc_open.json", "figc_open_fix.json"
CLOSED_FILE = "figc_closed.json"  # the launcher's (spec 16-1 revision 2), adapt and ramp
TABLES_FILE, BUNDLE_FILE, SENT_FILE = "tables.md", "figc_bundle.json", "wandb_sent.jsonl"
FIX_DIR = re.compile(r"fix([1-9][0-9]*)")
ENTITY, WANDB_PROJECT, GROUP = "hasegawa01-allegheny-college", "soap-cbs", L.GROUP
EST = ZoneInfo("America/New_York")

LEVELS, MAIN, ADDED, SHIFT = SUB.LEVELS, SUB.MAIN, SUB.ADDED, SUB.SHIFT
SIGMA_C = 0.0013
K308 = 3.08
# 5-3 (E6): sqrt(chi2_0.99(n - 1) / (n - 1)), n = 2 .. 6, by bisection on the closed forms (reference values, sec. 4)
FACT = {2: 2.575829303548901, 3: 2.145966026289347, 4: 1.9446393607508456, 5: 1.8218605967518222,
        6: 1.7370246094623407}
NAME = {"adapt": "A", "q": "Constant 1/4×", "x1": "Constant 1×", "big": "Constant「大」", "bbar": "Constant b̄",
        "ramp": "単純な増加", "replay": "再生"}
# 5-2: (no, label, X, Y, seeds); "X − Y" is d(s) = L_Y(s) - L_X(s), positive when X's loss is lower (I1)
COMPS = ((1, "A − 1/4×", "adapt", "q", MAIN), (2, "A − 1×", "adapt", "x1", MAIN),
         (3, "A − 「大」", "adapt", "big", MAIN), (4, "A − b̄", "adapt", "bbar", MAIN + ADDED),
         (5, "A − 単純な増加", "adapt", "ramp", MAIN), (6, "単純な増加 − b̄", "ramp", "bbar", MAIN),
         (7, "再生 − b̄", "replay", "bbar", MAIN + ADDED), (8, "A − 再生", "adapt", "replay", MAIN + ADDED),
         (9, "ずらし A − b̄", "adapt", "bbar", SHIFT), (10, "ずらし 再生 − b̄", "replay", "bbar", SHIFT),
         (11, "ずらし A − 再生", "adapt", "replay", SHIFT))
ORDER_PAIRS = ((4, 9), (7, 10), (8, 11))
FIXED_SIDE = {"q": "less", "big": "more"}  # R1-S7: q reads fewer tokens than A, big more
X1_BATCH = 524288
BIG_BATCH = {"big4": 2097152, "big2": 1048576, "none": None}
GRID_B = (131072, 524288, 1048576, 2097152)  # E8
PROBE_TOKENS = 8_388_608  # decision 6-2: the tokens of one probe
REL = 1e-12
COMP_KEYS = ("no", "label", "n", "seeds", "d", "kind", "word", "dbar", "thr", "sd", "flag", "var", "descriptive_word",
             "step", "token", "side", "side_note", "opposite")
LEVEL_KEYS = ("L_A", "L_A_first3", "L_A_minus_3.28", "S_bar", "n_M", "mean_bbar_first3", "M2", "big_batch", "x1_side")
FIG_CONDS = ("adapt", "q", "x1", "big", "bbar", "ramp", "replay")  # 8: the conditions whose evals the bundle keeps
STAGE2_CONDS = ("q", "x1", "big")
CHECKS = ("V0", "V1", "V2", "V3", "V4", "V5")
CLASSES = ("invalid", "counted", "diverged", "running", "partial", "nothing", "waiting", "mismatch")
CLASS_TEXT = dict(invalid="無効", counted="数える", diverged="発散", running="飛ばした（running）",
                  partial="途中", nothing="照らす物なし", waiting="飛ばした（記録なし）", mismatch="分け方の食い違い")
DECIDING = ("figc_not_run.jsonl", "figc_holds.jsonl", "figc_removed.jsonl") + tuple(
    f"figc_big_mu{lv}.json" for lv in LEVELS)
WANDB_CONFIG = ("cond", "level", "mult", "seed", "seed_role", "start_shard", "tokens", "steps", "batch_tokens", "bbar",
                "time", "host", "gpu_model", "gpu_driver", "gpu_memory_total", "software", "code_sha256", "status")
NOW = None  # --now


class Refuse(Exception):
    """Exit 2: refused, or a gate failed; nothing written and no closed file opened."""


class Stop(Exception):
    """Exit 1: a check failed after the record of 4-2 (or 4-6) was written; that record stays."""


class Bad(Exception):
    """A check that failed, with the file it was reading; the text never holds a value read from a file."""

    def __init__(self, what, path=None):
        super().__init__(what)
        self.what, self.path = what, path


def say(text=""):
    print(text, flush=True)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def need(ok, what):
    if not ok:
        raise Bad(what)


def close(x, y):
    """S15: |x - y| <= 1e-12 |y|, and x = 0 when y = 0."""
    if not (_is_num(x) and _is_num(y)):
        return False
    return x == 0 if y == 0 else abs(x - y) <= REL * abs(y)


def utc_now():
    if NOW is not None:
        return NOW
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)


def utc_text(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def est_text(dt):
    return dt.astimezone(EST).strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path):
    try:
        return F.sha256_file(path)
    except OSError:
        raise Refuse(f"{path} cannot be read") from None


def fmt(x):
    """5-7: five decimals for tables.md and the screen; integers as they are; null as the dash of E22."""
    if x is None:
        return "\u2014"
    if isinstance(x, bool):
        return "あり" if x else "なし"
    if isinstance(x, float):
        return f"{x:.5f}"
    return str(x)


# ----------------------------------------------------------------------------- 5: the judgement (no file is read)

def seed_classes(X, Y, lv, seeds, status):
    """5-3 (E19): each seed of a comparison, in order. A diverged: missing (its partners were not run). The side that
    is not A diverged: a diverged pair, 1 added to k of each such side. Both counted: a pair. Otherwise missing.
    (pairs, k by side, [(seed, sides)] diverged, [seed] missing)"""
    pairs, kdiv, div, miss = [], {}, [], []
    for s in seeds:
        sx, sy = status.get(f"{X}|{lv}|{s}"), status.get(f"{Y}|{lv}|{s}")
        if X == "adapt" and sx == "diverged":
            miss.append(s)
            continue
        sides = [c for c, v in ((X, sx), (Y, sy)) if v == "diverged" and c != "adapt"]
        if sides:
            for c in sides:
                kdiv[c] = kdiv.get(c, 0) + 1
            div.append((s, sides))
            continue
        if sx == "complete" and sy == "complete":
            pairs.append(s)
        else:
            miss.append(s)
    return pairs, kdiv, div, miss


def three_words(X, Y, dbar, thr):
    """5-3 (I2): the three words."""
    if dbar >= thr:
        return f"{NAME[X]}のlossは{NAME[Y]}より低い"
    if dbar <= -thr:
        return f"{NAME[X]}のlossは{NAME[Y]}より高い"
    return "区別できない"


def judge(world):
    """5-0 (E14): the judgement of spec 16-5 sec. 5 from a world of the reference JSON's shape (worlds and common):
    T, S_A {level: {seed text: S_A}}, L and status {"cond|level|seed": ...}, sigma_a, partial_sigma_hat and big {level:
    {M2, big_batch}}. Every key of sec. 8's judgement part is always there, null where it does not apply."""
    T, SA, Lv, st = world["T"], world["S_A"], world["L"], world["status"]
    if world["sigma_a"] is not None:
        sA, src = world["sigma_a"], "sigma_a"
    elif world["partial_sigma_hat"] is not None:
        sA, src = max(SIGMA_C, world["partial_sigma_hat"]), "partial"
    else:
        sA, src = SIGMA_C, "none"

    def sig(c):
        return sA if c == "adapt" else SIGMA_C

    out = dict(sigma_A=sA, sigma_source=src, levels={}, comps={}, level_summ={}, order={}, answer=[])
    for lv in LEVELS:
        def done(c, s):
            return st.get(f"{c}|{lv}|{s}") == "complete"

        def bb(s):
            return T[lv] / SA[lv][str(s)]

        M = [s for s in MAIN + ADDED if done("adapt", s)]
        f3 = [s for s in MAIN if done("adapt", s)]
        mean3 = math.fsum(bb(s) for s in f3) / len(f3) if f3 else None
        M2, Bbig = world["big"][lv]["M2"], world["big"][lv]["big_batch"]
        LA = math.fsum(Lv[f"adapt|{lv}|{s}"] for s in M) / len(M) if M else None
        x1_side = None if mean3 is None or mean3 == X1_BATCH else ("more" if X1_BATCH > mean3 else "less")
        out["levels"][lv] = {
            "L_A": LA,
            "L_A_first3": math.fsum(Lv[f"adapt|{lv}|{s}"] for s in f3) / len(f3) if f3 else None,
            "L_A_minus_3.28": None if LA is None else LA - 3.28,
            "S_bar": math.fsum(SA[lv][str(s)] for s in M) / len(M) if M else None,
            "n_M": len(M), "mean_bbar_first3": mean3, "M2": M2, "big_batch": Bbig, "x1_side": x1_side}
        BC = dict(q=131072, x1=X1_BATCH, big=Bbig)
        for no, label, X, Y, seeds in COMPS:
            pairs, kdiv, _, _ = seed_classes(X, Y, lv, seeds, st)
            ds = [Lv[f"{Y}|{lv}|{s}"] - Lv[f"{X}|{lv}|{s}"] for s in pairs]
            n = len(ds)
            sx, sy = sig(X), sig(Y)
            rec = {k: None for k in COMP_KEYS}
            rec.update(no=no, label=label, n=n, seeds=list(pairs), d=ds)
            if n >= 2:
                dbar = math.fsum(ds) / n
                sd = math.sqrt(math.fsum((x - dbar) ** 2 for x in ds) / (n - 1))
                rec.update(dbar=dbar, thr=3.08 * math.sqrt((sx * sx + sy * sy) / n), sd=sd,
                           flag=sd > FACT[n] * math.sqrt(sx * sx + sy * sy), var=(sx * sx + sy * sy) / n)
            if kdiv:
                rec["word"] = "、".join(f"{NAME[c]}が発散（{kdiv[c]}組）" for c in (X, Y) if c in kdiv)
                rec["kind"] = "diverged"
                if n >= 2:
                    rec["descriptive_word"] = three_words(X, Y, rec["dbar"], rec["thr"])
            elif n < 2:
                rec["word"], rec["kind"] = "runの欠けで判定できない", "missing"
            else:
                rec["word"], rec["kind"] = three_words(X, Y, rec["dbar"], rec["thr"]), "word"
            if Y in STAGE2_CONDS:
                B = BC[Y]
                side = FIXED_SIDE.get(Y, x1_side) if B is not None else None
                rec["side"] = side
                if Y in FIXED_SIDE and mean3 is not None and B is not None:
                    on_side = (B < mean3) if Y == "q" else (B > mean3)
                    if not on_side:
                        rec["side_note"] = "平均がB_Cと等しい" if mean3 == B else "平均が事前登録の側と反対"
                if side is not None and n > 0:
                    rec["opposite"] = sum(1 for s in pairs if (bb(s) < B if side == "less" else bb(s) > B))
                if Y == "x1" and side is None and B is not None and mean3 is not None:
                    rec["side_note"] = "側が決まらない"
            if X == "adapt" and rec["kind"] == "word":
                w = rec["word"]
                step = "Aが勝つ" if w.endswith("より低い") else "Aが負ける" if w.endswith("より高い") else "区別できない"
                rec["step"] = step
                if Y in STAGE2_CONDS:
                    side = rec["side"]
                    if side == "more":
                        rec["token"] = "Aが勝つ" if step == "Aが勝つ" else "判定できない"
                    elif side == "less":
                        rec["token"] = "Aが負ける" if step == "Aが負ける" else "判定できない"
                    else:
                        rec["token"] = "判定できない"
                else:
                    rec["token"] = step
            out["comps"][f"{no}|{lv}"] = rec
    for no, *_ in COMPS:
        a, b = out["comps"][f"{no}|{LEVELS[0]}"], out["comps"][f"{no}|{LEVELS[1]}"]
        r = dict(word=None, diff=None, thr=None, both=None)
        if a["kind"] != "word" or b["kind"] != "word":
            r.update(word="（検定なし）", both=[a["word"], b["word"]])
        elif a["word"] == b["word"]:
            r.update(word=a["word"])
        else:
            thr, diff = 3.08 * math.sqrt(a["var"] + b["var"]), abs(a["dbar"] - b["dbar"])
            r.update(word="水準で効果が違った" if diff > thr else "違いは検出されなかった", diff=diff, thr=thr,
                     both=[a["word"], b["word"]])
        out["level_summ"][str(no)] = r
    for main, shift in ORDER_PAIRS:
        for lv in LEVELS:
            a, b = out["comps"][f"{main}|{lv}"], out["comps"][f"{shift}|{lv}"]
            r = dict(word="（検定なし）", diff=None, thr=None)
            if a["kind"] == "word" and b["kind"] == "word":  # tested even when the two words are the same (5-5)
                thr, diff = 3.08 * math.sqrt(a["var"] + b["var"]), abs(a["dbar"] - b["dbar"])
                r.update(word="データの順で効果が違った" if diff > thr else "違いは検出されなかった", diff=diff, thr=thr)
            out["order"][f"{main}|{lv}"] = r
    ans = []
    for lv in LEVELS:  # 5-6 (1), R1-S6: the main data order first, then the shifted one
        ans += [f"Aがseed {s}（水準{lv}）で発散した" for s in MAIN + ADDED if st.get(f"adapt|{lv}|{s}") == "diverged"]
    for lv in LEVELS:
        ans += [f"Aがseed {s}（水準{lv}、別のデータの順）で発散した" for s in SHIFT
                if st.get(f"adapt|{lv}|{s}") == "diverged"]
    two = [f"Constant b̄との比べは、runの欠けで判定できなかった（水準{lv}）" for lv in LEVELS
           if out["comps"][f"4|{lv}"]["kind"] == "missing"]
    for lv in LEVELS:
        r = out["comps"][f"4|{lv}"]
        if r["kind"] == "diverged" and "Constant b̄" in r["word"]:
            k = sum(1 for s in MAIN + ADDED if st.get(f"bbar|{lv}|{s}") == "diverged")
            two.append(f"Constant b̄は{k}組で発散し、この比べは判定しなかった（残りの組の判定は表に記述として並べる）（水準{lv}）")
    if two:
        ans += two
    elif all(out["comps"][f"4|{lv}"]["step"] == "Aが勝つ" for lv in LEVELS):
        ans.append("Aは、同じtoken数で、より少ないstepでL_Aに届いた")
    else:
        ans.append("この比べでは、Aがstepを減らしたことは検出されなかった")
    out["answer"] = ans
    return out


def same(x, y):
    """4-1's 5: numbers within REL of y, words, nulls, truth values and lists of integers with ==."""
    if isinstance(x, bool) or isinstance(y, bool):
        return type(x) is type(y) and x == y
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, str) or isinstance(y, str):
        return x == y
    if isinstance(x, list) or isinstance(y, list):
        return isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and all(map(same, x, y))
    if _is_int(x) and _is_int(y):
        return x == y
    return close(x, y)


def compare(mine, ref, path=""):
    """(fields compared, paths that differ) over every key of either dict; a key one side lacks is null there."""
    n, bad = 0, []
    if isinstance(mine, dict) or isinstance(ref, dict):
        if not (isinstance(mine, dict) and isinstance(ref, dict)):
            return 1, [path or "$"]
        for k in sorted(set(mine) | set(ref)):
            a, b = mine.get(k), ref.get(k)
            if isinstance(a, dict) or isinstance(b, dict):
                m, more = compare(a if a is not None else {}, b if b is not None else {}, f"{path}.{k}")
            else:
                m, more = 1, ([] if same(a, b) else [f"{path}.{k}"])
            n += m
            bad += more
        return n, bad
    return 1, ([] if same(mine, ref) else [path or "$"])


def reference_world(ref, name):
    """A world of the reference JSON in judge's shape: the common values with the world's own."""
    c, w = ref["common"], ref["worlds"][name]
    return dict(T={lv: c["T"][lv] for lv in LEVELS}, S_A=w.get("S_A_override") or c["S_A"], L=w["L"],
                status=w["status"], sigma_a=w["sigma_a"], partial_sigma_hat=w["partial_sigma_hat"], big=w["big"])


def judgement_part(res):
    return {k: res[k] for k in ("sigma_A", "sigma_source", "levels", "comps", "level_summ", "order", "answer")}


def self_check():
    """4-1's 5: the reference JSON's SHA-256, then judge on its seven worlds against its results. (worlds, fields)"""
    path = REPO / REF_REL
    if sha256_file(path) != REF_SHA256:
        raise Refuse(f"{REF_REL}: its SHA-256 is not the one of spec 16-5 2-6")
    try:
        ref = json.loads(path.read_text())
        names = sorted(ref["worlds"])
        if names != sorted(ref["results"]) or len(names) != 7:
            raise Refuse(f"{REF_REL}: the worlds and the results are not the seven of the reference values")
        fields = 0
        for name in names:
            n, bad = compare(judgement_part(judge(reference_world(ref, name))), ref["results"][name])
            fields += n
            if bad:
                raise Refuse(f"self-check: judge differs from the reference values in world {name} at "
                             f"{', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise Refuse(f"self-check: judge cannot be run on the reference worlds ({type(e).__name__})") from None
    return len(names), fields


# ----------------------------------------------------------------------------- 3: verify

def read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        raise Bad("cannot be read", path) from None


def read_json(path):
    try:
        return json.loads(read_bytes(path))
    except ValueError:
        raise Bad("is not JSON", path) from None


def parse_rows(raw, path):
    try:
        rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    except ValueError:
        raise Bad("is not JSON lines", path) from None
    if not all(isinstance(r, dict) for r in rows):
        raise Bad("has a line that is not an object", path)
    return rows


def continuous(rows):
    """C7, C2-5: the steps 0, 1, ... in order, the first read 0, each read the read before plus its B_actual."""
    read = 0
    for i, r in enumerate(rows):
        if r.get("step") != i or not _is_int(r.get("read")) or not _is_int(r.get("B_actual")) or r["read"] != read:
            return False
        read += r["B_actual"]
    return True


def ramp_batches(t0, T):
    """3-3: the simple rule's B_actual of each step, one step at a time (16-4's simple_steps without its sum after
    the last tau): B from 131,072, doubled by S3.simple_next before each step, B_actual = min(B, T - read)."""
    taus = S3.simple_schedule(t0, T)
    B, done, read, out = S3.B_MIN, (0, False), 0, []
    while read < T:
        k, done = S3.simple_next(read, T, done, taus)
        B *= 2 ** k
        a = min(B, T - read)
        out.append(a)
        read += a
    return out


def attempt_classes(st):
    """3-1 (E2): [(key, attempt, class)] for every attempt of every planned run, by the first row of the table that
    fits; a class of State.classify that cannot be had leaves only the rows that do not need it."""
    out = []
    for key in st.keys:
        atts = st.att.get(key, [])
        try:
            cls = st.classify(key)[0]
        except (SUB.Refuse, SUB.Stop):
            cls = None
        for i, a in enumerate(atts):
            led = a["ledger"]
            last = i == len(atts) - 1
            status = led.get("status") if led is not None else None
            if led is not None and SL.is_invalid(led):
                c = "invalid"
            elif cls == "finished" and last and status == "complete":
                c = "counted"
            elif cls == "finished" and last and status == "diverged":
                c = "diverged"
            elif led is not None and status == "running":
                c = "running"
            elif led is not None and status in ("failed", "stopped_cap"):
                c = "partial"
            elif led is None and (a["cancelled"] is not None or a["no_ledger"] is not None):
                c = "nothing"
            elif led is None:
                c = "waiting"
            else:
                c = "mismatch"
            out.append((key, a, c))
    return out


class Verify:
    """Sec. 3: the checks V0 .. V5 of every attempt by its class; nothing is written."""

    def __init__(self, ctx, st):
        self.ctx, self.st = ctx, st
        self.counts = {c: 0 for c in CLASSES}
        self.passed = {v: 0 for v in CHECKS}
        self.failed = {v: 0 for v in CHECKS}
        self.fails = []
        self.not_checked = 0
        self.waiting_runs = 0
        self.by_key = {}
        self._steps, self._sha, self._lr = {}, {}, {}

    @property
    def skipped(self):
        return self.counts["running"] + self.counts["waiting"]

    @property
    def n_failed(self):
        return sum(self.failed.values())

    def summary(self):
        return dict(classes=dict(self.counts), passed=dict(self.passed), failed=dict(self.failed),
                    skipped=self.skipped, waiting_runs=self.waiting_runs, not_checked_partner_missing=self.not_checked,
                    failures=[dict(check=c, run_id=r, what=w) for c, r, w in self.fails])

    def fail(self, check, a, what):
        self.failed[check] += 1
        self.fails.append((check, a["run_id"], what))

    def check(self, name, fn, *args):
        a = args[1]
        try:
            fn(*args)
        except Bad as e:
            self.fail(name, a, f"{e.path}: {e.what}" if e.path is not None else e.what)
        except Exception as e:  # noqa: BLE001 - 3-1: any error is the check's failure, its values never shown
            self.fail(name, a, f"an unexpected form ({type(e).__name__})")
        else:
            self.passed[name] += 1

    # -- files, each read once

    def run_dir(self, a):
        jd = a["ledger"].get("job_dir")
        if not isinstance(jd, str):
            raise Bad("the ledger has no job_dir")
        return Path(jd) / L.RUN_DIR

    def steps_file(self, a):
        return self.run_dir(a) / "sweep" / S3.STEPS_FILE

    def steps_rows(self, a):
        p = self.steps_file(a)
        if p not in self._steps:
            raw = read_bytes(p)
            self._sha[p] = hashlib.sha256(raw).hexdigest()
            self._steps[p] = parse_rows(raw, p)
        return self._steps[p]

    def file_sha(self, path):
        p = Path(path)
        if p not in self._sha:
            self._sha[p] = hashlib.sha256(read_bytes(p)).hexdigest()
        return self._sha[p]

    def nonfinite(self, a, c):
        if c != "diverged":
            return None
        nf = a["ledger"].get("nonfinite_step")
        need(_is_int(nf) and nf >= 0, "the ledger's nonfinite_step is not a step")
        return nf

    # -- the run

    def run(self):
        items = attempt_classes(self.st)
        for key, a, c in items:
            self.counts[c] += 1
            if c in ("counted", "diverged"):
                self.by_key[key] = (a, c)
        for key in self.st.keys:
            try:
                if self.st.classify(key)[0] == "waiting":
                    self.waiting_runs += 1
            except (SUB.Refuse, SUB.Stop):
                self.waiting_runs += 1
        for key, a, c in items:
            if c == "mismatch":
                self.fail("V0", a, "the attempt fits no row of 3-1's table")
            else:
                self.passed["V0"] += 1
        self.v1(items)
        for key, a, c in items:
            if c not in ("counted", "diverged"):
                continue
            if not (key[0] in STAGE2_CONDS and c == "diverged"):  # their steps_done is null (3-3)
                self.check("V2", self.v2, key, a, c)
            if key[0] in ("bbar", "replay"):
                self.check("V3", self.v3, key, a, c)
            if key[0] in ("adapt", "ramp"):
                self.check("V4", self.v4, key, a, c)
            if key[0] != "adapt":
                self.check("V5", self.v5, key, a, c)
        return self

    def v1(self, items):
        """3-2 (E3): one initial-weights hash per seed, another for each other seed."""
        seen = []
        for key, a, c in items:
            if c not in ("counted", "diverged", "partial"):
                continue
            h = a["ledger"].get("init_weights_sha256")
            if h is None:
                if c != "partial":
                    self.fail("V1", a, "init_weights_sha256 is null although the production started")
                continue
            if not isinstance(h, str):
                self.fail("V1", a, "init_weights_sha256 is not a text")
                continue
            seen.append((key[2], h, a))
        by_seed, by_hash = {}, {}
        for seed, h, _ in seen:
            by_seed.setdefault(seed, set()).add(h)
            by_hash.setdefault(h, set()).add(seed)
        for seed, h, a in seen:
            if len(by_seed[seed]) > 1:
                self.fail("V1", a, f"the attempts of seed {seed} have more than one initial-weights hash")
            elif len(by_hash[h]) > 1:
                self.fail("V1", a, f"seed {seed} has the initial-weights hash of another seed")
            else:
                self.passed["V1"] += 1

    def v2(self, key, a, c):
        cond, lv, seed, k = key
        led, job = a["ledger"], a["data"]
        run, sub = job["run"], job["submission"]
        T = self.ctx.T[lv]
        nf = self.nonfinite(a, c)
        if k:
            info = self.st.ks[lv][seed]
            launch = read_json(self.run_dir(a) / L.LAUNCH_RECORD)
            need(isinstance(launch, dict) and launch.get("start_shard") == info["k"] and k == info["k"],
                 "figc_launch.json's start_shard is not k of the shifted set")
            need(sub.get("n_T") == info["n_T"], "submission.n_T is not n_T(0) of the shards")
        if cond in STAGE2_CONDS:
            sd = led.get("steps_done")
            need(_is_int(sd) and sd == run.get("steps"), "steps_done is not the job file's run.steps")
            need(_is_int(led.get("batch_tokens")) and led["batch_tokens"] == run.get("batch_tokens"),
                 "batch_tokens is not the job file's run.batch_tokens")
            need(led.get("tokens_read") == sd * led["batch_tokens"], "tokens_read is not steps_done x batch_tokens")
            return
        rows = self.steps_rows(a)
        if nf is not None:
            need(all(_is_int(r.get("step")) for r in rows), "s3_steps.jsonl has a row without a step")
            rows = [r for r in rows if r["step"] < nf]
        need(continuous(rows), "s3_steps.jsonl: the steps or the reads do not follow on")
        col = [r["B_actual"] for r in rows]
        if cond == "adapt":
            if nf is None:
                need(rows and rows[-1]["read"] + rows[-1]["B_actual"] == T, "s3_steps.jsonl does not end at T")
                need(len(rows) == led.get("steps_done"), "the rows of s3_steps.jsonl are not steps_done")
            return
        if cond == "bbar":
            S_A = run.get("steps")
            v = F.bbar_values(T, S_A)
            need(all(sub.get(f) == v[f] for f in ("b_lo", "b_hi", "n_hi")),
                 "submission's b_lo, b_hi or n_hi is not F.bbar_values(T, S_A)")
            want = F.bbar_batches(F.bbar(T, S_A))
            if nf is None:
                need(len(rows) == S_A, "the rows are not S_A")
        elif cond == "replay":
            A = self.by_key.get(("adapt", lv, seed, k))
            need(A is not None and A[1] == "counted", "the A of the same level, seed and shift is not a counted run")
            want = [r.get("B_actual") for r in self.steps_rows(A[0])]
        else:  # ramp
            plan = read_json(run.get("plan_path"))
            t0 = plan.get(run.get("plan_key")) if isinstance(plan, dict) else None
            need(isinstance(t0, str), "the plan file has no t0 text under run.plan_key")
            want = ramp_batches(t0, T)
            if nf is None:
                sd = led.get("steps_done")
                need(sd == len(rows) and sd == sub.get("c_star"), "steps_done is not submission.c_star")
                need(sd - run.get("steps") == led.get("steps_minus_target"),
                     "steps_done - run.steps is not steps_minus_target")
        if nf is None:
            need(col == want, "the B_actual column is not the one planned")
            need(sum(col) == T, "the tokens are not T")
        else:
            need(col == want[:len(col)], "the B_actual column before nonfinite_step is not the one planned")

    def lr_want(self, T, S, mult):
        """The rows of F.lr_betas for k = 0 .. S - 1, once for each (T, S_A, mult)."""
        key = (T, S, mult)
        if key not in self._lr:
            b = F.bbar(T, S)
            cfs = [S3.ROW_1X.aux_cooldown_frac] * 3 + [S3.ROW_1X.matrix_cooldown_frac]
            self._lr[key] = [(F.bbar_read(b, k),) + F.lr_betas(k, T, S, mult, cfs) for k in range(S)]
        return self._lr[key]

    def lr_rows(self, a, c):
        """figc_lr.jsonl's rows (a diverged attempt's before its nonfinite_step only) and nonfinite_step."""
        nf = self.nonfinite(a, c)
        p = self.run_dir(a) / "figc_lr.jsonl"
        rows = parse_rows(read_bytes(p), p)
        if nf is not None:
            need(all(_is_int(r.get("step")) for r in rows), "figc_lr.jsonl has a row without a step")
            rows = [r for r in rows if r["step"] < nf]
        return rows, nf

    def v3(self, key, a, c):
        """3-4 (M3, C7): figc_lr.jsonl against F.lr_betas, and replay's rows against bbar's."""
        cond, lv, seed, k = key
        launch = read_json(self.run_dir(a) / L.LAUNCH_RECORD)
        r = launch.get("run") if isinstance(launch, dict) else None
        need(isinstance(r, dict), "figc_launch.json has no run")
        T, S, mult = r.get("tokens"), r.get("steps"), r.get("mult")
        rows, nf = self.lr_rows(a, c)
        end = S if nf is None else nf
        need(_is_int(S) and _is_int(end) and end <= S, "nonfinite_step is after S_A")
        need([x.get("step") for x in rows] == list(range(end)), "figc_lr.jsonl: the steps are not 0 .. S_A - 1")
        want = self.lr_want(T, S, mult)
        for x in rows:
            rb, lrs, betas = want[x["step"]]
            need(_is_int(x.get("read_bbar")) and x["read_bbar"] == rb, "figc_lr.jsonl: read_bbar")
            got = x.get("lr")
            need(isinstance(got, dict) and all(close(got.get(g), lrs[g]) for g in F.AUX_GROUPS + ("matrix",)),
                 "figc_lr.jsonl: an LR is not F.lr_betas")
            gb = x.get("betas")
            need(isinstance(gb, list) and len(gb) == 2 and all(map(close, gb, betas)),
                 "figc_lr.jsonl: the betas are not F.lr_betas")
        if cond != "replay":
            return
        bb = self.by_key.get(("bbar", lv, seed, k))
        if bb is None:  # M2-2: not checked, counted apart; it does not stop the gate
            self.not_checked += 1
            return
        brows, _ = self.lr_rows(*bb)
        by_step = {x.get("step"): x for x in brows}
        for x in rows:
            y = by_step.get(x["step"])
            if y is None:
                continue
            need(x["read_bbar"] == y.get("read_bbar") and isinstance(y.get("lr"), dict) and
                 all(close(x["lr"][g], y["lr"].get(g)) for g in F.AUX_GROUPS + ("matrix",)) and
                 isinstance(y.get("betas"), list) and len(y["betas"]) == 2 and all(map(close, x["betas"], y["betas"])),
                 "figc_lr.jsonl differs from the bbar run's of the same level, seed and shift")

    def v4(self, key, a, c):
        """3-5: the plan's SHA-256 in figc_closed.json (read, never shown) and the plan file's now."""
        cond, lv = key[0], key[1]
        d = read_json(self.run_dir(a) / CLOSED_FILE)
        need(isinstance(d, dict) and d.get("schema") == F.CLOSED_SCHEMA, "figc_closed.json is not a figc-closed file")
        plan = self.ctx.inputs["levels"][lv]["plan_path"] if cond == "adapt" else a["data"]["run"].get("plan_path")
        need(isinstance(plan, str), "the plan file is not named")
        need(isinstance(d.get("plan_sha256"), str) and d["plan_sha256"] == self.file_sha(plan),
             "figc_closed.json's plan SHA-256 is not the plan file's now")

    def v5(self, key, a, c):
        """3-6 (M2): the partner's job file and the counted A it was made from."""
        cond, lv, seed, k = key
        job = a["data"]
        sub, run = job["submission"], job["run"]
        A = self.by_key.get(("adapt", lv, seed, k))
        need(A is not None and A[1] == "counted", "the A of the same level, seed and shift is not a counted run")
        aa = A[0]
        need(sub.get("a_run_id") == aa["run_id"], "submission.a_run_id is not the counted A's run_id")
        need(sub.get("a_s3_steps_sha256") == self.file_sha(self.steps_file(aa)),
             "submission.a_s3_steps_sha256 is not the SHA-256 of the A's s3_steps.jsonl now")
        sd = aa["ledger"].get("steps_done")
        need(_is_int(sd) and sub.get("S_A") == sd and run.get("steps") == sd,
             "submission.S_A or run.steps is not the A's steps_done")
        if cond == "big":
            p = self.ctx.dir / f"figc_big_mu{lv}.json"
            d = read_json(p)
            need(sub.get("big_file_sha256") == self.file_sha(p), "submission.big_file_sha256 is not the big file's")
            need(isinstance(d, dict) and sub.get("big_result") == d.get("result"),
                 "submission.big_result is not the big file's result")


def print_verify(v):
    c = v.counts
    say("verify: attempts " + ", ".join(f"{k} {c[k]}" for k in CLASSES))
    say(f"verify: skipped {v.skipped} (running {c['running']}, no record {c['waiting']}); runs waiting "
        f"{v.waiting_runs}; not checked because the partner is missing {v.not_checked}")
    for name in CHECKS:
        say(f"verify {name}: pass {v.passed[name]} fail {v.failed[name]}")
    for check, rid, what in v.fails:
        say(f"verify FAIL {check} {rid}: {what}")
    say("verify: PASS" if v.n_failed == 0 else f"verify: FAIL ({v.n_failed})")


# ----------------------------------------------------------------------------- the clone and the inputs

def git(*args):
    try:
        res = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *args], capture_output=True, text=True)
    except OSError:
        raise Refuse("git cannot be run") from None
    return res


def git_state():
    """(HEAD, clean, HEAD in origin/main) of the tool's clone."""
    res = git("rev-parse", "HEAD")
    head = res.stdout.strip()
    if res.returncode != 0 or not SUB.COMMIT.fullmatch(head):
        raise Refuse("the HEAD of the tool's clone cannot be read")
    st = git("status", "--porcelain")
    if st.returncode != 0:
        raise Refuse("git status of the tool's clone fails")
    anc = git("merge-base", "--is-ancestor", head, "origin/main")
    return head, st.stdout == "", anc.returncode == 0


def tool_gate(cmd):
    """2-3 and 4-1's 1: called through the wrapper of this clone, a clean clone, HEAD in origin/main; DRY_RUN with open
    only. The commit."""
    dry = os.environ.get("DRY_RUN", "")
    if dry and cmd != "open":
        raise Refuse(f"DRY_RUN goes with open only, not with {cmd}")
    if dry not in ("", "1"):
        raise Refuse("DRY_RUN must be 1 or unset")
    if os.environ.get(WRAPPER_ENV) != sha256_file(REPO / WRAPPER_REL):
        raise Refuse(f"this tool runs only from {WRAPPER_REL} of its own clone ({WRAPPER_ENV} is not its SHA-256)")
    head, clean, in_origin = git_state()
    if not clean:
        raise Refuse("the tool's clone is not clean")
    if not in_origin:
        raise Refuse(f"HEAD {head} of the tool's clone is not in origin/main")
    return head


def load(a):
    """Ctx and State of spec 16-4 (the records of R, the job files, the ledgers, squeue)."""
    try:
        ctx = SUB.Ctx(a)
        return ctx, SUB.State(ctx)
    except (SUB.Refuse, SUB.Stop) as e:
        raise Refuse(f"the records cannot be read: {e}") from None


def canon_rows():
    """2-6: the SHA-256 of the canonical record's rows out/summary.json and out/judge.json (never shown)."""
    rows = {}
    try:
        text = (REPO / CANON_REL).read_text()
    except OSError:
        raise Refuse(f"{CANON_REL} cannot be read") from None
    for line in text.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line.strip())
        if m:
            rows[m[2]] = m[1]
    if CANON_SUMMARY not in rows or CANON_JUDGE not in rows:
        raise Refuse(f"{CANON_REL} has no row of {CANON_SUMMARY} or {CANON_JUDGE}")
    return rows


def deciding_shas(ctx):
    """S2-5: the SHA-256 of the records that decide the classes (those that exist)."""
    return {n: sha256_file(ctx.dir / n) for n in DECIDING if (ctx.dir / n).exists()}


def stage3_values(ctx):
    """4-1's 4b (M2-6): sigma_A and its source, and T6's fields of the summary; a wrong shape refuses. Nothing is
    shown. The judge file is parsed only when sigma_a is null (S4)."""
    try:
        s = json.loads((ctx.dir / S3_SUMMARY_FILE).read_text())
    except (OSError, ValueError):
        raise Refuse(f"{S3_SUMMARY_FILE} cannot be read as JSON") from None
    if not isinstance(s, dict) or "sigma_a" not in s:
        raise Refuse(f"{S3_SUMMARY_FILE} has no sigma_a")
    partial = None
    if s["sigma_a"] is not None:
        if not _is_num(s["sigma_a"]):
            raise Refuse(f"{S3_SUMMARY_FILE}'s sigma_a is neither a number nor null")
        sigma = (s["sigma_a"], "sigma_a")
    else:
        try:
            j = json.loads((ctx.dir / S3_JUDGE_FILE).read_text())
        except (OSError, ValueError):
            raise Refuse(f"{S3_JUDGE_FILE} cannot be read as JSON") from None
        sg = j.get("sigma") if isinstance(j, dict) else None
        if not isinstance(sg, dict) or "partial" not in sg:
            raise Refuse(f"{S3_JUDGE_FILE} has no sigma.partial")
        p = sg["partial"]
        if p is None:
            sigma = (SIGMA_C, "none")
        elif isinstance(p, dict) and _is_num(p.get("sigma_hat")):
            partial = p["sigma_hat"]
            sigma = (max(SIGMA_C, partial), "partial")
        else:
            raise Refuse(f"{S3_JUDGE_FILE}'s sigma.partial is neither null nor an object with a number sigma_hat")
    fixed, configs = s.get("fixed"), s.get("configs")
    if not isinstance(fixed, dict) or not isinstance(configs, dict):
        raise Refuse(f"{S3_SUMMARY_FILE} has no fixed or configs")
    t6 = {}
    for lv in LEVELS:
        rows = []
        for u, r in fixed.items():
            m = re.fullmatch(rf"fixed_mu{lv}_B([0-9]+)", u)
            if not m:
                continue
            if not isinstance(r, dict) or "state" not in r or not (r.get("ln_kstar") is None or _is_num(r["ln_kstar"])):
                raise Refuse(f"{S3_SUMMARY_FILE}: fixed.{u} is not of the expected form")
            rows.append((int(m[1]), u, r))
        c = configs.get(f"adapt_up_mu{lv}")
        if not isinstance(c, dict) or "state" not in c or any(
                not (c.get(f) is None or _is_num(c[f])) for f in ("ln_steps_star", "ln_T_star")) or \
                "ln_steps_star" not in c or "ln_T_star" not in c:
            raise Refuse(f"{S3_SUMMARY_FILE}: configs.adapt_up_mu{lv} is not of the expected form")
        t6[lv] = dict(fixed=[dict(unit=u, batch=b, state=r["state"], ln_kstar=r["ln_kstar"])
                             for b, u, r in sorted(rows, key=lambda x: x[0])],
                      config=dict(unit=f"adapt_up_mu{lv}", state=c["state"], ln_steps_star=c["ln_steps_star"],
                                  ln_T_star=c["ln_T_star"]))
    return dict(sigma_A=sigma[0], sigma_source=sigma[1], partial_sigma_hat=partial,
                sigma_a=s["sigma_a"]), t6


SACCT_FIELDS = "JobID,ElapsedRaw,NodeList,Start,End"


def sacct_rows(job_ids):
    """4-1's 7 (C5): ElapsedRaw, NodeList, Start and End of every attempt's job; refused if any cannot be read."""
    if not job_ids:
        return {}
    try:
        res = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(job_ids), "-o", SACCT_FIELDS],
                             capture_output=True, text=True)
    except OSError:
        raise Refuse("sacct cannot be run") from None
    if res.returncode != 0:
        raise Refuse(f"sacct exited {res.returncode}")
    out = {}
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        w = line.split("|")
        if len(w) != 5 or not SUB.JOB_ID.fullmatch(w[0]) or not re.fullmatch(r"[0-9]+", w[1]):
            raise Refuse(f"sacct gave a line of another form: {line!r}")
        out[w[0]] = dict(elapsed_raw=int(w[1]), node=w[2], start=w[3], end=w[4])
    missing = [j for j in job_ids if j not in out]
    if missing:
        raise Refuse(f"sacct gave no line for the jobs {', '.join(missing)}")
    return out


# ----------------------------------------------------------------------------- 4-1: the gates

class Gates:
    """4-1's 2 .. 7 after the tool's own (1): what open, open-fix and DRY_RUN need from them."""

    def __init__(self, a, head, open_dir_ok):
        self.a, self.head = a, head
        self.ctx, self.st = load(a)
        self.results = []
        self.open_dir_ok = open_dir_ok

    def run(self, dry):
        steps = (("2 all planned runs done, no Figure C job in squeue", self.g2), ("3 verify", self.g3),
                 ("4 the fixed values", self.g4), ("4b sigma_A and stage 3's values", self.g4b),
                 ("5 self-check", self.g5), ("6 R/open/", self.g6), ("7 sacct", self.g7))
        for name, fn in steps:
            try:
                fn()
            except Refuse as e:
                if not dry:
                    raise
                self.results.append((name, str(e)))
            else:
                self.results.append((name, None))
        return self

    def g2(self):
        waiting = []
        for key in self.st.keys:
            try:
                cls = self.st.classify(key)[0]
            except (SUB.Refuse, SUB.Stop) as e:
                raise Refuse(f"the class of {SUB.unit_of(key)} cannot be had: {e}") from None
            if cls == "waiting":
                waiting.append(SUB.unit_of(key))
        if waiting:
            raise Refuse(f"{len(waiting)} planned runs are waiting (ALL PLANNED RUNS ARE DONE is not true)")
        names = sorted(q["name"] for q in self.st.queue.values() if q["name"].startswith(L.JOB_PREFIX))
        if names:
            raise Refuse(f"Figure C jobs are in squeue: {', '.join(names)}")

    def g3(self):
        self.v = Verify(self.ctx, self.st).run()
        if self.v.n_failed or self.v.skipped:
            raise Refuse(f"verify: {self.v.n_failed} checks failed, {self.v.skipped} attempts skipped")

    def g4(self):
        ctx = self.ctx
        if sha256_file(REPO / TODO14_REL) != TODO14_SHA256:
            raise Refuse(f"{TODO14_REL} of this clone is not the pre-registration of spec 16-5 2-6")
        if ctx.inputs_sha != INPUTS_SHA256:
            raise Refuse("figc_inputs.json is not the one of spec 16-5 2-6")
        if ctx.stage_sha != STAGE_SHA256:
            raise Refuse("figc_stage.json is not the one of spec 16-5 2-6")
        canon = canon_rows()
        for name, row in ((S3_SUMMARY_FILE, CANON_SUMMARY), (S3_JUDGE_FILE, CANON_JUDGE)):
            p = ctx.dir / name
            if not p.exists():
                raise Refuse(f"R/inputs/{name} is not there")
            if sha256_file(p) != canon[row]:
                raise Refuse(f"R/inputs/{name} is not the canonical record's {row}")
        if ctx.stage["stage"] != "0":
            raise Refuse(f"figc_stage.json's stage is {ctx.stage['stage']!r}, not \"0\" (I8)")
        self.inputs = {"figc_inputs.json": ctx.inputs_sha, "figc_stage.json": ctx.stage_sha,
                       S3_SUMMARY_FILE: sha256_file(ctx.dir / S3_SUMMARY_FILE),
                       S3_JUDGE_FILE: sha256_file(ctx.dir / S3_JUDGE_FILE), "reference_json": REF_SHA256}
        self.deciding = deciding_shas(ctx)
        for lv in LEVELS:
            if lv not in self.st.big:
                raise Refuse(f"figc_big_mu{lv}.json is not there: the big batch of level {lv} is not decided")

    def g4b(self):
        self.sigma, self.t6 = stage3_values(self.ctx)

    def g5(self):
        self.ref_worlds, self.ref_fields = self_check()

    def g6(self):
        if not self.open_dir_ok and (self.ctx.root / OPEN_DIR).exists():
            raise Refuse("R/open/ exists")

    def g7(self):
        ids = sorted({a["job_id"] for atts in self.st.att.values() for a in atts}, key=int)
        self.sacct = sacct_rows(ids)
        self.sacct_utc = utc_text(utc_now())

    @property
    def failed(self):
        return [r for r in self.results if r[1] is not None]


def run_classes(st):
    """4-3: {key: (class, reason)}: counted, diverged or missing (infra_twice, or figc_not_run.jsonl's reason)."""
    out = {}
    for key in st.keys:
        cls, _ = st.classify(key)
        if cls == "finished":
            led = st.att[key][-1]["ledger"]
            out[key] = ("counted", None) if led.get("status") == "complete" else ("diverged", None)
        elif cls == "failed_final":
            out[key] = ("missing", "infra_twice")
        elif cls == "not_run":
            out[key] = ("missing", st.not_run[key]["reason"])
        else:
            raise Refuse(f"{SUB.unit_of(key)} is {cls}")
    return out


def wandb_runs(st, classes, items):
    """10 (S2-1, S2-2, E21): the counted and diverged runs' last attempts and the partial attempts whose production
    started; no invalid attempt."""
    out = []
    for key, a, c in items:
        led = a["ledger"]
        if c in ("counted", "diverged") or (c == "partial" and led.get("phase") == "production"):
            out.append(dict(run_id=a["run_id"], unit=SUB.unit_of(key), **{"class": c}, job_dir=led.get("job_dir"),
                            ledger=str(st.ctx.ledger_dir / f"{a['run_id']}.json")))
    return out


def run_lists(st, classes):
    counted = [st.att[k][-1]["run_id"] for k in st.keys if classes[k][0] == "counted"]
    diverged = [st.att[k][-1]["run_id"] for k in st.keys if classes[k][0] == "diverged"]
    missing = [dict(key=SUB.unit_of(k), reason=classes[k][1]) for k in st.keys if classes[k][0] == "missing"]
    return dict(counted=counted, diverged=diverged, missing=missing)


def snapshot(g):
    """4-7 (S2-5): what must not change after the values were opened."""
    classes = run_classes(g.st)
    items = attempt_classes(g.st)
    return dict(runs=run_lists(g.st, classes), inputs=g.inputs, deciding=g.deciding,
                wandb_runs=wandb_runs(g.st, classes, items)), classes, items


# ----------------------------------------------------------------------------- 4-4: writing

def write_new(path, text, mode):
    """S2-4 (E16): a temporary file .<name>.<pid>.tmp of the same folder ("x"), synced, then linked to its name (which
    must not exist) and removed: a half-written file never carries the real name."""
    path = Path(path)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), mode)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def open_text(obj):
    """figc_open.json and figc_open_fix.json hold no loss and no plan SHA-256 (F.dumps_guarded refuses them)."""
    return F.dumps_guarded(obj, indent=1, ensure_ascii=False) + "\n"


def finite_or_none(x):
    return x if _is_num(x) and math.isfinite(x) else None


# ----------------------------------------------------------------------------- 4-3: the closed records

def eval_rows(path):
    rows = parse_rows(read_bytes(path), path)
    return [r for r in rows if r.get("kind") == "eval"]


def read_closed(g, classes):
    """4-3: the closed records of the counted and diverged runs, each checked (1 .. 4); Stop at the first that fails.
    {key: dict(record, evals)}"""
    out = {}
    for key in g.st.keys:
        c = classes[key][0]
        if c not in ("counted", "diverged"):
            continue
        a = g.st.att[key][-1]
        led, rid = a["ledger"], a["run_id"]
        try:
            rec = read_json(Path(g.a.closed_dir) / f"{rid}.json")
            need(isinstance(rec, dict) and rec.get("schema") == L.CLOSED_RECORD_SCHEMA and rec.get("run_id") == rid,
                 "1: the schema or the run_id")
            files = rec.get("files")
            need(isinstance(files, list) and all(isinstance(f, dict) and isinstance(f.get("path"), str) and
                                                 isinstance(f.get("sha256"), str) for f in files), "the files")
            for f in files:
                need(hashlib.sha256(read_bytes(f["path"])).hexdigest() == f["sha256"],
                     "2: a file's SHA-256 is not the one recorded")
            metrics = str(Path(led["job_dir"]) / L.RUN_DIR / "sweep" / "metrics.jsonl")
            need(metrics in {f["path"] for f in files}, "3: metrics.jsonl is not among the files")
            ev = eval_rows(metrics)
            want = read_json(Path(led["job_dir"]) / L.RUN_DIR / L.EVALS_RECORD)
            need(isinstance(want, dict) and [r.get("step") for r in ev] == want.get("eval_steps"),
                 "3: the eval steps are not figc_evals.json's")
            fv = rec.get("final_val_loss")
            if c == "counted":
                need(_is_num(fv) and math.isfinite(fv), "4: final_val_loss is not finite")
                need(ev and ev[-1].get("val_loss") == fv, "4: final_val_loss is not the last eval row's")
                need(ev[-1].get("step") == led.get("steps_done"), "4: the last eval row's step is not steps_done")
        except Bad as e:
            raise Stop(f"{rid}: closed record check {e.what}" + (f" ({e.path})" if e.path is not None else "")) \
                from None
        except Exception as e:  # noqa: BLE001
            raise Stop(f"{rid}: closed record check failed ({type(e).__name__})") from None
        out[key] = dict(final=fv, evals=ev)
    return out


# ----------------------------------------------------------------------------- 5-0: the world from the records

def build_world(ctx, st, classes, closed, sigma):
    T = dict(ctx.T)
    S_A, Lv, status = {lv: {} for lv in LEVELS}, {}, {}
    for key in st.keys:
        cond, lv, seed, _ = key
        name = f"{cond}|{lv}|{seed}"
        c, reason = classes[key]
        if c == "counted":
            status[name] = "complete"
            Lv[name] = closed[key]["final"]
            if cond == "adapt":
                S_A[lv][str(seed)] = st.att[key][-1]["ledger"]["steps_done"]
        elif c == "diverged":
            status[name] = "diverged"
        else:
            status[name] = f"missing:{reason}"
    big = {lv: dict(M2=st.big[lv][0]["M2"], big_batch=BIG_BATCH[st.big[lv][0]["result"]]) for lv in LEVELS}
    return dict(T=T, S_A=S_A, L=Lv, status=status, sigma_a=sigma["sigma_a"],
                partial_sigma_hat=sigma["partial_sigma_hat"], big=big)


# ----------------------------------------------------------------------------- 7: the tables

def recovered(led):
    return led is not None and led.get("finish_recovered") is not None


def run_info(g, classes, closed, key):
    """The bundle's runs entry of a planned run (8), without the time fields."""
    cond, lv, seed, k = key
    c, reason = classes[key]
    atts = g.st.att.get(key, [])
    a = atts[-1] if atts else None
    led = a["ledger"] if a else None
    run = a["data"]["run"] if a else None
    sub = a["data"]["submission"] if a else {}
    info = dict(cond=cond, real_cond=run["cond"] if run else None, level=lv, seed=seed, shift=k, **{"class": c},
                reason=reason, run_id=a["run_id"] if a else None, job_id=a["job_id"] if a else None,
                status=led.get("status") if led else None, steps=led.get("steps_done") if led else None,
                tokens=led.get("tokens_read") if led else None,
                batch_tokens=run.get("batch_tokens") if run else None,
                bbar=dict(b_lo=sub.get("b_lo"), b_hi=sub.get("b_hi"), n_hi=sub.get("n_hi"))
                if cond == "bbar" and a else None,
                final_val_loss=finite_or_none(closed[key]["final"]) if key in closed else None,
                nonfinite_step=led.get("nonfinite_step") if led else None, recovered=recovered(led),
                n_probes=None, steps_minus_target=None, evals=None)
    if cond == "adapt" and led:
        co = led.get("copy_open")
        s3s = co.get("s3_summary") if isinstance(co, dict) else None
        info["n_probes"] = s3s.get("n_probes") if isinstance(s3s, dict) else None
    if cond == "ramp" and led:
        info["steps_minus_target"] = led.get("steps_minus_target")
    if c == "counted" and k == 0 and cond in FIG_CONDS:
        info["evals"] = [[r.get("step"), r.get("tokens"), r.get("val_loss")] for r in closed[key]["evals"]]
    return info


def comp_notes(world, no, lv):
    """T1's note of the diverged and missing seeds of a comparison."""
    _, label, X, Y, seeds = COMPS[no - 1]
    _, _, div, miss = seed_classes(X, Y, lv, seeds, world["status"])
    parts = [f"s{s} {'・'.join(NAME[c] for c in sides)}が発散" for s, sides in div]
    for s in miss:
        why = [f"{NAME[c]}：{world['status'].get(f'{c}|{lv}|{s}', 'missing:-')}" for c in (X, Y)
               if world["status"].get(f"{c}|{lv}|{s}") != "complete"]
        parts.append(f"s{s} 欠け（{'、'.join(why)}）")
    return "；".join(parts) if parts else None


SIDE_TEXT = {"more": "多い", "less": "少ない"}


def table_t1(res, world, rec_seeds):
    rows = []
    for no, label, X, Y, _ in COMPS:
        for lv in LEVELS:
            r = res["comps"][f"{no}|{lv}"]
            with_a = X == "adapt"
            word_kind = r["kind"] == "word"
            rows.append(dict(
                no=no, label=label, level=lv, n=r["n"], dbar=r["dbar"], thr=r["thr"], word=r["word"],
                step=(r["step"] if word_kind else r["word"]) if with_a else None,
                token=(r["token"] if word_kind else r["word"]) if with_a else None,
                side=r["side"] if Y in STAGE2_CONDS else None, side_note=r["side_note"],
                opposite=r["opposite"], sd=r["sd"], flag=r["flag"], notes=comp_notes(world, no, lv),
                descriptive_word=r["descriptive_word"], recovered_seeds=rec_seeds[(no, lv)]))
    summ = [dict(no=no, label=label, **res["level_summ"][str(no)]) for no, label, *_ in COMPS]
    order = [dict(main=m, shift=s, level=lv, **res["order"][f"{m}|{lv}"]) for m, s in ORDER_PAIRS for lv in LEVELS]
    return dict(answer=res["answer"], comps=rows, level_summ=summ, order=order)


def table_t2(res, world, g):
    rows = []
    for lv in LEVELS:
        for s in MAIN + ADDED:
            name = f"adapt|{lv}|{s}"
            S = world["S_A"][lv].get(str(s))
            rows.append(dict(level=lv, seed=s, state=world["status"].get(name), S_A=S,
                             bbar=world["T"][lv] / S if S else None, L_A=world["L"].get(name)))
    levels = []
    for lv in LEVELS:
        x = res["levels"][lv]
        big = g.st.big[lv][0]
        levels.append(dict(level=lv, L_A=x["L_A"], L_A_first3=x["L_A_first3"], L_A_minus_328=x["L_A_minus_3.28"],
                           S_bar=x["S_bar"], n_M=x["n_M"], mean_bbar_first3=x["mean_bbar_first3"],
                           x1_side=x["x1_side"], big_result=big["result"], M2=big["M2"]))
    return dict(seeds=rows, levels=levels, sigma_A=res["sigma_A"], sigma_source=res["sigma_source"])


def ref_steps(lv, mult, B):
    try:
        return HP.hparams(F.setting_s2(lv, mult), B).ref_steps
    except SystemExit:
        raise Refuse(f"track3_muonh_hparams has no row of {F.setting_s2(lv, mult)} at {B}") from None


def table_t3(g, classes, infos, world):
    rows = []
    for key in g.st.keys:
        cond, lv, seed, k = key
        i = infos[SUB.unit_of(key)]
        c, reason = classes[key]
        if cond in STAGE2_CONDS:
            batch = i["batch_tokens"]
        elif cond == "bbar":
            batch = i["bbar"]
        else:
            batch = "並び"
        row = dict(cond=cond, real_cond=i["real_cond"], level=lv, seed=seed, shift=k,
                   **{"class": c if c != "missing" else f"missing（{reason}）"}, run_id=i["run_id"],
                   steps=i["steps"], tokens=i["tokens"], batch=batch, final_val_loss=i["final_val_loss"],
                   recovered="あり（spec 16-3 改め3）" if i["recovered"] else None, n_probes=None, probe_tokens=None,
                   steps_minus_target=None, ratio=None, note=None)
        if cond == "adapt":
            row["n_probes"] = i["n_probes"]
            row["probe_tokens"] = i["n_probes"] * PROBE_TOKENS if _is_int(i["n_probes"]) else None
        if cond == "ramp":
            row["steps_minus_target"] = i["steps_minus_target"]
        S_A = world["S_A"][lv].get(str(seed))
        if cond in STAGE2_CONDS and S_A is not None:
            B = {"q": 131072, "x1": X1_BATCH, "big": world["big"][lv]["big_batch"]}[cond]
            if B is not None:
                ref = ref_steps(lv, g.ctx.inputs["levels"][lv]["mult"], B)
                row["ratio"] = S_A / ref
                if 10 * S_A > 13 * ref:  # E24: integers decide the note
                    row["note"] = "調整した長さより30%以上長い"
                elif 13 * S_A < 10 * ref:
                    row["note"] = "30%以上短い"
        if cond == "bbar" and S_A is not None and any(world["T"][lv] == B * S_A for B in GRID_B):
            row["note"] = "gridのbatchと同じ"
        rows.append(row)
    return rows


def table_t4(g, world):
    rows = []
    for lv in LEVELS:
        for s in SHIFT:
            info = g.st.ks[lv][s]
            rows.append(dict(level=lv, seed=s, k=info["k"], n_T0=info["n_T"], overlap=max(0, info["n_T"] - info["k"]),
                             S_A=world["S_A"][lv].get(str(s)),
                             **{f"L_{c}": world["L"].get(f"{c}|{lv}|{s}") for c in ("adapt", "bbar", "replay")},
                             **{f"state_{c}": world["status"].get(f"{c}|{lv}|{s}") for c in ("adapt", "bbar", "replay")}))
    return rows


def parse_time(text):
    try:
        return datetime.datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def table_t5(g, classes, closed):
    """T5 (decision 6-3, S17, E22): the time of the counted runs; the others keep their class only."""
    k8 = D.eight_consts()
    rows = []
    jobs = {}
    for key in g.st.keys:
        for a in g.st.att.get(key, []):
            s = g.sacct.get(a["job_id"])
            if s:
                jobs[a["job_id"]] = s
    for key in g.st.keys:
        cond, lv, seed, k = key
        c, reason = classes[key]
        row = dict(cond=cond, level=lv, seed=seed, shift=k, **{"class": c if c != "missing" else f"missing（{reason}）"},
                   time_1gpu_s=None, probe_part_s=None, time_8gpu_lo_s=None, time_8gpu_hi_s=None, outcome=None,
                   clock_s=None, probe_seconds_sum=None, production_seconds=None, eval_and_start_s=None,
                   gpu_seconds=None, node=None, overlapping_jobs=None)
        if c != "counted":
            rows.append(row)
            continue
        a = g.st.att[key][-1]
        led = a["ledger"]
        rd = Path(led["job_dir"]) / L.RUN_DIR
        sd = led["steps_done"]
        if cond in F.STAGE3_CONDS:
            srows = parse_rows(read_bytes(rd / "sweep" / S3.STEPS_FILE), rd / "sweep" / S3.STEPS_FILE)
            co = led.get("copy_open")
            s3s = co.get("s3_summary") if isinstance(co, dict) else None
            x = dict(T=g.ctx.T[lv], train_steps=sd, rows=srows, problems=[], marks=[], files={},
                     n_probes_ledger=s3s.get("n_probes") if isinstance(s3s, dict) else None, dn=None)
            role = "adapt_up" if cond == "adapt" else "simple"
            t81 = D.run_time(role, x)
            t8 = D.run_time8(role, x, t81, k8)
            row.update(time_1gpu_s=t81["T_run_s"], probe_part_s=t81["probe_s"], time_8gpu_lo_s=t8["lo_s"],
                       time_8gpu_hi_s=t8["hi_s"], outcome=t81["outcome"] if t81["reason"] is None else
                       f"{t81['outcome']}：{t81['reason']}", clock_s=srows[-1].get("clock_s") if srows else None)
            if cond == "adapt":
                ev = rd / "sweep" / S3.EVENTS_FILE
                er = parse_rows(read_bytes(ev), ev) if ev.exists() else []
                row["probe_seconds_sum"] = math.fsum(e["seconds"] for e in er if e.get("kind") == "probe_step" and
                                                     _is_num(e.get("seconds")))
        else:
            B = led["batch_tokens"]
            t1 = D.t_of(B)[0]
            lo, hi = D.t8_of(B, k8)
            row.update(time_1gpu_s=sd * t1, probe_part_s=0.0, time_8gpu_lo_s=sd * lo, time_8gpu_hi_s=sd * hi,
                       outcome=D.OUT, clock_s=closed[key]["evals"][-1].get("train_time_s") if closed[key]["evals"]
                       else None)
        ps = led.get("production_seconds")
        row["production_seconds"] = ps
        if _is_num(ps) and _is_num(row["clock_s"]):
            row["eval_and_start_s"] = ps - row["clock_s"] - 0  # the production saves nothing: no save seconds
        s = g.sacct[a["job_id"]]
        row.update(gpu_seconds=s["elapsed_raw"] * 1, node=s["node"])
        st0, en0 = parse_time(s["start"]), parse_time(s["end"])
        over = []
        if st0 and en0:
            for j, o in jobs.items():
                if j == a["job_id"] or o["node"] != s["node"]:
                    continue
                st1, en1 = parse_time(o["start"]), parse_time(o["end"])
                if st1 and en1 and st1 < en0 and st0 < en1:
                    over.append(j)
        row["overlapping_jobs"] = sorted(over, key=int)
        rows.append(row)
    return rows


def table_t6(t6, inputs):
    rows = []
    for lv in LEVELS:
        x = t6[lv]
        ex = lambda v: None if v is None else math.exp(v)  # noqa: E731 - the values are copied, exp only
        q = next((f for f in x["fixed"] if f["batch"] == 131072), None)
        steps, kq = ex(x["config"]["ln_steps_star"]), ex(q["ln_kstar"]) if q else None
        rows.append(dict(level=lv, fixed=[dict(unit=f["unit"], batch=f["batch"], state=f["state"],
                                               K_star=ex(f["ln_kstar"])) for f in x["fixed"]],
                         adapt_up=dict(unit=x["config"]["unit"], state=x["config"]["state"], steps_star=steps,
                                       T_star=ex(x["config"]["ln_T_star"])),
                         naganuma=None if steps is None or kq is None else steps / kq))
    return dict(rows=rows, source=S3_SUMMARY_FILE, sha256=inputs[S3_SUMMARY_FILE])


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(fmt(v) if not isinstance(v, str) else v for v in r) + " |" for r in rows]
    return out


def tables_md(t, meta):
    out = ["# Figure C（TODO14）の判定と表", "",
           f"- 開いた記録：`{meta['open_file']}` SHA-256 `{meta['open_sha256']}`、道具 `{meta['tool_commit']}`。",
           "- 判定はこの表で行う（図は判定に使わない）。", ""]
    t1 = t["T1"]
    out += ["## T1 判定の表", ""] + [f"- {s}" for s in t1["answer"]] + [""]
    head = ["比べ", "水準", "組の数n'", "d̄", "閾値", "語", "stepの観点", "tokenの観点", "側", "側の注", "反対の側の組の数",
            "d(s)の標本の標準偏差", "揺れの印", "発散と欠けの注", "記述の語", "記録を書き直したrunを含む組のseed"]
    out += md_table(head, [[f"{r['no']} {r['label']}", r["level"], r["n"], r["dbar"], r["thr"], r["word"], r["step"],
                            r["token"], SIDE_TEXT.get(r["side"], "側なし") if r["no"] <= 3 else None, r["side_note"],
                            r["opposite"], r["sd"], r["flag"], r["notes"], r["descriptive_word"],
                            "・".join(map(str, r["recovered_seeds"])) or None] for r in t1["comps"]])
    out += ["", "### 2水準のまとめ", ""]
    out += md_table(["比べ", "語", "差", "閾値", "両方の語"],
                    [[f"{r['no']} {r['label']}", r["word"], r["diff"], r["thr"],
                      "／".join(r["both"]) if r["both"] else None] for r in t1["level_summ"]])
    out += ["", "### データの順の差", ""]
    out += md_table(["比べ（主／ずらし）", "水準", "語", "差", "閾値"],
                    [[f"{r['main']}／{r['shift']}", r["level"], r["word"], r["diff"], r["thr"]] for r in t1["order"]])
    t2 = t["T2"]
    out += ["", "## T2 seedと水準の表", ""]
    out += md_table(["水準", "seed", "状態", "S_A", "b̄", "L_A(s)"],
                    [[r["level"], r["seed"], r["state"], r["S_A"], r["bbar"], r["L_A"]] for r in t2["seeds"]])
    out += [""]
    out += md_table(["水準", "L_A", "最初の3 seedのL_A", "L_A − 3.28", "S̄_A", "|M|", "最初の3 seedのb̄の平均", "1×の側",
                     "「大」のresult", "M2"],
                    [[r["level"], r["L_A"], r["L_A_first3"], r["L_A_minus_328"], r["S_bar"], r["n_M"],
                      r["mean_bbar_first3"], SIDE_TEXT.get(r["x1_side"]), r["big_result"], r["M2"]]
                     for r in t2["levels"]])
    out += ["", f"- σ_A {fmt(t2['sigma_A'])}（出どころ `{t2['sigma_source']}`）、σ_C {fmt(SIGMA_C)}。"]
    out += ["", "## T3 runごとの表", ""]
    out += md_table(["条件", "水準", "seed", "ずらし", "分け方", "run_id", "step数", "読んだtoken数", "batch", "最終loss",
                     "記録の書き直し", "n_probes", "probeのtoken", "steps_minus_target", "S_A÷ref_steps", "注"],
                    [[r["cond"] if r["real_cond"] in (None, r["cond"]) else f"{r['cond']}（{r['real_cond']}）",
                      r["level"], r["seed"], r["shift"], r["class"], r["run_id"], r["steps"], r["tokens"],
                      (f"b_lo {r['batch']['b_lo']}・b_hi {r['batch']['b_hi']}・n_hi {r['batch']['n_hi']}"
                       if isinstance(r["batch"], dict) else r["batch"]), r["final_val_loss"], r["recovered"],
                      r["n_probes"], r["probe_tokens"], r["steps_minus_target"], r["ratio"], r["note"]]
                     for r in t["T3"]])
    out += ["", "## T4 ずらしの組の表", ""]
    out += md_table(["水準", "seed", "k", "n_T(0)", "重なるshard", "AのS_A", "Aの最終loss", "b̄の最終loss",
                     "再生の最終loss"],
                    [[r["level"], r["seed"], r["k"], r["n_T0"], r["overlap"], r["S_A"],
                      r["L_adapt"] if r["L_adapt"] is not None else r["state_adapt"],
                      r["L_bbar"] if r["L_bbar"] is not None else r["state_bbar"],
                      r["L_replay"] if r["L_replay"] is not None else r["state_replay"]] for r in t["T4"]])
    out += ["", "## T5 時間の表（判定に使わない。決定6-3）", ""]
    out += md_table(["条件", "水準", "seed", "ずらし", "分け方", "1枚の時間（秒）", "うちprobe（秒）", "8枚の時間の下（秒）",
                     "8枚の時間の上（秒）", "計算", "時計（秒）", "probeの秒の和", "本番の経過（秒）", "評価と起動（秒）",
                     "占有GPU秒", "node", "重なったFigure Cのjob"],
                    [[r["cond"], r["level"], r["seed"], r["shift"], r["class"], r["time_1gpu_s"], r["probe_part_s"],
                      r["time_8gpu_lo_s"], r["time_8gpu_hi_s"], r["outcome"], r["clock_s"], r["probe_seconds_sum"],
                      r["production_seconds"], r["eval_and_start_s"], r["gpu_seconds"], r["node"],
                      "・".join(r["overlapping_jobs"]) if r["overlapping_jobs"] else None] for r in t["T5"]])
    t6 = t["T6"]
    out += ["", "## T6 段階3の値（1本、seedなし）", "",
            f"- 出どころ：`{t6['source']}`（SHA-256 `{t6['sha256']}`）。値は写すだけ（expだけ）。", ""]
    for r in t6["rows"]:
        out += md_table(["水準", "鍵", "state", "値"],
                        [[r["level"], f["unit"], f["state"], f["K_star"]] for f in r["fixed"]] +
                        [[r["level"], f"{r['adapt_up']['unit']}（steps*）", r["adapt_up"]["state"],
                          r["adapt_up"]["steps_star"]],
                         [r["level"], f"{r['adapt_up']['unit']}（T*）", r["adapt_up"]["state"], r["adapt_up"]["T_star"]],
                         [r["level"], "長沼らの指標 steps*÷K*(1/4×)", None, r["naganuma"]]])
        out += [""]
    out += ["## 注", "",
            "- 判定は表で行う。図は判定に使わない。",
            "- ledgerの`wandb_status: \"deferred\"`は「jobはW&Bに送っていない。送った記録は`wandb_sent.jsonl`」の意味"
            "（spec 16-5 10節）。",
            f"- σ_Aの出どころ：`{t2['sigma_source']}`（`sigma_a`：段階3の`out/summary.json`の`sigma_a`、`partial`："
            "`out/judge.json`の`sigma.partial.sigma_hat`と0.0013の大きいほう、`none`：0.0013）。",
            "- 「記録の書き直し」：spec 16-3 改め3の`run-finish --recover`でledgerと閉じた記録を書き直したrun"
            "（todo14.md 改定2）。学習のやり直しではない。", ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------- 8, 9: the bundle

def figure_inputs(res, world, infos):
    per = {}
    for lv in LEVELS:
        for cond in FIG_CONDS:
            used, out = [], []
            for s in MAIN + ADDED:
                unit = SUB.unit_of((cond, lv, s, 0))
                if unit not in infos:
                    continue
                i = infos[unit]
                (used if i["class"] == "counted" else out).append(
                    unit if i["class"] == "counted" else dict(unit=unit, **{"class": i["class"]}, reason=i["reason"]))
            per[f"{lv}|{cond}"] = dict(units=used, left_out=out)
    comps = {}
    for no in (4, 7, 8, 9, 10, 11):
        _, label, X, Y, seeds = COMPS[no - 1]
        for lv in LEVELS:
            r = res["comps"][f"{no}|{lv}"]
            _, kdiv, div, miss = seed_classes(X, Y, lv, seeds, world["status"])
            comps[f"{no}|{lv}"] = dict(no=no, label=label, seeds=r["seeds"], d=r["d"], n=r["n"], dbar=r["dbar"],
                                      thr=r["thr"], n_diverged=len(div), n_missing=len(miss))
    return dict(levels={lv: dict(S_bar=res["levels"][lv]["S_bar"], L_A=res["levels"][lv]["L_A"], T=world["T"][lv],
                                 big_batch=world["big"][lv]["big_batch"]) for lv in LEVELS},
                conditions=per, appendix_f8=comps)


def compute(g, classes, items, closed, head, meta):
    """5 .. 8 in memory: the world, the judgement, the tables, the bundle. (tables.md text, bundle object)"""
    world = build_world(g.ctx, g.st, classes, closed, g.sigma)
    res = judge(world)
    infos = {SUB.unit_of(k): run_info(g, classes, closed, k) for k in g.st.keys}
    rec_seeds = {}
    for no, _, X, Y, _ in COMPS:
        for lv in LEVELS:
            seeds = res["comps"][f"{no}|{lv}"]["seeds"]
            rec_seeds[(no, lv)] = [s for s in seeds if any(
                infos.get(SUB.unit_of((c, lv, s, g.st.ks[lv][s]["k"] if s in SHIFT else 0)), {}).get("recovered")
                for c in (X, Y))]
    t = dict(T1=table_t1(res, world, rec_seeds), T2=table_t2(res, world, g), T3=table_t3(g, classes, infos, world),
             T4=table_t4(g, world), T5=table_t5(g, classes, closed), T6=table_t6(g.t6, g.inputs))
    times = {(r["cond"], r["level"], r["seed"], r["shift"]): r for r in t["T5"]}
    for key in g.st.keys:
        tr = times[key]
        infos[SUB.unit_of(key)]["time"] = {k: v for k, v in tr.items() if k not in ("cond", "level", "seed", "shift")}
    text = tables_md(t, meta)
    bundle = dict(schema=BUNDLE_SCHEMA, **judgement_part(res),
                  meta=dict(meta, sigma_C=SIGMA_C, T=world["T"], tables_sha256=hashlib.sha256(
                      text.encode("utf-8")).hexdigest()),
                  wandb_runs=wandb_runs(g.st, classes, items), runs=infos, tables=t,
                  figure_inputs=figure_inputs(res, world, infos))
    return text, bundle, res


def bundle_text(bundle):
    return json.dumps(bundle, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def show_result(res):
    for s in res["answer"]:
        say(f"answer: {s}")
    for no, label, *_ in COMPS:
        for lv in LEVELS:
            say(f"comparison {no} {label} level {lv}: {res['comps'][f'{no}|{lv}']['word']}")


# ----------------------------------------------------------------------------- 4: open

def dry_report(g):
    say("DRY_RUN gate 1 the tool's clone and wrapper: pass")
    for name, why in g.results:
        say(f"DRY_RUN gate {name}: {'pass' if why is None else 'FAIL: ' + why}")
    try:
        classes = run_classes(g.st)
    except Refuse:
        classes = None
    if classes is not None:
        n = {c: sum(1 for v in classes.values() if v[0] == c) for c in ("counted", "diverged", "missing")}
        say(f"DRY_RUN: runs to read: counted {n['counted']}, diverged {n['diverged']}, missing {n['missing']}")
        files, size = 0, 0
        for key, (c, _) in classes.items():
            if c not in ("counted", "diverged"):
                continue
            jd = Path(g.st.att[key][-1]["ledger"]["job_dir"])
            for base, dirs, names in os.walk(jd):  # the walk of L.closed_files, lstat only (C2-1)
                dirs.sort()
                for nm in sorted(names):
                    p = Path(base) / nm
                    if p.is_symlink() or not p.is_file() or L.is_open(p.relative_to(jd)):
                        continue
                    files += 1
                    size += os.lstat(p).st_size
        say(f"DRY_RUN: closed files {files}, {size} bytes in all")
    else:
        say("DRY_RUN: runs to read: cannot be counted before every planned run is done")
    say("DRY_RUN: nothing was written and no closed file was opened")
    return 2 if g.failed else 0


def open_record(g, head, snap, now):
    rec = dict(schema=OPEN_SCHEMA, opened_utc=utc_text(now), opened_est=est_text(now), user=getpass.getuser(),
               host=socket.gethostname(), tool_commit=head, tool_sha256=sha256_file(TOOL),
               wrapper_sha256=sha256_file(REPO / WRAPPER_REL), todo14_sha256=TODO14_SHA256,
               todo14_commit=TODO14_COMMIT, inputs=snap["inputs"], deciding=snap["deciding"],
               self_check=dict(passed=True, worlds=g.ref_worlds, fields=g.ref_fields), verify=g.v.summary(),
               runs=snap["runs"], wandb_runs=snap["wandb_runs"], sacct_utc=g.sacct_utc)
    return rec


def unchanged(old, snap):
    """4-7: the record's run lists, inputs, deciding records and W&B list against today's."""
    bad = [k for k in ("runs", "inputs", "deciding", "wandb_runs") if old.get(k) != snap[k]]
    if bad:
        raise Refuse(f"changed since the values were opened: {', '.join(bad)} (4-7)")


def write_results(folder, g, classes, items, head, meta, resume):
    closed = read_closed(g, classes)
    text, bundle, res = compute(g, classes, items, closed, head, meta)
    tpath = folder / TABLES_FILE
    if resume and tpath.exists():
        os.rename(tpath, folder / f"{TABLES_FILE}.{utc_text(utc_now()).replace(':', '')}")
    write_new(tpath, text, 0o644)
    write_new(folder / BUNDLE_FILE, bundle_text(bundle), 0o644)
    show_result(res)
    say(f"wrote {tpath} and {folder / BUNDLE_FILE} sha256 {sha256_file(folder / BUNDLE_FILE)}")


def cmd_open(a):
    dry = os.environ.get("DRY_RUN", "") == "1"
    head = tool_gate("open")
    root = Path(os.path.abspath(a.root))
    od = root / OPEN_DIR
    resume, old = False, None
    if not dry and od.exists():
        if (od / BUNDLE_FILE).exists():
            raise Refuse("R/open/figc_bundle.json exists: the values were opened and written (open-fix for a fix)")
        if not (od / OPEN_FILE).exists():
            raise Refuse("R/open/ exists without figc_open.json: look at what it holds")
        try:
            old = json.loads((od / OPEN_FILE).read_text())
        except (OSError, ValueError):
            raise Refuse("R/open/figc_open.json cannot be read") from None
        if old.get("tool_commit") != head:
            raise Refuse(f"R/open/figc_open.json was written by {old.get('tool_commit')}, not {head}: a fixed tool "
                         "goes through open-fix")
        resume = True
    g = Gates(a, head, open_dir_ok=resume).run(dry)
    if dry:
        return dry_report(g)
    snap, classes, items = snapshot(g)
    now = utc_now()
    if resume:
        unchanged(old, snap)
        say(f"open: continuing the open of {old.get('opened_est')} (4-5)")
    else:
        os.mkdir(od)
        write_new(od / OPEN_FILE, open_text(open_record(g, head, snap, now)), 0o600)
        say(f"Figure Cの値を開いた：{est_text(now)}、{getpass.getuser()}、todo14.md `c5dcb189…`（`{TODO14_COMMIT}`）、"
            f"道具 {head}")
    meta = dict(open_file=str(od / OPEN_FILE), open_sha256=sha256_file(od / OPEN_FILE), fix=None, tool_commit=head,
                tool_sha256=sha256_file(TOOL), inputs=snap["inputs"], deciding=snap["deciding"])
    write_results(od, g, classes, items, head, meta, resume)
    return 0


def notebook_reason(n):
    """C2-10: the one line figc-open-fix <n>: <reason> among HEAD's notebook/ files."""
    res = git("ls-tree", "-r", "--name-only", "HEAD", "notebook/")
    if res.returncode != 0:
        raise Refuse("the notebook files of HEAD cannot be listed")
    found = []
    for name in res.stdout.splitlines():
        body = git("show", f"HEAD:{name}")
        if body.returncode != 0:
            raise Refuse(f"HEAD:{name} cannot be read")
        for line in body.stdout.splitlines():
            m = re.match(r"\s*(?:[-*]\s+)?`?figc-open-fix ([0-9]+): (.*?)`?\s*$", line)
            if m:
                found.append((int(m[1]), m[2]))
    mine = [r for k, r in found if k == n]
    if len(mine) != 1:
        raise Refuse(f"HEAD's notebook/ has {len(mine)} lines figc-open-fix {n}: <reason>, not one")
    return mine[0]


def fix_numbers(od):
    return sorted(int(m[1]) for p in od.iterdir() if p.is_dir() and (m := FIX_DIR.fullmatch(p.name)))


def cmd_open_fix(a):
    head = tool_gate("open-fix")
    root = Path(os.path.abspath(a.root))
    od = root / OPEN_DIR
    if not (od / OPEN_FILE).exists():
        raise Refuse("R/open/figc_open.json is not there: open-fix follows an open")
    try:
        old = json.loads((od / OPEN_FILE).read_text())
    except (OSError, ValueError):
        raise Refuse("R/open/figc_open.json cannot be read") from None
    g = Gates(a, head, open_dir_ok=True).run(False)
    snap, classes, items = snapshot(g)
    unchanged(old, snap)
    nums = fix_numbers(od)
    n = (nums[-1] + 1) if nums else 1
    reason = notebook_reason(n)
    if reason != a.reason:
        raise Refuse(f"--reason is not the text of the notebook's line figc-open-fix {n}")
    if n == 1:
        prev = old.get("tool_commit")
    else:
        try:
            prev = json.loads((od / f"fix{n - 1}" / FIX_FILE).read_text()).get("tool_commit")
        except (OSError, ValueError):
            raise Refuse(f"R/open/fix{n - 1}/{FIX_FILE} cannot be read") from None
    diff = git("diff", "--name-only", f"{prev}..{head}")
    if diff.returncode != 0:
        raise Refuse(f"git diff --name-only {prev}..{head} fails")
    folder = od / f"fix{n}"
    os.mkdir(folder)
    now = utc_now()
    rec = dict(schema=FIX_SCHEMA, n=n, fixed_utc=utc_text(now), fixed_est=est_text(now), user=getpass.getuser(),
               host=socket.gethostname(), open_sha256=sha256_file(od / OPEN_FILE), previous_commit=prev,
               tool_commit=head, changed_files=diff.stdout.split(), reason=a.reason, tool_sha256=sha256_file(TOOL),
               wrapper_sha256=sha256_file(REPO / WRAPPER_REL), inputs=snap["inputs"], deciding=snap["deciding"],
               self_check=dict(passed=True, worlds=g.ref_worlds, fields=g.ref_fields), verify=g.v.summary(),
               sacct_utc=g.sacct_utc)
    write_new(folder / FIX_FILE, open_text(rec), 0o600)
    say(f"figc-open-fix {n}: {est_text(now)}、{getpass.getuser()}、道具 {prev}..{head}")
    meta = dict(open_file=str(od / OPEN_FILE), open_sha256=rec["open_sha256"], fix=dict(
        n=n, file=str(folder / FIX_FILE), sha256=sha256_file(folder / FIX_FILE)), tool_commit=head,
        tool_sha256=rec["tool_sha256"], inputs=snap["inputs"], deciding=snap["deciding"])
    write_results(folder, g, classes, items, head, meta, False)
    return 0


def cmd_verify(a):
    tool_gate("verify")
    ctx, st = load(a)
    v = Verify(ctx, st).run()
    print_verify(v)
    return 0 if v.n_failed == 0 else 1


# ----------------------------------------------------------------------------- 10: W&B

def bundle_in_use(root):
    """4-6 (M2-3): the bundle of the highest fix<m>/, else R/open's; None if that file is not there."""
    od = Path(root) / OPEN_DIR
    if not od.is_dir():
        return None
    nums = fix_numbers(od)
    p = od / f"fix{nums[-1]}" / BUNDLE_FILE if nums else od / BUNDLE_FILE
    return p if p.exists() else None


def history_rows(entry, led):
    """10: the copy's rows by step: s3_steps.jsonl (step, B_actual, read) with the eval rows (val_loss, tokens,
    train_time_s) for stage 3, the eval rows alone for stage 2."""
    rd = Path(led["job_dir"]) / L.RUN_DIR / "sweep"
    must = entry["class"] != "partial"  # a partial attempt may have stopped before its files
    by = {}
    if led["cond"] in F.STAGE3_CONDS:
        p = rd / S3.STEPS_FILE
        if must or p.exists():
            for r in parse_rows(read_bytes(p), p):
                by.setdefault(r["step"], {}).update(step=r["step"], B_actual=r["B_actual"], read=r["read"])
    p = rd / "metrics.jsonl"
    if must or p.exists():
        for r in eval_rows(p):
            by.setdefault(r["step"], {}).update(step=r["step"], val_loss=r["val_loss"], tokens=r["tokens"],
                                                train_time_s=r["train_time_s"])
    return [by[k] for k in sorted(by)]


def config_of(led):
    """10: the ledger's open fields of WANDB_CONFIG only (no loss, no initial-weights hash, no plan SHA-256)."""
    cfg = {k: led.get(k) for k in WANDB_CONFIG}
    bad = F.loss_keys(cfg) + F.closed_keys(cfg)
    if bad:
        raise Refuse(f"the W&B config would hold a closed field: {bad}")
    return cfg


def cmd_wandb(a):
    tool_gate("wandb")
    for name in ("WANDB_MODE", "WANDB_DISABLED"):
        if name in os.environ:
            raise Refuse(f"{name} is set; unset it (the runs must be sent online)")
    project = os.environ.get("PROJECT")
    if not project:
        raise Refuse("PROJECT is not set; wandb's dir is $PROJECT/wandb")
    path = bundle_in_use(a.root)
    if path is None:
        raise Refuse("the bundle in use is not there (R/open/figc_bundle.json, or the last fix<m>/'s)")
    try:
        bundle = json.loads(path.read_text())
    except (OSError, ValueError):
        raise Refuse(f"{path} cannot be read") from None
    sent = Path(a.root) / OPEN_DIR / SENT_FILE
    ok = set()
    if sent.exists():
        for r in SUB.read_rows(sent, SENT_SCHEMA):
            if r.get("status") == "ok":
                ok.add(r["run_id"])
    todo = [e for e in bundle["wandb_runs"] if e["run_id"] not in ok]
    if a.limit is not None:
        todo = todo[:a.limit]
    say(f"wandb: bundle {path}; {len(ok)} runs sent before, {len(todo)} to send now")
    import wandb  # only this command sends; the others never import it

    for e in todo:
        rid = e["run_id"]
        try:
            with open(Path(a.ledger_dir) / f"{rid}.json") as f:
                led = json.load(f)
            cfg = config_of(led)
            rows = history_rows(e, led)
            if e["class"] in ("counted", "diverged"):
                info = bundle["runs"][e["unit"]]
                summary = dict(final_val_loss=info["final_val_loss"], status=info["status"], steps_done=info["steps"],
                               tokens_read=info["tokens"])
            else:
                summary = {k: led.get(k) for k in ("status", "failure_reason", "steps_done", "tokens_read")}
            run = wandb.init(entity=ENTITY, project=WANDB_PROJECT, group=GROUP, name=rid, id=rid,
                             job_type=led["role"], resume="allow", mode="online", dir=os.path.join(project, "wandb"),
                             config=cfg)
            try:
                first = run.step  # wandb 0.30.0: the step of the next log(); after a resume the last one received + 1
                n = 0
                for r in rows:
                    if r["step"] >= first:
                        run.log({k: v for k, v in r.items() if k != "step"}, step=r["step"])
                        n += 1
                run.summary.update(summary)
                url = run.url
            finally:
                run.finish()
        except Exception as ex:  # noqa: BLE001 - recorded, then the command stops
            SUB.append_row(sent, dict(schema=SENT_SCHEMA, run_id=rid, utc=utc_text(utc_now()), status="failed",
                                      error=type(ex).__name__))
            say(f"wandb: {rid} failed ({type(ex).__name__}); recorded in {sent}")
            return 1
        SUB.append_row(sent, dict(schema=SENT_SCHEMA, run_id=rid, utc=utc_text(utc_now()), status="ok", url=url,
                                  rows_sent=n, first_step=first))
        say(f"wandb: {rid} sent ({n} history rows from step {first})")
    return 0


# ----------------------------------------------------------------------------- the command line

def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, data=True, closed=False):
        s = sub.add_parser(name, allow_abbrev=False)
        s.add_argument("--root", required=True, action=SUB.Once)
        s.add_argument("--ledger-dir", required=True, action=SUB.Once)
        if data:
            s.add_argument("--data", required=True, action=SUB.Once)
        if closed:
            s.add_argument("--closed-dir", required=True, action=SUB.Once)
        s.add_argument("--now")
        return s

    add("verify")
    add("open", closed=True)
    add("open-fix", closed=True).add_argument("--reason", required=True, action=SUB.Once)
    add("wandb", data=False).add_argument("--limit", type=int, action=SUB.Once)
    return p


COMMANDS = {"verify": cmd_verify, "open": cmd_open, "open-fix": cmd_open_fix, "wandb": cmd_wandb}


def main(argv=None):
    global NOW
    try:
        a = parser().parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        if a.now is not None:
            if not SUB.UTC_FORM.fullmatch(a.now):
                raise Refuse("--now must be YYYY-MM-DDTHH:MM:SSZ")
            NOW = datetime.datetime.strptime(a.now, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
        else:
            NOW = None
        if getattr(a, "limit", None) is not None and a.limit < 1:
            raise Refuse("--limit must be at least 1")
        return COMMANDS[a.cmd](a)
    except Refuse as e:
        print(f"figc_open: refused: {e}", file=sys.stderr, flush=True)
        return 2
    except Stop as e:
        print(f"figc_open: stopped: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
