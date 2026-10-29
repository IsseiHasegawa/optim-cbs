"""exp03 stream M stage 2: the plan of the runs (spec 11-3b sec. 6, todo/todo9.md "段階2：推定量の検証").

    python scripts/track3_muonh_s2_plan.py --ledger-dir $PROJECT/ledger/runs \
        --data-dir $PROJECT/data/track3/fineweb10B [--queue <file: squeue -h -o "%i %j %T %M %l">] --out <json>

numpy and the standard library only (no torch). scripts/track3_sweep_plan.py's functions (round25, shard_tokens, k_max,
Fit, beta_rule, next_k, aim, one_side, both_sides through decide) are imported and not changed; what differs from TODO3
and TODO8 is written here:
  - the batches are 1/4x-4x of each level and, when added, 1/8x, 8x and 16x (decisions 29-1, 43-15, 45);
  - decide() is never called for a batch without a point: the first K is the table's ref_steps (not rounded to 25);
  - 1x's first point is the selected LR run (K 3,250), counted as a new run; the other LR runs are no point; TODO3's
    existing points and its 1x K = 3,000 are not used;
  - beta_1 is BETA1_TODO8 (decision 33);
  - K_max(b) is k_max over the first 95 train shards in name order (decision 8: 0-94, never the reserved 95-102); exit
    1 unless --data-dir has 103;
  - a batch with a diverged run (a NaN or Inf val loss) is diverged and not planned further (decision 46-9);
  - cost and dates never stop a plan (the submit stops them).
Commit marks (decisions 28, 44): git fetch origin first (exit 1 if it fails); origin/main's todo9.md with a line
starting with "### 段階2 commit 2：" is after commit 2, "### 段階2 commit 3：" after commit 3. The working tree's
todo9.md is never read. Before commit 3 the final val loss of a sweep or repro run (1x included) or of any run at a
batch other than 1x is never read: those runs count by their status only.
Inputs: the stage-2 ledgers that are not invalid (the latest job of each run: a retry replaces it) and run 1 (spec
11-3b sec. 5; exit 1 unless it counts). Every valid stage-2 ledger must have the same SHA-256 of CODE_FILES_S2, of the
manifest and of pip freeze (exit 1, nothing planned). A run is a point when it is complete, its s2_check.json says pass
(check_exit 0), hparams_match is true and its final val loss is finite and within 5e-6 of the log's 5 digits (run 1:
stage 0's check_exit 0 in place of s2_check). A batch with a run that is not a point, or with a job of its name in
--queue, waits. A level's sweep runs count for a batch only if their setting is the row of the level's selected LR at
that batch; the others are counted in n_other_setting_runs and never read (revision 1 item 7).
The output, by level: 1. the LR (any time: wait, selected, expand, edge_flag, all_diverged, or ask when x sqrt2 is the
smallest and x1 diverged; x1/sqrt2 the smallest with x1 diverged is decision 31 with x1's loss as +inf, decision 47;
edge_flag's multiplier is selected as selected's, decision 48; on a tie the multiplier nearer x1, decision 50-1), with
dL_LR and dL_LR / |beta_1| (decision 41);
2. after commit 2, the first run of each batch other than 1x and 1x's second run (next_k with beta_1 from the LR run's
one point); 3. after commit 3, the K rule of stream W 5.2 (W12) for every batch; 4. after commit 3, the batches added
outside 1/4x-4x; 5. after commit 3, A7 (the base level); 6. after commit 3, the display that no rule uses (the
reproduction check, decision 39's 1/2x and robustness records, K* over the first length and the 1.3 mark). The points
of each level are listed in the order of their job ids (decision 43-16); A7's runs are marked apart and are no point.
b*, its interval, H1 and H2 are not computed here. --out gets the JSON and the console one line per batch.
"""
import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s2_ledger as S2  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402
from track3_ledger import LedgerError, read_ledger  # noqa: E402

TARGET = TP.TARGET
B1, K1 = S2.B1, S2.K1
N_SHARDS, N_TRAIN = 103, 95  # decision 8: the shards 0-94 in name order are the training's
LR_EDGE = 0.002  # decision 31
R_LIMIT = 0.6  # stream W 5.3-1
ROBUST = Fraction(36, 100)  # decision 39: 0.6^2
DANG_BETWEEN = (3.2629, 3.2772)  # decision 39: Dang et al.'s 128K and 512K
RATIO_MARK = 1.3  # stream W 5.2-2: K* / the first length
PAIRS = ((131072, 262144), (262144, 524288), (524288, 1048576), (1048576, 2097152))
LOW_EXTRA, HIGH_EXTRAS = 65536, (4194304, 8388608)
A7_BELOW, A7_ABOVE = (131072, 262144), (1048576, 2097152)
REPRO_CHECKED = (131072, 1048576, 2097152)  # sec. 6: the base level's x1 at 1/4x, 2x and 4x
FINAL = ("identified", "censored_above", "unidentified", "unfittable", "censored_below", "diverged")


class PlanError(Exception):
    pass


def b_text(batch):
    return str(Fraction(batch, B1))


def beta_one():
    return dict(value=TP.BETA1_TODO8, raw=TP.BETA1_TODO8, reason="TODO3's beta_1, a constant (decision 33)")


# ----------------------------------------------------------------------------- inputs

def check_premises(recs):
    keys = ("code_sha256", "manifest_sha256", "pip_freeze_sha256")
    differ = {k: sorted({json.dumps(r.get(k), sort_keys=True) for r in recs}) for k in keys}
    differ = [k for k, v in differ.items() if len(v) > 1]
    if differ:
        raise PlanError(f"the valid stage-2 ledgers differ in {', '.join(differ)}; nothing is planned")


def run1_point(ledger_dir, recs):
    """Run 1 as the base level's x1 point (sec. 5); PlanError unless it counts."""
    path = Path(ledger_dir) / f"{S2.RUN1}.json"
    try:
        rec = read_ledger(path)
    except (OSError, ValueError) as e:
        raise PlanError(f"run 1's ledger {path} cannot be read ({type(e).__name__})") from None
    refs = [r.get("code_sha256") or {} for r in recs] or [S2.code_files()]
    mine = rec.get("code_sha256") or {}
    L, log = rec.get("final_val_loss_full"), rec.get("final_val_loss")
    finite = isinstance(L, (int, float)) and not isinstance(L, bool) and math.isfinite(L)
    why = [text for text, bad in (
        (f"status {rec.get('status')!r}, not complete", rec.get("status") != "complete"),
        ("invalid", SL.is_invalid(rec)),
        (f"check_exit {rec.get('check_exit')!r}, not 0", rec.get("check_exit") != 0),
        ("hparams.json's row is not hparams('dang', 524288)",
         (rec.get("hparams") or {}).get("row") != HP.hparams("dang", B1)._asdict()),
        (f"the SHA-256 of {[f for f in S2.RUN1_SAME if any(mine.get(f) != r.get(f) for r in refs)]} differ from the "
         "stage-2 ledgers'", any(mine.get(f) != r.get(f) for f in S2.RUN1_SAME for r in refs)),
        (f"hparams_match {rec.get('hparams_match')!r}", rec.get("hparams_match") is not True),
        ("its final val loss is not a finite number", not finite),
        ("final_val_loss_full is not within 5e-6 of the log's", finite and (
            not isinstance(log, (int, float)) or abs(L - log) > TP.LOG_MATCH)),
    ) if bad]
    if why:
        raise PlanError(f"run 1 ({S2.RUN1}) does not count as the base level's x1 at 1x: {'; '.join(why)}")
    return dict(K=K1, L=float(L), run_id=rec["run_id"], job=str(rec["job_id"]), setting="dang", new=True)


def latest_runs(recs):
    """{key: the latest ledger (largest job id)} (a retry replaces the run it retries)."""
    out = {}
    for r in recs:
        k = S2.key_of(r)
        if k not in out or int(r["job_id"]) > int(out[k]["job_id"]):
            out[k] = r
    return out


def queued(path):
    """{(role, level, mult or None, batch, K, rerun)} of the stage-2 jobs in --queue (the second column is the name)."""
    out = set()
    if path is None:
        return out
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 2:
            continue
        if f[1] == S2.RERUN1_JOB:
            out.add(("lr", S2.BASE_LEVEL, S2.BASE_MULT, B1, K1, True))
            continue
        m = S2.JOB_NAME.fullmatch(f[1])
        if m:
            out.add((m["role"], m["level"], m["mult"], int(m["batch"]), int(m["steps"]), False))
    return out


def view(rec):
    """The status view of a run, the only one before commit 3: complete, running, diverged or retry."""
    if rec["status"] == "running":
        return "running"
    if rec.get("diverged"):
        return "diverged"
    if rec["status"] in S2.RETRYABLE:
        return "retry"
    return rec["status"]


def check_verdict(rec):
    try:
        return json.loads(Path(rec["check_path"]).read_text()).get("verdict")
    except (OSError, TypeError, ValueError, AttributeError):
        return None


def point_of(rec):
    """(point, None) or (None, why it is not one) of a complete run; reads its final val loss."""
    rid = rec["run_id"]
    if rec.get("check_exit") != 0 or check_verdict(rec) != "pass":
        return None, (f"{rid}: s2_check says {check_verdict(rec) or 'nothing'} (check_exit {rec.get('check_exit')}): "
                      "a stop condition (protocol 13.3); isolate the cause in the chat")
    if rec.get("hparams_match") is not True:
        return None, f"{rid}: hparams_match {rec.get('hparams_match')!r}: a stop condition (protocol 13.3)"
    L, log = rec.get("final_val_loss_full"), rec.get("final_val_loss")
    if not isinstance(L, (int, float)) or isinstance(L, bool) or not math.isfinite(L):
        return None, f"{rid}: final_val_loss_full is not a finite number: a stop condition (protocol 13.3)"
    if not isinstance(log, (int, float)) or abs(L - log) > TP.LOG_MATCH:
        return None, (f"{rid}: final_val_loss_full and the log's final_val_loss differ by more than {TP.LOG_MATCH}: "
                      "a stop condition (protocol 13.3)")
    return dict(K=rec["train_steps"], L=float(L), run_id=rid, job=rec["job_id"], setting=rec["setting"],
                new=True), None


def run_line(rec):
    return dict(run_id=rec["run_id"], job=rec["job_id"], K=rec["train_steps"], status=view(rec))


# ----------------------------------------------------------------------------- 1. the LR (decisions 14-2, 31)

def lr_candidate(level, mult, latest, in_queue, run1):
    if (level, mult) == (S2.BASE_LEVEL, S2.BASE_MULT):
        return dict(mult=mult, state="point", L=run1["L"], run_id=run1["run_id"], job=run1["job"])
    rec = latest.get(("lr", level, mult, B1, K1, False))
    if rec is None or rec["status"] != "complete":
        if ("lr", level, mult, B1, K1, False) in in_queue:
            return dict(mult=mult, state="wait", why=f"x{mult}: a job of its name is in the queue")
    if rec is None:
        return dict(mult=mult, state="none", why=f"x{mult}: no run")
    v = view(rec)
    if v == "running":
        return dict(mult=mult, state="wait", why=f"x{mult}: {rec['run_id']} is running", run_id=rec["run_id"])
    if v == "diverged":
        return dict(mult=mult, state="diverged", run_id=rec["run_id"], job=rec["job_id"])
    if v == "retry":
        return dict(mult=mult, state="wait", run_id=rec["run_id"],
                    why=f"x{mult}: {rec['run_id']} is {rec['status']}; retry it with todo9_s2_submit.sh retry "
                        f"{rec['job_id']} if it did not run to its end, never because of its values")
    p, why = point_of(rec)
    if p is None:
        return dict(mult=mult, state="stop", why=why, run_id=rec["run_id"])
    return dict(mult=mult, state="point", L=p["L"], run_id=p["run_id"], job=p["job"])


def lr_state(level, latest, in_queue, run1):
    """Decisions 14-2, 31, 47, 48 and 50-1 for one level: dict(state, selected, outer, candidates, ...). edge_flag's
    multiplier is the selected LR as selected's is (decision 48)."""
    cands = {m: lr_candidate(level, m, latest, in_queue, run1) for m in S2.MULTS}
    out = dict(candidates=[cands[m] for m in S2.MULTS], selected=None, selected_run_id=None, selected_L=None,
               outer=None, delta_L_lr=None, delta_ln_kstar=None, note=None)
    three = [cands[m] for m in S2.LR_MULTS]
    open_ = [c for c in three if c["state"] not in ("point", "diverged")]
    if open_:
        return dict(out, state="wait", note="; ".join(c["why"] for c in open_))
    finite = [c for c in three if c["state"] == "point"]
    if not finite:
        return dict(out, state="all_diverged", note="the three LRs diverged: stop and ask the user (decision 14-2)")

    def best(cs):  # the smallest loss; on a tie the multiplier nearer x1
        return min(cs, key=lambda c: (c["L"], abs(math.log(S2.MULTS[c["mult"]]))))

    sel = best(finite)
    used = finite
    if sel["mult"] in S2.OUTER:
        centre = cands[S2.BASE_MULT]
        if centre["state"] != "point" and sel["mult"] != "0707":
            return dict(out, state="ask", note=f"x{sel['mult']} is the smallest and the centre x1 diverged: stop and "
                                                "ask the user (decision 47: only the smaller LRs diverging may have "
                                                "another cause, a node fault)")
        # decision 47: x1/sqrt2 the smallest with x1 diverged is decision 31 with x1's loss as +inf
        diff = centre["L"] - sel["L"] if centre["state"] == "point" else math.inf
        if diff > LR_EDGE:
            outer = cands[S2.OUTER[sel["mult"]]]
            out["outer"] = outer["mult"]
            if outer["state"] not in ("point", "diverged"):
                gap = f"{diff!r} below x1" if centre["state"] == "point" else "x1 diverged (+inf, decision 47)"
                return dict(out, state="expand",
                            note=f"x{sel['mult']} is the smallest, {gap} (> {LR_EDGE}): one run at "
                                 f"x{outer['mult']} (decision 31); {outer['why']}")
            used = finite + ([outer] if outer["state"] == "point" else [])
            sel = best(used)
            out["note"] = (f"widened once to x{outer['mult']} ({outer['state']}); chosen from "
                           f"{len(used)} points, not widened again")
            state = "selected"
        else:
            state = "edge_flag"
            out["note"] = (f"x{sel['mult']} is an edge, {diff!r} below x1 (<= {LR_EDGE}): not widened, marked "
                           "(stream W 5.8)")
    else:
        state = "selected"
    ls = sorted(c["L"] for c in used)
    delta = ls[1] - ls[0] if len(ls) > 1 else None
    return dict(out, state=state, selected=sel["mult"], selected_run_id=sel["run_id"], selected_L=sel["L"],
                selected_job=sel["job"], delta_L_lr=delta,
                delta_ln_kstar=None if delta is None else delta / abs(TP.BETA1_TODO8))


# ----------------------------------------------------------------------------- 2, 3. the batches

def batch_row(level, batch, sel, lr_point, latest, in_queue, marks, kmaxes, beta1):
    """The state and next K of one batch of a level whose LR is selected."""
    setting = S2.setting_for(level, sel, batch)
    k_first = HP.hparams(setting, batch).ref_steps
    kmax, total = kmaxes[batch]
    level_runs = [r for k, r in latest.items() if k[0] == "sweep" and k[1] == level and k[3] == batch]
    # Revision 1 item 7: only the runs of the selected LR's row are this batch's; the others are counted, never read
    runs = sorted((r for r in level_runs if r["setting"] == setting), key=lambda r: int(r["job_id"]))
    base = dict(b=b_text(batch), batch_tokens=batch, setting=setting, mult=sel, k_first=k_first, k_max=kmax,
                k_max_sum=total, n_runs=len(runs), runs=[run_line(r) for r in runs], next_k=None, points=None,
                n_other_setting_runs=len(level_runs) - len(runs))
    if not marks["commit2"]:
        return dict(base, state="wait_commit2", reason="origin/main has no commit 2 heading yet (decision 28)")
    if any(k[0] == "sweep" and k[1] == level and k[3] == batch for k in in_queue):
        return dict(base, state="wait", reason=f"a sweep job of level {level} B {batch} is in the queue")
    views = [view(r) for r in runs]
    if "running" in views:
        return dict(base, state="wait", reason="a run is running")
    if "diverged" in views:
        return dict(base, state="diverged", reason="a run diverged: not planned further (decision 46-9)")
    if "retry" in views:
        r = next(r for r in runs if view(r) == "retry")
        return dict(base, state="wait", reason=f"{r['run_id']} is {r['status']}; retry it with todo9_s2_submit.sh "
                                               f"retry {r['job_id']} if it did not run to its end")
    if not runs and batch != B1:
        return dict(base, state="next", next_k=k_first, rule="1: no run yet: the table's ref_steps")
    if not marks["commit3"]:
        if batch == B1 and not runs:
            row = TP.decide(batch, [lr_point], kmax, beta1)
            return dict(base, points=[dict(K=lr_point["K"], L=lr_point["L"], run_id=lr_point["run_id"])], **row)
        return dict(base, state="wait_commit3", reason=f"{len(runs)} runs complete; their final val losses are read "
                                                        "after commit 3 (decision 46-3)")
    points = [lr_point] if batch == B1 else []
    for r in runs:
        p, why = point_of(r)
        if p is None:
            return dict(base, state="wait", reason=why)
        points.append(p)
    row = TP.decide(batch, points, kmax, beta1)
    return dict(base, points=[dict(K=p["K"], L=p["L"], run_id=p["run_id"], job=p["job"])
                              for p in sorted(points, key=lambda p: int(p["job"]))], **row)


# ----------------------------------------------------------------------------- 4. outside 1/4x-4x (decisions 43-15, 45)

def k_bound(row):
    if row is None:
        return ("open", None)
    if row["state"] == "identified":
        return ("value", row["fit"]["kstar"])
    if row["state"] == "censored_above":
        return ("lower", row["k_max"])
    # decision 50-2: unfittable, censored below (K* has only an upper bound) and diverged undecide a pair, as
    # unidentified does
    if row["state"] in ("unidentified", "unfittable", "censored_below", "diverged"):
        return ("none", None)
    return ("open", None)


def pair(rows, lo, hi):
    """Stream W 5.3-1: r(b) = K*(2b) / K*(b): exceeds (r > 0.6), not_exceeds, undecided or open (not final yet)."""
    (a, ka), (b, kb) = k_bound(rows.get(lo)), k_bound(rows.get(hi))
    out = dict(lo=lo, hi=hi, b=b_text(lo), r=None, bound=None)
    if "open" in (a, b):
        return dict(out, state="open")
    if "none" in (a, b):
        return dict(out, state="undecided", why="one side unidentified")
    if (a, b) == ("value", "value"):
        r = kb / ka
        return dict(out, r=r, state="exceeds" if r > R_LIMIT else "not_exceeds")
    if (a, b) == ("value", "lower"):  # K*(2b) > K_max: r is a lower bound
        r = kb / ka
        return dict(out, r=r, bound="lower", state="exceeds" if r > R_LIMIT else "undecided")
    if (a, b) == ("lower", "value"):  # K*(b) > K_max: r is an upper bound
        r = kb / ka
        return dict(out, r=r, bound="upper", state="not_exceeds" if r <= R_LIMIT else "undecided")
    return dict(out, state="undecided", why="both sides are lower bounds")


def extras(rows):
    """dict(batch: (decision, reason)) of 1/8x and 8x from the four pairs inside; 16x is decided from (4x, 8x)."""
    states = [pair(rows, lo, hi)["state"] for lo, hi in PAIRS]
    if "undecided" in states:
        up = low = ("not_added", "an undecided pair inside 1/4x-4x")
    else:
        if "exceeds" in states:
            up = ("not_added", "a pair inside exceeds")
        elif "open" in states:
            up = ("not_decided", "a pair inside is not final yet")
        else:
            up = ("add", "no pair inside exceeds: b* above 4x is expected")
        if states[0] == "not_exceeds":
            low = ("not_added", "the first pair (1/4x) does not exceed")
        elif "open" in states:
            low = ("not_decided", "a pair inside is not final yet")
        else:
            low = ("add", "the first pair (1/4x) exceeds: b* below 1/4x is expected")
    return {LOW_EXTRA: low, HIGH_EXTRAS[0]: up}


# ----------------------------------------------------------------------------- 5. A7 (decision 40)

def crossing(rows, added):
    """Stream W 5.3-2 and 4 over the measured batches, after the batches outside are used up: dict(kind, batches) or
    None while it is not decided. kind: crossing, below, above or undecided."""
    batches = sorted(b for b in rows if b in S2.INSIDE or b in added)
    pairs = [pair(rows, lo, lo * 2) for lo in batches if lo * 2 in batches]
    for i, p in enumerate(pairs):
        if p["state"] == "open":
            return None
        if p["state"] == "undecided":
            return dict(kind="undecided", pair=p["b"], batches=[p["lo"], p["hi"]])
        if p["state"] == "exceeds":
            if i == 0:
                return dict(kind="below", pair=p["b"], batches=list(A7_BELOW))
            return dict(kind="crossing", pair=p["b"], batches=[p["lo"] // 2, p["lo"]])
    return dict(kind="above", pair=None, batches=list(A7_ABOVE))


def nearest(points):
    """{above: the point above 3.28 nearest it, at_or_below: the one at or below it nearest it}, each the smaller job
    id on a tie, or None if there is none (decision 40)."""
    def pick(ps):
        return min(ps, key=lambda p: (abs(p["L"] - TARGET), int(p["job"]))) if ps else None
    return dict(above=pick([p for p in points if p["L"] > TARGET]),
                at_or_below=pick([p for p in points if p["L"] <= TARGET]))


def a7(level_out, latest, in_queue, extras_final):
    """The four runs of A7: per batch, the run above 3.28 and the one at or below, each nearest 3.28 (then the smaller
    job id), again with the same K and setting."""
    rows = {r["batch_tokens"]: r for r in level_out["batches"]}
    added = {b for b, d in level_out["extras_decided"].items() if d == "add"}
    if not extras_final:
        return dict(state="not_decided", reason="the batches outside 1/4x-4x are not used up yet"), []
    cross = crossing(rows, added)
    if cross is None:
        return dict(state="not_decided", reason="the pairs up to the bend are not final yet"), []
    picks, submit = [], []
    for batch in cross["batches"]:
        for side, p in nearest((rows.get(batch) or {}).get("points") or []).items():
            if p is None:
                picks.append(dict(batch_tokens=batch, side=side, run_id=None, state="none",
                                  reason=f"no run {side.replace('_', ' ')} {TARGET} at B {batch}"))
                continue
            setting = rows[batch]["setting"]
            mult = level_out["lr"]["selected"]
            key = ("repro", S2.BASE_LEVEL, mult, batch, p["K"], False)
            rec = latest.get(key)
            pick = dict(batch_tokens=batch, side=side, run_id=p["run_id"], K=p["K"], setting=setting, mult=mult)
            if ("repro", S2.BASE_LEVEL, None, batch, p["K"], False) in in_queue:  # its job name has no multiplier
                picks.append(dict(pick, state="wait", reason="its repro job is in the queue"))
            elif rec is not None:
                picks.append(dict(pick, state=view(rec), repro_run_id=rec["run_id"]))
            else:
                picks.append(dict(pick, state="next"))
                submit.append(dict(role="repro", level=S2.BASE_LEVEL, mult=mult, b=b_text(batch),
                                   batch_tokens=batch, train_steps=p["K"], setting=setting, repro_of=p["run_id"]))
    return dict(state="planned", kind=cross["kind"], pair=cross["pair"], batches=cross["batches"], picks=picks), submit


# ----------------------------------------------------------------------------- 6. the display (no rule uses it)

def display(levels):
    out = dict(repro_check=[], decision39=None, robustness=[], first_length=[])
    for lv in levels:
        rows = {r["batch_tokens"]: r for r in lv.get("batches") or []}
        for r in rows.values():
            if r["state"] == "identified":
                ratio = r["fit"]["kstar"] / r["k_first"]
                out["first_length"].append(dict(level=lv["level"], b=r["b"], kstar_over_first=ratio,
                                                mark=ratio > RATIO_MARK))
        if not rows:
            continue
        a, b = rows.get(524288), rows.get(131072)
        if a and b and a["state"] == "identified" and b["state"] == "identified":
            ratio = a["fit"]["kstar"] / b["fit"]["kstar"]
            reading = ratio > ROBUST
            p1, p2 = pair(rows, *PAIRS[0])["state"], pair(rows, *PAIRS[1])["state"]
            own = None if "open" in (p1, p2) else "exceeds" in (p1, p2)
            out["robustness"].append(dict(level=lv["level"], kstar_1_over_quarter=ratio, above_036=reading,
                                          a_pair_exceeds=own, mark=own is not None and own != reading))
        if lv["level"] != S2.BASE_LEVEL:
            continue
        for batch, r in rows.items():
            first = next((p for p in r.get("points") or [] if p["K"] == r["k_first"]), None)
            if first is None:
                continue
            if batch == 262144:
                out["decision39"] = dict(L=first["L"], dang_128k=DANG_BETWEEN[0], dang_512k=DANG_BETWEEN[1],
                                         between=DANG_BETWEEN[0] < first["L"] < DANG_BETWEEN[1])
            if batch in REPRO_CHECKED and r["setting"] == "dang":
                diff, stat, ok = TP.repro_check(first["L"], HP.hparams("dang", batch).ref_val_loss)
                out["repro_check"].append(dict(b=r["b"], K=first["K"], L=first["L"],
                                               dang=HP.hparams("dang", batch).ref_val_loss, diff=diff,
                                               abs_diff_over_sqrt2=stat, verdict="pass" if ok else "fail"))
    return out


# ----------------------------------------------------------------------------- the plan

def evaluate(ledger_dir, data_dir, queue=None, repo=None, fetch=True):
    """The plan as a dict; PlanError if a premise fails."""
    try:
        marks = S2.origin_marks(repo, fetch)
    except LedgerError as e:
        raise PlanError(str(e)) from None
    recs = S2.valid(ledger_dir)
    check_premises(recs)
    run1 = run1_point(ledger_dir, recs)
    sizes = TP.shard_tokens(data_dir)
    if len(sizes) != N_SHARDS:
        raise PlanError(f"{len(sizes)} train shards in {data_dir}, {N_SHARDS} expected (decision 8)")
    train = sizes[:N_TRAIN]
    kmaxes = {b: TP.k_max(train, b) for b in S2.BATCHES}
    latest = latest_runs(recs)
    in_queue = queued(queue)
    beta1 = beta_one()
    levels, submit, notes = [], [], []
    for level, beta in S2.LEVELS.items():
        lr = lr_state(level, latest, in_queue, run1)
        lv = dict(level=level, beta=beta, lr=lr, batches=None, pairs=None, extras=None, extras_decided={}, a7=None,
                  points=None, repro_points=None)
        levels.append(lv)
        if lr["state"] not in ("selected", "edge_flag"):
            continue
        sel = lr["selected"]
        lr_point = dict(K=K1, L=lr["selected_L"], run_id=lr["selected_run_id"], job=str(lr["selected_job"]),
                        setting=S2.setting_for(level, sel, B1), new=True)
        rows = {b: batch_row(level, b, sel, lr_point, latest, in_queue, marks, kmaxes, beta1) for b in S2.INSIDE}
        extras_final = False
        if marks["commit3"]:
            decided = extras(rows)
            if decided[HIGH_EXTRAS[0]][0] == "add":
                rows[HIGH_EXTRAS[0]] = batch_row(level, HIGH_EXTRAS[0], sel, lr_point, latest, in_queue, marks,
                                                 kmaxes, beta1)
                p = pair(rows, HIGH_EXTRAS[0] // 2, HIGH_EXTRAS[0])
                decided[HIGH_EXTRAS[1]] = (("add", "(4x, 8x) does not exceed") if p["state"] == "not_exceeds" else
                                           ("not_decided", "(4x, 8x) is not final yet") if p["state"] == "open" else
                                           ("not_added", f"(4x, 8x) is {p['state']}"))
            elif decided[HIGH_EXTRAS[0]][0] == "not_added":
                decided[HIGH_EXTRAS[1]] = ("not_added", "8x is not added")
            else:
                decided[HIGH_EXTRAS[1]] = ("not_decided", "8x is not decided yet")
            for b in (LOW_EXTRA, HIGH_EXTRAS[1]):
                if decided[b][0] == "add":
                    rows[b] = batch_row(level, b, sel, lr_point, latest, in_queue, marks, kmaxes, beta1)
            lv["extras"] = [dict(b=b_text(b), batch_tokens=b, decision=d, reason=why)
                            for b, (d, why) in sorted(decided.items())]
            lv["extras_decided"] = {b: d for b, (d, _) in decided.items()}
            extras_final = all(d != "not_decided" and (d != "add" or rows[b]["state"] in FINAL)
                               for b, (d, _) in decided.items())
            lv["pairs"] = [pair(rows, lo, lo * 2) for lo in sorted(rows) if lo * 2 in rows]
        for b in S2.OUTSIDE:
            if b not in rows and any(k[0] == "sweep" and k[1] == level and k[3] == b for k in latest):
                notes.append(f"level {level}: runs of B {b} exist but the batch is not added; they are not planned")
        lv["batches"] = [rows[b] for b in sorted(rows)]
        if marks["commit3"]:
            pts = [dict(p, b=r["b"], batch_tokens=r["batch_tokens"]) for r in lv["batches"] for p in r["points"] or []]
            lv["points"] = sorted(pts, key=lambda p: (int(p["job"]), p["run_id"]))
            reps = [r for k, r in latest.items() if k[0] == "repro" and k[1] == level]
            lv["repro_points"] = []
            for r in sorted(reps, key=lambda r: int(r["job_id"])):
                p, _ = point_of(r) if view(r) == "complete" else (None, None)
                lv["repro_points"].append(dict(run_id=r["run_id"], job=r["job_id"], K=r["train_steps"],
                                               batch_tokens=r["batch_tokens"], repro_of=r.get("repro_of"),
                                               status=view(r), L=p["L"] if p else None, main_point=False))
            if level == S2.BASE_LEVEL:
                lv["a7"], more = a7(lv, latest, in_queue, extras_final)
                submit += more
        for r in lv["batches"]:
            if r["state"] == "next":
                r["cap_h"] = S2.cap_hours("sweep", level, r["batch_tokens"], r["next_k"])
                submit.append(dict(role="sweep", level=level, mult=sel, b=r["b"], batch_tokens=r["batch_tokens"],
                                   train_steps=r["next_k"], setting=r["setting"], repro_of=None,
                                   first=not r["runs"] and r["batch_tokens"] != B1))
    for e in submit:
        e.setdefault("cap_h", S2.cap_hours(e["role"], e["level"], e["batch_tokens"], e["train_steps"]))
        e["wandb_deferred"] = not marks["commit3"]
    return dict(
        ledger_dir=str(ledger_dir), data_dir=str(data_dir), queue=str(queue) if queue else None,
        origin_main=marks["origin_main"], commit2=marks["commit2"], commit3=marks["commit3"],
        inputs=S2.inputs_digest(ledger_dir), n_valid_ledgers=len(recs),
        invalid_ledgers_ignored=sorted(r["run_id"] for r in S2.load_all(ledger_dir) if SL.is_invalid(r)),
        shards=len(sizes), train_shards=N_TRAIN,
        constants=dict(target=TARGET, sigma=TP.SIGMA, m=TP.MARGIN, m2=TP.MARGIN2, z=TP.Z, beta1=TP.BETA1_TODO8,
                       max_new_runs=TP.MAX_NEW, lr_edge=LR_EDGE, r_limit=R_LIMIT, robust=float(ROBUST),
                       ratio_mark=RATIO_MARK, repro_limit=TP.REPRO_LIMIT,
                       k_max={str(b): kmaxes[b][0] for b in S2.BATCHES}),
        beta1=beta1, run1=dict(run_id=run1["run_id"], job=run1["job"]), levels=levels,
        display=display(levels) if marks["commit3"] else None, submit=submit, notes=notes,
        generated_at=SL.now_text())


def lines(plan):
    """The console: one line per level's LR and per batch; before commit 3 no loss but the 1x LR runs'."""
    out = [f"origin/main {plan['origin_main'][:12]}: commit 2 {'yes' if plan['commit2'] else 'no'}, commit 3 "
           f"{'yes' if plan['commit3'] else 'no'}; beta_1 {plan['beta1']['value']}"]
    for lv in plan["levels"]:
        lr = lv["lr"]
        cands = ", ".join(f"x{c['mult']} {c['state']}" + (f" {c['L']!r}" if c.get("L") is not None else "")
                          for c in lr["candidates"] if c["state"] != "none")
        extra = f" x{lr['selected']}" if lr["selected"] else (f" outer x{lr['outer']}" if lr["outer"] else "")
        delta = f", dL_LR {lr['delta_L_lr']!r}" if lr["delta_L_lr"] is not None else ""
        out.append(f"level {lv['level']} (beta {lv['beta']}): LR {lr['state']}{extra}{delta} [{cands}]"
                   + (f"; {lr['note']}" if lr["note"] else ""))
        for r in lv["batches"] or []:
            detail = f"next K {r['next_k']} (CAP_H {r['cap_h']} h)" if r.get("next_k") is not None else r["state"]
            beta = f", beta {r['beta']} ({r['beta_reason']})" if r.get("beta") is not None else ""
            other = f" (+{r['n_other_setting_runs']} of another setting)" if r["n_other_setting_runs"] else ""
            out.append(f"  {lv['level']} {r['b']}x B {r['batch_tokens']}: {r['state']}: {detail}{beta}, K_max "
                       f"{r['k_max']}, {r['n_runs']} runs{other}; {r.get('reason') or r.get('rule')}")
        for e in lv["extras"] or []:
            out.append(f"  {lv['level']} {e['b']}x: {e['decision']} ({e['reason']})")
        if lv["a7"]:
            out.append(f"  A7: {lv['a7']['state']} {lv['a7'].get('kind') or ''} {lv['a7'].get('batches') or ''}")
    for note in plan["notes"]:
        out.append(f"NOTE: {note}")
    for e in plan["submit"]:
        out.append(f"submit: {e['role']} level {e['level']} x{e['mult']} B {e['batch_tokens']} K {e['train_steps']} "
                   f"{e['setting']} CAP_H {e['cap_h']} h{' (W&B deferred)' if e['wandb_deferred'] else ''}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--queue")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        plan = evaluate(args.ledger_dir, args.data_dir, args.queue)
    except (PlanError, TP.PlanError, LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}; nothing is planned", file=sys.stderr)
        return 1
    try:
        with open(args.out, "x") as f:  # a plan is kept as it was made: the submit and the ledgers refer to it
            f.write(json.dumps(plan, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    except OSError as e:
        print(f"ERROR: {args.out} cannot be written ({type(e).__name__}: {e}); nothing is planned", file=sys.stderr)
        return 1
    print("\n".join(lines(plan)))
    print(f"plan: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
