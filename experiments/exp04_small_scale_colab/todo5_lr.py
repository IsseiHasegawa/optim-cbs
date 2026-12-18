"""exp04 TODO5 stage 1: the next run of the LR search by the rules fixed before the runs (todo/todo5.md "学習率の決め方"
1-5 and 8, "段階1の細かい規則"). Standard library only.

    python -u todo5_lr.py [--drive <dir>] [--todo4-drive <dir>] [--no-write]

Input: the TODO5 records on Drive (MyDrive/optim-cbs/exp04/todo5/<run_id>/ledger.json; only stage 1's runs, batch
524,288, K = 763, seed 2, aux rule sqrt, are read) and beta 0.95's 1x point, TODO4's record
MyDrive/optim-cbs/exp04/todo4/exp04-todo4-b524288_k763_s2_a1/ledger.json (LR_ref 0.018, complete, final val loss
3.88474; anything else stops, and nothing is written there). A run is a point when a trial of it is complete (its loss
is the final val loss as the log prints it, 5 decimals, compared in decimal arithmetic) or ended diverged or nonfinite
(a diverged point: its LR cannot be chosen). A running trial makes the plan wait; an interrupted trial is planned
again; any other end (oom, exception, tool_error, stopped_by_user, stopped_cap) is a question for the chat. Every point
must have the initial parameters' SHA-256 of the TODO4 record (the same seed), the TODO4 record's data manifest and
torch, its own settings as logged, and the same training code as the other points; if not, nothing is planned.

The rules, for beta 0.95 first and beta 0 only once beta 0.95's optimum is fixed. Every LR is an LR_ref (MuonH's LR at
batch 524,288), rounded half up to 4 significant digits before it is used.
 - Beta 0.95's base: 1x (TODO4's 0.018), then 2x; 4x if 2x is better than 1x, else 0.5x (todo5.md 2).
 - Beta 0's base: 3x, 1.5x, 6x of beta 0.95's rounded optimum, in this order, all three run (todo5.md 3). If all three
   diverged: 0.75x and then 0.375x of that optimum (the 0.375x also when the 0.75x completes); no complete point after
   them: stop and ask.
 - Then, per beta, repeated: the best point is the complete point with the lowest final val loss (the lower LR on a
   tie); its neighbours are the nearest points below and above, diverged ones included.
     4. the neighbour below diverged: stop and ask;
     2. no point below: half the best LR; no point above: twice it (2 such runs per beta at most); after 2, the best
        LR is the optimum, marked edge (端);
     3. the neighbour above diverged: sqrt(2) x the best LR, once per beta; when it diverged too or became the best,
        the best LR is the optimum, marked upper diverged (上側が発散);
     5. both neighbours complete: the bottom of the parabola through the three points (x = log2 LR) is the optimum.
   Rule 4 is checked before 2 and 3; then 2, 3, 5 (the user's answer of 2026-12-18 on which rule comes first).
How the runs are counted (the user's answer of 2026-12-18; todo5.md is not changed): only the half and double runs of
rule 2 count towards its 2 per beta, and beta 0's 0.75x and 0.375x are those 2. The base runs (beta 0.95's 2x and its
4x or 0.5x, beta 0's 3x, 1.5x and 6x) are not counted. The sqrt(2) run of rule 3 is counted on its own, at most one per
beta. So stage 1 has 5 to 9 runs as todo5.md says, and more than 9 only when a run diverges.
Which value a multiple is taken of (the same answer): beta 0's 3x, 1.5x, 6x, 0.75x and 0.375x of beta 0.95's rounded
optimum; half, twice and sqrt(2) x of the best point's (rounded) LR_ref.
Beta 0.95's four TODO4 points are used again when its rounded optimum is in 0.0126-0.0252, both ends included, also
when marked edge (todo5.md "β＝0.95の今の4点を使う条件").

The runs are replayed in the order the rules give them; a stage 1 run the rules did not give, a rule that gives an LR
already run, or an LR that has no run id spelling stops the plan. The output (also written, unless --no-write, to
<drive>/plan/lrplan_<UTC time>.json and .md; never replaced) has the next run (beta, LR_ref, the reason), each beta's
points, marks and parabola, and the state: next, wait (a run is running), consult (stop and ask) or finished (both
optima fixed: stage 1 ends, nothing more is started). The same input gives the same output (apart from the time).
"""
import argparse
import sys
from decimal import Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo5_common as C  # noqa: E402

OUT_PREFIX = "lrplan_"
ONE_X = C.lr4(Decimal("0.018"))           # beta 0.95's 1x point (TODO4)
MAX_ADDS = 2                              # rule 2: half or double, per beta
REUSE_LOW, REUSE_HIGH = Decimal("0.0126"), Decimal("0.0252")
BASE0 = (("3", "3x"), ("1.5", "1.5x"), ("6", "6x"))
FORCED0 = (("0.75", "0.75x"), ("0.375", "0.375x"))
USABLE = ("complete",) + C.NOT_CHOSEN       # the ends that make a point


class PlanError(K.ToolError):
    pass


# ----------------------------------------------------------------------------- the inputs

def premise_of(rec, key):
    return (rec.get("software") or {}).get("torch") if key == "torch" else rec.get(key)


def read_runs(trials, allow_test):
    """{Run: entry} of stage 1's runs from trials_by_run's view, and [run ids of other TODO5 runs] (not read here).
    entry: state complete or diverged (a point), running, retry (only interrupted trials, or failed starts), failed (a
    stop and ask end); PlanError on what stops the plan."""
    out, others, problems = {}, [], []
    for run, items in trials.items():
        if run.role != C.ROLE_SCAN:
            others += [rid for _, rid, _ in items]
            continue
        recs = [(a, rid, rec) for a, rid, rec in items if rec is not None]
        for _, rid, rec in recs:
            if rec.get("test_mode") and not allow_test:
                problems.append(f"{rid} is a test record (test_mode)")
            if rec.get("status") not in C.STATUSES:
                problems.append(f"{rid} has an unknown status {rec.get('status')!r}")
        usable = [(rid, rec) for _, rid, rec in recs if rec.get("status") in USABLE]
        if len(usable) > 1:
            problems.append(f"{run.name} has more than one complete, diverged or nonfinite trial: "
                            f"{[r for r, _ in usable]}")
        bad = run.problems()
        if bad:
            problems.append(f"{run.name}: " + "; ".join(bad))
        entry = dict(run=run, run_id=None, status=None, L_text=None, record=None, state="retry",
                     trials=[rid for _, rid, _ in items])
        if usable:
            rid, rec = usable[0]
            st = rec.get("status")
            entry.update(run_id=rid, status=st, record=rec, state="complete" if st == "complete" else "diverged")
            if st == "complete":
                if C.T3.finite_decimal(rec.get("final_val_loss_text")) is None:
                    problems.append(f"{rid}: final_val_loss_text {rec.get('final_val_loss_text')!r} is not a number")
                entry["L_text"] = rec.get("final_val_loss_text")
            # the settings as logged must be this run's (mu, LR_ref, aux rule): a diverged run as well, since its LR is
            # ruled out by it (todo5.md "合格基準")
            if rec.get("hparams_match") is not True:
                problems.append(f"{rid}: hparams_match is {rec.get('hparams_match')!r}, the logged settings are not "
                                "this run's")
        elif recs:
            _, rid, rec = recs[-1]
            st = rec.get("status")
            entry.update(run_id=rid, status=st, record=rec)
            if st == "running":
                entry["state"] = "running"
            elif st in C.STOP_ASK:
                entry["state"] = "failed"
        out[run] = entry
    if problems:
        raise PlanError("nothing is planned (stop and ask): " + "; ".join(problems))
    return out, others


def premise_problems(runs, ref_rec):
    """The points against TODO4's record: the initial parameters (the user's answer of 2026-12-18: complete, diverged
    and nonfinite runs alike), the data manifest and torch; and the training code, the same in every point."""
    out = []
    ref_sha, ref_gpu = ref_rec.get("params_sha256"), ref_rec.get("gpu_name")
    points = [e for e in runs.values() if e["state"] in ("complete", "diverged")]
    for e in points:
        rec = e["record"]
        sha = rec.get("params_sha256")
        if sha != ref_sha:
            out.append(f"{e['run_id']}: the initial parameters' SHA-256 {str(sha)[:12]} ({rec.get('gpu_name')}) "
                       f"differs from TODO4's {C.TODO4_REF_ID} {str(ref_sha)[:12]} ({ref_gpu}) (todo5.md '合格基準')")
        for key in ("data_manifest_hash", "torch"):
            if premise_of(rec, key) != premise_of(ref_rec, key):
                out.append(f"{e['run_id']}: {key} {premise_of(rec, key)}, TODO4's record has "
                           f"{premise_of(ref_rec, key)}")
    codes = sorted({str(e["record"].get("code_sha256")) for e in points})
    if len(codes) > 1:
        out.append(f"the stage 1 points differ in code_sha256: {codes}")
    return out


def premises(runs, ref_rec):
    """{key: value} a new run must have: TODO4's data manifest and torch, and the points' training code (if any)."""
    out = dict(data_manifest_hash=ref_rec.get("data_manifest_hash"), torch=premise_of(ref_rec, "torch"))
    for e in runs.values():
        if e["state"] in ("complete", "diverged"):
            out["code_sha256"] = e["record"].get("code_sha256")
    return out


# ----------------------------------------------------------------------------- the rules

def dec(x):
    return Decimal(str(x))


def times(lr, factor):
    return C.lr_times(lr, factor)


def multiple(lr):
    """LR_ref / 0.018, to 4 significant digits (for the reader only)."""
    with localcontext() as ctx:
        ctx.prec = 50
        return format(C.lr4(Decimal(lr) / ONE_X), "f")


def point_of(e, kind):
    rec = e["record"] or {}
    return dict(lr=e["run"].lr, mu1000=e["run"].mu1000, state=e["state"], status=e["status"], L_text=e["L_text"],
                run_id=e["run_id"], kind=kind, gpu_name=rec.get("gpu_name"), elapsed_s=rec.get("elapsed_s"),
                params_sha256=rec.get("params_sha256"), source="todo5")


def parabola(p1, p2, p3):
    """The bottom of the parabola through three points, x = log2 LR, y = the final val loss, in decimal arithmetic
    (50 digits, the same on every machine). The middle point is the best (strictly below the lower one, since a tie
    goes to the lower LR, and at most the upper one), so the parabola opens upwards and its bottom lies between the
    middles of the two intervals."""
    with localcontext() as ctx:
        ctx.prec = 50
        ln2 = Decimal(2).ln()
        x1, x2, x3 = (Decimal(p["lr"]).ln() / ln2 for p in (p1, p2, p3))
        y1, y2, y3 = (Decimal(p["L_text"]) for p in (p1, p2, p3))
        den = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
        num = (x2 - x1) ** 2 * (y2 - y3) - (x2 - x3) ** 2 * (y2 - y1)
        if den >= 0:
            return None
        xs = x2 - num / den / 2
        raw = (xs * ln2).exp()
        # the curvature 2a: positive for a parabola that opens upwards
        a = ((y3 - y2) / (x3 - x2) - (y2 - y1) / (x2 - x1)) / (x3 - x1)
        return dict(points=[p["lr"] for p in (p1, p2, p3)], x=[str(+x) for x in (x1, x2, x3)], y=[p["L_text"] for p in
                    (p1, p2, p3)], x_bottom=str(+xs), lr_bottom_raw=str(+raw), curvature_a=str(+a),
                    lr_bottom=C.lr_text(raw))


def neighbours(pts, best):
    b = Decimal(best["lr"])
    lower = [p for p in pts if Decimal(p["lr"]) < b]
    upper = [p for p in pts if Decimal(p["lr"]) > b]
    return (max(lower, key=lambda p: Decimal(p["lr"])) if lower else None,
            min(upper, key=lambda p: Decimal(p["lr"])) if upper else None)


def best_of(pts):
    done = [p for p in pts if p["state"] == "complete"]
    return min(done, key=lambda p: (Decimal(p["L_text"]), Decimal(p["lr"]))) if done else None


def proposal(mu1000, pts, opt95):
    """What the rules do next from the points so far (pure): dict(act=run, lr, kind, reason), dict(act=fixed, ...)
    or dict(act=consult, reason)."""
    kinds = [p["kind"] for p in pts]
    adds = sum(k in ("half", "double", "0.75x", "0.375x") for k in kinds)
    sqrt_used = "sqrt2" in kinds
    by_kind = {p["kind"]: p for p in pts}
    if mu1000 == C.MU_WITH:
        if "2x" not in by_kind:
            return dict(act="run", lr=times(ONE_X, 2), kind="2x",
                        reason="todo5.md 学習率の決め方 2: beta 0.95's 2x (0.036) first")
        if "4x" not in by_kind and "0.5x" not in by_kind:
            two, one = by_kind["2x"], by_kind["1x"]
            if two["state"] == "complete" and Decimal(two["L_text"]) < Decimal(one["L_text"]):
                return dict(act="run", lr=times(ONE_X, 4), kind="4x",
                            reason=f"todo5.md 学習率の決め方 2: 2x ({two['L_text']}) is better than 1x "
                                   f"({one['L_text']}): 4x")
            why = "diverged" if two["state"] != "complete" else f"{two['L_text']}, not better than {one['L_text']}"
            return dict(act="run", lr=times(ONE_X, "0.5"), kind="0.5x",
                        reason=f"todo5.md 学習率の決め方 2: 2x is not better than 1x ({why}): 0.5x")
    else:
        for factor, kind in BASE0:
            if kind not in by_kind:
                return dict(act="run", lr=times(opt95, factor), kind=kind,
                            reason=f"todo5.md 学習率の決め方 3: beta 0's {kind} of beta 0.95's optimum {opt95}")
        if all(by_kind[k]["state"] == "diverged" for _, k in BASE0):
            for factor, kind in FORCED0:
                if kind not in by_kind:
                    return dict(act="run", lr=times(opt95, factor), kind=kind,
                                reason=f"段階1の細かい規則: beta 0's 3x, 1.5x and 6x all diverged: {kind} of beta "
                                       f"0.95's optimum {opt95} (counted as rule 2's runs)")
            if best_of(pts) is None:
                return dict(act="consult", reason="beta 0's 3x, 1.5x, 6x, 0.75x and 0.375x all diverged: no complete "
                                                  "point (段階1の細かい規則): stop and ask")
    best = best_of(pts)
    if best is None:
        return dict(act="consult", reason="no complete point: stop and ask")
    lower, upper = neighbours(pts, best)
    common = dict(best=best["lr"], lower=lower and lower["lr"], upper=upper and upper["lr"], adds=adds,
                  sqrt_used=sqrt_used)
    if lower is not None and lower["state"] == "diverged":
        return dict(common, act="consult",
                    reason=f"rule 4: the point below the best {best['lr']} ({lower['lr']}) diverged, a shape the rules "
                           "do not expect: stop and ask")
    if lower is None or upper is None:
        side = "below" if lower is None else "above"
        if adds < MAX_ADDS:
            lr, kind = (times(best["lr"], "0.5"), "half") if lower is None else (times(best["lr"], 2), "double")
            return dict(common, act="run", lr=lr, kind=kind,
                        reason=f"rule 2: no point {side} the best {best['lr']}: {kind} its LR (run {adds + 1} of "
                               f"{MAX_ADDS})")
        return dict(common, act="fixed", optimum=best["lr"], method=f"edge_{'low' if lower is None else 'high'}",
                    marks=["edge"], reason=f"rule 2: still no point {side} the best after {MAX_ADDS} runs: the edge "
                                           f"value {best['lr']}, marked edge (端)"
                    + ("; the point above it diverged" if upper is not None and upper["state"] == "diverged" else ""))
    if upper["state"] == "diverged":
        if not sqrt_used:
            return dict(common, act="run", lr=times(best["lr"], C.sqrt2()), kind="sqrt2",
                        reason=f"rule 3: the point above the best {best['lr']} ({upper['lr']}) diverged: sqrt(2) x "
                               "the best (once per beta)")
        return dict(common, act="fixed", optimum=best["lr"], method="upper_diverged", marks=["upper_diverged"],
                    reason=f"rule 3: after the sqrt(2) run the point above the best {best['lr']} ({upper['lr']}) "
                           "diverged: the best, marked upper diverged (上側が発散)")
    par = parabola(lower, best, upper)
    if par is None:
        return dict(common, act="consult", reason="rule 5: the parabola does not open upwards: stop and ask")
    return dict(common, act="fixed", optimum=par["lr_bottom"], method="parabola", marks=[], parabola=par,
                reason=f"rule 5: both neighbours complete: the bottom of the parabola through {lower['lr']}, "
                       f"{best['lr']}, {upper['lr']} (x = log2 LR)")


def scan_beta(mu1000, runs, used, seed_points, opt95):
    """Replays one beta's runs in the order the rules give them. used collects the runs taken."""
    pts = [dict(p) for p in seed_points]
    steps = []
    res = dict(mu1000=mu1000, mu=C.mu_text(mu1000), state=None, points=pts, steps=steps, next=None, optimum=None,
               marks=[], method=None, parabola=None, reason=None, opt95_used=None if opt95 is None else str(opt95))
    while True:
        act = proposal(mu1000, pts, opt95)
        if act["act"] == "consult":
            steps.append(dict(act="consult", reason=act["reason"]))
            return dict(res, state="consult", reason=act["reason"])
        if act["act"] == "fixed":
            steps.append(dict(act="fixed", optimum=act["optimum"], reason=act["reason"]))
            return dict(res, state="fixed", optimum=act["optimum"], marks=act["marks"], method=act["method"],
                        parabola=act.get("parabola"), reason=act["reason"], best=act["best"], adds=act["adds"],
                        sqrt_used=act["sqrt_used"])
        try:
            lr = C.lr_text(act["lr"])
        except K.ToolError as e:
            return dict(res, state="consult", reason=f"{act['reason']}: {e}; stop and ask")
        if lr in {p["lr"] for p in pts}:
            return dict(res, state="consult", reason=f"{act['reason']}: LR_ref {lr} has run already; stop and ask")
        run = C.scan_run(mu1000, lr)
        e = runs.get(run)
        step = dict(act="run", lr=lr, kind=act["kind"], multiple=multiple(lr), name=run.name, reason=act["reason"],
                    state=e["state"] if e else "none", run_id=e["run_id"] if e else None)
        steps.append(step)
        used.add(run)
        if e is not None and e["state"] in ("complete", "diverged"):
            pts.append(point_of(e, act["kind"]))
            continue
        if e is not None and e["state"] == "running":
            return dict(res, state="wait", running=e["run_id"], reason=f"{e['run_id']} is running")
        if e is not None and e["state"] == "failed":
            return dict(res, state="consult",
                        reason=f"{e['run_id']} ended {e['status']}: not a divergence (段階1の細かい規則); stop and ask")
        again = f"; again after {e['trials']}" if e is not None else ""
        nxt = dict(mu1000=mu1000, mu=C.mu_text(mu1000), lr=lr, multiple=multiple(lr), kind=act["kind"],
                   name=run.name, role=run.role, batch=run.batch, K=run.K, seed=run.seed, aux=run.aux,
                   reason=act["reason"] + again, order=f"beta {C.mu_text(mu1000)}")
        return dict(res, state="next", next=nxt, reason=act["reason"] + again)


def reuse_of(opt95):
    d = Decimal(opt95)
    inside = REUSE_LOW <= d <= REUSE_HIGH
    if inside:
        why = (f"beta 0.95's rounded optimum {opt95} is within {REUSE_LOW}-{REUSE_HIGH} (0.7-1.4 x 0.018), so TODO4's "
               "four points are used as they are and the two added batches run at 0.018 moved by sqrt(kappa).")
    else:
        why = (f"beta 0.95's rounded optimum {opt95} is outside {REUSE_LOW}-{REUSE_HIGH} (0.7-1.4 x 0.018), so TODO4's "
               "four points (65,536-524,288) are measured again at the optimum moved by sqrt(kappa).")
    return dict(decision="reuse" if inside else "remeasure", low=str(REUSE_LOW), high=str(REUSE_HIGH), reason=why)


def compute(ref_point, runs):
    """The plan from beta 0.95's 1x point (todo4_ref) and read_runs' view. Pure: no clock, no file."""
    used = set()
    one = dict(ref_point, kind="1x")
    b95 = scan_beta(C.MU_WITH, runs, used, [one], None)
    if b95["state"] == "fixed":
        b0 = scan_beta(C.MU_WITHOUT, runs, used, [], Decimal(b95["optimum"]))
    else:
        b0 = dict(mu1000=C.MU_WITHOUT, mu=C.mu_text(C.MU_WITHOUT), state="not_started", points=[], steps=[], next=None,
                  optimum=None, marks=[], method=None, parabola=None,
                  reason="beta 0 starts once beta 0.95's optimum is fixed (todo5.md 学習率の決め方 3)")
    unplanned = sorted(e["run_id"] or e["run"].name for run, e in runs.items() if run not in used)
    if unplanned:
        raise PlanError(f"stage 1 runs the rules did not give exist: {unplanned}; nothing is planned (stop and ask)")
    for b in (b95, b0):
        b["points"] = sorted(b["points"], key=lambda p: Decimal(p["lr"]))
        for p in b["points"]:
            p["multiple"] = multiple(p["lr"])
    out = dict(stage=1, target=C.TARGET_TEXT, batch=C.SCAN_BATCH, K=C.SCAN_K, seed=C.SCAN_SEED, aux=C.SCAN_AUX,
               betas={"0.950": b95, "0.000": b0}, reuse=None, ratio=None, next=[], consult=[], running=[], notes=[])
    if b95["state"] == "fixed":
        out["reuse"] = reuse_of(b95["optimum"])
    if b95["state"] == "fixed" and b0["state"] == "fixed":
        with localcontext() as ctx:
            ctx.prec = 50
            out["ratio"] = format(C.lr4(Decimal(b0["optimum"]) / Decimal(b95["optimum"])), "f")
    for b in (b95, b0):
        if b["state"] == "consult":
            out["consult"].append(f"beta {b['mu']}: {b['reason']}")
        elif b["state"] == "wait":
            out["running"].append(b["running"])
        elif b["state"] == "next":
            out["next"].append(b["next"])
    if out["consult"]:
        out["next"] = []
        state = "consult"
    elif out["running"]:
        state = "wait"
    elif out["next"]:
        state = "next"
    else:
        state = "finished"
        out["notes"].append("both optima are fixed: stage 1 has ended; nothing more is started (report to the chat)")
    out["state"] = state
    return out


# ----------------------------------------------------------------------------- reading Drive and writing the plan

def plan_from_drive(drive, todo4_folder):
    ref_point, ref_rec = C.todo4_ref(todo4_folder)
    runs, others = read_runs(C.trials_by_run(drive), allow_test=K.test_mode())
    problems = premise_problems(runs, ref_rec)
    if problems:
        raise PlanError("nothing is planned (stop and ask): " + "; ".join(problems))
    res = compute(ref_point, runs)
    if others:
        res["notes"].append(f"TODO5 runs of later stages, not read by stage 1: {others}")
    res["inputs"] = dict(
        drive=str(drive), todo4_record=str(Path(todo4_folder) / C.TODO4_REF_ID / "ledger.json"),
        todo4=dict(run_id=C.TODO4_REF_ID, final_val_loss=ref_point["L_text"],
                   params_sha256=ref_rec.get("params_sha256"), data_manifest_hash=ref_rec.get("data_manifest_hash"),
                   torch=premise_of(ref_rec, "torch"), gpu_name=ref_rec.get("gpu_name"),
                   code_sha256=ref_rec.get("code_sha256")),
        premises=premises(runs, ref_rec),
        runs=[dict(name=run.name, state=e["state"], run_id=e["run_id"], status=e["status"], final_val_loss=e["L_text"],
                   trials=e["trials"], code_sha256=(e["record"] or {}).get("code_sha256"),
                   params_sha256=(e["record"] or {}).get("params_sha256"), gpu_name=(e["record"] or {}).get("gpu_name"))
              for run, e in runs.items()])
    return res


def g(x):
    return "-" if x is None else str(x)


MARK_TEXT = dict(edge="edge (端)", upper_diverged="upper diverged (上側が発散)")


def markdown(res):
    lines = [f"# exp04 TODO5 stage 1 plan, the LR search ({res.get('made_at', '-')})", "",
             f"- state: **{res['state']}**; batch {res['batch']}, K {res['K']}, seed {res['seed']}, aux rule "
             f"{res['aux']}; LR_ref = MuonH's LR at batch 524,288, 4 significant digits"]
    for key, b in res["betas"].items():
        lines += ["", f"## beta {key}: {b['state']}", ""]
        if b.get("opt95_used"):
            lines += [f"- multiples of beta 0.95's optimum {b['opt95_used']}", ""]
        lines += ["| LR_ref | x 0.018 | final val loss | end | kind | run id | GPU |", "|" + "---|" * 7]
        for p in b["points"]:
            lines.append(f"| {p['lr']} | {p['multiple']} | {g(p['L_text'])} | {p['status']} | {p['kind']} | "
                         f"{p['run_id']} | {g(p.get('gpu_name'))} |")
        if b["state"] == "fixed":
            marks = ", ".join(MARK_TEXT[m] for m in b["marks"]) or "none"
            lines.append(f"- optimum **{b['optimum']}** ({multiple(b['optimum'])} x 0.018), {b['method']}; marks: "
                         f"{marks}")
            if b.get("parabola"):
                pa = b["parabola"]
                lines.append(f"- parabola through {pa['points']} (x = log2 LR): bottom x "
                             f"{Decimal(pa['x_bottom']):.6f}, LR {Decimal(pa['lr_bottom_raw']):.6g}, rounded "
                             f"{pa['lr_bottom']}")
        if b.get("reason"):
            lines.append(f"- {b['reason']}")
    if res.get("reuse"):
        lines += ["", f"- TODO4's four points: **{res['reuse']['decision']}**. {res['reuse']['reason']}"]
    if res.get("ratio"):
        lines.append(f"- beta 0's optimum / beta 0.95's optimum: {res['ratio']}")
    lines += ["", "## next run (start takes it)"]
    lines += [f"1. {q['name']} (beta {q['mu']}, LR_ref {q['lr']} = {q['multiple']} x 0.018): {q['reason']}"
              for q in res["next"]] or ["(none)"]
    if res["consult"]:
        lines += ["", "## stop and ask"] + [f"- {c}" for c in res["consult"]]
    if res["notes"]:
        lines += ["", "## notes"] + [f"- {c}" for c in res["notes"]]
    return "\n".join(lines) + "\n"


def write(res, drive):
    """<drive>/plan/lrplan_<UTC time>.json and .md, never replacing a file. Returns the JSON path."""
    folder = C.plan_dir(drive)
    folder.mkdir(parents=True, exist_ok=True)
    name = OUT_PREFIX + res["made_at_compact"]
    paths = [folder / f"{name}.json", folder / f"{name}.md"]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise K.ToolError(f"files exist and are not replaced: {existing}; plan again a second later")
    K.drive_write(paths[0], K.json_text(res), create=True)
    K.drive_write(paths[1], markdown(res), create=True)
    return paths[0]


def make(drive, todo4_folder, write_out=True):
    now = K.utc_now()
    res = plan_from_drive(drive, todo4_folder)
    res.update(made_at=K.iso(now), made_at_compact=now.strftime("%Y%m%dT%H%M%S%fZ"), commit=None)
    try:
        res["commit"] = K.commit()
    except K.ToolError:
        pass
    path = write(res, drive) if write_out else None
    return res, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--todo4-drive")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else C.default_drive()
    todo4 = Path(args.todo4_drive) if args.todo4_drive else C.todo4_drive()
    try:
        res, path = make(drive, todo4, write_out=not args.no_write)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(markdown(res))
    if path:
        print(f"written: {path} and .md")
    return 0 if res["state"] in ("next", "wait", "finished") else 3


if __name__ == "__main__":
    sys.exit(main())
