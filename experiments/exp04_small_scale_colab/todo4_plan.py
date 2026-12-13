"""exp04 TODO4: the next runs by the rules fixed before the runs (todo/todo4.md, revision 1). numpy only (no torch).

    python -u todo4_plan.py [--drive <dir>] [--todo3-drive <dir>] [--no-write]

Input: the TODO4 records on Drive (MyDrive/optim-cbs/exp04/todo4/<run_id>/ledger.json) and the base run's TODO3 record
(MyDrive/optim-cbs/exp04/todo3/exp04-todo3-base_a1/ledger.json: batch 524,288, K = 763, complete, final val loss
3.88389, target 3.89389; anything else stops). A run (batch, K, seed) is a point when a trial of it is complete; its
loss is the final val loss as the log prints it (5 decimals), compared with the target 3.89389 in decimal arithmetic
(3.89389 itself counts as reached). A running trial makes the plan wait; an interrupted trial is planned again (its
run keeps its place); any other end (oom, nonfinite, exception, tool_error, stopped_by_user, stopped_cap, diverged)
stops its batch (revision 1 item 4 (c)). Every complete TODO4 record must have the same SHA-256 of the training code
and of the data manifest and the same torch; if not, nothing is planned.

The rules, in this order (production's: scripts/track3_sweep_plan.py's round25, Fit and next_k are imported
unchanged, and its decide is followed step by step with TODO4's values):
 1. The run that measures sigma (524,288, K = 763, seed 2) first (revision 1 item 2).
 2. Batch 524,288 (todo4.md "Kの決め方" 1, 3-5): the base run and K = 675; beta_1 is the slope of those two points; if
    beta_1 >= 0 or |beta_1| is outside 0.03-1.0, nothing is planned (stop and ask). Then the K rule.
 3. If 524,288 ends without an identified K* (censored, unidentified, unfittable, a failed run, or no K the rules
    give), nothing else starts (revision 1 item 4 (a)). While it is not final, the other batches wait.
 4. The other batches in ascending order: the first K is round25(K*(524,288) x 524,288 / b), cut to K_max(b); then
    the K rule with beta_1. A batch with a failed run stops; the others go on (item 4 (c)).
 5. When the four batches are final: if all are identified, the batch rule (r(65,536) > 0.6: 32,768; all three
    r <= 0.6: 1,048,576); if not, neither the batch rule nor the seed rule is used (item 4 (b)); a stopped batch makes
    them a question for the chat (item 4 (c)).
 6. When the knee [b, 2b] is decided: the seed rule, seed 2 at the K of the runs nearest the target above and below
    in b and 2b; a run equal to the sigma run is the sigma run (item 3).
Seed 2 runs never enter these rules (item 1): every fit here is of the base run and the seed 1 runs.
The output (also written, unless --no-write, to <drive>/plan/plan_<UTC time>.json and .md; never replaced) lists the
next runs in the order start takes them, each batch's state and every value the rules used. The same input gives the
same output (apart from the time it was made).
"""
import argparse
import math
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo4_common as C  # noqa: E402  (also puts scripts/ on sys.path, through todo1_ledger)
import track3_sweep_plan as SP  # noqa: E402  (round25, Fit, next_k and beta_rule, unchanged)

FINAL = ("identified", "unfittable", "unidentified", "censored_above", "censored_below")
PREMISES = ("code_sha256", "data_manifest_hash", "torch")
OUT_PREFIX = "plan_"


class PlanError(K.ToolError):
    pass


# ----------------------------------------------------------------------------- the inputs

def premise_of(rec, key):
    return (rec.get("software") or {}).get("torch") if key == "torch" else rec.get(key)


def read_runs(trials, allow_test):
    """{Run: dict(state, run_id, status, L_text, record)} from trials_by_run's view; PlanError on what stops the plan.
    state: complete (a point), running, retry (only interrupted trials, or failed starts), failed (a stop status)."""
    out, problems = {}, []
    for run, items in trials.items():
        recs = [(a, rid, rec) for a, rid, rec in items if rec is not None]
        for _, rid, rec in recs:
            if rec.get("test_mode") and not allow_test:
                problems.append(f"{rid} is a test record (test_mode)")
            if rec.get("status") not in C.STATUSES:
                problems.append(f"{rid} has an unknown status {rec.get('status')!r}")
        complete = [(rid, rec) for _, rid, rec in recs if rec.get("status") == "complete"]
        if len(complete) > 1:
            problems.append(f"{run.name} has more than one complete trial: {[r for r, _ in complete]}")
        bad = run.problems()
        if bad:
            problems.append(f"{run.name}: " + "; ".join(bad))
        entry = dict(run=run, run_id=None, status=None, L_text=None, record=None, state="retry",
                     trials=[rid for _, rid, _ in items])
        if complete:
            rid, rec = complete[0]
            d = C.T3.finite_decimal(rec.get("final_val_loss_text"))
            if d is None:
                problems.append(f"{rid}: final_val_loss_text {rec.get('final_val_loss_text')!r} is not a number")
            entry.update(state="complete", run_id=rid, status="complete", L_text=rec.get("final_val_loss_text"),
                         record=rec)
        elif recs:
            _, rid, rec = recs[-1]
            st = rec.get("status")
            entry.update(run_id=rid, status=st, record=rec)
            if st == "running":
                entry["state"] = "running"
            elif st in C.STOP_BATCH:
                entry["state"] = "failed"
        out[run] = entry
    done = [e["record"] for e in out.values() if e["state"] == "complete"]
    for key in PREMISES:
        values = sorted({str(premise_of(r, key)) for r in done})
        if len(values) > 1:
            problems.append(f"the complete TODO4 records differ in {key}: {values}")
    if problems:
        raise PlanError("nothing is planned (stop and ask): " + "; ".join(problems))
    return out


def point(entry):
    run = entry["run"]
    d = Decimal(entry["L_text"])
    return dict(batch=run.batch, K=run.K, seed=run.seed, role=run.role, run_id=entry["run_id"], L_text=entry["L_text"],
                L=float(d), Ld=d, new=True)


def base_entry(base):
    d = Decimal(base["L_text"])
    return dict(base, L=float(d), Ld=d)


# ----------------------------------------------------------------------------- the K rule of one batch

def fit_of(points):
    return SP.Fit([p["K"] for p in points], [p["L"] for p in points])


def fit_values(fit, sigma=C.SIGMA):
    iv = fit.fieller(target=float(C.TARGET), sigma=sigma, z=C.Z)
    return dict(n=fit.n, alpha=fit.alpha, beta=fit.beta, kstar=fit.kstar(float(C.TARGET)),
                kstar_low=iv[0] if iv else None, kstar_high=iv[1] if iv else None, bounded=iv is not None,
                sigma=sigma)


def first_k(batch, kstar_ref):
    """todo4.md "Kの決め方" 2: K*(524,288)'s tokens over the batch, round25, cut to K_max(b)."""
    return min(SP.round25(Fraction(kstar_ref) * C.REF_BATCH / batch), C.k_max(batch))


def blank():
    return dict(state=None, rule=None, next_k=None, beta=None, beta_reason=None, k_ref=None, l_ref=None, l_aim=None,
                k_formula=None, fit=None, reason=None)


def decide(batch, points, kmax, beta1, kstar_ref):
    """todo4.md "Kの決め方" 2-5 for one batch (production's decide, TODO4's values); points: the base run (524,288)
    and the batch's seed 1 runs."""
    n_new = sum(p["new"] for p in points)
    out = blank()
    if not points:
        k = first_k(batch, kstar_ref)
        return dict(out, state="next", next_k=k,
                    rule=f"2: no run yet: round25(K*(524,288) {kstar_ref} x 524,288 / {batch}), at most K_max {kmax}")
    ks = sorted({p["K"] for p in points})
    upper = [p for p in points if p["Ld"] > C.TARGET]
    lower = [p for p in points if p["Ld"] <= C.TARGET]
    if len(ks) == 1:
        mean = sum((p["Ld"] for p in points), Decimal(0)) / len(points)
        side = [dict(points[0], L=float(mean), Ld=mean)]  # one K on both sides: the mean sets the side
        return one_side(out, side, ks, n_new, kmax, beta1, mean > C.TARGET)
    if upper and lower:
        return both_sides(out, points, upper, lower, ks, n_new, kmax, beta1)
    return one_side(out, points, ks, n_new, kmax, beta1, bool(upper))


def aim(out, points, ref, l_aim, ks, kmax, beta1, rule):
    beta, why = SP.beta_rule([dict(K=p["K"], L=p["L"]) for p in points], dict(value=beta1))
    k, raw, note = SP.next_k(ref["K"], ref["L"], float(l_aim), beta, kmax, ks)
    out = dict(out, rule=rule, beta=beta, beta_reason=why, k_ref=ref["K"], l_ref=ref["L_text"], l_aim=str(l_aim),
               k_formula=raw)
    if k is None:
        return dict(out, state="cannot_plan", reason=note)
    return dict(out, state="next", next_k=k)


def one_side(out, points, ks, n_new, kmax, beta1, above):
    t = C.TARGET_TEXT
    if above and kmax in ks:  # K_max has run and is still above the target: not reached
        return dict(out, state="censored_above", rule=f"5: above {t} only with a run at K_max: K* > K_max {kmax}")
    if n_new < C.MAX_NEW:
        ref = min(points, key=lambda p: (abs(p["Ld"] - C.TARGET), p["K"]))
        l_aim = C.TARGET - C.MARGIN if above else C.TARGET + C.MARGIN
        return aim(out, points, ref, l_aim, ks, kmax, beta1,
                   f"3: {'above' if above else 'at or below'} {t} only, {n_new} new runs: towards {l_aim}")
    if above:
        if n_new == C.MAX_NEW and kmax not in ks:
            return dict(out, state="next", next_k=kmax, rule=f"5: {C.MAX_NEW} new runs above {t} only: K_max")
        return dict(out, state="censored_above", rule=f"5: above {t} only after K_max: K* > K_max {kmax}")
    if n_new == C.MAX_NEW:
        half = SP.round25(Fraction(ks[0], 2))
        if half >= ks[0]:
            return dict(out, state="cannot_plan", rule=f"5: {C.MAX_NEW} new runs at or below {t} only",
                        reason=f"round25 of half the smallest K {ks[0]} is {half}, not below it")
        return dict(out, state="next", next_k=half,
                    rule=f"5: {C.MAX_NEW} new runs at or below {t} only: half the smallest K")
    return dict(out, state="censored_below", rule=f"5: at or below {t} only after the half: K* < {ks[0]}")


def both_sides(out, points, upper, lower, ks, n_new, kmax, beta1):
    fit = fit_of(points)
    out = dict(out, fit=fit_values(fit))
    if fit.beta >= 0:
        return dict(out, state="unfittable", rule=f"4: both sides, beta {fit.beta} >= 0")
    if out["fit"]["bounded"]:
        return dict(out, state="identified", rule="4: both sides, the Fieller interval (sigma 0.0013) is bounded")
    if n_new >= C.MAX_NEW:
        return dict(out, state="unidentified", rule=f"5: both sides, not bounded after {n_new} new runs")
    up, lo = max(upper, key=lambda p: p["Ld"]), min(lower, key=lambda p: p["Ld"])
    if abs(up["Ld"] - C.TARGET) < abs(lo["Ld"] - C.TARGET):
        ref, l_aim = up, C.TARGET + C.MARGIN2
    else:
        ref, l_aim = lo, C.TARGET - C.MARGIN2
    return aim(out, points, ref, l_aim, ks, kmax, beta1,
               f"4: both sides, not bounded, {n_new} new runs: one more beyond the outer point nearer {C.TARGET_TEXT}")


# ----------------------------------------------------------------------------- the knee

def knee(kstars, batches):
    """todo4.md "実測の折れ目": r(b) = K*(2b) / K*(b) for each doubling inside batches, and the first [b, 2b] from the
    small side with r(b) > 0.6. kstars: {batch: K* or None (not identified)}. Decided only when every batch is
    identified; otherwise the r that can be computed are listed (what is known)."""
    bs = sorted(batches)
    ratios = []
    for b in bs:
        if 2 * b in bs:
            a, c = kstars.get(b), kstars.get(2 * b)
            ratios.append(dict(b=b, r=None if a is None or c is None else c / a))
    out = dict(batches=bs, ratios=ratios, decided=False, low=None, high=None, reason=None)
    missing = [b for b in bs if kstars.get(b) is None]
    if missing:
        return dict(out, reason=f"not identified: {missing}; the knee is not decided (what is known: the ratios)")
    first = next((x for x in ratios if x["r"] > C.KNEE_RATIO), None)
    if first is None:
        return dict(out, reason=f"r <= {C.KNEE_RATIO} at every doubling: the knee is above {bs[-1]}")
    return dict(out, decided=True, low=first["b"], high=2 * first["b"],
                reason=f"r({first['b']}) = {first['r']} > {C.KNEE_RATIO}, the first from the small side")


def nearest(points, above):
    """The run nearest the target on one side (the smaller K on a tie)."""
    side = [p for p in points if (p["Ld"] > C.TARGET) == above]
    return min(side, key=lambda p: (abs(p["Ld"] - C.TARGET), p["K"])) if side else None


# ----------------------------------------------------------------------------- the plan

def compute(base, runs):
    """The plan from the base point (base_point) and read_runs' view. Pure: no clock, no file."""
    P = {b: [] for b in C.BATCHES}
    P[C.REF_BATCH].append(base_entry(base))
    # failed: the failed runs of the K rule (seed 1) and the sigma run, which stop their batch's K rule; failed_rep:
    # those of the seed rule, which stop that batch's seed runs (seed 2 runs never enter the K rule, item 1)
    failed, failed_rep, running = {b: [] for b in C.BATCHES}, {b: [] for b in C.BATCHES}, []
    for run, e in runs.items():
        if run.batch not in C.BATCHES:
            raise PlanError(f"{run.name}: batch {run.batch} is not one of todo4.md's")
        if e["state"] == "running":
            running.append(e["run_id"])
        elif e["state"] == "failed":
            (failed_rep if run.role == "seedrep" else failed)[run.batch].append(f"{e['run_id']} ended {e['status']}")
        elif e["state"] == "complete" and run.seed == C.SEED_RULE:
            P[run.batch].append(point(e))
    for ps in P.values():
        ps.sort(key=lambda p: (p["K"], p["run_id"]))
    running_batch = {runs_by_id(runs, rid).batch for rid in running}
    out = dict(target=C.TARGET_TEXT, base=dict(base), batches={}, beta1=None, extra=None, knee=None, seed_rule=None,
               next=[], consult=[], running=running, notes=[])
    queue = []

    def entry_state(run):
        e = runs.get(run)
        return e["state"] if e else "none"

    def add(run, reason, why_order):
        queue.append(dict(batch=run.batch, K=run.K, seed=run.seed, role=run.role, name=run.name, reason=reason,
                          order=why_order))

    def batch_out(b, d=None, **kw):
        res = dict(blank() if d is None else d, batch=b, kmax=C.k_max(b), failed=failed[b],
                   points=[dict(K=p["K"], L=p["L_text"], run_id=p["run_id"], seed=p["seed"]) for p in P[b]],
                   n_new=sum(p["new"] for p in P[b]))
        res.update(kw)
        out["batches"][str(b)] = res
        return res

    # 1. the run that measures sigma
    sigma = C.Run(*C.SIGMA_KEY)
    s_state = entry_state(sigma)
    out["sigma"] = dict(name=sigma.name, state=s_state)
    if s_state not in ("complete", "failed"):
        if s_state != "running":
            add(sigma, "revision 1 item 2: the run that measures sigma is TODO4's first run", "sigma first")
        return finish(out, queue, running, stop="the sigma run first (revision 1 item 2)")

    # 2. batch 524,288
    b = C.REF_BATCH
    kmax = C.k_max(b)
    if failed[b]:
        batch_out(b, state="stopped", reason="a failed run: " + "; ".join(failed[b]))
        out["consult"].append(f"batch {b} has a failed run ({'; '.join(failed[b])}): no other batch starts "
                              "(revision 1 item 4 (a) and (c)); stop and ask")
        return finish(out, queue, running)
    second = [p for p in P[b] if p["new"] and p["K"] == C.K_SECOND]
    if not second:
        if b in running_batch:
            batch_out(b, state="wait", reason="a run of this batch is running")
            return finish(out, queue, running)
        batch_out(b, state="next", next_k=C.K_SECOND, rule="1: batch 524,288's first new run, K = 675")
        add(C.Run(b, C.K_SECOND, C.SEED_RULE), "todo4.md 'Kの決め方' 1: K = 675", "524,288 first")
        return finish(out, queue, running)
    two = [base_entry(base), second[0]]
    raw = fit_of(two).beta
    lo, hi = C.BETA1_RANGE
    ok = raw < 0 and lo <= abs(raw) <= hi
    out["beta1"] = dict(value=raw, points=[dict(K=p["K"], L=p["L_text"], run_id=p["run_id"]) for p in two],
                        in_range=ok, range=[lo, hi])
    if not ok:
        out["consult"].append(f"beta_1 = {raw}: it must be negative with |beta_1| in {lo}-{hi} (todo4.md "
                              "'Kの決め方' 1); nothing is planned; stop and ask")
        batch_out(b, state="consult", reason="beta_1 out of range")
        return finish(out, [], running, nothing=True)
    beta1 = raw
    if b in running_batch:
        batch_out(b, state="wait", reason="a run of this batch is running")
        return finish(out, queue, running)
    d = decide(b, P[b], kmax, beta1, None)
    res = batch_out(b, d)
    if d["state"] == "next":
        add(C.Run(b, d["next_k"], C.SEED_RULE), d["rule"], "524,288 first")
        return finish(out, queue, running)
    if d["state"] != "identified":
        out["consult"].append(f"batch 524,288 ended {d['state']} ({d.get('rule')}; {d.get('reason')}): no other "
                              "batch starts (revision 1 item 4 (a)); stop and ask")
        return finish(out, queue, running)
    kstar_ref = res["fit"]["kstar"]

    # 4. the other batches of the four, ascending
    def one_batch(bb):
        if failed[bb]:
            return batch_out(bb, state="stopped", reason="a failed run: " + "; ".join(failed[bb]))
        if bb in running_batch:
            return batch_out(bb, state="wait", reason="a run of this batch is running")
        dd = decide(bb, P[bb], C.k_max(bb), beta1, kstar_ref)
        r = batch_out(bb, dd)
        if dd["state"] == "next":
            add(C.Run(bb, dd["next_k"], C.SEED_RULE), dd["rule"], "other batches ascending")
        elif dd["state"] == "cannot_plan":
            out["consult"].append(f"batch {bb}: the rules give no K ({dd['reason']}); stop and ask")
        return r

    states = {b: res}
    for bb in (65536, 131072, 262144):
        states[bb] = one_batch(bb)
    main_states = {x: states[x]["state"] for x in C.MAIN}
    stopped = [x for x, s in main_states.items() if s in ("stopped", "cannot_plan")]
    for x, s in main_states.items():
        if s == "stopped":
            out["consult"].append(f"batch {x} stopped ({states[x]['reason']}); the other batches go on; the batch "
                                  "rule and the seed rule depend on it: stop and ask (revision 1 item 4 (c))")

    # 5. the batch rule
    kst = {x: (states[x]["fit"] or {}).get("kstar") if main_states[x] == "identified" else None for x in C.MAIN}
    if stopped:
        extra = dict(state="consult", reason=f"batches {stopped} stopped or cannot be planned")
    elif not all(s in FINAL for s in main_states.values()):
        extra = dict(state="not_decided", reason="not every batch of the four is final yet")
    elif not all(s == "identified" for s in main_states.values()):
        extra = dict(state="not_used", reason="not every batch of the four is identified: neither the batch rule "
                     "nor the seed rule is used; the knee is not decided (revision 1 item 4 (b))")
    else:
        r = {x: kst[2 * x] / kst[x] for x in (65536, 131072, 262144)}
        if r[65536] > C.KNEE_RATIO:
            extra = dict(state="add", batch=C.EXTRA_LOW, ratios=r, reason=f"r(65,536) = {r[65536]} > 0.6")
        elif all(v <= C.KNEE_RATIO for v in r.values()):
            extra = dict(state="add", batch=C.EXTRA_HIGH, ratios=r, reason="r(65,536), r(131,072), r(262,144) <= 0.6")
        else:
            extra = dict(state="none", ratios=r, reason="the knee is inside 65,536-524,288: no batch is added")
    out["extra"] = extra
    for x in (C.EXTRA_LOW, C.EXTRA_HIGH):
        has = [e["run_id"] for r_, e in runs.items() if r_.batch == x]
        if has and not (extra["state"] == "add" and extra["batch"] == x):
            raise PlanError(f"runs of batch {x} exist ({has}) but the batch rule did not add it; stop and ask")
    if extra["state"] in ("consult", "not_decided", "not_used"):
        if extra["state"] == "not_used":
            out["knee"] = knee(kst, C.MAIN)
        return finish(out, queue, running)
    batches = list(C.MAIN)
    if extra["state"] == "add":
        xb = extra["batch"]
        states[xb] = one_batch(xb)
        batches.append(xb)
        xs = states[xb]["state"]
        if xs in ("stopped", "cannot_plan"):
            out["consult"].append(f"the added batch {xb} stopped or cannot be planned: the seed rule depends on it; "
                                  "stop and ask (revision 1 item 4 (c))")
            return finish(out, queue, running)
        if xs not in FINAL:
            return finish(out, queue, running)
        kst[xb] = (states[xb]["fit"] or {}).get("kstar") if xs == "identified" else None

    # 6. the knee and the seed rule
    kn = knee(kst, batches)
    out["knee"] = kn
    if not kn["decided"]:
        out["seed_rule"] = dict(state="not_used", reason=kn["reason"])
        return finish(out, queue, running)
    picks, reused = [], []
    for bb in (kn["low"], kn["high"]):
        for above in (True, False):
            p = nearest(P[bb], above)
            run = C.Run(bb, p["K"], C.SEED_REP)
            picks.append(dict(batch=bb, K=p["K"], side="above" if above else "at or below", from_run=p["run_id"],
                              name=run.name, sigma_run=run.key == C.SIGMA_KEY))
            if run.key == C.SIGMA_KEY:
                reused.append(run.name)
    seed_runs = [C.Run(x["batch"], x["K"], C.SEED_REP) for x in picks if not x["sigma_run"]]
    seed_runs = sorted(set(seed_runs), key=lambda r: r.key)
    states_seed = {}
    for bb in sorted({r.batch for r in seed_runs}):
        if failed_rep[bb]:
            out["consult"].append(f"a seed rule run of batch {bb} failed ({'; '.join(failed_rep[bb])}): that batch's "
                                  "seed runs stop, the other batch's go on; stop and ask (revision 1 item 4 (c))")
    for run in seed_runs:
        st = entry_state(run)
        states_seed[run.name] = st
        if st not in ("complete", "running", "failed") and not failed_rep[run.batch] \
                and run.batch not in running_batch:
            add(run, f"the seed rule: knee [{kn['low']}, {kn['high']}], seed 2 at the K of a run nearest the target",
                "seed runs last")
    why = "revision 1 item 3: a run equal to the sigma run is the sigma run" if reused else None
    out["seed_rule"] = dict(state="used", picks=picks, sigma_run_used_for=reused, runs=states_seed, reason=why)
    return finish(out, queue, running)


def runs_by_id(runs, rid):
    for run, e in runs.items():
        if e["run_id"] == rid:
            return run
    raise PlanError(f"{rid} not found")


def finish(out, queue, running, stop=None, nothing=False):
    """The next runs in start's order, and the overall state: next, wait (a run is running), consult or finished."""
    out["next"] = [] if nothing or running else queue
    if stop:
        out["notes"].append(stop)
    if out["next"]:
        state = "next"
    elif running:
        state = "wait"
        out["notes"].append(f"running: {running}; the next run is planned after it ends"
                            + (f" (planned now, not started: {[q['name'] for q in queue]})" if queue else ""))
    elif out["consult"]:
        state = "consult"
    else:
        state = "finished"
    out["state"] = state
    return out


# ----------------------------------------------------------------------------- reading Drive and writing the plan

def plan_from_drive(drive, todo3_folder):
    base, base_rec = C.base_point(todo3_folder)
    runs = read_runs(C.trials_by_run(drive), allow_test=K.test_mode())
    res = compute(base, runs)
    res["inputs"] = dict(
        drive=str(drive), base_record=str(Path(todo3_folder) / C.BASE_RUN_ID / "ledger.json"),
        base_code_sha256=base_rec.get("code_sha256"),
        runs=[dict(name=run.name, state=e["state"], run_id=e["run_id"], status=e["status"], final_val_loss=e["L_text"],
                   trials=e["trials"], code_sha256=(e["record"] or {}).get("code_sha256"),
                   data_manifest_hash=(e["record"] or {}).get("data_manifest_hash"),
                   torch=premise_of(e["record"] or {}, "torch"), gpu_name=(e["record"] or {}).get("gpu_name"))
              for run, e in runs.items()])
    return res


def premises(runs_view):
    """{key: value} that every complete TODO4 record shares (the start compares the run it is about to make)."""
    out = {}
    for e in runs_view.values():
        if e["state"] == "complete":
            for key in PREMISES:
                out[key] = premise_of(e["record"], key)
    return out


def g(x):
    return "-" if x is None else (f"{x:.6g}" if isinstance(x, float) else str(x))


def markdown(res):
    lines = [f"# exp04 TODO4 plan ({res.get('made_at', '-')})", "",
             f"- state: **{res['state']}**; target val loss {res['target']}",
             f"- sigma run ({res.get('sigma', {}).get('name')}): {res.get('sigma', {}).get('state')}"]
    if res.get("beta1"):
        b1 = res["beta1"]
        lines.append(f"- beta_1 = {g(b1['value'])} (from {[p['run_id'] for p in b1['points']]}), in range "
                     f"{b1['range']}: {b1['in_range']}")
    lines += ["", "| batch | state | points (K: L) | n new | K_max | rule | beta | K_ref | L_ref | L_aim | formula | "
              "next K | K* | interval (sigma 0.0013) |", "|" + "---|" * 14]
    for b, x in sorted(res["batches"].items(), key=lambda kv: int(kv[0])):
        f = x.get("fit") or {}
        pts = ", ".join(f"{p['K']}: {p['L']}" for p in x["points"])
        lines.append(f"| {b} | {x['state']} | {pts or '-'} | {x['n_new']} | {x['kmax']} | {x.get('rule') or '-'} | "
                     f"{g(x.get('beta'))} | {g(x.get('k_ref'))} | {g(x.get('l_ref'))} | {g(x.get('l_aim'))} | "
                     f"{g(x.get('k_formula'))} | {g(x.get('next_k'))} | {g(f.get('kstar'))} | "
                     f"{g(f.get('kstar_low'))}-{g(f.get('kstar_high'))} |")
    if res.get("extra"):
        lines += ["", f"- batch rule: {res['extra']['state']} ({res['extra']['reason']})"]
    if res.get("knee"):
        kn = res["knee"]
        where = f"[{kn['low']}, {kn['high']}]" if kn["decided"] else "not decided"
        lines.append(f"- knee (base run and seed 1 runs): {where} ({kn['reason']}); r: "
                     + ", ".join(f"r({x['b']}) = {g(x['r'])}" for x in kn["ratios"]))
    if res.get("seed_rule"):
        sr = res["seed_rule"]
        lines.append(f"- seed rule: {sr['state']}" + (f"; picks {[p['name'] for p in sr['picks']]}"
                                                      if sr.get("picks") else ""))
    lines += ["", "## next runs (start takes the first)"]
    lines += [f"{i}. {q['name']} ({q['role']}): {q['reason']}" for i, q in enumerate(res["next"], 1)] or ["(none)"]
    if res["consult"]:
        lines += ["", "## stop and ask"] + [f"- {c}" for c in res["consult"]]
    if res["notes"]:
        lines += ["", "## notes"] + [f"- {c}" for c in res["notes"]]
    return "\n".join(lines) + "\n"


def write(res, drive):
    """<drive>/plan/plan_<UTC time>.json and .md, never replacing a file. Returns the JSON path."""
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


def make(drive, todo3_folder, write_out=True):
    now = K.utc_now()
    res = plan_from_drive(drive, todo3_folder)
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
    ap.add_argument("--todo3-drive")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else C.default_drive()
    todo3 = Path(args.todo3_drive) if args.todo3_drive else C.todo3_drive()
    try:
        res, path = make(drive, todo3, write_out=not args.no_write)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(markdown(res))
    if path:
        print(f"written: {path} and .md")
    return 0 if res["state"] in ("next", "wait", "finished") else 3


if __name__ == "__main__":
    sys.exit(main())
