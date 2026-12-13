"""The results of exp04 TODO4 (todo/todo4.md, revision 1): K* per batch, the knee, and the base run's interval means.
No torch.

    python -u exp04_todo4_check.py [--drive <dir>] [--todo3-drive <dir>] [--out <dir>]

Reads the TODO4 records on Drive (or, on the Mac, a copy of the Drive folder) and the base run's TODO3 folder (its
record, its log and cbs_train.jsonl), and writes <out>/todo4_sweep_<UTC time>.json and .md (default <drive>/check;
an earlier output is never replaced), then prints the Markdown.
- The plan's state (todo4_plan.compute on the same records): the check can be run before the plan is finished; the
  values then say so.
- Two fits per batch, L = alpha + beta ln K by least squares (todo4.md "当てはめ"): before seed 2 (the base run and the
  seed 1 runs; the fit the rules used) and with seed 2 (every run; revision 1 item 1: the main one). K* =
  exp((3.89389 - alpha) / beta), not rounded; the Fieller 95% interval with sigma 0.0013 and with sigma-hat; tokens
  to target K* x batch. A batch whose rule ended censored keeps that state (K* > K_max, or K* < its smallest K).
- sigma-hat: the pairs of runs at the same batch and K with different seeds (the sigma run with the base run, each
  seed rule run with the seed 1 run it repeats): sqrt(mean of the squared differences) / sqrt(2).
- r(b) = K*(2b) / K*(b) and the knee, the first [b, 2b] from the small side with r(b) > 0.6, for both fits.
- The base run's s_hit (the first val step with a val loss <= 3.89389, as its log prints it), and over the estimate
  points with step <= s_hit and MuonH's LR multiplier >= 0.1 (revision 1 item 5) the mean of the estimate without the
  momentum correction (B_core) and with it (B_muonh), for the denominators up (main) and lo; a point whose value is
  null (denominator <= 0) makes that mean unbounded (decision 70), and the mean without it is listed with the number
  left out; the mean without the LR exclusion is listed too.
The comparison of the estimates with the knee and the figure are implemented after todo4.md revision 2 is approved.
"""
import argparse
import math
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402  (stamp)
import exp04_todo3_check as CHK3  # noqa: E402  (the estimate points of the base run, unchanged)
import todo4_common as C  # noqa: E402
import todo4_plan as PL  # noqa: E402

OUT_PREFIX = "todo4_sweep_"
KINDS = (("core", "b_core_tokens"), ("muonh", "b_muonh_tokens"))
DENOMS = ("up", "lo")


# ----------------------------------------------------------------------------- the fits

def fit_block(points, plan_state, sigma_hat):
    """The fit of one batch's points, read by todo4.md's rules (the rules' state where one side only)."""
    out = dict(n=len(points), points=[dict(K=p["K"], L=p["L_text"], seed=p["seed"], run_id=p["run_id"])
                                      for p in points], state=plan_state, kstar=None, alpha=None, beta=None,
               interval_0013=None, interval_sigma_hat=None)
    ks = {p["K"] for p in points}
    upper = [p for p in points if p["Ld"] > C.TARGET]
    lower = [p for p in points if p["Ld"] <= C.TARGET]
    if len(ks) < 2 or not (upper and lower):
        return out
    fit = PL.fit_of(points)
    v = PL.fit_values(fit)
    out.update(alpha=fit.alpha, beta=fit.beta)
    if fit.beta >= 0:
        return dict(out, state="unfittable")
    out.update(kstar=v["kstar"], interval_0013=[v["kstar_low"], v["kstar_high"]] if v["bounded"] else None)
    if sigma_hat:
        w = PL.fit_values(fit, sigma=sigma_hat)
        out["interval_sigma_hat"] = [w["kstar_low"], w["kstar_high"]] if w["bounded"] else None
    out["state"] = "identified" if v["bounded"] else ("unidentified" if plan_state in PL.FINAL else plan_state)
    return out


def sigma_hat(points_by_batch, seed2):
    """sigma-hat from the pairs of the same batch and K (todo4.md "当てはめ"): the seed 2 run and the run with the
    other seed (the base run for the sigma run, else the seed 1 run)."""
    pairs = []
    for p2 in seed2:
        mate = [p for p in points_by_batch[p2["batch"]] if p["K"] == p2["K"]]
        if mate:
            d = p2["Ld"] - mate[0]["Ld"]
            pairs.append(dict(batch=p2["batch"], K=p2["K"], seed2=p2["run_id"], other=mate[0]["run_id"], d=str(d)))
    if not pairs:
        return None, pairs
    msq = sum(float(Decimal(x["d"])) ** 2 for x in pairs) / len(pairs)
    return math.sqrt(msq) / math.sqrt(2), pairs


# ----------------------------------------------------------------------------- the estimates of the base run

def s_hit(todo3_run_folder):
    """The first val step of the base run whose val loss as printed is <= 3.89389, and the val texts."""
    texts = C.T3.val_texts(todo3_run_folder)
    hit = next((s for s, _, v in texts if C.T3.finite_decimal(v) is not None and Decimal(v) <= C.TARGET), None)
    return hit, [[s, v] for s, _, v in texts]


def mean_of(values):
    """(mean, unbounded, mean without the nulls, number of nulls) of one denominator's values (decision 70)."""
    nulls = sum(v is None for v in values)
    have = [v for v in values if v is not None]
    rest = sum(have) / len(have) if have else None
    return dict(mean=None if nulls else rest, unbounded=bool(nulls), mean_without_null=rest, n_null=nulls,
                n=len(values))


def estimate_means(todo3_run_folder, hit):
    """The interval means over the points with step <= s_hit, with and without the LR exclusion."""
    run = C.T3.BY_NAME["base"]
    pts = CHK3.estimate_points(todo3_run_folder, run)["points"]
    rows, window, excluded_lr, invalid = [], [], [], []
    for p in pts:
        row = dict(step=p["step"], tokens=p["step"] * C.REF_BATCH, lr_mult=p["lr_mult"], status=p["status"],
                   valid=p["valid"])
        for kind, key in KINDS:
            for d in DENOMS:
                row[f"{kind}_{d}"] = ((p.get("forms") or {}).get(d) or {}).get(key)
        rows.append(row)
        if hit is None or p["step"] > hit:
            continue
        if not p["valid"]:
            invalid.append(dict(step=p["step"], why=p["why"]))
            continue
        if p["lr_mult"] is None or p["lr_mult"] < C.LR_FLOOR:
            excluded_lr.append(row)
        window.append(row)
    used = [r for r in window if r not in excluded_lr]
    means = {f"{kind}_{d}": mean_of([r[f"{kind}_{d}"] for r in used]) for kind, _ in KINDS for d in DENOMS}
    all_means = {f"{kind}_{d}": mean_of([r[f"{kind}_{d}"] for r in window]) for kind, _ in KINDS for d in DENOMS}
    return dict(points=rows, used_steps=[r["step"] for r in used], excluded_lr=[r["step"] for r in excluded_lr],
                invalid=invalid, means=means, means_without_lr_exclusion=all_means)


# ----------------------------------------------------------------------------- the check

def check(drive, todo3):
    base, base_rec = C.base_point(todo3)
    runs = PL.read_runs(C.trials_by_run(drive), allow_test=K.test_mode())
    plan = PL.compute(base, runs)
    P = {b: [] for b in C.BATCHES}
    P[C.REF_BATCH].append(PL.base_entry(base))
    seed2 = []
    run_rows = []
    for run, e in runs.items():
        rec = e["record"] or {}
        run_rows.append(dict(name=run.name, role=run.role, batch=run.batch, K=run.K, seed=run.seed, state=e["state"],
                             run_id=e["run_id"], status=e["status"], final_val_loss=e["L_text"],
                             reached=rec.get("reached_target"), gpu_name=rec.get("gpu_name"),
                             params_sha256=rec.get("params_sha256"), elapsed_s=rec.get("elapsed_s"),
                             tokens=run.end_tokens, trials=e["trials"]))
        if e["state"] != "complete":
            continue
        (P[run.batch] if run.seed == C.SEED_RULE else seed2).append(PL.point(e))
    for ps in P.values():
        ps.sort(key=lambda p: (p["K"], p["run_id"]))
    s_hat, pairs = sigma_hat(P, seed2)
    batches = {}
    for b in C.BATCHES:
        F = sorted(P[b] + [p for p in seed2 if p["batch"] == b], key=lambda p: (p["K"], p["run_id"]))
        if not F:
            continue
        rule = (plan["batches"].get(str(b)) or {})
        state = rule.get("state")
        before, after = fit_block(P[b], state, s_hat), fit_block(F, state, s_hat)
        for x in (before, after):
            x["tokens"] = None if x["kstar"] is None else x["kstar"] * b
        ks = sorted({p["K"] for p in P[b]})
        batches[str(b)] = dict(batch=b, rule_state=state, kmax=C.k_max(b), smallest_k=ks[0] if ks else None,
                               before_seed2=before, with_seed2=after)
    extra = plan.get("extra") or {}
    in_set = list(C.MAIN) + ([extra["batch"]] if extra.get("state") == "add" else [])

    def knee_of(which):
        kst = {b: (batches.get(str(b)) or {}).get(which, {}).get("kstar")
               if (batches.get(str(b)) or {}).get(which, {}).get("state") == "identified" else None for b in in_set}
        return PL.knee(kst, in_set)
    knee_main, knee_ref = knee_of("with_seed2"), knee_of("before_seed2")
    folder = Path(todo3) / C.BASE_RUN_ID
    hit, texts = s_hit(folder)
    est = estimate_means(folder, hit)
    return dict(
        made_at=K.iso(), commit=safe_commit(), drive=str(drive), todo3_folder=str(folder), target=C.TARGET_TEXT,
        plan_state=plan["state"], plan_consult=plan["consult"], extra=plan.get("extra"), runs=run_rows,
        sigma_hat=s_hat, sigma_pairs=pairs, batches=batches, batches_in_knee=in_set,
        knee=knee_main, knee_before_seed2=knee_ref, base_run=dict(run_id=C.BASE_RUN_ID, val=texts, s_hit=hit,
                                                                  s_hit_tokens=None if hit is None else
                                                                  hit * C.REF_BATCH),
        estimates=est, gpus=sorted({r["gpu_name"] for r in run_rows if r["gpu_name"]}))


def safe_commit():
    try:
        return K.commit()
    except K.ToolError:
        return None


# ----------------------------------------------------------------------------- Markdown

def g(x, digits=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{digits}g}" if abs(x) < 1e5 else f"{x:,.0f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def iv(x):
    return "unbounded" if x is None else f"{g(x[0])}-{g(x[1])}"


def markdown(res):
    lines = [f"# exp04 TODO4: steps to the target val loss {res['target']} ({res['made_at']})", "",
             f"- commit {res['commit']}; plan state **{res['plan_state']}**"
             + (f"; stop and ask: {res['plan_consult']}" if res["plan_consult"] else ""),
             f"- GPUs: {', '.join(res['gpus']) or '-'}",
             f"- sigma-hat: {g(res['sigma_hat'])} from {len(res['sigma_pairs'])} pairs "
             + ", ".join(f"{p['batch']} K {p['K']}: {p['d']}" for p in res["sigma_pairs"]), "",
             "## runs", "", "| run | role | final val loss | reached | GPU | params SHA-256 | elapsed s | trials |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res["runs"]:
        lines.append(f"| {r['name']} | {r['role']} | {r['final_val_loss'] or r['state']} | {r['reached']} | "
                     f"{r['gpu_name']} | {(r['params_sha256'] or '-')[:12]} | {g(r['elapsed_s'])} | "
                     f"{', '.join(r['trials'])} |")
    lines += ["", "## K* per batch", "",
              "| batch | rule state | fit | n | state | K* | 95% (0.0013) | 95% (sigma-hat) | tokens to target |",
              "|---|---|---|---|---|---|---|---|---|"]
    for b, x in sorted(res["batches"].items(), key=lambda kv: int(kv[0])):
        for name, f in (("before seed 2", x["before_seed2"]), ("with seed 2", x["with_seed2"])):
            lines.append(f"| {b} | {x['rule_state']} | {name} | {f['n']} | {f['state']} | {g(f['kstar'])} | "
                         f"{iv(f['interval_0013'])} | {iv(f['interval_sigma_hat'])} | {g(f['tokens'])} |")
    for title, kn in (("knee (with seed 2, main)", res["knee"]), ("knee (before seed 2, reference)",
                                                                  res["knee_before_seed2"])):
        where = f"[{kn['low']:,}, {kn['high']:,}]" if kn["decided"] else "not decided"
        lines += ["", f"- {title}: **{where}**; " + ", ".join(f"r({x['b']:,}) = {g(x['r'])}" for x in kn["ratios"])
                  + f" ({kn['reason']})"]
    bh, e = res["base_run"], res["estimates"]
    lines += ["", "## the estimates of the base run", "",
              f"- s_hit = {bh['s_hit']} ({g(bh['s_hit_tokens'])} tokens); points used {e['used_steps']}; left out "
              f"(LR multiplier < 0.1) {e['excluded_lr']}; invalid {e['invalid']}", "",
              "| mean | used points | without LR exclusion |", "|---|---|---|"]
    for key, m in e["means"].items():
        w = e["means_without_lr_exclusion"][key]
        txt = lambda z: ("unbounded (" + g(z["mean_without_null"]) + f" without {z['n_null']} null)"  # noqa: E731
                         if z["unbounded"] else g(z["mean"]))
        lines.append(f"| {key} | {txt(m)} | {txt(w)} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drive")
    ap.add_argument("--todo3-drive")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    drive = Path(args.drive) if args.drive else C.default_drive()
    todo3 = Path(args.todo3_drive) if args.todo3_drive else C.todo3_drive()
    out = Path(args.out) if args.out else C.check_dir(drive)
    try:
        if not drive.is_dir():
            raise K.ToolError(f"{drive} is not a folder")
        res = check(drive, todo3)
        text = markdown(res)
        out.mkdir(parents=True, exist_ok=True)
        name = OUT_PREFIX + CHK2.stamp()
        paths = [out / f"{name}.json", out / f"{name}.md"]
        existing = [str(q) for q in paths if q.exists()]
        if existing:  # an earlier output is a result: it is never replaced
            raise K.ToolError(f"files exist and are not replaced: {existing}; run the check again a second later")
        K.write_local(paths[0], K.json_text(res), create=True)
        K.write_local(paths[1], text, create=True)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"written: {', '.join(str(p) for p in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
