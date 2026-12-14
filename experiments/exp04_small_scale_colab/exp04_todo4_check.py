"""The results of exp04 TODO4 (todo/todo4.md, revisions 1 and 2): K* per batch, the knee, b* and its interval, the
base run's interval means, the predicted critical batch sizes, which estimate is closer, and the figure. No torch.

    python -u exp04_todo4_check.py [--drive <dir>] [--todo3-drive <dir>] [--out <dir>]

Reads the TODO4 records on Drive (or, on the Mac, a copy of the Drive folder) and the base run's TODO3 folder (its
record, its log and cbs_train.jsonl), and writes <out>/todo4_sweep_<UTC time>.json, .md and .png (default
<drive>/check; an earlier output is never replaced), then prints the Markdown.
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
  left out; the mean without the LR exclusion is listed too. The mean of S1 (denominator d0) is listed for reference
  (revision 2 item 2), with the smallest and largest value inside the window.
- Revision 2 item 2: s_hit, the points used, the means and the ranges inside the window are compared with revision 2's
  values (rounded to integers, within 1). If any differs, the outputs say "stop and ask" with both values, and neither
  the comparison nor the figure is made.
- Revision 2 item 1 (todo4_bstar.py): b* of the main fit and of the fit before seed 2, the pairs' r ranges and states,
  and b*'s interval with sigma 0.0013 (main) and sigma-hat from the same draws.
- Revision 2 items 4 to 7 (todo4_bstar.py): x0, the predicted critical batch sizes and their ranges inside the window,
  the gaps, which estimate is closer at x0 = 4.0261 (main), 1 and 0.25, b* / estimate, the judgement at the ends of
  b*'s interval, the disagreement, r below 0.5, and whether batch 65,536 and 131,072 reached a finite K*.
- Revision 2 item 8 (todo4_figure.py): the one figure; its check of overlapping text is written into the outputs.
- Revision 2 item 9: the Markdown begins with the material for the report sentences.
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
import todo4_bstar as BS  # noqa: E402
import todo4_common as C  # noqa: E402
import todo4_figure as FIG  # noqa: E402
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
        row["s1_d0"] = ((p.get("s1") or {}).get("d0") or {}).get("b_s1_tokens")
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
    keys = [f"{kind}_{d}" for kind, _ in KINDS for d in DENOMS] + ["s1_d0"]
    means = {k: mean_of([r[k] for r in used]) for k in keys}
    all_means = {k: mean_of([r[k] for r in window]) for k in keys}
    within = {k: (None if not used or any(r[k] is None for r in used) else
                  [min(r[k] for r in used), max(r[k] for r in used)]) for k in keys}
    return dict(points=rows, used_steps=[r["step"] for r in used], excluded_lr=[r["step"] for r in excluded_lr],
                invalid=invalid, means=means, means_without_lr_exclusion=all_means, within=within)


def window_check(hit, est):
    """Revision 2 item 2: the values fixed from TODO3's records, compared rounded to integers (within 1)."""
    want = BS.REV2_WINDOW
    rows = [dict(name="s_hit", got=hit, want=want["s_hit"], ok=hit == want["s_hit"]),
            dict(name="points used", got=est["used_steps"], want=want["used_steps"],
                 ok=est["used_steps"] == want["used_steps"])]
    for key, w in want["means"].items():
        m = est["means"][key]["mean"]
        rows.append(dict(name=f"mean {key}", got=m, want=w, ok=m is not None and abs(round(m) - w) <= 1))
    for key, (wlo, whi) in want["within"].items():
        got = est["within"][key]
        for i, (end, w) in enumerate((("smallest", wlo), ("largest", whi))):
            v = None if got is None else got[i]
            rows.append(dict(name=f"{end} {key} in the window", got=v, want=w,
                             ok=v is not None and abs(round(v) - w) <= 1))
    return dict(ok=all(r["ok"] for r in rows), rows=rows)


def batch_rule_used(extra):
    """Revision 2 item 1: out of range is a bound only once the batch rule was applied (a batch added, or none needed);
    with the rule not used (revision 1 item 4 (b)), or not reached yet, it is undetermined."""
    return (extra or {}).get("state") in ("add", "none")


def bstar_of(which, in_set, batches, pts, s_hat, rule_used):
    """Revision 2 item 1 for one fit: the K* ranges, b* of the records and its intervals (sigma 0.0013, sigma-hat)."""
    order = sorted(in_set)
    ranges, fits, runs = {}, {}, []
    for b in order:
        x = batches.get(str(b)) or {}
        f = x.get(which) or {}
        state = f.get("state") if x.get("rule_state") in PL.FINAL else None
        ranges[b] = BS.k_range(state, f.get("kstar"), C.k_max(b), min((p["K"] for p in pts[b]), default=None))
        if ranges[b]["kind"] == "value":
            fits[b] = PL.fit_of(pts[b])
        runs += pts[b]
    point = BS.point(ranges, order, rule_used)
    cols = BS.columns(runs)
    z = BS.z_matrix(len(cols))
    out = dict(point=point, ranges={str(b): dict(kind=r["kind"], low=BS.jnum(r["lo"]), high=BS.jnum(r["hi"]))
                                    for b, r in ranges.items()},
               columns=[p["run_id"] for p in cols], seed=BS.BOOT_SEED, draws=BS.N_DRAWS,
               interval_0013=BS.bstar_interval(cols, z, C.SIGMA, ranges, order, fits, rule_used),
               interval_sigma_hat=(BS.bstar_interval(cols, z, s_hat, ranges, order, fits, rule_used)
                                   if s_hat else None))
    return out, ranges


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
    rule_used = batch_rule_used(extra)
    pts = {"with_seed2": {b: sorted(P[b] + [p for p in seed2 if p["batch"] == b], key=lambda p: (p["K"], p["run_id"]))
                          for b in in_set},
           "before_seed2": {b: P[b] for b in in_set}}
    bstar, ranges = {}, {}
    for which in ("with_seed2", "before_seed2"):
        bstar[which], ranges[which] = bstar_of(which, in_set, batches, pts[which], s_hat, rule_used)
    win = window_check(hit, est)
    cmp_ = None
    if win["ok"]:
        cmp_ = BS.comparison({k: est["means"][k]["mean"] for k in BS.REV2_WINDOW["means"]},
                             {k: est["within"][k] for k in ("core_up", "muonh_up")}, BS.x0_exact(),
                             bstar["with_seed2"]["point"], bstar["before_seed2"]["point"],
                             bstar["with_seed2"]["interval_0013"])
    records = dict(low_ratios=BS.low_ratios(bstar["with_seed2"]["point"]),
                   finite_kstar={str(b): BS.finite_kstar(ranges["with_seed2"], b) for b in (65536, 131072)})
    return dict(
        made_at=K.iso(), commit=safe_commit(), drive=str(drive), todo3_folder=str(folder), target=C.TARGET_TEXT,
        plan_state=plan["state"], plan_consult=plan["consult"], extra=plan.get("extra"), runs=run_rows,
        sigma_hat=s_hat, sigma_pairs=pairs, batches=batches, batches_in_knee=in_set,
        knee=knee_main, knee_before_seed2=knee_ref, base_run=dict(run_id=C.BASE_RUN_ID, val=texts, s_hit=hit,
                                                                  s_hit_tokens=None if hit is None else
                                                                  hit * C.REF_BATCH),
        estimates=est, window_check=win, bstar=dict(main=bstar["with_seed2"], before_seed2=bstar["before_seed2"]),
        batch_rule_used=rule_used, comparison=cmp_, records=records,
        gpus=sorted({r["gpu_name"] for r in run_rows if r["gpu_name"]}))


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


VERDICT_JA = {BS.WITH: "補正ありが近い", BS.WITHOUT: "補正なしが近い", BS.SAME: "同じくらい",
              BS.UNDECIDED: "決まらない"}


def tok(x):
    return "-" if x is None else f"{x:,.0f}"


def end(x):
    return "∞" if x == "inf" else tok(x)


def bstar_ja(pt):
    s = pt["set"]
    k = s["kind"]
    if k == "value":
        return f"{tok(s['value'])}トークン"
    if k == "between":
        return f"{tok(s['low'])}〜{tok(s['high'])}トークンのあいだ（2つの座標のあいだ）"
    if k == "upper":
        return f"{tok(s['value'])}トークンより小さい（上界）"
    if k == "lower":
        return f"{tok(s['value'])}トークンより大きい（下界）"
    why = "足す規則を当てられなかったので範囲の外を界と書かない" if pt["code"] == BS.NO_RULE else \
        "折れ目の組より前か、「超える」組がないときに「決まらない」組がある"
    return f"決まらない（{why}）"


def interval_ja(x):
    if x is None:
        return "-"
    if x["status"] != "ok":
        return f"決まらない（未定の引き{x['undetermined_fraction']:.1%}）"
    return f"{end(x['low'])}〜{end(x['high'])}"


def times_ja(m):
    if m is None:
        return "-"
    k = m["kind"]
    if k == "value":
        return f"{m['value']:.3g}倍"
    if k == "range":
        return f"{m['low']:.3g}〜{m['high']:.3g}倍"
    return f"{m['value']:.3g}倍より{'大きい' if k == 'more_than' else '小さい'}"


def gap_ja(gp):
    if gp is None:
        return "-"
    k = gp["kind"]
    if k == "value":
        return f"{gp['value']:+.2f}"
    if k == "range":
        return f"{gp['low']:+.2f}〜{gp['high']:+.2f}"
    return f"{gp['value']:+.2f}より{'大きい' if k == 'more_than' else '小さい'}"


def first_sentence(c):
    """Revision 2 item 6: a disagreement among the three x0, and any judgement not determined, go first."""
    names = BS.x0_names()
    each = "、".join(f"x0＝{n}：{VERDICT_JA[c['closer'][n]['closer']]}" for n in names)
    und = c["undetermined_x0"]
    und_text = f"x0＝{'・'.join(und)}では判定が決まらなかった。" if und else ""
    if c["disagree"]:
        return f"どちらが近いかは、推定値を予測されるCBSに直す係数x0の仮定によって変わった（{each}）。{und_text}"
    if len(und) == len(names):
        return f"どちらが近いかは、3つのx0のどれでも決まらなかった（{each}）。"
    decided = next(c["closer"][n]["closer"] for n in names if n not in und)
    if und:
        return f"{und_text}決まった判定は「{VERDICT_JA[decided]}」でそろった（{each}）。"
    return f"どちらが近いかは、3つのx0で同じく「{VERDICT_JA[decided]}」だった（{each}）。"


def report_ja(res):
    """Revision 2 item 9: the material for the short report that goes with the figure."""
    out = ["## 報告の材料（todo4.mdの改定2の9）", ""]
    if res["plan_state"] != "finished":
        out += [f"- 計画はまだ終わっていない（plan state: {res['plan_state']}）。以下は途中の値である。", ""]
    if not res["window_check"]["ok"]:
        out += ["**止めて相談**：基準runの区間の値が、todo4.mdの改定2の2に書いた値と一致しない（整数に丸めて±1以内で"
                "ない）。推定値との比べ方と図は出さない。", "", "| 値 | 計算した値 | 改定2の値 |", "|---|---|---|"]
        for r in res["window_check"]["rows"]:
            if not r["ok"]:
                out.append(f"| {r['name']} | {r['got']} | {r['want']} |")
        return out + [""]
    c, bm, bb = res["comparison"], res["bstar"]["main"], res["bstar"]["before_seed2"]
    pt = bm["point"]
    kn = res["knee"]
    knee = f"[{kn['low']:,}, {kn['high']:,}]" if kn["decided"] else "決まっていない"
    e, p, gp = c["estimates"], c["predicted"], c["gaps"]
    main = c["closer"][BS.X0_TEXT]
    over = c["bstar_over_estimate"]
    fk = res["records"]["finite_kstar"]
    fk_ja = {"yes": "出た", "yes (K* below the smallest K)": "出た（最小のKより小さい）",
             "no (not reached up to K_max)": "出なかった（K_maxまで届かない）", "not known": "分からない"}
    out += [f"1. {first_sentence(c)}",
            f"2. 実測のCBS b*（主の当てはめ＝seed 2のrunを含む。組の小さいほうのbatchを座標にとる）：{bstar_ja(pt)}。"
            f"95%区間（σ＝0.0013）：{interval_ja(bm['interval_0013'])}；σ̂では{interval_ja(bm['interval_sigma_hat'])}。"
            f"seed 2を入れる前の当てはめ（参考）：{bstar_ja(bb['point'])}。",
            f"3. 引き金に使った折れ目の区間[b, 2b]（点推定、seed 2を含む）：{knee}。推定値と比べるのはb*である。",
            f"4. 補正ありの予測されるCBS：{tok(p['with_up'])}トークン（4.03×{tok(e['with_up'])}）、実測の"
            f"{times_ja(gp['with_up']['multiple'])}（倍化{gap_ja(gp['with_up']['gap'])}回分。正なら予測が大きい）。"
            f"補正なし：{tok(p['without_up'])}トークン（4.03×{tok(e['without_up'])}）、実測の"
            f"{times_ja(gp['without_up']['multiple'])}（倍化{gap_ja(gp['without_up']['gap'])}回分）。",
            f"5. どちらが近いか（主、x0＝4.0261、分母up）：{VERDICT_JA[main['closer']]}（境g＝{tok(main['band']['g'])}、"
            f"「同じくらい」の帯{tok(main['band']['low'])}〜{tok(main['band']['high'])}）。",
            f"6. x0＝1：{VERDICT_JA[c['closer']['1']['closer']]}。x0＝0.25："
            f"{VERDICT_JA[c['closer']['0.25']['closer']]}。",
            f"7. b*÷推定値（その推定値が実測に合うのに必要なx0）：補正あり{times_ja(over['with_up'])}、補正なし"
            f"{times_ja(over['without_up'])}。",
            f"8. 有限のK*：batch 65,536で{fk_ja[fk['65536']]}、batch 131,072で{fk_ja[fk['131072']]}。"
            + ("有限のK*が出たので、「補正なしの推定値（区間の中で最小157,980）が正しい」「前提(a)」「前提(b)」の"
               "3つの組のどれかが成り立っていない（どれが外れたかは、この結果だけでは区別できない）。"
               if "yes" in (fk["65536"][:3], fk["131072"][:3]) else ""),
            "9. x0によらずに言える結論は「補正なしが近い」側にしか出ない。3つのx0の判定がそろうのは、b*＞286,648"
            "（3つとも補正なし）か、b*＜12,586（3つとも補正あり）のときだけで、測る最小の座標は32,768なので後者は起こ"
            "らない。",
            "10. 補正の意味（補正＝momentumの係数κ_w。補正あり＝κ_w×B_core）と、x0による換算（推定値を4.03倍して比べ"
            "た。応答の形を仮定）は、メンターに未確認【未確認】。", ""]
    return out


def bstar_md(res):
    """Revision 2 items 1 and 5 to 7 as tables."""
    out = []
    for title, x in (("b* (revision 2 item 1; main: with seed 2)", res["bstar"]["main"]),
                     ("b* before seed 2 (reference)", res["bstar"]["before_seed2"])):
        pt = x["point"]
        out += ["", f"## {title}", "", "| pair | K* kinds | r | r range | state |", "|---|---|---|---|---|"]
        for q in pt["pairs"]:
            rr = "-" if q["r_low"] is None else f"{q['r_low'] if q['r_low'] == 'inf' else g(q['r_low'])} to " \
                f"{q['r_high'] if q['r_high'] == 'inf' else g(q['r_high'])}"
            out.append(f"| ({q['b']:,}, {q['b2']:,}) | {', '.join(q['kinds'])} | {g(q['r'])} | {rr} | {q['state']} |")
        kp = pt["knee_pair"]
        out += ["", f"- status **{pt['status']}**; knee pair {('(' + f'{kp[0]:,}, {kp[1]:,}' + ')') if kp else '-'}; "
                    f"b* {bstar_text(pt)}"
                + (f"; at the geometric mean {tok(pt['bstar_geometric'])}, at the larger batch "
                   f"{tok(pt['bstar_larger'])}" if pt.get("bstar") is not None else "")
                + f"; crossed again later: {pt['recrossing']}; undecided pair after the knee: "
                  f"{pt['undecided_after_knee']}; batch rule applied: {pt['rule_used']}"]
        for name in ("interval_0013", "interval_sigma_hat"):
            v = x[name]
            if v is None:
                out.append(f"- {name}: - (no sigma-hat)")
                continue
            out.append(f"- {name} (sigma {g(v['sigma'])}, seed {x['seed']}, {x['draws']:,} draws over "
                       f"{len(x['columns'])} runs): **{v['status']}** {end(v['low'])} to {end(v['high'])}; "
                       f"undetermined {v['n_undetermined']} ({v['undetermined_fraction']:.2%}); "
                       + ", ".join(f"{k}: {n}" for k, n in v["counts"].items() if n))
    c = res["comparison"]
    if c is None:
        return out
    out += ["", "## predicted critical batch sizes and gaps (revision 2 items 4 and 5)", "",
            f"- x0 = {c['x0']:.6f} (todo4.md: {c['x0_text']}); within the window: with "
            f"{tok(c['within']['with_up'][0])}-{tok(c['within']['with_up'][1])}, without "
            f"{tok(c['within']['without_up'][0])}-{tok(c['within']['without_up'][1])}", "",
            "| estimate | mean (tokens) | predicted | x measured | gap (doublings) | gap, b* before seed 2 |",
            "|---|---|---|---|---|---|"]
    for k in c["estimates"]:
        gb = c["gaps_before_seed2"].get(k)
        out.append(f"| {k} | {tok(c['estimates'][k])} | {tok(c['predicted'][k])} | "
                   f"{times_ja(c['gaps'][k]['multiple'])} | {gap_ja(c['gaps'][k]['gap'])} | {gap_ja(gb)} |")
    for n, d in c["gaps_at_interval_ends"].items():
        out.append(f"- gap at the interval's {n} end: " + ", ".join(f"{k} {v}" if isinstance(v, str) else
                                                                     f"{k} {v:+.2f}" for k, v in d.items()))
    out += ["", "## which is closer (revision 2 item 6)", "",
            "| x0 | P with | P without | g | about the same | closer |", "|---|---|---|---|---|---|"]
    for n, j in c["closer"].items():
        out.append(f"| {n} | {tok(j['p_with'])} | {tok(j['p_without'])} | {tok(j['band']['g'])} | "
                   f"{tok(j['band']['low'])}-{tok(j['band']['high'])} | {j['closer']} |")
    out += ["", f"- disagreement among the three x0: {c['disagree']}; not determined at: {c['undetermined_x0'] or '-'}",
            f"- at the ends of b*'s interval (x0 {c['x0_text']}): "
            + (", ".join(f"{n}: {v}" for n, v in c["closer_at_interval_ends"].items()) or "- (no interval)"),
            f"- b* before seed 2 (x0 {c['x0_text']}, reference): {c['closer_before_seed2']}",
            f"- b* / estimate: with {times_ja(c['bstar_over_estimate']['with_up'])}, without "
            f"{times_ja(c['bstar_over_estimate']['without_up'])}"]
    r = res["records"]
    out += ["", "## records (revision 2 item 7)", "",
            f"- r below 0.5: {r['low_ratios']['below'] or 'none'} "
            f"(possibly: {r['low_ratios']['possibly_below'] or 'none'})",
            "- finite K*: " + ", ".join(f"{b}: {v}" for b, v in r["finite_kstar"].items())]
    fig = res.get("figure")
    if fig:
        out += [f"- figure {fig['file']}: " + ("no text over text or lines, nothing outside" if not fig["problems"]
                                               else "PROBLEMS: " + "; ".join(fig["problems"]))]
    return out


def bstar_text(pt):
    s = pt["set"]
    return {"value": lambda: tok(s["value"]), "between": lambda: f"between {tok(s['low'])} and {tok(s['high'])}",
            "upper": lambda: f"< {tok(s['value'])}", "lower": lambda: f"> {tok(s['value'])}",
            "none": lambda: "not determined"}[s["kind"]]()


def markdown(res):
    lines = [f"# exp04 TODO4: steps to the target val loss {res['target']} ({res['made_at']})", ""]
    lines += report_ja(res)
    lines += [f"- commit {res['commit']}; plan state **{res['plan_state']}**"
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
    wc = res["window_check"]
    lines += ["", f"- revision 2 item 2 (rounded, within 1): **{'all match' if wc['ok'] else 'STOP AND ASK'}**"]
    lines += [f"  - {r['name']}: {r['got']} (revision 2: {r['want']}){'' if r['ok'] else ' DIFFERS'}"
              for r in wc["rows"]]
    lines += bstar_md(res)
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
        out.mkdir(parents=True, exist_ok=True)
        name = OUT_PREFIX + CHK2.stamp()
        paths = [out / f"{name}.json", out / f"{name}.md", out / f"{name}.png"]
        existing = [str(q) for q in paths if q.exists()]
        if existing:  # an earlier output is a result: it is never replaced
            raise K.ToolError(f"files exist and are not replaced: {existing}; run the check again a second later")
        if res["comparison"] is None:  # revision 2 item 2: no figure until the window matches (stop and ask)
            paths = paths[:2]
            res["figure"] = None
        else:
            drawn = FIG.draw(res, paths[2])
            res["figure"] = dict(file=paths[2].name, problems=drawn["problems"], placements=drawn["placements"],
                                 xlim=drawn["xlim"], ylim=drawn["ylim"])
        text = markdown(res)
        K.write_local(paths[0], K.json_text(res), create=True)
        K.write_local(paths[1], text, create=True)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"written: {', '.join(str(p) for p in paths)}")
    if res["figure"] and res["figure"]["problems"]:
        print("WARNING: the figure has text over text or lines: " + "; ".join(res["figure"]["problems"]),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
