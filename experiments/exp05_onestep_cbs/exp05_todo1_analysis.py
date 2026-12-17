"""The judgements and tables of exp05 TODO1 from the raw progress (todo/todo1.md "判定" and "結果の読み方").

collect() reads every condition's raw progress again, computes the shares, the resamples and the 90% batch from it and
compares them with what the run wrote; analyze() writes results/todo1_analysis.json and results/todo1_tables.md.
Numbers and verdicts only, with the sentences that todo1.md fixes for side result 5: no other interpretation.
"""
import math

import numpy as np

import onestep_cbs as O
import exp05_todo1_judge as J
import exp05_todo1_run as R

FORMULA_JA = {"muonh": "MuonHの式", "muon": "Muonの式", "euclidean": "従来の式（ユークリッド）"}
METHOD_JA = {"muonh": "MuonH", "muon": "Muon"}
FRAGILE_POINT = "seed 0 step 15"                # todo1.md: the ratio of the two formulas is largest here
WITHIN = {J.CONSTANT: "1つの学習の中では、xは1.4倍の幅で同じだった",   # the three sentences of side result 5
          J.NOT_CONSTANT: "1つの学習の中でも、xは変わった", J.UNDECIDED: "決まらない"}


def collect(place):
    """{"check": [point], "main": [point], "runs": {part: {seed: ledger}}}; a point is a condition's record with
    boot (500 values of the 90% batch), estimate and x per formula (with kappa) and x without kappa."""
    out = dict(check=[], main=[], runs=dict(check={}, main={}))
    for part in R.PARTS:
        for seed in O.SEEDS:
            t = R.latest(place, part, seed)
            if t is None or t[2]["status"] != "complete":
                raise R.Refused(f"`{part}` is not complete for seed {seed}: analyze and figures need every planned "
                                "condition")
            _, folder, led = t
            out["runs"][part][seed] = led
            recs = R.load_conditions(folder, part)
            for step, beta, method in R.conditions(part):
                cid = R.condition_id(step, beta, method)
                rec, raw = recs[cid], folder / "raw" / f"{cid}.npz"
                if R.sha256(raw) != rec["raw_sha256"]:
                    raise R.Refused(f"{raw} changed since it was measured")
                with np.load(raw) as z:
                    s = O.Search.load(z, None, O.boot_rng(seed, step, beta, method))
                result, boot = s.result()
                old = rec["result"]
                if not np.allclose([result["measured"], *result["ci"]], [old["measured"], *old["ci"]], rtol=1e-9):
                    raise R.Refused(f"{led['run_id']} {cid}: the raw progress gives {result['measured']} "
                                    f"{result['ci']}, the record says {old['measured']} {old['ci']}")
                free = rec["estimates_without_kappa"]
                est = {f: rec["kappa"] * free[f] for f in O.FORMULAS}
                out[part].append(dict(rec, run_id=led["run_id"], name=f"seed {seed} step {step}", boot=boot,
                                      estimate=est, x={f: result["measured"] / est[f] for f in O.FORMULAS},
                                      x_without_kappa={f: result["measured"] / free[f] for f in O.FORMULAS}))
    return out


def arrays(points):
    """(measured, boot, ests, low, high) as the judgements take them."""
    return ([p["result"]["measured"] for p in points], np.array([p["boot"] for p in points]).T,
            {f: [p["estimate"][f] for p in points] for f in O.FORMULAS},
            [p["result"]["batches"][0] for p in points], [p["result"]["batches"][-1] for p in points])


def judge_method(points):
    return J.judge(*arrays(points), [p["step"] for p in points], [p["name"] for p in points])


def residual_sd(x, seeds):
    """Standard deviation of ln x around the mean of its own seed; points minus seeds in the denominator (15 here)."""
    ln, left = np.log(x), 0.0
    for s in np.unique(seeds):
        of = ln[..., seeds == s]
        left = left + ((of - of.mean(-1, keepdims=True)) ** 2).sum(-1)
    return np.sqrt(left / (len(seeds) - len(np.unique(seeds))))


def within_seed(measured, boot, ests, low, high, seeds):
    """Side result 5 of todo1.md: the main judgement over the steps of one seed, and the standard deviation left when
    every seed keeps its own mean of ln x. Only the interval of the difference of two standard deviations uses the
    resamples with detail 7's replacement."""
    measured, boot, seeds = np.asarray(measured, float), np.asarray(boot, float), np.asarray(seeds)
    finite, count = J.replaced(boot, np.asarray(low, float), np.asarray(high, float))
    out, sds = {}, {}
    for f, e in ests.items():
        e = np.asarray(e, float)
        by = {str(s): J.judge_spread(measured[seeds == s], boot[:, seeds == s], e[seeds == s])
              for s in np.unique(seeds)}
        verdicts = [j["verdict"] for j in by.values()]
        one = (J.NOT_CONSTANT if J.NOT_CONSTANT in verdicts else
               J.CONSTANT if set(verdicts) == {J.CONSTANT} else J.UNDECIDED)
        sds[f] = residual_sd(finite / e, seeds)
        out[f] = dict(seeds=by, verdict=one, sentence=WITHIN[one], residual_sd=float(residual_sd(measured / e, seeds)))
    best, second = sorted(out, key=lambda f: out[f]["residual_sd"])[:2]
    ci = O.interval(sds[second] - sds[best])
    return dict(degrees_of_freedom=len(seeds) - len(np.unique(seeds)), formulas=out, replaced=count,
                replaced_share=count / len(boot), replaced_flag=count / len(boot) > J.REPLACED_FLAG,
                best_fit=dict(formula=best, second=second, about_the_same=ci[0] <= 0 <= ci[1], difference_ci=list(ci),
                              difference=out[second]["residual_sd"] - out[best]["residual_sd"]))


def judge_within(points):
    return within_seed(*arrays(points), [p["seed"] for p in points])


def criteria(place, data):
    """Pass criteria 1 to 8: 1 to 5 from the precheck the runs used, 6 to 8 from the records."""
    used = data["runs"]["main"][O.SEEDS[-1]]["sessions"][-1]["precheck_started_at"]
    pre = [p for p in map(R.read_json, (place.logs / "precheck").glob("precheck_*.json")) if p["started_at"] == used]
    out = {n: c["ok"] for n, c in (pre[-1]["criteria"] if pre else {}).items()}
    v = R.main_verdict(place)
    return dict(out, **{"6": R.check_verdict(place)["ok"], "7": v["criterion7"]["ok"], "8": v["criterion8"]["ok"]}), v


def compute(place, data):
    main = {m: [p for p in data["main"] if p["method"] == m] for m in O.METHODS}
    h = main["muonh"]
    ok, verdict = criteria(place, data)
    keep = ("name", "seed", "step", "beta", "method", "kappa", "loss", "checkpoint_sha256", "estimates_without_kappa",
            "estimate", "x", "x_without_kappa", "noise_free", "result", "run_id", "from_run", "seconds")
    return dict(
        made_at=R.now(), commit=R.git(place, "rev-parse", "HEAD").strip(), uncommitted=R.uncommitted(place),
        preregistration_sha256=R.sha256(R.HERE / R.PREREGISTRATION),
        runs={part: {str(s): dict(run_id=v["run_id"], commit=v["commit"], minutes=sum(
            c["seconds"] for c in v["conditions"].values()) / 60) for s, v in runs.items()}
            for part, runs in data["runs"].items()},
        pass_criteria=ok, criterion6=R.check_verdict(place), criterion7=verdict["criterion7"],
        criterion8=verdict["criterion8"],
        judged_on_muonh=judge_method(h), reference_on_muon=judge_method(main["muon"]),
        side5_on_muonh=judge_within(h), side5_reference_on_muon=judge_within(main["muon"]),
        formulas_apart=J.apart([p["estimate"]["muonh"] for p in h], [p["estimate"]["muon"] for p in h],
                               [p["name"] for p in h], FRAGILE_POINT),
        main=[{k: p[k] for k in keep} for p in data["main"]], check=[{k: p[k] for k in keep} for p in data["check"]])


def plain(v):
    """JSON has no infinity: written as the text "inf"."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    return str(v) if isinstance(v, float) and not math.isfinite(v) else v


# ------------------------------------------------------------------------------ the Markdown tables
def num(v, digits=3):
    if not math.isfinite(v):
        return "∞" if v > 0 else "−∞"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.{digits}g}"


def ci_text(ci, digits=3):
    return f"[{num(ci[0], digits)}, {num(ci[1], digits)}]"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def judgement_lines(j):
    out = [row("式", "xの最大÷最小", "95%区間", "主の判定", "ln xの標準偏差", "step0を除いた15点", "傾き [95%区間]",
               "1点を除くと判定が変わる点"), row(*["---"] * 8)]
    for f in O.FORMULAS:
        r = j["formulas"][f]
        z = r["without_step0"]
        out.append(row(FORMULA_JA[f], f"{r['main']['max_over_min']:.2f}", ci_text(r["main"]["ci"]),
                       r["main"]["verdict"], f"{r['sd_ln_x']:.3f}",
                       f"{z['max_over_min']:.2f} {ci_text(z['ci'])} {z['verdict']}",
                       f"{r['slope']:.2f} {ci_text(r['slope_ci'])}", "、".join(r["changed_by"]) or "なし"))
    flag = "（2.5%を超えた）" if j["replaced_flag"] else ""
    return out + [
        "", best_line("いちばん合った式（ln xの標準偏差が最も小さい）", j["best_fit"]),
        f"- ∞か0を置き換えた組（細部7）：{j['resamples']}組のうち{j['replaced']}組、{j['replaced_share']:.1%}{flag}"]


def best_line(title, b):
    return (f"- {title}：{FORMULA_JA[b['formula']]}。2番目：{FORMULA_JA[b['second']]}。"
            f"標準偏差の差 {b['difference']:.3f}、95%区間 [{b['difference_ci'][0]:.3f}, {b['difference_ci'][1]:.3f}]"
            f"{'（0を含む：同じくらい）' if b['about_the_same'] else '（0を含まない）'}")


def within_lines(j):
    out = [row("式", *(f"seed {s}" for s in O.SEEDS), "まとめ", "残りの標準偏差"), row(*["---"] * (len(O.SEEDS) + 3))]
    for f in O.FORMULAS:
        r = j["formulas"][f]
        cells = [r["seeds"][str(s)] for s in O.SEEDS]
        out.append(row(FORMULA_JA[f], *(f"{c['max_over_min']:.2f} {ci_text(c['ci'])} {c['verdict']}" for c in cells),
                       r["sentence"], f"{r['residual_sd']:.3f}"))
    return out + [
        "", "- seedの欄は、6段階のxの最大÷最小 [95%区間] 判定。残りの標準偏差は、ln xからseedごとの平均を引いた残り"
        f"（自由度{j['degrees_of_freedom']}）。", best_line("1つの学習の中で、いちばん合った式", j["best_fit"])]


def point_lines(points, first):
    out = [row(*first, "実測", "95%区間", "半幅", "推定 MuonH", "推定 Muon", "推定 従来", "x MuonH", "x Muon", "x 従来",
               "測り直し"), row(*["---"] * (len(first) + 10))]
    for p in points:
        r, e, x = p["result"], p["estimate"], p["x"]
        lead = [p["seed"], p["step"], METHOD_JA[p["method"]]] if len(first) == 3 else [p["seed"], p["beta"]]
        notes = [f"{a['batch']}: {a['reason']}" for a in r["repeats"] if a["reason"] != "384 draws"]
        out.append(row(*lead, num(r["measured"]), ci_text(r["ci"]), f"{r['half_width']:.1%}",
                       *(num(e[f]) for f in O.FORMULAS), *(f"{x[f]:.2f}" for f in O.FORMULAS),
                       "、".join((["384回"] if r["redone"] else []) + notes) or "なし"))
    return out


def tables(res):
    c6, c8, a = res["criterion6"], res["criterion8"], res["formulas_apart"]
    runs = [f"{v['run_id']}（commit {v['commit'][:7]}、{v['minutes']:.0f}分）" for part in R.PARTS
            for v in res["runs"][part].values()]
    crit = "、".join(f"{n} {'合格' if ok else '不合格'}" for n, ok in sorted(res["pass_criteria"].items()))
    return "\n".join([
        "# exp05 TODO1：数と判定", "",
        f"- 作った時刻 {res['made_at']}、commit {res['commit'][:7]}{'（未commitの変更あり）' if res['uncommitted'] else ''}",
        "- 生の値から計算した数と判定だけを並べる。測り方と判定の決まりは`todo/todo1.md`。xは実測÷推定値（κ込み）。"
        "重みを止めた1歩の値で、学習全体のCBSではない。",
        f"- run：{'、'.join(runs)}", "", "## 合格基準", "", f"- {crit}",
        "- 基準6（βを変えたときのxの最大÷最小、1.25以下）："
        + "、".join(f"seed {s} {v:.3f}" for s, v in c6["max_over_min"].items()),
        f"- 基準8（半幅10%以内）：最大の半幅 {c8['widest']:.1%}。384回で測り直した条件：{'、'.join(c8['redone']) or 'なし'}。"
        f"10%を超えたままの条件：{'、'.join(c8['not_met']) or 'なし'}", "",
        "## 判定（MuonHの実測、18点）", "", *judgement_lines(res["judged_on_muonh"]), "",
        f"- MuonHの式÷Muonの式の比の変化：{a['change']:.2f}倍（{a['limit']}倍を"
        f"{'下回る：この18点では、2つの式を見分けられない' if a['cannot_tell_apart'] else '下回らない'}）。"
        f"{a['without']}を除くと{a['change_without']:.2f}倍", "",
        "## 副5：seedごとに分けた判定（MuonHの実測）", "", *within_lines(res["side5_on_muonh"]), "",
        "## 参考：同じ判定を、Muonの実測で", "", *judgement_lines(res["reference_on_muon"]), "",
        "## 参考：副5を、Muonの実測で", "", *within_lines(res["side5_reference_on_muon"]), "",
        "## ②の条件ごとの値（β.95、単位はデータの点数）", "", *point_lines(res["main"], ("seed", "step", "手法")), "",
        "## ①の条件ごとの値（step5、MuonH）", "", *point_lines(res["check"], ("seed", "β")), ""])


def analyze(place):
    data = collect(place)
    res = plain(compute(place, data))
    R.write_json(place.results / "todo1_analysis.json", res)
    text = tables(revive(res))
    (place.results / "todo1_tables.md").write_text(text)
    print(text)
    print(f"written: {place.results}/todo1_analysis.json and todo1_tables.md")
    return 0


def revive(v):
    """plain() backwards, so that the tables are made from what the JSON holds."""
    if isinstance(v, dict):
        return {k: revive(x) for k, x in v.items()}
    if isinstance(v, list):
        return [revive(x) for x in v]
    return float(v) if v in ("inf", "-inf", "nan") and isinstance(v, str) else v
