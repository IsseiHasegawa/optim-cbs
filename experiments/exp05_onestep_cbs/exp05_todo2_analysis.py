"""The four criteria and the tables of exp05 TODO2 from its records (todo/todo2.md "測った後").

collect() needs every one of the 15 conditions to have a value or to have been stopped by a rule. It reads the shares, the
90% batches and the values again from the raw progress and compares them with what main wrote; analyze() writes
results/todo2_analysis.json and results/todo2_tables.md. Numbers and verdicts only: what they mean is fixed in todo2.md.
"""
import numpy as np

import exp05_todo1_run as R
import exp05_todo2_judge as J
import exp05_todo2_measure as M
import exp05_todo2_run as RUN
import onestep_cbs as O

CRITERIA = {"1": "精度（15条件のすべてで、必要なセット数が80以下）",
            "2": "平均のずれ（幾何平均の95%区間が1/1.1〜1.1）",
            "3": "1点ずつのずれ（15条件のすべてで1/1.25〜1.25）",
            "4": "増え方のずれ（CBSが6.2倍に増える間の変化の95%区間が1/1.15〜1.15）"}


def read_again(s):
    """The 90% batch of one set, from its raw progress."""
    kept = O.point_share(_array(s["raw_twice_the_center_noise"]), s["rel"], s["best"])[0]
    shares = [O.point_share(_array(raw), s["rel"], s["best"] * (2 - kept))[0] for raw in s["raw"]]
    return O.crossing(s["batches"], shares)


def _array(v):
    return np.array(v, dtype=float)


def collect(place):
    """{"points": the 15 condition records in order, "runs": {seed: ledger}}."""
    points, runs = [], {}
    for seed in RUN.SEEDS:
        t = RUN.latest(place, seed)
        if t is None or t[2]["status"] != "complete":
            raise R.Refused(f"`main` is not complete for seed {seed}: the judgement needs all 15 conditions")
        _, folder, runs[seed] = t
        records = RUN.load_conditions(folder)
        for step in RUN.STEPS:
            cid = RUN.condition_id(step)
            rec = records[cid]
            for name, sha in rec["sets_sha256"].items():
                if R.sha256(folder / "sets" / cid / name) != sha:
                    raise R.Refused(f"{folder.name} {cid} {name} changed since it was measured")
            if rec["status"] == "done":
                sets = RUN.Store(folder, cid).load(with_center=False)
                for s in sets:
                    same(s["cbs"], read_again(s), f"{folder.name} {cid} set {s['set']}")
                same(rec["result"]["cbs"], M.result(sets)["cbs"], f"{folder.name} {cid}")
            points.append(dict(rec, name=f"seed {seed} step {step}", run_id=folder.name))
    return dict(points=points, runs=runs)


def same(written, read, what):
    if abs(written / read - 1) > 1e-9:
        raise ValueError(f"{what}: main wrote {written}, the raw progress gives {read}")


def compute(place, data):
    points = data["points"]
    keep = ("name", "seed", "step", "status", "rule", "reason", "estimate", "start", "answer", "answer_ci", "result",
            "checkpoint_sha256", "run_id", "seconds")
    return dict(
        made_at=R.now(), commit=R.git(place, "rev-parse", "HEAD").strip(), uncommitted=R.uncommitted(place),
        preregistration_sha256=R.sha256(R.HERE / RUN.PREREGISTRATION), todo1_results_sha256=RUN.TODO1_SHA,
        runs={str(s): dict(run_id=v["run_id"], commit=v["commit"], draw_base=v["draw_base"],
                           minutes=sum(c["seconds"] for c in v["conditions"].values()) / 60,
                           sets=sum(c["sets"] for c in v["conditions"].values())) for s, v in data["runs"].items()},
        judgement=J.judge([p["result"] for p in points], [p["answer"] for p in points], [p["name"] for p in points]),
        conditions=[{k: p[k] for k in keep} for p in points])


# ------------------------------------------------------------------------------ the Markdown tables
def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(head, rows):
    return [row(*head), row(*["---"] * len(head)), *(row(*r) for r in rows)]


def ci(v, form="{:,.0f}"):
    return f"[{form.format(v[0])}, {form.format(v[1])}]"


def verdict(ok):
    return "満たす" if ok else "満たさない"


def judgement_lines(j):
    if j["criteria"] is None:
        return ["- 合否：**不合格**（止める規則に当たって、値が出ない条件があるため）",
                f"- 値が出ない条件：{'、'.join(j['without_value'])}",
                "- 4つの基準は15条件をまとめて決めてあるので、1つでも欠けたら計算しない。"]
    c = j["criteria"]
    out = table(("基準", "結果", ""), [
        (f"1 {CRITERIA['1']}", f"必要なセット数の最大 {c['1']['most_needed']}", verdict(c["1"]["ok"])),
        (f"2 {CRITERIA['2']}", f"{c['2']['mean']:.3f}倍、95%区間 {ci(c['2']['ci'], '{:.3f}')}", verdict(c["2"]["ok"])),
        (f"3 {CRITERIA['3']}", f"{c['3']['smallest']:.3f}〜{c['3']['largest']:.3f}倍", verdict(c["3"]["ok"])),
        (f"4 {CRITERIA['4']}", f"{c['4']['change']:.3f}倍、95%区間 {ci(c['4']['ci'], '{:.3f}')}", verdict(c["4"]["ok"]))])
    out += ["", f"- 合否：**{'合格' if j['passed'] else '不合格'}**"]
    for n in ("1", "3"):
        if c[n]["not_met"]:
            out.append(f"- 基準{n}を満たさない条件：{'、'.join(c[n]['not_met'])}")
    return out


def tables(res):
    done = [p for p in res["conditions"] if p["status"] == "done"]
    values, sides = [], []
    for p in done:
        r = p["result"]
        values.append((p["seed"], p["step"], f"{r['cbs']:,.0f}", ci(r["ci"]), f"{r['half_width']:.1%}",
                       f"{p['answer']:,.0f}", ci(p["answer_ci"]), f"{r['ratio']:.3f}", ci(r["ratio_ci"], "{:.3f}"),
                       f"{r['spread']:.1%}", r["needed"], r["sets"], r["sets_at_an_end"]))
        sides.append((p["seed"], p["step"], f"{r['cbs']:,.0f}", "" if r["side_a"] is None else f"{r['side_a']:,.0f}",
                      f"{r['side_a_sets']}/{r['sets']}", "" if r["side_b"] is None else f"{r['side_b']:,.0f}",
                      f"{r['middle_batch']:,}", f"{r['chunk_points']:,}", "・".join(f"{v:.3g}" for v in r["rel"])))
    stopped = [(p["seed"], p["step"], p["reason"]) for p in res["conditions"] if p["status"] != "done"]
    runs = [f"{v['run_id']}（commit {v['commit'][:7]}、{v['sets']}セット、{v['minutes']:.1f}分）" for v in res["runs"].values()]
    return "\n".join([
        "# exp05 TODO2：数と判定", "",
        f"- 作った時刻 {res['made_at']}、commit {res['commit'][:7]}{'（未commitの変更あり）' if res['uncommitted'] else ''}",
        "- 数と判定だけを並べる。測り方と基準の決まりは`todo/todo2.md`。重みを止めた1歩の値で、学習全体のCBSではない。"
        "単位はデータの点数。答えはTODO1の値。",
        f"- run：{'、'.join(runs)}", "", "## 合格基準", "", *judgement_lines(res["judgement"]), "",
        "## 条件ごとの値", "",
        *table(("seed", "step", "新しい値", "95%区間", "半幅", "答え", "答えの95%区間", "新しい値÷答え",
                "その95%区間（2つの誤差を合わせたもの）", "ばらつき", "必要なセット数", "使ったセット数",
                "学習率の範囲の端を選んだセット"), values), "",
        "## 止める規則に当たった条件", "", *(table(("seed", "step", "理由"), stopped) if stopped else ["なし"]), "",
        "## 副の値（合否に使わない。空欄は、90%をまたがなかったもの）", "",
        "- (a) 中心に残る雑音を直さない場合の値。1セットでもまたがなければ空欄。",
        "- (b) 3つのバッチの割合を全セットで平均してから読んだ値。", "",
        *table(("seed", "step", "新しい値", "(a)", "(a)でまたいだセット", "(b)", "真ん中のバッチ", "かたまりの点数",
                "学習率の範囲（最良値の何倍か）"), sides), ""])


def analyze(place):
    res = RUN.plain(compute(place, collect(place)))
    R.write_json(place.results / "todo2_analysis.json", res)
    text = tables(res)
    (place.results / "todo2_tables.md").write_text(text)
    print(text)
    print(f"written: {place.results}/todo2_analysis.json and todo2_tables.md")
    return 0
