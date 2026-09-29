"""Check 1 of 2026-09-28 (SLURM): purpose / settings / criteria / result table and a job-timeline figure.

Input: a result file written by checks/check1_slurm/check.py (the newest one in $PROJECT/checks/check1_slurm/ if
--result is not given). Output, next to that file: check1_report.md (table, Japanese) and
check1_timeline.png (one bar per job: waiting in the queue, then running, coloured by the Slurm end state).
Only reads the JSON file; needs matplotlib. Runs anywhere (login node or Mac):
  python checks/check1_slurm/report.py [--result path/to/check_slurm_YYYYMMDD-HHMMSS.json]
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(os.environ.get("PROJECT", "."))
CHECK_DIR = PROJECT / "checks" / "check1_slurm"

COMMON = ("共通：H100 1基（GPU-shared）、AdamW、lr 1e-3、warmup 20、B=256、micro-batch 32、seed 5（テスト用）、"
          "BF16＋compile、train.binはメモリに読み込む、W&Bは使わない、台帳とcheckpointは確認用の場所")
CHECKS = [  # id, purpose, settings, criteria (the same criteria as in checks/check1_slurm/*.sbatch)
    ("1-A", "SLURMでGPUのジョブを1つ投げ、学習が最後まで終わるか", "300 step、制限時間30分",
     "COMPLETED・終了コード0、GPU-shared、台帳に1行（完了、300 step、H100、指定したcommitで未変更）"),
    ("1-B", "本番のように複数のジョブを同時に投げても、それぞれ完了し、台帳が壊れないか",
     "1-Aと同じrunを配列ジョブで4つ",
     "4つとも1-Aの基準を満たす、run_idの重複なし、台帳の全行がJSONとして読める"),
    ("1-C", "制限時間で止まったrunを、次のジョブで途中から続けられるか",
     "8000 step（約32分）を制限時間15分で止める（500 stepごとに保存）。後半のジョブは前半の終了後に自動で開始し、"
     "最後の保存から再開（制限時間50分）",
     "前半：TIMEOUT、台帳にfailed（SIGTERM）、保存が1つ以上。後半：前半の終了後に開始、最後の保存から再開、"
     "8000 stepで完了、残りのstepだけを実行"),
    ("1-D", "失敗したrunが失敗として記録されるか（陰性対照）",
     "小さいテスト用データでB=256・20 stepを要求し、8 step目でデータ切れにする",
     "FAILED・終了コード0以外、台帳にfailed（データ切れ）、1-Aの基準を当てるとFAILになる"),
    ("1-E", "8×の最長のrunに必要な長い制限時間が受け付けられるか", "1-Aと同じrun、制限時間8時間",
     "1-Aと同じ基準＋制限時間08:00:00"),
    ("1-C2", "1-Cの対策（案A）：制限時間の前にtrain.pyが自分で止まり、保存と台帳の記録を残し、次のジョブで再開できるか",
     "1-Cと同じ。変えたのは前半の--cap-gpu-hoursだけ（1.0時間→10分、制限時間15分）",
     "前半：正常終了（COMPLETED）で15分より前に終了、台帳にstopped_cap、止まったstepで保存（失ったstepが0）。"
     "後半：1-Cの後半と同じ"),
]

# Colours: status palette (state), chart chrome and ink (light surface).
STATE_COLOUR = {"COMPLETED": "#0ca30c", "TIMEOUT": "#fab219", "FAILED": "#d03b3b"}
OTHER_STATE = "#898781"
SURFACE, INK, INK2, MUTED, GRID, WAIT = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#d8d7cf"


def ts(s):
    try:
        return datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def limit_minutes(tl):  # sacct Timelimit: [D-]HH:MM:SS
    days, _, hms = tl.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return (int(days) if days else 0) * 1440 + h * 60 + m + s / 60


def result_of(check_id, rows):
    mine = [r for r in rows if r["group"].split()[0] == check_id]
    fails = [f"{r['group']}: {r['check']} ({r['detail']})" for r in mine if r["result"] == "FAIL"]
    passes = sum(r["result"] == "PASS" for r in mine)
    if any(r["result"] == "NOT RUN" for r in mine) or not mine:
        return "未実施", fails, passes
    return ("合格" if not fails and passes else "不合格"), fails, passes


# Intended outcome shown next to the bar, so that it is not read as a problem.
EXPECTED = {"1-D": "expected failure (negative control)"}


def fail_text(label, row, rows):
    """'FAIL: ...' for the checker rows that belong to this bar, or '' if none failed."""
    cid, _, rest = label.partition(" ")
    fails = []
    for r in rows:
        g = r["group"]
        if r["result"] != "FAIL" or g.split()[0] != cid:
            continue
        if rest.startswith("task") and not g.endswith(f"task {row['JobID']}"):
            continue
        if rest.startswith("part") and not g.endswith(rest):
            continue
        no_record = r["check"].startswith("exactly one ledger record") and str(r["detail"]).startswith("0 record")
        fails.append("no ledger record" if no_record else r["check"])
    return "FAIL: " + "; ".join(fails) if fails else ""


def job_bars(sacct):
    bars = []  # (label, row)
    for label, rows in sacct.items():
        if isinstance(rows, str):
            continue
        for row in rows:
            name = label if len(rows) == 1 else f"{label} task {row['JobID'].split('_')[-1]}"
            bars.append((name, row))
    order = ["1-A", "1-B", "1-C part 1", "1-C part 2", "1-D", "1-E", "1-C2 part 1", "1-C2 part 2"]
    return sorted(bars, key=lambda b: (next(i for i, o in enumerate(order) if b[0].startswith(o)), b[0]))


def draw(sacct, rows, title, commits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    bars = [b for b in job_bars(sacct) if ts(b[1]["Submit"])]
    if not bars:
        return False
    t0 = min(ts(r["Submit"]) for _, r in bars)
    mins = lambda t: (t - t0).total_seconds() / 60
    ends = [mins(ts(r["End"])) for _, r in bars if ts(r["End"])]
    xmax = max(ends + [1.0]) * 1.35

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(bars) + 1.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    names = {}
    for i, (label, r) in enumerate(bars):
        y = len(bars) - 1 - i
        sub, start, end = ts(r["Submit"]), ts(r["Start"]), ts(r["End"])
        state = r["State"].split()[0]
        if start:
            ax.barh(y, mins(start) - mins(sub), left=mins(sub), height=0.22, color=WAIT, edgecolor=SURFACE, linewidth=1)
        if start and end:
            ax.barh(y, max(mins(end) - mins(start), 0.05), left=mins(start), height=0.5,
                    color=STATE_COLOUR.get(state, OTHER_STATE), edgecolor=SURFACE, linewidth=2)
            lim = mins(start) + limit_minutes(r["Timelimit"])
            on_scale = lim <= xmax
            note = "" if on_scale else f"  (limit {r['Timelimit']}, off scale)"
            if on_scale:
                ax.plot([lim, lim], [y - 0.34, y + 0.34], color=INK, linewidth=1.2)
            extra = [t for t in (EXPECTED.get(label, ""), fail_text(label, r, rows)) if t]
            text = f"{state}  {r['Elapsed']}{note}" + "".join(f"  |  {t}" for t in extra)
            # the text starts right of both the bar and the time-limit line, so the line never crosses it
            x_text = max(mins(end), lim if on_scale else 0) + xmax * 0.01
            ax.text(x_text, y, text, va="center", ha="left", fontsize=7.5, color=INK2,
                    fontweight="bold" if fail_text(label, r, rows) else "normal")
        else:
            ax.text(mins(sub) + xmax * 0.01, y, f"{state} (no start/end yet)", va="center", fontsize=7.5, color=INK2)
        names[label] = (y, r)
    # dependency: part 2 may start only after part 1 has ended
    for first, second in (("1-C part 1", "1-C part 2"), ("1-C2 part 1", "1-C2 part 2")):
        if first not in names or second not in names:
            continue
        (y1, r1), (y2, r2) = names[first], names[second]
        if ts(r1["End"]) and ts(r2["Start"]):
            ax.annotate("", xy=(mins(ts(r2["Start"])), y2 + 0.28), xytext=(mins(ts(r1["End"])), y1 - 0.28),
                        arrowprops=dict(arrowstyle="->", color=INK2, linewidth=1))
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in reversed(bars)], fontsize=8, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, len(bars) - 0.3)
    ax.set_xlabel(f"minutes since {t0:%Y-%m-%d %H:%M} (US Eastern; the first job was submitted)", fontsize=8,
                  color=INK2)
    ax.tick_params(axis="x", labelsize=7.5, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    handles = [Patch(color=WAIT, label="waiting in the queue")]
    seen = {r["State"].split()[0] for _, r in bars}
    handles += [Patch(color=c, label=f"running, ended {s}") for s, c in STATE_COLOUR.items() if s in seen]
    handles += [Line2D([0], [0], color=INK, linewidth=1.2, label="time limit of the job")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.2 / len(bars)),
              ncol=len(handles), fontsize=7, frameon=False, labelcolor=INK2)
    last = max(ts(r["End"]) for _, r in bars if ts(r["End"]))
    ax.set_title(f"{title}\njobs {t0:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} (US Eastern); {commits}",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)  # keep text right of the axes
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", help="check_slurm_*.json (default: the newest one in $PROJECT/checks/check1_slurm)")
    p.add_argument("--note", default="", help="text added to the figure title")
    args = p.parse_args()
    path = Path(args.result) if args.result else max(CHECK_DIR.glob("check_slurm_*.json"), key=os.path.getmtime)
    res = json.loads(path.read_text())
    rows, sacct = res["rows"], res.get("sacct", {})
    commit = str(res["args"].get("expect_commit"))[:10]
    c2 = res["args"].get("expect_commit_c2")
    c2 = str(c2)[:10] if c2 and any(k.startswith("1-C2") for k in sacct) else None
    day = res["time"][:10]

    lines = [f"# 確認1（SLURM）の結果（{day}）", "",
             f"- 全体の判定：{'合格' if res['passed'] else '不合格または未実施あり'}"
             f"（PASS {res['counts']['PASS']}、FAIL {res['counts']['FAIL']}、未実施 {res['counts']['NOT RUN']}）",
             f"- コード：1-A〜1-E commit {commit}" + (f"、1-C2 commit {c2}" if c2 else "") +
             f"。判定スクリプトの出力：{path.name}",
             f"- {COMMON}", "",
             "| 確認 | 目的 | 設定 | 合格の基準（実行前に固定） | 結果 |", "|---|---|---|---|---|"]
    all_fails = []
    for cid, purpose, setting, criteria in CHECKS:
        verdict, fails, passes = result_of(cid, rows)
        jobs = [r for label, rs in sacct.items() if label.split()[0] == cid and not isinstance(rs, str) for r in rs]
        runs = "、".join(f"{r['State'].split()[0]} {r['Elapsed']}" for r in jobs)
        detail = f"{verdict}（PASS {passes}" + (f"、FAIL {len(fails)}" if fails else "") + "）" + \
                 (f"。ジョブ：{runs}" if runs else "")
        lines.append(f"| {cid} | {purpose} | {setting} | {criteria} | {detail} |")
        all_fails += fails
    lines += ["", "![ジョブの時間の図](check1_timeline.png)", "",
              "図：横棒1本が1つのジョブ。灰色の細い棒はキューで待っていた時間、色の棒は実行中の時間で、色は終わり方"
              "（緑＝正常終了、黄＝制限時間で停止、赤＝失敗）。黒い縦線はそのジョブの制限時間。"
              "矢印は1-C・1-C2の後半が前半の終了を待って始まったことを示す。"]
    if all_fails:
        lines += ["", "## 不合格の項目", ""] + [f"- {f}" for f in all_fails]
    md = path.parent / "check1_report.md"
    md.write_text("\n".join(lines) + "\n")
    png = path.parent / "check1_timeline.png"
    commits = f"code: 1-A..1-E {commit}" + (f", 1-C2 {c2}" if c2 else "")
    drew = draw(sacct, rows, f"Check 1 (SLURM): job timeline{args.note}", commits, png)
    print(f"written: {md}" + (f"\nwritten: {png}" if drew else "\nno figure: no sacct times in the result file"))


if __name__ == "__main__":
    main()
