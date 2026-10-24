"""exp03 TODO1: the pass criteria of todo/todo1.md for the two Track 3 records (spec 10-1 sec. 9).

    python experiments/exp03_track3_baseline/todo1_check.py --gate [--ledger-dir $PROJECT/ledger/runs]
        Login node, standard library only. The condition to go on to KL-SOAP-H (spec 10-1 sec. 7): one muonw12 job
        with all three trials complete, its code_in_log_matches true, one commit, and MuonW passing the criterion.
        Exit 0 if it holds, 1 (with the reason) if not.
    python experiments/exp03_track3_baseline/todo1_check.py --runs <dir> --repo <modded-nanogpt clone at 4ea6b93>
        Mac. <dir> holds the TODO1 ledgers and Track 3 logs copied from Ocean (any layout; a log is found by the
        SHA-256 its ledger records). The original values are recomputed from the public logs and must equal the
        constants. Writes results/todo1_runs.csv, results/todo1_verdict.json, figures/todo1_curves.png and
        figures/todo1_curves.csv (an existing file is not replaced) and prints the comparison table of todo1.md.

The criterion (todo1.md, no other judgement is added): |our mean - original mean| / sqrt(1/3 + 1/n) < 0.004 means
no significant difference (pass); n is the number of original runs; the original means are not rounded. Recorded
only: the coefficient-2 variant |diff| <= 2 x 0.0013 x sqrt(1/3 + 1/n) and the Track 3 significance rule
(3.28 - our mean) x sqrt(3) >= 0.004. With fewer than three usable runs of a record there is no verdict.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import extract_track3_code as X  # noqa: E402
import track3_ledger as L  # noqa: E402
import track3_log  # noqa: E402

THRESHOLD = 0.004  # Track 3 README: 3.08 sigma of sigma = 0.0013, one-sided p < .001
SIGMA = 0.0013
TARGET = 3.28
N_OURS = 3
STEP_LOSS_PER_100 = 0.0045  # Track 3 README, Pairwise statistical significance
# Original means, unrounded (todo1.md; spec 10-1 sec. 9): #12 the 20 runs at step 3325, #19 seeds 1-6 at step 3125
ORIGINAL = dict(
    muonw12=dict(name="MuonW", mean=Fraction(3279047, 1000000), n=20, compare_step=3325, train_steps=3350),
    klsoaph19=dict(name="KL-SOAP-H", mean=Fraction(983401, 300000), n=6, compare_step=3125, train_steps=3125),
)
SEEDS = L.RECORDS["klsoaph19"]["seeds"]
OUTPUTS = dict(runs=HERE / "results" / "todo1_runs.csv", verdict=HERE / "results" / "todo1_verdict.json",
               png=HERE / "figures" / "todo1_curves.png", curves=HERE / "figures" / "todo1_curves.csv")
PASS, FAIL = "no significant difference (pass)", "significant difference (fail)"
STOPPED, MISSING = "no verdict (stopped)", "no verdict (fewer than 3 runs)"
JA = {PASS: "有意な差なし（合格）", FAIL: "有意な差あり（不合格）", STOPPED: "判定なし（停止）",
      MISSING: "判定なし（runが3つそろっていない）"}


class CheckError(Exception):
    pass


def pairwise(loss_diff, step_diff, n1, n2):
    """The general Track 3 rule: (final_loss_diff + exp_stepbased_loss_diff) / sqrt(1/n1 + 1/n2)."""
    return (loss_diff + step_diff / 100 * STEP_LOSS_PER_100) / math.sqrt(1 / n1 + 1 / n2)


def tolerance(n):
    """The largest |difference of means| that passes: 0.004 x sqrt(1/3 + 1/n)."""
    return THRESHOLD * math.sqrt(1 / N_OURS + 1 / n)


def exact(value):
    """A logged 5-decimal value as an exact fraction (the float's shortest repr is the printed text)."""
    return Fraction(Decimal(repr(value)))


def verdict(values, record):
    """Every number of todo1.md's criterion for three values of one record."""
    o = ORIGINAL[record]
    if len(values) != N_OURS or not all(math.isfinite(v) for v in values):
        raise CheckError(f"{record}: {len(values)} values, {N_OURS} finite values expected")
    mean = sum(exact(v) for v in values) / N_OURS
    diff = mean - o["mean"]
    stat = abs(float(diff)) / math.sqrt(1 / N_OURS + 1 / o["n"])
    return dict(
        values=values, mean=float(mean), std=statistics.stdev(values), original_mean=float(o["mean"]),
        original_n=o["n"], diff=float(diff), statistic=stat, threshold=THRESHOLD, tolerance=tolerance(o["n"]),
        pass_range=[float(o["mean"]) - tolerance(o["n"]), float(o["mean"]) + tolerance(o["n"])],
        verdict=PASS if stat < THRESHOLD else FAIL,
        reference=dict(
            coefficient_2=dict(bound=2 * SIGMA * math.sqrt(1 / N_OURS + 1 / o["n"]),
                               passes=abs(float(diff)) <= 2 * SIGMA * math.sqrt(1 / N_OURS + 1 / o["n"])),
            track3_significance=dict(lhs=(TARGET - float(mean)) * math.sqrt(N_OURS),
                                     passes=(TARGET - float(mean)) * math.sqrt(N_OURS) >= THRESHOLD)))


def sha256_file(path):
    return L.sha256_file(path)


def trial_of(log, rec):
    k = rec["trial"] - 1
    if k >= len(log.trials):
        raise CheckError(f"{rec['run_id']}: trial {rec['trial']} is not in its log")
    return log.trials[k]


def compare_value(rec, log):
    """The val loss at the compared step, read again from the log; it must equal the ledger's."""
    value = trial_of(log, rec).val(rec["compare_step"])
    if value is None or value != rec.get("compare_val_loss"):
        raise CheckError(f"{rec['run_id']}: the log gives {value} at step {rec['compare_step']}, the ledger "
                         f"{rec.get('compare_val_loss')}")
    return value


def select(recs):
    """(used runs per record, listed-only runs, notes) by spec 10-1 sec. 9; raises CheckError where it must stop."""
    used, notes = {}, {}
    complete = [rs for rs in L.jobs(recs, "muonw12").values()
                if len(rs) == N_OURS and all(r["status"] == "complete" for r in rs)]
    if len(complete) > 1:
        raise CheckError(f"{len(complete)} muonw12 jobs have all three trials complete: "
                         f"{[rs[0]['job_id'] for rs in complete]}")
    used["muonw12"] = complete[0] if complete else []
    k_used = []
    for seed in SEEDS:
        done = [r for r in recs if r["record"] == "klsoaph19" and r["seed"] == seed and r["status"] == "complete"]
        if len(done) > 1:
            raise CheckError(f"klsoaph19 seed {seed}: {len(done)} complete runs {[r['run_id'] for r in done]}")
        k_used += done
    used["klsoaph19"] = k_used
    chosen = [r for rs in used.values() for r in rs]
    commits = {r["protocol_revision"] for r in chosen}
    if len(commits) > 1:
        raise CheckError(f"the runs used were run from different commits: {sorted(commits)}")
    bad = [r["run_id"] for r in chosen if r.get("code_in_log_matches") is not True]
    if bad:
        raise CheckError(f"code_in_log_matches is not true for {bad}")
    ids = {r["run_id"] for r in chosen}
    listed = [r for r in recs if r["run_id"] not in ids]
    if not used["muonw12"]:
        notes["muonw12"] = "no muonw12 job with all three trials complete"
    return used, listed, notes


def gate(ledger_dir):
    """(holds?, lines to print) of the condition to submit KL-SOAP-H."""
    recs = [r for r in L.load_all(ledger_dir) if r["record"] == "muonw12"]
    try:
        used, _, notes = select(recs)
    except CheckError as e:
        return False, [f"STOP: {e}"]
    rs = used["muonw12"]
    if not rs:
        lines = [f"not met: {notes['muonw12']}"]
        for job, runs in sorted(L.jobs(recs, "muonw12").items(), key=lambda x: int(x[0])):
            lines.append(f"  job {job}: " + ", ".join(f"t{r['trial']} {r['status']}" for r in runs))
        return False, lines
    values = []
    try:
        for r in rs:
            path = r.get("track3_log_path")
            if not path or not Path(path).exists() or sha256_file(path) != r.get("track3_log_sha256"):
                raise CheckError(f"{r['run_id']}: its Track 3 log {path} is missing or differs from its SHA-256")
            values.append(compare_value(r, track3_log.read(path)))
        v = verdict(values, "muonw12")
    except (CheckError, track3_log.LogError) as e:
        return False, [f"STOP: {e}"]
    lines = [f"muonw12 job {rs[0]['job_id']}: step 3325 val loss {values}, mean {v['mean']:.6f}, diff {v['diff']:+.6f}, "
             f"statistic {v['statistic']:.5f} (threshold {THRESHOLD}): {v['verdict']}"]
    if v["verdict"] != PASS:
        lines.append("not met: MuonW fails the criterion; follow the investigation order of todo1.md")
        return False, lines
    return True, lines + ["met: KL-SOAP-H may be submitted"]


# ----------------------------------------------------------------------------- the full check (Mac)

def git_bytes(repo, path):
    res = subprocess.run(["git", "-C", str(repo), "show", f"{X.COMMIT}:{path}"], capture_output=True)
    if res.returncode != 0:
        raise CheckError(f"git show {X.COMMIT}:{path} failed in {repo}")
    return res.stdout


def original_runs(repo):
    """{record: (list of Trial, {log path: sha256})} of the public logs; their means must equal the constants."""
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != X.COMMIT:
        raise CheckError(f"{repo}: HEAD is {head.stdout.strip() or '?'}, {X.COMMIT} expected")
    out = {}
    for record, paths in (("muonw12", [X.LOG_12]), ("klsoaph19", X.LOGS_19)):
        trials, shas = [], {}
        for path in paths:
            data = git_bytes(repo, path)
            shas[path] = hashlib.sha256(data).hexdigest()
            trials += track3_log.parse(data).trials
        o = ORIGINAL[record]
        values = [t.val(o["compare_step"]) for t in trials]
        if len(values) != o["n"] or None in values:
            raise CheckError(f"{record}: {len(values)} original runs with step {o['compare_step']}, {o['n']} expected")
        mean = sum(exact(v) for v in values) / len(values)
        if mean != o["mean"]:
            raise CheckError(f"{record}: the public logs give the mean {float(mean)!r}, the constant is "
                             f"{float(o['mean'])!r}")
        out[record] = (trials, shas)
    return out


def load_runs(runs_dir):
    """(TODO1 ledger records with their file, {sha256: log path}) found anywhere under runs_dir."""
    runs_dir = Path(runs_dir)
    recs = []
    for path in sorted(runs_dir.rglob(f"{L.GROUP}_*.json")):
        rec = L.read_ledger(path)
        if rec.get("experiment") == L.EXPERIMENT and rec.get("record") in L.RECORDS:
            rec["_file"] = path
            recs.append(rec)
    logs = {}
    for path in sorted(runs_dir.rglob("*.txt")):
        logs.setdefault(sha256_file(path), path)
    return recs, logs


def log_of(rec, logs):
    path = logs.get(rec.get("track3_log_sha256"))
    return None if path is None else (path, track3_log.read(path))


def script_commit():
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def run_row(rec, logs, used_ids):
    found = log_of(rec, logs)
    trial = None if found is None else (trial_of(found[1], rec) if rec["trial"] <= len(found[1].trials) else None)
    last = None if trial is None else trial.last()
    return dict(record=ORIGINAL[rec["record"]]["name"], run_id=rec["run_id"],
                trial_or_seed=f"t{rec['trial']}" if rec["record"] == "muonw12" else f"s{rec['seed']}",
                job_id=rec["job_id"], status=rec["status"], used="yes" if rec["run_id"] in used_ids else "no",
                compare_step=rec["compare_step"],
                compare_val_loss=None if trial is None else trial.val(rec["compare_step"]),
                train_time_s=None if last is None else last.train_time,
                wandb_run=rec.get("wandb_url") or rec["run_id"])


def check(runs_dir, repo):
    """Everything the full check writes, computed before anything is written."""
    originals = original_runs(repo)
    recs, logs = load_runs(runs_dir)
    used, listed, notes = select(recs)
    results = {}
    for record in ORIGINAL:
        rs = used[record]
        values = []
        for r in rs:
            found = log_of(r, logs)
            if found is None:
                raise CheckError(f"{r['run_id']}: no file under {runs_dir} has its log's SHA-256 "
                                 f"{r.get('track3_log_sha256')}")
            values.append(compare_value(r, found[1]))
        if len(values) == N_OURS:
            results[record] = verdict(values, record)
        else:
            results[record] = dict(values=values, verdict=MISSING)
    if not used["klsoaph19"] and not any(r["record"] == "klsoaph19" for r in recs) \
            and results["muonw12"]["verdict"] != PASS:
        results["klsoaph19"]["verdict"] = STOPPED  # the condition to go on was not met (todo1.md step 6)
    used_ids = {r["run_id"] for rs in used.values() for r in rs}
    rows = [run_row(r, logs, used_ids) for r in sorted(recs, key=lambda r: (r["record"] != "muonw12", r["run_id"]))]
    inputs = {str(r["_file"]): sha256_file(r["_file"]) for r in recs}
    for r in recs:
        found = log_of(r, logs)
        if found is not None:
            inputs[str(found[0])] = r["track3_log_sha256"]
    for record, (_, shas) in originals.items():
        inputs.update({f"{X.COMMIT}:{p}": s for p, s in shas.items()})
    payload = dict(script="experiments/exp03_track3_baseline/todo1_check.py", script_commit=script_commit(),
                   criterion="|mean - original mean| / sqrt(1/3 + 1/n) < 0.004 (todo/todo1.md)",
                   results=results, notes=notes, used={k: [r["run_id"] for r in v] for k, v in used.items()},
                   listed_only=[r["run_id"] for r in listed], inputs=inputs)
    curves = curve_rows(originals, used, logs)
    return rows, payload, curves


def curve_rows(originals, used, logs):
    """Rows of figures/todo1_curves.csv: our runs, and the mean, min and max of the original runs at each step."""
    rows = []
    for record, (trials, _) in originals.items():
        name = ORIGINAL[record]["name"]
        steps = sorted({p.step for t in trials for p in t.points})
        for s in steps:
            vals = [v for v in (t.val(s) for t in trials) if v is not None]
            for series, v in (("original_mean", statistics.fmean(vals)), ("original_min", min(vals)),
                              ("original_max", max(vals))):
                rows.append(dict(record=name, series=series, step=s, val_loss=v))
        for r in used[record]:
            trial = trial_of(log_of(r, logs)[1], r)
            rows += [dict(record=name, series=r["run_id"], step=p.step, val_loss=p.val_loss) for p in trial.points]
    return rows


def csv_text(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("" if row[k] is None else row[k]) for k in fields})
    return buf.getvalue()


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for row, record in zip(axes, ORIGINAL):
        o = ORIGINAL[record]
        mine = [c for c in curves if c["record"] == o["name"]]
        band = {s: {} for s in sorted({c["step"] for c in mine if c["series"].startswith("original_")})}
        for c in mine:
            if c["series"].startswith("original_"):
                band[c["step"]][c["series"]] = c["val_loss"]
        ours = sorted({c["series"] for c in mine if not c["series"].startswith("original_")})
        for ax, start in zip(row, (0, 0.9 * o["train_steps"])):
            steps = [s for s in band if s >= start]
            ax.fill_between(steps, [band[s]["original_min"] for s in steps], [band[s]["original_max"] for s in steps],
                            color="0.85", label=f"original runs, min-max (n={o['n']})")
            ax.plot(steps, [band[s]["original_mean"] for s in steps], color="0.2", lw=1.5,
                    label="original runs, mean")
            for series in ours:
                pts = [(c["step"], c["val_loss"]) for c in mine if c["series"] == series and c["step"] >= start]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.2, marker="o", ms=2.5,
                        label=series.replace(f"{L.GROUP}_", ""))
            ax.axvline(o["compare_step"], color="0.5", ls=":", lw=1)
            ax.set_xlabel("step")
            ax.set_ylabel("val loss")
            if start == 0:
                ax.set_ylim(3.2, 4.5)
                ax.set_title(f"{o['name']}: val loss (y axis cut at 4.5)")
            else:
                ax.set_title(f"{o['name']}: last 10% of the steps (dotted: step {o['compare_step']})")
            ax.legend(fontsize=8)
            ax.grid(True, color="0.9")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(results):
    lines = ["| 記録 | 元の平均（n） | 自分たちの平均（n＝3） | 標準偏差 | 差 | 統計量 | 判定 |",
             "|---|---|---|---|---|---|---|"]
    for record, o in ORIGINAL.items():
        r = results[record]
        orig = f"{float(o['mean']):.6f}（{o['n']}）" if record == "muonw12" else f"{float(o['mean']):.7f}（{o['n']}）"
        if "mean" in r:
            lines.append(f"| {o['name']} | {orig} | {r['mean']:.6f} | {r['std']:.5f} | {r['diff']:+.6f} | "
                         f"{r['statistic']:.5f} | {JA[r['verdict']]} |")
        else:
            lines.append(f"| {o['name']} | {orig} | | | | | {JA[r['verdict']]} |")
    lines += ["", "| 記録 | 係数2の案 | Track 3の有意性の規則 |", "|---|---|---|"]
    for record, o in ORIGINAL.items():
        ref = results[record].get("reference")
        if ref is None:
            lines.append(f"| {o['name']} | | |")
            continue
        c2, t3 = ref["coefficient_2"], ref["track3_significance"]
        lines.append(f"| {o['name']} | {'範囲内' if c2['passes'] else '範囲外'}（差の絶対値≤{c2['bound']:.5f}） | "
                     f"{'満たす' if t3['passes'] else '満たさない'}（{t3['lhs']:.5f}） |")
    return "\n".join(lines)


def write_outputs(rows, payload, curves):
    existing = [str(p) for p in OUTPUTS.values() if p.exists()]
    if existing:
        raise CheckError(f"output files exist and are not replaced: {existing}")
    for p in OUTPUTS.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS["runs"], "x") as f:
        f.write(csv_text(rows, ["record", "trial_or_seed", "job_id", "run_id", "status", "used", "compare_step",
                                "compare_val_loss", "train_time_s", "wandb_run"]))
    with open(OUTPUTS["verdict"], "x") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUTPUTS["curves"], "x") as f:
        f.write(csv_text(curves, ["record", "series", "step", "val_loss"]))
    plot(curves, OUTPUTS["png"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--ledger-dir", default=os.path.join(os.environ.get("PROJECT", ""), "ledger", "runs"))
    ap.add_argument("--runs")
    ap.add_argument("--repo")
    args = ap.parse_args(argv)
    if args.gate:
        ok, lines = gate(args.ledger_dir)
        print("\n".join(lines))
        return 0 if ok else 1
    if not (args.runs and args.repo):
        ap.error("give --gate, or both --runs and --repo")
    try:
        rows, payload, curves = check(args.runs, Path(args.repo).expanduser())
        write_outputs(rows, payload, curves)
    except (CheckError, track3_log.LogError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    print(markdown(payload["results"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
