"""exp03 TODO1: the condition to go on and the pass criterion of todo/todo1.md for the Track 3 record #36 (spec 10-1
sec. 9 as changed by revision 1 R5).

    python experiments/exp03_track3_baseline/todo1_check.py --gate [--ledger-dir $PROJECT/ledger/runs]
        Login node, standard library only. The condition to submit reps 2 and 3: exactly one complete muon36 rep 1
        run, its val losses all finite, its code_in_log_matches true, and |r1 - original mean| / sqrt(1/1 + 1/10)
        < 0.004. Exit 0 if it holds, 1 (with the reason) if not.
    python experiments/exp03_track3_baseline/todo1_check.py --runs <dir> --repo <modded-nanogpt clone at 4ea6b93>
            [--out <out dir>]
        Mac. <dir> holds the TODO1 ledgers and Track 3 logs copied from Ocean (any layout; a log is found by the
        SHA-256 its ledger records). The original mean is recomputed from the 10 public #36 logs and must equal the
        constant. Writes results/todo1_runs.csv, results/todo1_verdict.json, figures/todo1_curves.png and
        figures/todo1_curves.csv, or these four files in <out dir> with --out (an existing file is not replaced),
        and prints the tables of todo1.md. --out is for the check after r1 (curves against the public band, the
        condition to go on, no verdict), so that results/ and figures/ stay free for the verdict after r3.

The criterion (todo1.md, no other judgement is added): |our mean - original mean| / sqrt(1/3 + 1/10) < 0.004 means
no significant difference (pass); the original mean is not rounded. Recorded only: the coefficient-2 variant
|diff| <= 2 x 0.0013 x sqrt(1/3 + 1/10) and the Track 3 significance rule (3.28 - our mean) x sqrt(3) >= 0.004.
Without one complete run for each of reps 1-3 there is no verdict.
Observation only (never a judgement): the val loss of each run used at steps 125 and 250, and whether the runs agree
to 5 decimals, as a clue to whether separate processes start from the same initialization (todo1.md, unverified; the
10 public runs differ at step 125).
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
N_GATE = 1  # the condition to go on puts r1 into the same rule as one run (todo1.md)
STEP_LOSS_PER_100 = 0.0045  # Track 3 README, Pairwise statistical significance
RECORD = "muon36"
REPS = L.RECORDS[RECORD]["reps"]
# The original mean, unrounded (todo1.md; revision 1 R1): the 10 #36 runs at step 3250
ORIGINAL = dict(name="#36", mean=Fraction(3278659, 1000000), n=10, compare_step=3250, train_steps=3250)
OUTPUTS = dict(runs=HERE / "results" / "todo1_runs.csv", verdict=HERE / "results" / "todo1_verdict.json",
               png=HERE / "figures" / "todo1_curves.png", curves=HERE / "figures" / "todo1_curves.csv")
OBSERVED_STEPS = (125, 250)
PASS, FAIL = "no significant difference (pass)", "significant difference (fail)"
STOPPED, MISSING = "no verdict (stopped)", "no verdict (fewer than 3 runs)"
JA = {PASS: "有意な差なし（合格）", FAIL: "有意な差あり（不合格）", STOPPED: "判定なし（停止）",
      MISSING: "判定なし（runが3つそろっていない）"}


class CheckError(Exception):
    pass


def pairwise(loss_diff, step_diff, n1, n2):
    """The general Track 3 rule: (final_loss_diff + exp_stepbased_loss_diff) / sqrt(1/n1 + 1/n2)."""
    return (loss_diff + step_diff / 100 * STEP_LOSS_PER_100) / math.sqrt(1 / n1 + 1 / n2)


def tolerance(n, n_ours=N_OURS):
    """The largest |difference of means| that passes: 0.004 x sqrt(1/n_ours + 1/n)."""
    return THRESHOLD * math.sqrt(1 / n_ours + 1 / n)


def exact(value):
    """A logged 5-decimal value as an exact fraction (the float's shortest repr is the printed text)."""
    return Fraction(Decimal(repr(value)))


def gate_value(value):
    """The numbers of the condition to go on for the r1 value."""
    diff = exact(value) - ORIGINAL["mean"]
    stat = abs(float(diff)) / math.sqrt(1 / N_GATE + 1 / ORIGINAL["n"])
    return dict(value=value, diff=float(diff), statistic=stat, threshold=THRESHOLD,
                tolerance=tolerance(ORIGINAL["n"], N_GATE), holds=stat < THRESHOLD)


def verdict(values):
    """Every number of todo1.md's criterion for the three values."""
    o = ORIGINAL
    if len(values) != N_OURS or not all(math.isfinite(v) for v in values):
        raise CheckError(f"{len(values)} values, {N_OURS} finite values expected")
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


def of_rep(recs, rep):
    return [r for r in recs if r["record"] == RECORD and r["rep"] == rep]


def select(recs):
    """({rep: run used}, listed-only runs, notes) by revision 1 R5; raises CheckError where it must stop."""
    used, notes = {}, {}
    for rep in REPS:
        done = [r for r in of_rep(recs, rep) if r["status"] == "complete"]
        if len(done) > 1:
            raise CheckError(f"{RECORD} rep {rep}: {len(done)} complete runs {[r['run_id'] for r in done]}")
        if done:
            used[rep] = done[0]
        else:
            notes[f"r{rep}"] = f"no complete {RECORD} rep {rep} run"
    chosen = list(used.values())
    commits = {r["protocol_revision"] for r in chosen}
    if len(commits) > 1:
        raise CheckError(f"the runs used were run from different commits: {sorted(commits)}")
    bad = [r["run_id"] for r in chosen if r.get("code_in_log_matches") is not True]
    if bad:
        raise CheckError(f"code_in_log_matches is not true for {bad}")
    ids = {r["run_id"] for r in chosen}
    listed = [r for r in recs if r["run_id"] not in ids]
    return used, listed, notes


def gate_runs(recs, load):
    """(holds?, lines to print, numbers or None) of the condition to go on; load(rec) gives the run's Log or raises
    CheckError."""
    r1 = of_rep(recs, 1)
    done = [r for r in r1 if r["status"] == "complete"]
    if len(done) > 1:
        return False, [f"STOP: {RECORD} rep 1: {len(done)} complete runs {[r['run_id'] for r in done]}"], None
    if not done:
        return False, [f"not met: no complete {RECORD} rep 1 run"] + [
            f"  {r['run_id']}: {r['status']}" + (f" ({r['status_note']})" if r.get("status_note") else "")
            for r in sorted(r1, key=lambda r: int(r["job_id"]))], None
    r = done[0]
    if r.get("code_in_log_matches") is not True:
        return False, [f"not met: code_in_log_matches is not true for {r['run_id']}"], None
    try:
        log = load(r)
        trial = trial_of(log, r)
        if not trial.finite():
            return False, [f"not met: {r['run_id']} has a non-finite val loss"], None
        value = compare_value(r, log)
    except (CheckError, track3_log.LogError) as e:
        return False, [f"STOP: {e}"], None
    g = gate_value(value)
    g.update(run_id=r["run_id"], job_id=r["job_id"], train_time_s=trial.last().train_time,
             gpu_model=r.get("gpu_model"), gpu_memory_total=r.get("gpu_memory_total"),
             gpu_memory_used_max_mib=r.get("gpu_memory_used_max_mib"), gpu_memory_samples=r.get("gpu_memory_samples"),
             gpu_memory_note=r.get("gpu_memory_note"))
    used_mib = g["gpu_memory_used_max_mib"]
    memory = (f"largest memory.used {used_mib} MiB over {g['gpu_memory_samples']} nvidia-smi samples"
              if used_mib is not None else f"largest memory.used unknown ({g['gpu_memory_note']})")
    lines = [f"{r['run_id']} (job {r['job_id']}): step {ORIGINAL['compare_step']} val loss {value:.5f}, "
             f"diff {g['diff']:+.6f} from {float(ORIGINAL['mean']):.6f}, statistic {g['statistic']:.5f} "
             f"(|diff| / sqrt(1/1 + 1/{ORIGINAL['n']}), threshold {THRESHOLD}; |diff| < {g['tolerance']:.7f})",
             f"  train_time {g['train_time_s']:.3f} s; GPU {g['gpu_model']} ({g['gpu_memory_total'] or '?'} in all), "
             f"{memory} (recorded, not used by the condition)"]
    if not g["holds"]:
        lines.append("not met: r1 differs significantly from #36; reps 2 and 3 are not run. Follow the "
                     "investigation order of todo1.md")
        return False, lines, g
    return True, lines + ["met: reps 2 and 3 may be submitted"], g


def gate(ledger_dir):
    """(holds?, lines to print) of the condition to go on, from the ledgers and the logs they name (login node)."""
    def load(rec):
        path = rec.get("track3_log_path")
        if not path or not Path(path).exists() or sha256_file(path) != rec.get("track3_log_sha256"):
            raise CheckError(f"{rec['run_id']}: its Track 3 log {path} is missing or differs from its SHA-256")
        return track3_log.read(path)
    ok, lines, _ = gate_runs(L.load_all(ledger_dir), load)
    return ok, lines


# ----------------------------------------------------------------------------- the full check (Mac)

def git_bytes(repo, path):
    res = subprocess.run(["git", "-C", str(repo), "show", f"{X.COMMIT}:{path}"], capture_output=True)
    if res.returncode != 0:
        raise CheckError(f"git show {X.COMMIT}:{path} failed in {repo}")
    return res.stdout


def original_runs(repo):
    """(list of Trial, {log path: sha256}) of the 10 public #36 logs; their mean must equal the constant."""
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != X.COMMIT:
        raise CheckError(f"{repo}: HEAD is {head.stdout.strip() or '?'}, {X.COMMIT} expected")
    try:
        paths = X.log_paths_36(repo)
    except X.ExtractError as e:
        raise CheckError(str(e)) from None
    trials, shas = [], {}
    for path in paths:
        data = git_bytes(repo, path)
        shas[path] = hashlib.sha256(data).hexdigest()
        log = track3_log.parse(data)
        if len(log.trials) != 1:  # each #36 run was its own process (revision 1 R1)
            raise CheckError(f"{path}: {len(log.trials)} trials, 1 expected")
        trials += log.trials
    o = ORIGINAL
    values = [t.val(o["compare_step"]) for t in trials]
    if len(values) != o["n"] or None in values:
        raise CheckError(f"{len(values)} original runs with step {o['compare_step']}, {o['n']} expected")
    mean = sum(exact(v) for v in values) / len(values)
    if mean != o["mean"]:
        raise CheckError(f"the public logs give the mean {float(mean)!r}, the constant is {float(o['mean'])!r}")
    return trials, shas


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
    return dict(record=ORIGINAL["name"], rep=f"r{rec['rep']}", run_id=rec["run_id"], job_id=rec["job_id"],
                status=rec["status"], used="yes" if rec["run_id"] in used_ids else "no",
                compare_step=rec["compare_step"],
                compare_val_loss=None if trial is None else trial.val(rec["compare_step"]),
                train_time_s=None if last is None else last.train_time,
                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"), gpu_memory_total=rec.get("gpu_memory_total"),
                wandb_run=rec.get("wandb_url") or rec["run_id"])


def check(runs_dir, repo):
    """Everything the full check writes, computed before anything is written."""
    originals = original_runs(repo)
    recs, logs = load_runs(runs_dir)
    used, listed, notes = select(recs)

    def load(rec):
        found = log_of(rec, logs)
        if found is None:
            raise CheckError(f"{rec['run_id']}: no file under {runs_dir} has its log's SHA-256 "
                             f"{rec.get('track3_log_sha256')}")
        return found[1]
    values = [compare_value(r, load(r)) for _, r in sorted(used.items())]
    gate_ok, gate_lines, gate_numbers = gate_runs(recs, load)
    if len(values) == N_OURS:
        result = verdict(values)
    else:
        result = dict(values=values, verdict=MISSING)
        if not gate_ok and not any(of_rep(recs, rep) for rep in REPS if rep != 1):
            result["verdict"] = STOPPED  # reps 2 and 3 were not run: the condition to go on did not hold
    used_ids = {r["run_id"] for r in used.values()}
    rows = [run_row(r, logs, used_ids) for r in sorted(recs, key=lambda r: (r["rep"], int(r["job_id"])))]
    inputs = {str(r["_file"]): sha256_file(r["_file"]) for r in recs}
    for r in recs:
        found = log_of(r, logs)
        if found is not None:
            inputs[str(found[0])] = r["track3_log_sha256"]
    inputs.update({f"{X.COMMIT}:{p}": s for p, s in originals[1].items()})
    payload = dict(script="experiments/exp03_track3_baseline/todo1_check.py", script_commit=script_commit(),
                   criterion="|mean - original mean| / sqrt(1/3 + 1/10) < 0.004 (todo/todo1.md)",
                   gate=dict(criterion="|r1 - original mean| / sqrt(1/1 + 1/10) < 0.004 (todo/todo1.md)",
                             holds=gate_ok, lines=gate_lines, numbers=gate_numbers),
                   result=result, notes=notes, used={f"r{k}": r["run_id"] for k, r in sorted(used.items())},
                   listed_only=[r["run_id"] for r in listed], inputs=inputs)
    payload["observations"] = observations(used, load)
    curves = curve_rows(originals[0], used, logs)
    return rows, payload, curves


def observations(used, load):
    """The val loss of each run used at OBSERVED_STEPS, and whether the runs agree to 5 decimals (None with fewer
    than two runs or a missing value). Recorded only."""
    out = dict(note="observation only, not used by any judgement: do separately started runs agree early on?",
               steps={})
    for step in OBSERVED_STEPS:
        values = [dict(rep=rep, run_id=r["run_id"], val_loss=trial_of(load(r), r).val(step))
                  for rep, r in sorted(used.items())]
        known = [v["val_loss"] for v in values if v["val_loss"] is not None]
        same = None if len(known) < 2 or len(known) != len(values) else len({f"{v:.5f}" for v in known}) == 1
        out["steps"][str(step)] = dict(values=values, same_to_5_decimals=same)
    return out


def outputs(out_dir=None):
    """The four output paths: results/ and figures/ by default, or all in out_dir."""
    if out_dir is None:
        return OUTPUTS
    out_dir = Path(out_dir)
    return {k: out_dir / p.name for k, p in OUTPUTS.items()}


def curve_rows(trials, used, logs):
    """Rows of figures/todo1_curves.csv: our runs, and the mean, min and max of the original runs at each step."""
    rows = []
    for s in sorted({p.step for t in trials for p in t.points}):
        vals = [v for v in (t.val(s) for t in trials) if v is not None]
        for series, v in (("original_mean", statistics.fmean(vals)), ("original_min", min(vals)),
                          ("original_max", max(vals))):
            rows.append(dict(series=series, step=s, val_loss=v))
    for _, r in sorted(used.items()):
        trial = trial_of(log_of(r, logs)[1], r)
        rows += [dict(series=r["run_id"], step=p.step, val_loss=p.val_loss) for p in trial.points]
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
    o = ORIGINAL
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    band = {s: {} for s in sorted({c["step"] for c in curves if c["series"].startswith("original_")})}
    for c in curves:
        if c["series"].startswith("original_"):
            band[c["step"]][c["series"]] = c["val_loss"]
    ours = sorted({c["series"] for c in curves if not c["series"].startswith("original_")})
    for ax, start in zip(axes, (0, 0.9 * o["train_steps"])):
        steps = [s for s in band if s >= start]
        ax.fill_between(steps, [band[s]["original_min"] for s in steps], [band[s]["original_max"] for s in steps],
                        color="0.85", label=f"original runs, min-max (n={o['n']})")
        ax.plot(steps, [band[s]["original_mean"] for s in steps], color="0.2", lw=1.5, label="original runs, mean")
        for series in ours:
            pts = [(c["step"], c["val_loss"]) for c in curves if c["series"] == series and c["step"] >= start]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.2, marker="o", ms=2.5,
                    label=series.replace(f"{L.GROUP}_", ""))
        ax.axvline(o["compare_step"], color="0.5", ls=":", lw=1)
        ax.set_xlabel("step")
        ax.set_ylabel("val loss")
        if start == 0:
            ax.set_ylim(3.2, 4.5)
            ax.set_title(f"{o['name']} Muon: val loss (y axis cut at 4.5)")
        else:
            ax.set_title(f"{o['name']} Muon: last 10% of the steps (dotted: step {o['compare_step']})")
        ax.legend(fontsize=8)
        ax.grid(True, color="0.9")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(payload):
    """The tables of todo1.md's results section: the condition to go on, the comparison and the reference rules."""
    o, r, g = ORIGINAL, payload["result"], payload["gate"]
    n = g["numbers"]
    lines = ["| r1の値 | 差 | 統計量（n＝1） | 判定 |", "|---|---|---|---|"]
    status = "続行" if g["holds"] else "停止"
    lines.append(f"| {n['value']:.5f} | {n['diff']:+.6f} | {n['statistic']:.5f} | {status} |" if n
                 else f"| | | | {status} |")
    lines += ["", "| 記録 | 元の平均（n） | 自分たちの平均（n＝3） | 標準偏差 | 差 | 統計量 | 判定 |",
              "|---|---|---|---|---|---|---|"]
    orig = f"{float(o['mean']):.6f}（{o['n']}）"
    if "mean" in r:
        lines.append(f"| {o['name']} | {orig} | {r['mean']:.6f} | {r['std']:.5f} | {r['diff']:+.6f} | "
                     f"{r['statistic']:.5f} | {JA[r['verdict']]} |")
    else:
        lines.append(f"| {o['name']} | {orig} | | | | | {JA[r['verdict']]} |")
    lines += ["", "| 記録 | 係数2の案 | Track 3の有意性の規則 |", "|---|---|---|"]
    ref = r.get("reference")
    if ref is None:
        lines.append(f"| {o['name']} | | |")
    else:
        c2, t3 = ref["coefficient_2"], ref["track3_significance"]
        lines.append(f"| {o['name']} | {'範囲内' if c2['passes'] else '範囲外'}（差の絶対値≤{c2['bound']:.5f}） | "
                     f"{'満たす' if t3['passes'] else '満たさない'}（{t3['lhs']:.5f}） |")
    obs = payload.get("observations")
    if obs:
        lines += ["", "観察（判定には使わない）："]
        for step, entry in obs["steps"].items():
            vals = "、".join(f"r{v['rep']} " + ("なし" if v["val_loss"] is None else f"{v['val_loss']:.5f}")
                            for v in entry["values"]) or "runなし"
            same = entry["same_to_5_decimals"]
            verdict_ja = ("runが2つ未満か値がないので比べられない" if same is None
                          else "小数5桁まで同じ" if same else "小数5桁で違う")
            lines.append(f"- step {step} のval loss：{vals}（{verdict_ja}）")
    return "\n".join(lines)


def write_outputs(rows, payload, curves, paths=None):
    paths = OUTPUTS if paths is None else paths
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing:
        raise CheckError(f"output files exist and are not replaced: {existing}")
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(paths["runs"], "x") as f:
        f.write(csv_text(rows, ["record", "rep", "job_id", "run_id", "status", "used", "compare_step",
                                "compare_val_loss", "train_time_s", "gpu_memory_used_max_mib", "gpu_memory_total",
                                "wandb_run"]))
    with open(paths["verdict"], "x") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(paths["curves"], "x") as f:
        f.write(csv_text(curves, ["series", "step", "val_loss"]))
    plot(curves, paths["png"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--ledger-dir", default=os.path.join(os.environ.get("PROJECT", ""), "ledger", "runs"))
    ap.add_argument("--runs")
    ap.add_argument("--repo")
    ap.add_argument("--out", help="directory for the four output files (default: results/ and figures/)")
    args = ap.parse_args(argv)
    if args.gate:
        ok, lines = gate(args.ledger_dir)
        print("\n".join(lines))
        return 0 if ok else 1
    if not (args.runs and args.repo):
        ap.error("give --gate, or both --runs and --repo")
    try:
        rows, payload, curves = check(args.runs, Path(args.repo).expanduser())
        write_outputs(rows, payload, curves, outputs(args.out))
    except (CheckError, track3_log.LogError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    print(markdown(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
