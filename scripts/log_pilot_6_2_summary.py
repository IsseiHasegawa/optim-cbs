"""Summarise protocol sec. 6.2 (and the micro-batch / L40S checks of 2026-09-25) and log it to W&B.

Reads the run ledger ($PROJECT/ledger/runs.jsonl), sacct and the checkpoint files; nothing is typed in by hand.
Logs one W&B run (group "pilot-a1-summary", name "pilot-a1-6.2-summary") with:
  - the runs (tp2_*, mb_test_*, sigterm_test_*, l40s_check_*) and the sacct time of their jobs,
  - checkpoint file sizes, the pass criteria fixed before the jobs and whether they were met,
  - the micro-batch and GPU-type decisions (rules fixed before the jobs),
  - a first cost estimate for the main comparison, with every assumption in the config.
Run on a login node (no GPU, no SU):  $PROJECT/envs/soap/bin/python scripts/log_pilot_6_2_summary.py
"""
import argparse
import json
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("PROJECT", "."))
PREFIXES = ("tp2_", "mb_test_", "sigterm_test_", "l40s_check_")
OPTS, BATCHES = ("adamw", "soap", "muon"), (16, 64, 256, 1024, 4096)


def git_commit():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def load_ledger(path):
    runs, dup = {}, {}
    for line in open(path):
        r = json.loads(line)
        if r.get("run_id", "").startswith(PREFIXES):
            dup[r["run_id"]] = dup.get(r["run_id"], 0) + 1
            runs[r["run_id"]] = r  # the last record wins
    return runs, {k: v for k, v in dup.items() if v > 1}


def seconds(elapsed):  # sacct Elapsed: [D-]HH:MM:SS
    days, _, hms = elapsed.rpartition("-")
    h, m, s = (float(x) for x in hms.split(":"))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def sacct(jobs):
    rows = []
    for job, gpu, rate in jobs:
        out = subprocess.check_output(["sacct", "-j", job, "-X", "-n", "-P", "--format=JobID,JobName,Elapsed,State"],
                                      text=True)
        for line in out.strip().splitlines():
            jid, name, el, state = line.split("|")
            rows.append([jid, name, el, state, gpu, rate, seconds(el) / 3600 * rate])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledger", default=str(PROJECT / "ledger" / "runs.jsonl"))
    p.add_argument("--jobs", nargs="+", default=["47063515:H100:2", "47066180:H100:2", "47066181:L40S:1"],
                   help="job:GPU:SU-per-GPU-hour")
    p.add_argument("--ckpt-glob", default=str(PROJECT / "throughput_ckpt" / "47066180_*" / "*" / "final.pt"))
    p.add_argument("--eval-seqs-measured", type=int, default=256, help="--eval-seqs used in the measured runs")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()

    P = 33_460_992
    assumptions = dict(
        parameters=P, horizon_1x_tokens=20 * P, horizon_8x_tokens=160 * P, seeds=3, methods=list(OPTS),
        batches=list(BATCHES), kl_soap="excluded until the license question is answered", gpu="H100, 2 SU per GPU-hour",
        evals_per_run=200, eval_scenarios_sequences=[256, 2048, 11741],
        not_included="LR/memory tuning (sec. 7), checkpoint/intervention experiments (sec. 9-11), retries, "
                     "any change of throughput over long runs")
    runs, dups = load_ledger(args.ledger)
    jobs = [j.split(":") for j in args.jobs]
    jobs = [(j, g, float(r)) for j, g, r in jobs]
    sac = sacct(jobs)

    # --- runs table
    cols = ["run_id", "status", "gpu_model", "method", "B", "steps_done", "measured", "step_med_s", "step_p90_s",
            "tokens_per_s", "opt_med_s", "refresh_med_s", "refresh_n", "vram_alloc_gb", "vram_res_gb", "eval_s",
            "ckpt_s", "startup_s", "import_s", "gpu_h", "su", "host", "commit", "failure_reason"]
    table = []
    for rid in sorted(runs):
        r, t = runs[rid], runs[rid]["throughput"]
        table.append([rid, r["status"], r["gpu_model"], r["method"], r["global_sequences"], t["steps_done"],
                      t["measured_steps"], t["step_time_median_s"], t["step_time_p90_s"], t["tokens_per_s"],
                      t["opt_step_median_s"], t["soap_refresh_opt_step_median_s"], t["soap_refresh_count"],
                      t["peak_vram_allocated_gb"], t["peak_vram_reserved_gb"], t["eval_time_total_s"],
                      t["checkpoint_time_total_s"], t["startup_s"], t.get("import_s"), r["actual_gpu_hours"],
                      r.get("actual_su"), r["host"], r["protocol_revision"], r["failure_reason"]])

    # --- sec. 6.2 pass criteria (fixed in jobs/throughput_v2.sbatch before the job)
    tp2 = {(o, b): runs.get(f"tp2_{o}_B{b}") for o in OPTS for b in BATCHES}
    checks = [
        ["all 15 runs present", all(v is not None for v in tp2.values())],
        ["all complete", all(v and v["status"] == "complete" for v in tp2.values())],
        ["200 measured steps each", all(v and v["throughput"]["measured_steps"] == 200 for v in tp2.values())],
        ["SOAP ~20 basis refreshes", all(v and v["throughput"]["soap_refresh_count"] == 20
                                         for (o, b), v in tp2.items() if o == "soap")],
        ["eval and checkpoint times recorded", all(v and v["throughput"]["eval_time_total_s"] is not None
                                                   and v["throughput"]["checkpoint_time_total_s"] for v in tp2.values())],
    ]
    passed_62 = all(c[1] for c in checks)

    # --- micro-batch decision (rule in jobs/microbatch_test.sbatch)
    mb = {m: runs.get(f"mb_test_adamw_B1024_mb{m}") for m in (32, 64, 128)}
    chosen, mb_rows = 32, []
    for a, b in ((32, 64), (64, 128)):
        gain = mb[b]["throughput"]["tokens_per_s"] / mb[a]["throughput"]["tokens_per_s"] - 1
        res = mb[b]["throughput"]["peak_vram_reserved_gb"]
        ok = gain >= 0.05 and res <= 70 and chosen == a
        mb_rows.append([f"{a}->{b}", gain, res, ok])
        if ok:
            chosen = b
    sig = runs.get("sigterm_test_adamw_B1024")

    # --- GPU decision (rule in jobs/l40s_check.sbatch)
    h100 = mb[32]["throughput"]["tokens_per_s"]
    l40s = runs["l40s_check_adamw_B1024_mb32"]["throughput"]["tokens_per_s"]
    ratio = l40s / h100
    su_per_1e9 = {"H100": 1e9 / h100 / 3600 * 2, "L40S": 1e9 / l40s / 3600 * 1}

    # --- cost estimate (training time only, then eval scenarios)
    cost_rows, total_1seed = [], 0.0
    for o in OPTS:
        for b in BATCHES:
            q = tp2[(o, b)]["throughput"]["tokens_per_s"]
            h1, h8 = assumptions["horizon_1x_tokens"] / q / 3600, assumptions["horizon_8x_tokens"] / q / 3600
            total_1seed += h1 + h8
            cost_rows.append([o, b, q, h1, h8, 2 * (h1 + h8)])
    n_runs = len(OPTS) * len(BATCHES) * assumptions["seeds"] * 2
    ev_per_seq = statistics.median(v["throughput"]["eval_time_total_s"] for v in tp2.values()) / args.eval_seqs_measured
    eval_rows = [[n, n * ev_per_seq, assumptions["evals_per_run"] * n * ev_per_seq / 3600 * n_runs]
                 for n in assumptions["eval_scenarios_sequences"]]
    ckpt_sizes = sorted([str(Path(f).relative_to(PROJECT)) if str(f).startswith(str(PROJECT)) else str(f),
                         os.path.getsize(f)] for f in __import__("glob").glob(args.ckpt_glob))

    summary = dict(
        passed_6_2=passed_62, micro_batch_chosen=chosen, l40s_over_h100=ratio, gpu_decision="H100" if ratio < 0.5 else
        "consider more L40S measurements", su_per_1e9_tokens_h100=su_per_1e9["H100"],
        su_per_1e9_tokens_l40s=su_per_1e9["L40S"], train_gpu_h_one_seed=total_1seed,
        train_gpu_h_main=total_1seed * assumptions["seeds"], train_su_main=2 * total_1seed * assumptions["seeds"],
        main_runs=n_runs, eval_s_per_sequence=ev_per_seq, sacct_su_total=sum(r[6] for r in sac),
        sigterm_test=None if sig is None else f'{sig["status"]}, {sig["failure_reason"]}, {sig["throughput"]["steps_done"]} steps',
        duplicate_run_ids=dups)
    report = dict(checks=checks, micro_batch=mb_rows, sacct=sac, checkpoints=ckpt_sizes, summary=summary)
    print(json.dumps(report, indent=2, default=str))
    if args.no_wandb:
        return
    import wandb
    config = dict(git_commit=git_commit(), host=socket.gethostname(), started=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                  ledger=args.ledger, jobs=args.jobs, eval_seqs_measured=args.eval_seqs_measured,
                  rules=dict(sec_6_2="all 15 complete, 200 measured steps, SOAP ~20 refreshes, eval/ckpt times",
                             micro_batch="larger while tokens/s rises >= 5%, reserved <= 70 GB",
                             gpu="more L40S measurements only if L40S tokens/s >= 50% of H100"),
                  assumptions=assumptions)
    run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group="pilot-a1-summary",
                     name="pilot-a1-6.2-summary", job_type="analysis", config=config)
    run.log({
        "runs": wandb.Table(columns=cols, data=table),
        "sacct_jobs": wandb.Table(columns=["job", "name", "elapsed", "state", "gpu", "su_per_gpu_h", "su"], data=sac),
        "checks_6_2": wandb.Table(columns=["criterion", "met"], data=checks),
        "micro_batch_rule": wandb.Table(columns=["step", "tokens_per_s_gain", "reserved_gb", "move"], data=mb_rows),
        "checkpoint_sizes": wandb.Table(columns=["file", "bytes"], data=ckpt_sizes),
        "cost_training": wandb.Table(columns=["method", "B", "tokens_per_s", "gpu_h_1x", "gpu_h_8x", "su_1x_plus_8x"],
                                     data=cost_rows),
        "cost_eval": wandb.Table(columns=["eval_sequences", "s_per_eval", "gpu_h_main_comparison"], data=eval_rows),
    })
    run.summary.update({k: v for k, v in summary.items() if k != "duplicate_run_ids"})
    run.summary["duplicate_run_ids"] = json.dumps(dups)
    run.finish()


if __name__ == "__main__":
    main()
