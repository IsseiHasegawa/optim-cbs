"""Upload one exp04 TODO2 trial to W&B after the runs (todo/todo2.md "記録", revision 1).

    python -u todo2_upload_wandb.py <drive>/<run_id>/ledger.json [--check <drive>/check/todo2_timing_<time>.json]

One trial is one W&B run: entity hasegawa01-allegheny-college, project soap-cbs, group exp04-todo2, job_type the
record's role (timing), id and name its run_id (exp04-todo2-b524k_a1, ...), resume="allow" (an upload cut off part way
goes on under the same id). config: the record, with only the allowed environment values (the names of the other
variables are left out, as in TODO1). History against the step: #37's per-step train_time from the console
(train_time_console, not synced), and at each val step the val loss, #37's train_time, the val's own seconds and
torch.cuda.max_memory_allocated in MiB. Summary: the status and the trial's measured values from the check's JSON
(exp04_todo2_check.py; run it first; by default its newest output in <drive>/check). Artifact: the Track 3 log, torchrun.out, gpu_memory.csv and pip_freeze.txt. The
record gets wandb_status and wandb_url; a record with wandb_status ok is not uploaded again (exit 2). Every trial,
interrupted ones included, is uploaded from Drive while no TODO2 trial runs. WANDB_DIR is /content/wandb (outside the
repository); the API key comes from the environment the notebook gives this process only.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK  # noqa: E402
import todo1_ledger as LED  # noqa: E402
import todo2_common as T  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
SUMMARY_KEYS = ("partial", "last_val_step", "last_train_step", "compile_s", "torchrun_start_to_step1_s",
                "val_first_s", "val_median_s", "val_count", "barrier_wait_max_s", "torch_max_memory_allocated_mib",
                "nvidia_smi_memory_used_max_mib", "own_predicted_s", "own_elapsed_s", "values_complete")


def clean_env(env):
    return {k: v for k, v in ((env or {}).get("values") or {}).items() if K.recordable(k)}


def config_of(rec):
    """The record for config: wandb_* fields out, and of each environment record only the allowed values."""
    cfg = {k: v for k, v in rec.items() if not k.startswith("wandb_")}
    cfg["env"] = clean_env(rec.get("env"))
    if isinstance(rec.get("env_probe"), dict):
        cfg["env_probe"] = dict(rec["env_probe"], env=clean_env(rec["env_probe"].get("env")))
    return cfg


def history(folder, rec):
    """{step: row} of the console's per-step lines and the log's val lines."""
    log_path, console, _, _ = CHK.trial_files(folder, rec)
    rows = {}
    for step, _, tt in T.train_lines(console):
        rows.setdefault(step, {})["train_time_console"] = tt
    if log_path is not None:
        log, _, _ = LED.read_trial_log(log_path)
        timing = T.read_timing(log_path.read_bytes())
        vals = {v["step"]: v for v in timing["vals"]}
        for p in (log.trials[0].points if log is not None and log.trials else []):
            row = rows.setdefault(p.step, {})
            row.update(val_loss=p.val_loss, train_time=p.train_time)
            v = vals.get(p.step)
            if v is not None:
                row.update(val_seconds=v["end"] - v["start"],
                           torch_max_memory_allocated_mib=v["max_memory_allocated"] / CHK.MIB)
    return rows


def summary_of(rec, check_path):
    out = dict(status=rec.get("status"), final_step=rec.get("final_step"), tokens_trained=rec.get("tokens_trained"),
               gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"))
    if check_path is None or not Path(check_path).exists():
        out["check"] = "no check JSON"
        return out
    res = K.read_json(check_path)
    m = next((t for t in res.get("trials", []) if t.get("run_id") == rec["run_id"]), None)
    if m is None:
        out["check"] = "this trial is not in the check JSON"
        return out
    out.update({k: m.get(k) for k in SUMMARY_KEYS})
    w = m.get("window") or {}
    out.update(step_s=w.get("step_s"), tokens_per_s=w.get("tokens_per_s"), window_steps=w.get("steps"),
               window_end=w.get("end_source"), records_minus_train_time_s=w.get("records_minus_train_time_s"),
               check_made_at=res.get("made_at"), check_commit=res.get("commit"))
    return out


def upload(ledger_path, check_path=None):
    """0 uploaded, 1 failed (recorded in the record), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = K.read_json(path)
    run_id = rec["run_id"]
    drive = path.parent.parent
    if T.parse_run_id(run_id) is None:
        print(f"{run_id}: not a TODO2 run id; not uploaded", file=sys.stderr)
        return 2
    if rec.get("wandb_status") == "ok":
        print(f"{run_id}: wandb_status is ok ({rec.get('wandb_url')}); not uploaded again", file=sys.stderr)
        return 2
    running = [rid for rid, r in T.drive_trials(drive).items() if r and r.get("status") == "running"]
    if running:
        print(f"{run_id}: trials still running {running}; upload when none runs", file=sys.stderr)
        return 2
    if rec.get("test_mode") and not K.test_mode():
        print(f"{run_id}: a test record; not uploaded", file=sys.stderr)
        return 2
    if len(run_id) > MAX_ID:
        print(f"{run_id}: {len(run_id)} characters, W&B allows {MAX_ID}; not uploaded", file=sys.stderr)
        return 2
    os.environ["WANDB_DIR"] = str(K.wandb_dir())
    K.wandb_dir().mkdir(parents=True, exist_ok=True)
    try:
        import wandb
        rows = history(path.parent, rec)
        run = wandb.init(entity=ENTITY, project=PROJECT, group=T.GROUP, name=run_id, id=run_id, job_type=rec["role"],
                         config=config_of(rec), resume="allow")
        done = run.step  # the next step W&B expects; rows before it were uploaded by an earlier attempt
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        run.summary.update(summary_of(rec, check_path))
        log_path, console, smi, _ = CHK.trial_files(path.parent, rec)
        files = [p for p in (log_path, console, smi, path.parent / "pip_freeze.txt") if p is not None and p.exists()]
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_log")
            for p in files:
                art.add_file(str(p))
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - recorded; the trial's result is unchanged
        rec.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        K.drive_write(path, K.json_text(rec))
        print(f"{run_id}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    K.drive_write(path, K.json_text(rec))
    print(f"{run_id}: uploaded {url}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ledger")
    ap.add_argument("--check")
    args = ap.parse_args(argv)
    check = Path(args.check) if args.check else CHK.latest_json(Path(args.ledger).parent.parent / "check")
    try:
        K.require_drive()
        LED.repush_pending()
        return upload(args.ledger, check)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
