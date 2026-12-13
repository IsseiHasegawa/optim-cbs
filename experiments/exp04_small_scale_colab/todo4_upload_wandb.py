"""Upload one exp04 TODO4 trial to W&B after the runs (todo/todo4.md "記録").

    python -u todo4_upload_wandb.py <drive>/<run_id>/ledger.json [--check <drive>/check/todo4_sweep_<time>.json]

As todo3_upload_wandb.py (not changed; todo2_upload_wandb's config and history are used as they are), for TODO4: one
trial is one W&B run, entity hasegawa01-allegheny-college, project soap-cbs, group exp04-todo4, job_type the record's
role (sweep, sigma or seedrep), id and name its run_id (exp04-todo4-b<batch>_k<K>_s<seed>_a<attempt>),
resume="allow". config: the record, with only the allowed environment values (the batch, K, seed, the settings of
the batch and the plan that made the run are in it). History against the step: #37's per-step train_time from the
console, at each val step the val loss, #37's train_time, the val's own seconds and torch.cuda.max_memory_allocated in
MiB. Summary: the status, the final val loss, whether it reached 3.89389, the initial parameters' SHA-256, the time,
and from the check's JSON (exp04_todo4_check.py; by default its newest output in <drive>/check) the K* of the run's
batch (with seed 2 and before), sigma-hat and the knee. Artifact: the Track 3 log, torchrun.out, gpu_memory.csv and
pip_freeze.txt. The record gets wandb_status and wandb_url; a record with wandb_status ok is not uploaded again
(exit 2). Every trial, interrupted ones included, is uploaded from Drive while no TODO4 trial runs. WANDB_DIR is
/content/wandb (outside the repository); the API key comes from the environment the notebook gives this process only.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402
import todo1_ledger as LED  # noqa: E402
import todo2_upload_wandb as W2  # noqa: E402  (config_of and history, unchanged)
import todo4_common as C  # noqa: E402

ENTITY, PROJECT = W2.ENTITY, W2.PROJECT
MAX_ID = W2.MAX_ID
CHECK_PREFIX = "todo4_sweep_"


def latest_check(folder):
    found = sorted(Path(folder).glob(f"{CHECK_PREFIX}*.json"))
    return found[-1] if found else None


def summary_of(rec, check_path):
    out = dict(status=rec.get("status"), final_step=rec.get("final_step"), tokens_trained=rec.get("tokens_trained"),
               final_val_loss=rec.get("final_val_loss_text"), reached_target=rec.get("reached_target"),
               target_val_loss=C.TARGET_TEXT, params_sha256=rec.get("params_sha256"), elapsed_s=rec.get("elapsed_s"),
               gpu_name=rec.get("gpu_name"), gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"))
    if rec.get("final_val_loss_text") is not None:
        out["final_val_loss_float"] = float(rec["final_val_loss_text"])
    if check_path is None or not Path(check_path).exists():
        out["check"] = "no check JSON"
        return out
    res = K.read_json(check_path)
    b = (res.get("batches") or {}).get(str(rec.get("batch_size"))) or {}
    for name in ("with_seed2", "before_seed2"):
        f = b.get(name) or {}
        out.update({f"kstar_{name}": f.get("kstar"), f"state_{name}": f.get("state"),
                    f"tokens_to_target_{name}": f.get("tokens")})
    kn = res.get("knee") or {}
    out.update(sigma_hat=res.get("sigma_hat"), knee_low=kn.get("low"), knee_high=kn.get("high"),
               check_made_at=res.get("made_at"), check_commit=res.get("commit"))
    return out


def upload(ledger_path, check_path=None):
    """0 uploaded, 1 failed (recorded in the record), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = K.read_json(path)
    run_id = rec["run_id"]
    drive = path.parent.parent
    if C.parse_run_id(run_id) is None:
        print(f"{run_id}: not a TODO4 run id; not uploaded", file=sys.stderr)
        return 2
    if rec.get("wandb_status") == "ok":
        print(f"{run_id}: wandb_status is ok ({rec.get('wandb_url')}); not uploaded again", file=sys.stderr)
        return 2
    running = [rid for rid, r in C.drive_trials(drive).items() if r and r.get("status") == "running"]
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
        rows = W2.history(path.parent, rec)
        run = wandb.init(entity=ENTITY, project=PROJECT, group=C.GROUP, name=run_id, id=run_id, job_type=rec["role"],
                         config=W2.config_of(rec), resume="allow")
        done = run.step  # the next step W&B expects; rows before it were uploaded by an earlier attempt
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        run.summary.update(summary_of(rec, check_path))
        log_path, console, smi, _ = CHK2.trial_files(path.parent, rec)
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
    check = Path(args.check) if args.check else latest_check(Path(args.ledger).parent.parent / "check")
    try:
        K.require_drive()
        LED.repush_pending()
        return upload(args.ledger, check)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
