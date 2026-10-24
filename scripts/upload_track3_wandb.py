"""Upload one exp03 TODO1 Track 3 run to W&B (spec 10-1 sec. 8).

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_wandb.py <ledger path>

One run (one trial) is one W&B run whose id and name are its run_id, opened with resume="allow": an upload that failed
part way is continued under the same id. A ledger with wandb_status=ok is not uploaded again (exit 2), so an existing
run is never changed. History: val_loss and train_time against step; summary: the val loss at the compared step and
at the last step, train_time and the status; the Track 3 log and pip_freeze.txt are attached as an artifact. The
ledger gets wandb_status (ok or failed) and wandb_url. Run at the end of the training job; after a failure, run again
from a login node or the Mac (the paths in the ledger must exist there).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402
import track3_log  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64  # W&B run ids are at most 64 characters


def upload(ledger_path):
    """Returns the exit code: 0 uploaded, 1 failed (recorded in the ledger), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = L.read_ledger(path)
    run_id = rec["run_id"]
    if rec.get("wandb_status") == "ok":
        print(f"{run_id}: wandb_status is ok ({rec.get('wandb_url')}); not uploaded again", file=sys.stderr)
        return 2
    if rec.get("status") == "running":
        print(f"{run_id}: status is running (the job has not finished); not uploaded", file=sys.stderr)
        return 2
    if len(run_id) > MAX_ID:
        print(f"{run_id}: {len(run_id)} characters, W&B allows {MAX_ID}; not uploaded", file=sys.stderr)
        return 2
    try:
        import wandb
        trial = None
        if rec.get("track3_log_path") and Path(rec["track3_log_path"]).exists():
            log = track3_log.read(rec["track3_log_path"])
            k = rec["trial"] - 1
            trial = log.trials[k] if k < len(log.trials) else None
        run = wandb.init(entity=ENTITY, project=PROJECT, group=rec["wandb_group"], name=run_id, id=run_id,
                         job_type=rec["role"], config={k: v for k, v in rec.items() if not k.startswith("wandb_")},
                         resume="allow")
        done = run.step  # the next step W&B expects; points before it were uploaded by an earlier attempt
        for p in (trial.points if trial is not None else []):
            if p.step >= done:
                run.log(dict(val_loss=p.val_loss, train_time=p.train_time), step=p.step)
        run.summary.update(dict(compare_step=rec["compare_step"], compare_val_loss=rec.get("compare_val_loss"),
                                final_step=rec.get("final_step"), final_val_loss=rec.get("final_val_loss"),
                                train_time=rec.get("final_train_time_s"), status=rec["status"]))
        files = [Path(f) for f in (rec.get("track3_log_path"), rec.get("pip_freeze_path")) if f and Path(f).exists()]
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_log")
            for f in files:
                art.add_file(str(f))
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # any failure is recorded, and the training result stays as it is
        rec.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        L.write_ledger(path, rec)
        print(f"{run_id}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    L.write_ledger(path, rec)
    print(f"{run_id}: uploaded {url}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python scripts/upload_track3_wandb.py <ledger path>", file=sys.stderr)
        return 1
    return upload(argv[0])


if __name__ == "__main__":
    sys.exit(main())
