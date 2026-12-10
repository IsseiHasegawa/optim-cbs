"""Upload one exp04 TODO1 trial to W&B (spec 17-1 sec. 10).

    python -u todo1_upload_wandb.py <drive>/<run_id>/ledger.json

One trial is one W&B run: entity hasegawa01-allegheny-college, project soap-cbs, group exp04-colab-todo1, job_type the
record's role (memcheck or colab_repro), id and name its run_id, resume="allow" (an upload cut off part way goes on
under the same id). config: the 19 required fields, rep, attempt, retry_of, status, the session and runtime ids, the
software and GPU of env_probe, and the recorded environment values (spec sec. 3); nothing else of the record. History:
val_loss and train_time against step, from the Track 3 log on Drive. Summary: status, the last val loss, train_time,
the largest memory.used. Artifact: the Track 3 log, pip_freeze.txt and gpu_memory.csv. The record gets wandb_status
and wandb_url; a record with wandb_status ok is not uploaded again (exit 2). Every trial, interrupted ones and the
memory check included, is uploaded from Drive while no trial runs. WANDB_DIR is /content/wandb (outside the
repository); the API key comes from the environment the notebook gives this process only.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
CONFIG_KEYS = LED.REQUIRED_AT_START + ("rep", "attempt", "retry_of", "status", "session_id", "runtime_id")
PROBE_KEYS = ("python", "torch", "cuda", "cudnn", "nccl", "triton", "gpu_driver", "gpu_name")


def config_of(rec):
    probe = rec.get("env_probe") or {}
    cfg = {k: rec.get(k) for k in CONFIG_KEYS}
    cfg.update({f"env_probe_{k}": probe.get(k) for k in PROBE_KEYS})
    values = (rec.get("env") or {}).get("values", {})
    cfg["env"] = {k: v for k, v in values.items() if K.recordable(k)}
    return cfg


def upload(ledger_path):
    """0 uploaded, 1 failed (recorded in the record), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = K.read_json(path)
    run_id = rec["run_id"]
    drive = path.parent.parent
    if rec.get("wandb_status") == "ok":
        print(f"{run_id}: wandb_status is ok ({rec.get('wandb_url')}); not uploaded again", file=sys.stderr)
        return 2
    running = [rid for rid, r in K.drive_trials(drive).items() if r and r.get("status") == "running"]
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
        log_path = LED.drive_log(drive, rec)
        points = []
        if log_path is not None:
            log, _, _ = LED.read_trial_log(log_path)
            points = log.trials[0].points if log is not None and log.trials else []
        run = wandb.init(entity=ENTITY, project=PROJECT, group=K.GROUP, name=run_id, id=run_id, job_type=rec["role"],
                         config=config_of(rec), resume="allow")
        done = run.step
        for p in points:
            if p.step >= done:
                run.log(dict(val_loss=p.val_loss, train_time=p.train_time), step=p.step)
        last = points[-1] if points else None
        run.summary.update(dict(status=rec["status"], final_step=last.step if last else None,
                                final_val_loss=last.val_loss if last else None,
                                train_time=last.train_time if last else None,
                                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib")))
        files = [f for f in (log_path, path.parent / "pip_freeze.txt", path.parent / "gpu_memory.csv")
                 if f is not None and Path(f).exists()]
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_log")
            for f in files:
                art.add_file(str(f))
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
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python todo1_upload_wandb.py <drive>/<run_id>/ledger.json", file=sys.stderr)
        return 1
    try:
        K.require_drive()
        LED.repush_pending()
        return upload(argv[0])
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
