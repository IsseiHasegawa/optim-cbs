"""Upload one exp04 TODO5 trial to W&B after the runs (todo/todo5.md "測る値・記録").

    python -u todo5_upload_wandb.py <drive>/<run_id>/ledger.json [--check <drive>/check/todo5_lr_<time>.json]

As todo4_upload_wandb.py (not changed; todo2_upload_wandb's config and history are used as they are), for TODO5: one
trial is one W&B run, entity hasegawa01-allegheny-college, project soap-cbs, group exp04-todo5, job_type the record's
role (lrscan in stage 1), id and name its run_id (exp04-todo5-mu<beta x 1000>_lr<LR_ref>_b<batch>[_auxref]_k<K>
_s<seed>_a<attempt>), resume="allow". config: the record, with only the allowed environment values, and a todo5 block
with beta, LR_ref, the aux rule, the GPU, the commit and the initial parameters' SHA-256. History against the step:
#37's per-step train_time from the console, at each val step the val loss, #37's train_time, the val's own seconds and
torch.cuda.max_memory_allocated in MiB. Summary: the status, the final val loss, the initial parameters' SHA-256, the
time, and from the stage 1 check's JSON (exp04_todo5_lr_check.py; by default its newest output in <drive>/check) the
optimum and marks of the run's beta, the decision on TODO4's points and the ratio of the optima. Artifact: the Track 3
log, torchrun.out, gpu_memory.csv and pip_freeze.txt. The record gets wandb_status and wandb_url; a record with
wandb_status ok is not uploaded again (exit 2). Every trial, diverged and interrupted ones included, is uploaded from
Drive while no TODO5 trial runs. WANDB_DIR is /content/wandb (outside the repository); the API key comes from the
environment the notebook gives this process only.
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
import todo5_common as C  # noqa: E402

ENTITY, PROJECT = W2.ENTITY, W2.PROJECT
MAX_ID = W2.MAX_ID
CHECK_PREFIX = "todo5_lr_"


def latest_check(folder):
    found = sorted(Path(folder).glob(f"{CHECK_PREFIX}*.json"))
    return found[-1] if found else None


def todo5_config(rec):
    """The values TODO5 compares runs by, named plainly (they are also in the record)."""
    return dict(beta=rec.get("mu"), beta_text=rec.get("mu_text"), lr_ref=rec.get("lr_ref"),
                aux_lr_rule=rec.get("aux_lr_rule"), gpu=rec.get("gpu_name"), commit=rec.get("protocol_revision"),
                params_sha256=rec.get("params_sha256"), batch=rec.get("batch_size"), K=rec.get("K"),
                seed=rec.get("seed"))


def config_of(rec):
    cfg = W2.config_of(rec)
    cfg["todo5"] = todo5_config(rec)
    return cfg


def summary_of(rec, check_path):
    out = dict(status=rec.get("status"), final_step=rec.get("final_step"), tokens_trained=rec.get("tokens_trained"),
               final_val_loss=rec.get("final_val_loss_text"), reached_target=rec.get("reached_target"),
               target_val_loss=C.TARGET_TEXT, params_sha256=rec.get("params_sha256"), elapsed_s=rec.get("elapsed_s"),
               gpu_name=rec.get("gpu_name"), gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"),
               diverged=rec.get("diverged"))
    if rec.get("final_val_loss_text") is not None:
        out["final_val_loss_float"] = float(rec["final_val_loss_text"])
    if check_path is None or not Path(check_path).exists():
        out["check"] = "no check JSON"
        return out
    res = K.read_json(check_path)
    b = (res.get("betas") or {}).get(rec.get("mu_text")) or {}
    out.update(beta_optimum=b.get("optimum"), beta_marks=b.get("marks"), beta_method=b.get("method"),
               stage1_finished=res.get("finished"), todo4_points=(res.get("reuse") or {}).get("decision"),
               optimum_ratio=res.get("ratio"), check_made_at=res.get("made_at"), check_commit=res.get("commit"))
    return out


def upload(ledger_path, check_path=None):
    """0 uploaded, 1 failed (recorded in the record), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = K.read_json(path)
    run_id = rec["run_id"]
    drive = path.parent.parent
    if C.parse_run_id(run_id) is None:
        print(f"{run_id}: not a TODO5 run id; not uploaded", file=sys.stderr)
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
                         config=config_of(rec), resume="allow")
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
