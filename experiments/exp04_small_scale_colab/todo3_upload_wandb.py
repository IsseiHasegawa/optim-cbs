"""Upload one exp04 TODO3 trial to W&B after the runs (todo/todo3.md "記録").

    python -u todo3_upload_wandb.py <drive>/<run_id>/ledger.json [--check <drive>/check/todo3_base_<time>.json]

As todo2_upload_wandb.py (not changed; its config and history are used as they are), for TODO3: one trial is one W&B
run, entity hasegawa01-allegheny-college, project soap-cbs, group exp04-todo3, job_type the record's role (base), id
and name its run_id (exp04-todo3-base_a1, ...), resume="allow". config: the record, with only the allowed environment
values. History against the step: #37's per-step train_time from the console, at each val step the val loss, #37's
train_time, the val's own seconds and torch.cuda.max_memory_allocated in MiB (TODO2's), and at each estimate point s
(the estimate before update s, so at the step of the val that would see the same weights) the estimates of
cbs_train.jsonl under cbs/: per form (up, lo, d0t0, dit0) D, B_core and B_muonh in tokens, S1 (d0, di), B_simple, kappa,
valid (1 or 0), and the seconds; a null value is left out. Summary: the status, the final val loss and the target val
loss of the record, and the trial's measured values from the check's JSON (exp04_todo3_check.py; run it first; by
default its newest output in <drive>/check). Artifact: the Track 3 log, torchrun.out, gpu_memory.csv, pip_freeze.txt
and the three estimate records. The record gets wandb_status and wandb_url; a record with wandb_status ok is not
uploaded again (exit 2). Every trial, interrupted ones included, is uploaded from Drive while no TODO3 trial runs.
WANDB_DIR is /content/wandb (outside the repository); the API key comes from the environment the notebook gives this
process only.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402
import exp04_todo3_check as CHK  # noqa: E402
import todo2_upload_wandb as W2  # noqa: E402  (config_of and history, unchanged)
import todo3_common as T  # noqa: E402
import todo3_run as R3  # noqa: E402  (its repush copies the estimate records too)

ENTITY, PROJECT = W2.ENTITY, W2.PROJECT
MAX_ID = W2.MAX_ID
SUMMARY_KEYS = W2.SUMMARY_KEYS + ("run_elapsed_s", "points_valid", "end_step")


def latest_check(folder):
    """The newest TODO3 check output in folder, or None."""
    found = sorted(Path(folder).glob(f"{CHK.OUT_PREFIX}*.json"))
    return found[-1] if found else None


def estimate_rows(folder, run):
    """{step: {cbs/...: value}} of the planned points; null values are left out."""
    rows = {}
    for p in CHK.estimate_points(folder, run)["points"]:
        row = {"cbs/valid": int(p["valid"]), "cbs/lr_mult": p["lr_mult"], "cbs/kappa_w": p.get("kappa_w"),
               "cbs/kappa_stationary": p.get("kappa_stationary"), "cbs/width": p.get("width"),
               "cbs/record_seconds": (p["seconds"] or {}).get("total"), "cbs/overhead_seconds": p["overhead_s"],
               "cbs/sync_seconds": p["sync_seconds"]}
        for form, v in (p.get("forms") or {}).items():
            row.update({f"cbs/D_{form}": v["D"], f"cbs/b_core_{form}_tokens": v["b_core_tokens"],
                        f"cbs/b_muonh_{form}_tokens": v["b_muonh_tokens"]})
        for form, v in (p.get("s1") or {}).items():
            row.update({f"cbs/D_s1_{form}": v["D"], f"cbs/b_s1_{form}_tokens": v["b_s1_tokens"]})
        for key, v in (p.get("simple") or {}).items():
            if key.endswith("_tokens"):
                row[f"cbs/{key}"] = v
        rows[p["step"]] = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return rows


def summary_of(rec, check_path):
    out = dict(status=rec.get("status"), final_step=rec.get("final_step"), tokens_trained=rec.get("tokens_trained"),
               gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"),
               final_val_loss=rec.get("final_val_loss_text"), target_val_loss=rec.get("target_val_loss"),
               cbs_points_valid=rec.get("cbs_points_valid"))
    if rec.get("target_val_loss") is not None:
        out["target_val_loss_float"] = float(rec["target_val_loss"])
    if check_path is None or not Path(check_path).exists():
        out["check"] = "no check JSON"
        return out
    res = K.read_json(check_path)
    m = next((t for t in res.get("trials", []) if t.get("run_id") == rec["run_id"]), None)
    if m is None:
        out["check"] = "this trial is not in the check JSON"
        return out
    out.update({k: m.get(k) for k in SUMMARY_KEYS})
    w, wo = m.get("window") or {}, m.get("without_estimates") or {}
    out.update(step_s=w.get("step_s"), tokens_per_s=w.get("tokens_per_s"), window_steps=w.get("steps"),
               window_end=w.get("end_source"), records_minus_train_time_s=w.get("records_minus_train_time_s"),
               step_s_without_estimates=wo.get("step_s"), estimate_overhead_s=wo.get("overhead_s"),
               estimate_sync_s=wo.get("sync_s"), check_made_at=res.get("made_at"), check_commit=res.get("commit"))
    p = ((res.get("pass_criterion") or {}).get("per_run") or {}).get(rec["name"]) or {}
    if p.get("trial") == rec["run_id"]:
        out.update(check_target_val_loss=p.get("target_val_loss"), check_passed=p.get("ok"),
                   comparison_todo2=p.get("comparison"))
    return out


def upload(ledger_path, check_path=None):
    """0 uploaded, 1 failed (recorded in the record), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = K.read_json(path)
    run_id = rec["run_id"]
    drive = path.parent.parent
    if T.parse_run_id(run_id) is None:
        print(f"{run_id}: not a TODO3 run id; not uploaded", file=sys.stderr)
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
        run_row = T.BY_NAME[rec["name"]]
        rows = W2.history(path.parent, rec)
        for step, row in estimate_rows(path.parent, run_row).items():
            rows.setdefault(step, {}).update(row)
        run = wandb.init(entity=ENTITY, project=PROJECT, group=T.GROUP, name=run_id, id=run_id, job_type=rec["role"],
                         config=W2.config_of(rec), resume="allow")
        done = run.step  # the next step W&B expects; rows before it were uploaded by an earlier attempt
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        run.summary.update(summary_of(rec, check_path))
        log_path, console, smi, _ = CHK2.trial_files(path.parent, rec)
        files = [p for p in (log_path, console, smi, path.parent / "pip_freeze.txt",
                             *(path.parent / n for n in T.CBS_FILES)) if p is not None and p.exists()]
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
        R3.repush_pending()
        return upload(args.ledger, check)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
