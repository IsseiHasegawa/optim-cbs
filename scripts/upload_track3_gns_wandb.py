"""Upload one exp03 TODO7 probe job to W&B (spec 10-6 sec. 5), by the rules of upload_track3_sweep_wandb.py (which is
not changed).

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_gns_wandb.py <ledger path>

One job is one W&B run whose id and name are its run_id, group exp03-step4-todo7 and job_type step4_gns (from the
ledger), opened with resume="allow"; a ledger with wandb_status=ok is not uploaded again (exit 2). Summary: the
values of each point under step<step>/ (val loss, B_S1, B_simple and B_simple,corr in tokens, the lower and opposite
B_S1, denominator_undetermined, the main time). Table: one row per point. Artifact: the point JSONs, stopped.json if
there is one, and pip_freeze.txt. A failed upload is recorded in the ledger (wandb_status=failed) and never fails the
job; upload again from a login node or the Mac.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
COLUMNS = ("step", "j", "val_loss", "b_s1_tokens", "b_simple_tokens", "b_simple_corr_tokens", "b_s1_low_tokens",
           "b_s1_col_tokens", "denominator_undetermined", "main_seconds")


def point_values(p):
    main, lower, opposite = p.get("main", {}), p.get("lower") or {}, p.get("opposite") or {}
    return dict(step=p.get("step"), j=p.get("j"), val_loss=p.get("val_loss"), b_s1_tokens=main.get("b_s1_tokens"),
                b_simple_tokens=main.get("b_simple_tokens"), b_simple_corr_tokens=main.get("b_simple_corr_tokens"),
                b_s1_low_tokens=lower.get("b_s1_low_tokens"), b_s1_col_tokens=opposite.get("b_s1_col_tokens"),
                denominator_undetermined=p.get("denominator_undetermined"),
                main_seconds=(p.get("seconds") or {}).get("main"))


def points_of(rec):
    out = []
    for f in rec.get("artifact_paths") or []:
        if Path(f).name.startswith("point_step") and Path(f).is_file():
            out.append(json.loads(Path(f).read_text()))
    return sorted(out, key=lambda p: p.get("step"))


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
        rows = [point_values(p) for p in points_of(rec)]
        run = wandb.init(entity=ENTITY, project=PROJECT, group=rec["wandb_group"], name=run_id, id=run_id,
                         job_type=rec["role"], config={k: v for k, v in rec.items() if not k.startswith("wandb_")},
                         resume="allow")
        summary = {f"step{r['step']}/{k}": v for r in rows for k, v in r.items() if k != "step"}
        summary.update(status=rec["status"], mode=rec.get("mode"), n_points=len(rows))
        run.summary.update(summary)
        run.log({"points": wandb.Table(columns=list(COLUMNS), data=[[r[c] for c in COLUMNS] for r in rows])})
        files = [Path(f) for f in rec.get("artifact_paths") or [] if Path(f).is_file()]
        if rec.get("pip_freeze_path") and Path(rec["pip_freeze_path"]).is_file():
            files.append(Path(rec["pip_freeze_path"]))
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_gns")
            for f in files:
                art.add_file(str(f))
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # any failure is recorded, and the probe's result stays as it is
        rec.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        L.write_ledger(path, rec)
        print(f"{run_id}: W&B upload failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    L.write_ledger(path, rec)
    print(f"{run_id}: uploaded {url}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ledger")
    args = ap.parse_args(argv)
    return upload(args.ledger)


if __name__ == "__main__":
    sys.exit(main())
