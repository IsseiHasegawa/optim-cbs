"""Upload one exp03 step-4 batch-sweep run to W&B (spec 10-2 sec. 6.3), by the rules of upload_track3_wandb.py.

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_sweep_wandb.py <ledger path> [--attach <file> ...]

One run is one W&B run whose id and name are its run_id, opened with resume="allow"; a ledger with wandb_status=ok is
not uploaded again (exit 2), so an existing run is never changed. Group and job_type come from the ledger.
History: for a run of the new code, from <run dir>/sweep/metrics.jsonl: val_loss, tokens and train_time at the eval
steps, the lr of each group at every step (lr/<group>), and at the record steps the squared gradient norms of the
first microbatch and of the batch, the update norm (grad/...) and the train losses; for a run of #36 itself, val_loss,
train_time and tokens from its Track 3 log. Summary: the final val loss, the consumed and the discarded tokens, the
status. Artifact: the Track 3 log, metrics.jsonl, summary.json, probe_meta.json (observation runs), pip_freeze.txt and
each --attach file (the comparison results of track3_probe_compare.py). A failed upload is recorded in the ledger
(wandb_status=failed) and never fails the training job; upload again from a login node or the Mac.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402
import track3_log  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64


def sweep_files(rec):
    d = Path(rec["sweep_out"]) if rec.get("sweep_out") else None
    return (d / "metrics.jsonl", d / "summary.json") if d is not None else (None, None)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, TypeError, ValueError):
        return None


def history(rec):
    """{step: {metric: value}} of the run."""
    out = {}
    metrics, summary = sweep_files(rec)
    if metrics is not None and metrics.is_file():
        names = (read_json(summary) or {}).get("group_names")
        for line in metrics.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            row = out.setdefault(r["step"], {})
            if r["kind"] == "eval":
                row.update(val_loss=r["val_loss"], tokens=r["tokens"], train_time=r["train_time_s"])
            elif r["kind"] == "lr":
                for oi, groups in enumerate(r["lr"]):
                    for gi, v in enumerate(groups):
                        name = names[oi][gi] if names else f"o{oi}_g{gi}"
                        row[f"lr/{name}"] = v
            elif r["kind"] == "grad":
                for key in ("first_mb_sqsum", "batch_sqsum", "update_norm"):
                    for g, v in r[key].items():
                        row[f"grad/{key}/{g}"] = v
                row.update(train_loss_first_mb=r["train_loss_first_mb"], train_loss_batch=r["train_loss_batch"],
                           tokens=r["tokens"])
    elif rec.get("track3_log_path") and Path(rec["track3_log_path"]).exists():
        log = track3_log.read(rec["track3_log_path"])
        for p in (log.trials[0].points if log.trials else []):
            out.setdefault(p.step, {}).update(val_loss=p.val_loss, train_time=p.train_time,
                                              tokens=p.step * rec["batch_tokens"])
    return out


def summary_values(rec):
    plan = (read_json(sweep_files(rec)[1]) or {}).get("shard_plan") or {}
    updates = rec.get("probe_stopped_at") if rec.get("probe_out") else rec.get("final_step")
    return dict(final_step=rec.get("final_step"), final_val_loss=rec.get("final_val_loss"),
                consumed_tokens=None if updates is None else updates * rec["batch_tokens"],
                planned_discarded_tokens=plan.get("discarded_tokens"), status=rec["status"], check=rec["check"],
                mode=rec["mode"], train_time=rec.get("final_train_time_s"))


def upload(ledger_path, attach=()):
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
        rows = history(rec)
        run = wandb.init(entity=ENTITY, project=PROJECT, group=rec["wandb_group"], name=run_id, id=run_id,
                         job_type=rec["role"], config={k: v for k, v in rec.items() if not k.startswith("wandb_")},
                         resume="allow")
        done = run.step  # the next step W&B expects; steps before it were uploaded by an earlier attempt
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        run.summary.update(summary_values(rec))
        metrics, summary = sweep_files(rec)
        candidates = [rec.get("track3_log_path"), metrics, summary,
                      Path(rec["probe_out"]) / "probe_meta.json" if rec.get("probe_out") else None,
                      rec.get("pip_freeze_path"), *attach]
        files = [Path(f) for f in candidates if f and Path(f).exists()]
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_sweep")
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ledger")
    ap.add_argument("--attach", action="append", default=[])
    args = ap.parse_args(argv)
    return upload(args.ledger, args.attach)


if __name__ == "__main__":
    sys.exit(main())
