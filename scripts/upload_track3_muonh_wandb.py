"""Upload one exp03 stream M stage-0 run to W&B (spec 11-2 sec. 5.3), by the rules of upload_track3_sweep_wandb.py
(which is not used: it sends the squared gradient norms and metrics.jsonl).

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_muonh_wandb.py <ledger path> [--attach <file> ...]

One run is one W&B run whose id and name are its run_id, opened with resume="allow"; group and job_type come from the
ledger; a ledger with wandb_status=ok is not uploaded again (exit 2). A failed upload is recorded in the ledger
(wandb_status=failed) and never fails the job (exit 1); upload again from a login node or the Mac.
Config: the ledger's fields but wandb_*, only after checking that none is a closed field of sec. 5.2
(track3_muonh_ledger.closed_keys); if one is, nothing is sent and the ledger says failed.
History, from <SWEEP_OUT>/metrics_open.jsonl only (never metrics.jsonl): val_loss, tokens and train_time at the eval
steps, lr/<group> at every step, and at the record steps grad/update_norm/<group>, train_loss_first_mb,
train_loss_batch and tokens; #37 itself (det-orig) has no records, so val_loss, train_time and tokens come from its
Track 3 log; the recheck has no history.
Artifact: the Track 3 log, metrics_open.jsonl, summary.json, hparams.json, cbs_summary.json, pip_freeze.txt, the
blind_check output and the --attach files (comparisons, the recheck's output). metrics.jsonl, cbs_*.jsonl and the closed
archives are never sent, also when given to --attach (exit 2).
Summary: the final val loss, the consumed and the discarded tokens, the status and closed_sha256.
"""
import argparse
import fnmatch
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402
import track3_log  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
NEVER_SENT = ("metrics.jsonl", "cbs_*.jsonl", "closed*.tgz")
GRAD_OPEN = ("train_loss_first_mb", "train_loss_batch", "tokens")


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, TypeError, ValueError):
        return None


def sweep_file(rec, name):
    return Path(rec["sweep_out"]) / name if rec.get("sweep_out") else None


def never_sent(path):
    return any(fnmatch.fnmatch(Path(path).name, p) for p in NEVER_SENT)


def history(rec):
    """{step: {metric: value}} from metrics_open.jsonl (or #37's Track 3 log); only the keys of sec. 5.3."""
    out = {}
    opened = sweep_file(rec, "metrics_open.jsonl")
    if opened is not None:
        if not opened.is_file():
            return out
        names = (read_json(sweep_file(rec, "summary.json")) or {}).get("group_names")
        for line in opened.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            row = out.setdefault(r["step"], {})
            if r["kind"] == "eval":
                row.update(val_loss=r["val_loss"], tokens=r["tokens"], train_time=r["train_time_s"])
            elif r["kind"] == "lr":
                for oi, groups in enumerate(r["lr"]):
                    for gi, v in enumerate(groups):
                        row[f"lr/{names[oi][gi] if names else f'o{oi}_g{gi}'}"] = v
            elif r["kind"] == "grad":
                for g, v in (r.get("update_norm") or {}).items():
                    row[f"grad/update_norm/{g}"] = v
                row.update({k: r[k] for k in GRAD_OPEN if k in r})
    elif rec.get("track3_log_path") and Path(rec["track3_log_path"]).exists():
        log = track3_log.read(rec["track3_log_path"])
        for p in (log.trials[0].points if log.trials else []):
            out.setdefault(p.step, {}).update(val_loss=p.val_loss, train_time=p.train_time,
                                              tokens=p.step * rec["batch_tokens"])
    return out


def summary_values(rec):
    updates = rec.get("probe_stopped_at") if rec.get("probe_out") else rec.get("final_step")
    final = rec.get("final_val_loss_full")  # every digit (summary.json); the log's 5 digits otherwise
    return dict(final_step=rec.get("final_step"), final_val_loss=rec.get("final_val_loss") if final is None else final,
                consumed_tokens=None if updates is None else updates * rec["batch_tokens"],
                discarded_tokens=rec.get("discarded_tokens"), status=rec["status"], role=rec["role_name"],
                closed_sha256=rec.get("closed_sha256"))


def artifact_files(rec, attach):
    names = ("metrics_open.jsonl", "summary.json", "hparams.json", "cbs_summary.json")
    candidates = [rec.get("track3_log_path"), *(sweep_file(rec, n) for n in names), rec.get("pip_freeze_path"),
                  rec.get("blind_path"), *attach]
    return [Path(f) for f in candidates if f and Path(f).exists()]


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
    refused = [str(f) for f in attach if never_sent(f)]
    if refused:
        print(f"{run_id}: {refused} are never sent (spec 11-2 sec. 5.3); not uploaded", file=sys.stderr)
        return 2
    config = {k: v for k, v in rec.items() if not k.startswith("wandb_")}
    closed = ML.closed_keys(config)
    if closed:
        rec.update(wandb_status="failed", wandb_error=f"closed fields in the ledger {closed} (spec 11-2 sec. 5.2); "
                                                      "nothing was sent")
        L.write_ledger(path, rec)
        print(f"{run_id}: the ledger has closed fields {closed}; nothing was sent", file=sys.stderr)
        return 1
    try:
        import wandb
        rows = history(rec)
        files = artifact_files(rec, attach)
        if any(never_sent(f) for f in files):
            raise RuntimeError(f"a closed file is among the artifact files {[str(f) for f in files]}")
        run = wandb.init(entity=ENTITY, project=PROJECT, group=rec["wandb_group"], name=run_id, id=run_id,
                         job_type=rec["role"], config=config, resume="allow")
        done = run.step  # the next step W&B expects; steps before it were uploaded by an earlier attempt
        for step in sorted(rows):
            if step >= done:
                run.log(rows[step], step=step)
        run.summary.update(summary_values(rec))
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_muonh")
            for f in files:
                art.add_file(str(f))
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # any failure is recorded, and the run's result stays as it is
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
