"""Upload one exp03 TODO12 run (spec 14-1 sec. 10) to W&B, by the rules of upload_track3_check42_wandb.py (which is not
changed).

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_cmp_wandb.py <ledger path> [--attach <file> ...]

One run of the ledger is one W&B run whose id and name are its run_id, group the ledger's wandb_group
(exp03-step6-muoncmp-s1 for stage 1) and job_type its role, opened with resume="allow"; a ledger with wandb_status=ok
or still running is not uploaded (exit 2), and no other W&B run is touched. Config: the ledger (hparams.json included).
History, by update step: the val loss and the training time of each eval (<sweep>/metrics.jsonl), and the mean over
the 72 matrices of |W_t| and of phi_t, the mean of phi_t leaving out the NaN angles, with the number of matrices in it
(<sweep>/matrix_geometry.*). The 72 x 2 values themselves stay on Ocean and are not sent. Artifact: hparams.json,
matrix_geometry.json, pip_freeze.txt and the files given with --attach that exist. A failed upload is recorded in the
ledger (wandb_status=failed) and never fails the job; upload again from a login node or the Mac.
"""
import argparse
import json
import math
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
ART_TYPE = "track3_muoncmp"


def evals(sweep):
    """[(step, val_loss, train_time_s)] of metrics.jsonl."""
    path = Path(sweep) / "metrics.jsonl"
    out = []
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "eval":
                out.append((r["step"], r["val_loss"], r["train_time_s"]))
    return out


def matrix_means(sweep):
    """[(step, mean |W_t|, mean phi_t without NaN, matrices in that mean)] of matrix_geometry.*, [] if there is none."""
    sweep = Path(sweep)
    meta_path, data_path = sweep / "matrix_geometry.json", sweep / "matrix_geometry.f64"
    if not (meta_path.is_file() and data_path.is_file()):
        return []
    meta = json.loads(meta_path.read_text())
    values = array("d")
    values.frombytes(data_path.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()  # the file is little-endian float64
    n, per = (meta["values_per_row"] - 1) // 2, meta["values_per_row"]
    out = []
    for i in range(len(values) // per):
        row = values[i * per:(i + 1) * per]
        norms, angles = row[1:1 + n], [a for a in row[1 + n:] if not math.isnan(a)]
        out.append((int(row[0]), sum(norms) / n, sum(angles) / len(angles) if angles else None, len(angles)))
    return out


def history(rec):
    """{step: {key: value}} of the evals and the matrix means."""
    out = {}
    for step, v, t in evals(rec["sweep_out"]):
        out.setdefault(step, {}).update(val_loss=v, train_time_s=t)
    for step, norm, angle, k in matrix_means(rec["sweep_out"]):
        out.setdefault(step, {}).update(**{"matrix/norm_mean": norm, "matrix/angle_mean": angle,
                                           "matrix/angle_count": k})
    return out


def upload(ledger_path, attach=()):
    """Returns the exit code: 0 uploaded, 1 failed (recorded in the ledger), 2 refused (nothing changed)."""
    path = Path(ledger_path)
    rec = L.read_ledger(path)
    run_id = rec["run_id"]
    if rec.get("wandb_status") == "ok":
        print(f"{run_id}: wandb_status is ok ({rec.get('wandb_url')}); not uploaded again", file=sys.stderr)
        return 2
    if rec.get("status") == "running":
        print(f"{run_id}: status is running (the run has not finished); not uploaded", file=sys.stderr)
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
        for step in sorted(rows):
            run.log({k: v for k, v in rows[step].items() if v is not None}, step=step)
        run.summary.update(dict(status=rec["status"], sub_run=rec.get("sub_run"), final_step=rec.get("final_step"),
                                final_val_loss=rec.get("final_val_loss"), matrix_rows=rec.get("matrix_rows"),
                                init_sha256=rec.get("init_sha256")))
        sweep = Path(rec["sweep_out"])
        files = [sweep / "hparams.json", sweep / "matrix_geometry.json"] + [Path(f) for f in attach]
        if rec.get("pip_freeze_path"):
            files.append(Path(rec["pip_freeze_path"]))
        files = [f for f in files if f.is_file()]
        if files:
            art = wandb.Artifact(f"{run_id}-files", type=ART_TYPE)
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
