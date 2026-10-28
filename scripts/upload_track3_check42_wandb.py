"""Upload one exp03 TODO11 job (the 4.2 check, spec 13-3 sec. 6) to W&B, by the rules of upload_track3_gns_wandb.py
(which is not changed).

    WANDB_DIR=$PROJECT/wandb python scripts/upload_track3_check42_wandb.py <ledger path>

One job is one W&B run whose id and name are its run_id, group exp03-step5-check42 and job_type step5_check (from the
ledger), opened with resume="allow"; a ledger with wandb_status=ok is not uploaded again (exit 2). Summary: the
values of each point under <point>/ (val loss, the reference's TODO7 check, r_real of the numerator and of sum c D0,
r_real(B_core, D0), its primary and secondary range and whether it lies inside, the probes' coefficient of variation,
the times and the memory) and the primary verdict, read from the analysis in the job's work directory
(<work>/analysis/check42_summary.json) when the job wrote one. Table: one row per point. Artifact: the point JSONs,
stopped.json if there is one, the analysis files and pip_freeze.txt. A failed upload is recorded in the ledger
(wandb_status=failed) and never fails the job; upload again from a login node or the Mac.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402

ENTITY, PROJECT = "hasegawa01-allegheny-college", "soap-cbs"
MAX_ID = 64
SUMMARY, POINTS_CSV = "check42_summary.json", "check42_points.csv"
COLUMNS = ("point", "step", "j", "val_loss", "todo7_max_rel_diff", "r_N", "r_cD0", "r_b_core_D0", "primary_low",
           "primary_high", "primary_inside", "secondary_inside", "cv_cD0", "total_seconds",
           "max_memory_allocated_bytes")


def point_values(p, a=None):
    """One row: the measurement's values, and the analysis's (None without one)."""
    t7 = p.get("todo7_check") or {}
    a = a or {}
    r, prim, sec = a.get("r_real") or {}, a.get("primary") or {}, a.get("secondary") or {}
    rng = prim.get("range") or [None, None]
    return dict(point=p.get("point"), step=p.get("step"), j=p.get("j"), val_loss=p.get("val_loss"),
                todo7_max_rel_diff=max((t7.get("rel_diff") or {}).values(), default=None), r_N=r.get("N"),
                r_cD0=r.get("cD0"), r_b_core_D0=prim.get("value"), primary_low=rng[0], primary_high=rng[1],
                primary_inside=prim.get("inside"), secondary_inside=sec.get("inside"),
                cv_cD0=((a.get("recorded") or {}).get("cv_probes") or {}).get("cv_cD0"),
                total_seconds=(p.get("seconds") or {}).get("total"),
                max_memory_allocated_bytes=p.get("max_memory_allocated_bytes"))


def points_of(rec):
    out = []
    for f in rec.get("artifact_paths") or []:
        if Path(f).name.startswith("point_step") and Path(f).is_file():
            out.append(json.loads(Path(f).read_text()))
    return sorted(out, key=lambda p: str(p.get("point")))  # P1, P2: the order measured, not the file names'


def analysis_of(rec):
    """(the summary of the job's analysis or None, its files)."""
    d = Path(rec["analysis_dir"]) if rec.get("analysis_dir") else None
    if d is None or not (d / SUMMARY).is_file():
        return None, []
    return json.loads((d / SUMMARY).read_text()), [d / n for n in (SUMMARY, POINTS_CSV) if (d / n).is_file()]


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
        summary, analysis_files = analysis_of(rec)
        per = (summary or {}).get("points") or {}
        rows = [point_values(p, per.get(p.get("point"))) for p in points_of(rec)]
        run = wandb.init(entity=ENTITY, project=PROJECT, group=rec["wandb_group"], name=run_id, id=run_id,
                         job_type=rec["role"], config={k: v for k, v in rec.items() if not k.startswith("wandb_")},
                         resume="allow")
        values = {f"{r['point']}/{k}": v for r in rows for k, v in r.items() if k != "point"}
        values.update(status=rec["status"], n_points=len(rows),
                      primary_passed=None if summary is None else summary["primary"]["passed"],
                      analysis="none" if summary is None else "job work directory")
        run.summary.update(values)
        run.log({"points": wandb.Table(columns=list(COLUMNS), data=[[r[c] for c in COLUMNS] for r in rows])})
        files = [Path(f) for f in rec.get("artifact_paths") or [] if Path(f).is_file()] + analysis_files
        if rec.get("pip_freeze_path") and Path(rec["pip_freeze_path"]).is_file():
            files.append(Path(rec["pip_freeze_path"]))
        if files:
            art = wandb.Artifact(f"{run_id}-files", type="track3_check42")
            for f in files:
                art.add_file(str(f))
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # any failure is recorded, and the measurement's result stays as it is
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
