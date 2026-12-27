"""Upload exp07 TODO5's records to W&B from Drive (todo/todo5.md 図Bの推定 8, 図Aの解析 8, 図Bの解析 8).

    python -u todo5_upload_wandb.py [--root <dir>] [--drive <dir>] [--only <W&B run name>]

As todo4_upload_wandb.py (the part 15b request of 2026-12-26, sec. 3): entity hasegawa01-allegheny-college, project
soap-cbs, group exp07-todo5, on a CPU runtime, and only while no todo5 estimate process runs (a supervisor record of
processes/ still running, or a supervisor of this runtime alive). One W&B run per record, its name and id
exp07-todo5-<kind>-<the record's folder name>, resume="allow":
  setup        each record of setup/ (drivecheck's included); config = the record; job_type its role.
  first_check  each first_check/<UTC>/record.json; config = the record; files compare.json and record.json.
  process      each processes/<id>/supervisor.json that is closed; job_type estimate or appendix; config = the plan's
               fields that are no value (run_id, the number of rows, the plan's SHA-256), the estimate code's SHA-256
               and the GPU's name; history per point of each child = index, step, tokens, status, seconds and GPU
               memory; summary = the process records' status and counts. No estimate value goes up.
  figA, figB   each analysis that exists (run_record.json with exit code 0 and the two runs the same, every output with
               its SHA-256); job_type figA, figB_line3 or figB_all; files out/manifest.json, every file of its outputs
               (the values are in these files), run_record.json and compare_line3.json when there is one; summary =
               the manifest's name and SHA-256.
  check        each summary check/todo5_<UTC>.json, named by the file name without .json; files the .json and the
               .md; summary = all_passed and each criterion's verdict. Uploaded after the summary (notebook B2's
               last step) and not one of the records of the summary's criterion 9.
Each uploaded record gets wandb_status (ok or failed), wandb_url and wandb_error: in record.json, supervisor.json
(and this runtime's local copy when there is one), run_record.json or the summary JSON; these three keys are the
only change. A record with wandb_status ok is skipped, so nothing is uploaded twice; a record added later goes up as
a new run. WANDB_DIR is /content/wandb (outside the repository); the API key comes from the environment the notebook
gives this process only. The screen shows each record's W&B name and state only.

Imported unchanged from todo1_upload_wandb.py: ENTITY, PROJECT, MAX_ID. Copied from todo4_upload_wandb.py and
changed (todo5's records): running, upload_record (upload), targets, upload_all, main.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


U1 = _load("todo1_upload_wandb", "exp07_todo1_upload_tool")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
TC, C = R5.TC, R5.C
ENTITY, PROJECT, MAX_ID = U1.ENTITY, U1.PROJECT, U1.MAX_ID
GROUP = R5.GROUP
PREFIX = "exp07-todo5-"
W_KEYS = ("wandb_status", "wandb_url", "wandb_error")


def wandb_module():
    import wandb
    return wandb


def running(t5):
    """Estimate processes that may still run: Drive's supervisor records still running and this runtime's
    supervisors alive."""
    return sorted(set(R5.running_supervisors(t5)) | set(R5.processes_here()))


def no_w(rec):
    return {k: v for k, v in rec.items() if k not in W_KEYS}


def process_payload(t5, folder, sup):
    """(job_type, config, history rows, summary) of one estimate process; no estimate value is in them."""
    spec = R5.read_json_or_none(Path(folder) / "process.json") or {}
    plan = R5.read_json_or_none(Path(folder) / "plan.json") or {}
    tokens = {(r.get("run_id"), r.get("step")): r.get("tokens") for r in plan.get("rows") or []}
    cfg = dict(process_id=Path(folder).name, run_id=sup.get("run_id"), label=sup.get("label"), row=sup.get("row"),
               n_plan_rows=len(plan.get("rows") or []), plan_sha256=sup.get("plan_sha256"),
               estimate_code_sha256=spec.get("estimate_code_sha256"), gpu_name=sup.get("gpu_name") or spec.get(
                   "gpu_name"), commit=sup.get("commit"), runtime_id=sup.get("runtime_id"), boot_id=sup.get("boot_id"),
               session_id=sup.get("session_id"))
    rows, children = [], {}
    for p in R5.process_records(folder):
        rec = R5.read_json_or_none(p) or {}
        k = p.stem.rsplit("_a", 1)[-1]
        children[f"a{k}"] = dict(status=rec.get("status"), counts=rec.get("counts"), n_rows=rec.get("n_rows"),
                                 exception_type=rec.get("exception_type"), prep_seconds=rec.get("prep_seconds"),
                                 seconds_total=rec.get("seconds_total"))
        for r in rec.get("rows") or []:
            mem = r.get("gpu_memory") or {}
            rows.append(dict(child=int(k) if k.isdigit() else k, index=r.get("index"), step=r.get("step"),
                             tokens=tokens.get((r.get("run_id"), r.get("step"))), status=r.get("status"),
                             seconds=r.get("seconds"), gpu_memory_max_allocated=mem.get("max_allocated"),
                             gpu_memory_max_reserved=mem.get("max_reserved")))
    summary = dict(status=sup.get("status"), closing=sup.get("closing"), children=children,
                   n_children=len(sup.get("children") or []), flags=sup.get("flags") or [])
    return sup.get("kind") or "estimate", cfg, rows, summary


def targets(t5):
    """[(kind, W&B name, record path, local copy or None)] of every record to upload, in folder order."""
    out = []
    for p in sorted(R5.setup_root(t5).glob("*/record.json")) if R5.setup_root(t5).is_dir() else []:
        out.append(("setup", f"{PREFIX}setup-{p.parent.name}", p, None))
    for folder, rec in R5.first_checks(t5):
        if rec is not None:
            out.append(("first_check", f"{PREFIX}first_check-{folder.name}", folder / "record.json", None))
    for d in R5.process_dirs(t5):
        if (d / "supervisor.json").is_file():
            local = R5.local_pdir(d.name) / "supervisor.json"
            out.append(("process", f"{PREFIX}process-{d.name}", d / "supervisor.json",
                        local if local.is_file() else None))
    for kind in ("figA", "figB"):
        for folder in R5.analysis_folders(t5, kind):
            if R5.analysis_ok(folder):
                out.append((kind, f"{PREFIX}{kind}-{folder.name}", folder / "run_record.json", None))
    for p in sorted(R5.check_root(t5).glob("todo5_*.json")) if R5.check_root(t5).is_dir() else []:
        out.append(("check", f"{PREFIX}check-{p.stem}", p, None))
    return out


def payload(t5, kind, path):
    """(job_type, config, history rows, summary, files [(local path, name in the artifact)])."""
    rec = no_w(C.read_json(path))
    folder = Path(path).parent
    if kind == "setup":
        cfg = dict(rec)
        if isinstance(cfg.get("probe"), dict):
            cfg["probe"] = {a: b for a, b in cfg["probe"].items() if a != "env"}
        return rec.get("role") or "setup", cfg, [], dict(status=rec.get("status")), []
    if kind == "first_check":
        files = [(folder / n, n) for n in ("compare.json", "record.json") if (folder / n).is_file()]
        return "first_check", rec, [], dict(passed=rec.get("passed")), files
    if kind == "process":
        job, cfg, rows, summary = process_payload(t5, folder, rec)
        return job, cfg, rows, summary, []
    if kind in ("figA", "figB"):
        out = folder / "out"
        man = C.read_json(out / "manifest.json")
        files = [(out / "manifest.json", "out/manifest.json")]
        files += [(out / n, f"out/{n}") for n in sorted(man.get("outputs") or {})]
        files += [(folder / n, n) for n in ("run_record.json", "compare_line3.json") if (folder / n).is_file()]
        job = "figA" if kind == "figA" else f"figB_{rec.get('scope')}"
        cfg = dict(folder=folder.name, args=rec.get("args"), exit_code=rec.get("exit_code"),
                   tool_sha256=rec.get("tool_sha256"), versions=rec.get("versions"), commit=rec.get("commit"),
                   boot_id=rec.get("boot_id"), runtime_id=rec.get("runtime_id"), scope=rec.get("scope"))
        summary = dict(manifest="out/manifest.json", manifest_sha256=C.sha256_file(out / "manifest.json"),
                       same=(rec.get("comparison") or {}).get("same"))
        return job, cfg, [], summary, files
    md = Path(path).with_suffix(".md")
    files = [(Path(path), Path(path).name)] + ([(md, md.name)] if md.is_file() else [])
    crit = {k: (v or {}).get("passed") for k, v in (rec.get("criteria") or {}).items()}
    return "check", dict(file=Path(path).name, sha256=C.sha256_file(path)), [], \
        dict(all_passed=rec.get("all_passed"), criteria=crit), files


def write_back(path, local, rec):
    """The record with its W&B keys, on Drive and in this runtime's local copy when there is one."""
    text = C.json_text(rec)
    TC.drive_write(path, text)
    if local is not None and Path(local).is_file():
        C.write_checked(local, text)


def upload(t5, kind, name, path, local):
    """Copied from todo4_upload_wandb.upload_record and changed: 0 uploaded, 1 failed (recorded), 2 skipped."""
    rec = C.read_json(path)
    if rec.get("wandb_status") == "ok":
        print(f"{name}: ok（上げてある。上げ直さない）")
        return 2
    if kind == "setup" and rec.get("status") == "running" or kind == "process" and rec.get("status") == "running":
        print(f"{name}: running（上げない）", file=sys.stderr)
        return 2
    if rec.get("test_mode") and not C.test_mode():
        print(f"{name}: a test record（上げない）", file=sys.stderr)
        return 2
    if len(name) > MAX_ID:
        print(f"{name}: {len(name)} characters, W&B allows {MAX_ID}（上げない）", file=sys.stderr)
        return 2
    try:
        job, cfg, rows, summary, files = payload(t5, kind, path)
        wandb = wandb_module()
        run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, name=name, id=name, job_type=job, config=cfg,
                         resume="allow")
        done = run.step  # rows before it were uploaded by an earlier attempt
        for i, row in enumerate(rows):
            if i >= done:
                run.log(row, step=i)
        run.summary.update(summary)
        if files:
            art = wandb.Artifact(f"{name}-files", type=f"todo5_{kind}")
            for local_path, arc in files:
                art.add_file(str(local_path), name=arc)
            run.log_artifact(art)
        url = run.url
        run.finish()
    except Exception as e:  # noqa: BLE001 - recorded; the record's result is unchanged
        rec.update(wandb_status="failed", wandb_error=f"{type(e).__name__}: {e}")
        write_back(path, local, rec)
        print(f"{name}: failed（{type(e).__name__}）", file=sys.stderr)
        return 1
    rec.update(wandb_status="ok", wandb_url=url, wandb_error=None)
    write_back(path, local, rec)
    print(f"{name}: ok")
    return 0


def upload_all(t5, only=None):
    busy = running(t5)
    if busy:
        print(f"todo5 estimate processes may still run {busy}; nothing is uploaded until none runs", file=sys.stderr)
        return 2
    os.environ["WANDB_DIR"] = str(TC.wandb_dir())
    TC.wandb_dir().mkdir(parents=True, exist_ok=True)
    codes = []
    for kind, name, path, local in targets(t5):
        if only is not None and name != only:
            continue
        codes.append(upload(t5, kind, name, path, local))
    if only is not None and not codes:
        print(f"{only}: no such record", file=sys.stderr)
        return 2
    return 1 if 1 in codes else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--drive")
    ap.add_argument("--only")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else R5.default_root()
    t5 = Path(args.drive) if args.drive else root / "todo5"
    try:
        TC.require_drive()
        return upload_all(t5, args.only)
    except (C.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}（{e if isinstance(e, C.ToolError) else 'the text is not shown'}）",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
