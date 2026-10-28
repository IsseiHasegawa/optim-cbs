"""exp03 stream M stage 0: the verdicts of runs 1-3 and connection 3 (spec 11-2 sec. 9, decision 3, todo/todo9.md stage
0, rules fixed before the results). Standard library only.

    python scripts/track3_muonh_s0_verdict.py --ledger-dir <dir> [--repo <Modded-NanoGPT clone>] [--runs-dir <dir>] \
        --out <json>

Never run inside a job (spec 11-2 revision 1 item 6): after the four stage-0 jobs have closed their ledgers, by hand on
a Bridges-2 login node with --ledger-dir $PROJECT/ledger/runs, and on the Mac with --repo and --runs-dir to put run 2
beside the 10 public logs.

Reads, of each role, the latest stage-0 ledger that is neither invalid nor a second run for diagnosis; the eval rows of
the runs' metrics_open.jsonl (the val loss only), the det job's comparison, det-copy's blind_check output and the
recheck's result. On the Mac the paths of the ledgers are Bridges-2's: --runs-dir <dir> reads <dir>/<the part after
runs/exp03/> for a file that is not where the ledger says.
  run 1 (dang): |val loss at K = 3,250 (every digit) - 3.2772| / sqrt(1/1 + 1/1) < 0.004 passes; the difference from
                3.27768 (F.7.1's first row) is given beside it;
  run 2 (rec37): |val loss - 3.278635| / sqrt(1/1 + 1/10) < 0.004 passes; with --repo, the 10 public #37 logs' curves
                (every 125 steps) and time beside run 2's curve, time and GPU memory (never part of the verdict);
  run 3 (det): the comparison passes, it compared the val losses at exactly s = 0, 125 and 250 (revision 2 item 6),
                its --check-records part passes and det-copy's blind_check with --expect-steps 1,125 has gate_ok (exit 0
                without the coarse range, revision 1 item 3);
  connection 3 (recheck): recheck_verdict pass.
The comparisons are made exactly (in fractions, the threshold squared), so a value on the boundary is not decided by
rounding. Out: per run pass, fail or no verdict (a run missing or not complete) with todo9.md's next step when it is not
a pass, and what the four together allow (uses; revision 1 items 10 and 14); numbers are only val losses and their
differences, seconds and memory.
Exit 0 when every run has a verdict, 1 otherwise.
"""
import argparse
import json
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_log  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402

THRESHOLD = Fraction(4, 1000)  # the Track 3 rule (sigma 0.0013, 3.08 sigma)
DANG = dict(ref=Fraction("3.2772"), alt=3.27768, n_ref=1)  # Dang et al. Table 13; F.7.1's first row beside it
REC37 = dict(ref=Fraction("3.278635"), n_ref=10)  # the mean of #37's 10 public logs at step 3,250
PASS, FAIL, NONE = "pass", "fail", "no verdict"
VAL_STEPS = (0, 125, 250)  # the eval steps of the det runs' first 250 steps
STOPPED_KINDS = ("observation", "recomputed_invalid")  # recheck_stop_kind of a recheck that stopped on its inputs
STATEMENT = "Track 3の比較式で有意な差はなかった"  # todo9.md: how a pass is written (never "the same")
NEXT = {
    "dang": "調整し直さない。値の写し・実装（run 2・3の結果）・データの順に確かめ、誤りがなければ「再現せず」と記録して段階2に進む",
    "rec37": "自動で進まない。原因を切り分け（run 3、logの設定値、PyTorchの版2.14対公開logの2.11）、段階2に進むかはユーザーが決める",
    "det": ("実装の不一致として止める（CLAUDE.md 8節）。走っているrun 1・2を止め（ユーザーがscancel）、ledgerをstoppedで閉じて"
            "invalidにし、W&Bにtag invalid。判定にも段階2にも使わない。切り分けは元の#37どうし→probeと記録を切った写しの順"
            "（決定11の3）"),
    "recheck": ("実装の不一致として止める。run 1の学習（loss、保存）は(c)が合格なら使えるが、run 1の学習の中の推定の記録は、原因が"
                "分かるまで段階2・3に使わない。同じ計算を2回走らせるのは原因の切り分けのためで、合否は変えない"),
}


def relocate(path, runs_dir):
    """The file of a ledger's path, or under runs_dir when it is not there (the Mac's copy)."""
    if not path:
        return None
    p = Path(path)
    if p.exists() or runs_dir is None or "/runs/exp03/" not in str(p):
        return p
    return Path(runs_dir) / str(p).split("/runs/exp03/", 1)[1]


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, TypeError, ValueError):
        return None


def evals(rec, runs_dir):
    """[(step, val loss, train time)] of the run's metrics_open.jsonl, or None if it cannot be read."""
    path = relocate(str(Path(rec["sweep_out"]) / "metrics_open.jsonl") if rec.get("sweep_out") else None, runs_dir)
    try:
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except (OSError, ValueError, AttributeError):
        return None
    return [(r["step"], r["val_loss"], r.get("train_time_s")) for r in rows if r.get("kind") == "eval"]


def loss_rule(value, ref, n_ref):
    """|value - ref| / sqrt(1/1 + 1/n_ref) < 0.004, decided exactly; the statistic as a float."""
    d = Fraction(value) - ref
    var = 1 + Fraction(1, n_ref)
    return dict(value=value, ref=float(ref), diff=float(d), statistic=abs(float(d)) / math.sqrt(float(var)),
                threshold=float(THRESHOLD), passes=d * d < THRESHOLD * THRESHOLD * var)


def training_run(role, rec, runs_dir, rule):
    out = dict(role=role, run_id=None if rec is None else rec["run_id"])
    if rec is None or rec.get("status") != "complete":
        return dict(out, verdict=NONE, why="no complete run" if rec is None else f"status {rec.get('status')}",
                    next=NEXT[role])
    rows = evals(rec, runs_dir)
    final = [v for s, v, _ in rows or [] if s == ML.K]
    if len(final) != 1 or not isinstance(final[0], float) or not math.isfinite(final[0]):
        return dict(out, verdict=NONE, why=f"metrics_open.jsonl gives {len(final)} finite val losses at step {ML.K}",
                    next=NEXT[role])
    res = rule(final[0])
    verdict = PASS if res["passes"] else FAIL
    return dict(out, verdict=verdict, **res, statement=STATEMENT if verdict == PASS else None,
                next=None if verdict == PASS else NEXT[role],
                train_time_s=next((t for s, _, t in rows if s == ML.K), None),
                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"), elapsed_s=rec.get("elapsed_s"))


def run1(rec, runs_dir):
    out = training_run("dang", rec, runs_dir, lambda v: loss_rule(v, DANG["ref"], DANG["n_ref"]))
    if out.get("value") is not None:
        out["diff_alt"] = out["value"] - DANG["alt"]
    return out


def run2(rec, runs_dir):
    return training_run("rec37", rec, runs_dir, lambda v: loss_rule(v, REC37["ref"], REC37["n_ref"]))


def run3(orig, copy, runs_dir):
    out = dict(role="det", run_ids=[None if r is None else r["run_id"] for r in (orig, copy)])
    if orig is None or copy is None or orig.get("job_id") != copy.get("job_id"):
        return dict(out, verdict=NONE, why="det-orig and det-copy of one job are needed", next=NEXT["det"])
    if (orig.get("status"), copy.get("status")) != ("complete", "complete"):
        return dict(out, verdict=NONE, why=f"status {orig.get('status')} and {copy.get('status')}", next=NEXT["det"])
    cmp_ = read_json(relocate(copy.get("compare_path"), runs_dir))
    if not isinstance(cmp_, dict):
        return dict(out, verdict=NONE, why="the comparison's output cannot be read", next=NEXT["det"])
    parts = dict(comparison=cmp_.get("verdict") == "pass" and copy.get("compare_verdict") == "pass",
                 # revision 2 item 6: the val losses compared at exactly s = 0, 125 and 250
                 val_loss_steps=(cmp_.get("val_loss") or {}).get("common_steps") == list(VAL_STEPS),
                 check_records=(cmp_.get("records_b") or {}).get("ok") is True,
                 blind_check=copy.get("blind_gate_ok") is True
                 and copy.get("blind_expect_steps") == list(ML.RECHECK_STEPS))
    verdict = PASS if all(parts.values()) else FAIL
    return dict(out, verdict=verdict, parts=parts, next=None if verdict == PASS else NEXT["det"])


def connection3(rec):
    out = dict(role="recheck", run_id=None if rec is None else rec["run_id"])
    if rec is None or rec.get("status") != "complete" or rec.get("recheck_verdict") not in ML.VERDICTS:
        why = "no complete recheck" if rec is None else f"status {rec.get('status')}" + (
            f" ({rec['recheck_stop_kind']})" if rec.get("recheck_stop_kind") else "")
        return dict(out, verdict=NONE, why=why, stop_kind=None if rec is None else rec.get("recheck_stop_kind"),
                    next=NEXT["recheck"])
    verdict = PASS if rec["recheck_verdict"] == "pass" else FAIL
    return dict(out, verdict=verdict, summary=rec.get("recheck_summary"),
                next=None if verdict == PASS else NEXT["recheck"])


def uses(r1, r2, r3, c3, dang=None, recheck=None):
    """What the four verdicts allow (todo9.md, the use of the results and the next steps; revision 1 items 10, 14).
    dang and recheck: the ledgers of run 1 and of connection 3."""
    copy_ok = r3["verdict"] == PASS
    run1_ok = copy_ok and dang is not None and dang.get("status") == "complete"  # run 3 failed: run 1 is not used
    mismatch = recheck is not None and recheck.get("recheck_stop_kind") == "observation"
    waiting = [k for k, r in (("run 1", r1), ("run 2", r2), ("run 3", r3), ("つながり3", c3)) if r["verdict"] == NONE]
    stopped = c3.get("stop_kind") if c3["verdict"] == NONE else None
    if FAIL in (r3["verdict"], c3["verdict"]):  # todo9.md: either fail stops stage 2, whatever else is still open
        stage2 = "段階2に進まない（原因を切り分けてから、ユーザーが決める）" + (
            f"。まだ判定のない回：{'、'.join(waiting)}" if waiting else "")
    elif stopped in STOPPED_KINDS:  # revision 2 item 5: a recheck that stopped is not one still to come
        stage2 = f"つながり3が止まった（{stopped}）。原因を切り分けてから、ユーザーが決める"
    elif waiting:
        stage2 = f"判定待ち（判定なし：{'、'.join(waiting)}）"
    elif r2["verdict"] != PASS:
        stage2 = "段階2に進むかはユーザーが決める（run 2が合格でない）"
    else:
        stage2 = "段階2の前提を満たす" + ("（run 1は確かめの後「再現せず」と記録する）" if r1["verdict"] == FAIL else "")
    return dict(
        run1_training_usable=run1_ok,
        run1_saves_usable=run1_ok and not mismatch,
        run1_saves_note=("原因が分かるまで使わない（recheckが観測の保存とのビット不一致で止まった。写しの保存はrun 1と同じ作り）"
                         if mismatch else None),
        run1_in_training_estimates_usable=run1_ok and c3["verdict"] == PASS,
        loss_difference_of_runs_1_2_read_as_settings=copy_ok, stage2=stage2)


def public_curves(repo):
    """{log: [(step, val loss, train time)]} of the 10 public #37 logs at 4ea6b93 (todo1_check.py's reading)."""
    import extract_track3_code as X
    X.check_head(repo)
    out = {}
    for path in X.log_paths_37(repo):
        log = track3_log.parse(X.git(repo, "show", f"{X.COMMIT}:{path}"))
        if len(log.trials) != 1:
            raise ValueError(f"{path}: {len(log.trials)} trials, 1 expected")
        out[path] = [(p.step, p.val_loss, p.train_time) for p in log.trials[0].points]
    return out


def side_by_side(rec2, runs_dir, repo):
    """Run 2's curve, time and memory beside the public logs' (recorded, not judged)."""
    curves = public_curves(repo)
    ours = evals(rec2, runs_dir) if rec2 is not None else None
    steps = sorted({s for c in curves.values() for s, _, _ in c})
    pub = {s: [v for c in curves.values() for t, v, _ in c if t == s] for s in steps}
    times = [c[-1][2] for c in curves.values() if c and c[-1][0] == ML.K]
    return dict(
        public_logs=sorted(curves), steps=steps,
        public_mean={str(s): statistics.fmean(v) for s, v in pub.items()},
        public_min={str(s): min(v) for s, v in pub.items()}, public_max={str(s): max(v) for s, v in pub.items()},
        run2={str(s): v for s, v, _ in ours or []},
        public_train_time_s=dict(mean=statistics.fmean(times) if times else None, n=len(times)),
        run2_train_time_s=next((t for s, _, t in ours or [] if s == ML.K), None),
        run2_gpu_memory_used_max_mib=None if rec2 is None else rec2.get("gpu_memory_used_max_mib"),
        note="公開の10本は8枚のH100・PyTorch 2.11.0+cu130、run 2は1枚・2.14.0+cu130で、Recorderの勾配の記録の上乗せが入る")


def verdicts(ledger_dir, repo=None, runs_dir=None):
    latest = {role: ML.latest(ledger_dir, role) for role in ML.ROLES}
    r1, r2 = run1(latest["dang"], runs_dir), run2(latest["rec37"], runs_dir)
    r3 = run3(latest["det-orig"], latest["det-copy"], runs_dir)
    c3 = connection3(latest["recheck"])
    out = dict(run1=r1, run2=r2, run3=r3, connection3=c3,
               uses=uses(r1, r2, r3, c3, dang=latest["dang"], recheck=latest["recheck"]),
               ledgers={role: None if r is None else r["run_id"] for role, r in latest.items()})
    if repo is not None:
        out["run2_side_by_side"] = side_by_side(latest["rec37"], runs_dir, repo)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--repo")
    ap.add_argument("--runs-dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not replaced", file=sys.stderr)
        return 2
    result = verdicts(args.ledger_dir, args.repo, args.runs_dir)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    for key in ("run1", "run2", "run3", "connection3"):
        r = result[key]
        extra = f" diff {r['diff']:+.6f} statistic {r['statistic']:.6f}" if "statistic" in r else ""
        print(f"{key}: {r['verdict']}{extra}" + (f" ({r['why']})" if r.get("why") else ""))
    print(f"stage 2: {result['uses']['stage2']}")
    return 0 if all(result[k]["verdict"] != NONE for k in ("run1", "run2", "run3", "connection3")) else 1


if __name__ == "__main__":
    sys.exit(main())
