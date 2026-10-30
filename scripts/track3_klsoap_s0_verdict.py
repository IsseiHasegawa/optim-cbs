"""exp03 stream K stage 0: the verdicts of runs 1-3 and the connection, and run 4's record (spec 12-2 sec. 10, stream
K decision 6, todo/todo10.md stage 0, rules fixed before the results). Standard library only.

    python scripts/track3_klsoap_s0_verdict.py --ledger-dir <dir> --out <json> [--runs-dir <dir>]

Never run inside a job: after the stage-0 ledgers are closed, by hand on a Bridges-2 login node with --ledger-dir
$PROJECT/ledger/runs, or on the Mac with --runs-dir <dir> (a file that is not where the ledger says is read from
<dir>/<the part after runs/exp03/>).
Reads the stage-0 ledgers that are neither invalid nor a second run for diagnosis: the latest of dang, rec19, recheck;
the latest det job (its four roles; the det jobs before it are listed beside it; a det job marked invalid is read and
listed as any other, with its mark, since todo10.md's rule 3b counts it: its revision of 2026-10-30 13:4x EDT, item 4)
and the latest timing job (its four batches); the eval rows of metrics_open.jsonl (the val loss only), the det
comparison's output, the blind_check and check outputs.
  run 1 (dang): |val loss at K = 3,250 (every digit) - 3.2707| / sqrt(1/1 + 1/1) < 0.004 and the check of sec. 7
                (the settings included) exit 0; the difference from 3.26964 and, recorded only, the statistic with
                n2 = 12 beside it;
  run 2 (rec19): |val loss at K = 3,125 - 3.2780033| / sqrt(1/1 + 1/6) < 0.004;
  run 3 (det): the comparison's verdict pass, det-copy's blind_check (--expect-steps 1,2,125 with --probe-meta)
                gate_ok and det-copy's check of sec. 7 (S6) exit 0; undetermined is "判定できない" with todo10.md's rule 3b;
                its mode, and for tolerance D_s, the largest per kind and the thresholds, beside it;
  connection (recheck): recheck_verdict pass; a stop (exit 2) gives its kind; beside it, whether the recheck's parent
                is det-copy of the det job run 3 was judged on;
  run 4 (timing): no verdict: per batch the median and the 90% quantile of a step's seconds, the probe's and the
                microbatch record's seconds, the largest GPU memory, and the time limit of stage 2's 1/4x job
                (13,000 steps x its step's seconds x 1.3 + 15 minutes; stream K decision 6-4);
  sec. 10.5: an OutOfMemoryError point or an error of that type in run 1 or run 4, or a largest max_memory_allocated
                above 72 x 10^9 bytes, marks stage 2's in-training records as not to be submitted before the cause is
                fixed (the user decides); when none is seen but run 1's blind_check output or its gpu_memory_max, or
                one of run 4's four batches, cannot be read or is missing, the mark is unknown (todo10.md's revision,
                item 5): only memory checked and never above the limit leaves no mark;
  uses (sec. 10.6): run1_training_usable, run1_saves_usable and in_training_records_usable (true only with run 3 and
                the connection passed, no memory mark, the mark known and run 1's blind_check gate_ok true: todo10.md
                "run 1の段階2での役割"; false when one of them fails; "判定待ち" otherwise).
The comparisons with the references are made exactly (in fractions, the threshold squared), so a value on the boundary
is not decided by rounding. Numbers out are only val losses and their differences, D_s, seconds and memory.
Exit 0 when runs 1-3 and the connection each have a verdict, 1 otherwise.
"""
import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_klsoap_ledger as KL  # noqa: E402

THRESHOLD = Fraction(4, 1000)  # the Track 3 rule (sigma 0.0013, 3.08 sigma)
DANG = dict(ref=Fraction("3.2707"), alt=3.26964, n_ref=1, n_alt_stat=12, K=3250)  # Dang et al. Table 13, Table 20
REC19 = dict(ref=Fraction("3.2780033"), n_ref=6, K=3125)  # the mean of #19's 6 public logs (todo5.md line 25)
MEMORY_LIMIT = 72 * 10 ** 9  # 90% of 80 GB (K-f)
STAGE2_QUARTER_STEPS, STAGE2_MARGIN_S = 13000, 15 * 60  # stream K decision 6-4: 1/4x, x 1.3 + 15 minutes
PASS, FAIL, NONE, UNDETERMINED = "pass", "fail", "no verdict", "undetermined"
STATEMENT = "Track 3の比較式で有意な差はなかった"  # todo10.md: how a pass is written (never "the same")
NEXT = {
    "dang": ("調整し直さない。値の写し→実装（run 2・3の結果）→データの順に確かめ、誤りがなければ「再現せず」と記録して進む。誤りを見つけて"
             "直したら、誤りの内容をcommitしてから走らせ直し、1回目の結果も報告に残す（Q3）"),
    "rec19": ("自動で進まない。原因を切り分け（run 3、logの設定値、PyTorchの版）、進むかはユーザーが決める。誤りを見つけて直したら、誤りの"
              "内容をcommitしてから走らせ直し、1回目の結果も報告に残す（Q3）"),
    "det": ("実装の不一致として止める（CLAUDE.md 8節）。走っているrun 1・2を止め（ユーザーがscancel）、run 1・2（dang・rec19）の"
            "ledgerをstoppedで閉じてinvalidにし、W&Bにtag invalid。detのledgerはinvalidにしない（規則3bの回数に数える）。"
            "判定にも段階2にも使わない"),
    "incomplete": ("判定できない（値によらない理由）。detのjobを1回だけ、4本すべて走らせ直す（判定には2回目だけを使い、1回目も報告に残す。"
                   "2回目も判定できないなら走らせ直さない）。run 1・2は止めない"),
    "incomplete_again": ("判定できない（値によらない理由）。このdetのjobは規則3bの走らせ直し（2回目）なので、さらに走らせ直さない"
                         "（todo10の規則3b）。原因を切り分けてから、ユーザーが決める。run 1・2は止めない"),
    "value": ("判定できない（値による理由）。走らせ直さない。原因の切り分け（診断の2回目。判定に数えない）の後、見た値を開示した時刻つきの改定"
              "で決めるか、段階2に進まないかを、ユーザーが決める。run 1・2は止めない"),
    "recheck": ("実装の不一致として止める。run 1の学習（loss、保存）はrun 3が合格なら使えるが、run 1の学習の中の推定の記録は、原因が"
                "分かるまで段階2・3に使わない"),
    "memory": "段階2の学習の中の記録を投入する前に、原因を直す（ユーザーが決める）",
    "memory_unknown": ("メモリとOOMの印が不明（読めない・ない出力がある）。run 1の学習の中の記録は判定待ち。出力をそろえてから判定し直す"
                       "（todo10の段階0の改定の5）"),
}
MARK, NO_MARK, UNKNOWN = "あり", "なし", "不明"  # sec. 10.5's mark
PENDING = "判定待ち"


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


def final_loss(rec, runs_dir, K):
    rows = evals(rec, runs_dir)
    final = [v for s, v, _ in rows or [] if s == K]
    if len(final) != 1 or not isinstance(final[0], float) or not math.isfinite(final[0]):
        return None, f"metrics_open.jsonl gives {len(final)} finite val losses at step {K}", rows
    return final[0], None, rows


def run1(rec, runs_dir):
    out = dict(role="dang", run_id=None if rec is None else rec["run_id"])
    if rec is None or rec.get("status") != "complete":
        return dict(out, verdict=NONE, why="no complete run" if rec is None else f"status {rec.get('status')}",
                    next=NEXT["dang"])
    value, why, rows = final_loss(rec, runs_dir, DANG["K"])
    if why:
        return dict(out, verdict=NONE, why=why, next=NEXT["dang"])
    res = loss_rule(value, DANG["ref"], DANG["n_ref"])
    alt = loss_rule(value, DANG["ref"], DANG["n_alt_stat"])
    settings_ok = rec.get("check_exit") == 0
    verdict = PASS if res["passes"] and settings_ok else FAIL
    return dict(out, verdict=verdict, **res, diff_alt=value - DANG["alt"], statistic_n2_12=alt["statistic"],
                check_exit=rec.get("check_exit"), statement=STATEMENT if verdict == PASS else None,
                why=None if settings_ok else f"the check of sec. 7 (the settings) exit {rec.get('check_exit')}",
                next=None if verdict == PASS else NEXT["dang"],
                train_time_s=next((t for s, _, t in rows if s == DANG["K"]), None),
                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"), elapsed_s=rec.get("elapsed_s"))


def run2(rec, runs_dir):
    out = dict(role="rec19", run_id=None if rec is None else rec["run_id"])
    if rec is None or rec.get("status") != "complete":
        return dict(out, verdict=NONE, why="no complete run" if rec is None else f"status {rec.get('status')}",
                    next=NEXT["rec19"])
    value, why, rows = final_loss(rec, runs_dir, REC19["K"])
    if why:
        return dict(out, verdict=NONE, why=why, next=NEXT["rec19"])
    res = loss_rule(value, REC19["ref"], REC19["n_ref"])
    verdict = PASS if res["passes"] else FAIL
    return dict(out, verdict=verdict, **res, check_exit=rec.get("check_exit"),
                statement=STATEMENT if verdict == PASS else None, next=None if verdict == PASS else NEXT["rec19"],
                train_time_s=next((t for s, _, t in rows if s == REC19["K"]), None),
                gpu_memory_used_max_mib=rec.get("gpu_memory_used_max_mib"), elapsed_s=rec.get("elapsed_s"))


def det_jobs(recs):
    """{job id: {role: ledger}} of the det jobs that are not diagnostic, those marked invalid included (recs is every
    stage-0 ledger: todo10.md's revision of 2026-10-30 13:4x EDT, item 4)."""
    out = {}
    for r in recs:
        if r["role_name"] in KL.DET_ROLES and not r.get("diagnostic"):
            out.setdefault(r["job_id"], {})[r["role_name"]] = r
    return out


def invalid_of(rs):
    """The reasons of the job's ledgers marked invalid (empty if none is)."""
    return sorted({str(r.get("invalid_reason")) for r in rs.values() if r.get("invalid") is True})


def det_summary(rs):
    verdict, kind = KL.det_outcome(list(rs.values()))
    return dict(roles={k: v.get("status") for k, v in rs.items()}, verdict=verdict, undetermined_kind=kind,
                mode=next((r.get("compare_mode") for r in rs.values() if r.get("compare_mode")), None),
                invalid=bool(invalid_of(rs)))


def run3(jobs, runs_dir):
    order = sorted(jobs, key=int)
    if not order:
        return dict(role="det", verdict=NONE, why="no det job", next=NEXT["det"], earlier=[])
    job = order[-1]
    rs = jobs[job]
    copy = rs.get("det-copy") or {}
    out = dict(role="det", job_id=job, run_ids={k: v["run_id"] for k, v in rs.items()},
               earlier=[dict(job_id=j, **det_summary(jobs[j])) for j in order[:-1]])
    if any(r.get("status") == "running" for r in rs.values()):  # not closed yet: no comparison to read
        return dict(out, verdict=NONE, why="a ledger of the det job is still running", next=NEXT["det"])
    verdict, kind = KL.det_outcome(list(rs.values()))
    marked = invalid_of(rs)
    if marked:  # off the procedure (det ledgers are never marked): counted for rule 3b, never judged
        return dict(out, verdict=NONE, invalid=True, invalid_reasons=marked, comparison_verdict=verdict,
                    why=f"det job {job} is marked invalid; todo10.md's rule 3b counts it and it is not judged",
                    next="ユーザーが決める（detのledgerはinvalidにしない決まり：todo10の段階0の改定の4）")
    cmp_ = read_json(relocate(copy.get("compare_path"), runs_dir)) if copy.get("compare_path") else None
    detail = {}
    if isinstance(cmp_, dict):
        detail = dict(mode=cmp_.get("mode"), own_vs_obs=cmp_.get("own_vs_obs"), D=cmp_.get("D"),
                      thresholds=cmp_.get("thresholds"), val_loss_units=cmp_.get("val_loss_units"))
    if verdict == UNDETERMINED:
        # rule 3b allows one more det job after an incomplete one; this one may already be it
        again = (kind or "incomplete") == "incomplete" and any(
            KL.det_outcome(list(jobs[j].values())) == (UNDETERMINED, "incomplete") for j in order[:-1])
        return dict(out, verdict=UNDETERMINED, undetermined_kind=kind, statement="判定できない（原因を切り分けてからユーザーが決める）",
                    next=NEXT["incomplete_again" if again else kind or "incomplete"], **detail)
    parts = dict(comparison=verdict == PASS,
                 blind_check=copy.get("blind_gate_ok") is True
                 and copy.get("blind_expect_steps") == list(KL.RECHECK_STEPS) and bool(copy.get("blind_probe_meta")),
                 check=copy.get("check_exit") == 0)
    v = PASS if all(parts.values()) else FAIL
    return dict(out, verdict=v, parts=parts, mode=copy.get("compare_mode"), own_vs_obs=copy.get("own_vs_obs"),
                next=None if v == PASS else NEXT["det"],
                **{k: x for k, x in detail.items() if k not in ("mode", "own_vs_obs")})


def connection(rec, r3_job=None):
    """The recheck's verdict, with its parent's det job beside run 3's (revision 2, minor 2)."""
    parent_job = ((rec or {}).get("parent") or {}).get("job_id")
    out = dict(role="recheck", run_id=None if rec is None else rec["run_id"], parent_job_id=parent_job,
               run3_job_id=r3_job, parent_is_run3_job=None if parent_job is None or r3_job is None
               else parent_job == r3_job)
    if rec is None or rec.get("status") != "complete" or rec.get("recheck_verdict") not in KL.VERDICTS:
        why = "no complete recheck" if rec is None else f"status {rec.get('status')}" + (
            f" ({rec['recheck_stop_kind']})" if rec.get("recheck_stop_kind") else "")
        return dict(out, verdict=NONE, why=why, stop_kind=None if rec is None else rec.get("recheck_stop_kind"),
                    next=NEXT["recheck"])
    verdict = PASS if rec["recheck_verdict"] == "pass" else FAIL
    return dict(out, verdict=verdict, summary=rec.get("recheck_summary"),
                next=None if verdict == PASS else NEXT["recheck"])


def is_count(x):
    return isinstance(x, int) and not isinstance(x, bool)


def oom_or_memory(blind):
    """(an OutOfMemoryError point or error, the largest max_memory_allocated) of a blind_check output; (None, None)
    when it cannot be read or is one that read nothing (exit 2), the memory None when it has none."""
    if not isinstance(blind, dict) or blind.get("exit") not in (0, 1):
        return None, None
    oom = any(p.get("exception_type") == "OutOfMemoryError" for p in blind.get("points") or []) or \
        "OutOfMemoryError" in (blind.get("errors_types") or {})
    mem = blind.get("gpu_memory_max")
    return oom, mem if is_count(mem) else None


def run4(recs, runs_dir):
    """Run 4's record: per batch of the latest timing job (not diagnostic)."""
    jobs = {}
    for r in recs:
        if r["role_name"] == "timing" and not r.get("diagnostic"):
            jobs.setdefault(r["job_id"], []).append(r)
    if not jobs:
        return dict(role="timing", verdict="判定なし（記録）", batches=[], why="no timing job")
    job = max(jobs, key=int)
    batches = []
    for r in sorted(jobs[job], key=lambda x: x["batch_tokens"]):
        chk = read_json(relocate(r.get("check_path"), runs_dir)) if r.get("check_path") else None
        t = (chk or {}).get("timing") or {}
        oom, mem = oom_or_memory(read_json(relocate(r.get("blind_path"), runs_dir)) if r.get("blind_path") else None)
        batches.append(dict(batch_tokens=r["batch_tokens"], setting=r.get("setting"), status=r.get("status"),
                            step_seconds_median=t.get("step_seconds_median"),
                            step_seconds_p90=t.get("step_seconds_p90"),
                            probe_seconds_median=t.get("probe_seconds_median"),
                            probe_seconds_first=t.get("probe_seconds_first"),
                            train_seconds_median=t.get("train_seconds_median"),
                            gpu_memory_max_allocated=t.get("gpu_memory_max_allocated"), oom=oom, blind_gpu_max=mem,
                            gpu_memory_used_max_mib=r.get("gpu_memory_used_max_mib")))
    quarter = next((b for b in batches if b["batch_tokens"] == KL.TIMING_BATCHES[0]), None)
    step = (quarter or {}).get("step_seconds_median")
    cap = None if step is None else dict(seconds=STAGE2_QUARTER_STEPS * step * 1.3 + STAGE2_MARGIN_S,
                                         rule="13,000 steps x the 1/4x step's seconds (median) x 1.3 + 15 minutes")
    return dict(role="timing", job_id=job, verdict="判定なし（記録）", batches=batches, stage2_quarter_cap=cap)


def memory_flags(dang, r4, runs_dir):
    """Sec. 10.5 from run 1's and run 4's blind_check outputs: the mark (MARK when an OutOfMemoryError or a memory
    above the limit is seen anywhere; else UNKNOWN when run 1's output or its gpu_memory_max, or one of run 4's four
    batches, cannot be read or is missing; NO_MARK only when every one was read and none is above the limit)."""
    seen, unread = [], []
    if dang is None:
        unread.append("dang (no ledger)")
    else:
        oom, mem = oom_or_memory(read_json(relocate(dang["blind_path"], runs_dir)) if dang.get("blind_path")
                                 else None)
        seen.append(dict(run="dang", oom=oom, gpu_memory_max=mem))
    batches = {b["batch_tokens"]: b for b in r4.get("batches") or []}
    for B in KL.TIMING_BATCHES:
        if B not in batches:
            unread.append(f"timing B{B} (no ledger)")
            continue
        seen.append(dict(run=f"timing B{B}", oom=batches[B]["oom"], gpu_memory_max=batches[B]["blind_gpu_max"]))
    unread += [x["run"] for x in seen if x["oom"] is None or x["gpu_memory_max"] is None]
    over = [x["run"] for x in seen if x["gpu_memory_max"] is not None and x["gpu_memory_max"] > MEMORY_LIMIT]
    ooms = [x["run"] for x in seen if x["oom"]]
    flagged = bool(over or ooms)
    mark = MARK if flagged else UNKNOWN if unread else NO_MARK
    return dict(runs=seen, out_of_memory=ooms, above_72e9_bytes=over, unread=unread, flagged=flagged, mark=mark,
                next=NEXT["memory"] if flagged else NEXT["memory_unknown"] if unread else None)


def uses(r1, r2, r3, c, dang, mem):
    """What the verdicts allow (sec. 10.6, P4; todo10.md "run 1の段階2での役割" and its revision, item 5)."""
    r3_ok = r3["verdict"] == PASS
    run1_ok = r3_ok and dang is not None and dang.get("status") == "complete"
    waiting = [k for k, r in (("run 1", r1), ("run 2", r2), ("run 3", r3), ("つながり", c)) if r["verdict"] == NONE]
    stopped = c.get("stop_kind") if c["verdict"] == NONE else None
    gate1 = None if dang is None or dang.get("blind_gate_ok") is None else dang["blind_gate_ok"] is True
    if FAIL in (r3["verdict"], c["verdict"]) or mem["mark"] == MARK or gate1 is False:
        records = False
    elif r3_ok and c["verdict"] == PASS and mem["mark"] == NO_MARK and gate1 is True:
        records = True
    else:  # run 3 or the connection without a verdict (or undetermined), the mark unknown, run 1 not checked yet
        records = PENDING
    if FAIL in (r3["verdict"], c["verdict"]):
        stage2 = "段階2に進まない（原因を切り分けてから、ユーザーが決める）" + (
            f"。まだ判定のない回：{'、'.join(waiting)}" if waiting else "")
    elif r3["verdict"] == UNDETERMINED:
        stage2 = "run 3が判定できない。段階2に進まない（todo10の規則3b）"
    elif stopped:
        stage2 = f"つながりが止まった（{stopped}）。原因を切り分けてから、ユーザーが決める"
    elif waiting:
        stage2 = f"判定待ち（判定なし：{'、'.join(waiting)}）"
    elif r2["verdict"] != PASS:
        stage2 = "段階2の準備は止めない。run 2の原因を切り分け、ユーザーに報告する（run 3とつながりが合格）"
    else:
        stage2 = "段階2の前提を満たす" + ("（run 1は確かめの後「再現せず」と記録する）" if r1["verdict"] == FAIL else "")
    note = []
    if gate1 is False:
        note.append("run 1のblind_checkのgate_okが偽：run 1の学習の中の記録は原因が分かるまで使わない（学習のlossと保存は使える）")
    if mem["mark"] == UNKNOWN:
        note.append(f"メモリとOOMの印が不明（{'、'.join(mem['unread'])}）：run 1の学習の中の記録は判定待ち")
    return dict(
        run1_training_usable=run1_ok,
        run1_saves_usable=run1_ok and r3.get("own_vs_obs") == "pass" and c["verdict"] == PASS,
        in_training_records_usable=records, in_training_records_note="。".join(note) or None, stage2=stage2)


def verdicts(ledger_dir, runs_dir=None):
    recs = KL.valid(ledger_dir)
    dang, rec19, recheck = (KL.latest(ledger_dir, r) for r in ("dang", "rec19", "recheck"))
    r1, r2 = run1(dang, runs_dir), run2(rec19, runs_dir)
    r3 = run3(det_jobs(KL.load_all(ledger_dir)), runs_dir)
    c = connection(recheck, r3.get("job_id"))
    r4 = run4(recs, runs_dir)
    mem = memory_flags(dang, r4, runs_dir)
    return dict(run1=r1, run2=r2, run3=r3, connection=c, run4=r4, memory=mem, uses=uses(r1, r2, r3, c, dang, mem),
                ledgers=dict(dang=None if dang is None else dang["run_id"],
                             rec19=None if rec19 is None else rec19["run_id"],
                             recheck=None if recheck is None else recheck["run_id"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--runs-dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not replaced", file=sys.stderr)
        return 2
    result = verdicts(args.ledger_dir, args.runs_dir)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    for key in ("run1", "run2", "run3", "connection"):
        r = result[key]
        extra = f" diff {r['diff']:+.6f} statistic {r['statistic']:.6f}" if "statistic" in r else ""
        print(f"{key}: {r['verdict']}{extra}" + (f" ({r['why']})" if r.get("why") else ""))
    print(f"memory: {result['memory']['mark']}" + (f" (unread: {', '.join(result['memory']['unread'])})"
                                                   if result["memory"]["unread"] else ""))
    print(f"in-training records: {result['uses']['in_training_records_usable']}")
    print(f"stage 2: {result['uses']['stage2']}")
    return 0 if all(result[k]["verdict"] != NONE for k in ("run1", "run2", "run3", "connection")) else 1


if __name__ == "__main__":
    sys.exit(main())
