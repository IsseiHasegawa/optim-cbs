"""P4-b and P4-d (exploratory, record only; method in METHOD.md, fixed 2026-10-22 18:47 EDT before any value).

Usage: python3 -I p4bd.py <repo copy> <out.json>
The repo copy holds logs/exp01_P3_r2/ckpt/<run>/eval_curve.jsonl, logs/exp01_P4/{jeval_49531803,reeval4096_49535830}.jsonl
and experiments/exp01_pilot/results/p4_verdict.json. reach, segment and outcome are written again from p4_check.py
(lines 425-436, 597-631) and must reproduce the committed all-bf16 16 -> 256 and 256 -> 1024 values first.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

METHODS = ("adamw", "soap", "muon", "klsoap")
JOBS = dict(adamw="49499450", soap="49499451", muon="49499452", klsoap="49499453")
CENTRE = {("adamw", 16): "1e-3", ("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 16): "1e-3",
          ("soap", 256): "3e-3", ("soap", 4096): "3e-3", ("muon", 16): "0.006", ("muon", 256): "0.02",
          ("muon", 4096): "0.06", ("klsoap", 16): "1e-3", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
HZ = {16: (40_846, 4_085, 2_043), 256: (2_553, 255, 128), 4096: (160, 16, 8)}  # S, K, N (p4_check HORIZON_README)
TARGETS_P = ("0.15", "0.25", "0.5")
E_LIN, E_SAT = 0.8, 0.2


def rid(m, b):
    return f"exp01-pilot-P3-r1_{m}_B{b}_ot1_s101_j{JOBS[m]}_lr{CENTRE[(m, b)]}_c"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# --- p4_check.py lines 425-436, written again
def reach(points, target, end=None):
    above = None
    for step, loss in points:
        if end is not None and step > end:
            break
        if loss <= target:
            return dict(reached=True, step=step, above=above, first_point=above is None)
        above = step
    return dict(reached=False, step=None, above=above, first_point=False, censored_at=above)


# --- p4_check.py lines 597-618 (without bcrit_thresholds), written again
def segment(b1, r1, b2, r2, sigma):
    ln = math.log(b2 / b1)
    out = dict(B1=b1, B2=b2, e_min=None, e_max=None, delta_e=None, low=None, high=None)
    notes = [f"B = {b} {why}" for b, r in ((b1, r1), (b2, r2))
             for why in (["not reached (censored)"] if not r["reached"] else
                         ["reached at the first point evaluation"] if r["first_point"] else [])]
    if notes:
        out.update(undetermined=True, note="; ".join(notes))
        return out
    out.update(undetermined=False, e_min=math.log(r1["above"] / r2["step"]) / ln,
               e_max=math.log(r1["step"] / r2["above"]) / ln)
    out.update(e_below_0=out["e_min"] < 0, e_above_1=out["e_max"] > 1)
    if sigma is None:
        out.update(undetermined=True, note="sigma_m missing")
        return out
    out["delta_e"] = 2 * math.log(1 + sigma) / ln
    out.update(low=out["e_min"] - out["delta_e"], high=out["e_max"] + out["delta_e"])
    return out


# --- p4_check.py lines 620-631, written again
def outcome(segments):
    lows = [s["low"] if s["low"] is not None else -math.inf for s in segments]
    highs = [s["high"] if s["high"] is not None else math.inf for s in segments]
    if all(x >= E_LIN for x in lows):
        return "all linear-scaling"
    if all(x <= E_SAT for x in highs):
        return "all saturation"
    if all(x >= E_LIN for x in highs) or all(x <= E_SAT for x in lows):
        return "undetermined"
    return "passes"


def side(seg):
    if seg["low"] is None:
        return "not determined"
    if seg["low"] >= E_LIN:
        return "linear-scaling side"
    if seg["high"] <= E_SAT:
        return "saturation side"
    return "neither"


def curve(repo, m, b):
    """P3 point evaluations [(step, loss)] in order; 200 points at B = 16 and 256, 160 at 4096 (README "P4: setup",
    "Inputs from P3")."""
    path = repo / "logs" / "exp01_P3_r2" / "ckpt" / rid(m, b) / "eval_curve.jsonl"
    pts = [(e["step"], e["val/loss"]) for e in jsonl(path) if e.get("kind") == "point"]
    n = 160 if b == 4096 else 200
    if len(pts) != n or any(not math.isfinite(v) for _, v in pts) or [s for s, _ in pts] != sorted(s for s, _ in pts):
        raise SystemExit(f"{path}: not {n} finite ordered points")
    return pts, f"logs/exp01_P3_r2/ckpt/{rid(m, b)}/eval_curve.jsonl"


def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return a == b


def main():
    repo, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    verdict_path = repo / "experiments" / "exp01_pilot" / "results" / "p4_verdict.json"
    v = json.loads(verdict_path.read_text())
    st = v["stage1"]["steps_2_3"]
    sigma = st["sigma_m"]
    knee_committed = v["values"]["knee"]
    rec_sha = {**{f"p3:{k}": x for k, x in v["inputs"]["p3_sha256"].items()},
               **{f"p4:{k}": x for k, x in v["inputs"]["sha256"].items()}}
    report = dict(script="p4bd.py", method="METHOD.md (fixed 2026-10-22 18:47 EDT)",
                  p4_verdict_sha256=sha(verdict_path), inputs={}, checks={})

    def checked(rel, key):
        h = sha(repo / rel)
        report["inputs"][rel] = dict(sha256=h, recorded=rec_sha.get(key), equal=rec_sha.get(key) == h)
        return h

    # J-eval rows (compile off) and re-evaluation rows
    jrel, rrel = "logs/exp01_P4/jeval_49531803.jsonl", "logs/exp01_P4/reeval4096_49535830.jsonl"
    checked(jrel, "p4:jeval_49531803.jsonl")
    checked(rrel, "p4:reeval4096_49535830.jsonl")
    jrows = {}
    for r in jsonl(repo / jrel):
        key = (r["run_id"], r["step"], r["size"], r["precision"], bool(r["compile"]))
        if key in jrows:
            raise SystemExit(f"repeated J-eval row {key}")
        jrows[key] = r["loss"]
    rrows = {}
    for r in jsonl(repo / rrel):
        key = (r["run_id"], r["step"], r["size"], r["precision"], bool(r["compile"]))
        if key in rrows:
            raise SystemExit(f"repeated re-evaluation row {key}")
        rrows[key] = r["loss"]

    # ---- check of the re-implementation: the committed all-bf16 values
    mism = []
    for m in METHODS:
        src = {}
        for b in (16, 256):
            n = HZ[b][2]
            src[b] = [(k * n, jrows[(rid(m, b), k * n, "all", "bf16", False)]) for k in range(1, 11)]
        for p in TARGETS_P:
            t = st["targets"]["all bf16"][p]
            com = knee_committed[m][p]
            for b in (16, 256):
                mine, theirs = reach(src[b], t), com["reaches"][str(b)]
                for f in ("reached", "step", "above", "first_point"):
                    if not close(mine[f], theirs[f]):
                        mism.append((m, p, b, f, mine[f], theirs[f]))
            seg = segment(16, reach(src[16], t), 256, reach(src[256], t), sigma[m])
            cs = com["segments"][0]
            for f in ("e_min", "e_max", "delta_e", "low", "high", "undetermined"):
                if not close(seg[f], cs[f]):
                    mism.append((m, p, "16-256", f, seg[f], cs[f]))
            if len(com["segments"]) > 1:  # 256 -> U from the committed reaches
                s2 = com["segments"][1]
                seg2 = segment(256, s2["reach1"], s2["B2"], s2["reach2"], sigma[m])
                for f in ("e_min", "e_max", "delta_e", "low", "high"):
                    if not close(seg2[f], s2[f]):
                        mism.append((m, p, "256-U", f, seg2[f], s2[f]))
                if outcome([cs, s2]) != com["outcome"]:
                    mism.append((m, p, "outcome", outcome([cs, s2]), com["outcome"]))
    report["checks"]["reimplementation_reproduces_committed"] = dict(passes=not mism, mismatches=mism)
    if mism:
        out_path.write_text(json.dumps(report, indent=1))
        raise SystemExit(f"STOP: re-implementation differs from p4_verdict.json: {mism[:5]}")

    # ---- P4-d
    p4d = {}
    for m in METHODS:
        pts, hz_ok = {}, True
        for b in (16, 256):
            pts[b], rel = curve(repo, m, b)
            checked(rel, f"p3:{rel.split('logs/exp01_P3_r2/')[1]}")
        p4d[m] = {}
        for p in TARGETS_P:
            t = st["targets"]["256 bf16"][p]
            r16, r256 = reach(pts[16], t), reach(pts[256], t)
            seg = segment(16, r16, 256, r256, sigma[m])
            com = knee_committed[m][p]
            entry = dict(target_256bf16=t, sigma_m=sigma[m],
                         reach_P3_curve={"16": r16, "256": r256},
                         bracket_width={"16": (r16["step"] - r16["above"]) if r16["reached"] and r16["above"] else None,
                                        "256": (r256["step"] - r256["above"]) if r256["reached"] and r256["above"] else None},
                         reach_jeval_all_bf16={b: {k: com["reaches"][b][k] for k in ("step", "above", "first_point")}
                                               for b in ("16", "256")},
                         segment_16_256=seg, side=side(seg))
            if len(com["segments"]) > 1:
                s2 = com["segments"][1]
                entry["mixed_settings_record"] = dict(
                    note="16 -> 256 from the P3 curves (256 bf16) with the committed 256 -> 1024 interval (all bf16); "
                         "option (c) of P-1, not chosen in P4; not a P4 result",
                    seg_256_U=dict(B2=s2["B2"], low=s2["low"], high=s2["high"]),
                    outcome=outcome([seg, s2]), committed_outcome=com["outcome"])
            p4d[m][p] = entry
    report["p4d"] = p4d

    # ---- P4-b
    p4b, basis = {}, []
    for m in METHODS:
        pts, rel = curve(repo, m, 4096)
        checked(rel, f"p3:{rel.split('logs/exp01_P3_r2/')[1]}")
        rows = []
        for k in range(1, 19):
            u = 8 * k
            same = [loss for s, loss in pts if s == u]
            if not same:
                raise SystemExit(f"{m}: no P3 point at update {u}")
            a = rrows[(rid(m, 4096), u, "all", "bf16", True)]
            rows.append(dict(update=u, loss_all_bf16=a, loss_256_bf16=same, points_at_update=len(same),
                             points_equal=len(set(same)) == 1, d=same[0] - a))
            basis.append(dict(source="B4096 re-evaluation", method=m, loss=a, d=same[0] - a))
        ds = [r["d"] for r in rows]
        p4b[m] = dict(run=rid(m, 4096), rows=rows, d_min=min(ds), d_max=max(ds), d_mean=sum(ds) / len(ds),
                      loss_range=[min(r["loss_all_bf16"] for r in rows), max(r["loss_all_bf16"] for r in rows)])
    jd = []
    for m in METHODS:
        for b in (16, 256):
            n = HZ[b][2]
            for k in range(1, 11):
                a = jrows[(rid(m, b), k * n, "all", "bf16", False)]
                s = jrows[(rid(m, b), k * n, "256", "bf16", False)]
                jd.append(dict(source="J-eval", method=m, B=b, ckpt=k, loss=a, d=s - a))
                basis.append(dict(source="J-eval", method=m, loss=a, d=s - a))
    bins = {}
    for x in basis:
        lo = math.floor(x["loss"] / 0.5) * 0.5
        bins.setdefault((x["source"], lo), []).append(x["d"])
    report["p4b"] = dict(
        definition="d = loss(256 bf16) - loss(all bf16); all bf16 is the reference here (Claude's choice)",
        b4096=p4b, jeval=jd,
        bins=[dict(source=s, loss_from=lo, loss_to=lo + 0.5, n=len(d), d_min=min(d), d_max=max(d),
                   d_mean=sum(d) / len(d)) for (s, lo), d in sorted(bins.items(), key=lambda z: (z[0][1], z[0][0]))],
        compile_note="re-evaluation compile on, P3 points and J-eval compile off (stage 1: on minus off <= 3.6e-5 bf16)")
    report["checks"]["input_sha256_all_equal_recorded"] = all(x["equal"] for x in report["inputs"].values())
    out_path.write_text(json.dumps(report, indent=1))
    print("reproduction:", report["checks"]["reimplementation_reproduces_committed"]["passes"],
          "inputs equal:", report["checks"]["input_sha256_all_equal_recorded"], "n inputs:", len(report["inputs"]))


if __name__ == "__main__":
    main()
