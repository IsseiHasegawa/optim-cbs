"""exp07 TODO7 (Figure D; todo/todo7.md "入力", approved 2026-12-27; the part 20a request of 2026-12-29, sec. 2): what
Figure D reads before it measures, and the checks that tie it together. Reads only; writes no file and prints
nothing.

  - The summary and folders: todo6_inputs.choose_folders, the same choice as Figure C's (the last passed todo5
    summary, nothing after it, its two folders accepted by todo5_run.analysis_ok).
  - The files: Figure A's figA_groups.json and figA_lines.json, Figure B's figB_P.json, figB_windows.json,
    figB_points.json and figB_divergence.json, each with its out/manifest.json SHA-256 (todo6_inputs.read_out), and
    todo5_items.check_for_cd(Figure B's out, todo5_figb.FOR_CD_ALL).
  - The points: figB_P.json's line-3 P1 and P2 (and lines 1 and 2 as they are, for part 20b), the copies under out/P/
    checked against Figure B's manifest; for a point that is measured, the checkpoint in <root>/todo4/<run_id>/
    (todo5_items.run_checkpoints, its SHA-256 and figb_estimate.load_ckpt's meta) and the probe (figb_probe.read_record
    and the SHA-256 the copy's estimate names).
  - Whether each point is measured: P1 when its why is null; P2 when P1 is, its why is null and its step is not
    P1's.
  - pre_probe_record: the record before the probe (sv_G's small singular values and D_i / D_0 per matrix).
  - inputs_record: the record of what was read, without values of the items or table D-2 and without the run_id
    outside the paths.

Production's run_id stays under keys starting with "_" and in the paths; no exception's text holds a value or a
run_id (exceptions of the functions called are wrapped with their type and the check only).
"""
import importlib.util
import json
import math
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


C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
FP = _load("figb_probe", "exp07_figb_probe")
I5 = _load("todo5_items", "exp07_todo5_items")
FB = _load("todo5_figb", "exp07_todo5_figb")
IN6 = _load("todo6_inputs", "exp07_todo6_inputs")
StopAndAsk = IN6.StopAndAsk

LINE = 3
BATCH = 262144
MU = 0.95
POLAR = "ns5"
POINT_NAMES = {"P1": "l3_b262144_s2_P1", "P2": "l3_b262144_s2_P2"}
FIGA_FILES = ("figA_groups.json", "figA_lines.json")
FIGB_FILES = ("figB_P.json", "figB_windows.json", "figB_points.json", "figB_divergence.json")
TABLE_LINES = (2, 3)
MATRIX_FIELDS = ("nu1", "a", "b", "rho", "ell_max", "ell_min", "sv_G", "D0", "Di", "X", "Y", "Z", "w_s1", "W_fro")
SMALL_SV = 1e-3  # sec. 2.6: a singular value below 1e-3 of the Frobenius norm


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _need(ok, what):
    if not ok:
        raise StopAndAsk(f"{what} is not there or not of its type")


def _num(x, what):
    try:
        return FB.num(x)
    except ValueError:
        raise StopAndAsk(f"{what} is not a number") from None


def _fnum(x, what):
    return None if x is None else _num(x, what)


# ----------------------------------------------------------------------------- sec. 2.3: the keys

def read_fit(lines_doc, line):
    where = f"lines/[line={line}]/targets/[k=0]/fits/main"
    fit = IN6.lookup1(lines_doc, where, "figA_lines.json")
    _need(isinstance(fit, dict) and all(k in fit for k in ("B_crit", "interval", "marks")), f"figA_lines.json: {where}")
    iv = fit["interval"]
    _need(iv is None or isinstance(iv, (list, dict)), f"figA_lines.json: {where}/interval")
    if isinstance(iv, list):
        iv = [_fnum(x, f"figA_lines.json: {where}/interval") for x in iv]
    return dict(B_crit=_fnum(fit["B_crit"], f"figA_lines.json: {where}/B_crit"), interval=iv, marks=fit["marks"])


def read_windows(windows_doc, line):
    out = {}
    for v in FB.WINDOW_VERSIONS:
        out[v] = IN6.lookup1(windows_doc, f"lines/[line={line}]/main/versions/{v}", "figB_windows.json")
    return out


def check_items(items, where):
    _need(isinstance(items, dict) and all(k in items for k in ("main_A_U", "K_ck", "per_matrix")), where)
    per = items["per_matrix"]
    names = [n for n, _ in FE.expected_muonh()]
    _need(isinstance(per, dict) and sorted(per) == sorted(names), f"{where}/per_matrix (the 48 matrices)")
    for n in names:
        m = per[n]
        _need(isinstance(m, dict) and all(k in m for k in MATRIX_FIELDS), f"{where}/per_matrix/{n}")
        _need(isinstance(m["sv_G"], list), f"{where}/per_matrix/{n}/sv_G")


def read_point(rec, tag, where):
    """One P record of figB_P.json: the copies' sources (they hold the run_id) under _copies only."""
    _need(isinstance(rec, dict), where)
    for k in ("rule", "step", "tokens", "items", "copies", "source_sha256", "why"):
        _need(k in rec, f"{where}/{k}")
    why = rec["why"]
    _need(why is None or isinstance(why, str), f"{where}/why")
    for k in ("step", "tokens"):
        _need(rec[k] is None or _is_int(rec[k]), f"{where}/{k}")
    out = dict(tag=tag, rule=rec["rule"], step=rec["step"], tokens=rec["tokens"], why=why, items=rec["items"],
               source_sha256=rec["source_sha256"], copies=None, _copies=rec["copies"])
    if why is None:
        _need(_is_int(rec["step"]) and _is_int(rec["tokens"]), f"{where}/step and tokens")
        check_items(rec["items"], f"{where}/items")
        cp = rec["copies"]
        _need(isinstance(cp, dict) and all(isinstance(c, dict) and isinstance(c.get("sha256"), str)
                                           for c in cp.values()), f"{where}/copies")
        out["copies"] = {name: c["sha256"] for name, c in sorted(cp.items())}
    return out


def read_P(P_doc):
    lines = P_doc.get("lines") if isinstance(P_doc, dict) else None
    _need(isinstance(lines, list), "figB_P.json: lines")
    out = {}
    for rec in lines:
        _need(isinstance(rec, dict) and _is_int(rec.get("line")), "figB_P.json: lines/*/line")
        line = rec["line"]
        where = f"figB_P.json: lines/[line={line}]"
        _need(isinstance(rec.get("run_id"), str), f"{where}/run_id")
        if line in out:
            raise StopAndAsk(f"{where} is there twice")
        out[line] = dict(line=line, _run_id=rec["run_id"], E=_fnum(rec.get("E"), f"{where}/E"),
                         P1=read_point(rec.get("P1"), "P1", f"{where}/P1"),
                         P2=read_point(rec.get("P2"), "P2", f"{where}/P2"))
    if LINE not in out:
        raise StopAndAsk("figB_P.json: lines/[line=3] is not there")
    return out


# ----------------------------------------------------------------------------- the copies under out/P/

def check_copies(figB, man_b, point, root):
    """The copies figB_P.json names for the point: each file's SHA-256 is the manifest's and figB_P.json's; the
    .json copy is read. Returns (the .json document, the files read)."""
    tag = point["tag"]
    want = {f"P/{FB.PER_LINE_FILE[LINE]}_{tag}.pt", f"P/{FB.PER_LINE_FILE[LINE]}_{tag}.json"}
    if set(point["copies"]) != want:
        raise StopAndAsk(f"figB_P.json: lines/[line=3]/{tag}/copies does not name the .pt and .json copies")
    outputs = man_b.get("outputs") or {}
    files, doc = [], None
    for name in sorted(want):
        f = Path(figB) / "out" / name
        if not f.is_file():
            raise StopAndAsk(f"figB: out/{name} is not there")
        sha = C.sha256_file(f)
        if outputs.get(name) != sha or point["copies"][name] != sha:
            raise StopAndAsk(f"figB: out/{name}'s SHA-256 is not out/manifest.json's or figB_P.json's")
        files.append(dict(path=IN6.rel_path(root, f), sha256=sha))
        if name.endswith(".json"):
            try:
                doc = json.loads(f.read_text())
            except ValueError:
                raise StopAndAsk(f"figB: out/{name} does not parse") from None
    pt = doc.get("point") if isinstance(doc, dict) else None
    _need(isinstance(pt, dict) and all(isinstance(pt.get(k), str) for k in
                                       ("ckpt_sha256", "probe_seqs_sha256", "reserved_file_sha256", "params_sha256")),
          f"figB: out/P/{FB.PER_LINE_FILE[LINE]}_{tag}.json point")
    return doc, files


# ----------------------------------------------------------------------------- sec. 2.4: the checkpoint

def check_checkpoint(root, run_id, point, copy_doc):
    tag = point["tag"]
    pname = POINT_NAMES[tag]
    try:
        ck = I5.run_checkpoints(I5.run_dir(root, run_id))
    except (OSError, KeyError, ValueError, TypeError) as e:
        raise StopAndAsk(f"{pname}: the run's checkpoint records could not be read ({type(e).__name__})") from None
    step, tokens = point["step"], point["tokens"]
    if any(r.get("step") == step for r in ck["excluded"]):
        raise StopAndAsk(f"{pname}: the checkpoint is among run_checkpoints' excluded rows")
    rows = [r for r in ck["included"] if r["step"] == step]
    if len(rows) != 1 or rows[0]["tokens"] != tokens:
        raise StopAndAsk(f"{pname}: run_checkpoints' included rows do not hold the step once with its tokens")
    row = rows[0]
    try:
        sha = C.sha256_file(row["ckpt"])
    except OSError as e:
        raise StopAndAsk(f"{pname}: the checkpoint could not be read ({type(e).__name__})") from None
    if sha != row["sha256"] or sha != copy_doc["point"]["ckpt_sha256"]:
        raise StopAndAsk(f"{pname}: the checkpoint's SHA-256 is not ckpt_index.jsonl's or the copy's ckpt_sha256")
    try:
        meta = FE.load_ckpt(row["ckpt"])["meta"]
    except Exception as e:  # torch.load's exceptions carry the path
        raise StopAndAsk(f"{pname}: figb_estimate.load_ckpt refused the checkpoint ({type(e).__name__})") from None
    checks = (("run_id", meta.get("run_id") == run_id), ("step", meta.get("step") == step),
              ("tokens", meta.get("tokens") == tokens), ("batch_tokens", meta.get("batch_tokens") == BATCH),
              ("mu", meta.get("mu") == MU), ("polar", meta.get("polar") == POLAR))
    for key, ok in checks:
        if not ok:
            raise StopAndAsk(f"{pname}: the checkpoint's meta {key} is not the expected one")
    lr = meta.get("matrix_lr")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise StopAndAsk(f"{pname}: the checkpoint's meta matrix_lr is not a positive finite number")
    return dict(_ckpt=row["ckpt"], path=IN6.rel_path(root, row["ckpt"]), ckpt_sha256=sha,
                params_sha256=copy_doc["point"]["params_sha256"], _matrix_lr=float(lr))


# ----------------------------------------------------------------------------- sec. 2.5: the probe

def check_probe(probe_seqs, reserved_dir, reserved_json, copy_docs):
    try:
        FP.read_record(probe_seqs, reserved_dir, reserved_json)
        _, name, file_sha = FP.checked_file(reserved_dir, reserved_json)
        probe_sha = C.sha256_file(probe_seqs)
    except Exception as e:  # ProbeError's texts carry paths
        raise StopAndAsk(f"the probe record or the reserved file was refused ({type(e).__name__})") from None
    for tag, doc in copy_docs.items():
        pt = doc["point"]
        if probe_sha != pt["probe_seqs_sha256"]:
            raise StopAndAsk(f"{POINT_NAMES[tag]}: probe_seqs.json's SHA-256 is not the copy's probe_seqs_sha256")
        if file_sha != pt["reserved_file_sha256"]:
            raise StopAndAsk(f"{POINT_NAMES[tag]}: the reserved file's SHA-256 is not the copy's reserved_file_sha256")
    return dict(probe_seqs_sha256=probe_sha, reserved_file=name, reserved_file_sha256=file_sha)


def measure_of(p1, p2):
    """sec. 2.5: whether P1 and P2 are measured, with the reason when not."""
    m1 = dict(ok=p1["why"] is None, why=None if p1["why"] is None else f"input: P1's why ({p1['why']})")
    if not m1["ok"]:
        m2 = dict(ok=False, why="input: P1 is not measured")
    elif p2["why"] is not None:
        m2 = dict(ok=False, why=f"input: P2's why ({p2['why']})")
    elif p2["step"] == p1["step"]:
        m2 = dict(ok=False, why="input: P2's step is P1's")
    else:
        m2 = dict(ok=True, why=None)
    return {"P1": m1, "P2": m2}


# ----------------------------------------------------------------------------- sec. 2.2 to 2.5 together

def read_inputs(root, probe_seqs, reserved_dir, reserved_json):
    """Everything Figure D reads before it measures (module docstring). Keys starting with "_" stay in memory."""
    root = Path(root)
    ch = IN6.choose_folders(root)
    docs_a, man_a, in_a = IN6.read_out(root, ch["figA"], FIGA_FILES, "figA")
    docs_b, man_b, in_b = IN6.read_out(root, ch["figB"], FIGB_FILES, "figB")
    try:
        I5.check_for_cd(Path(ch["figB"]) / "out", FB.FOR_CD_ALL)
    except (KeyError, OSError, ValueError) as e:
        raise StopAndAsk(f"figB: todo5_items.check_for_cd(FOR_CD_ALL) failed ({type(e).__name__})") from None
    group = IN6.lookup1(docs_a["figA_groups.json"], f"groups/[line={LINE},batch={BATCH}]/main", "figA_groups.json")
    _need(isinstance(group, dict) and "E2" in group and "E2_reason" in group,
          f"figA_groups.json: groups/[line=3,batch={BATCH}]/main/E2 and E2_reason")
    _need(group["E2_reason"] is None or isinstance(group["E2_reason"], str),
          f"figA_groups.json: groups/[line=3,batch={BATCH}]/main/E2_reason")
    fits = {line: read_fit(docs_a["figA_lines.json"], line) for line in TABLE_LINES}
    windows = {line: read_windows(docs_b["figB_windows.json"], line) for line in TABLE_LINES}
    P = read_P(docs_b["figB_P.json"])
    l3 = P[LINE]
    p1, p2 = l3["P1"], l3["P2"]
    files = list(in_a) + list(in_b)
    copy_docs = {}
    for p in (p1, p2):
        if p["why"] is None:
            doc, cfiles = check_copies(ch["figB"], man_b, p, root)
            copy_docs[p["tag"]] = doc
            files += cfiles
    measure = measure_of(p1, p2)
    points = {}
    for p in (p1, p2):
        tag = p["tag"]
        rec = dict(name=POINT_NAMES[tag], step=p["step"], tokens=p["tokens"], measure=measure[tag], checkpoint=None)
        if measure[tag]["ok"]:
            rec["checkpoint"] = check_checkpoint(root, l3["_run_id"], p, copy_docs[tag])
            files.append(dict(path=rec["checkpoint"]["path"], sha256=rec["checkpoint"]["ckpt_sha256"]))
        points[tag] = rec
    probe = None
    if measure["P1"]["ok"]:
        probe = check_probe(probe_seqs, reserved_dir, reserved_json,
                            {t: copy_docs[t] for t in ("P1", "P2") if measure[t]["ok"]})
    pre = pre_probe_record(p1["items"]) if measure["P1"]["ok"] else None
    return dict(summary_name=ch["summary_name"], summary_sha256=ch["summary_sha256"], figA_name=ch["figA_name"],
                figB_name=ch["figB_name"], files=files,
                manifests=dict(figA=dict(tool=man_a.get("tool"), FOR_CD=man_a.get("FOR_CD")),
                               figB=dict(tool=man_b.get("tool"), FOR_CD=man_b.get("FOR_CD"))),
                E2=_fnum(group["E2"], "figA_groups.json: E2"), E2_reason=group["E2_reason"], fits=fits,
                windows=windows, P=P, points=points, probe=probe, measure=measure, pre_probe=pre,
                _run_id=l3["_run_id"])


# ----------------------------------------------------------------------------- sec. 2.6: before the probe

def pre_probe_record(items):
    """Per matrix (expected_muonh's order): the number and fraction of sv_G / ||sv_G|| below 1e-3 (null with a reason
    when the norm is not positive) and D_i / D_0 (null when D_0 <= 0); the total sum D_i / sum D_0."""
    check_items(items, "items")
    per = items["per_matrix"]
    rows, sum_di, sum_d0 = [], 0.0, 0.0
    for name, _ in FE.expected_muonh():
        m = per[name]
        sv = [_num(x, f"items/per_matrix/{name}/sv_G") for x in m["sv_G"]]
        d0 = _num(m["D0"], f"items/per_matrix/{name}/D0")
        di = _num(m["Di"], f"items/per_matrix/{name}/Di")
        sum_d0 += d0
        sum_di += di
        fro = math.sqrt(sum(s * s for s in sv))
        row = dict(name=name, n_sv=len(sv))
        if not (fro > 0) or not math.isfinite(fro) or not sv:
            row.update(n_small=None, frac_small=None, small_reason="the Frobenius norm of sv_G is not positive")
        else:
            n_small = sum(1 for s in sv if s / fro < SMALL_SV)
            row.update(n_small=n_small, frac_small=n_small / len(sv), small_reason=None)
        if d0 > 0:
            row.update(Di_over_D0=di / d0, ratio_reason=None)
        else:
            row.update(Di_over_D0=None, ratio_reason="D0 is not positive")
        rows.append(row)
    total = dict(Di_over_D0=sum_di / sum_d0, reason=None) if sum_d0 > 0 else \
        dict(Di_over_D0=None, reason="the sum of D0 is not positive")
    return dict(matrices=rows, total=total, threshold=SMALL_SV)


# ----------------------------------------------------------------------------- sec. 2.7: the record

def _no_private(x):
    if isinstance(x, dict):
        return {k: _no_private(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [_no_private(v) for v in x]
    return x


def inputs_record(inputs):
    """The record of what was read (part 21b writes it to todo7/inputs/<UTC>/inputs.json): the summary, the folders,
    the files read (path from <root> and SHA-256), the manifests' tool and FOR_CD, the checkpoints' SHA-256, the probe,
    the reasons of sec. 2.5 and the record before the probe. No item or table D-2 value; the run_id only in paths."""
    points = {}
    for tag, p in inputs["points"].items():
        ck = p["checkpoint"]
        points[tag] = dict(name=p["name"], step=p["step"], tokens=p["tokens"], measure=p["measure"],
                           checkpoint=None if ck is None else dict(path=ck["path"], ckpt_sha256=ck["ckpt_sha256"],
                                                                    params_sha256=ck["params_sha256"]))
    rec = dict(summary=dict(name=inputs["summary_name"], sha256=inputs["summary_sha256"]),
               folders=dict(figA=inputs["figA_name"], figB=inputs["figB_name"]),
               files=[dict(path=f["path"], sha256=f["sha256"]) for f in inputs["files"]],
               manifests=inputs["manifests"], E2_reason=inputs["E2_reason"], points=points, probe=inputs["probe"],
               measure=inputs["measure"], pre_probe=inputs["pre_probe"])
    return _no_private(rec)
