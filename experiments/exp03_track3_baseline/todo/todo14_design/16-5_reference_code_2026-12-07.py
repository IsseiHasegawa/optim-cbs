# Reference code for spec 16-5 (chat Claude, 2026-12-07), version 3 (draft 1.2: R1-S6, R1-S7, R1-S8).
# Globals used: LEVELS, MAIN=[211,307,419], ADDED=[503,607,701], SHIFT=[809,907,1009], T, SA (S_A by level and seed; run_scn swaps in a
# world's S_A_override), LA (L_A by level and seed), SIG_C=0.0013, K308=3.08, FACT (flag factors), NAME, COMPS, AMP, TOKP, DELTA, BIGB, SEEDS.
# The worlds S-A..S-G and every result are in 16-5_reference_values_2026-12-07.json.
# COMPS = [(1, 'A − 1/4×', 'adapt', 'q', (211, 307, 419)), (2, 'A − 1×', 'adapt', 'x1', (211, 307, 419)), (3, 'A − 「大」', 'adapt', 'big', (211, 307, 419)), (4, 'A − b̄', 'adapt', 'bbar', (211, 307, 419, 503, 607, 701)), (5, 'A − 単純な増加', 'adapt', 'ramp', (211, 307, 419)), (6, '単純な増加 − b̄', 'ramp', 'bbar', (211, 307, 419)), (7, '再生 − b̄', 'replay', 'bbar', (211, 307, 419, 503, 607, 701)), (8, 'A − 再生', 'adapt', 'replay', (211, 307, 419, 503, 607, 701)), (9, 'ずらし A − b̄', 'adapt', 'bbar', (809, 907, 1009)), (10, 'ずらし 再生 − b̄', 'replay', 'bbar', (809, 907, 1009)), (11, 'ずらし A − 再生', 'adapt', 'replay', (809, 907, 1009))]
# NAME = {'adapt': 'A', 'q': 'Constant 1/4×', 'x1': 'Constant 1×', 'big': 'Constant「大」', 'bbar': 'Constant b̄', 'ramp': '単純な増加', 'replay': '再生'}
# LA = {'0929': {211: 3.279, 307: 3.2805, 419: 3.2772, 503: 3.2798, 607: 3.2781, 701: 3.281, 809: 3.2795, 907: 3.2788, 1009: 3.2801}, '0975': {211: 3.283, 307: 3.2815, 419: 3.2842, 503: 3.2821, 607: 3.2836, 701: 3.2819, 809: 3.2828, 907: 3.2833, 1009: 3.2825}}
# FACT = {2: 2.575829303548901, 3: 2.145966026289347, 4: 1.9446393607508456, 5: 1.8218605967518222, 6: 1.7370246094623407}

def judge(sc):
    """Reference judgement, version 3 (spec 16-5 draft 1.2: D5 with R1-S6, R1-S7, R1-S8)."""
    L, st = sc["L"], sc["st"]
    if sc["sigma_a"] is not None:
        sA, src = sc["sigma_a"], "sigma_a"
    elif sc["partial"] is not None:
        sA, src = max(0.0013, sc["partial"]), "partial"
    else:
        sA, src = 0.0013, "none"
    sig = lambda c: sA if c == "adapt" else SIG_C
    FIXED = dict(q="less", big="more")          # R1-S7: C reads fewer (q) or more (big) tokens than A
    out = dict(sigma_A=sA, sigma_source=src, levels={}, comps={}, level_summ={}, order={}, answer=[])
    for lv in LEVELS:
        M = [s for s in MAIN + ADDED if st.get(("adapt", lv, s)) == "complete"]
        f3 = [s for s in MAIN if st.get(("adapt", lv, s)) == "complete"]
        bb = {s: T[lv] / SA[lv][s] for s in MAIN + ADDED + SHIFT}
        mean3 = fsum(bb[s] for s in f3) / len(f3) if f3 else None
        M2, Bbig = big_batch(lv, st)
        out["levels"][lv] = dict(L_A=fsum(L[("adapt", lv, s)] for s in M) / len(M) if M else None,
                                 L_A_first3=fsum(L[("adapt", lv, s)] for s in f3) / len(f3) if f3 else None,
                                 S_bar=fsum(SA[lv][s] for s in M) / len(M) if M else None, n_M=len(M),
                                 mean_bbar_first3=mean3, M2=M2, big_batch=Bbig,
                                 x1_side=None if mean3 is None or mean3 == 524288 else ("more" if 524288 > mean3 else "less"))
        x = out["levels"][lv]
        x["L_A_minus_3.28"] = None if x["L_A"] is None else x["L_A"] - 3.28
        BC = dict(q=131072, x1=524288, big=Bbig)
        for no, label, X, Y, seeds in COMPS:
            pairs, kdiv = [], {}
            for s in seeds:
                sx, sy = st.get((X, lv, s)), st.get((Y, lv, s))
                if X == "adapt" and sx == "diverged":
                    continue                      # partners not run: a missing pair
                div = [c for c, sc_ in ((X, sx), (Y, sy)) if sc_ == "diverged" and c != "adapt"]
                if div:
                    for c in div: kdiv[c] = kdiv.get(c, 0) + 1
                    continue
                if sx == "complete" and sy == "complete":
                    pairs.append((s, L[(Y, lv, s)] - L[(X, lv, s)]))
            n = len(pairs)
            ds = [v for _, v in pairs]
            var_unit = sig(X) * sig(X) + sig(Y) * sig(Y)
            rec = dict(no=no, label=label, n=n, seeds=[s for s, _ in pairs], d=ds)
            if n >= 2:
                m = fsum(ds) / n
                rec["dbar"] = m
                rec["thr"] = K308 * sqrt(var_unit / n)
                sd = sqrt(fsum((v - m) ** 2 for v in ds) / (n - 1))
                rec["sd"] = sd
                rec["flag"] = sd > FACT[n] * sqrt(var_unit)
                rec["var"] = var_unit / n
            def three(r):
                if r["dbar"] >= r["thr"]: return f"{NAME[X]}のlossは{NAME[Y]}より低い"
                if r["dbar"] <= -r["thr"]: return f"{NAME[X]}のlossは{NAME[Y]}より高い"
                return "区別できない"
            if kdiv:
                rec["word"] = "、".join(f"{NAME[c]}が発散（{kdiv[c]}組）" for c in (X, Y) if c in kdiv)
                rec["kind"] = "diverged"
                if n >= 2: rec["descriptive_word"] = three(rec)
            elif n < 2:
                rec["word"] = "runの欠けで判定できない"; rec["kind"] = "missing"
            else:
                rec["word"] = three(rec); rec["kind"] = "word"
            if Y in ("q", "x1", "big"):
                B = BC[Y]
                side = FIXED.get(Y, x["x1_side"]) if B is not None else None
                rec["side"] = side
                if Y in FIXED and mean3 is not None and B is not None:
                    on_side = (B < mean3) if Y == "q" else (B > mean3)
                    rec["side_note"] = None if on_side else ("平均がB_Cと等しい" if mean3 == B else "平均が事前登録の側と反対")
                if side is None or n == 0:
                    rec["opposite"] = None
                else:
                    rec["opposite"] = sum(1 for s in rec["seeds"] if (bb[s] < B if side == "less" else bb[s] > B))
                if Y == "x1" and side is None and B is not None and mean3 is not None:
                    rec["side_note"] = "側が決まらない"
            if X == "adapt" and rec["kind"] == "word":
                w = rec["word"]
                step = "Aが勝つ" if w.endswith("より低い") else "Aが負ける" if w.endswith("より高い") else "区別できない"
                rec["step"] = step
                if Y in ("q", "x1", "big"):
                    side = rec["side"]
                    if side == "more":
                        rec["token"] = "Aが勝つ" if step == "Aが勝つ" else "判定できない"
                    elif side == "less":
                        rec["token"] = "Aが負ける" if step == "Aが負ける" else "判定できない"
                    else:
                        rec["token"] = "判定できない"
                else:
                    rec["token"] = step
            out["comps"][(no, lv)] = rec
    for no, label, X, Y, seeds in COMPS:
        a, b = out["comps"][(no, "0929")], out["comps"][(no, "0975")]
        if a["kind"] != "word" or b["kind"] != "word":
            out["level_summ"][no] = dict(word="（検定なし）", both=[a["word"], b["word"]])
        elif a["word"] == b["word"]:
            out["level_summ"][no] = dict(word=a["word"])
        else:
            thr = K308 * sqrt(a["var"] + b["var"]); diff = abs(a["dbar"] - b["dbar"])
            out["level_summ"][no] = dict(word="水準で効果が違った" if diff > thr else "違いは検出されなかった", diff=diff, thr=thr, both=[a["word"], b["word"]])
    for main, shift in ((4, 9), (7, 10), (8, 11)):
        for lv in LEVELS:
            a, b = out["comps"][(main, lv)], out["comps"][(shift, lv)]
            if a["kind"] != "word" or b["kind"] != "word":
                out["order"][(main, lv)] = dict(word="（検定なし）")
            else:
                thr = K308 * sqrt(a["var"] + b["var"]); diff = abs(a["dbar"] - b["dbar"])
                out["order"][(main, lv)] = dict(word="データの順で効果が違った" if diff > thr else "違いは検出されなかった", diff=diff, thr=thr)
    ans = []
    for lv in LEVELS:                                     # R1-S6: the main data order first
        for s in MAIN + ADDED:
            if st.get(("adapt", lv, s)) == "diverged":
                ans.append(f"Aがseed {s}（水準{lv}）で発散した")
    for lv in LEVELS:                                     # then the shifted data order
        for s in SHIFT:
            if st.get(("adapt", lv, s)) == "diverged":
                ans.append(f"Aがseed {s}（水準{lv}、別のデータの順）で発散した")
    two = []
    for lv in LEVELS:
        if out["comps"][(4, lv)]["kind"] == "missing":
            two.append(f"Constant b̄との比べは、runの欠けで判定できなかった（水準{lv}）")
    for lv in LEVELS:
        r = out["comps"][(4, lv)]
        if r["kind"] == "diverged" and "Constant b̄" in r["word"]:
            k = sum(1 for s in MAIN + ADDED if st.get(("bbar", lv, s)) == "diverged")
            two.append(f"Constant b̄は{k}組で発散し、この比べは判定しなかった（残りの組の判定は表に記述として並べる）（水準{lv}）")
    if two:
        ans += two
    elif all(out["comps"][(4, lv)].get("step") == "Aが勝つ" for lv in LEVELS):
        ans.append("Aは、同じtoken数で、より少ないstepでL_Aに届いた")
    else:
        ans.append("この比べでは、Aがstepを減らしたことは検出されなかった")
    out["answer"] = ans
    return out


def big_batch(level, status):
    S = [SA[level][s] for s in MAIN if status.get(("adapt", level, s)) == "complete"]
    M2 = max(S) if S else None
    return M2, (None if M2 is None or M2 > 9025 else 2_097_152 if M2 <= 4450 else 1_048_576)


def scenario_SA():
    d = {"0929": dict(q=[0.010, 0.012, 0.011], x1=[0.001, -0.002, 0.0005], big=[-0.020, -0.018, -0.022],
                      bbar=[0.004, 0.003, 0.0035, 0.0045, 0.002, 0.003], ramp=[0.0005, 0.001, -0.0005],
                      replay=[0.001, 0.0005, 0.0015, 0.002, 0.0, 0.001],
                      bbar_s=[0.0001, -0.0002, 0.0003], replay_s=[0.0031, 0.0038, 0.0038]),
         "0975": dict(q=[0.002, 0.001, 0.0015], x1=[-0.005, -0.006, -0.0055], big=[-0.004, -0.0035, -0.0045],
                      bbar=[0.003, 0.004, 0.0028, 0.0035, 0.0031, 0.0033], ramp=[0.008, -0.008, 0.0],
                      replay=[0.0025, 0.003, 0.0028, 0.0026, 0.0027, 0.0026],
                      bbar_s=[0.0002, 0.0001, -0.0001], replay_s=[0.0, 0.0003, -0.0002])}
    L, st = {}, {}
    for lv in LEVELS:
        for s in MAIN + ADDED + SHIFT:
            L[("adapt", lv, s)] = LA[lv][s]; st[("adapt", lv, s)] = "complete"
        for c in ("q", "x1", "big", "ramp"):
            for s, v in zip(MAIN, d[lv][c]):
                L[(c, lv, s)] = LA[lv][s] + v; st[(c, lv, s)] = "complete"
        for c in ("bbar", "replay"):
            for s, v in zip(MAIN + ADDED, d[lv][c]):
                L[(c, lv, s)] = LA[lv][s] + v; st[(c, lv, s)] = "complete"
            for s, v in zip(SHIFT, d[lv][c + "_s"]):
                L[(c, lv, s)] = LA[lv][s] + v; st[(c, lv, s)] = "complete"
    return dict(L=L, st=st, sigma_a=0.0016, partial=None)


def run_scn(name):
    sc_ = SCN[name]
    SA.clear(); SA.update(copy.deepcopy(sc_.get("S_A", SA_COMMON)))
    try: return judge(sc_)
    finally: SA.clear(); SA.update(copy.deepcopy(SA_COMMON))


def run_curve(c, lv, s):
    S = SA[lv][s] + (DELTA[s] if c == "ramp" else 0)
    steps = sorted({0, S} | {125 * j for j in range(1, S // 125 + 1) if 125 * j < S})
    fin = sc["L"][(c, lv, s)]
    out = []
    for k in steps:
        u = k / S
        tok = k * CONSTB(c, lv) if c in ("q", "x1", "big") else math.floor(T[lv] * u ** TOKP[c] + 0.5)
        loss = fin + AMP[c] * (7.5 * (1 - u) ** 3 + 0.6 * (1 - u) ** 1.5)
        out.append((k, tok, loss))
    return S, out


def ranges2(conds):
    curves = {(c, lv, s): run_curve(c, lv, s) for c in conds for lv in LEVELS for s in SEEDS[c]}
    yt = {}
    for lv in LEVELS:
        for c in conds:
            vals = []
            for s in SEEDS[c]:
                S, pts = curves[(c, lv, s)]
                x = np.array([(k / S) * Sbar[lv] for k, _, _ in pts]); y = np.array([l for _, _, l in pts])
                assert x[-1] == Sbar[lv]
                vals.append(float(np.interp(0.1 * Sbar[lv], x, y)))
            yt[(c, lv)] = fsum(vals) / len(vals)
    ytop = max(yt.values())
    ybot = min(l for (S, pts) in curves.values() for _, _, l in pts) - 0.02
    out = {}
    for lv in LEVELS:
        firsts, ends = [], []
        for c in conds:
            xs, ys = [], []
            for s in SEEDS[c]:
                S, pts = curves[(c, lv, s)]
                if c in ("q", "x1", "big"):
                    xt = np.array([((k / S) * Sbar[lv]) * CONSTB(c, lv) for k, _, _ in pts])
                else:
                    xt = np.array([float(t) for _, t, _ in pts])
                xs.append(xt); ys.append(np.array([l for _, _, l in pts]))
            end = float(T[lv]) if c not in ("q", "x1", "big") else Sbar[lv] * CONSTB(c, lv)
            assert all(x[-1] == end for x in xs), (c, lv)
            start = max(float(x[x > 0][0]) for x in xs)
            grid = np.geomspace(start, end, 2001)
            mean = np.mean([np.interp(grid, x, y) for x, y in zip(xs, ys)], axis=0)
            below = np.nonzero(mean < ytop)[0]
            fb = float(grid[below[0]]) if below.size else None
            out[(lv, c)] = (start, end, fb, float(mean[-1]))
            firsts.append(fb); ends.append(end)
        out[(lv, "range")] = (min(firsts) * 0.8, max(ends) * 1.25)
    return ytop, ybot, yt, out


thr = lambda sx, sy, n: 3.08 * math.sqrt((sx * sx + sy * sy) / n)


var = lambda sx, sy, n: (sx * sx + sy * sy) / n


dbar = lambda d: fsum(d) / len(d)


sd = lambda d: math.sqrt(fsum((x - dbar(d)) ** 2 for x in d) / (len(d) - 1))


def word(d, sx, sy):
    t = thr(sx, sy, len(d)); m = dbar(d)
    return "低い" if m >= t else ("高い" if m <= -t else "区別できない")


def hit_mean(target, n):
    u = math.ulp(target)
    for j in range(-8, 9):
        d = [target] * (n - 1) + [target + j * u]
        if dbar(d) == target: return d
    raise RuntimeError("no construction")


up = lambda x: math.nextafter(x, math.inf); dn = lambda x: math.nextafter(x, -math.inf)
