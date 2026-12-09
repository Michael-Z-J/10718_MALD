"""conformal prediction stratified by reviewer mode (unconditional / rebuttal).

usage: python -m mald.strata <split> <k>
  inputs of mald.conformal --> roll/<split>/strata.json

reviewers of one mode are taken as exchangeable with each other, not with
the other mode. a scheme says which reviewers share one conformal quantile:
  all   the six reviewers
  mode  the three reviewers of one mode
  slot  one reviewer slot (the scheme of mald.conformal)
every scheme is scored per mode, so the tables show what a shared quantile
does to the coverage of each mode.

scores, reviewer level: unit = (paper, reviewer), center = mean of its
  rollouts, leave one paper out, calibration = the units of the same
  stratum on the other papers.
scores, mode panel: center = mean over the reviewers of one mode and their
  rollouts, target = mean real score, one calibration per mode.
issues, reviewer level: unit = (issue, reviewer that raised it), feature =
  share of its rollouts that raise it; the three schemes.
issues, mode panel: unit = (issue, mode that raised it), features = share of
  the reviews and of the reviewers of the mode that raise it; one
  calibration per mode ("mode") or one for both ("all").
"""
import json, sys
from collections import Counter

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from mald import jl, roll
from mald.conformal import ALPHAS, AX, BETA, quant, score_cp, stats, units
from mald.paths import OUT, ROLL

SCHEMES = ("all", "mode", "slot")
MODES = ("unc", "reb")


def pooled(pid, lo, hi, scale, ys, alpha):
    """leave-one-paper-out conformal for units that share one quantile.

    unit u of paper pid[u] has a base interval [lo_u, hi_u], a scale and the
    targets ys[u]. q for the units of paper p = conformal quantile of the
    scores of the units of all other papers.
    returns per unit: targets covered, targets, interval width.
    """
    s = [np.maximum(lo[u] - y, y - hi[u]) / scale[u] for u, y in enumerate(ys)]
    hit, n, wid = (np.zeros(len(ys)) for _ in range(3))
    for p in np.unique(pid):
        q = quant(np.concatenate([s[u] for u in np.nonzero(pid != p)[0]]), alpha)
        for u in np.nonzero(pid == p)[0]:
            a, b = max(lo[u] - q * scale[u], 0.0), min(hi[u] + q * scale[u], 1.0)
            hit[u], n[u], wid[u] = ((ys[u] >= a - 1e-9) & (ys[u] <= b + 1e-9)).sum(), len(ys[u]), max(b - a, 0.0)
    return hit, n, wid


def reviewer_scores(by, fids, real, mode):
    """reviewer-level score rows: scheme x group (unc, reb, all) x target x axis x method x alpha."""
    pid, bot = np.repeat(np.arange(len(fids)), 6), np.tile(np.arange(6), len(fids))
    reb = np.array([mode[b] == "reb" for b in bot])
    strata = dict(all=np.zeros(len(bot), int), mode=reb.astype(int), slot=bot)
    groups = dict(unc=~reb, reb=reb, all=np.ones(len(bot), bool))
    cell = [[r for r in by[fids[p]] if r["bot"] == b] for p, b in zip(pid, bot)]
    out = []
    for a in AX:
        each = [np.array(real[p][a], float) for p in pid]
        mean = [np.array([y.mean()]) for y in each]
        for alpha in ALPHAS:
            mu, sd, qlo, qhi, cf = map(np.array, zip(*[stats([r["scores"][a] for r in c], [r["confidence"] for r in c], alpha) for c in cell]))
            one = np.ones(len(mu))
            meth = dict(abs=(mu, mu, one), sd=(mu, mu, sd + BETA), cqr=(qlo, qhi, one), conf=(mu, mu, 6 - cf))
            for tname, ys in (("mean", mean), ("each", each)):
                for m, (lo, hi, sc) in meth.items():
                    for scheme in SCHEMES:
                        hit, n, wid = (np.zeros(len(bot)) for _ in range(3))
                        for g in np.unique(strata[scheme]):
                            i = np.nonzero(strata[scheme] == g)[0]
                            hit[i], n[i], wid[i] = pooled(pid[i], lo[i], hi[i], sc[i], [ys[u] for u in i], alpha)
                        out += [dict(scheme=scheme, group=name, target=tname, axis=a, method=m, alpha=alpha,
                                     cov=float(hit[sel].sum() / n[sel].sum()), width=float(wid[sel].mean())) for name, sel in groups.items()]
    return out


def lac(df, label, feats, alpha, scheme, reps=200, seed=0):
    """split conformal classification with one quantile per stratum.

    repeated splits of the papers 40 / 30 / 30 into train (logistic
    regression, shared by the strata) / calibration / test.
    returns per mode and for all units: coverage, set size, share of sets with one label.
    """
    f, y, md = df["forum"].to_numpy(), df[label].to_numpy(), df["mode"].to_numpy()
    g = dict(all=np.zeros(len(df), int), mode=(md == "reb").astype(int), slot=df["bot"].to_numpy())[scheme]
    X = df.select(feats).to_numpy()
    papers = np.unique(f)
    rng = np.random.default_rng(seed)
    acc = {m: [] for m in MODES + ("all",)}
    for _ in range(reps):
        perm = rng.permutation(papers)
        n = len(perm)
        tr, ca, te = (np.isin(f, perm[: int(.4 * n)]), np.isin(f, perm[int(.4 * n): int(.7 * n)]), np.isin(f, perm[int(.7 * n):]))
        if len(set(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
        cls = list(clf.classes_)
        P = clf.predict_proba(X)
        s = 1 - np.array([P[i, cls.index(v)] if v in cls else 0.0 for i, v in enumerate(y)])
        hit, sz = np.zeros(len(y), bool), np.zeros(len(y))
        for grp in set(g[te]):
            m = g == grp
            q = quant(s[ca & m], alpha)
            hit[te & m] = s[te & m] <= q + 1e-12
            sz[te & m] = ((1 - P[te & m]) <= q + 1e-12).sum(1)
        for name in acc:
            sel = te if name == "all" else te & (md == name)
            if sel.any():
                acc[name].append((hit[sel].mean(), sz[sel].mean(), (sz[sel] == 1).mean()))
    return {name: dict(zip(("cov", "size", "single"), map(float, np.mean(v, 0)))) for name, v in acc.items() if v}


def main(split, k):
    k = int(k)
    allrows = roll.rows(split, k)
    n = Counter(r["forum"] for r in allrows)
    by = {}
    for r in allrows:
        if n[r["forum"]] == 6 * k and not r.get("error"):
            by.setdefault(r["forum"], []).append(r)
    gts = {r["forum"]: r for r in jl.rows(OUT / f"gt_{split}.jsonl")}
    fids = sorted(by)
    real = [{a: [rv["scores"][a] for rv in gts[f]["reviewers"]] for a in AX} for f in fids]
    mode = {}
    for f in fids:
        for r in by[f]:
            assert mode.setdefault(r["bot"], r["mode"]) == r["mode"], "a slot changes its mode between papers"
    res = dict(n_papers=len(fids), k=k, mode=mode)

    # ---- what differs between the modes
    ybar = {f: float(np.mean(real[i]["overall"])) for i, f in enumerate(fids)}
    res["describe"] = {m: dict(
        mean_overall=float(np.mean([r["scores"]["overall"] for f in fids for r in by[f] if r["mode"] == m])),
        mean_signed_error=float(np.mean([r["scores"]["overall"] - ybar[f] for f in fids for r in by[f] if r["mode"] == m])),
        mean_abs_error=float(np.mean([abs(r["scores"]["overall"] - ybar[f]) for f in fids for r in by[f] if r["mode"] == m])),
        mean_confidence=float(np.mean([r["confidence"] for f in fids for r in by[f] if r["mode"] == m])),
        weaknesses_per_review=float(np.mean([len(r["weaknesses"]) for f in fids for r in by[f] if r["mode"] == m]))) for m in MODES}
    res["describe"]["mean_real_overall"] = float(np.mean(list(ybar.values())))

    # ---- scores
    res["reviewer_scores"] = reviewer_scores(by, fids, real, mode)
    grp = lambda rows: {a: ([r["scores"][a] for r in rows], [r["confidence"] for r in rows]) for a in AX}
    res["panel_scores"] = [r | {"panel": m} for m in MODES + ("all",)
                           for r in score_cp([grp([r for r in by[f] if m == "all" or r["mode"] == m]) for f in fids], real, "paper", -1)]

    # ---- issues
    un = units(split, by, k)
    if len(un):
        rev = un.filter(pl.col("bot") >= 0).with_columns(pl.col("bot").replace_strict(mode, return_dtype=pl.String).alias("mode"))
        pan = rev.group_by(["forum", "issue", "mode"]).agg(
            pl.col("valid").first(), pl.col("real").first(), (pl.col("freq").sum() / 3).alias("freq"), (pl.len() / 3).alias("bots"),
            pl.col("conf").mean()).with_columns(pl.lit(-1).alias("bot")).sort(["forum", "issue", "mode"])
        res["describe"]["issues"] = {m: dict(units=len(d), valid_yes=float((d["valid"] == "yes").mean()), valid_no=float((d["valid"] == "no").mean()),
                                             real=float(d["real"].mean())) for m in MODES for d in [pan.filter(pl.col("mode") == m)]}
        res["reviewer_issues"] = [dict(label=lab, alpha=al, scheme=sch, group=g, **v) for lab in ("valid", "real") for al in ALPHAS
                                  for sch in SCHEMES for g, v in lac(rev, lab, ["freq"], al, sch).items()]
        res["panel_issues"] = [dict(label=lab, alpha=al, scheme=sch, group=g, **v) for lab in ("valid", "real") for al in ALPHAS
                               for sch in ("all", "mode") for g, v in lac(pan, lab, ["freq", "bots"], al, sch).items()]
    (ROLL / split / "strata.json").write_text(json.dumps(res, indent=1, default=float))
    show(res)


def show(res):
    """print the tables of strata.json, one column per mode."""
    for key, v in dict(tbl_rows=100, tbl_cols=20, float_precision=3, tbl_width_chars=200, tbl_hide_dataframe_shape=True,
                       tbl_hide_column_data_types=True).items():
        getattr(pl.Config, f"set_{key}")(v)
    cw = lambda d, b: d.with_columns((pl.col("cov").round(2).cast(str) + " / " + pl.col(b).round(2).cast(str)).alias("cw"))
    print(f"papers {res['n_papers']}, rollouts {res['k']}, slot modes {res['mode']}")
    print("modes:", json.dumps(res["describe"], default=float))
    s = pl.DataFrame(res["reviewer_scores"]).filter((pl.col("axis") == "overall") & pl.col("method").is_in(["abs", "sd"]))
    print("scores, reviewer level, overall: coverage / width per mode, by calibration scheme")
    print(cw(s, "width").pivot(on="group", index=["target", "method", "alpha", "scheme"], values="cw").sort(["target", "method", "alpha"]))
    p = pl.DataFrame(res["panel_scores"]).filter(pl.col("method").is_in(["const", "abs", "sd"]))
    print("scores, mode panel (target: mean real score): coverage / width")
    print(cw(p, "width").pivot(on="method", index=["axis", "alpha", "panel"], values="cw").sort(["axis", "alpha"]))
    for name in ("reviewer_issues", "panel_issues"):
        if name in res:
            print(f"{name}: coverage / set size per mode, by calibration scheme")
            print(cw(pl.DataFrame(res[name]), "size").pivot(on="group", index=["label", "alpha", "scheme"], values="cw"))


if __name__ == "__main__":
    main(*sys.argv[1:])
