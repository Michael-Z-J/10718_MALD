"""conformal prediction on the rollouts: scores (regression), issues (classification).

usage: python -m mald.conformal <split> <k>
  roll/<split>/m*.jsonl      one row per (forum, bot, rollout), pooled over nodes; rollouts 0 .. k-1 are used
  out/gt_<split>.jsonl       real reviewers: scores and items
  roll/<split>/issues.jsonl  issue clusters with their mentions
  roll/judge/out/*.json      opus labels of the issues (valid, importance, matches)
  --> roll/<split>/scores.parquet   tidy scores: forum, bot, rollout, confidence, axes
  --> roll/<split>/units.parquet    tidy issues: one row per (forum, issue) with bot = -1,
                                    and one row per (forum, issue, bot that raised it)
  --> roll/<split>/conformal.json   every table below

scores. split conformal, papers are the calibration units, leave one paper out.
  paper level:    center = mean over all bots and rollouts; target = mean real score.
  reviewer level: one calibration per bot slot; center = mean of the rollouts of the
                  bot; targets = the mean real score ("mean") and the score of each
                  real reviewer ("each").
  a method is a base interval [lo, hi] and a scale; score = max(lo - y, y - hi) / scale.
    const  lo = hi = mean target of the other papers (no panel information)
    abs    lo = hi = center
    sd     lo = hi = center, scale = rollout sd + BETA
    cqr    lo, hi = rollout quantiles alpha / 2 and 1 - alpha / 2
    conf   lo = hi = center, scale = 6 - mean stated confidence
issues. split conformal classification, score = 1 - p(label), repeated splits of the
  papers into train (fit p) / calibration / test.
  paper level:    unit = issue; features = share of all reviews that raise it, share of bots.
  reviewer level: unit = (issue, bot); feature = share of the rollouts of the bot that
                  raise it; one calibration per bot slot.
  labels: valid in {yes, partial, no}; real = 1 if the judge matched a real reviewer item.
  p = logistic regression; feature sets: none (class shares), freq, freq + confidence.
confidence. spearman of the stated confidence with rollout sd, error and the
  instability of the issues of a bot across its rollouts (bootstrap over papers).
"""
import json, sys
from collections import Counter

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mald import data, jl, roll
from mald.paths import OUT, ROLL

AX = ["overall", "soundness", "contribution"]
ALPHAS = [0.1, 0.2]
BETA = 0.05


def quant(s, alpha):
    """conformal quantile of the calibration scores s."""
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if k > len(s) else float(np.sort(s)[k - 1])


def loo(lo, hi, scale, ys, alpha):
    """leave-one-paper-out split conformal: (coverage over targets, mean width).

    paper p has a base interval [lo_p, hi_p], a scale and the targets ys[p].
    q = conformal quantile of the scores of the other papers; the interval of
    p is [lo_p - q * scale_p, hi_p + q * scale_p], cut to [0, 1].
    """
    s = [np.maximum(lo[p] - y, y - hi[p]) / scale[p] for p, y in enumerate(ys)]
    hit, wid = [], []
    for p, y in enumerate(ys):
        q = quant(np.concatenate(s[:p] + s[p + 1:]), alpha)
        a, b = max(lo[p] - q * scale[p], 0.0), min(hi[p] + q * scale[p], 1.0)
        hit += list((y >= a - 1e-9) & (y <= b + 1e-9))
        wid.append(max(b - a, 0.0))
    return float(np.mean(hit)), float(np.mean(wid))


def stats(v, c, alpha):
    """center, sd, rollout quantiles and mean confidence of one set of rollouts."""
    return np.mean(v), np.std(v), np.quantile(v, alpha / 2), np.quantile(v, 1 - alpha / 2), np.mean(c)


def score_cp(groups, real, level, bot):
    """conformal rows for one predictor. groups[p][axis] = (scores, confidences)."""
    out = []
    for a in AX:
        each = [np.array(r[a], float) for r in real]
        mean = [np.array([y.mean()]) for y in each]
        ybar = np.array([y[0] for y in mean])
        cm = (ybar.sum() - ybar) / (len(ybar) - 1)
        one = np.ones(len(ybar))
        for alpha in ALPHAS:
            mu, sd, qlo, qhi, cf = map(np.array, zip(*[stats(*g[a], alpha) for g in groups]))
            meth = dict(const=(cm, cm, one), abs=(mu, mu, one), sd=(mu, mu, sd + BETA), cqr=(qlo, qhi, one),
                        conf=(mu, mu, 6 - cf))
            for tname, ys in (("mean", mean), ("each", each)):
                if level == "paper" and tname == "each":
                    continue
                for m, (lo, hi, sc) in meth.items():
                    cov, wid = loo(lo, hi, sc, ys, alpha)
                    out.append(dict(level=level, bot=bot, target=tname, axis=a, method=m, alpha=alpha, cov=cov, width=wid))
    return out


def lac(df, label, feats, alpha, mondrian, reps=200, seed=0):
    """split conformal classification, repeated splits of the papers 40 / 30 / 30.

    returns mean coverage, mean set size, share of sets with one label, and
    the coverage per bot slot.
    """
    f, y, g = df["forum"].to_numpy(), df[label].to_numpy(), df["bot"].to_numpy()
    X = df.select(feats).to_numpy() if feats else np.zeros((len(df), 1))
    papers = np.unique(f)
    rng = np.random.default_rng(seed)
    cov, size, single, by = [], [], [], {}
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
        for grp in (set(g[te]) if mondrian else [None]):
            m = np.ones(len(y), bool) if grp is None else g == grp
            q = quant(s[ca & m], alpha)
            t = te & m
            hit[t] = s[t] <= q + 1e-12
            sz[t] = ((1 - P[t]) <= q + 1e-12).sum(1)
        cov.append(hit[te].mean()); size.append(sz[te].mean()); single.append((sz[te] == 1).mean())
        for grp in set(g[te]):
            by.setdefault(int(grp), []).append(hit[te & (g == grp)].mean())
    return dict(cov=float(np.mean(cov)), cov_sd=float(np.std(cov)), size=float(np.mean(size)), single=float(np.mean(single)),
                by_bot={k: float(np.mean(v)) for k, v in sorted(by.items())})


def rho(x, y, f, n=1000, seed=0):
    """spearman of x and y with a bootstrap interval over papers f."""
    x, y, f = np.asarray(x, float), np.asarray(y, float), np.asarray(f)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return dict(rho=None, lo=None, hi=None, n=len(x))
    idx = {p: np.nonzero(f == p)[0] for p in np.unique(f)}
    keys = list(idx)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bs.append(spearmanr(x[i], y[i]).statistic)
    return dict(rho=float(spearmanr(x, y).statistic), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=len(x))


def units(split, by, k):
    """tidy issue table from the clusters and the judge labels."""
    iss = {r["forum"]: r["issues"] for r in jl.rows(ROLL / split / "issues.jsonl")}
    kp = ROLL / "judge" / "key.json"
    key = json.loads(kp.read_text()) if kp.exists() else {}
    out = []
    for fid, order in key.items():
        p = ROLL / "judge" / "out" / f"{fid}.json"
        if not p.exists() or fid not in by:
            continue
        lab = {order[x["id"]]: x for x in json.loads(p.read_text())["issues"] if 0 <= x["id"] < len(order)}
        conf = {(r["bot"], r["rollout"]): r["confidence"] for r in by[fid]}
        for x in iss[fid]:
            if x["id"] not in lab:
                continue
            l, m = lab[x["id"]], [tuple(t) for t in x["mentions"]]
            raisers = sorted({b for b, _ in m})
            base = dict(forum=fid, issue=x["id"], valid=l["valid"], real=int(bool(l["matches"])), importance=l["importance"],
                        months=x["months"], bots=len(raisers) / 6)
            out.append(base | dict(bot=-1, freq=len(m) / (6 * k), conf=float(np.mean([conf[t] for t in m]))))
            for b in raisers:
                mb = [t for t in m if t[0] == b]
                out.append(base | dict(bot=b, freq=len(mb) / k, conf=float(np.mean([conf[t] for t in mb]))))
    return pl.DataFrame(out)


def instability(fid, bot, k, iss):
    """1 - mean pairwise jaccard of the issue sets of a bot across its rollouts."""
    sets = [{x["id"] for x in iss if [bot, j] in x["mentions"]} for j in range(k)]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
    return 1 - float(np.mean(jac)) if jac else np.nan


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
    sc = pl.DataFrame([dict(forum=r["forum"], bot=r["bot"], rollout=r["rollout"], mode=r["mode"], confidence=r["confidence"],
                            **{a: r["scores"][a] for a in AX}, **{f"form_{a}": r["form"][a] for a in AX},
                            **{f"real_{a}": float(np.mean(real[fids.index(r["forum"])][a])) for a in AX})
                       for f in fids for r in by[f]])
    sc.write_parquet(ROLL / split / "scores.parquet")
    res = dict(n_papers=len(fids), k=k, errors=sum(bool(r.get("error")) for r in allrows))

    # ---- scores
    grp = lambda rows: {a: ([r["scores"][a] for r in rows], [r["confidence"] for r in rows]) for a in AX}
    rows = score_cp([grp(by[f]) for f in fids], real, "paper", -1)
    for b in range(6):
        rows += score_cp([grp([r for r in by[f] if r["bot"] == b]) for f in fids], real, "reviewer", b)
    res["scores"] = rows

    # ---- confidence against statistical uncertainty
    isp = ROLL / split / "issues.jsonl"
    iss = {r["forum"]: r["issues"] for r in jl.rows(isp)}
    cell = []
    for i, f in enumerate(fids):
        ybar = float(np.mean(real[i]["overall"]))
        allv = [r["scores"]["overall"] for r in by[f]]
        for b in range(6):
            rb_ = [r for r in by[f] if r["bot"] == b]
            v = [r["scores"]["overall"] for r in rb_]
            cell.append(dict(forum=f, bot=b, conf=float(np.mean([r["confidence"] for r in rb_])),
                             conf_sd=round(float(np.std([r["confidence"] for r in rb_])), 9), sd=round(float(np.std(v)), 9),
                             flip=float(np.mean([x != Counter(v).most_common(1)[0][0] for x in v])),
                             err=abs(float(np.mean(v)) - ybar), panel_sd=round(float(np.std(allv)), 9),
                             unstable=instability(f, b, k, iss[f]) if f in iss else np.nan))
    cd = pl.DataFrame(cell)
    pp = cd.group_by("forum").agg(pl.col("conf").mean(), pl.col("panel_sd").first(), pl.col("sd").mean(), pl.col("unstable").mean()).sort("forum")
    perr = [abs(float(np.mean([r["scores"]["overall"] for r in by[f]])) - float(np.mean(real[i]["overall"]))) for i, f in enumerate(fids)]
    ok = cd.filter(pl.col("unstable").is_not_nan())
    # per stated level: error of the review and rollout sd of its (paper, bot) cell
    sdc = {(c["forum"], c["bot"]): c["sd"] for c in cell}
    lev = pl.DataFrame([dict(confidence=r["confidence"], err=abs(r["scores"]["overall"] - float(np.mean(real[i]["overall"]))),
                             sd=sdc[(f, r["bot"])]) for i, f in enumerate(fids) for r in by[f]])
    # real reviewers: confidence against the distance to the mean of the other reviewers
    rr = data.reviews().filter(pl.col("forum").is_in(fids)).drop_nulls(["conf", "overall"])
    rr = rr.with_columns(((pl.col("overall").sum().over("forum") - pl.col("overall")) / (pl.len().over("forum") - 1)).alias("others"))
    rr = rr.filter(pl.col("others").is_finite())
    res["confidence"] = dict(
        by_level=lev.group_by("confidence").agg(pl.len().alias("n"), pl.col("err").mean(), pl.col("sd").mean()).sort("confidence").to_dicts(),
        real_reviewers_vs_distance=rho(rr["conf"], (rr["overall"] - rr["others"]).abs(), rr["forum"]),
        bot_values=dict(sorted(Counter(r["confidence"] for f in fids for r in by[f]).items())),
        real_values=dict(sorted(Counter(data.reviews().filter(pl.col("forum").is_in(fids))["conf"].to_list()).items(), key=str)),
        constant_over_rollouts=float((cd["conf_sd"] == 0).mean()),
        score_constant_over_rollouts=float((cd["sd"] == 0).mean()),
        score_constant_over_panel=float((pp["panel_sd"] == 0).mean()),
        reviewer=dict(vs_rollout_sd=rho(cd["conf"], cd["sd"], cd["forum"]), vs_flip=rho(cd["conf"], cd["flip"], cd["forum"]),
                      vs_error=rho(cd["conf"], cd["err"], cd["forum"]),
                      vs_issue_instability=rho(ok["conf"], ok["unstable"], ok["forum"]) if len(ok) else None,
                      sd_vs_error=rho(cd["sd"], cd["err"], cd["forum"])),
        paper=dict(vs_panel_sd=rho(pp["conf"], pp["panel_sd"], pp["forum"]), vs_error=rho(pp["conf"], perr, pp["forum"]),
                   panel_sd_vs_error=rho(pp["panel_sd"], perr, pp["forum"])))

    # ---- issues
    un = units(split, by, k)
    res["issues"] = dict(n_papers=0)
    if len(un):
        un.write_parquet(ROLL / split / "units.parquet")
        pap, rev = un.filter(pl.col("bot") == -1), un.filter(pl.col("bot") >= 0)
        res["issues"] = dict(
            n_papers=un["forum"].n_unique(), n_issues=len(pap), n_reviewer_units=len(rev),
            valid=dict(sorted(Counter(pap["valid"].to_list()).items())), real=float(pap["real"].mean()),
            auc=dict(paper_real=float(roc_auc_score(pap["real"], pap["freq"])), paper_valid_yes=float(roc_auc_score(pap["valid"] == "yes", pap["freq"])),
                     reviewer_real=float(roc_auc_score(rev["real"], rev["freq"])), reviewer_valid_yes=float(roc_auc_score(rev["valid"] == "yes", rev["freq"])),
                     paper_real_conf=float(roc_auc_score(pap["real"], pap["conf"])), paper_valid_yes_conf=float(roc_auc_score(pap["valid"] == "yes", pap["conf"]))),
            by_bots=pap.with_columns((pl.col("bots") * 6).round().cast(pl.Int64).alias("n_bots")).group_by("n_bots").agg(
                pl.len().alias("n"), pl.col("freq").mean(), (pl.col("valid") == "yes").mean().alias("valid_yes"),
                (pl.col("valid") == "no").mean().alias("valid_no"), pl.col("real").mean()).sort("n_bots").to_dicts(),
            cp=[dict(level=lv, label=lab, feats=name, alpha=al, **lac(df, lab, fs, al, lv == "reviewer"))
                for lv, df, sets in (("paper", pap, dict(none=[], freq=["freq", "bots"], freq_conf=["freq", "bots", "conf"])),
                                     ("reviewer", rev, dict(none=[], freq=["freq"], freq_conf=["freq", "conf"])))
                for lab in ("valid", "real") for name, fs in sets.items() for al in ALPHAS])
    (ROLL / split / "conformal.json").write_text(json.dumps(res, indent=1, default=float))
    show(res)


def show(res):
    """print the tables of conformal.json: coverage / width for scores, coverage and set size for issues."""
    for k, v in dict(tbl_rows=100, tbl_cols=20, float_precision=3, tbl_width_chars=220, tbl_hide_dataframe_shape=True,
                     tbl_hide_column_data_types=True).items():
        getattr(pl.Config, f"set_{k}")(v)
    cw = lambda d: d.with_columns((pl.col("cov").round(2).cast(str) + " / " + pl.col("width").round(2).cast(str)).alias("cw"))
    print(f"papers {res['n_papers']}, rollouts {res['k']}, failed generations {res['errors']}")
    s = pl.DataFrame(res["scores"])
    print("scores, paper level, coverage / width (target: mean real score)")
    print(cw(s.filter(pl.col("level") == "paper")).pivot(on="method", index=["axis", "alpha"], values="cw"))
    rv = s.filter(pl.col("level") == "reviewer")
    print("scores, reviewer level, coverage / width, mean over the six bot slots")
    print(cw(rv.group_by(["target", "axis", "alpha", "method"]).agg(pl.col("cov").mean(), pl.col("width").mean()))
          .pivot(on="method", index=["target", "axis", "alpha"], values="cw").sort(["target", "axis", "alpha"]))
    print("scores, reviewer level, overall axis, abs method, per bot slot")
    print(cw(rv.filter((pl.col("axis") == "overall") & (pl.col("method") == "abs"))).pivot(on="bot", index=["target", "alpha"], values="cw"))
    c = res["confidence"]
    print("confidence")
    for k, v in c.items():
        if k in ("reviewer", "paper"):
            for name, r in v.items():
                print(f"  {k} {name}:", r and {x: round(y, 3) if isinstance(y, float) else y for x, y in r.items()})
        else:
            print(f"  {k}:", v)
    i = res["issues"]
    if i["n_papers"]:
        print("issues", {x: i[x] for x in ("n_papers", "n_issues", "n_reviewer_units", "valid", "real")})
        print("  auc", {k: round(v, 3) for k, v in i["auc"].items()})
        print(pl.DataFrame(i["by_bots"]))
        print(pl.DataFrame([{x: v for x, v in r.items() if x != "by_bot"} for r in i["cp"]]))
        print("coverage per bot slot (reviewer level, freq features)")
        print(pl.DataFrame([dict(label=r["label"], alpha=r["alpha"], **{str(b): v for b, v in r["by_bot"].items()})
                            for r in i["cp"] if r["level"] == "reviewer" and r["feats"] == "freq"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
