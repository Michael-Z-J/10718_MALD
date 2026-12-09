"""relations between real reviewer uncertainty, stated confidence and conformal width.

usage: python -m mald.relate <split> <k>   --> roll/<split>/relate.json

per paper:
  real_sd    sd of the overall scores of the real reviewers (their disagreement)
  real_conf  mean confidence of the real reviewers
  conf       mean stated confidence of the simulated reviews
  width      width of the leave-one-paper-out conformal interval for the mean
             real score, residual scaled by rollout sd (the adaptive method)
  err        |panel mean - mean real score|
per (paper, reviewer): the same from the rollouts of one reviewer, the width
  from one quantile per mode (mald.strata).
tables: spearman of every pair with a bootstrap interval over papers; for
  the triples (real_sd | real_conf, conf, width) the spearman of each pair
  given the third variable; a 2 x 2 median split of (conf, width) with the
  mean of the real-reviewer variables, the error and the coverage per cell.
"""
import json, sys
from collections import Counter
from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import rankdata

from mald import data, jl, roll
from mald.conformal import BETA, rho
from mald.paths import OUT, ROLL
from mald.strata import pooled

ALPHA = 0.1
NAMES = ["real_sd", "real_conf", "conf", "width", "err"]
TRIPLES = [("real_sd", "conf", "width"), ("real_conf", "conf", "width")]


def partial(x, y, z, f, n=1000, seed=0):
    """spearman of x and y given z (partial rank correlation), bootstrap interval over papers f."""
    def one(i):
        r = np.corrcoef([rankdata(v[i]) for v in (x, y, z)])
        d = np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
        return (r[0, 1] - r[0, 2] * r[1, 2]) / d if d > 0 else np.nan
    idx = {p: np.nonzero(f == p)[0] for p in np.unique(f)}
    keys = list(idx)
    rng = np.random.default_rng(seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = [one(np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(n)]
        return dict(rho=float(one(np.arange(len(x)))), lo=float(np.nanquantile(bs, .025)), hi=float(np.nanquantile(bs, .975)), n=len(x))


def tables(v, f):
    """pairwise and partial spearman, and the median split, for one level."""
    pair = {f"{a}~{b}": rho(v[a], v[b], f) for a, b in combinations(NAMES, 2)}
    part = {f"{a}~{b}|{c}": partial(v[a], v[b], v[c], f) for t in TRIPLES for a, b, c in ((t[0], t[1], t[2]), (t[0], t[2], t[1]), (t[1], t[2], t[0]))}
    hi_c, hi_w = v["conf"] >= np.median(v["conf"]), v["width"] >= np.median(v["width"])
    split = [dict(conf="high" if c else "low", width="wide" if w else "narrow", n=int(m.sum()),
                  **{k: float(v[k][m].mean()) for k in ("real_sd", "real_conf", "err", "covered")})
             for c in (False, True) for w in (False, True) for m in [(hi_c == c) & (hi_w == w)] if m.any()]
    return dict(pairwise=pair, partial=part, split=split, mean={k: float(np.mean(x)) for k, x in v.items()},
                sd={k: float(np.std(x)) for k, x in v.items()})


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
    real = [np.array([rv["scores"]["overall"] for rv in gts[f]["reviewers"]], float) for f in fids]
    ybar, real_sd = np.array([y.mean() for y in real]), np.array([y.std() for y in real])
    rc = dict(data.reviews().filter(pl.col("forum").is_in(fids)).group_by("forum").agg(pl.col("conf").mean()).iter_rows())
    real_conf = np.array([rc[f] for f in fids])
    target = [np.array([y]) for y in ybar]

    # paper level: one unit per paper, one quantile
    sc = [np.array([r["scores"]["overall"] for r in by[f]]) for f in fids]
    mu, sd = np.array([x.mean() for x in sc]), np.array([np.round(x.std(), 9) for x in sc])
    pid = np.arange(len(fids))
    hit, _, wid = pooled(pid, mu, mu, sd + BETA, target, ALPHA)
    paper = dict(real_sd=real_sd, real_conf=real_conf, conf=np.array([np.mean([r["confidence"] for r in by[f]]) for f in fids]),
                 width=wid, err=np.abs(mu - ybar), covered=hit)

    # reviewer level: one unit per (paper, reviewer), one quantile per mode
    up, ub = np.repeat(pid, 6), np.tile(np.arange(6), len(fids))
    cell = [[r for r in by[fids[p]] if r["bot"] == b] for p, b in zip(up, ub)]
    reb = np.array([c[0]["mode"] == "reb" for c in cell])
    cmu = np.array([np.mean([r["scores"]["overall"] for r in c]) for c in cell])
    csd = np.array([np.round(np.std([r["scores"]["overall"] for r in c]), 9) for c in cell])
    chit, cwid = np.zeros(len(cell)), np.zeros(len(cell))
    for g in (False, True):
        i = np.nonzero(reb == g)[0]
        chit[i], _, cwid[i] = pooled(up[i], cmu[i], cmu[i], csd[i] + BETA, [target[p] for p in up[i]], ALPHA)
    reviewer = dict(real_sd=real_sd[up], real_conf=real_conf[up], conf=np.array([np.mean([r["confidence"] for r in c]) for c in cell]),
                    width=cwid, err=np.abs(cmu - ybar[up]), covered=chit)

    res = dict(n_papers=len(fids), k=k, alpha=ALPHA, paper=tables(paper, pid), reviewer=tables(reviewer, up))
    (ROLL / split / "relate.json").write_text(json.dumps(res, indent=1, default=float))
    show(res)


def show(res):
    """print the tables of relate.json."""
    f = lambda r: "n/a" if r["rho"] is None else f"{r['rho']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
    print(f"papers {res['n_papers']}, rollouts {res['k']}, width at the {int(100 * (1 - res['alpha']))}% target")
    for lv in ("paper", "reviewer"):
        t = res[lv]
        print(f"--- {lv} level (n = {next(iter(t['pairwise'].values()))['n']}): mean {({k: round(v, 3) for k, v in t['mean'].items()})}")
        print("  sd  ", {k: round(v, 3) for k, v in t["sd"].items()})
        for k, r in t["pairwise"].items():
            print(f"  {k:22s} {f(r)}")
        for k, r in t["partial"].items():
            print(f"  {k:28s} {f(r)}")
        for c in t["split"]:
            print("  split", {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
