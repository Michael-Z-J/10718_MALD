"""conformal intervals for the paper-level review scores.

unit = one paper. prediction = panel-mean score, truth = mean of the real
reviewers' scores, both on the [0, 1] scale of the corpus.

methods, each with miscoverage alpha:
  signed    quantiles of truth - prediction, alpha/2 per side (corrects bias)
  absolute  quantile of |truth - prediction| (symmetric)
  nomodel   signed with prediction = 0: the system output is not used
the guarantee P(truth in interval) >= 1 - alpha is marginal (over papers and
calibration sets, not per paper) and needs the calibration papers and the new
paper to be exchangeable.

usage: python -m mald.conformal <split> <name> [<cal_split>]
  out/<split>/<name>.jsonl + out/gt_<split>.jsonl
  without cal_split: each paper is calibrated on the other papers of <split>.
  with cal_split: calibrated on out/<cal_split>/<name>.jsonl, evaluated on <split>.
  --> out/<split>/conformal_<name>[_cal-<cal_split>].json
"""
import json, math, sys

import numpy as np

from mald import jl
from mald.paths import OUT

AXES = ("soundness", "contribution", "overall")  # no venue-year here rates presentation
ALPHAS = (0.1, 0.2)
METHODS = ("signed", "absolute", "nomodel")


def load(split, name):
    """forums, and per axis the arrays (prediction, truth)."""
    gt = {r["forum"]: r for r in jl.rows(OUT / f"gt_{split}.jsonl")}
    recs = {r["forum"]: r for r in jl.rows(OUT / split / f"{name}.jsonl")}
    # failed runs have no scores: leave them out (the count is reported)
    forums = [f for f, r in recs.items() if f in gt and not r.get("error")]
    if not forums:
        raise SystemExit(f"no scored papers for {split}/{name} (looked in {OUT})")
    data = {}
    for a in AXES:
        pred = [(recs[f]["meta"].get("panel_mean") or recs[f]["meta"]["scores"])[a] for f in forums]
        true = [np.mean([r["scores"][a] for r in gt[f]["reviewers"] if r["scores"][a] is not None]) for f in forums]
        data[a] = np.array(pred, float), np.array(true, float)
    return forums, data, len(recs) - len(forums)


def quantile(x, alpha):
    """the ceil((n+1)(1-alpha))-th smallest of x; inf if n is too small."""
    k = math.ceil((len(x) + 1) * (1 - alpha) - 1e-9)
    return float(np.sort(x)[k - 1]) if k <= len(x) else math.inf


def interval(method, cal_pred, cal_true, pred, alpha):
    if method == "nomodel":
        cal_pred, pred = np.zeros_like(cal_pred), 0.0
    res = cal_true - cal_pred
    if method == "absolute":
        q = quantile(np.abs(res), alpha)
        lo, hi = pred - q, pred + q
    else:
        lo, hi = pred - quantile(-res, alpha / 2), pred + quantile(res, alpha / 2)
    return max(lo, 0.0), min(hi, 1.0)  # truth is in [0, 1], so clipping keeps coverage


def main(split, name, cal_split=None):
    forums, test, nfail = load(split, name)
    cal = load(cal_split, name)[1] if cal_split else None
    n = len(forums)
    out = []
    print(f"{split}/{name}: {n} papers, {nfail} left out; calibration: "
          + (f"{cal_split} ({len(cal[AXES[0]][0])} papers)" if cal else f"leave one out ({n - 1} papers)"))
    print("axis".ljust(14) + "method".ljust(10) + "alpha".rjust(6) + "covered".rjust(10) + "width".rjust(8))
    for a in AXES:
        pred, true = test[a]
        for method in METHODS:
            for alpha in ALPHAS:
                iv = []
                for i in range(n):
                    cp, ct = cal[a] if cal else (np.delete(pred, i), np.delete(true, i))
                    iv.append(interval(method, cp, ct, pred[i], alpha))
                lo, hi = map(np.array, zip(*iv))
                hit = (true >= lo - 1e-9) & (true <= hi + 1e-9)
                width = float((hi - lo).mean())
                print(a.ljust(14) + method.ljust(10) + f"{alpha:6.2f}{hit.sum():7d}/{n}{width:8.3f}")
                out.append(dict(axis=a, method=method, alpha=alpha, coverage=float(hit.mean()), width=width,
                                papers=[dict(forum=f, pred=float(p), true=float(t), lo=float(l), hi=float(h))
                                        for f, p, t, l, h in zip(forums, pred, true, lo, hi)]))
    suffix = f"_cal-{cal_split}" if cal_split else ""
    (OUT / split / f"conformal_{name}{suffix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
