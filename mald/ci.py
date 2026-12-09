"""weighted-recall curves with paired-bootstrap confidence intervals.

usage: python -m mald.ci <split> <out.png|pdf>
  out/<split>/eval_<name>.json (from mald.evaluate) for name in m b1 b1old b0
columns = (grouping threshold c, matching threshold tau). rows = recall of each
system, then its paired difference to the ML and to the non-ML baseline.
bands are 95% percentile intervals, pointwise (per threshold, no multiplicity
correction). papers are resampled; every system and threshold uses the same draws.
"""
import json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mald.paths import OUT

SYSTEMS = [("m", "Ours, agentic", "#2a67ac", "o", "-"), ("b1", "Ours, single prompt", "#dd6b2a", "s", "-"),
           ("b1old", "ML baseline", "#75736c", "^", "-"), ("b0", "Non-ML baseline", "#a8a59c", "D", "--")]
METRIC, NBOOT = "recall_w", 10000


def counts(rows, forums, keys):
    """array (papers, thresholds, 2): numerator and denominator, summed over each threshold's cells."""
    by = {r["forum"]: r["cells"] for r in rows}
    return np.array([[np.sum([by[f].get(k, {}).get(METRIC, [0, 0]) for k in ks] or [[0, 0]], axis=0)
                      for ks in keys] for f in forums], float)


def main(split, out):
    data = {n: json.loads((OUT / split / f"eval_{n}.json").read_text()) for n, *_ in SYSTEMS}
    forums = sorted(set.intersection(*({r["forum"] for r in rows} for rows in data.values())))
    cells = sorted({k for rows in data.values() for r in rows for k in r["cells"]})
    split_keys = [tuple(map(float, k.split("|"))) for k in cells]
    idx = np.random.default_rng(0).integers(0, len(forums), (NBOOT, len(forums)))
    draws = np.zeros((NBOOT, len(forums)))  # how often each paper is in each resample
    np.add.at(draws, (np.arange(NBOOT)[:, None], idx), 1)

    fig, ax = plt.subplots(3, 2, figsize=(10, 9), sharex="col")
    for j, xlabel in enumerate(("grouping threshold", "matching threshold")):
        xs = sorted({k[j] for k in split_keys})
        keys = [[c for c, k in zip(cells, split_keys) if k[j] == x] for x in xs]
        point, boot = {}, {}
        for n, *_ in SYSTEMS:
            a = counts(data[n], forums, keys)
            point[n] = a[..., 0].sum(0) / a[..., 1].sum(0)
            boot[n] = (draws @ a[..., 0]) / (draws @ a[..., 1])
        for i, ref in enumerate((None, "b1old", "b0")):
            p = ax[i, j]
            for n, label, color, marker, ls in SYSTEMS:
                if ref and n not in ("m", "b1"):
                    continue
                y = point[n] - (point[ref] if ref else 0)
                lo, hi = np.nanquantile(boot[n] - (boot[ref] if ref else 0), [0.025, 0.975], axis=0)
                p.fill_between(xs, 100 * lo, 100 * hi, color=color, alpha=0.18, linewidth=0)
                p.plot(xs, 100 * y, color=color, marker=marker, linestyle=ls, markersize=4, label=label)
                if ref:
                    print(f"{xlabel}: {n} - {ref}: " + " ".join(
                        f"{x}:{100 * v:+.1f}[{100 * l:+.1f},{100 * h:+.1f}]" for x, v, l, h in zip(xs, y, lo, hi)))
            if ref:
                p.axhline(0, color="black", linewidth=0.8)
            p.grid(axis="y", alpha=0.3)
            p.spines[["top", "right"]].set_visible(False)
        ax[2, j].set_xlabel(xlabel)
    for i, label in enumerate(("weighted recall (%)", "minus ML baseline (points)", "minus non-ML baseline (points)")):
        ax[i, 0].set_ylabel(label)
    ax[0, 1].legend(frameon=False)
    fig.suptitle(f"95% paired bootstrap intervals, {len(forums)} papers")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main(*sys.argv[1:])
