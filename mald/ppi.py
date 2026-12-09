"""human vs llm-judge agreement, and ppi++ estimates of the judge metrics.

the human labelled the meta issues of the first 10 judged test papers with the
judge spec (valid / importance / doable / matches), blind to the judge. the
llm judge labels every judged paper. ppi++ (angelopoulos et al. 2023) combines
the two: the judge labels give the estimate, the human papers correct its bias,

    theta = lam * mean_unl(f) + mean_lab(y - lam * f)

with y the human label, f the judge label of the same unit, and lam tuned to
minimise variance (lam = 0: human-only; lam = 1: plain ppi). the human papers
are a seeded random prefix of the judged papers, so they are a random sample of
the population the metric is about, which the correction needs.

units are issues (validity, precision, ...) or real reviewer items (item recall),
pooled over papers as in mald.judge_agg. units within a paper are dependent, so
the intervals come from a bootstrap over papers (labelled and unlabelled
resampled separately; lam re-tuned in every resample).

the sheet letters were reshuffled for the human, so issues are aligned to the
judge bundles by issue text.

usage: MALD_JUDGE=<dir> python -m mald.ppi <human dir> [--dump disagree.csv]
  <human dir>: folder with one <nn>_<forum>/labels.xlsx per paper
  --> agreement tables and per-system estimates on stdout, <judge dir>/ppi.json
"""
import json, re, sys
from pathlib import Path

import numpy as np

from mald.paths import JUDGE

NBOOT, SEED = 4000, 0
VAL = {"yes", "partial", "no"}
METRICS = {  # issue-level metrics: (fields needed, label dict -> 0/1)
    "validity": (("valid",), lambda x: x["valid"] == "yes"),
    "valid_any": (("valid",), lambda x: x["valid"] != "no"),
    "hi_valid_rate": (("valid", "importance"), lambda x: x["valid"] == "yes" and x["importance"] == 3),
    "doable": (("doable",), lambda x: bool(x["doable"])),
    "precision": ((), lambda x: bool(x["matches"])),
}


def has(x, need):
    return all(x[k] is not None for k in need)


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def ids(v):
    if v is None or str(v).strip() == "":
        return []
    return sorted({int(float(t)) for t in re.split(r"[,;\s]+", str(v).strip()) if t})


def read_human(d):
    """{forum: {sheet letter: [(issue text, labels)] in rank order}} from the filled-in workbooks;
    a blank cell is None (left out per label)."""
    import openpyxl
    out = {}
    for f in sorted(Path(d).glob("*/labels.xlsx")):
        fid = f.parent.name.split("_", 1)[1]
        rows = list(openpyxl.load_workbook(f, data_only=True)["issues"].iter_rows(values_only=True))[1:]
        lab = {}
        for r in rows:
            if not r[0] or r[2] is None:
                continue
            v, imp, do = (str(x).strip().lower() if x is not None else "" for x in r[3:6])
            if v not in VAL or imp not in ("1", "2", "3") or do not in ("yes", "no"):
                print(f"{fid} {r[0]}{r[1]}: blank or bad label {r[3:6]}", file=sys.stderr)
            lab.setdefault(r[0], []).append((norm(r[2]), dict(valid=v if v in VAL else None, importance=int(imp) if imp in ("1", "2", "3") else None,
                                   doable={"yes": True, "no": False}.get(do), matches=ids(r[6]), note=r[7] or "")))
        out[fid] = lab
    return out


def read_judge(dirs):
    """{forum: {system: [(text, judge labels)]}} and {forum: n real items}, from every judge dir."""
    res, nitems = {}, {}
    for d in dirs:
        key = json.loads((d / "key.json").read_text())
        for fid, letters in key.items():
            o = d / "out" / f"{fid}.json"
            if not o.exists():
                continue
            b = json.loads((d / "in" / f"{fid}.json").read_text())
            lab = json.loads(o.read_text())
            nitems[fid] = len(b["real_items"])
            for L, s in letters.items():
                res.setdefault(fid, {})[s] = [(norm(i["text"]), x) for i, x in
                                              zip(b["systems"][L]["issues"], lab["systems"][L]["issues"])]
    return res, nitems


def kappa(a, b, cats, weights=None):
    """cohen's kappa; weights='linear' for ordinal labels."""
    k = len(cats)
    t = np.zeros((k, k))
    for x, y in zip(a, b):
        t[cats.index(x), cats.index(y)] += 1
    n = t.sum()
    if n == 0:
        return float("nan"), t
    w = np.ones((k, k)) - np.eye(k) if weights is None else np.abs(np.subtract.outer(range(k), range(k))) / (k - 1)
    e = np.outer(t.sum(1), t.sum(0)) / n
    den = (w * e).sum()
    return (float(1 - (w * t).sum() / den) if den else float("nan")), t


def agreement(pairs):
    """pairs: [(human, judge)] label dicts of the same issue; blank human labels are left out per label."""
    allpairs = pairs
    pairs = [(x, y) for x, y in pairs if has(x, ("valid", "importance", "doable"))]
    h, j = zip(*pairs)
    out = {}
    out["valid_3way"], t = kappa([x["valid"] for x in h], [x["valid"] for x in j], ["yes", "partial", "no"], "linear")
    out["valid_table(rows human yes/partial/no, cols judge)"] = t.tolist()
    out["valid_yes"] = kappa([x["valid"] == "yes" for x in h], [x["valid"] == "yes" for x in j], [True, False])[0]
    out["importance"] = kappa([x["importance"] for x in h], [x["importance"] for x in j], [1, 2, 3], "linear")[0]
    out["doable"] = kappa([x["doable"] for x in h], [bool(x["doable"]) for x in j], [True, False])[0]
    out["has_match"] = kappa([bool(x["matches"]) for x in h], [bool(x["matches"]) for x in j], [True, False])[0]
    tp = sum(len(set(x["matches"]) & set(y["matches"])) for x, y in allpairs)
    nh, nj = sum(len(x["matches"]) for x, _ in allpairs), sum(len(y["matches"]) for _, y in allpairs)
    out["match_pairs(human, judge, both)"] = [nh, nj, tp]
    out["match_f1"] = 2 * tp / (nh + nj) if nh + nj else float("nan")
    for m, (_, g) in METRICS.items():
        out[f"rate_{m}(human, judge)"] = [float(np.mean([g(x) for x in h])), float(np.mean([g(y) for y in j]))]
    out["n"] = len(allpairs)
    return out


def lam_hat(y, fl, fu):
    """power-tuning parameter of ppi++ for a mean, clipped to [0, 1]."""
    n, N = len(y), len(fu)
    f = np.concatenate([fl, fu])
    v = f.var()
    if n < 2 or N == 0 or v == 0:
        return 0.0
    return float(np.clip(np.cov(y, fl)[0, 1] / ((1 + n / N) * v), 0, 1))


def est(lab, unl, lam=None):
    """lab: per paper (y, f) arrays; unl: per paper f arrays --> (theta, lam)."""
    y = np.concatenate([a for a, _ in lab]); fl = np.concatenate([b for _, b in lab])
    fu = np.concatenate(unl) if unl else np.zeros(0)
    if lam is None:
        lam = lam_hat(y, fl, fu)
    if len(fu) == 0:
        return float(y.mean()), 0.0
    return float(lam * fu.mean() + (y - lam * fl).mean()), lam


def eff(n, h, p):
    wh, wp = h[1] - h[0], p[1] - p[0]
    return n * (wh / wp) ** 2 if wp > 0 else float("nan")


def ppi(lab, unl):
    """ppi++ estimate with paper-bootstrap 95% intervals; also human-only and judge-only for comparison."""
    rng = np.random.default_rng(SEED)
    th, lam = est(lab, unl)
    hum = float(np.concatenate([a for a, _ in lab]).mean())
    jud = float(np.concatenate([b for _, b in lab] + unl).mean())
    bs = {"ppi": [], "human": [], "judge": []}
    for _ in range(NBOOT):
        L = [lab[i] for i in rng.integers(0, len(lab), len(lab))]
        U = [unl[i] for i in rng.integers(0, len(unl), len(unl))] if unl else []
        bs["ppi"].append(est(L, U)[0])
        bs["human"].append(np.concatenate([a for a, _ in L]).mean())
        bs["judge"].append(np.concatenate([b for _, b in L] + U).mean())
    ci = {k: [float(q) for q in np.quantile(v, [0.025, 0.975])] for k, v in bs.items()}
    return dict(ppi=th, lam=lam, ppi_ci=ci["ppi"], human=hum, human_ci=ci["human"], judge=jud, judge_ci=ci["judge"],
                # how many human-labelled papers the ppi interval is worth (width ratio squared)
                eff_papers=eff(len(lab), ci["human"], ci["ppi"]),
                n_lab=len(lab), n_unl=len(unl))


def main(hdir, dump=None):
    dirs = [Path(d) for d in str(JUDGE).split(":")]
    human = read_human(hdir)
    judge, nitems = read_judge(dirs)
    systems = sorted({s for v in judge.values() for s in v})
    pairs, rows, lost = {s: [] for s in systems}, [], 0
    per = {s: {} for s in systems}  # forum -> list of (human or None, judge)
    for fid, bys in judge.items():
        for s, iss in bys.items():
            # the sheet letter of this system: the one with the most shared issue texts
            hs = human.get(fid, {})
            L = max(hs, key=lambda L: len({t for t, _ in hs[L]} & {t for t, _ in iss}), default=None)
            hl = hs.get(L, [])
            for k, (text, j) in enumerate(iss):
                h = hl[k][1] if k < len(hl) and hl[k][0] == text else None
                if fid in human and h is None:
                    lost += 1
                per[s].setdefault(fid, []).append((h, j))
                if h:
                    pairs[s].append((h, j))
                    if dump and (h["valid"] != j["valid"] or set(h["matches"]) != set(j["matches"])):
                        rows.append([fid, s, text[:300], h["valid"], j["valid"], h["importance"], j["importance"],
                                     h["doable"], j["doable"], h["matches"], j["matches"], h["note"]])
    print(f"papers: {len(judge)} judged, {len(set(human) & set(judge))} with human labels; "
          f"{lost} human-paper issues not aligned", file=sys.stderr)
    res = {"agreement": {"all": agreement([p for s in systems for p in pairs[s]])}}
    res["agreement"].update({s: agreement(pairs[s]) for s in systems if pairs[s]})
    res["estimates"] = {}
    for s in systems:
        r = {}
        # labelled papers: every issue aligned to a human row (else the paper is left out entirely)
        lab_f = [f for f in per[s] if f in human and per[s][f] and all(h for h, _ in per[s][f])]
        unl_f = [f for f in per[s] if f not in human and per[s][f]]
        for m, (need, g) in METRICS.items():
            lab = [(np.array([g(h) for h, j in per[s][f] if has(h, need)], float),
                    np.array([g(j) for h, j in per[s][f] if has(h, need)], float)) for f in lab_f]
            lab = [p for p in lab if len(p[0])]
            unl = [np.array([g(j) for _, j in per[s][f]], float) for f in unl_f]
            if lab:
                r[m] = ppi(lab, unl)
        # item recall: unit = real item; covered if some issue of the system matches it
        def cov(f, side):
            hit = {k for h, j in per[s][f] for k in (h if side == 0 else j)["matches"]}
            return np.array([i in hit for i in range(nitems[f])], float)
        lab = [(cov(f, 0), cov(f, 1)) for f in lab_f]
        unl = [cov(f, 1) for f in unl_f]
        if lab:
            r["item_recall"] = ppi(lab, unl)
        res["estimates"][s] = r
    res["paired"] = paired(per, human, nitems, systems)
    (dirs[0] / "ppi.json").write_text(json.dumps(res, indent=1, default=float))
    report(res)
    if dump:
        import csv
        with open(dump, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["forum", "system", "issue", "valid_h", "valid_j", "imp_h", "imp_j", "doable_h", "doable_j",
                        "matches_h", "matches_j", "human_note"])
            w.writerows(rows)


def counts(rows, side, metric, nitems):
    """(numerator, denominator) of a pooled metric on one paper, from the human (side 0) or judge (1) labels."""
    if metric == "item_recall":
        hit = {k for x in rows for k in x[side]["matches"]}
        return len(hit & set(range(nitems))), nitems
    need, g = METRICS[metric]
    xs = [x[side] for x in rows if side == 1 or has(x[0], need)]
    return sum(g(x) for x in xs), len(xs)


def paired(per, human, nitems, systems):
    """differences between systems, paired bootstrap over papers: human labels on the human papers,
    judge labels on the same papers and on all judged papers."""
    rng = np.random.default_rng(SEED)
    out = {}
    for a in systems:
        for b in systems:
            if a >= b:
                continue
            for side, name, fids in ((0, "human", sorted(f for f in human if f in per[a] and f in per[b])),
                                     (1, "judge_on_human_papers", sorted(f for f in human if f in per[a] and f in per[b])),
                                     (1, "judge_all", sorted(set(per[a]) & set(per[b])))):
                if side == 0:
                    fids = [f for f in fids if all(h for h, _ in per[a][f] + per[b][f])]
                idx = rng.integers(0, len(fids), (NBOOT, len(fids)))
                for m in list(METRICS) + ["item_recall"]:
                    ca = np.array([counts(per[a][f], side, m, nitems[f]) for f in fids], float)
                    cb = np.array([counts(per[b][f], side, m, nitems[f]) for f in fids], float)
                    d0 = ca[:, 0].sum() / ca[:, 1].sum() - cb[:, 0].sum() / cb[:, 1].sum()
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ds = ca[idx, 0].sum(1) / ca[idx, 1].sum(1) - cb[idx, 0].sum(1) / cb[idx, 1].sum(1)
                    out[f"{a}-{b}|{name}|{m}"] = dict(diff=float(d0), ci=[float(q) for q in np.nanquantile(ds, [0.025, 0.975])],
                                                     n_papers=len(fids))
    return out


def report(res):
    f = lambda x: f"{x:.2f}"
    print("agreement (cohen's kappa; linear weights for valid_3way and importance)")
    print("system".ljust(10) + "".join(k.rjust(11) for k in ("n", "valid3", "valid_yes", "importance", "doable", "has_match", "match_f1")))
    for s, a in res["agreement"].items():
        print(s.ljust(10) + str(a["n"]).rjust(11) + "".join(f(a[k]).rjust(11) for k in
                                                           ("valid_3way", "valid_yes", "importance", "doable", "has_match", "match_f1")))
    print("\nestimates: human only | judge only (biased) | ppi++  [95% paper bootstrap]; lam; worth n human papers")
    for s, r in res["estimates"].items():
        for m, e in r.items():
            print(f"{s:10}{m:14} {f(e['human'])} [{f(e['human_ci'][0])},{f(e['human_ci'][1])}] | "
                  f"{f(e['judge'])} [{f(e['judge_ci'][0])},{f(e['judge_ci'][1])}] | "
                  f"{f(e['ppi'])} [{f(e['ppi_ci'][0])},{f(e['ppi_ci'][1])}]  lam {f(e['lam'])}  "
                  f"~{e['eff_papers']:.0f} (lab {e['n_lab']}, unl {e['n_unl']})")


if __name__ == "__main__":
    a = sys.argv[1:]
    dump = a[a.index("--dump") + 1] if "--dump" in a else None
    main(a[0], dump)
