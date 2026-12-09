"""issue table of the rollouts, and the input bundles for the llm judge.

usage: python -m mald.issues <split> <k>
  roll/<split>/m*.jsonl --> per paper, the weaknesses of all bots and rollouts
    --> bge vectors --> average-linkage clusters (cosine distance THETA, the
        value selected for the main run) --> one issue per cluster
    --> roll/<split>/issues.jsonl
        row = {forum, issues: [{id, text (most central statement), axis,
               mentions: [[bot, rollout], ...], months (share of mentions
               with effort "months")}]}
    --> roll/judge/in/<forum>.json: paper text path, real reviewer items,
        issues in a seeded random order (the judge does not see how often an
        issue was raised); roll/judge/key.json maps judge ids to issue ids.
rollouts 0 .. k-1 are used. only papers with all bots x k rollouts are
written. a rerun adds new papers.
"""
import json, random, sys

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from mald import embed, jl, roll
from mald.paths import BUILD, OUT, ROLL

THETA = 0.3
TEXT = BUILD / "text"


def table(rows):
    """issues of one paper from its review rows."""
    items = [(r["bot"], r["rollout"], w) for r in rows if not r.get("error") for w in r["weaknesses"]]
    v = embed.vecs([w["issue"] for *_, w in items])
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=THETA).fit(v).labels_
    out = []
    for c in sorted(set(lab)):
        idx = [i for i, l in enumerate(lab) if l == c]
        cen = v[idx].mean(0)
        idx.sort(key=lambda i: -float(v[i] @ cen))
        axes = [items[i][2]["axis"] for i in idx]
        out.append(dict(id=len(out), text=items[idx[0]][2]["issue"], axis=max(set(axes), key=axes.count),
                        mentions=sorted({(items[i][0], items[i][1]) for i in idx}),
                        months=float(np.mean([items[i][2]["effort"] == "months" for i in idx]))))
    return out


def bundle(fid, issues, gt):
    """judge input and the id order that unblinds it."""
    order = [x["id"] for x in issues]
    random.Random(f"roll-{fid}").shuffle(order)
    text = {x["id"]: x["text"] for x in issues}
    return dict(forum=fid, paper_text=str(TEXT / f"{fid}.txt"),
                real_items=[dict(id=i, reviewer=it["reviewer"], axis=it["axis"], text=it["text"]) for i, it in enumerate(gt["items"])],
                issues=[dict(id=j, text=text[c]) for j, c in enumerate(order)]), order


def main(split, k):
    by = {}
    for r in roll.rows(split, k):
        by.setdefault(r["forum"], []).append(r)
    path = ROLL / split / "issues.jsonl"
    done = {r["forum"] for r in jl.rows(path)}
    gts = {r["forum"]: r for r in jl.rows(OUT / f"gt_{split}.jsonl")}
    jdir = ROLL / "judge"
    (jdir / "in").mkdir(parents=True, exist_ok=True)
    (jdir / "out").mkdir(exist_ok=True)
    kp = jdir / "key.json"
    key = json.loads(kp.read_text()) if kp.exists() else {}
    with open(path, "a") as fh:
        for fid, rows in by.items():
            if fid in done or len(rows) < 6 * int(k):
                continue
            issues = table(rows)
            fh.write(json.dumps(dict(forum=fid, issues=issues)) + "\n")
            b, key[fid] = bundle(fid, issues, gts[fid])
            (jdir / "in" / f"{fid}.json").write_text(json.dumps(b, indent=1))
            print(fid, len(issues), "issues", len(b["real_items"]), "real items", flush=True)
    kp.write_text(json.dumps(key))


if __name__ == "__main__":
    main(*sys.argv[1:])
