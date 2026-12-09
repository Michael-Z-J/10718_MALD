"""seeded test sample of iclr 2027, stratified by detected prior version.

usage: python -m mald.sample test27 [n_per_stratum]
  paths.RAW/ICLR.cc_2027_Conference/forums.jsonl            (mald.fetch venue)
  paths.RAW/ICLR.cc_202{4,5,6}_Conference/forums.jsonl + paths.BUILD/forums.parquet (earlier forums)
--> eligible = not withdrawn and >= 3 reviews (mald.raw.rows)
--> resub.pairs(eligible, earlier) --> stratum "prior" | "none"
--> per stratum: seeded order (718); walk it, mald.arxiv.search the title
    before the deadline; keep a forum when its first hit has v1 before the
    deadline and its v1 pdf downloads; stop at n per stratum
--> paths.RAW/sample/: test27.txt (kept, in order), test27_order.json (walked
    forums with the reason they were skipped), resub_pairs.parquet,
    strata_test27.json, share_test27.json {k, n}, pdf/<forum>.pdf, source.jsonl
"""
import json, random, sys

import polars as pl

from mald import arxiv, paths, raw, resub

DEADLINE = "2026-09-26T11:59:00+00:00"
EARLIER = ["ICLR.cc/2024/Conference", "ICLR.cc/2025/Conference", "ICLR.cc/2026/Conference"]
SEED = 718


def slug(v):
    return v.replace("/", "_")


def forums(venue, with_reviews=True):
    """forums.jsonl of a venue --> frame forum, venue, title, abstract, n_rev, withdrawn."""
    out = []
    with open(paths.RAW / slug(venue) / "forums.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            rv, _, _, _, info, _ = raw.rows(rec) if with_reviews else ([], None, None, None, raw.rows(rec)[4], None)
            out.append(dict(forum=rec["forum"], venue=venue, title=info["title"], abstract=info["abstract"],
                            n_rev=len(rv), withdrawn=info["withdrawn"]))
    return pl.DataFrame(out)


def earlier():
    leg = pl.read_parquet(paths.BUILD / "forums.parquet").select("forum", "venue", "title", "abstract")
    new = [forums(v, False).select("forum", "venue", "title", "abstract") for v in EARLIER
           if (paths.RAW / slug(v) / "forums.jsonl").exists()]
    return pl.concat([leg] + new)


def walk(ids, titles, n, pdf_dir, log):
    """seeded order --> first n forums with a v1 arxiv pdf before the deadline."""
    keep = []
    for f in ids:
        if len(keep) == n:
            break
        hits = arxiv.search(titles[f], DEADLINE)
        first = hits[0] if hits else None
        if not first or arxiv.when(first["published"]) >= arxiv.when(DEADLINE):
            log[f] = "no arxiv v1 before deadline"
            continue
        arxiv.pdf(first["id"], pdf_dir / f"{f}.pdf")
        log[f] = "kept"
        keep.append(dict(forum=f, arxiv_id=first["id"], published=first["published"]))
    return keep


def main(split="test27", n="20"):
    n = int(n)
    out = paths.RAW / "sample"
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    f27 = forums("ICLR.cc/2027/Conference")
    elig = f27.filter(~pl.col("withdrawn") & (pl.col("n_rev") >= 3))
    pr = resub.pairs(elig, earlier())
    pr.write_parquet(out / "resub_pairs.parquet")
    prior = set(pr["forum"].to_list())
    strata = {f: ("prior" if f in prior else "none") for f in elig["forum"]}
    titles = dict(zip(elig["forum"], elig["title"]))
    log, kept = {}, []
    for s in ("prior", "none"):
        ids = sorted(f for f, x in strata.items() if x == s)
        random.Random(SEED).shuffle(ids)
        got = walk(ids, titles, n, out / "pdf", log)
        kept += [g | dict(stratum=s) for g in got]
        print(s, len(ids), "eligible,", len(got), "kept", flush=True)
    (out / f"{split}.txt").write_text("\n".join(k["forum"] for k in kept) + "\n")
    (out / f"{split}_order.json").write_text(json.dumps(log, indent=0))
    (out / "source.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept))
    (out / f"strata_{split}.json").write_text(json.dumps({k["forum"]: k["stratum"] for k in kept}))
    (out / f"share_{split}.json").write_text(json.dumps(dict(k=len(prior & set(strata)), n=len(strata))))
    print("eligible", len(strata), "prior", len(prior & set(strata)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
