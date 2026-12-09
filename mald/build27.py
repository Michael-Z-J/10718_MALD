"""build the tables of the new test splits (build27). test27 only for now.

usage: python -m mald.build27 [test27]
inputs:
  paths.BUILD/*.parquet                    legacy tables (read only)
  paths.RAW/ICLR.cc_2027_Conference/forums.jsonl, paths.RAW/comeback_b/forums.jsonl
  paths.RAW/sample/: test27.txt, resub_pairs.parquet, strata/share json, source.jsonl
  paths.BUILD27/text/<forum>.txt           (mald.pdftext of the arxiv v1 pdfs)
steps:
  legacy forums, reviews, comments --> split "pool" (every casimir forum with an
    overall score; all public before the 2027 deadline)
  iclr 2027 sample --> mald.raw.rows --> rubric scaling with the range of all
    scraped 2027 reviews --> split "test27"
  comeback step b --> mald.raw.rows --> per-venue scaling --> split "comeback"
  pool_test27.txt = pool minus the earlier forums of the sample (resub pairs)
  comeback_test27.txt = comeback minus those earlier forums
  --> paths.BUILD27/{forums,reviews,comments}.parquet, pool/comeback/split id
      files, strata/share/contam json, build_report.json
"""
import json, shutil, sys
from datetime import datetime, timezone

import polars as pl

from mald import paths, raw, rubric

OUT = paths.BUILD27
V27 = "ICLR.cc/2027/Conference"
DEADLINE = datetime(2026, 9, 26, 11, 59, tzinfo=timezone.utc)
# training cutoff (or release date as upper bound) of each model, from the hugging face model cards
# (gemma: pre-training "january 2025"; nemotron: post-training "may 2026"; qwen, glimmer: release date)
CUTOFFS = {"gemma": "2025-02-01", "nemotron": "2026-06-01", "qwen": "2026-08-17", "glimmer": "2026-08-10"}


def jl(p):
    with open(p) as f:
        for line in f:
            yield json.loads(line)


def scaled(revs):
    """review rows --> rows with [0, 1] axes, range per venue over these rows."""
    rng = rubric.ranges((r["venue"], {a: r[f"raw_{a}"] for a in rubric.AXES}) for r in revs)
    return [r | rubric.scale(r["venue"], {a: r[f"raw_{a}"] for a in rubric.AXES}, rng) for r in revs], rng


def parse(path, keep=None):
    """raw records --> forum rows, review rows, comment rows, review keys seen."""
    fs, rs, cs, keys = [], [], [], set()
    for rec in jl(path):
        if keep is not None and rec["forum"] not in keep:
            continue
        rv, cm, dec, _, info, last = raw.rows(rec)
        for n in rec.get("replies") or []:
            if raw.kind(n) == "Official_Review":
                keys |= set(n.get("content") or {})
        fs.append(dict(forum=rec["forum"], venue=rec["venue"], year=int(rec["venue"].split("/")[1]),
                       title=info["title"], abstract=info["abstract"], authors=[str(a) for a in info["authors"]],
                       decision=dec, accepted=dec.lower().startswith("accept") if dec else None, public=last))
        rs += rv
        cs += cm
    return fs, rs, cs, keys


def frame(rows, schema):
    return pl.DataFrame(rows, schema_overrides=schema, infer_schema_length=None)


def main(split="test27"):
    smp = paths.RAW / "sample"
    ids = (smp / f"{split}.txt").read_text().split()
    pairs = pl.read_parquet(smp / "resub_pairs.parquet")
    prior = set(pairs.filter(pl.col("forum").is_in(ids))["earlier_forum"].to_list())
    OUT.mkdir(exist_ok=True)
    (OUT / "text").mkdir(exist_ok=True)

    lf, lr, lc = (pl.read_parquet(paths.BUILD / f"{t}.parquet") for t in ("forums", "reviews", "comments"))
    lf = lf.with_columns(pl.lit("pool").alias("split"), pl.lit(False).alias("has_text"))
    lr, lc = lr.with_columns(pl.lit("pool").alias("split")), lc.with_columns(pl.lit("pool").alias("split"))

    # all scraped 2027 reviews give the scaling range; the sample gives the rows
    _, r27all, _, keys27 = parse(paths.RAW / V27.replace("/", "_") / "forums.jsonl")
    _, rng27 = scaled(r27all)
    f27, r27, c27, _ = parse(paths.RAW / V27.replace("/", "_") / "forums.jsonl", set(ids))
    r27 = [r | rubric.scale(r["venue"], {a: r[f"raw_{a}"] for a in rubric.AXES}, rng27) for r in r27]
    fcb, rcb, ccb, _ = parse(paths.RAW / "comeback_b" / "forums.jsonl")
    rcb, rngcb = scaled(rcb)

    has = {f for f in ids if (OUT / "text" / f"{f}.txt").exists() and (OUT / "text" / f"{f}.txt").stat().st_size > 2000}
    tf = frame([r | dict(split=split, has_text=r["forum"] in has) for r in f27], None)
    cf = frame([r | dict(split="comeback", has_text=False) for r in fcb], None)
    forums = pl.concat([lf, tf, cf], how="diagonal_relaxed")
    reviews = pl.concat([lr, frame([r | dict(split=split) for r in r27], None),
                         frame([r | dict(split="comeback") for r in rcb], None)], how="diagonal_relaxed")
    comments = pl.concat([lc, frame([r | dict(split=split) for r in c27], None),
                          frame([r | dict(split="comeback") for r in ccb], None)], how="diagonal_relaxed")
    forums.write_parquet(OUT / "forums.parquet")
    reviews.write_parquet(OUT / "reviews.parquet")
    comments.write_parquet(OUT / "comments.parquet")

    pool = [f for f in lf["forum"].to_list() if f not in prior]
    cb = [f for f in cf["forum"].to_list() if f not in prior]
    (OUT / f"{split}.txt").write_text("\n".join(ids) + "\n")
    (OUT / f"pool_{split}.txt").write_text("\n".join(pool) + "\n")
    (OUT / f"comeback_{split}.txt").write_text("\n".join(cb) + "\n")
    pairs.filter(pl.col("forum").is_in(ids)).write_parquet(OUT / "resub_pairs.parquet")
    for name in (f"strata_{split}.json", f"share_{split}.json"):
        shutil.copy(smp / name, OUT / name)

    # time order: latest note of every pool / comeback forum before the deadline
    dl = int(DEADLINE.timestamp() * 1000)
    late = (reviews.filter(pl.col("forum").is_in(pool + cb)).group_by("forum").agg(pl.col("cdate").max())
            .filter(pl.col("cdate") >= dl).height)
    src = {r["forum"]: r for r in jl(smp / "source.jsonl")}
    contam = {f: [m for m, c in CUTOFFS.items() if src[f]["published"] < c] for f in ids if f in src}
    (OUT / "contam.json").write_text(json.dumps(contam))
    fetched = max(json.loads(l).get("fetched_at", "") for l in open(paths.RAW / V27.replace("/", "_") / "forums.jsonl"))
    rep = dict(
        counts={s: forums.filter(pl.col("split") == s).height for s in ("pool", split, "comeback")},
        reviews={s: reviews.filter(pl.col("split") == s).height for s in ("pool", split, "comeback")},
        pool_after_resub=len(pool), comeback_after_resub=len(cb), resub_removed=len(prior),
        texts=len(has), ranges={f"{v}|{a}": r for (v, a), r in (rng27 | rngcb).items()},
        time_order_violations={split: late}, pdf_after_cutoff={split: sum(
            datetime.fromisoformat(src[f]["published"].replace("Z", "+00:00")) >= DEADLINE for f in ids if f in src)},
        replacements={split: []}, iclr27_frozen_at=fetched, iclr27_review_keys=sorted(keys27),
        model_cutoffs=[dict(model=m, cutoff=c) for m, c in CUTOFFS.items()], first_round_reviews=0,
        strata=json.loads((smp / f"strata_{split}.json").read_text()) and
        dict(pl.Series(list(json.loads((smp / f"strata_{split}.json").read_text()).values())).value_counts().iter_rows()))
    (OUT / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("ranges", "iclr27_review_keys")}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
