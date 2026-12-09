"""build the corl 2022 and uai 2022 test splits from casimir only (build_cu).

usage: python -m mald.buildcu
  casimir notes --> mald.build.notes (extended rubric: uai fields, corl labels)
  --> rows of corl 2021/2022 and uai 2022, axes scaled per venue-year
  test_corl / test_uai = forums of the venue in casimir small_test with v1 text
    (mald.build.v1_text, as for the legacy test split)
  pool_<split> = legacy-build forums + corl 2021 whose venue was public before
    the cutoff, minus forums of the test venue-year and earlier versions of the
    test papers (mald.resub)
  public(venue) = latest cdate of any review of that venue
--> paths.BUILD_CU/{forums,reviews,comments}.parquet, text/, <split>.txt,
    pool_<split>.txt, comeback_<split>.txt (empty), resub_pairs.parquet,
    build_report.json
"""
import collections as C, json
from datetime import datetime, timezone

import polars as pl

from mald import build, paths, raw, resub, rubric

ROOT = paths.CASIMIR
OUT = paths.BUILD_CU
NEW = {"robot-learning.org/CoRL/2021/Conference", "robot-learning.org/CoRL/2022/Conference",
       "auai.org/UAI/2022/Conference"}
# cutoff: uai official deadline (call for papers, 25 feb 2022 aoe); corl site is gone, so the earliest
# first-version date in casimir (2022-05-20), which is before the real deadline (stricter pool)
SPLITS = {"test_corl": ("robot-learning.org/CoRL/2022/Conference", datetime(2022, 5, 20, tzinfo=timezone.utc)),
          "test_uai": ("auai.org/UAI/2022/Conference", datetime(2022, 2, 26, 11, 59, tzinfo=timezone.utc))}


def ms(d):
    return int(d.timestamp() * 1000)


def main():
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    build.TEXT_KEYS = raw.KEYS  # uai / corl text fields; set in this process only
    revs, coms, decs = build.notes(ROOT)
    info, vdate = build.meta(ROOT)
    revs = [r for r in revs if r["venue"] in NEW]
    rng = rubric.ranges((r["venue"], {a: r[f"raw_{a}"] for a in rubric.AXES}) for r in revs)
    revs = [r | rubric.scale(r["venue"], {a: r[f"raw_{a}"] for a in rubric.AXES}, rng) for r in revs]
    coms = [c for c in coms if c["venue"] in NEW]
    fven = {r["forum"]: r["venue"] for r in revs}
    small = {m["id_forum"]: m["references"] for m in build.jread(ROOT / "mapping_small_test.jsonl")}

    tests = {s: sorted(f for f, v in fven.items() if v == venue and f in small) for s, (venue, _) in SPLITS.items()}
    v1 = {f: min(small[f], key=lambda x: int(vdate.get(x) or 9e15)) for fs in tests.values() for f in fs}
    by_v1 = C.defaultdict(list)
    inv = {v: f for f, v in v1.items()}
    for p in build.jread(ROOT / "article_pairs_small_test.jsonl"):
        if p["id_version_1"] in inv:
            by_v1[p["id_version_1"]].append(p)
    has = set()
    for f, v in v1.items():
        t = build.v1_text(by_v1.get(v, []), v)
        if len(t) > 2000:
            (OUT / "text" / f"{f}.txt").write_text(t)
            has.add(f)

    split_of = {f: s for s, fs in tests.items() for f in fs}
    nf = pl.DataFrame([dict(forum=f, venue=v, year=int(v.split("/")[2]), title=info.get(f, {}).get("title", ""),
                            abstract=info.get(f, {}).get("abstract", ""),
                            authors=[str(a) for a in info.get(f, {}).get("authors", [])],
                            decision=decs.get(f, ""), accepted=decs.get(f, "").lower().startswith("accept"),
                            split=split_of.get(f, "pool"), has_text=f in has, v1=v1.get(f))
                       for f, v in fven.items()], infer_schema_length=None)
    lf, lr, lc = (pl.read_parquet(paths.BUILD / f"{t}.parquet") for t in ("forums", "reviews", "comments"))
    lf = lf.with_columns(pl.lit("pool").alias("split"), pl.lit(False).alias("has_text"))
    lr, lc = lr.with_columns(pl.lit("pool").alias("split")), lc.with_columns(pl.lit("pool").alias("split"))
    sp = pl.DataFrame(dict(forum=list(split_of), split=list(split_of.values())))
    nr = pl.DataFrame(revs, infer_schema_length=None).join(sp, on="forum", how="left").with_columns(
        pl.col("split").fill_null("pool"))
    nc = pl.DataFrame(coms, infer_schema_length=None).join(sp, on="forum", how="left").with_columns(
        pl.col("split").fill_null("pool"))
    forums = pl.concat([lf, nf], how="diagonal_relaxed")
    reviews = pl.concat([lr, nr], how="diagonal_relaxed")
    comments = pl.concat([lc, nc], how="diagonal_relaxed")
    forums.write_parquet(OUT / "forums.parquet")
    reviews.write_parquet(OUT / "reviews.parquet")
    comments.write_parquet(OUT / "comments.parquet")

    public = dict(reviews.group_by("venue").agg(pl.col("cdate").max()).iter_rows())
    rep = dict(ranges={f"{v}|{a}": r for (v, a), r in rng.items()}, splits={}, cutoffs={})
    allpairs = []
    for s, (venue, cut) in SPLITS.items():
        ids = [f for f in tests[s] if f in has]
        held = forums.filter(pl.col("forum").is_in(ids)).select("forum", "venue", "title", "abstract")
        cand = forums.filter((pl.col("venue") != venue) & pl.col("venue").replace_strict(public, default=None)
                             .lt(ms(cut))).select("forum", "venue", "title", "abstract")
        pr = resub.pairs(held, cand)
        allpairs.append(pr)
        pool = sorted(set(cand["forum"].to_list()) - set(pr["earlier_forum"].to_list()))
        (OUT / f"{s}.txt").write_text("\n".join(ids) + "\n")
        (OUT / f"pool_{s}.txt").write_text("\n".join(pool) + "\n")
        (OUT / f"comeback_{s}.txt").write_text("")
        late = sum(public[v] >= ms(cut) for v in set(forums.filter(pl.col("forum").is_in(pool))["venue"].to_list()))
        rep["splits"][s] = dict(venue=venue, cutoff=cut.isoformat(), n_test=len(ids), n_small=len(tests[s]),
                                n_pool=len(pool), resub_removed=pr.height, time_order_violations=late,
                                reviews_per_test=reviews.filter(pl.col("forum").is_in(ids)).group_by("forum")
                                .len()["len"].to_list())
    pl.concat(allpairs).write_parquet(OUT / "resub_pairs.parquet")
    (OUT / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["splits"], indent=1))


if __name__ == "__main__":
    main()
