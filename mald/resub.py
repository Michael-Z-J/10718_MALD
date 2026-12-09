"""resubmission pairs: a held-out paper and an earlier openreview forum of it.

held, earlier: polars frames with forum, venue, title, abstract
--> title match (mald.build.norm_title) or tf-idf abstract cosine >= THR
    (tf-idf fit on held + earlier abstracts, as in mald.build)
--> frame forum, earlier_forum, how ("title" | "abstract"), sim
a forum never matches itself or a forum of its own venue-year.
"""
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from mald.build import norm_title

THR = 0.8
CHUNK = 500


def pairs(held, earlier):
    earlier = earlier.filter(~pl.col("forum").is_in(held["forum"].to_list()))
    out = []
    by_t = {}
    for f, v, t in zip(earlier["forum"], earlier["venue"], earlier["title"]):
        by_t.setdefault(norm_title(t), []).append((f, v))
    for f, v, t in zip(held["forum"], held["venue"], held["title"]):
        out += [dict(forum=f, earlier_forum=e, how="title", sim=1.0) for e, ev in by_t.get(norm_title(t), []) if ev != v]
    docs = held["abstract"].fill_null("").to_list() + earlier["abstract"].fill_null("").to_list()
    vec = TfidfVectorizer(stop_words="english", min_df=2).fit(docs)
    hv = vec.transform(held["abstract"].fill_null("").to_list())
    et = vec.transform(earlier["abstract"].fill_null("").to_list()).T.tocsc()
    ev, ef, hf, hven = earlier["venue"].to_list(), earlier["forum"].to_list(), held["forum"].to_list(), held["venue"].to_list()
    for a in range(0, hv.shape[0], CHUNK):  # chunks keep the dense-ish product small
        sim = (hv[a:a + CHUNK] @ et).tocoo()
        keep = sim.data >= THR
        for i, j, s in zip(sim.row[keep], sim.col[keep], sim.data[keep]):
            if ev[j] != hven[a + i]:
                out.append(dict(forum=hf[a + i], earlier_forum=ef[j], how="abstract", sim=float(s)))
    df = pl.DataFrame(out, schema=dict(forum=pl.Utf8, earlier_forum=pl.Utf8, how=pl.Utf8, sim=pl.Float64))
    return df.sort("sim", descending=True).unique(["forum", "earlier_forum"], keep="first").sort("forum")
