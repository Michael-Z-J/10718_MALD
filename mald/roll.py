"""repeated rollouts of the selected panel, with the reviewer personas fixed.

usage: python -m mald.roll <split> <n|all> <k> [workers] [fwd|rev]
  rev: last paper first, so that two nodes can share one paper list.
  out/<split>/m.jsonl gives the persona of each bot (mode, exemplar review id)
    --> the prompt of the main run for that bot
    --> k samples, llm seed 100 * rollout + bot
    --> roll/<split>/m.jsonl, one row per (forum, bot, rollout).
a rerun adds only the missing rows. rollout 0 has the seed of the main run,
so the llm cache returns the review of the main run, with the confidence
that the main record does not keep.

row = {forum, bot, rollout, seed, mode, exemplar, form (scores on the form
       scale), scores (in [0, 1]), confidence (1-5), weaknesses, cached, usage}
"""
import json, os, sys, threading, traceback
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import polars as pl

from mald import data, jl, llm, prompts as P, run, systems
from mald.paths import ROLL

MODEL, TEMP, MAXTOK = "gemma", 0.7, 3000
# variant (MALD_CONF_SCALE=1): the header also defines the confidence scale of the iclr form.
SCALE = os.environ.get("MALD_CONF_SCALE", "") not in ("", "0")
CONF = """

Confidence (1-5, ICLR scale): 1 you are unable to assess this paper; 2 you are willing to defend your assessment, but it is quite likely that you did not understand central parts of the paper; 3 you are fairly confident, but you did not check the math and other details carefully; 4 you are confident, but not absolutely certain; 5 you are absolutely certain, you are very familiar with the related work and you checked the details carefully."""


@cache
def text(forum):
    return systems.paper(forum, MODEL)


def messages(forum, i, bot, rev):
    """prompt of bot i in the main run (same construction as systems.panel)."""
    r = rev.get(bot["exemplar"])
    if bot["mode"] == "reb":
        r = r | {"followup": systems._followups()[(r["forum"], r["sig"])]}
    return [{"role": "system", "content": P.HEADER + (CONF if SCALE else "")},
            {"role": "user", "content": P.REVIEWER.format(i=i + 1, paper=text(forum), persona=systems.persona(bot["mode"], r))}]


def rows(split, k):
    """pooled rows of all nodes (roll/<split>/m*.jsonl), rollouts 0 .. k-1.

    a node writes m.jsonl on its own disk and copies it to the shared
    directory as m.<tag>.jsonl. one row is kept per (forum, bot, rollout).
    """
    out = {}
    for p in sorted((ROLL / split).glob("m*.jsonl")):
        for r in jl.rows(p):
            if r["rollout"] < int(k):
                out.setdefault((r["forum"], r["bot"], r["rollout"]), r)
    return list(out.values())


def main(split, n, k, workers=4, order="fwd"):
    k, workers = int(k), int(workers)
    recs = {r["forum"]: r for r in jl.rows(run.OUT / split / "m.jsonl")}
    path = ROLL / split / "m.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["forum"], r["bot"], r["rollout"]) for r in rows(split, k)}
    ids = [b["exemplar"] for r in recs.values() for b in r["panel"] if b["exemplar"]]
    rev = {r["id"]: r for r in data.reviews().filter(pl.col("id").is_in(ids)).iter_rows(named=True)}
    lock = threading.Lock()
    fh = open(path, "a")

    def task(job):
        fid, i = job
        bot = recs[fid]["panel"][i]
        try:
            msg = messages(fid, i, bot, rev)
            for j in range(k):
                if (fid, i, j) in done:
                    continue
                seed = 100 * j + i
                key = llm.key(MODEL, msg, P.REVIEW, TEMP, seed, MAXTOK)
                hit = (llm.CACHE / MODEL / key[:2] / f"{key}.json").exists()
                out, u = llm.chat(MODEL, msg, P.REVIEW, temp=TEMP, seed=seed, max_tokens=MAXTOK, tag=f"roll-{bot['mode']}")
                row = dict(forum=fid, bot=i, rollout=j, seed=seed, mode=bot["mode"], exemplar=bot["exemplar"],
                           cached=hit, usage=u)
                if "_error" in out:
                    row["error"] = True
                else:
                    row |= dict(form=out["scores"], scores=systems.norm(out["scores"]), confidence=out["confidence"],
                                weaknesses=out["weaknesses"])
                with lock:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
        except Exception:
            traceback.print_exc()
        print(fid, i, flush=True)

    jobs = [(f, i) for f in run.papers(split, n) if f in recs for i in range(len(recs[f]["panel"]))]
    if order == "rev":
        jobs.reverse()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(task, jobs))


if __name__ == "__main__":
    main(*sys.argv[1:])
