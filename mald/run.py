"""run one system config on a held-out split.

usage: python -m mald.run <split> <n|all> <name> <system> '<json kwargs>'
  --> out/<split>/<name>.jsonl, one record per paper. a rerun skips the
  papers that are already in the file.
papers: the first n of a seeded shuffle of the split, so all configs of a
split get the same papers.
"""
import json, random, sys, time, traceback

from mald import data, jl, systems
from mald import paths
from mald.paths import OUT
YEAR = {"test": 2023, "val": 2022}
# new splits: target venue, its deadline and the build that holds the split and its pool.
TARGET = {"test27": dict(venue="ICLR.cc/2027/Conference", deadline="2026-09-26T11:59:00+00:00", build=paths.BUILD27),
          "test_corl": dict(venue="robot-learning.org/CoRL/2022/Conference", deadline="2022-05-20T00:00:00+00:00",
                            build=paths.BUILD_CU),
          "test_uai": dict(venue="auai.org/UAI/2022/Conference", deadline="2022-02-26T11:59:00+00:00",
                           build=paths.BUILD_CU)}


def papers(split, n):
    if split in TARGET:
        ids = data.ids(f"{split}.txt")
        return ids if n == "all" else ids[: int(n)]
    f, _ = data.held(split)
    ids = sorted(f["forum"].to_list())
    random.Random(718).shuffle(ids)
    return ids if n == "all" else ids[: int(n)]


def main(split, n, name, system, kw="{}"):
    kw = json.loads(kw)
    if split in TARGET and data.BUILD != TARGET[split]["build"]:
        sys.exit(f"MALD_BUILD must be {TARGET[split]['build']} for {split}, is {data.BUILD}")
    path = OUT / split / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["forum"] for r in jl.repair(path)} if path.exists() else set()
    fn = getattr(systems, system)
    with open(path, "a") as fh:
        for fid in papers(split, n):
            if fid in done:
                continue
            t = time.time()
            try:
                rec = fn(fid, YEAR.get(split, split), **kw)
            except Exception:
                traceback.print_exc()
                continue
            rec.update(forum=fid, system=name, kw=kw, secs=time.time() - t)
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            print(name, fid, f"{rec['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
