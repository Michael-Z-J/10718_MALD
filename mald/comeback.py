"""comeback papers: select (step a) and convert (step b).

definition: accepted, and mean initial rating <= midpoint of the observed
rating range of the venue-year (inclusive).

step a: forums.jsonl --> candidates --> cap sample --> (edits) initial --> pick
step b: comeback_papers.json --> one openreview-v2-like record per forum

usage (step b): python -m mald.comeback SRC_JSON [OUT_JSONL]
  OUT_JSONL defaults to paths.RAW/comeback_b/forums.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from mald.paths import RAW
from mald.rubric import num

ROOT = RAW / "comeback_b" / "forums.jsonl"
CAP, SEED = 250, 718


def val(x):
    """v2 {"value": v} or v1 plain v --> v."""
    return x["value"] if isinstance(x, dict) and "value" in x else x


def lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def kind(note):
    """invitation tail of a note: Official_Review, Decision, ..."""
    inv = note.get("invitations") or [note.get("invitation", "")]
    return inv[0].rsplit("/", 1)[-1]


def accepted(rec):
    """a decision reply that says accept and not reject."""
    ds = [str(val(r["content"].get("decision", ""))).lower() for r in rec["replies"] if kind(r) == "Decision"]
    return any("accept" in d and "reject" not in d for d in ds)


def ratings(rec):
    """final rating of each review reply of one forum."""
    rs = [num(val(r["content"].get("rating", val(r["content"].get("recommendation"))))) for r in rec["replies"] if kind(r) == "Official_Review"]
    return [x for x in rs if x is not None]


def candidates(forums_jsonl, casimir_ids):
    """forums.jsonl --> accepted forums not in casimir --> candidates.txt (next to input)."""
    out = [r["forum"] for r in lines(forums_jsonl) if accepted(r) and r["forum"] not in set(casimir_ids)]
    Path(forums_jsonl).parent.joinpath("comeback_candidates.txt").write_text("\n".join(out) + "\n")
    print(len(out))
    return out


def sample(cost, cap=CAP, seed=SEED):
    """{forum: edit requests} --> seeded shuffle, keep forums while the running total <= cap."""
    order = sorted(cost)
    random.Random(seed).shuffle(order)
    out, tot = [], 0
    for f in order:
        if tot + cost[f] <= cap:
            out.append(f)
            tot += cost[f]
    return out


def initial(edits_jsonl):
    """edit rows {forum, note, cdate, content} --> {forum: mean rating of each review's earliest edit}."""
    first = {}
    for e in lines(edits_jsonl):
        r = num(val(e["content"].get("rating")))
        k = (e["forum"], e["note"])
        if r is not None and (k not in first or e["cdate"] < first[k][0]):
            first[k] = (e["cdate"], r)
    by = {}
    for (f, _), (_, r) in first.items():
        by.setdefault(f, []).append(r)
    return {f: sum(v) / len(v) for f, v in by.items()}


def pick(init, lo, hi):
    """{forum: initial mean} and observed range --> forums with mean <= (lo + hi) / 2."""
    return [f for f, m in init.items() if m <= (lo + hi) / 2]


def note(nid, forum, reply, sig, inv, content, venue):
    """one v2-shaped note; content values wrapped as {"value": x}."""
    return dict(id=nid, forum=forum, replyto=reply, signatures=[sig], cdate=0,
                invitations=[f"{venue}/-/{inv}"], content={k: {"value": v} for k, v in content.items()})


def convert1(p):
    """one comeback paper --> {forum, venue, api: 2, submission, replies}.

    review -> Official_Review (id cb:forum:reviewer, signature = reviewer);
    comment -> Official_Comment (signature = author; reviewer comments share the review's);
    decision -> Decision note. text keys follow the iclr review form.
    """
    f, v = p["forum_id"], p["venue"]
    sub = note(f, f, None, f"{v}/Authors", "Submission", dict(title=p["title"], abstract=p["abstract"]), v)
    revs = [note(f"cb:{f}:{r['reviewer']}", f, f, r["reviewer"], "Official_Review",
                 {k: r[k] for k in ("rating", "confidence", "strengths", "weaknesses", "questions", "review_text") if r.get(k) not in (None, "")}, v)
            for r in p["reviews"]]
    coms = [note(f"cb:{f}:c{i}", f, c["replyto"], c["author"], "Official_Comment",
                 dict(title=c["title"], comment=c["text"]), v) | dict(tcdate=c["tcdate"], role=c["role"])
            for i, c in enumerate(p["comments"])]
    dec = note(f"cb:{f}:decision", f, f, f"{v}/Program_Chairs", "Decision", dict(decision=p["decision"]), v)
    return dict(forum=f, venue=v, api=2, submission=sub, replies=revs + coms + [dec])


def convert(src, out=ROOT):
    """comeback_papers.json --> forums.jsonl, one line per forum; returns the records."""
    recs = [convert1(p) for p in json.load(open(src))]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src")
    a.add_argument("out", nargs="?", default=str(ROOT))
    a = a.parse_args()
    rs = convert(a.src, a.out)
    n = lambda k: sum(r["invitations"][0].endswith(k) for x in rs for r in x["replies"])
    com = [r for x in rs for r in x["replies"] if r["invitations"][0].endswith("Official_Comment")]
    print(len(rs), "forums", n("Official_Review"), "reviews",
          sum(c["role"] == "reviewer" for c in com), "reviewer comments", sum(c["role"] == "author" for c in com), "author comments")
