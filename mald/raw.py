"""raw openreview records --> the row dicts of mald.build.notes / mald.build.meta.

record (one line of mald.fetch venue or mald.comeback):
  {forum, venue, api, submission, replies}
per reply: unwrap {"value": x} (api 2) --> kind from the invitation tail
  Official_Review           --> review row (rubric axes, text of KEYS)
  Decision                  --> decision string + its cdate
  Official_Comment, Rebuttal, Meta_Review, Comment --> comment row (role from
  the signature, as in mald.build)
review rows without an overall score or text are dropped, as in mald.build.
"""
from mald import rubric
from mald.build import TEXT_KEYS, role

KEYS = TEXT_KEYS + ("paper_summary", "critical_strengths", "critical_weaknesses", "questions_for_authors",
                    "review_text", "Q1 Summary and contributions", "Q3 Main strengths", "Q4 Main weakness",
                    "Q5 Detailed comments to the authors", "Q7 Justification for your score", "issues",
                    "summary_of_recommendation")
COMMENT = ("Official_Comment", "Rebuttal", "Meta_Review", "Comment", "Author_Response")


def unwrap(content):
    """api 2 content {k: {"value": x}} --> {k: x}; api 1 content unchanged."""
    return {k: (v.get("value") if isinstance(v, dict) and "value" in v else v) for k, v in (content or {}).items()}


def kind(note):
    inv = (note.get("invitations") or [note.get("invitation") or ""])[0]
    return inv.rsplit("/", 1)[-1]


def review(rec, n):
    c, sig = unwrap(n.get("content")), (n.get("signatures") or [""])[0]
    ax = rubric.raw(c)
    text = "\n\n".join(f"{k}: {c[k]}" for k in KEYS if isinstance(c.get(k), str) and c[k].strip())
    if ax["overall"] is None or not text:
        return None
    return dict(forum=rec["forum"], id=n["id"], venue=rec["venue"], sig=sig, cdate=n.get("cdate") or 0,
                text=text, conf=rubric.num(c.get("confidence")), **{f"raw_{k}": x for k, x in ax.items()})


def comment(rec, n):
    c, sig = unwrap(n.get("content")), (n.get("signatures") or [""])[0]
    body = c.get("comment") or c.get("metareview") or c.get("response") or c.get("rebuttal") or ""
    ro = role(sig)
    if not (isinstance(body, str) and body.strip()) or ro not in ("Reviewer", "Authors", "Area_Chair"):
        return None
    return dict(forum=rec["forum"], id=n["id"], replyto=n.get("replyto"), venue=rec["venue"], sig=sig, role=ro,
                cdate=n.get("cdate") or 0, text=body)


def rows(rec):
    """one raw record --> (reviews, comments, decision, decision_cdate, info, last_cdate).

    last_cdate = latest cdate of any review, meta-review or decision note
    (input of public(venue) in mald.build27).
    """
    revs, coms, dec, dcd, last = [], [], "", None, 0
    for n in rec.get("replies") or []:
        k = kind(n)
        if k in ("Official_Review", "Review", "Meta_Review", "Decision"):
            last = max(last, n.get("cdate") or 0)
        if k in ("Official_Review", "Review"):
            r = review(rec, n)
            if r:
                revs.append(r)
        elif k == "Decision":
            dec, dcd = str(unwrap(n.get("content")).get("decision", "")), n.get("cdate")
        elif k in COMMENT:
            r = comment(rec, n)
            if r:
                coms.append(r)
    s = unwrap(rec["submission"].get("content"))
    info = dict(title=s.get("title", ""), abstract=s.get("abstract", ""), authors=s.get("authorids") or [],
                venueid=s.get("venueid", ""), withdrawn=any(kind(n) == "Withdrawal" for n in rec.get("replies") or [])
                or "Withdrawn" in str(s.get("venueid", "")), odate=rec["submission"].get("odate"))
    return revs, coms, dec, dcd, info, last
