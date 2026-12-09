"""openreview fetcher: forum dumps, edit histories, pre-cutoff pdfs.

usage (run by hand from the repo root; needs OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD):
  python -u -m mald.fetch venue V
  python -u -m mald.fetch edits V ids.txt [--reviews]
  python -u -m mald.fetch pdf V ids.txt CUTOFF_ISO
exit 0 ok, 3 rate limited (first 429), 1 other. files under paths.RAW/<slug>/.

procedure
  clients (v2, v1) --> session.get wrapped by pace: 8 s after any request,
    110 s after the previous /edits or /references request; log one line per
    request; first 429 --> log url + Retry-After --> exit 3
  api version of V: v2 if its group has a domain, else v1 (kept in the log)
  venue: get_notes pages of 1000 until a short page --> forums.jsonl
    {forum, venue, api, submission, replies, fetched_at}
  edits: per forum (and its review notes) --> edits.jsonl
    {note, forum, kind, edits: [{id, tcdate, has_pdf, content | pdf}]}
  pdf: stored submission edits --> last edit with a pdf and tcdate <= cutoff
    --> get_pdf(edit id, is_reference=True) --> pdf/<forum>.pdf, else
    pdf_missing.txt. the current pdf is never requested.
every step appends one flushed line per item and skips items already written.
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import openreview
import openreview.api
from requests.adapters import HTTPAdapter

from mald.paths import RAW

LOG = RAW / "fetch.log"
GAP, SLOW, PAGE = 8, 110, 1000


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*cols):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write("\t".join(map(str, (stamp(), *cols))) + "\n")


def pace(sess, st):
    """wrap sess.get: wait for the gaps, log the request, exit 3 on a 429."""
    get = sess.get

    def paced(url, **kw):
        slow = ("/edits" in url or "/references" in url) and not url.split("?")[0].endswith("/pdf")
        wait = max(st["any"] + GAP, st["slow"] + SLOW if slow else -math.inf)
        if wait > time.monotonic():
            time.sleep(wait - time.monotonic())
        r = get(url, **kw)
        st["any"] = time.monotonic()
        st["slow"] = st["any"] if slow else st["slow"]
        rem = r.headers.get("ratelimit-remaining", "")
        log(st["step"], r.status_code, rem)
        if r.status_code == 429:
            log("429", url, "retry-after=" + str(r.headers.get("Retry-After")), "remaining=" + rem)
            sys.exit(3)
        return r

    sess.get = paced


def clients(st):
    auth = dict(username=os.environ["OPENREVIEW_USERNAME"], password=os.environ["OPENREVIEW_PASSWORD"])
    v2 = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", **auth)
    v1 = openreview.Client(baseurl="https://api.openreview.net", **auth)
    for c in (v2, v1):
        c.session.mount("https://", HTTPAdapter(max_retries=0))
        pace(c.session, st)
    return v2, v1


def slug(v):
    return v.replace("/", "_")


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def append(f, rec):
    f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    f.flush()


def api_of(v, st, v2):
    """api version from the log, else from the domain of the v2 group."""
    for l in reversed(LOG.read_text().splitlines() if LOG.exists() else []):
        c = l.split("\t")
        if c[1] == f"api:{v}":
            return int(c[2])
    st["step"] = "api"
    n = 2 if v2.get_group(v).domain else 1
    log(f"api:{v}", n)
    return n


def row(n, api, v, key):
    """note --> forums.jsonl record; replies are the raw dicts of note.details."""
    return dict(forum=n.id, venue=v, api=api, submission=n.to_json(),
                replies=(n.details or {}).get(key, []), fetched_at=stamp())


def pages(c, inv, key, k):
    """get_notes pages from offset k until a short page."""
    while True:
        ns = c.get_notes(invitation=inv, details=key, limit=PAGE, offset=k)
        yield ns
        if len(ns) < PAGE:
            return
        k += PAGE


def venue(v, st, v2, v1):
    api = api_of(v, st, v2)
    st["step"] = "venue"
    out = RAW / slug(v) / "forums.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["forum"] for r in lines(out)}
    c, key, invs = (v2, "replies", [f"{v}/-/Submission"]) if api == 2 else \
        (v1, "directReplies", [f"{v}/-/Blind_Submission", f"{v}/-/Submission"])
    new = 0
    with out.open("a") as f:
        for inv in invs:
            got = 0
            for ns in pages(c, inv, key, len(done) // PAGE * PAGE):  # written lines are whole pages
                got += len(ns)
                for n in ns:
                    if n.id not in done:
                        append(f, row(n, api, v, key))
                        done.add(n.id)
                        new += 1
            if got or done:
                break
    return f"new={new} total={len(done)}"


def is_review(r):
    return any(i.endswith("/-/Official_Review") for i in r.get("invitations") or [r.get("invitation") or ""])


def edit(e, api, kind):
    """v2 edit (content under e.note) or v1 reference --> compact dict."""
    b = e.note if api == 2 else e
    c = (b.content if b else None) or {}
    return dict(id=e.id, tcdate=e.tcdate, has_pdf=bool(c.get("pdf"))) | \
        ({"pdf": c.get("pdf")} if kind == "submission" else {"content": c})


def hist(note, api, kind, v2, v1):
    es = v2.get_note_edits(note_id=note, sort="tcdate:asc") if api == 2 else \
        sorted(v1.get_references(referent=note, original=True), key=lambda r: r.tcdate)
    return [edit(e, api, kind) for e in es]


def edits(v, ids, reviews, st, v2, v1):
    api = api_of(v, st, v2)
    st["step"] = "edits"
    out = RAW / slug(v) / "edits.jsonl"
    done = {r["note"] for r in lines(out)}
    reps = {r["forum"]: r["replies"] for r in lines(RAW / slug(v) / "forums.jsonl")} if reviews else {}
    todo = [(n, f, k) for f in ids for n, k in
            [(f, "submission")] + [(r["id"], "review") for r in reps.get(f, []) if is_review(r)]]
    ok = err = 0
    with out.open("a") as f:
        for n, forum, kind in todo:
            if n in done:
                continue
            try:
                append(f, dict(note=n, forum=forum, kind=kind, edits=hist(n, api, kind, v2, v1)))
                ok += 1
            except openreview.OpenReviewException as e:
                log("error", n, str(e)[:200])
                err += 1
    return f"ok={ok} skipped={sum(n in done for n, _, _ in todo)} errors={err}"


def pick(es, cutoff):
    """last edit with a pdf and tcdate <= cutoff (ms); equal tcdate counts."""
    ok = sorted((e for e in es if e["has_pdf"] and e["tcdate"] <= cutoff), key=lambda e: e["tcdate"])
    return ok[-1] if ok else None


def ms(iso):
    t = datetime.fromisoformat(iso)
    return int((t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp() * 1000)


def pdf(v, ids, cutoff, st, v2, v1):
    api = api_of(v, st, v2)
    st["step"] = "pdf"
    d = RAW / slug(v)
    (d / "pdf").mkdir(parents=True, exist_ok=True)
    subs = {r["forum"]: r["edits"] for r in lines(d / "edits.jsonl") if r["kind"] == "submission"}
    miss = d / "pdf_missing.txt"
    gone = set(miss.read_text().split()) if miss.exists() else set()
    c, cut = (v2 if api == 2 else v1), ms(cutoff)
    ok = none = err = 0
    for f in ids:
        p = d / "pdf" / f"{f}.pdf"
        if p.exists() or f in gone:
            continue
        if f not in subs:
            log("error", f, "no stored edits")
            err += 1
            continue
        e = pick(subs[f], cut)
        if e is None:
            with miss.open("a") as m:
                m.write(f + "\n")
            none += 1
            continue
        try:
            p.write_bytes(c.get_pdf(e["id"], is_reference=True))
            ok += 1
        except openreview.OpenReviewException as x:
            log("error", f, str(x)[:200])
            err += 1
    return f"ok={ok} missing={none} errors={err}"


def main(argv=None):
    a = argparse.ArgumentParser(prog="mald.fetch")
    s = a.add_subparsers(dest="cmd", required=True)
    s.add_parser("venue").add_argument("venue")
    e = s.add_parser("edits")
    for k in ("venue", "ids"):
        e.add_argument(k)
    e.add_argument("--reviews", action="store_true")
    p = s.add_parser("pdf")
    for k in ("venue", "ids", "cutoff"):
        p.add_argument(k)
    x = a.parse_args(argv)
    st = dict(any=-math.inf, slow=-math.inf, step=x.cmd)
    v2, v1 = clients(st)
    ids = Path(x.ids).read_text().split() if x.cmd != "venue" else None
    msg = {"venue": lambda: venue(x.venue, st, v2, v1),
           "edits": lambda: edits(x.venue, ids, x.reviews, st, v2, v1),
           "pdf": lambda: pdf(x.venue, ids, x.cutoff, st, v2, v1)}[x.cmd]()
    log("summary", x.cmd, x.venue, msg)
    print(x.cmd, x.venue, msg, flush=True)


if __name__ == "__main__":
    main()
