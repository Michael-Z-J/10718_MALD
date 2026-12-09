"""arxiv title search and v1 pdf download (stdlib only).

titles + cutoff --> search query --> cached atom xml --> entries --> exact-title hits
hits + deadline --> first hit with v1 published before deadline --> v1 pdf.

one request per 3 s, one connection, generic user-agent. cached queries make no request.

usage:
  python -m mald.arxiv TITLES_TSV CUTOFF_ISO           --> paths.RAW/arxiv/hits.jsonl
  python -m mald.arxiv text HITS DEADLINE_ISO PDF_DIR  --> PDF_DIR/<forum>.pdf, source.jsonl
"""
import hashlib, json, re, sys, time
import urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from mald import paths
from mald.build import norm_title

API = "http://export.arxiv.org/api/query"
AGENT = "rb-course/0.1"
GAP = 3.0
NS = {"a": "http://www.w3.org/2005/Atom"}
_last = [None]


def root():
    """query cache and hits.jsonl live under paths.RAW/arxiv."""
    return paths.RAW / "arxiv"


def when(iso):
    """iso string --> aware datetime (naive means utc)."""
    d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def stamp(iso):
    """iso string --> YYYYMMDDHHMM (utc)."""
    return when(iso).astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def get(url):
    """wait out the 3 s gap, then fetch url --> bytes."""
    if _last[0] is not None:
        time.sleep(max(0.0, GAP - (time.monotonic() - _last[0])))
    _last[0] = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req) as r:
        return r.read()


def query(title, before):
    """title, cutoff --> api query string."""
    words = " ".join(re.sub(r"[^A-Za-z0-9]+", " ", title).split())
    q = f'ti:"{words}" AND submittedDate:[190001010000 TO {stamp(before)}]'
    return urllib.parse.urlencode({"search_query": q, "max_results": 5})


def parse(xml):
    """atom xml --> list of dict(id, title, published); id has no version suffix."""
    out = []
    for e in ET.fromstring(xml).findall("a:entry", NS):
        url = e.findtext("a:id", "", NS).strip()
        out.append({
            "id": re.sub(r"v\d+$", "", url.split("/abs/", 1)[-1]),
            "title": " ".join(e.findtext("a:title", "", NS).split()),
            "published": e.findtext("a:published", "", NS).strip(),
        })
    return out


def search(title, before):
    """title, cutoff --> exact-title entries submitted before cutoff (disk cached)."""
    q = query(title, before)
    f = root() / "cache" / (hashlib.sha1(q.encode()).hexdigest() + ".xml")
    if not f.exists():
        xml = get(f"{API}?{q}")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(xml)
    want = norm_title(title)
    return [h for h in parse(f.read_bytes()) if norm_title(h["title"]) == want]


def pdf(arxiv_id, out_path):
    """download v1 pdf to out_path; skip if the file exists."""
    out = Path(out_path)
    if out.exists():
        return
    data = get(f"https://arxiv.org/pdf/{arxiv_id}v1")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)


def find(titles, before):
    """forum<TAB>title file --> hits.jsonl rows."""
    for line in Path(titles).read_text().splitlines():
        if line.strip():
            forum, title = line.split("\t", 1)
            yield {"forum": forum, "title": title, "hits": search(title, before)}


def text(hits, deadline, pdf_dir):
    """hits.jsonl, deadline --> v1 pdf per forum whose first hit predates deadline; source.jsonl."""
    d, cut, rows = Path(pdf_dir), when(deadline), []
    for line in Path(hits).read_text().splitlines():
        r = json.loads(line)
        if not r["hits"] or when(r["hits"][0]["published"]) >= cut:
            continue
        h = r["hits"][0]
        pdf(h["id"], d / f"{r['forum']}.pdf")
        rows.append({"forum": r["forum"], "arxiv_id": h["id"], "published": h["published"]})
    d.mkdir(parents=True, exist_ok=True)
    (d / "source.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "text":
        text(a[1], a[2], a[3])
    else:
        out = root() / "hits.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in find(a[0], a[1])))
