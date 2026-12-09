"""simulated pilot of the field trial: revise held-out papers with and without
feedback, then score every version with blinded reviewer agents.

select  test order --> first 3 accepted + first 3 rejected papers --> papers.json
tex     casimir first-version text --> <forum>/orig/paper.tex --> xelatex --> paper.pdf
feed    stored outputs --> <forum>/feedback_{ours,ml}.md (top 5 issues each) and
        <forum>/feedback_full.md (the full output of ours: meta-review, scores,
        and the weaknesses of all six reviews)
assign  every version pdf without an id yet --> blind copy blind/<id>.pdf;
        reviewer batches of versions from different papers --> assign[_<round>].json;
        ids --> key.json (earlier ids are kept)
agg     reviews/<id>_<k>.json + key.json --> per-version scores --> summary.json

versions: orig, and <mode>_<arm> for mode in {text, sim}, arm in {self, ml, ours, full}.
the editor and reviewer agents follow pilot/EDITOR.md and pilot/REVIEWER.md.

usage: python -m mald.pilot <select|tex|feed|assign [round]|agg>
"""
import json, os, random, re, subprocess, sys
from pathlib import Path

import numpy as np

from mald import data, jl, run
from mald.paths import OUT, ROOT

P = Path(os.environ.get("MALD_PILOT", ROOT / "pilot"))
N_ACC, N_REJ = int(os.environ.get("MALD_PILOT_ACC", 3)), int(os.environ.get("MALD_PILOT_REJ", 3))
TOP, REVIEWERS, PER_AGENT = 5, 3, 3
MODES, ARMS = ("text", "sim"), ("self", "ml", "ours", "full")
VERSIONS = ["orig"] + [f"{m}_{a}" for m in MODES for a in ARMS]
HEAD = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{fontspec, amsmath, booktabs}
\setmainfont{DejaVu Sans}
\newcommand{\missing}[1]{\par\noindent\fbox{\small #1 not available in this version of the text}\par}
\begin{document}
"""


def papers():
    return json.loads((P / "papers.json").read_text())


def select():
    """first N_ACC accepted and N_REJ rejected papers of the seeded test order."""
    f = data.forums().filter(data.forums()["split"] == "test")
    acc = dict(zip(f["forum"], f["accepted"]))
    out, n = [], {True: 0, False: 0}
    for fid in run.papers("test", 40):
        a = bool(acc[fid])
        if n[a] < (N_ACC if a else N_REJ):
            n[a] += 1
            rv = data.reviews().filter(data.reviews()["forum"] == fid)
            title = f.filter(f["forum"] == fid)["title"][0]
            out.append(dict(forum=fid, title=title, accepted=a,
                            real_overall=[float(x) for x in rv["raw_overall"]]))
    P.mkdir(parents=True, exist_ok=True)
    (P / "papers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def esc(s):
    s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", s)
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"([&%$#_{}])", r"\\\1", s)
    s = s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    for k in ("Equation", "Table", "Figure"):
        s = s.replace(rf"[{k}]", rf"\missing{{{k}}}")
    return s


def latex(text):
    """casimir text: '## heading' lines, the first one the title; other lines paragraphs."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    body, title = [], None
    for l in lines:
        if l.startswith("## "):
            h = esc(l[3:])
            if title is None:
                title = h
                body.append(rf"\begin{{center}}{{\Large {h}}}\end{{center}}")
            else:
                body.append(rf"\section*{{{h}}}")
        else:
            body.append(esc(l) + "\n")
    return HEAD + "\n".join(body) + "\n\\end{document}\n"


def build(d):
    """compile d/paper.tex to d/paper.pdf; returns True on success."""
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=d,
                       capture_output=True, text=True)
    return r.returncode == 0 and (d / "paper.pdf").exists()


def tex():
    for p in papers():
        d = P / p["forum"] / "orig"
        d.mkdir(parents=True, exist_ok=True)
        (d / "paper.tex").write_text(latex(data.text(p["forum"])))
        print(p["forum"], "compiled" if build(d) else "FAILED")


def feed():
    """top issues of ours (agentic, selected config) and of the ml baseline."""
    ours = {r["forum"]: r for r in jl.rows(OUT / "test" / "m.jsonl")}
    ml = {r["forum"]: r for r in jl.rows(OUT / "test" / "b1old.jsonl")}
    for p in papers():
        f = p["forum"]
        r = ours[f]
        rows = []
        for i, (x, c) in enumerate(zip(r["meta"]["issues"][:TOP], r["clusters"][:TOP]), 1):
            flags = ", ".join(k for k in ("relevant", "doable") if x.get(k)) or "none"
            rows.append(f"{i}. [{x['axis']}; raised by {len(x['raised_by'])} of 6 simulated reviewers; "
                        f"flags: {flags}] {x['issue']}\n   Suggested fix: {c['fix']}")
        (P / f / "feedback_ours.md").write_text("\n".join(rows) + "\n")
        rows = [f"{i}. {x['issue']}" for i, x in enumerate(ml[f]["meta"]["issues"][:TOP], 1)]
        (P / f / "feedback_ml.md").write_text("\n".join(rows) + "\n")
        (P / f / "feedback_full.md").write_text(full(r))


def form(s):
    """[0, 1] scores --> the iclr form scale."""
    return {a: round(1 + 3 * s[a], 1) for a in ("soundness", "presentation", "contribution")} | {"overall": round(1 + 9 * s["overall"], 1)}


def full(r):
    """the full output of ours for one paper, as the author would see it."""
    m = r["meta"]
    out = ["# Simulated review panel", "",
           f"Meta-review decision: {m['decision']}. Mean scores of the six reviewers (ICLR scale): {form(m['panel_mean'])}.", "",
           "## Meta-review: issues ranked by priority", ""]
    for i, (x, c) in enumerate(zip(m["issues"], r["clusters"]), 1):
        flags = ", ".join(k for k in ("relevant", "doable") if x.get(k)) or "none"
        out.append(f"{i}. [{x['axis']}; raised by reviewers {x['raised_by']}; flags: {flags}] {x['issue']}\n"
                   f"   Suggested fix: {c['fix']}")
    for j, b in enumerate(r["panel"], 1):
        out += ["", f"## Reviewer {j} ({'rebuttal mode' if b['mode'] == 'reb' else 'unconditional'})",
                f"Scores (ICLR scale): {form(b['scores'])}", ""]
        out += [f"- [{w['axis']}; effort: {w['effort']}] {w['issue']}\n  Fix: {w['fix']}" for w in b["weaknesses"]]
    return "\n".join(out) + "\n"


def assign(rnd=""):
    """blind copies of every compiled version that has no id yet, and reviewer
    batches with no two versions of one paper in a batch."""
    rng = random.Random(f"718{rnd}")
    bl = P / "blind"
    bl.mkdir(exist_ok=True)
    old = json.loads((P / "key.json").read_text()) if (P / "key.json").exists() else {}
    have = {(k["forum"], k["version"]) for k in old.values()}
    jobs = []
    for p in papers():
        for v in VERSIONS:
            pdf = P / p["forum"] / v / "paper.pdf"
            if pdf.exists() and (p["forum"], v) not in have:
                jobs.append((p["forum"], v))
    ids = [i for i in rng.sample(range(10000, 99999), len(jobs) + len(old)) if str(i) not in old][:len(jobs)]
    key = {}
    for (f, v), i in zip(jobs, ids):
        key[str(i)] = dict(forum=f, version=v)
        (bl / f"{i}.pdf").write_bytes((P / f / v / "paper.pdf").read_bytes())
    slots = [(i, k) for i in key for k in range(REVIEWERS)]
    rng.shuffle(slots)
    batches = []
    while slots:
        b, seen = [], set()
        for s in list(slots):
            f = key[s[0]]["forum"]
            if f not in seen and len(b) < PER_AGENT:
                b.append(s)
                seen.add(f)
                slots.remove(s)
        batches.append([dict(pdf=str(bl / f"{i}.pdf"), out=str(P / "reviews" / f"{i}_{k}.json")) for i, k in b])
    (P / "reviews").mkdir(exist_ok=True)
    (P / "key.json").write_text(json.dumps(old | key, indent=1))
    (P / f"assign{'_' + rnd if rnd else ''}.json").write_text(json.dumps(batches, indent=1))
    print(len(key), "versions,", sum(map(len, batches)), "reviews,", len(batches), "reviewer agents")


def agg():
    """mean rescaled overall score per version; paired differences to the original."""
    key = json.loads((P / "key.json").read_text())
    sc = {}
    for f in (P / "reviews").glob("*.json"):
        i, _ = f.stem.split("_")
        r = json.loads(f.read_text())
        k = key[i]
        sc.setdefault((k["forum"], k["version"]), []).append(r["scores"])
    norm = lambda s: dict(overall=(s["overall"] - 1) / 9, **{a: (s[a] - 1) / 3 for a in ("soundness", "presentation", "contribution")})
    mean = {fv: {a: float(np.mean([norm(s)[a] for s in v])) for a in ("overall", "soundness", "presentation", "contribution")}
            | dict(n=len(v), raw_overall=[s["overall"] for s in v]) for fv, v in sc.items()}
    ps = papers()
    out = dict(versions={f"{f}|{v}": m for (f, v), m in mean.items()}, diffs={})
    for v in VERSIONS[1:]:
        d = [mean[(p["forum"], v)]["overall"] - mean[(p["forum"], "orig")]["overall"]
             for p in ps if (p["forum"], v) in mean and (p["forum"], "orig") in mean]
        out["diffs"][v] = dict(mean=float(np.mean(d)) if d else None, per_paper=d)
    (P / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["diffs"], indent=1))


if __name__ == "__main__":
    dict(select=select, tex=tex, feed=feed, assign=assign, agg=agg)[sys.argv[1]](*sys.argv[2:])
