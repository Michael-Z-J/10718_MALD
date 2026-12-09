"""pdf -> plain text in the format of build.v1_text.

usage: python -m mald.pdftext PDF_DIR OUT_DIR   (needs marker-pdf; a gpu is much faster)

pdf --> marker (PdfConverter, text_from_rendered) --> markdown --> parse:
  markdown headings --> (title, body) blocks; first heading is the paper title
  each later heading --> section (title, paragraphs); paragraphs are the
    blank-line chunks of the body, image links removed, whitespace collapsed
  abstract = paragraphs of the first non-empty section titled like "abstract"
--> render:
  title and each section -> "## <title>" line, abstract -> "## Abstract\n<text>"
  paragraphs joined by spaces, runs of 3+ newlines collapsed to 2.
fewer than 2,000 characters raises. cli skips forums that already have a file.
"""
import re
import sys
from pathlib import Path

MIN = 2000
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_models = None


def markdown(pdf):
    """pdf path -> marker markdown; marker models load once per process."""
    global _models
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered
        if _models is None:
            _models = create_model_dict()
        md, _, _ = text_from_rendered(PdfConverter(artifact_dict=_models)(str(pdf)))
        return md
    except Exception as e:
        raise RuntimeError(f"marker invocation failed: {e}") from e


def paragraphs(body):
    """heading body -> paragraphs (drop blank and image-only chunks)."""
    out = []
    for chunk in re.split(r"\n\s*\n", body):
        t = re.sub(r"\s+", " ", IMG.sub("", chunk).strip())
        if t:
            out.append(t)
    return out


def headings(md):
    """markdown -> ordered (title, body) per heading; body runs to the next heading."""
    lines = md.splitlines()
    idxs = [i for i, ln in enumerate(lines) if HEADING.match(ln)]
    ends = idxs[1:] + [len(lines)]
    return [(HEADING.match(lines[i]).group(2).strip(), "\n".join(lines[i + 1:e])) for i, e in zip(idxs, ends)]


def parse(md):
    """markdown -> (title, abstract, [(section title, paragraphs)]); raises if no heading."""
    blocks = headings(md)
    if not blocks:
        raise RuntimeError("no headings found in marker markdown")
    secs = [(t, paragraphs(b)) for t, b in blocks[1:]]
    abstract = next((" ".join(ps) for t, ps in secs if ps and re.search(r"\babstract\b", t, re.I)), "")
    return blocks[0][0], abstract, secs


def render(title, abstract, secs):
    """parsed paper -> text; same joining rules as build.v1_text."""
    out = [f"\n## {title}\n"]
    if abstract and not any(re.search(r"\babstract\b", t, re.I) for t, _ in secs):
        out.append(f"\n## Abstract\n{abstract}")
    for t, ps in secs:
        out.append(f"\n## {t}\n")
        out.extend(ps)
    return re.sub(r"\n{3,}", "\n\n", " ".join(out)).strip()


def text(pdf):
    """pdf path -> text via marker; raises ValueError if shorter than MIN."""
    t = render(*parse(markdown(pdf)))
    if len(t) < MIN:
        raise ValueError(f"{pdf}: {len(t)} chars < {MIN}")
    return t


def main(pdfs, out):
    pdfs, out = Path(pdfs), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(pdfs.glob("*.pdf")):
        dst = out / f"{f.stem}.txt"
        if dst.exists():
            print(f"skip {f.stem}")
            continue
        try:
            dst.write_text(text(f))
            print(f"ok {f.stem}")
        except Exception as e:
            print(f"fail {f.stem}: {e}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
