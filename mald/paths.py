"""file roots of the pipeline. each root can be set with an env var.

MALD_ROOT     work root, default <repo>/work. put it on a fast local disk.
  casimir/    casimir release files      (MALD_CASIMIR)
  build/      corpus tables, paper texts (MALD_BUILD)
  out/        system outputs, scores     (MALD_OUT)
  cache/      llm reply cache            (MALD_CACHE)
  judge/      llm-judge bundles, labels  (MALD_JUDGE)
  roll/       repeated samples per reviewer, conformal tables   (MALD_ROLL)
  raw/        openreview / arxiv scrape, samples, pdfs          (MALD_RAW)
  build27/    iclr 2027 corpus build                            (MALD_BUILD27)
  build_cu/   corl 2022 / uai 2022 corpus build                 (MALD_BUILD_CU)
a new split reads its own build: set MALD_BUILD to BUILD27 or BUILD_CU for it.
report tables and figures go to <repo>/report (MALD_REPORT).
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("MALD_ROOT", REPO / "work"))


def env(name, sub):
    return Path(os.environ.get(name, ROOT / sub))


CASIMIR = env("MALD_CASIMIR", "casimir")
BUILD = env("MALD_BUILD", "build")
OUT = env("MALD_OUT", "out")
CACHE = env("MALD_CACHE", "cache")
JUDGE = env("MALD_JUDGE", "judge")
ROLL = env("MALD_ROLL", "roll")
RAW = env("MALD_RAW", "raw")
BUILD27 = env("MALD_BUILD27", "build27")
BUILD_CU = env("MALD_BUILD_CU", "build_cu")
REPORT = Path(os.environ.get("MALD_REPORT", REPO / "report"))
