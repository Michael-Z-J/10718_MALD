#!/bin/bash
# the new test splits: iclr 2027 (test27), corl 2022 (test_corl), uai 2022 (test_uai).
#
# per split: gt from the real reviews --> the four systems (selected config of
# the agentic version, from the iclr 2022 validation selection) --> evaluation.
# each split reads its own build (MALD_BUILD27 or MALD_BUILD_CU), made by
# mald.build27 / mald.buildcu (see README). a rerun skips finished papers.
#
# needs: llama.cpp servers for gemma (systems) and glimmer (gt), or a full llm
# cache (MALD_CACHE). SPLITS overrides the list of splits.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
R=${MALD_REPORT:-report}
SEL=$(cat "$R/selected.json")
B27=$($PY -c "from mald.paths import BUILD27; print(BUILD27)")
BCU=$($PY -c "from mald.paths import BUILD_CU; print(BUILD_CU)")

for SPLIT in ${SPLITS:-test27 test_corl test_uai}; do
    case $SPLIT in test27) B=$B27 ;; *) B=$BCU ;; esac
    export MALD_BUILD=$B
    $PY -m mald.gt $SPLIT
    $PY -m mald.run $SPLIT all b0 b0 '{}'
    $PY -m mald.run $SPLIT all b1old b1old '{}'
    $PY -m mald.run $SPLIT all b1 b1 '{}'
    $PY -m mald.run $SPLIT all m m "$SEL"
    $PY -m mald.evaluate $SPLIT nojudge m b1 b1old b0
done
