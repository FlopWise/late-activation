#!/bin/bash
# Train one config with one seed on this machine:  bash scripts/train.sh CONFIG [SEED]
#   NGPU=4   number of GPUs (paper scale uses 4)
#   MAXU=N   total optimizer updates (e.g. 300 for the 300-rollout NFT runs); extends a finished run in place
# A run with checkpoints resumes from the latest one.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
CFG=${1:?config}
SEED=${2:-42}
OUT=$RUNS/$(basename "${CFG%.yaml}")-s$SEED
OVERRIDE=$(mktemp --suffix=.yaml -p "$RUNS")
printf 'extends: %s\nseed: %s\n' "$PWD/$CFG" "$SEED" > "$OVERRIDE"
RESUME=(); [[ -d "$OUT/checkpoints" ]] && RESUME=(--resume latest --resume-rewind)
EXTEND=(); [[ -n "${MAXU:-}" ]] && EXTEND=(--max-updates "$MAXU")
"$PY" -m visual_rl.train --config "$OVERRIDE" --output-dir "$OUT" --nproc-per-node "${NGPU:-1}" \
  --master-port "${MASTER_PORT:-29500}" "${RESUME[@]}" "${EXTEND[@]}"
rm -f "$OVERRIDE"
