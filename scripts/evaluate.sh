#!/bin/bash
# Held-out evaluation on one GPU:  bash scripts/evaluate.sh CHECKPOINT|base TAG
# Writes $RUNS/heldout/TAG.json. Evaluate the base model first: it saves the latents that drift is measured against.
#   EMA=KEY          evaluation EMA (nft_eval_ema for NFT, grpo_eval_ema for Flow-GRPO-Fast; none for ART)
#   GATE=SPEC        sampling schedule, e.g. 0:0.96:1 (late activation at tau = 0.96); see README
#   CFG=SCALE        classifier-free guidance at sampling (drift then compares with the base model at the same scale)
#   PROMPTS, SEEDS   override 256 prompts x 4 seeds; NO_DRIFT=1 skips drift (e.g. with 16 seeds)
#   DINO=PATH        also report DINO diversity and Vendi scores
#   EVAL_CONFIG=...  another task's prompts and rewards (e.g. the OCR config, run with the OCR environment's PY)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
CKPT=${1:?checkpoint or base}
TAG=${2:?tag}
OUT=$RUNS/heldout
mkdir -p "$OUT"
BASE_LAT=$OUT/base_latents${CFG:+_cfg$CFG}.pt
if [[ $CKPT == base && ! -f $BASE_LAT ]]; then LAT=(--save-latents "$BASE_LAT"); else LAT=(--base-latents "$BASE_LAT"); fi
[[ -n ${EVAL_CONFIG:-} || -n ${NO_DRIFT:-} ]] && LAT=()
ARGS=()
[[ -n ${PROMPTS:-} ]] && ARGS+=(--prompts "$PROMPTS")
[[ -n ${SEEDS:-} ]] && ARGS+=(--seeds "$SEEDS")
[[ -n ${CFG:-} ]] && ARGS+=(--cfg "$CFG")
[[ -n ${EMA:-} ]] && ARGS+=(--ema "$EMA")
[[ -n ${GATE:-} ]] && ARGS+=("--gate=$GATE")
[[ -n ${DINO:-} ]] && ARGS+=(--dino "$DINO")
"$PY" -m visual_rl.diagnostics.heldout_eval --config "${EVAL_CONFIG:-configs/diffrl/heldout_eval.yaml}" \
  --checkpoint "$CKPT" --out "$OUT/$TAG.json" "${LAT[@]}" "${ARGS[@]}"
