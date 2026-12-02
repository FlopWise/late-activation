# Environment for training and evaluation; edit the paths, then `source scripts/env.sh` from the code directory.
export RUNS=${RUNS:-$PWD/runs}                              # run outputs and held-out evaluations
export HF_HOME=${HF_HOME:-$PWD/hf}                          # Hugging Face model cache
export VISUAL_RL_ASSET_ROOT=${VISUAL_RL_ASSET_ROOT:-$PWD/assets}   # prompt lists and reward assets
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}                 # set to 0 only for --prepare-only
export WANDB_MODE=${WANDB_MODE:-offline}
export PY=${PY:-$PWD/.venv/bin/python}
mkdir -p "$RUNS" "$HF_HOME" "$VISUAL_RL_ASSET_ROOT"
