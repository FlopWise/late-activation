# Reproducing the paper

Every number in the paper's tables comes from a held-out summary in `results/`. Every summary comes from a run
that `configs/diffrl/` describes. This file says which summaries feed which table or figure, which configs produced
them, and what each level of reproduction needs.

## Levels

| Level | What you do | Needs | Status in this release |
| --- | --- | --- | --- |
| L0 | Regenerate every table from the shipped summaries, and check them against the committed copies | CPU, Python 3.11 | Verified (see `docs/validation.md`) |
| L1 | Install the locked environment, run the tests, run the toy experiment for a few iterations | CPU, about 10 minutes | Verified from a clean copy of the repository (see `docs/validation.md`) |
| L2 | Evaluate a released adapter and compare with the table | 1 GPU, about 15–20 GPU-minutes per evaluation | Blocked: adapters are not released yet |
| L3 | Train from the configs | H100 or B200 GPUs (see below) | Not run here |

### L0: tables from summaries

```bash
uv sync --frozen --extra dev --python 3.11
uv run --frozen python paper/make_tables.py        # writes paper/tables/*.tex
git diff --exit-code paper/tables                  # no output means the tables match the committed copies
```

`tests/test_paper_tables.py` runs the same check.

### L1: smoke

```bash
uv sync --frozen --extra dev --extra diffusers --extra image-rewards --python 3.11
uv run --frozen pytest -q tests/test_paper_tables.py tests/test_docs_references.py tests/test_config.py tests/test_paper_image_configs.py tests/test_paper_multireward_configs.py tests/test_paper_video_configs.py tests/test_paper_dataset_sources.py
uv run --frozen python -m toy.rl --iters 20 --seeds 1 --eval-every 10 --eval-k 8 --out "$(mktemp -d)/rl.json"
```

The first two lines are the test subset that CI runs on every push (`.github/workflows/test.yml`). The `diffusers`
and `image-rewards` extras are needed because some tests import Pillow and torchvision. The last line is the toy
experiment for a few iterations; it writes to a temporary directory so that `results/` is not touched.

### L2: evaluate an adapter

Adapters are not released yet. When they are, evaluate one like this (the script header lists every option):

```bash
GATE=0:0.96:1 bash scripts/evaluate.sh PATH/TO/adapter.lora.pt gate_full_nft-s42-500-0_0.96_1
```

The output is written to `$RUNS/heldout/<tag>.json`. Compare it with the matching table row. The tables read the
summaries by the file names listed in `paper/make_tables.py`, so a new evaluation is added to the tables only after
you name its file to match and regenerate them. The first evaluation of the base model saves the latents that
drift is measured against; run it first.

### L3: train

```bash
NGPU=4 bash scripts/train.sh configs/diffrl/sd3_pickscore_full_nft.yaml 42    # paper scale: about two days on four GPUs
bash scripts/train.sh configs/diffrl/sd3_pickscore_small_nft.yaml 42            # small scale: 300 rollouts
MAXU=300 bash scripts/train.sh configs/diffrl/sd3_pickscore_small_nft_beta05.yaml 42
```

Measured on the small NFT config: about 1.9 minutes per rollout on one B200 (about 10 hours to 300 rollouts) and
about 3.4 minutes on one H100 (about 17 hours). Runs on different GPU types diverge after the first rollouts, so
compare arms that were trained on the same GPU type.

## Naming of summaries

A held-out summary is named `<gpu>-<tag>.summary.json`. The `<gpu>` prefix is the GPU type the evaluation ran on
(`h100` or `b200`), and `<tag>` has the form:

| Tag | Meaning |
| --- | --- |
| `<run>-s<seed>-<rollouts>` | Held-out evaluation of a training run with that seed after that many rollouts |
| `<run>-s<seed>-<rollouts>-ema` | The same, with the evaluation EMA weights (NFT-style runs) |
| `gate_<run>-s<seed>-<rollouts>-<lo>_<hi>_<w>` | The run's adapter scaled by `w` for noise levels between `lo` and `hi` (`GATE=lo:hi:w`); `0_0.96_1` is late activation at τ = 0.96 |
| `gate_<run>-s<seed>-<rollouts>-aigu_<p>` | Annealed importance guidance (AIG-u) with fraction `p` of the steps |
| `base`, `base-cfg4.5`, `dino_base`, `s16_base` | The base model, with and without classifier-free guidance at 4.5, and with the DINO / 16-sample evaluation |

`<run>` is the training config's name without the `sd3_` prefix and the `.yaml` suffix, so `full_nft` means
`configs/diffrl/sd3_pickscore_full_nft.yaml`, `nft_beta05` means `sd3_pickscore_small_nft_beta05.yaml`, and so on.

## Tables and figures

| Paper item | Table or figure file | Summaries read (in `results/`) | Configs behind the summaries | Notes |
| --- | --- | --- | --- | --- |
| Table 1, attribution by noise level | `paper/tables/attribution.tex` | `heldout/*-full_nft-s{42,43,44}-500*`, `heldout/*-gate_full_nft-s*-500-*` | `sd3_pickscore_full_nft` (seeds 42–44) | Three training seeds |
| Table 2, matched reward, 16 samples per prompt | `paper/tables/perceptual16_matched.tex` | `s16/*.json` (per-prompt records), `heldout/*-s16_base` | `sd3_pickscore_full_nft` (seeds 42, 43) | 16 sampling seeds for each of 64 held-out prompts; two training seeds |
| Table 3, across rewards and methods | `paper/tables/across.tex` | `heldout/*` for each row | `sd3_pickscore_full_nft`, `sd3_pickscore_small_nft`, `sd3_hps_small_nft`, `sd3_ocr_small_nft`, `sd3_pickscore_full_art`, `sd3_pickscore_full_art_rn`, `sd3_pickscore_small_fast` | The released Flow-GRPO adapter is not trained here and is evaluated with CFG 4.5 |
| Table 4, the training recipe | `paper/tables/recipe.tex` | `heldout/*-nft*-300*` | `sd3_pickscore_small_nft`, `…_beta05`, `…_beta025`, `…_beta2` | β = 0.5 with τ = 0.98 is the recipe |
| Figure 1, teaser | `paper/figures/plot_teaser.py` | `heldout/*` (frontier series) and sample images | `sd3_pickscore_full_nft` | Needs the sample images, which come from the evaluation runs, not from the summaries |
| Figure 2, trajectory | `paper/figures/plot_trajectory.py` | endpoint predictions from the adapters | `sd3_pickscore_full_nft` | Needs the adapters |
| Figure 3, divergence | `paper/figures/plot_divergence.py` | `divergence/*.json` | `sd3_pickscore_full_nft` | Hutchinson estimates, 32 prompts × 4 seeds |
| Figure 4, frontier | `paper/figures/plot_frontier_nft.py` | `heldout/*` (τ, velocity weight, AIG-u, LoRA scale) | `sd3_pickscore_full_nft` | |
| Figure 5, mechanism | `paper/figures/plot_mechanism.py` | `training_diagnostics.json` | `sd3_pickscore_full_nft` | |
| Figure 6, recipe | `paper/figures/plot_recipe.py` | `heldout/*` | `sd3_pickscore_small_nft*` | |
| Supplement tables | `paper/make_tables.py` (functions `paper_scale`, `small_budget`, `long_horizon`, `screen`, `diagnostics`, `rollout_gating`, `hps_recipe`, `cfg_attribution`, `divergence_bands`, `divergence_check`, `latency`, `matched_ci`, `perceptual16`, `aig_definitions`, `recipe_full`) | `heldout/*`, `latency/nft-s42-500-all.json`, `divergence/`, `review/matched_ci.json` | see the function's docstring | `latency` is wall-clock time on the GPU named in its file |
| Toy experiments (appendix) | `toy/rl.py`, `toy/diagnostics.py`, `toy/analyze_rl.py` | `toy/*.json` | none (analytic Gaussian mixture) | `paper/figures/plot_exp0a.py` and `plot_frontier.py` read these |

Each table file is written by one function in `paper/make_tables.py`. The function's docstring says which runs it
averages over.

## Hardware and cost

Paper-scale training used four GPUs for about two days per checkpoint. Each held-out evaluation costs about
15–20 GPU-minutes. The small-scale runs are described above. The GPU prefix of each summary tells you which
hardware produced it.
