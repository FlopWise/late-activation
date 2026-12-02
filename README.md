# Late Activation: A Better Reward–Diversity Trade-off for RL-Tuned Flow Models

Runguo Li¹·\*, Zijia Wang², Minglei Wang³, Aizierjiang Aiersilan⁴, Liang He⁵, Xi Xiao⁶, Zixia Wang⁷, Dezhen Lu⁸, Qingpo Wu⁹

¹ University of Illinois Urbana-Champaign · ² University of Oxford · ³ University of Science and Technology of China · ⁴ George Washington University · ⁵ Tongji University · ⁶ University of Alabama at Birmingham · ⁷ University of Exeter · ⁸ Eberhard-Karls-Universität Tübingen · ⁹ Peking University

\* Corresponding author: Runguo Li, runguol2@illinois.edu

Paper: arXiv link to be added · Project page: to be added · Models: not released yet

## At a glance

- **Late activation.** The base model composes the first, high-noise steps of sampling and the RL-tuned adapter takes over below a noise level τ. It needs no retraining and one network evaluation per step (`paper/tables/perceptual16_matched.tex`).
- **Keeps the gain, keeps the diversity.** At τ = 0.96 it keeps 96% of NFT's reward gain while raising CLIP diversity by 25% and lowering drift from the base model by 23%, on paper-scale NFT (`paper/tables/across.tex`, first row).
- **Matched reward.** At the reward of τ = 0.96, it matches annealed guidance at half its sampling passes and beats velocity scaling and LoRA-weight scaling on diversity (`paper/tables/perceptual16_matched.tex`).
- **Where diversity is lost.** Switching the adapter off by noise level shows that NFT's diversity collapse happens in the first, high-noise steps, where the reward is largely redundant (`paper/tables/attribution.tex`).

## Quick start

The first commands need `uv` (https://docs.astral.sh/uv/) and Python 3.11. They run on CPU.

```bash
git clone https://github.com/FlopWise/late-activation && cd late-activation
uv sync --frozen --extra dev --python 3.11
uv run --frozen python paper/make_tables.py      # regenerates paper/tables/ from results/
git diff --exit-code paper/tables                # no output: the tables match the committed copies
uv run --frozen pytest -q tests/test_paper_tables.py tests/test_docs_references.py
```

`docs/validation.md` lists which of these steps have been run from a clean clone and which have not.

## Reproducing the paper

[`docs/reproduce.md`](docs/reproduce.md) maps every table and figure to the summaries in `results/`, the configs in
`configs/diffrl/` that produced them, and the resources each level needs:

| Level | What it gives you | Needs |
| --- | --- | --- |
| L0 | Every table, regenerated from the shipped summaries | CPU |
| L1 | Environment, tests and a toy run | CPU, about 10 minutes |
| L2 | Evaluation of a released adapter against the table | 1 GPU, about 15–20 minutes per evaluation (adapters not released yet) |
| L3 | Training from the configs | H100 or B200 GPUs; paper scale is about two days on four GPUs |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/visual_rl/` | Training framework: SD3.5-Medium backend, DiffusionNFT, DiffusionART, Flow-GRPO-Fast, rewards, diagnostics |
| `configs/diffrl/` | One config per training run in the paper and its supplement |
| `configs/paper/`, `configs/examples/` | Base configs and asset lists that the run configs extend |
| `toy/` | Analytic Gaussian-mixture experiments and toy RL |
| `paper/` | `make_tables.py` (all tables), `figures/` (figure scripts), `tables/` (generated), `matched_ci.py` |
| `results/` | Held-out summaries, toy outputs and diagnostics that the tables and figures read |
| `scripts/` | Launch scripts for one machine: `env.sh`, `train.sh`, `evaluate.sh` |
| `tests/` | Framework tests, plus the table-regeneration and documentation checks |
| `docs/` | [`reproduce.md`](docs/reproduce.md), [`validation.md`](docs/validation.md) |

## Released models

None yet. The adapters behind the paper's tables will be released once the release is approved; this section will
list them with their configs and licenses.

## Citation

```bibtex
@misc{li2026lateactivation,
  title  = {Late Activation: A Better Reward--Diversity Trade-off for RL-Tuned Flow Models},
  author = {Li, Runguo and Wang, Zijia and Wang, Minglei and Aiersilan, Aizierjiang and He, Liang and Xiao, Xi and Wang, Zixia and Lu, Dezhen and Wu, Qingpo},
  year   = {2026},
  note   = {Preprint},
}
```

[`CITATION.cff`](CITATION.cff) holds the same author list. The BibTeX entry will get the arXiv identifier once the preprint is posted.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Third-party components keep their own licenses, listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Acknowledgements

The training framework builds on DiffusionART (https://github.com/vanzll/DiffusionART, Apache-2.0). The experiments use
Stable Diffusion 3.5 Medium (accept its license on Hugging Face before downloading), the PickScore, HPSv2 and CLIP
reward models, DINO, and the released Flow-GRPO PickScore adapter for comparison.

---

## Changes from DiffusionART

This repository modifies DiffusionART (upstream commit recorded in `NOTICE`). The changes are:

- **Late activation and the sampling schedules** (`src/visual_rl/`): the per-noise-level adapter gate (`GATE=lo:hi:w`),
  AIG-u, velocity and LoRA scaling at inference, and the held-out evaluation with drift and diversity metrics
  (`src/visual_rl/diagnostics/heldout_eval.py`).
- **Diagnostics** (`src/visual_rl/diagnostics/`): attribution by noise level, the entropy budget (`divergence.py`),
  seed spread of predictions (`prediction_spread.py`), sampling cost (`latency.py`), endpoint predictions along the
  path (`trajectory_preview.py`) and adapter export (`export_lora.py`).
- **Paper material**: `toy/`, `paper/`, `results/`, `configs/diffrl/`, `scripts/`, `docs/`, and the tests that check
  the tables and documentation.
