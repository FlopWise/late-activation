# What has been checked, and where

This file lists every check that was run on this release, with the environment it ran in, and every check that
still needs to run. A check that is not listed as run has not been run.

## Run

| Check | How | Result |
| --- | --- | --- |
| Tables regenerate from the shipped summaries (L0) | `uv run --frozen python paper/make_tables.py` writes 20 files to `paper/tables/`; compared with the committed copies with `git diff --exit-code` | All 20 identical |
| Config files parse | Every `configs/**/*.yaml` loaded with PyYAML 6.0.3 | 254 files, 0 errors |
| Python sources compile | `python3 -m compileall` over `src`, `toy`, `paper`, `scripts`, `tests` | No errors |
| Identifying strings | Search for account names, cluster names, home and cluster paths, mail addresses and API key names in code, configs, results, toy and docs | Two hits, both assertions in `tests/` that the configs contain no `/Users/` path; the evidence JSON files contain none |
| Path references in the docs | `tests/test_docs_references.py` checks every backticked repository path in `README.md` and `docs/*.md` | Passed |
| CI test subset (L1) | `uv sync --frozen --extra dev --extra diffusers --extra image-rewards --python 3.11`, then the seven test files in `.github/workflows/test.yml` | 196 passed, 2 skipped |
| Table test in the locked environment | `pytest tests/test_paper_tables.py tests/test_docs_references.py` with `--extra dev` only (the README quick start) | 2 passed |
| Toy smoke run (L1) | `python -m toy.rl --iters 20 --seeds 1 --eval-every 10 --eval-k 8 --out <tmp>/rl.json` | Exit 0; the JSON file has `config` and `runs` |
| Full test suite | `uv run --frozen pytest -q` in the working checkout, with ffmpeg installed through Homebrew | 2619 passed, 18 skipped (run before the last guard edit; the three files edited after it pass when rerun) |

The skipped tests are optional: one needs the private source archive of the framework, the other needs a source
repository cross-check. Both report the skip reason in the test output, and their bundled checks still run.

Changes made while running the full suite:

- The test file `test_minimax_h3_process_control.py` was removed. It reads `scripts/minimax_h3_*.sh`, which are not part of
  this release, and it contained a cluster path that belongs to another group.
- The test file `test_release_assets.py` was removed. It requires README figures under `assets/readme/`; this README has no
  figures yet. The figures will go on the project page, and the test can come back then.
- The cluster-prefix guards in three tests now check for `/Users/` and `/home/` instead of a cluster prefix.
- The summary file named with the personal label was renamed to `b200-base-alt.summary.json`. Nothing in the
  repository referred to the old name, and `paper/tables/` is byte-identical after the rename. The new name is a
  placeholder; the original label was personal and its meaning was not recorded.

ffmpeg is needed by the video tests (`encode_video`). It is not part of the Python lock, so install it with the
system package manager (for example `brew install ffmpeg`) before running the full suite.

Environment for the L1 rows: macOS on Apple silicon, Python 3.11.16 from `uv`, PyTorch 2.7.1 and the versions in
`uv.lock`. The L1 rows ran in a scratch copy holding the repository's files, which is the same set a first commit
would contain, not in the working checkout. Continuous integration on GitHub Linux runners has not run yet.

Environment for the other checks: macOS, the system `python3` (standard library and PyYAML only), no GPU.

## Not yet run

| Check | Why it is pending |
| --- | --- |
| The same tests on GitHub Actions (Ubuntu) | The repository has no remote yet; the workflow runs on the first push |
| Figure scripts in `paper/figures/` | They need matplotlib. The figures were produced from the same summaries in the research tree, and the scripts have not been re-run from this repository |
| Evaluation of a released adapter (L2) | No adapter is released yet |
| Training from the configs (L3) | Needs GPUs; not run |

## Hardware of the shipped results

The held-out summaries were produced on NVIDIA H100 and B200 GPUs. Their file names carry the GPU type
(`h100-…`, `b200-…`). Runs on different GPU types diverge after the first rollouts, so compare like with like.
