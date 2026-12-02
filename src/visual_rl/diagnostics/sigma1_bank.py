"""Exp-2b: a bank of rollouts per prompt for offline study of ART's sigma=1 guidance G.

For each prompt it draws N independent ODE rollouts and N/2 antithetic pairs (noise, -noise) with the
training sampler, scores them with the training reward and saves the endpoints (fp16) and rewards.
Estimators of Cov(R, x0) at small K can then be compared offline against disjoint large-K references
(see analyze_bank.py).

Usage (one GPU):
  python -m visual_rl.diagnostics.sigma1_bank --config configs/diffrl/sd3_pickscore_small_art.yaml \
      --out bank.pt --prompts 64 --n 96 [--checkpoint RUN/checkpoints/step-*/shared.pt]
"""

import argparse
import time
from pathlib import Path

import torch

from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings
from ..training.rollout import collect_rollout


@torch.no_grad()
def run(args):
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    module = parts.adapter.trainable_module
    if args.checkpoint:
        module.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    module.eval()
    device = next(module.parameters()).device
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.seed)).tolist()
    sigmas = sd3._schedule(c, c.sampling.steps)
    bank, t0 = {}, time.time()
    for pi, index in enumerate(order[: args.prompts]):
        if pi % args.shard_count != args.shard_index:
            continue
        prompt = data.rows[index]
        g = torch.Generator(device=device).manual_seed(args.seed * 100003 + index)
        independent = torch.randn(sd3._noise_shape(c, args.n), generator=g, device=device)
        half = torch.randn(sd3._noise_shape(c, args.n // 2), generator=g, device=device)
        noise = torch.cat([independent, half, -half])
        predict = sd3._predict(c, parts, [prompt.text], args.microbatch)
        endpoints, rewards = [], []
        for start in range(0, len(noise), args.microbatch):
            chunk = noise[start:start + args.microbatch]
            cache = collect_rollout(predict, chunk, sigmas, selected=(0,), microbatch=args.microbatch)
            result = sd3._score(c, parts, cache.endpoints, [prompt.text] * len(chunk),
                                metadata=[prompt.metadata] * len(chunk))
            endpoints.append(cache.endpoints.half().cpu())
            rewards.append(result.scores.weighted.float().cpu())
        bank[index] = {"prompt": prompt.text, "endpoints": torch.cat(endpoints), "rewards": torch.cat(rewards),
                       "independent": args.n, "antithetic_pairs": args.n // 2}
        print(f"[{time.time() - t0:6.0f}s] prompt {pi} reward {float(bank[index]['rewards'].mean()):.4f} "
              f"std {float(bank[index]['rewards'].std()):.4f}", flush=True)
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", help="DDP shared.pt of a trained policy (default: base model)")
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--n", type=int, default=96, help="independent rollouts per prompt (plus n/2 antithetic pairs)")
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    if args.n % args.microbatch or args.n % 2:
        raise SystemExit("n must be even and a multiple of the microbatch")
    bank = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out)
    print("wrote", out, len(bank), "prompts")


if __name__ == "__main__":
    main()
