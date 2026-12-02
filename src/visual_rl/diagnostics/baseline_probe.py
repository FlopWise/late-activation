"""How much of a single-sample statewise target's variance does a state-value baseline remove?

For P training prompts, K rollouts of the base model give endpoints x0 and rewards R. At each rollout time t the
endpoints are re-noised as NFT does, x_t = (1 - t) x0 + t eps, and the frozen policy's posterior mean
x0_hat(x_t) is decoded and scored. The baseline V(x_t) = R_bar + w_t (R(x0_hat(x_t)) - mean_k R(x0_hat)) depends
on x_t only (for any w_t), so replacing R - R_bar by R - V(x_t) leaves the statewise target Cov(R, x0 | x_t)
unchanged. Per t this reports, pooled over prompts:
  rho2      fraction of the within-prompt reward variance explained by R(x0_hat(x_t)) at the best w_t
  w         that w_t (least squares, through the group means)
  var_ratio E[(R - V)^2 |x0 - x0_hat|^2] / E[(R - R_bar)^2 |x0 - x0_hat|^2], the variance of NFT's
            single-sample target a (x0 - x0_hat) / t with the state baseline relative to the prompt baseline

Usage (one GPU): python -m visual_rl.diagnostics.baseline_probe --config configs/diffrl/sd3_pickscore_small_art.yaml \
    --prompts 32 --out baseline_probe.json
"""

import argparse
import json
import time

import torch

from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings
from ..training.rollout import collect_rollout, endpoint_renoising


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    parts.adapter.trainable_module.eval()
    device = next(parts.adapter.trainable_module.parameters()).device
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.seed)).tolist()
    schedule = sd3._schedule(c, c.sampling.steps)
    times = schedule[:-1]
    # per t: lists of per-prompt arrays (centered reward, centered denoised reward, residual energy)
    per_t = [{"r": [], "h": [], "e": []} for _ in times]
    t0 = time.time()
    for p, index in enumerate(order[: args.prompts]):
        text = data.rows[index].text
        with torch.no_grad():
            predict = sd3._predict(c, parts, [text], args.k)
            noise = torch.randn((args.k, *sd3._noise_shape(c, 1)[1:]), generator=generator, device=device)
            cache = collect_rollout(predict, noise, schedule, selected=(len(times) - 1,), microbatch=c.sampling.microbatch)
            x0 = cache.endpoints.to(device)
            reward = sd3._score(c, parts, x0, [text] * args.k).scores.weighted.float().cpu()
            rows = torch.arange(args.k, device=device)
            for i, t in enumerate(times):
                tt = t.to(device).expand(args.k)
                eps = torch.randn(x0.shape, generator=generator, device=device)
                xt = endpoint_renoising(x0, tt, eps)
                xhat = xt.float() - t.to(device) * predict(xt, tt, rows).float()
                denoised = sd3._score(c, parts, xhat, [text] * args.k).scores.weighted.float().cpu()
                per_t[i]["r"].append(reward - reward.mean())
                per_t[i]["h"].append(denoised - denoised.mean())
                per_t[i]["e"].append((x0.float() - xhat).flatten(1).square().mean(1).cpu())
        if (p + 1) % 8 == 0:
            print(f"[{time.time() - t0:6.0f}s] {p + 1}/{args.prompts}", flush=True)
    result = {"sigmas": [float(t) for t in times], "prompts": args.prompts, "k": args.k, "per_t": []}
    print(f"{'t':>6s} {'rho2':>6s} {'w':>6s} {'var_ratio':>9s} {'var_ratio(w=1)':>14s}")
    for t, d in zip(times, per_t):
        r, h, e = (torch.cat(d[k]) for k in ("r", "h", "e"))
        w = float((r @ h) / (h @ h).clamp_min(1e-12))
        rho2 = 1 - float(((r - w * h).square().sum()) / r.square().sum())
        ratio = float(((r - w * h).square() * e).sum() / (r.square() * e).sum())
        ratio1 = float(((r - h).square() * e).sum() / (r.square() * e).sum())
        result["per_t"].append({"t": float(t), "rho2": rho2, "w": w, "var_ratio": ratio, "var_ratio_w1": ratio1})
        print(f"{float(t):6.3f} {rho2:6.3f} {w:6.3f} {ratio:9.3f} {ratio1:14.3f}")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
