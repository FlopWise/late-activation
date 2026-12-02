"""Hutchinson estimate of the divergence of an adapter's velocity displacement, by noise level.

With v' = v_base - D and D = v_base - v_adapter, the direct term of the entropy budget is the integral over t of
E_{p'_t}[div D]. At each sampling step this estimates E[div v_base], E[div v_adapter] and E[div D] on the tuned model's
ODE path from shared noise, with Rademacher probes and central differences (finite differences, since forward-mode
autodiff does not cover the attention kernels).

Usage (one GPU):
  python -m visual_rl.diagnostics.divergence --config configs/diffrl/heldout_eval.yaml \
      --checkpoint RUN/checkpoints/step-000000500-*/shared.pt --ema nft_eval_ema --out div.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings


def divergence(model, x, t, rows, probes, eps, generator):
    """Per-sample Hutchinson estimates of div model(x) from `probes` Rademacher vectors."""
    values = torch.zeros(len(x), device=x.device)
    for _ in range(probes):
        z = torch.randint(0, 2, x.shape, generator=generator, device=x.device).to(x.dtype) * 2 - 1
        plus = model(x + eps * z, t, rows).float()
        minus = model(x - eps * z, t, rows).float()
        values += ((plus - minus) * z).flatten(1).sum(1) / (2 * eps)
    return values / probes


@torch.no_grad()
def run(args):
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    module = parts.adapter.trainable_module
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    module.load_state_dict(saved["model"], strict=True)
    if args.ema:
        _, unexpected = module.load_state_dict(saved["replicated_stateful"][args.ema], strict=False)
        if unexpected:
            raise ValueError(f"EMA shadow does not match the model: {unexpected[:3]}")
    module.eval()
    device = next(module.parameters()).device
    data = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.prompt_seed)).tolist()
    schedule = sd3._schedule(c, args.steps)
    generator = torch.Generator(device=device).manual_seed(args.probe_seed)
    sums = {k: torch.zeros(args.steps, dtype=torch.float64) for k in ("base", "tuned", "displacement")}
    squares = {k: torch.zeros(args.steps, dtype=torch.float64) for k in sums}
    count, t0 = 0, time.time()
    for n, index in enumerate(order[: args.prompts]):
        prompt = data.rows[index]
        x = torch.cat([
            torch.randn(sd3._noise_shape(c, 1), device=device,
                        generator=torch.Generator(device=device).manual_seed(args.noise_seed + 1000 * index + s))
            for s in range(args.seeds)
        ])
        predict = sd3._predict(c, parts, [prompt.text], args.seeds)
        base_only = predict.adapter.transformer.disable_adapter

        def base(state, t, rows):
            with base_only():
                return predict(state, t, rows)

        rows = torch.arange(args.seeds, device=device)
        for k in range(args.steps):
            t = schedule[k].to(device).expand(args.seeds)
            d_base = divergence(base, x, t, rows, args.probes, args.eps, generator)
            d_tuned = divergence(predict, x, t, rows, args.probes, args.eps, generator)
            for key, value in (("base", d_base), ("tuned", d_tuned), ("displacement", d_base - d_tuned)):
                sums[key][k] += value.double().sum().cpu()
                squares[key][k] += value.double().square().sum().cpu()
            velocity = (base if args.path == "base" else predict)(x, t, rows).float()
            x = x + (schedule[k + 1] - schedule[k]).to(device) * velocity
        count += args.seeds
        if (n + 1) % 8 == 0:
            print(f"[{time.time() - t0:6.0f}s] {n + 1}/{args.prompts}", flush=True)
    out = {"checkpoint": args.checkpoint, "ema": args.ema, "path": args.path, "prompts": args.prompts, "seeds": args.seeds,
           "probes": args.probes, "eps": args.eps, "t": [float(v) for v in schedule[: args.steps]],
           "dt": [float(schedule[k] - schedule[k + 1]) for k in range(args.steps)]}
    for key in sums:
        mean = sums[key] / count
        var = (squares[key] / count - mean.square()).clamp_min(0)
        out[key] = {"mean": [float(v) for v in mean], "sem": [float(v) for v in (var / count).sqrt()]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ema")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--probes", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--path", choices=("tuned", "base"), default="tuned")
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--probe-seed", type=int, default=7)
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(json.dumps({k: res[k]["mean"][:3] for k in ("base", "tuned", "displacement")}))


if __name__ == "__main__":
    main()
