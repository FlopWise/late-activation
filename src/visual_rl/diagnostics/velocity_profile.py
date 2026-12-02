"""Where along the trajectory did fine-tuning change the velocity field? Per-state profile of v_theta - v_base.

On the base model's own 10-step rollouts (the training sampler) for N held-out prompts x S seeds, every
checkpoint's velocity is evaluated at the same visited states. Per rollout state k it reports
  rms        RMS of dv = v_theta(x_k) - v_base(x_k)
  xhat       RMS of the change in the posterior-mean prediction, t_k * rms (x0_hat = x_t - t v)
  low/high   fraction of the energy of dv below 1/16 and above 1/4 cycles per latent pixel
  cos        mean cosine between two checkpoints' dv at the same state
A statewise method should change the velocity mostly near pure noise (the statewise tilt shrinks with t),
a shared-direction method by a similar amount at every state.

Usage (one GPU): python -m visual_rl.diagnostics.velocity_profile --config configs/diffrl/heldout_eval.yaml \
    --run nft=RUN/checkpoints/step-000000150-*/shared.pt@nft_eval_ema --run art=... --out profile.json
"""

import argparse
import glob
import json
import time

import torch

from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings
from ..training.rollout import collect_rollout
from .heldout_eval import band_fractions


def adapter_weights(spec):
    """LoRA (and optionally evaluation-EMA) tensors of a checkpoint, without loading the frozen weights."""
    path, _, ema = spec.partition("@")
    (path,) = glob.glob(path)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    weights = {k: v.clone() for k, v in saved["model"].items() if "lora_" in k}
    if ema:
        shadow = saved["replicated_stateful"][ema]
        if not shadow or not set(shadow) <= set(saved["model"]):
            raise ValueError(f"EMA {ema} does not match the adapter of {path}")
        weights.update({k: v.clone() for k, v in shadow.items()})
    return weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=shared.pt glob[@ema key]")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    module = parts.adapter.trainable_module
    module.eval()
    device = next(module.parameters()).device
    base_weights = {k: v.detach().cpu().clone() for k, v in module.state_dict().items() if "lora_" in k}
    runs = {}
    for spec in args.run:
        name, _, ckpt = spec.partition("=")
        runs[name] = adapter_weights(ckpt)
        missing = set(base_weights) - set(runs[name])
        if missing:
            raise ValueError(f"{name}: adapter keys missing from the checkpoint: {sorted(missing)[:3]}")
    names = list(runs)
    data = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.prompt_seed)).tolist()
    schedule = sd3._schedule(c, args.steps)
    steps = list(range(args.steps))
    zero = lambda: torch.zeros(args.steps, dtype=torch.float64)
    acc = {n: {"sq": zero(), "low": zero(), "high": zero()} for n in names}
    cos = {(a, b): zero() for i, a in enumerate(names) for b in names[i + 1:]}
    count, t0 = 0, time.time()
    for p, index in enumerate(order[: args.prompts]):
        noise = torch.cat([
            torch.randn(sd3._noise_shape(c, 1), device=device,
                        generator=torch.Generator(device=device).manual_seed(args.noise_seed + 1000 * index + s))
            for s in range(args.seeds)
        ])
        with torch.no_grad():
            module.load_state_dict(base_weights, strict=False)
            predict = sd3._predict(c, parts, [data.rows[index].text], args.seeds)
            cache = collect_rollout(predict, noise, schedule, selected=steps, microbatch=args.seeds)
            rows = torch.arange(args.seeds, device=device)
            dv = {}
            for name in names:
                module.load_state_dict(runs[name], strict=False)
                out = []
                for k in steps:
                    state = cache.states[:, k].to(device)
                    t = schedule[k].to(device).expand(args.seeds)
                    out.append(predict(state, t, rows).float().cpu() - cache.old_velocities[:, k])
                dv[name] = torch.stack(out, 1)  # (S, steps, C, H, W)
        for name in names:
            d = dv[name]
            acc[name]["sq"] += d.flatten(2).square().mean(2).sum(0).double()
            for k in steps:
                low, high = band_fractions(d[:, k])
                acc[name]["low"][k] += sum(low)
                acc[name]["high"][k] += sum(high)
        for a, b in cos:
            cos[(a, b)] += torch.nn.functional.cosine_similarity(dv[a].flatten(2), dv[b].flatten(2), dim=2).sum(0).double()
        count += args.seeds
        if (p + 1) % 8 == 0:
            print(f"[{time.time() - t0:6.0f}s] {p + 1}/{args.prompts}", flush=True)
    sig = [float(s) for s in schedule[:-1]]
    result = {"sigmas": sig, "count": count, "runs": {}, "cosine": {}}
    print("t      " + " ".join(f"{s:6.3f}" for s in sig))
    for name in names:
        rms = (acc[name]["sq"] / count).sqrt()
        entry = {"rms": rms.tolist(), "xhat": [float(r * s) for r, s in zip(rms, sig)],
                 "low": (acc[name]["low"] / count).tolist(), "high": (acc[name]["high"] / count).tolist()}
        result["runs"][name] = entry
        for key in ("rms", "xhat", "low"):
            print(f"{name[:10]:10s} {key:4s} " + " ".join(f"{v:6.3f}" for v in entry[key]))
    for (a, b), v in cos.items():
        result["cosine"][f"{a}|{b}"] = (v / count).tolist()
        print(f"cos {a[:8]}|{b[:8]:8s} " + " ".join(f"{x:6.3f}" for x in (v / count).tolist()))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
