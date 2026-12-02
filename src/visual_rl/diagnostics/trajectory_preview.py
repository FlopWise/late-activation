"""Predicted clean images along the sampling path, for figures: where along the path a schedule fixes the composition.

For each prompt and seed, runs the same deterministic 40-step ODE as heldout_eval from the same noise under each schedule
(--gate strings, as in heldout_eval; "0:0:1" is the base model, "0:1:1" the full path), records the endpoint prediction
x0_hat = x_t - t v(x_t) at every step, and saves the decoded predictions at the steps nearest to --at, plus the final
sample, as one PNG per (prompt, schedule) with seeds as rows, and the exact noise levels in a JSON beside them.

Usage (one GPU):
  python -m visual_rl.diagnostics.trajectory_preview --config configs/diffrl/heldout_eval.yaml \
      --checkpoint RUN/checkpoints/step-000000500-*/shared.pt --ema nft_eval_ema --indices 327,562 \
      --gates 0:0:1,0:1:1,0:0.96:1,0:0.85:1 --out DIR
"""

import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings
from ..training.rollout import collect_rollout
from .heldout_eval import adapter_weight, gated_policy


def recording(policy, store):
    """Wrap a policy so that every call appends its endpoint prediction x_t - t v to store."""

    def wrapped(state, sigma, rows):
        v = policy(state, sigma, rows)
        t = sigma.reshape(-1, *([1] * (state.ndim - 1))).to(state.dtype)
        store.append((float(sigma.flatten()[0]), (state - t * v).float().cpu()))
        return v

    return wrapped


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
        shadow = saved["replicated_stateful"][args.ema]
        _, unexpected = module.load_state_dict(shadow, strict=False)
        if unexpected or len(shadow) == 0:
            raise ValueError(f"EMA shadow does not match the model: {unexpected[:3]}")
    module.eval()
    device = next(module.parameters()).device
    data = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    schedule = sd3._schedule(c, args.steps)
    targets = [float(t) for t in args.at.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"checkpoint": args.checkpoint, "ema": args.ema, "steps": args.steps, "seeds": args.seeds, "prompts": {}}
    for index in (int(i) for i in args.indices.split(",")):
        prompt = data.rows[index]
        noise = torch.cat([
            torch.randn(sd3._noise_shape(c, 1), device=device,
                        generator=torch.Generator(device=device).manual_seed(args.noise_seed + 1000 * index + s))
            for s in range(args.seeds)
        ])
        meta["prompts"][index] = {"text": prompt.text, "schedules": {}}
        for gate in args.gates.split(","):
            store = []
            with torch.no_grad():
                predict = sd3._predict(c, parts, [prompt.text], args.seeds)
                policy = recording(gated_policy(predict, adapter_weight(gate)), store)
                cache = collect_rollout(policy, noise, schedule, selected=(args.steps - 1,), microbatch=args.seeds)
                if len(store) != args.steps:
                    raise RuntimeError(f"expected one policy call per step, got {len(store)}")
                sigmas = [s for s, _ in store]
                picks = sorted({min(range(len(sigmas)), key=lambda k: abs(sigmas[k] - t)) for t in targets})
                latents = [store[k][1] for k in picks] + [cache.endpoints.float().cpu()]
                columns = []
                for x in latents:
                    native = parts.adapter.decode(x.to(device))
                    columns.append((native.float() / 2 + 0.5).clamp(0, 1).cpu())
            # rows are seeds, columns are the predictions at increasing step and then the final sample
            grid = torch.stack(columns, dim=1).flatten(0, 1)
            name = f"{index:05d}_{gate.replace(':', '_')}.png"
            save_image(grid, out / name, nrow=len(columns), padding=4, pad_value=1.0)
            meta["prompts"][index]["schedules"][gate] = {"file": name, "t": [sigmas[k] for k in picks] + [0.0]}
            print(f"{index} {gate} t={[round(sigmas[k], 3) for k in picks]}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="DDP shared.pt path")
    ap.add_argument("--out", required=True, help="directory for the PNGs and meta.json")
    ap.add_argument("--indices", required=True, help="comma-separated prompt indices in the evaluation manifest")
    ap.add_argument("--gates", default="0:0:1,0:1:1,0:0.96:1,0:0.85:1")
    ap.add_argument("--at", default="1,0.97,0.93,0.85,0.7,0.5", help="noise levels at which to show the prediction")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--ema", help="evaluate the EMA weights stored under this stateful key")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
