"""How far apart the seeds of a prompt are along the sampling path, and how much layout the predictions they share carry.

For each of the first N held-out prompts (the order and noise of heldout_eval) and each schedule (--gates, as in
heldout_eval; "0:0:1" is the base model, "0:1:1" the full path, "0:0.96:1" late activation), runs the 40-step ODE and
records at every step the state x_t and the endpoint prediction x0_hat = x_t - t v(x_t). Per step it reports

  pred_spread / pred_spread_coarse    mean pairwise RMS distance between the seeds' predictions, on the full latent and
                                      at the layout scale (8 x 8 block means, as heldout_eval's agreement gate)
  state_spread_coarse                 the same for the states x_t
  shared_layout                       layout content of the seeds' mean prediction: RMS over blocks of its block means
                                      after removing each channel's spatial mean (a blur has little, one composition much)

and per seed, first_kept: cosine similarity at the layout scale (channel means removed) between the first prediction
and the final sample, i.e. how much of the final layout was already in the prediction at pure noise.

Usage (one GPU):
  python -m visual_rl.diagnostics.prediction_spread --config configs/diffrl/heldout_eval.yaml \
      --checkpoint RUN/adapters/step-000000500.lora.pt --ema nft_eval_ema --prompts 32 --out spread.json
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
from ..training.rollout import collect_rollout
from .heldout_eval import adapter_weight, coarse, gated_policy


def recording(policy, store):
    """Wrap a policy so that every call appends (t, state, endpoint prediction x_t - t v) to store."""

    def wrapped(state, sigma, rows):
        v = policy(state, sigma, rows)
        t = sigma.reshape(-1, *([1] * (state.ndim - 1))).to(state.dtype)
        store.append((float(sigma.flatten()[0]), state.float().cpu(), (state - t * v).float().cpu()))
        return v

    return wrapped


def spread(x):
    """Mean pairwise RMS distance between the rows of x (seeds)."""
    flat = x.flatten(1)
    n = len(flat)
    return float((torch.cdist(flat, flat) / flat.shape[1] ** 0.5).sum() / (n * (n - 1)))


def centered(x):
    """Layout-scale block means with each channel's spatial mean removed."""
    b = coarse(x)
    return b - b.mean(dim=(-2, -1), keepdim=True)


def run(args):
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    module = parts.adapter.trainable_module
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.checkpoint.endswith(".lora.pt"):  # adapter-only export, as in heldout_eval
        missing, unexpected = module.load_state_dict(saved["model"], strict=False)
        missing = [k for k in missing if "lora_" in k]
        if unexpected or missing:
            raise ValueError(f"LoRA export does not match the model: {(unexpected + missing)[:3]}")
    else:
        module.load_state_dict(saved["model"], strict=True)
    if args.ema:
        shadow = saved["ema"] if args.checkpoint.endswith(".lora.pt") else saved["replicated_stateful"][args.ema]
        _, unexpected = module.load_state_dict(shadow, strict=False)
        if unexpected or len(shadow) == 0:
            raise ValueError(f"EMA shadow does not match the model: {unexpected[:3]}")
    module.eval()
    device = next(module.parameters()).device
    data = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.prompt_seed)).tolist()
    schedule = sd3._schedule(c, args.steps)
    gates = args.gates.split(",")
    records, t0 = [], time.time()
    for n, index in enumerate(order[: args.prompts]):
        prompt = data.rows[index]
        noise = torch.cat([
            torch.randn(sd3._noise_shape(c, 1), device=device,
                        generator=torch.Generator(device=device).manual_seed(args.noise_seed + 1000 * index + s))
            for s in range(args.seeds)
        ])
        record = {"prompt_index": index, "schedules": {}}
        for gate in gates:
            store = []
            with torch.no_grad():
                predict = sd3._predict(c, parts, [prompt.text], args.seeds)
                policy = recording(gated_policy(predict, adapter_weight(gate)), store)
                cache = collect_rollout(policy, noise, schedule, selected=(args.steps - 1,), microbatch=args.seeds)
            if len(store) != args.steps:
                raise RuntimeError(f"expected one policy call per step, got {len(store)}")
            final = cache.endpoints.float().cpu()
            first = centered(store[0][2]).flatten(1)
            last = centered(final).flatten(1)
            record["schedules"][gate] = {
                "t": [t for t, _, _ in store],
                "pred_spread": [spread(p) for _, _, p in store],
                "pred_spread_coarse": [spread(coarse(p)) for _, _, p in store],
                "state_spread_coarse": [spread(coarse(x)) for _, x, _ in store],
                "shared_layout": [float(centered(p.mean(0, keepdim=True)).square().mean().sqrt()) for _, _, p in store],
                "final_spread": spread(final),
                "final_spread_coarse": spread(coarse(final)),
                "final_layout": float(last.square().mean().sqrt()),
                "first_kept": [float(v) for v in torch.nn.functional.cosine_similarity(first, last, dim=1)],
            }
        records.append(record)
        if (n + 1) % 8 == 0:
            print(f"[{time.time() - t0:6.0f}s] {n + 1}/{args.prompts}", flush=True)
    summary = {"checkpoint": args.checkpoint, "ema": args.ema, "prompts": len(records), "seeds": args.seeds,
               "steps": args.steps, "schedules": {}}
    for gate in gates:
        rows = [r["schedules"][gate] for r in records]
        out = {"t": rows[0]["t"]}
        for key, value in rows[0].items():
            if key == "t":
                continue
            if isinstance(value, list) and key != "first_kept":  # per step: mean over prompts
                out[key] = [float(torch.tensor([r[key][k] for r in rows]).mean()) for k in range(len(value))]
            else:
                values = torch.tensor([v for r in rows for v in (r[key] if isinstance(r[key], list) else [r[key]])])
                out[key] = {"mean": float(values.mean()), "sem": float(values.std() / len(values) ** 0.5)}
        summary["schedules"][gate] = out
    return {"summary": summary, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="DDP shared.pt or adapter export (.lora.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gates", default="0:0:1,0:1:1,0:0.96:1,0:0.85:1")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--ema", help="evaluate the EMA weights stored under this stateful key")
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(json.dumps({g: {k: v for k, v in s.items() if not isinstance(v, list)} for g, s in res["summary"]["schedules"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
