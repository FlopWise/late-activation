"""Sampling cost of inference schedules on one GPU: network evaluations and wall-clock seconds per image.

Times the ODE alone (no text encoding, decoding or scoring) for each --gate spec (as in heldout_eval, including the
lora+ and merge+ prefixes) on the same prompts and noise, after one warm-up prompt per spec; the whole list runs --rounds times and the
last round is reported, so the first specs are not timed on a cold GPU. Network evaluations are counted at the transformer. `full` is the adapter on the whole path
and `merged` the same with the LoRA merged into the weights, which costs what the base model costs; merge+0:TAU:1 is late
activation on the base weights and then on precomputed merged weights, switching twice per sample.

Usage (one GPU):
  python -m visual_rl.diagnostics.latency --config configs/diffrl/heldout_eval.yaml \
      --checkpoint RUN/checkpoints/step-000000500-*/shared.pt --ema nft_eval_ema \
      --gates base full merged 0:0.96:1 0:1:0.75 aigu:0.25 lora+0:1:0.75 lora+aigu:0.25 --out latency.json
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
from .heldout_eval import restore_adapter, schedule_policy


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
    transformer = parts.adapter.transformer
    data = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.prompt_seed)).tolist()
    schedule = sd3._schedule(c, args.steps)
    prompts = [data.rows[i] for i in order[: args.prompts + 1]]  # the first one warms up
    calls = [0]
    transformer.register_forward_pre_hook(lambda module, inputs: calls.__setitem__(0, calls[0] + 1))
    rounds = []
    for _ in range(args.rounds):
        rounds.append(time_gates(args, c, parts, transformer, schedule, prompts, device, calls))
    return {"checkpoint": args.checkpoint, "ema": args.ema, "prompts": args.prompts, "seeds": args.seeds, "steps": args.steps,
            "device": torch.cuda.get_device_name(device), "results": rounds[-1], "rounds": rounds}


def time_gates(args, c, parts, transformer, schedule, prompts, device, calls):
    results = {}
    for gate in args.gates:
        if gate == "merged":
            transformer.merge_adapter()
        seconds, evaluations = 0.0, 0
        for n, prompt in enumerate(prompts):
            noise = torch.randn((args.seeds, *sd3._noise_shape(c, 1)[1:]), device=device,
                                generator=torch.Generator(device=device).manual_seed(args.noise_seed + n))
            predict = sd3._predict(c, parts, [prompt.text], args.seeds)
            if gate in ("full", "merged"):
                policy = predict
            elif gate == "base":
                def policy(state, sigma, rows, predict=predict):
                    with transformer.disable_adapter():
                        return predict(state, sigma, rows)
            else:
                policy = schedule_policy(predict, gate)
            torch.cuda.synchronize()
            calls[0], start = 0, time.perf_counter()
            collect_rollout(policy, noise, schedule, selected=(args.steps - 1,), microbatch=args.seeds)
            torch.cuda.synchronize()
            if n > 0:
                seconds += time.perf_counter() - start
                evaluations += calls[0]
        if gate == "merged":
            transformer.unmerge_adapter()
        restore_adapter(transformer)  # after merge+ gates
        images = args.prompts * args.seeds
        per_step = evaluations / (args.prompts * args.steps)
        results[gate] = {"seconds_per_image": seconds / images, "evaluations_per_step": per_step}
        print(f"{gate:>16}  {1000 * seconds / images:7.1f} ms/image  {per_step:.2f} evaluations/step", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ema")
    ap.add_argument("--gates", nargs="+", required=True)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
