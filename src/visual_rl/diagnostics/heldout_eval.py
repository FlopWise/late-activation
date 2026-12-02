"""Held-out evaluation of a diffrl checkpoint (or the base model).

Generates S seeds for each of N PickScore test prompts with the deterministic ODE
sampler, scores them with PickScore, HPSv2.1 and CLIPScore, and measures

  diversity  mean pairwise RMS distance between the S latents of a prompt, and clip_diversity, the
             mean pairwise cosine distance of their CLIP image embeddings (the CLIPScore model);
  drift      RMS latent distance to the base model's sample from the same noise
             (needs a base run's latents, written with --save-latents), and the fraction of the
             drift energy below 1/16 and above 1/4 cycles per latent pixel (coarse vs fine).

Noise is keyed by (prompt index, seed), so every checkpoint sees the same noise.
With --ema KEY the trainable weights are replaced by the evaluation EMA stored under that key in the
checkpoint's replicated state (nft_eval_ema for DiffusionNFT, grpo_eval_ema for Flow-GRPO), which is
what those methods report.

With --gate LOW:HIGH:WEIGHT[:OUTSIDE] the adapter acts with velocity-space weight WEIGHT for LOW <= t <= HIGH and OUTSIDE
(default 0, the base model) elsewhere, so one checkpoint can be evaluated at any noise-level schedule without training;
--gate aig:P uses the annealed schedule of Annealed Importance Guidance. With the prefix lora+ (e.g. lora+0:1:0.75,
lora+aigu:0.25) the same schedule scales the LoRA weights instead of the velocity, one forward pass per step; with merge+
(e.g. merge+0:0.96:1) a 0/1 schedule runs on the base weights and on the LoRA merged into them, as a deployment would.
--gate agree:KAPPA[:LOW[:HIGH]] is adaptive late activation: each sample switches the adapter on once the adapter agrees
with the base model on the coarse layout of its endpoint prediction (records get each seed's switch time, switch_t).

Usage (one GPU):
  python -m visual_rl.diagnostics.heldout_eval --config configs/diffrl/heldout_eval.yaml \
      --checkpoint base --save-latents base.pt --out base.json
  python -m visual_rl.diagnostics.heldout_eval --config configs/diffrl/heldout_eval.yaml \
      --checkpoint RUN/checkpoints/step-000000300-*/shared.pt --base-latents base.pt --out step300.json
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


def band_fractions(d, low=1 / 16, high=1 / 4):
    """Per sample, the fraction of energy of latent maps d (S, C, H, W) below `low` and above `high`
    cycles per latent pixel (radial frequency, all channels pooled)."""
    power = torch.fft.fft2(d.float()).abs().square().sum(1)
    fy = torch.fft.fftfreq(d.shape[-2])[:, None]
    fx = torch.fft.fftfreq(d.shape[-1])[None, :]
    radius = (fy.square() + fx.square()).sqrt()
    total = power.flatten(1).sum(1).clamp_min(1e-12)
    lo = (power * (radius < low)).flatten(1).sum(1) / total
    hi = (power * (radius >= high)).flatten(1).sum(1) / total
    return [float(v) for v in lo], [float(v) for v in hi]


@torch.no_grad()
def clip_embeddings(clip, pixels):
    """Unit-norm CLIP image embeddings of [0, 1] RGB images, with the CLIPScore preprocessing."""
    parameter = next(clip.model.parameters())
    inputs = clip.transform(pixels.to(parameter.device)).to(parameter.dtype)
    with torch.autocast(device_type=parameter.device.type, enabled=False):
        # projection of the pooled vision output (get_image_features' return type varies across versions)
        features = clip.model.visual_projection(clip.model.vision_model(pixel_values=inputs).pooler_output)
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu()


@torch.no_grad()
def dino_embeddings(model, pixels):
    """Unit-norm DINO CLS embeddings of [0, 1] RGB images."""
    parameter = next(model.parameters())
    x = torch.nn.functional.interpolate(pixels.to(parameter.device).float(), size=224, mode="bicubic", antialias=True)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.autocast(device_type=parameter.device.type, enabled=False):
        features = model(pixel_values=((x - mean) / std).to(parameter.dtype)).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu()


def vendi(emb):
    """Vendi score of unit-norm embeddings with a cosine kernel: the effective number of distinct samples, 1 to len(emb)."""
    eigenvalues = torch.linalg.eigvalsh((emb @ emb.T).clamp_min(0).double() / len(emb)).clamp_min(1e-12)
    return float((-(eigenvalues * eigenvalues.log()).sum()).exp())


def adapter_weight(gate):
    """t -> velocity-space adapter weight from --gate: LOW:HIGH:WEIGHT[:OUTSIDE], or aig:P for the annealed schedule
    (1 - t) ** P of Annealed Importance Guidance (Jena et al., arXiv 2409.06493), with the base model at pure noise."""
    if gate.startswith("aig:"):
        power = float(gate.split(":")[1])
        return lambda t: (1 - t) ** power
    if gate.startswith("aigu:"):  # the same schedule over the sampling-step fraction u, with t = 3u / (1 + 2u) at shift 3
        power = float(gate.split(":")[1])
        return lambda t: (1 - t / (3 - 2 * t)) ** power
    if gate.startswith("ramp:"):  # base model above HIGH, adapter below LOW, linear in between: two passes only on the ramp
        low, high = (float(v) for v in gate.split(":")[1:])
        return lambda t: 1.0 if t <= low else 0.0 if t >= high else (high - t) / (high - low)
    low, high, weight, *outside = (float(v) for v in gate.split(":"))
    return lambda t: weight if low <= t <= high else (outside[0] if outside else 0.0)


def gated_policy(predict, weight_at):
    """v = v_base + w (v_adapter - v_base). Two forward passes only when w is neither 0 nor 1, so a plain interval costs
    the same as an ordinary evaluation."""
    base_only = predict.adapter.transformer.disable_adapter

    def policy(state, sigma, rows):
        w = weight_at(float(sigma.flatten()[0]))
        if w == 0:
            with base_only():
                return predict(state, sigma, rows)
        tuned = predict(state, sigma, rows)
        if w == 1:
            return tuned
        with base_only():
            base = predict(state, sigma, rows)
        return base + w * (tuned - base)

    return policy


def scaled_policy(predict, weight_at):
    """theta = theta_base + s * delta_theta: the same schedules applied to the LoRA scale instead of the velocity, so every
    step is one forward pass at any s (Jena et al. examine this LoRA scaling for AIG)."""
    transformer = predict.adapter.transformer
    from peft.tuners.lora import LoraLayer

    layers = [(m, dict(m.scaling)) for m in transformer.modules() if isinstance(m, LoraLayer)]
    if not layers:
        raise ValueError("lora+ gates need a LoRA adapter")

    def policy(state, sigma, rows):
        s = weight_at(float(sigma.flatten()[0]))
        if s == 0:
            with transformer.disable_adapter():
                return predict(state, sigma, rows)
        for m, scaling in layers:
            for name, value in scaling.items():
                m.scaling[name] = value * s
        try:
            return predict(state, sigma, rows)
        finally:
            for m, scaling in layers:
                m.scaling.update(scaling)

    return policy


def merged_weights(transformer):
    """Per LoRA layer, the base weight and the merged weight W + s B A, computed once per transformer and cached on it.
    Merging and unmerging in place at every switch would round the bf16 base weights again on every sample."""
    cache = getattr(transformer, "_diffrl_merged", None)
    if cache is None:
        from peft.tuners.lora import LoraLayer

        pairs = []
        for m in transformer.modules():
            if isinstance(m, LoraLayer):
                weight = m.base_layer.weight.data
                delta = sum(m.get_delta_weight(name) for name in m.active_adapters)
                pairs.append((m, weight, (weight.float() + delta.float()).to(weight.dtype)))
        if not pairs:
            raise ValueError("merge+ gates need a LoRA adapter")
        cache = transformer._diffrl_merged = {"pairs": pairs, "merged": False}
    return cache


def use_merged(transformer, merged):
    """Point every LoRA layer at the merged (True) or the base (False) weight; the adapter layers stay disabled."""
    cache = merged_weights(transformer)
    if cache["merged"] != merged:
        for m, base, combined in cache["pairs"]:
            m.base_layer.weight.data = combined if merged else base
        cache["merged"] = merged


def restore_adapter(transformer):
    """Undo merged_policy: base weights back in place and the adapter layers enabled."""
    if getattr(transformer, "_diffrl_merged", None) is not None:
        use_merged(transformer, False)
        if transformer._diffrl_merged["pairs"][0][0].disable_adapters:
            transformer.base_model.enable_adapter_layers()


def merged_policy(predict, weight_at):
    """A 0/1 schedule run as a deployment would run late activation: base weights where the adapter is off and the LoRA
    merged into the weights where it is on, so no step pays for the unmerged LoRA or for toggling the adapter, and each
    sample switches weights twice (on at tau, back to the base at its first step)."""
    transformer = predict.adapter.transformer
    cache = merged_weights(transformer)
    if not cache["pairs"][0][0].disable_adapters:
        transformer.base_model.disable_adapter_layers()

    def policy(state, sigma, rows):
        w = weight_at(float(sigma.flatten()[0]))
        if w not in (0, 1):
            raise ValueError("merge+ gates need a schedule of weights 0 and 1")
        use_merged(transformer, w == 1)
        return predict(state, sigma, rows)

    return policy


def coarse(x):
    """The layout scale of a latent: 8 x 8 block means of the 64 x 64 grid, below 1/16 cycles per latent pixel."""
    return torch.nn.functional.avg_pool2d(x.float(), 8)


def agreement_policy(predict, kappa, low=0.85, high=0.99):
    """Adaptive late activation: each sample switches the adapter on at the first step with t <= high where the coarse
    endpoint prediction of the adapter, x - t v, is within relative distance kappa of the base model's, and at t <= low at
    the latest. Until a sample switches, its steps run both models (two passes); afterwards only the adapter.
    policy.info holds each sample's switch time and the distances seen on the way."""
    base_only = predict.adapter.transformer.disable_adapter
    info = {"on": None, "switch_t": None, "trace": []}

    def policy(state, sigma, rows):
        t = float(sigma.flatten()[0])
        if info["on"] is None:
            info["on"] = torch.zeros(len(state), dtype=torch.bool, device=state.device)
            info["switch_t"] = [None] * len(state)
        on = info["on"]
        if len(on) != len(state):
            raise ValueError("agreement gates need every seed of a prompt in one microbatch")
        if t > high:
            with base_only():
                return predict(state, sigma, rows)
        if t <= low or on.all():
            for i in (~on).nonzero().flatten().tolist():
                info["switch_t"][i] = t
            on.fill_(True)
            return predict(state, sigma, rows)
        with base_only():
            base = predict(state, sigma, rows)
        tuned = predict(state, sigma, rows)
        ref = coarse(state - t * base)
        d = (coarse(state - t * tuned) - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-6)
        info["trace"].append([t, [float(v) for v in d]])
        new = ~on & (d <= kappa)
        for i in new.nonzero().flatten().tolist():
            info["switch_t"][i] = t
        on |= new
        return torch.where(on.view(-1, *[1] * (state.ndim - 1)), tuned, base)

    policy.info = info
    return policy


def schedule_policy(predict, gate):
    """--gate SPEC weights the velocity (gated_policy); --gate lora+SPEC scales the LoRA weights (scaled_policy);
    --gate merge+SPEC runs a 0/1 schedule on merged weights (merged_policy); --gate agree:KAPPA[:LOW[:HIGH]] switches
    each sample on when the adapter agrees with the base model on the layout (agreement_policy)."""
    if gate.startswith("agree:"):
        return agreement_policy(predict, *(float(v) for v in gate.split(":")[1:]))
    if gate.startswith("lora+"):
        return scaled_policy(predict, adapter_weight(gate.removeprefix("lora+")))
    if gate.startswith("merge+"):
        return merged_policy(predict, adapter_weight(gate.removeprefix("merge+")))
    return gated_policy(predict, adapter_weight(gate))


def run(args):
    plan = plan_environment(args.config)
    prepare_assets(plan)
    overrides = {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}}
    if args.cfg is not None:  # classifier-free guidance at sampling; a gated step disables the adapter in both branches
        overrides["sampling"] = {"guidance_scale": args.cfg}
    c = load_config(args.config, overrides)
    validate_bindings(c, plan)
    parts = sd3.load_components(c)
    module = parts.adapter.trainable_module
    if args.checkpoint != "base":
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint.endswith(".lora.pt"):  # adapter-only export (export_lora.py, import_peft_lora.py)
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
    scorers = getattr(parts.scorer, "scorers", None)  # a ModuleDict for composite rewards
    clip = scorers["clipscore"] if scorers is not None and "clipscore" in scorers else None
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.prompt_seed)).tolist()
    schedule = sd3._schedule(c, args.steps)
    base = torch.load(args.base_latents, map_location="cpu") if args.base_latents else None
    latents, records, t0 = {}, [], time.time()
    dino = None
    if args.dino:
        from transformers import AutoModel

        dino = AutoModel.from_pretrained(args.dino, local_files_only=True).to(device).eval()
    for n, index in enumerate(order[: args.prompts]):
        prompt = data.rows[index]
        noise = torch.cat([
            torch.randn(sd3._noise_shape(c, 1), device=device,
                        generator=torch.Generator(device=device).manual_seed(args.noise_seed + 1000 * index + s))
            for s in range(args.seeds)
        ])
        with torch.no_grad():
            predict = sd3._predict(c, parts, [prompt.text], args.seeds)
            if args.gate:
                predict = schedule_policy(predict, args.gate)
            cache = collect_rollout(predict, noise, schedule, selected=(args.steps - 1,), microbatch=args.seeds)
            result = sd3._score(c, parts, cache.endpoints, [prompt.text] * args.seeds,
                                metadata=[prompt.metadata] * args.seeds, evaluation=True)
        x = cache.endpoints.float().cpu()
        flat = x.flatten(1)
        pair = torch.cdist(flat, flat) / flat.shape[1] ** 0.5
        diversity = float(pair.sum() / (args.seeds * (args.seeds - 1)))
        record = {"prompt_index": index, "prompt": prompt.text, "diversity": diversity,
                  **{f"{k}": [float(v) for v in vals] for k, vals in result.scores.raw.items()}}
        if hasattr(predict, "info"):  # agreement gate: when each seed switched on (a list, so the summary averages it)
            record["switch_t"] = [float(v) for v in predict.info["switch_t"]]
            record["agreement"] = {"trace": predict.info["trace"]}
        if clip is not None:
            emb = clip_embeddings(clip, result.pixels)
            record["clip_diversity"] = float((1 - emb @ emb.T).sum() / (args.seeds * (args.seeds - 1)))
            record["clip_vendi"] = vendi(emb)
        if dino is not None:
            emb = dino_embeddings(dino, result.pixels)
            record["dino_diversity"] = float((1 - emb @ emb.T).sum() / (args.seeds * (args.seeds - 1)))
            record["dino_vendi"] = vendi(emb)
        if base is not None:
            ref = base[index].float()
            record["drift"] = [float(d) for d in (x - ref).flatten(1).square().mean(1).sqrt()]
            low, high = band_fractions(x - ref)
            record["drift_low_frac"], record["drift_high_frac"] = low, high
        if args.save_latents:
            latents[index] = x.half()
        if n < args.save_images:  # one row of the S seeds per prompt, for qualitative comparison
            from torchvision.utils import save_image

            image_dir = Path(args.out).with_suffix("")
            image_dir.mkdir(parents=True, exist_ok=True)
            save_image(result.pixels, image_dir / f"{index:05d}.png", nrow=args.seeds, padding=4)
        records.append(record)
        if (n + 1) % 16 == 0:
            print(f"[{time.time() - t0:6.0f}s] {n + 1}/{args.prompts}", flush=True)
    summary = {"checkpoint": args.checkpoint, "ema": args.ema, "gate": args.gate, "cfg": args.cfg, "prompts": len(records),
               "seeds": args.seeds, "steps": args.steps}
    for key in records[0]:
        if isinstance(records[0][key], (list, float)):
            values = torch.tensor([v for r in records for v in (r[key] if isinstance(r[key], list) else [r[key]])])
            summary[key] = {"mean": float(values.mean()), "sem": float(values.std() / len(values) ** 0.5)}
    if args.save_latents:
        torch.save(latents, args.save_latents)
    return {"summary": summary, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="DDP shared.pt path, or 'base'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=12345)
    ap.add_argument("--save-latents")
    ap.add_argument("--base-latents")
    ap.add_argument("--ema", help="evaluate the EMA weights stored under this stateful key")
    ap.add_argument("--gate", help="LOW:HIGH:WEIGHT[:OUTSIDE] or aig:P, the noise-level schedule of the adapter's velocity-space "
                                   "weight; prefix lora+ to scale the LoRA weights instead; agree:KAPPA[:LOW[:HIGH]] for "
                                   "adaptive late activation")
    ap.add_argument("--dino", help="also report diversity and Vendi in this DINO model's embedding space")
    ap.add_argument("--save-images", type=int, default=0, help="save the seed row of the first N prompts as PNG")
    ap.add_argument("--cfg", type=float, help="sample with classifier-free guidance at this scale (default: none)")
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
