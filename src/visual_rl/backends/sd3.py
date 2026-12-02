"""Image training with native SD3 and FLUX model adapters.

This integrated development runner is not a frozen paper reproduction profile.
The legacy module path is retained for existing SD3 callers and checkpoints.
ART/NFT DDP dispatch uses shared kernels and evaluation. Deadline-isolated
artifact publication remains separate; do not use unreliable network storage.
"""

import inspect
import json
import math
import random
import uuid
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

import torch

from ..algorithms import art_loss, art_scalar_covariance
from ..config import ConfigError, config_fingerprint, resume_signature
from ..data import PromptDataset, PromptStream
from ..evaluation import EvaluationManifest, SampleRecord, audit_manifest
from ..models import FluxAdapter, FluxConfig, SD3Adapter, SD3Config
from ..models.finetune import FineTuneConfig, parameter_inventory, prepare_policy
from ..models.sd3_text import SD3TextEncoder
from ..rewards.image_factory import (
    IMAGE_REWARDS,
    load_image_reward,
    validate_image_reward,
    validate_reward_prompts,
)
from ..rewards.pickscore import quantized_rgb
from ..rewards.scalar import weighted_score
from ..training.checkpoint import _atomic_json, load_checkpoint, save_checkpoint
from ..training.grpo import ALGORITHMS as GRPO_ALGORITHMS
from ..training.grpo import GRPOState, dance_advantages, prepare_grpo_update, validate_grpo
from ..training.image import ConditionedImagePolicy, IntervalImagePolicy, decode_and_score_images
from ..training.image_contracts import prompt_advantages, sd3_schedule, tf32_policy
from ..training.nft import (
    NFTState,
    nft_windows,
    prepare_nft_objective,
    validate_nft,
)
from ..training.no_signal import NoSignalGuard
from ..training.objectives import ARTObjective, prompt_disjoint_windows
from ..training.resume import path_map, prepare_resume_history, relocate, validate_resume_request
from ..training.rollout import collect_rollout, endpoint_renoising
from ..training.state import CostClock, Progress
from ..training.timesteps import art_training_positions
from ..training.update import accumulated_step
from ..wandb_export import open_metrics


def _keys(options, allowed, label, required=()):
    if not isinstance(options, dict) or set(options) - set(allowed) or set(required) - set(options):
        raise ConfigError(
            f"invalid {label} keys; allowed={sorted(allowed)}, required={sorted(required)}"
        )


def validate_config(c):
    is_flux = c.model.name == "flux"
    if c.model.name not in ("sd3", "flux"):
        raise ConfigError("native image runner requires an SD3 or FLUX model")
    if c.evaluation.shift is not None:
        raise ConfigError("image evaluation uses its model scheduler; evaluation.shift is video-only")
    if is_flux and c.algorithm.name not in ("diffusionart", "diffusionnft", *GRPO_ALGORITHMS):
        raise ConfigError("native FLUX integrates ART/NFT and the Flow-GRPO/Fast/DPPO family")
    if (
        c.task != "t2i"
        or c.algorithm.name not in {"diffusionart", "diffusionnft", *GRPO_ALGORITHMS}
        or c.reward.name not in IMAGE_REWARDS
    ):
        raise ConfigError("native image training supports T2I ART/NFT/GRPO family with image rewards")
    is_nft = c.algorithm.name == "diffusionnft"
    is_grpo = c.algorithm.name in GRPO_ALGORITHMS
    is_art = c.algorithm.name == "diffusionart"
    if is_flux and c.algorithm.name == "dancegrpo":
        raise ConfigError("image DanceGRPO currently integrates SD3 only")
    if (
        c.runtime.distributed not in {"none", "ddp"}
        or (is_flux and c.training.precision == "fp16")
    ):
        raise ConfigError("native image training supports none/ddp; FLUX requires fp32/bf16")
    if c.data is None:
        raise ConfigError("native image training requires a hashed data manifest")
    if not c.model.checkpoint or not c.model.revision:
        raise ConfigError("model checkpoint/revision must be explicit")
    validate_image_reward(c.reward)
    m, a, s = c.model.options, c.algorithm.options, c.sampling.options
    _keys(
        m,
        {
            "scaling_factor",
            "shift_factor",
            "latent_channels",
            "spatial_factor",
            "max_sequence_length",
            "finetune",
            "decode_microbatch",
            "local_files_only",
            "gradient_checkpointing",
        } | ({"scheduler"} if is_flux else set()),
        "model.options",
        {
            "scaling_factor",
            "shift_factor",
            "latent_channels",
            "spatial_factor",
            "max_sequence_length",
            "finetune",
            "decode_microbatch",
            "gradient_checkpointing",
        } | ({"scheduler"} if is_flux else set()),
    )
    if is_nft:
        validate_nft(c)
    elif is_grpo:
        validate_grpo(c)
    else:
        _keys(
            a,
            {"covariance", "loss", "restore_zero_signal", "multi_reward_advantage", "updates_per_rollout",
             "statewise", "evaluation_ema", "training_states", "hybrid", "reference", "adapter_interval"},
            "algorithm.options",
            {"covariance", "loss", "restore_zero_signal"},
        )
        if "evaluation_ema" in a:
            ema = a["evaluation_ema"]
            _keys(ema, {"enabled", "decay", "extra_decays"}, "ART evaluation_ema", {"enabled", "decay"})
            extra = ema.get("extra_decays", [])
            if not isinstance(extra, list) or not all(isinstance(d, float) and 0 < d < 1 for d in extra) \
                    or len(set(extra) | {ema["decay"]}) != len(extra) + 1:
                raise ConfigError("ART evaluation_ema.extra_decays must be distinct decays in (0, 1) other than decay")
            if type(ema["enabled"]) is not bool or not isinstance(ema["decay"], float) or not 0 < ema["decay"] < 1:
                raise ConfigError("ART evaluation_ema needs a boolean enabled and a decay in (0, 1)")
            if ema["enabled"] and c.runtime.distributed != "ddp":
                raise ConfigError("ART evaluation_ema is implemented for the DDP image backend")
        if a.get("training_states", "rollout") not in ("rollout", "renoised") or (
                a.get("training_states") == "renoised" and (is_flux or c.algorithm.options.get("statewise", {}).get("mode")
                                                            in ("shrink", "tweedie", "pullback", "zo"))):
            raise ConfigError("ART training_states must be rollout or renoised (SD3; schedule, spectral or shared targets)")
        if "reference" in a:
            ref = a["reference"]
            _keys(ref, {"rate", "maximum", "delay"}, "ART reference", {"rate", "maximum"})
            if (c.runtime.distributed != "ddp" or not all(isinstance(ref.get(key, 0), (int, float)) and not
                    isinstance(ref.get(key, 0), bool) for key in ("rate", "maximum", "delay"))
                    or ref["rate"] < 0 or not 0 <= ref["maximum"] < 1 or type(ref.get("delay", 0)) is not int
                    or ref.get("delay", 0) < 0):
                raise ConfigError("ART reference needs the DDP backend, rate >= 0, maximum in [0, 1) and an integer delay")
        if "hybrid" in a:
            h = a["hybrid"]
            _keys(h, {"sample_weights", "adv_clip"}, "ART hybrid", {"sample_weights"})
            if (a["loss"].get("direction_normalization", "rms") != "none"
                    or not isinstance(h["sample_weights"], list) or len(h["sample_weights"]) != c.sampling.steps
                    or not all(isinstance(w, (int, float)) and math.isfinite(w) and w >= 0 for w in h["sample_weights"])
                    or not isinstance(h.get("adv_clip", 5.0), (int, float)) or h.get("adv_clip", 5.0) <= 0):
                raise ConfigError("ART hybrid needs direction_normalization none, one non-negative sample weight per "
                                  "sampling step and a positive adv_clip")
        sampling_keys = {"train_timesteps"} | (set() if is_flux else {"shift"})
        _keys(s, sampling_keys | {"antithetic"}, "sampling.options", sampling_keys)
        if type(s.get("antithetic", False)) is not bool or (s.get("antithetic") and c.sampling.samples_per_prompt % 2):
            raise ConfigError("sampling.options.antithetic must be boolean and needs an even samples_per_prompt")
    _validate_multi_reward(c)
    for key in ("latent_channels", "spatial_factor", "decode_microbatch", "max_sequence_length"):
        if type(m[key]) is not int or m[key] < 1:
            raise ConfigError(f"model {key} must be a positive integer")
    if m["max_sequence_length"] > 512:
        raise ConfigError("image max_sequence_length must be <=512")
    if type(m["gradient_checkpointing"]) is not bool:
        raise ConfigError("gradient_checkpointing must be boolean")
    if type(m.get("local_files_only", True)) is not bool:
        raise ConfigError("model local_files_only must be boolean")
    if is_art and type(a["restore_zero_signal"]) is not bool:
        raise ConfigError("restore_zero_signal must be boolean")
    if is_art and a["restore_zero_signal"]:
        raise ConfigError("scalar ART requires restore_zero_signal=false")
    if is_art and "statewise" in a:
        _validate_statewise(a["statewise"], a["loss"], is_flux)
    if is_art and (not isinstance(a["covariance"], dict)
                   or a["covariance"].get("zero_signal_mode", "exact") != "exact"):
        raise ConfigError("scalar ART requires exact zero-signal protection")
    if any(size % m["spatial_factor"] for size in (c.sampling.height, c.sampling.width)):
        raise ConfigError("image dimensions must divide by spatial_factor")
    if c.sampling.samples_per_prompt < 2 or c.sampling.prompts_per_rollout < 1:
        raise ConfigError("group-based training requires P>=1 and K>=2")
    art_updates = a.get("updates_per_rollout", 2) if is_art else 1
    if is_art and (type(art_updates) is not int or art_updates not in (1, 2)):
        raise ConfigError("ART updates_per_rollout must be 1 or 2")
    if is_art and c.sampling.samples_per_prompt % art_updates:
        raise ConfigError("ART samples_per_prompt must divide evenly into update windows")
    if is_art and (
        c.training.max_updates % art_updates
        or c.runtime.checkpoint_every % art_updates
        or c.evaluation.every_updates % art_updates
        or any(step % art_updates for step in (*c.evaluation.at_updates, *c.runtime.checkpoint_at_updates))
    ):
        raise ConfigError("update budget and artifact intervals must align to two-update windows")
    if c.evaluation.enabled:
        if (
            not c.evaluation.manifest
            or not c.evaluation.retain_all
        ):
            raise ConfigError("evaluation requires a manifest and retain_all=true")
    # Cadence zero explicitly pauses evaluation. Keep an inherited manifest and
    # its identity in the resolved config so training-only checks can preserve
    # the full experiment's data/protocol without running evaluation.
    try:
        FineTuneConfig(**m["finetune"])
        (FluxConfig if is_flux else SD3Config)(m["scaling_factor"], m["shift_factor"], m["latent_channels"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid {c.model.name} model settings: {exc}") from exc
    if not is_art:
        return
    cov_keys = {
        k
        for k, p in inspect.signature(art_scalar_covariance).parameters.items()
        if p.kind == inspect.Parameter.KEYWORD_ONLY
    }
    loss_keys = {
        "loss_space",
        "direction_normalization",
        "mask_space",
        "velocity_mask_metric",
        "corrective_mask_enabled",
        "movement_mask_threshold",
        "noise_normalized_v_radius",
        "q2_reference_sde_noise_level",
        "q2_reference_kl_threshold",
        "eps",
    }
    _keys(a["covariance"], cov_keys, "covariance")
    _keys(a["loss"], loss_keys, "loss")
    try:
        FineTuneConfig(**m["finetune"])
        _schedule(c, c.sampling.steps)
        indices = s["train_timesteps"]
        if (
            not isinstance(indices, list)
            or not indices
            or len(indices) != len(set(indices))
            or any(type(i) is not int or not 0 <= i < c.sampling.steps for i in indices)
        ):
            raise ValueError("train_timesteps must be distinct valid indices")
        dummy = torch.ones(2, 1)
        art_scalar_covariance(
            dummy, torch.tensor([0.0, 1.0]), torch.zeros(2, dtype=torch.long), 1, **a["covariance"]
        )
        art_loss(
            dummy,
            dummy,
            torch.tensor([1.0, 0.5]),
            dummy,
            torch.ones(2),
            state=dummy,
            ode_velocity_coefficient=torch.full((2,), -0.1),
            current_ode_mean=dummy,
            old_ode_mean=dummy,
            **a["loss"],
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid {c.model.name} algorithm/model settings: {exc}") from exc


def _validate_statewise(options, loss, is_flux):
    if not isinstance(options, dict):
        raise ConfigError("algorithm.options.statewise must be a mapping")
    _keys(options, {"mode", "lam", "delta", "microbatch", "guard_floor", "ridge", "inverse", "weights",
                    "zo_step", "zo_dirs", "max_rms", "score_microbatch", "smooth", "pool", "bandwidth",
                    "normalize"}, "statewise", {"mode"})
    if options["mode"] == "kernel" and (
        type(options.get("pool", 8)) is not int or options.get("pool", 8) < 1
        or not isinstance(options.get("bandwidth", 1.0), (int, float)) or options.get("bandwidth", 1.0) <= 0
        or options.get("normalize", "group") not in ("group", "state")
    ):
        raise ConfigError("statewise.mode=kernel needs an integer pool >= 1, a positive bandwidth and normalize "
                          "group or state")
    if options["mode"] == "schedule" and (
        not isinstance(options.get("weights"), list)
        or not all(isinstance(w, (int, float)) and w >= 0 for w in options["weights"])
    ):
        raise ConfigError("statewise.mode=schedule needs a list of non-negative per-step weights")
    if options.get("inverse", "spectral") not in ("spectral", "ridge"):
        raise ConfigError("statewise.inverse must be spectral or ridge")
    if options["mode"] not in ("shared", "scalar", "spectral", "tweedie", "pullback", "schedule", "shrink", "zo",
                               "kernel"):
        raise ConfigError("statewise.mode must be shared, scalar, spectral, tweedie, pullback, schedule, shrink, zo "
                          "or kernel")
    if options["mode"] != "shared" and loss.get("direction_normalization", "rms") != "none":
        raise ConfigError("statewise transport carries magnitude; set loss.direction_normalization: none")
    if options["mode"] != "shared" and loss.get("loss_space", "velocity_linear_sigma") == "x0":
        raise ConfigError("statewise transport is defined for velocity-space ART losses")
    if is_flux and options["mode"] != "shared":
        raise ConfigError("statewise transport is currently SD3-only")
    for key, low in (("lam", 0.0), ("delta", 0.0), ("ridge", 0.0), ("zo_step", 0.0), ("max_rms", 0.0),
                     ("smooth", 0.0)):
        if key in options and (not isinstance(options[key], (int, float)) or options[key] <= low):
            raise ConfigError(f"statewise.{key} must be positive")
    if "microbatch" in options and (type(options["microbatch"]) is not int or options["microbatch"] < 1):
        raise ConfigError("statewise.microbatch must be a positive integer")
    if "guard_floor" in options and not isinstance(options["guard_floor"], (int, float)):
        raise ConfigError("statewise.guard_floor must be a number")


@dataclass
class Components:
    adapter: SD3Adapter | FluxAdapter
    text: object
    scorer: torch.nn.Module


def _validate_multi_reward(c):
    options = c.algorithm.options.get("multi_reward_advantage")
    if "multi_reward_advantage" not in c.algorithm.options:
        return
    keys = {"weights", "score_space", "eps", "renormalize_combined"}
    _keys(options, keys, "multi_reward_advantage", keys)
    weights = options["weights"]
    if (
        not isinstance(weights, dict)
        or not weights
        or set(weights) - set(c.reward.weights)
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in weights.values()
        )
        or not math.isfinite(sum(weights.values()))
    ):
        raise ConfigError(
            "multi-reward guidance needs positive finite weights for scored components"
        )
    eps = options["eps"]
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ConfigError("multi-reward eps must be finite and positive")
    if type(options["renormalize_combined"]) is not bool:
        raise ConfigError("renormalize_combined must be boolean")
    if options["score_space"] not in ("raw", "fixed_normalized"):
        raise ConfigError("multi-reward score_space must be raw or fixed_normalized")
    if options["score_space"] == "fixed_normalized" and not (
        c.reward.name in {"pickscore", "clipscore"}
        or (c.reward.name == "composite" and c.reward.options.get("fixed_statistics") is not None)
    ):
        raise ConfigError("multi-reward fixed score_space requires component fixed statistics")


def _art_guidance_scores(c, result, prompts):
    options = c.algorithm.options.get("multi_reward_advantage")
    if options is None:
        return result.scores.weighted, {}
    from ..training.multi_reward import combined_group_advantages

    values = getattr(result.scores, options["score_space"])
    scores, _ = combined_group_advantages(
        {name: values[name] for name in options["weights"]},
        prompts,
        options["weights"],
        eps=options["eps"],
        renormalize_combined=options["renormalize_combined"],
    )
    return scores, {}


def _policy_advantages(c, scores, prompts):
    if "multi_reward_advantage" in c.algorithm.options:
        from types import SimpleNamespace

        # Joint scores are already group-normalized: do not normalize their sum again.
        return _art_guidance_scores(c, SimpleNamespace(scores=scores), prompts)[0]
    if c.algorithm.name == "dancegrpo":
        return dance_advantages(c, scores.weighted, prompts)
    return prompt_advantages(scores.weighted, prompts)


def _precision(c):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[c.training.precision]


def _scaler(c, device):
    if c.training.precision != "fp16":
        return None
    if device.type not in ("cpu", "cuda"):
        raise ConfigError("FP16 loss scaling requires a CPU or CUDA device")
    return torch.amp.GradScaler(device.type)


def load_components(c):
    m = c.model.options
    device = torch.device("cuda", torch.cuda.current_device()) if c.runtime.device == "cuda" and torch.cuda.is_available() else torch.device(c.runtime.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("CUDA unavailable; no implicit CPU fallback")
    precision = _precision(c)
    if device.type == "cuda" and precision == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ConfigError("this device does not support bf16")
    is_flux = c.model.name == "flux"
    if is_flux:
        from diffusers import FlowMatchEulerDiscreteScheduler

        from ..training.flux_contracts import validate_asset_scheduler

        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            c.model.checkpoint, subfolder="scheduler", revision=c.model.revision,
            local_files_only=m.get("local_files_only", True),
        )
        validate_asset_scheduler(scheduler.config, m["scheduler"])
    adapter_config = (
        FluxConfig(m["scaling_factor"], m["shift_factor"], m["latent_channels"],
                   embedded_guidance_scale=c.sampling.guidance_scale,
                   vae_affine_dtype=precision)
        if is_flux else SD3Config(
            m["scaling_factor"], m["shift_factor"], m["latent_channels"],
            cfg_scale=c.sampling.guidance_scale if c.sampling.guidance_scale != 1 else None,
        )
    )
    adapter = (FluxAdapter if is_flux else SD3Adapter).from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        local_files_only=m.get("local_files_only", True),
        torch_dtype=torch.float32,
        config=adapter_config,
    ).to(device)
    if m["gradient_checkpointing"]:
        adapter.transformer.enable_gradient_checkpointing()
    adapter.transformer = prepare_policy(adapter.transformer, FineTuneConfig(**m["finetune"]))
    adapter.eval()
    vae_factor = 2 ** (len(adapter.vae.config.block_out_channels) - 1)
    if vae_factor != m["spatial_factor"]:
        raise ConfigError("spatial_factor differs from loaded VAE")
    patch = 2 if is_flux else adapter.transformer.config.patch_size
    if any((size // vae_factor) % patch for size in (c.sampling.height, c.sampling.width)):
        raise ConfigError("latent dimensions do not divide by transformer patch_size")
    text_cls = SD3TextEncoder
    if is_flux:
        from ..models.flux_text import FluxTextEncoder

        text_cls = FluxTextEncoder
    text = text_cls.from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        device=device,
        torch_dtype=precision,
        local_files_only=m.get("local_files_only", True),
    )
    scorer = load_image_reward(c.reward, device=device)
    return Components(adapter, text, scorer)


def _predict(c, parts, prompts, repeats):
    options = {} if c.model.name == "flux" else {"cfg_scale": parts.adapter.config.cfg_scale}
    condition = parts.text.encode(
        prompts,
        max_sequence_length=c.model.options["max_sequence_length"],
        num_images_per_prompt=repeats,
        **options,
    )
    interval = c.algorithm.options.get("adapter_interval")
    return (partial(IntervalImagePolicy, interval=interval) if interval else ConditionedImagePolicy)(
        parts.adapter,
        condition,
        autocast_dtype=_precision(c) if c.training.precision != "fp32" else None,
        replay_input_dtype=torch.float32
        if c.model.name == "flux" and c.algorithm.name == "diffusionnft" else None,
    )


def _schedule(c, steps):
    if c.model.name == "flux":
        from ..training.flux_contracts import flux_schedule

        return flux_schedule(steps, height=c.sampling.height, width=c.sampling.width,
                             spatial_factor=c.model.options["spatial_factor"],
                             scheduler=c.model.options["scheduler"])
    return sd3_schedule(steps, c.sampling.options["shift"])


def _noise_shape(c, rows):
    m = c.model.options
    return (
        rows,
        m["latent_channels"],
        c.sampling.height // m["spatial_factor"],
        c.sampling.width // m["spatial_factor"],
    )


def antithetic_noise(noise, p, k):
    """Pair each prompt's rollouts: the second k/2 start from the negated noise of the first k/2.

    The group covariance G is then estimated from (z, -z) pairs, which cancels the even part of the
    flow map's response in the estimate (Exp-2b: corrected cosine 0.26 -> 0.33 at K = 12).
    """
    half = noise.reshape(p, k, *noise.shape[1:])[:, : k // 2]
    return torch.cat([half, -half], 1).reshape(noise.shape)


def _score(c, parts, endpoints, prompts, *, metadata=None, evaluation=False):
    return decode_and_score_images(
        parts.adapter,
        endpoints,
        prompts,
        parts.scorer,
        decode_microbatch=c.model.options["decode_microbatch"],
        score_microbatch=c.reward.options["microbatch"],
        metadata=metadata,
        evaluation=evaluation,
    )


def _reward_metrics(scores, prefix):
    metrics = {f"{prefix}/reward": float(scores.weighted.mean())}
    for space in ("raw", "fixed_normalized"):
        values = getattr(scores, space)
        if values is not None:
            metrics.update(
                {f"{prefix}/reward/{space}/{k}": float(v.mean()) for k, v in values.items()}
            )
    if scores.diagnostics is not None:
        from ..rewards.geneval import summarize_diagnostics

        metrics.update({f"{prefix}/diagnostics/{k}": v
                        for k, v in summarize_diagnostics(scores.diagnostics).items()})
    return metrics


def _check_run_identity(c, root):
    try:
        record = json.loads((root / "run.json").read_text())
        resolved = json.loads((root / "resolved-config.json").read_text())
    except (OSError, ValueError) as exc:
        raise ConfigError("resume output is missing valid run identity/config") from exc
    digest = config_fingerprint(resolved)
    if (
        record.get("kind") != f"{c.model.name}_native_development"
        or record.get("config_sha256") != c.fingerprint()
        or digest != record.get("config_sha256")
        or resume_signature(relocate(resolved, path_map())) != resume_signature(c.to_dict())
    ):
        raise ConfigError("resume output belongs to a different run/config")


def _restore_cost(c, root, progress):
    for name in ("cost.json", "status.json"):
        path = root / name
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record.get("config_sha256") != c.fingerprint():
            raise ConfigError("stored cost/status belongs to a different run/config")
        saved = Progress.from_state_dict(
            record["progress"]
            if name == "cost.json"
            else {k: record[k] for k in Progress.__dataclass_fields__}
        )
        if saved.optimizer_steps > progress.optimizer_steps:
            raise ConfigError(
                "stored cost/status is newer than checkpoint; refuse history splicing"
            )
        progress.elapsed_seconds = max(progress.elapsed_seconds, saved.elapsed_seconds)
        progress.training_seconds = max(progress.training_seconds, saved.training_seconds)


def _publish_cost(c, root, clock):
    clock.tick()
    _atomic_json(
        root / "cost.json",
        {"config_sha256": c.fingerprint(), "progress": clock.progress.state_dict()},
    )


@torch.no_grad()
def evaluate(c, parts, dataset, step, root, *, indices=None, directory=None, publish=True):
    c = replace(c, seed=c.seed if c.evaluation.seed is None else c.evaluation.seed,
                sampling=replace(c.sampling, height=c.evaluation.height or c.sampling.height,
                                 width=c.evaluation.width or c.sampling.width))
    directory = directory or root / "evaluation" / f"step-{step:09d}" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=not publish)
    indices = tuple(range(len(dataset.rows))) if indices is None else tuple(indices)
    if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < len(dataset.rows) for i in indices):
        raise ValueError("evaluation indices must be distinct valid global rows")
    samples = []
    steps = c.evaluation.sampling_steps or c.sampling.steps
    schedule = _schedule(c, steps)
    device = next(parts.adapter.trainable_module.parameters()).device
    for start in range(0, len(indices), c.sampling.microbatch):
        batch_indices = indices[start : start + c.sampling.microbatch]
        rows = [dataset.rows[i] for i in batch_indices]
        prompts = [row.text for row in rows]
        predict = _predict(c, parts, prompts, 1)
        seeds = [c.seed + i for i in batch_indices]
        noise = torch.cat(
            [
                torch.randn(
                    _noise_shape(c, 1),
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device,
                    dtype=torch.bfloat16 if c.model.name == "flux" and c.training.precision == "bf16" else torch.float32,
                )
                for seed in seeds
            ]
        )
        cache = collect_rollout(
            predict.rollout if c.model.name == "flux" else predict,
            noise, schedule, selected=(steps - 1,), microbatch=c.sampling.microbatch,
            preserve_state_dtype=c.model.name == "flux",
            unselected_kind="cps_zero_noise"
            if c.model.name == "flux" and c.sampling.options.get("transition_kind") == "cps"
            else "ode",
        )
        result = _score(c, parts, cache.endpoints, prompts,
                        metadata=[row.metadata for row in rows], evaluation=True)
        for i, image in enumerate(quantized_rgb(result.pixels)):
            path = directory / f"{batch_indices[i]:06d}.png"
            image.save(path, format="PNG")
            score = weighted_score(
                {k: float(v[i]) for k, v in result.scores.raw.items()},
                result.scores.weights,
                space=result.scores.space,
                normalization=result.scores.normalization,
                diagnostics=None if result.scores.diagnostics is None else {
                    k: float(v[i]) for k, v in result.scores.diagnostics.items()
                },
            )
            samples.append(
                SampleRecord.from_file(
                    media_root=root,
                    path=path.relative_to(root).as_posix(),
                    sample_id=rows[i].sample_id,
                    prompt=prompts[i],
                    seed=seeds[i],
                    optimizer_step=step,
                    framecount=1,
                    fps=1.0,
                    scores=score,
                )
            )
    if not publish:
        return tuple(samples)
    return _publish_evaluation(c, dataset, step, root, directory, samples)


def _publish_evaluation(c, dataset, step, root, directory, samples):
    manifest = EvaluationManifest(
        optimizer_step=step,
        expected_sample_ids=tuple(r.sample_id for r in dataset.rows),
        samples=tuple(samples),
    )
    _atomic_json(directory / "manifest.json", json.loads(manifest.to_json()))
    audit = audit_manifest(manifest, media_root=root)
    if not audit.complete:
        raise RuntimeError("evaluation artifacts incomplete")
    summary = {
        "eval/optimizer_step": step,
        "eval/samples": len(samples),
        "eval/reward": sum(s.scores.weighted for s in samples) / len(samples),
        "manifest": str((directory / "manifest.json").resolve()),
    }
    for space in ("raw", "fixed_normalized"):
        values = getattr(samples[0].scores, space)
        if values is not None:
            for key in values:
                summary[f"eval/reward/{space}/{key}"] = sum(
                    getattr(sample.scores, space)[key] for sample in samples
                ) / len(samples)
    if samples[0].scores.diagnostics is not None:
        from ..rewards.geneval import summarize_diagnostics

        diagnostics = {key: torch.tensor([s.scores.diagnostics[key] for s in samples])
                       for key in samples[0].scores.diagnostics}
        summary.update({f"eval/diagnostics/{k}": v
                        for k, v in summarize_diagnostics(diagnostics).items()})
    _atomic_json(directory / "summary.json", summary)
    _atomic_json(root / "evaluation/latest.json", {
        "optimizer_step": step,
        "manifest": (directory / "manifest.json").relative_to(root).as_posix(),
        "summary": (directory / "summary.json").relative_to(root).as_posix(),
    })
    return summary


def run(c, *, resume=None, resume_rewind=False, evaluate_only=False):
    from ..training.resume import prepare_resume_config

    c, resume = prepare_resume_config(c, resume)
    validate_resume_request(resume, resume_rewind, evaluate_only)
    validate_config(c)
    if c.runtime.distributed == "ddp":
        from .image_ddp import run as run_ddp

        return run_ddp(c, resume=resume, resume_rewind=resume_rewind, evaluate_only=evaluate_only)
    if torch.distributed.is_initialized():
        raise ConfigError("single-device image runner must not enter an existing process group")
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
    validation = (
        PromptDataset.load(
            c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i"
        )
        if c.evaluation.enabled
        else None
    )
    root = Path(c.runtime.output_dir)
    validate_reward_prompts(c.reward, [row.text for row in data.rows],
                            metadata=[row.metadata for row in data.rows])
    if validation is not None:
        validate_reward_prompts(c.reward, [row.text for row in validation.rows],
                                metadata=[row.metadata for row in validation.rows])
    if resume is None:
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir():
        raise ConfigError("resume requires the original output directory")
    import fcntl

    with (root / ".owner.lock").open("a") as lock, ExitStack() as resources:
        resources.enter_context(tf32_policy(c.training.allow_tf32))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            _check_run_identity(c, root)
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = load_components(c)
        for scorer in parts.scorer.modules():
            close = getattr(scorer, "close", None)
            if callable(close):
                resources.callback(close)
        model = parts.adapter.trainable_module
        device = next(model.parameters()).device
        stream = PromptStream(data, seed=c.seed if c.data.sampler_seed is None else c.data.sampler_seed,
                          shuffle=c.data.shuffle, order_shards=c.data.order_shards,
                          drop_last=c.data.drop_last)
        generator = torch.Generator(device=device).manual_seed(c.seed)
        nft = NFTState(model, c.algorithm.options) if c.algorithm.name == "diffusionnft" else None
        grpo = (
            GRPOState(model, c.algorithm.options) if c.algorithm.name in GRPO_ALGORITHMS else None
        )
        algorithm_state = nft or grpo
        updates_per_rollout = (
            c.algorithm.options["updates_per_rollout"]
            if grpo is not None
            else c.algorithm.options.get("updates_per_rollout", 1)
            if nft is not None
            else c.algorithm.options.get("updates_per_rollout", 2)
        )
        stateful = {
            "prompts": stream,
            **(algorithm_state.stateful() if algorithm_state is not None else {}),
        }
        scaler = _scaler(c, device)
        if scaler is not None:
            stateful["grad_scaler"] = scaler
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=c.training.learning_rate,
            betas=c.training.betas,
            eps=c.training.epsilon,
            weight_decay=c.training.weight_decay,
        )
        progress = Progress()
        if resume:
            progress = load_checkpoint(
                resume,
                model=model,
                optimizer=optimizer,
                config_sha256=c.fingerprint(),
                stateful=stateful,
                generators={"sampling": generator},
            )
            if progress.optimizer_steps % updates_per_rollout or progress.optimizer_steps > c.training.max_updates:
                raise ConfigError("resume requires a complete rollout update boundary")
            if evaluate_only:
                if validation is None:
                    raise ConfigError("checkpoint evaluation requires a validation manifest")
                with algorithm_state.evaluation() if algorithm_state is not None else nullcontext():
                    return evaluate(c, parts, validation, progress.optimizer_steps, root)
            prepare_resume_history(c, root, progress, receipt=resume, rewind=resume_rewind)
            _restore_cost(c, root, progress)
            if (
                progress.optimizer_steps == c.training.max_updates
                and (root / "status.json").exists()
            ):
                # A completed no-op resume must not replace final costs with the
                # checkpoint's pre-publication snapshot.
                return
        else:
            _atomic_json(root / "resolved-config.json", c.to_dict())
            _atomic_json(
                root / "run.json",
                {
                    "kind": f"{c.model.name}_native_development",
                    "config_sha256": c.fingerprint(),
                    "parameters": parameter_inventory(model),
                    "device": str(device),
                    "data_sha256": data.sha256,
                },
            )
        clock = CostClock(progress, gpu_count=int(device.type == "cuda"))
        if validation and not resume:
            with algorithm_state.evaluation() if algorithm_state is not None else nullcontext():
                evaluate(c, parts, validation, 0, root)
        p, k = c.sampling.prompts_per_rollout, c.sampling.samples_per_prompt
        groups = torch.arange(p).repeat_interleave(k)
        sigmas = _schedule(c, c.sampling.steps)
        selected = art_training_positions(c.training, c.sampling.options.get("train_timesteps", ()))
        empty_rollouts = 0
        no_signal = NoSignalGuard(c.runtime.max_consecutive_no_signal_rollouts)
        with open_metrics(c, root) as log:
            while progress.optimizer_steps < c.training.max_updates:
                with clock.training_phase():
                    progress.attempts += 1
                    rows = stream.take(p)
                    predict = _predict(c, parts, [row.text for row in rows], k)
                    noise_dtype = (
                        _precision(c)
                        if (algorithm_state is not None or c.model.name == "flux") and c.training.precision != "fp32"
                        else torch.float32
                    )
                    shared_noise = c.algorithm.name == "dancegrpo" and c.sampling.options["same_latent"]
                    noise = torch.randn(
                        _noise_shape(c, p if shared_noise else p * k),
                        generator=generator,
                        device=device,
                        dtype=noise_dtype,
                    )
                    if shared_noise:
                        noise = noise.repeat_interleave(k, dim=0)
                    if c.sampling.options.get("antithetic"):
                        noise = antithetic_noise(noise, p, k)
                    if grpo is not None and c.algorithm.name == "flow_grpo" and c.model.name == "sd3":
                        # The full SD3 pipeline promotes prepared initial latents;
                        # the Fast pipeline promotes after its first transition.
                        noise = noise.float()
                    prompts = [row.text for row in rows for _ in range(k)]
                    if nft is not None:
                        from ..training.nft_sampling import collect_nft_endpoints

                        with nft.old.use():
                            endpoints = collect_nft_endpoints(
                                predict.rollout if c.model.name == "flux" else predict,
                                noise,
                                sigmas,
                                solver=c.sampling.options["solver"],
                                microbatch=c.sampling.microbatch,
                                quantize_model_time=c.model.name != "flux",
                            )
                    elif grpo is not None:
                        from ..training.grpo_sampling import collect_grpo_rollout

                        options = {
                            key: value
                            for key, value in c.sampling.options.items()
                            if key not in {"shift", "same_latent"}
                        }
                        options["pool"] = tuple(options["pool"])
                        cache = collect_grpo_rollout(
                            predict.rollout if c.model.name == "flux" else predict,
                            noise,
                            sigmas,
                            microbatch=c.sampling.microbatch,
                            generator=generator,
                            flux_precision=c.model.name == "flux",
                            **options,
                        )
                        endpoints = cache.endpoints
                    else:
                        cache = collect_rollout(
                            predict.rollout if c.model.name == "flux" else predict,
                            noise,
                            sigmas,
                            selected=selected,
                            microbatch=c.sampling.microbatch,
                            preserve_state_dtype=c.model.name == "flux",
                        )
                        endpoints = cache.endpoints
                    result = _score(c, parts, endpoints, prompts,
                                    metadata=[row.metadata for row in rows for _ in range(k)])
                    algorithm_metrics = {}
                    if nft is not None:
                        advantages = _policy_advantages(c, result.scores, prompts)
                        objective = prepare_nft_objective(
                            c, nft, predict, endpoints, sigmas, advantages, generator, device
                        )
                        windows = nft_windows(c, objective)
                    elif grpo is not None:
                        objective, windows, algorithm_metrics = prepare_grpo_update(
                            c, cache, predict, result.scores.weighted, prompts, generator, device,
                            advantages=_policy_advantages(c, result.scores, prompts),
                        )
                        if not windows:
                            empty_rollouts += 1
                            record = {
                                **clock.metrics(),
                                **algorithm_metrics,
                                "system/skipped_zero_advantage": 1,
                                **_reward_metrics(result.scores, "train"),
                            }
                            log.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                            log.flush()
                            _publish_cost(c, root, clock)
                            if empty_rollouts >= c.algorithm.options["max_empty_rollouts"]:
                                raise RuntimeError(
                                    "configured consecutive zero-advantage rollout limit reached; no optimizer/EMA updates applied"
                                )
                            continue
                        empty_rollouts = 0
                    else:
                        guidance_scores, algorithm_metrics = _art_guidance_scores(
                            c, result, prompts
                        )
                        objective, windows = _art_update(
                            c,
                            cache,
                            predict,
                            result,
                            groups,
                            p,
                            k,
                            selected,
                            generator,
                            device,
                            guidance_scores=guidance_scores,
                            scorer=lambda latents, idx: _score(
                                c, parts, latents, [prompts[i] for i in idx],
                                metadata=[rows[i // k].metadata for i in idx],
                            ).scores.weighted.float(),
                        )
                        algorithm_metrics.update(objective.diagnostics)
                        if not objective.has_guidance:
                            record = {**clock.metrics(), **algorithm_metrics,
                                      "system/skipped_zero_guidance": 1,
                                      **_reward_metrics(result.scores, "train")}
                            log.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                            log.flush()
                            _publish_cost(c, root, clock)
                            no_signal.skipped()
                            continue
                    for items in windows:
                        if grpo is not None:
                            grpo.before_update(progress.optimizer_steps)
                        metrics = accumulated_step(
                            model,
                            optimizer,
                            items,
                            objective,
                            microbatch=c.training.microbatch,
                            denominator=len(items),
                            max_grad_norm=c.training.grad_clip,
                            scaler=scaler,
                        )
                        progress.optimizer_steps += 1
                        no_signal.updated()
                        if nft is not None:
                            metrics.update(nft.after_update(progress.optimizer_steps,
                                refresh_old=progress.optimizer_steps % updates_per_rollout == 0))
                        elif grpo is not None:
                            grpo.after_update(progress.optimizer_steps)
                        metrics.update(algorithm_metrics)
                        if progress.optimizer_steps % updates_per_rollout == 0:
                            progress.completed_rollouts += 1
                        metrics.update(clock.metrics())
                        metrics.update(_reward_metrics(result.scores, "train"))
                        log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n")
                        log.flush()
                step = progress.optimizer_steps
                try:
                    if validation and c.evaluation.due(step, c.training.max_updates):
                        with (
                            algorithm_state.evaluation()
                            if algorithm_state is not None
                            else nullcontext()
                        ):
                            evaluate(c, parts, validation, step, root)
                    if c.runtime.checkpoint_due(step, c.training.max_updates):
                        clock.tick()
                        save_checkpoint(
                            root / "checkpoints",
                            model=model,
                            optimizer=optimizer,
                            progress=progress,
                            config_sha256=c.fingerprint(),
                            keep_last=c.runtime.checkpoint_keep,
                            stateful=stateful,
                            generators={"sampling": generator},
                        )
                finally:
                    _publish_cost(c, root, clock)
        _publish_cost(c, root, clock)
        clock.tick()
        _atomic_json(
            root / "status.json",
            {
                "status": "completed",
                "kind": f"{c.model.name}_native_development",
                "config_sha256": c.fingerprint(),
                **progress.state_dict(),
            },
        )


@torch.no_grad()
def _renoised_cache(c, cache, predict, generator, device):
    """Replace the visited ODE states by re-noised endpoints x_t = (1 - t) x0 + t eps (fresh eps per row and step),
    as NFT trains, and the old velocities by the rollout policy's prediction there. The targets (G, or w_t G) do not
    depend on the state, so only where the regression is evaluated changes: on the forward-process marginal, which
    every accurate sampler visits, instead of the 10-step ODE's own states."""
    rows_n, slots_n = cache.states.shape[:2]
    rows = torch.arange(rows_n)
    states, old = torch.empty_like(cache.states), torch.empty_like(cache.old_velocities)
    x0 = cache.endpoints.to(device).float()
    for k in range(slots_n):
        t = cache.sigmas[cache.indices(rows, torch.full_like(rows, k))]
        noise = torch.randn(x0.shape, generator=generator, device=device, dtype=torch.float32)
        states[:, k] = endpoint_renoising(x0, t.to(device), noise).cpu()
        for start in range(0, rows_n, c.training.microbatch):
            part = slice(start, start + c.training.microbatch)
            old[part, k] = predict(states[part, k].to(device), t[part].to(device), rows[part].to(device)).float().cpu()
    return replace(cache, states=states, old_velocities=old)


def _art_update(
    c, cache, predict, result, groups, p, k, selected, generator, device, *, guidance_scores=None, scorer=None,
    reference=None,
):
    if c.algorithm.options.get("training_states", "rollout") == "renoised":
        # old velocities come from the reference policy when there is one (the rollout policy then too)
        with reference.use() if reference is not None else nullcontext():
            cache = _renoised_cache(c, cache, predict, generator, device)
    rewards = result.scores.weighted if guidance_scores is None else guidance_scores
    stats = art_scalar_covariance(
        cache.endpoints,
        rewards,
        groups,
        p,
        **{"zero_signal_mode": "exact", **c.algorithm.options["covariance"]},
    )
    directions = stats["group_directions"][groups]
    diagnostics = {}
    statewise = c.algorithm.options.get("statewise", {"mode": "shared"})
    if statewise.get("smooth"):
        from ..algorithms import statewise as sw

        directions = sw.smooth_directions(directions, statewise["smooth"])
    if statewise["mode"] != "shared":
        directions, diagnostics = _statewise_directions(
            statewise, cache, predict, directions, groups, stats, device, rewards, scorer=scorer
        )
    if "hybrid" in c.algorithm.options:
        directions, extra = _hybrid_directions(c.algorithm.options["hybrid"], cache, directions, rewards, groups)
        diagnostics = {**diagnostics, **extra}
    if c.model.name == "flux" and c.training.precision == "bf16":
        # Historical FLUX casts group directions to the rollout latent dtype
        # before the loss's second normalization and corrective-mask test.
        directions = directions.bfloat16()
    objective = ARTObjective(
        cache,
        predict,
        directions,
        stats["group_guidance_magnitudes"][groups],
        torch.full((p * k,), c.algorithm.options["restore_zero_signal"], dtype=torch.bool),
        device,
        options=c.algorithm.options["loss"],
        reconstruct_from_mean=c.model.name == "flux",
        diagnostics=diagnostics,
    )
    # The one-window setting is the explicit restoration ablation.
    order = torch.randperm(p * k, generator=generator, device=device).cpu().tolist()
    windows = prompt_disjoint_windows(
        groups, len(selected), updates=c.algorithm.options.get("updates_per_rollout", 2), order=order
    )
    return objective, windows


@torch.no_grad()
def _hybrid_directions(options, cache, directions, rewards, groups):
    """Group target plus per-sample residual: D_i(x_t) = (group part) + eta_t a_i (x0_i - x0_hat_old(x_t)) / t.

    On re-noised states x_t = (1 - t) x0_i + t eps, a_i (x0_i - x0_hat_old(x_t)) / t is the single-sample estimate of
    the statewise tilt that NFT regresses onto (paper, Prop. nft): unbiased, but noisy where x_t says little about x0_i.
    On the ODE's own states x0_i is the endpoint of the trajectory through x_t, and the residual is the part of that
    endpoint the posterior mean averages out, pulled toward for good samples and away for bad ones.
    The group part (G, or w_t G) is ART's low-variance estimate, exact at t = 1. a_i follows NFT's advantage mapping:
    prompt-centered rewards over the (local) batch std, clipped to [-clip, clip] and divided by clip.
    """
    rows_n, slots_n = cache.states.shape[:2]
    rows = torch.arange(rows_n)
    steps = torch.stack([cache.indices(rows, torch.full_like(rows, k)) for k in range(slots_n)], 1)
    sigma = cache.sigmas.cpu()[steps].float()
    eta = torch.tensor(options["sample_weights"], dtype=torch.float32)[steps]
    clip = float(options.get("adv_clip", 5.0))
    r = rewards.detach().double().cpu()
    centered = torch.empty_like(r)
    for g in groups.unique():
        mask = groups == g
        centered[mask] = r[mask] - r[mask].mean()
    adv = (centered / (r.std(unbiased=False) + 1e-4)).clamp(-clip, clip).float() / clip
    directions = directions.float().cpu()
    if directions.ndim == cache.states.ndim - 1:  # one shared direction per row -> one per (row, slot)
        directions = directions[:, None].expand(-1, slots_n, *directions.shape[1:])
    shape = (rows_n, slots_n) + (1,) * (cache.states.ndim - 2)
    xhat = cache.states - sigma.reshape(shape) * cache.old_velocities
    sample = (eta * adv[:, None]).reshape(shape) * (cache.endpoints[:, None] - xhat) / sigma.reshape(shape)
    rms = lambda x: x.square().flatten(2).mean(2).sqrt().mean(0)  # noqa: E731 -- per slot
    group_rms, sample_rms = rms(directions), rms(sample)
    return directions + sample, {
        **{f"hybrid/group_rms_slot{k}": float(group_rms[k]) for k in range(slots_n)},
        **{f"hybrid/sample_rms_slot{k}": float(sample_rms[k]) for k in range(slots_n)},
    }


@torch.no_grad()
def _kernel_directions(options, cache, groups, rewards, out):
    """Low-pass posterior-weighted group covariance as the per-state target.

    At a state x_t of row i, endpoint j of the same prompt group gets the weight of the forward-process likelihood of
    the f x f average-pooled state, N(pool(x_t); (1 - t) pool(x0_j), h t^2 / f^2 I) (the pooled noise has variance
    t^2 / f^2), normalized over the group; the target is the weighted covariance of (R, x0). At t = 1 the weights are
    uniform and this is the group covariance (ART's G). As t decreases it becomes the covariance among the endpoints
    whose coarse structure the state has already committed to: a within-mode tilt that also shrinks on its own.
    normalize=group divides by the RMS of the uniform-weight covariance (so it equals G at t = 1 and keeps the decay);
    normalize=state rescales every state's target to unit RMS (ART's magnitude, kernel direction).
    """
    f, h = options.get("pool", 8), float(options.get("bandwidth", 1.0))
    rows_n, slots_n = cache.states.shape[:2]
    r = rewards.detach().float().cpu()
    x0 = cache.endpoints.float().cpu()
    x0_lp = torch.nn.functional.avg_pool2d(x0, f)
    ess = torch.zeros(slots_n)
    for g in groups.unique():
        members = (groups == g).nonzero().flatten()
        rg, xg = r[members], x0[members]
        centered = xg - xg.mean(0)
        base = ((rg - rg.mean()).reshape(-1, *([1] * (xg.ndim - 1))) * centered).mean(0)
        base_rms = base.square().mean().sqrt()
        for slot in range(slots_n):
            steps = cache.indices(members, torch.full_like(members, slot))
            t = cache.sigmas[steps].float().clamp_min(1e-3)
            st_lp = torch.nn.functional.avg_pool2d(cache.states[members, slot].float(), f)
            d2 = (st_lp[:, None] - (1 - t).reshape(-1, 1, *([1] * (x0_lp.ndim - 1))) * x0_lp[members][None]) \
                .flatten(2).square().sum(-1)
            w = torch.softmax(-d2 / (2 * h * (t.square() / f**2))[:, None], dim=-1)  # (K rows, K endpoints)
            ess[slot] += float((1 / w.square().sum(-1)).sum())
            rbar = w @ rg
            xbar = torch.einsum("ik,k...->i...", w, xg)
            cov = torch.einsum("ik,ik,ik...->i...", w, rg[None] - rbar[:, None], xg[None] - xbar[:, None])
            if options.get("normalize", "group") == "state":
                scale = cov.flatten(1).square().mean(1).sqrt().clamp_min(1e-12)
                out[members, slot] = cov / scale.reshape(-1, *([1] * (cov.ndim - 1)))
            else:
                out[members, slot] = cov / base_rms.clamp_min(1e-12) if base_rms > 0 else torch.zeros_like(cov)
    rms = out.flatten(2).square().mean(2).sqrt().mean(0)
    return out, {**{f"statewise/kernel_ess_slot{k}": float(ess[k] / rows_n) for k in range(slots_n)},
                 **{f"statewise/kernel_rms_slot{k}": float(rms[k]) for k in range(slots_n)}}


@torch.no_grad()
def _scaled_directions(options, cache, predict, directions, device, out, microbatch):
    """schedule / shrink: per-(row, slot) scalar multiples of the group direction G."""
    from ..algorithms import statewise as sw

    rows_n, slots_n = cache.states.shape[:2]
    rows = torch.arange(rows_n)
    steps = torch.stack([cache.indices(rows, torch.full_like(rows, k)) for k in range(slots_n)], 1)
    sigma = cache.sigmas.cpu()[steps].float()
    if options["mode"] == "schedule":
        weights = torch.tensor(options["weights"], dtype=torch.float32)
        scale = weights[steps.clamp_max(len(weights) - 1)]
    else:
        along = torch.zeros(rows_n, slots_n)
        for k in range(slots_n):
            for start in range(0, rows_n, microbatch):
                r = rows[start:start + microbatch]
                along[r, k] = sw.posterior_variance_along(
                    predict, cache.states[r, k].to(device), sigma[r, k].to(device), r.to(device),
                    directions[r].to(device).float(), delta=options.get("delta", 0.05), microbatch=microbatch,
                ).cpu()
        below = sigma < 1 - 1e-6
        ref = along[rows, below.float().argmax(1)]  # first trained state below sigma = 1
        ratio = (along / ref[:, None]).nan_to_num(0.0).clamp(0.0, 1.0)
        scale = torch.where(below, ratio, torch.ones_like(ratio))
    for k in range(slots_n):
        out[:, k] = directions.float().cpu() * scale[:, k].reshape(-1, *([1] * (directions.ndim - 1)))
    return out, {f"statewise/scale_slot{k}": float(scale[:, k].mean()) for k in range(slots_n)}


@torch.no_grad()
def _zo_directions(options, cache, predict, directions, groups, stats, scorer, device, out, microbatch):
    """Zeroth-order Tweedie pullback: Sigma_{0|t} grad R(x0_i) / sigma in G's units.

    Per trajectory, antithetic reward differences at its own clean endpoint along an orthonormal
    basis of the group's centered endpoints (K - 1 data-manifold directions, or `zo_dirs` random
    combinations of them) give the gradient projected on that span. Each state pulls it back with
    (sigma / alpha) J_x0hat of the frozen base model (LoRA disabled): the current policy's
    Jacobian, amplified by sigma / alpha near pure noise, feeds training back into its own target.
    States at sigma = 1 keep G. Per-state RMS is capped at `max_rms` (G has RMS 1).
    """
    from ..algorithms import statewise as sw

    rows_n, slots_n = cache.states.shape[:2]
    groups = groups.to(torch.long).cpu()
    endpoints = cache.endpoints
    step, max_rms = options.get("zo_step", 0.05), options.get("max_rms", 1.0)
    score_mb = options.get("score_microbatch", 24)
    grads = torch.zeros((rows_n, *endpoints.shape[1:]), dtype=torch.float32)
    for g in groups.unique().tolist():
        idx = (groups == g).nonzero().flatten()
        x = endpoints[idx].float().to(device)
        centered = (x - x.mean(0)).flatten(1)
        basis = torch.linalg.qr(centered.T)[0][:, : len(idx) - 1].T  # (K - 1, D)
        if options.get("zo_dirs") and options["zo_dirs"] < len(basis):
            mix = torch.linalg.qr(torch.randn(len(basis), len(basis), device=device))[0][:, : options["zo_dirs"]]
            basis = mix.T @ basis
        h = step * centered.shape[1] ** 0.5
        for i in idx.tolist():
            base = endpoints[i].float().to(device).flatten()
            pert = torch.cat([base + h * basis, base - h * basis]).reshape(-1, *endpoints.shape[1:])
            scores = torch.cat([
                scorer(pert[a:a + score_mb].to(endpoints.dtype), [i] * len(pert[a:a + score_mb])).to(device)
                for a in range(0, len(pert), score_mb)
            ])
            slopes = (scores[: len(basis)] - scores[len(basis):]) / (2 * h)
            grads[i] = (slopes[:, None] * basis).sum(0).reshape(endpoints.shape[1:]).cpu()
    scale = stats["group_covariance_rms"].float().cpu()[groups].clamp_min(1e-12)
    active = (directions.flatten(1).abs().sum(1) > 0).cpu()
    peft_model = predict.adapter.transformer

    def base_predict(state, sigma, rows):
        with peft_model.disable_adapter():
            return predict(state, sigma, rows)

    rows = torch.arange(rows_n)
    metrics = {}
    for k in range(slots_n):
        sigma = cache.sigmas.cpu()[cache.indices(rows, torch.full_like(rows, k))].float()
        clipped = 0
        for start in range(0, rows_n, microbatch):
            r = rows[start:start + microbatch]
            moved = sw.pullback_transport(
                base_predict, cache.states[r, k].to(device), sigma[r].to(device), r.to(device),
                grads[r].to(device), directions[r].to(device).float() * scale[r].to(device).reshape(-1, *([1] * (directions.ndim - 1))),
                delta=options.get("delta", 0.05), microbatch=microbatch,
            ).cpu() / scale[r].reshape(-1, *([1] * (directions.ndim - 1)))
            rms = sw.per_state_rms(moved)
            factor = (max_rms / rms.clamp_min(1e-12)).clamp(max=1.0)
            clipped += int((factor < 1).sum())
            moved = moved * factor.reshape(-1, *([1] * (moved.ndim - 1))) * active[r].reshape(-1, *([1] * (moved.ndim - 1)))
            out[r, k] = moved
        metrics[f"statewise/rms_slot{k}"] = float(sw.per_state_rms(out[:, k]).mean())
        metrics[f"statewise/clipped_slot{k}"] = clipped / rows_n
        metrics[f"statewise/cos_shared_slot{k}"] = float(torch.nn.functional.cosine_similarity(
            out[:, k].flatten(1), directions.float().cpu().flatten(1), dim=1).mean())
    return out, metrics


@torch.no_grad()
def _statewise_directions(options, cache, predict, directions, groups, stats, device, rewards, *, scorer=None):
    """Per-(row, slot) transported guidance, frozen on CPU like the replay cache."""
    from ..algorithms import statewise as sw

    mode = options["mode"]
    rows_n, slots_n = cache.states.shape[:2]
    groups = groups.to(torch.long).cpu()
    endpoints = cache.endpoints.float()
    power = lam = coefficients = None
    if mode == "pullback" and options.get("inverse", "spectral") == "ridge":
        coefficients = sw.ridge_coefficients(endpoints, rewards.detach().float().cpu(), groups, directions.cpu(),
                                             gamma=options.get("ridge", 1e-3))
    elif mode == "pullback":
        prior = sw.channel_power_spectrum(endpoints.to(device), groups)
        coefficients = sw.spectral_coefficients(directions.to(device), prior, options.get("ridge", 1e-3)).cpu()
    if mode == "spectral":
        power = torch.stack([sw.radial_power_spectrum(endpoints[groups == g].to(device))
                             for g in range(int(groups.max()) + 1)]).cpu()
    if mode == "scalar":
        lam = options.get("lam")
        if lam is None:
            per_group = torch.stack([(endpoints[groups == g] - endpoints[groups == g].mean(0)).square().mean()
                                     for g in range(int(groups.max()) + 1)])
            lam = per_group[groups]
    out = torch.empty((rows_n, slots_n, *directions.shape[1:]), dtype=torch.float32)
    cos_by_slot, rms_by_slot, kept_by_slot = [], [], []
    microbatch = options.get("microbatch", 8)
    if mode in ("schedule", "shrink"):
        return _scaled_directions(options, cache, predict, directions, device, out, microbatch)
    if mode == "kernel":
        return _kernel_directions(options, cache, groups, rewards, out)
    if mode == "zo":
        if scorer is None:
            raise RuntimeError("statewise.mode=zo needs a reward scorer for perturbed endpoints")
        return _zo_directions(options, cache, predict, directions, groups, stats, scorer, device, out, microbatch)
    for slot in range(slots_n):
        rows = torch.arange(rows_n)
        steps = cache.indices(rows, torch.full_like(rows, slot))
        sigma = cache.sigmas[steps].float()
        for start in range(0, rows_n, microbatch):
            r = rows[start:start + microbatch]
            g = directions[r].to(device).float()
            s = sigma[start:start + microbatch].to(device)
            kwargs = {}
            if mode in ("tweedie", "pullback"):
                kwargs = dict(states=cache.states[r, slot].to(device), rows=r.to(device), predict=predict,
                              delta=options.get("delta", 0.05), microbatch=microbatch)
                if mode == "pullback":
                    kwargs["coefficients"] = coefficients[r].to(device)
            elif mode == "spectral":
                kwargs = dict(power=power[groups[r]].to(device))
            elif mode == "scalar":
                kwargs = dict(lam=lam[r].to(device) if torch.is_tensor(lam) else lam)
            moved = sw.transport(mode, g, s, **kwargs)
            moved, cos = sw.guard_alignment(moved, g, options.get("guard_floor", -2.0))
            out[r, slot] = moved.cpu()
            cos_by_slot.append((slot, cos.cpu()))
            rms_by_slot.append((slot, sw.per_state_rms(moved).cpu()))
            kept_by_slot.append((slot, (cos > options.get("guard_floor", -2.0)).float().cpu()))
    metrics = {}
    for name, entries in (("cos_shared", cos_by_slot), ("rms", rms_by_slot), ("kept", kept_by_slot)):
        for slot in range(slots_n):
            values = torch.cat([v for s_, v in entries if s_ == slot])
            metrics[f"statewise/{name}_slot{slot}"] = float(values.mean())
    return out, metrics
