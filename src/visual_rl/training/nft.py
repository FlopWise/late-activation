"""Image NFT lifecycle: old-policy rollout, fresh re-noising, disjoint updates.

The old-policy EMA and optional evaluation EMA are independent. This implements
the standard mirror objective, not experimental proximal/pairwise variants.
"""

import math
from contextlib import nullcontext

import torch

from ..algorithms import nft_loss
from ..config import ConfigError
from .image_contracts import prompt_advantages as nft_advantages  # noqa: F401 -- public alias
from .image_contracts import sd3_schedule as nft_schedule
from .objectives import NFTObjective
from .rollout import endpoint_renoising
from .state import PolicyShadow


def _keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ConfigError(f"{label} requires exactly {sorted(names)}")


def validate_nft(c):
    a, s = c.algorithm.options, c.sampling.options
    is_flux = c.model.name == "flux"
    required = {"loss", "old_policy", "evaluation_ema"}
    if (not isinstance(a, dict)
            or set(a) - (required | {"updates_per_rollout", "multi_reward_advantage", "timestep_advantage_weights",
                                     "state_baseline", "continuous_times", "replay", "adapter_interval", "rollout_interval",
                                     "init_checkpoint"})
            or required - set(a)):
        raise ConfigError("NFT options require loss, old_policy and evaluation_ema")
    updates = a.get("updates_per_rollout", 1)
    if type(updates) is not int or updates not in (1, 2):
        raise ConfigError("NFT updates_per_rollout must be 1 or 2")
    if c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt % updates:
        raise ConfigError("NFT disjoint windows require divisible rollout rows")
    if (c.training.max_updates % updates or c.runtime.checkpoint_every % updates
            or c.evaluation.every_updates % updates
            or any(step % updates for step in (*c.evaluation.at_updates, *c.runtime.checkpoint_at_updates))):
        raise ConfigError("NFT budget and artifacts must align to complete rollout boundaries")
    _keys(a["old_policy"], {"rate", "maximum", "delay"}, "NFT old_policy")
    weights = a.get("timestep_advantage_weights")
    if weights is not None and (
        not isinstance(weights, list) or len(weights) != c.sampling.steps
        or not all(isinstance(w, (int, float)) and 0 <= w <= 1 for w in weights)
    ):
        raise ConfigError("NFT timestep_advantage_weights needs one weight in [0, 1] per sampling step")
    baseline = a.get("state_baseline")
    if baseline is not None:
        if (not isinstance(baseline, dict) or set(baseline) - {"weights", "consistency", "score_microbatch", "fit", "max_w"}
                or type(baseline.get("fit", False)) is not bool
                or "weights" not in baseline or type(baseline.get("score_microbatch", 8)) is not int
                or baseline.get("score_microbatch", 8) < 1):
            raise ConfigError("NFT state_baseline needs weights, and optionally consistency and a score_microbatch >= 1")
        if "max_w" in baseline and (not baseline.get("fit") or not isinstance(baseline["max_w"], (int, float))
                                    or not 0 < baseline["max_w"] <= 2):
            raise ConfigError("NFT state_baseline max_w needs fit: true and a value in (0, 2]")
        per_step = [baseline["weights"]] + ([baseline["consistency"]] if isinstance(baseline.get("consistency"), list) else [])
        if not all(isinstance(v, list) and len(v) == c.sampling.steps
                   and all(isinstance(w, (int, float)) and math.isfinite(w) for w in v) for v in per_step):
            raise ConfigError("NFT state_baseline weights / consistency need one finite value per sampling step")
        if not isinstance(baseline.get("consistency", 0.0), (int, float, list)):
            raise ConfigError("NFT state_baseline consistency must be a number or a per-step list")
        if is_flux or c.runtime.distributed != "ddp":
            raise ConfigError("NFT state_baseline is implemented for SD3 under the DDP runtime")
    if type(a.get("continuous_times", False)) is not bool or (a.get("continuous_times") and is_flux):
        raise ConfigError("NFT continuous_times must be a boolean and is implemented for SD3")
    for key in ("adapter_interval", "rollout_interval"):
        interval = a.get(key)
        if interval is not None and (
                not isinstance(interval, list) or len(interval) != 2 or is_flux
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in interval)
                or not 0 <= interval[0] < interval[1] <= 1):
            raise ConfigError(f"NFT {key} must be [low, high] with 0 <= low < high <= 1, for SD3")
    init = a.get("init_checkpoint")
    if init is not None and (
            not isinstance(init, dict) or set(init) - {"path", "weights"} or not isinstance(init.get("path"), str)
            or init.get("weights", "nft_eval_ema") not in ("model", "nft_eval_ema")):
        raise ConfigError("NFT init_checkpoint needs a path and optionally weights: model or nft_eval_ema")
    replay = a.get("replay")
    if replay is not None:
        _keys(replay, {"rollouts"}, "NFT replay")
        if type(replay["rollouts"]) is not int or replay["rollouts"] < 2:
            raise ConfigError("NFT replay rollouts must be an integer >= 2")
        if is_flux or c.runtime.distributed != "ddp" or baseline is not None:
            raise ConfigError("NFT replay is implemented for SD3 under the DDP runtime, without state_baseline")
    _keys(a["evaluation_ema"], {"enabled", "decay"}, "NFT evaluation_ema")
    names = {"solver", "train_timestep_count", "timestep_selection"}
    _keys(s, names if is_flux else names | {"shift"}, "NFT sampling")
    if s["solver"] not in ("euler", "dpm2"):
        raise ConfigError("NFT solver must be euler or dpm2")
    if is_flux and s["solver"] != "euler":
        raise ConfigError("native FLUX NFT uses the historical Euler ODE sampler")
    if s["timestep_selection"] not in ("random_per_row", "prefix"):
        raise ConfigError("NFT timestep_selection must be random_per_row or prefix")
    if (
        type(s["train_timestep_count"]) is not int
        or not 1 <= s["train_timestep_count"] <= c.sampling.steps
    ):
        raise ConfigError("NFT train_timestep_count must be within the sampling schedule")
    if not is_flux and c.sampling.guidance_scale != 1:
        raise ConfigError("native SD3 NFT currently supports the no-CFG recipe only")
    old, ema = a["old_policy"], a["evaluation_ema"]
    if type(old["delay"]) is not int or old["delay"] < 0:
        raise ConfigError("NFT old-policy delay must be a nonnegative update count")
    for value, upper in ((old["rate"], None), (old["maximum"], 1), (ema["decay"], 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
            or (upper is not None and value >= upper)
        ):
            raise ConfigError("invalid NFT EMA schedule")
    if type(ema["enabled"]) is not bool:
        raise ConfigError("NFT evaluation_ema.enabled must be boolean")
    loss = a["loss"]
    allowed = {"nft_beta", "adv_clip_max", "adv_mode", "eps"}
    if not isinstance(loss, dict) or set(loss) - allowed:
        raise ConfigError("unsupported NFT loss options; reference KL is not integrated")
    try:
        dummy = torch.ones(2, 1)
        nft_loss(dummy, dummy, dummy, dummy, torch.ones(2), torch.zeros(2), **loss)
        if is_flux:
            from .flux_contracts import flux_schedule

            flux_schedule(c.sampling.steps, height=c.sampling.height, width=c.sampling.width,
                          spatial_factor=c.model.options["spatial_factor"],
                          scheduler=c.model.options["scheduler"])
        else:
            nft_schedule(c.sampling.steps, s["shift"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid NFT settings: {exc}") from exc


def init_from_checkpoint(model, spec, seed):
    """Warm start for fine-tuning a finished run: load another run's trainable weights (its evaluation EMA unless
    weights: model) before the old policy and the evaluation EMA are created, so both start from them. The optimizer and
    the EMA schedules start afresh. `path` may hold {seed} and a glob that must match exactly one checkpoint."""
    import glob
    import os

    pattern = os.path.expandvars(spec["path"]).format(seed=seed)
    paths = sorted(glob.glob(pattern))
    if len(paths) != 1:
        raise ConfigError(f"NFT init_checkpoint must match one file, found {len(paths)}: {pattern}")
    saved = torch.load(paths[0], map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    key = spec.get("weights", "nft_eval_ema")
    if key != "model":
        shadow = saved["replicated_stateful"][key]
        _, unexpected = model.load_state_dict(shadow, strict=False)
        if unexpected or not shadow:
            raise ConfigError(f"NFT init_checkpoint: the {key} shadow does not match the model")
    print(f"warm start from {paths[0]} ({key})", flush=True)


class NFTState:
    def __init__(self, model, options):
        self.old = PolicyShadow(model, trainable_only=True)
        self.ema = (
            PolicyShadow(model, trainable_only=True)
            if options["evaluation_ema"]["enabled"]
            else None
        )
        self.options = options

    def stateful(self):
        result = {"nft_old_policy": self.old}
        if self.ema is not None:
            result["nft_eval_ema"] = self.ema
        return result

    def evaluation(self):
        return self.ema.use() if self.ema is not None else nullcontext()

    def after_update(self, successful_updates, *, refresh_old=True):
        if type(successful_updates) is not int or successful_updates < 1:
            raise ValueError("NFT refresh needs the one-based completed update count")
        if type(refresh_old) is not bool:
            raise ValueError("NFT old-policy refresh flag must be boolean")
        old = self.options["old_policy"]
        decay = min(max(successful_updates - old["delay"], 0) * old["rate"], old["maximum"])
        if refresh_old:
            self.old.update(decay)
        ema_decay = 0.0
        if self.ema is not None:
            ema_decay = min(
                (1 + successful_updates) / (10 + successful_updates),
                self.options["evaluation_ema"]["decay"],
            )
            self.ema.update(ema_decay)
        return {"nft/old_policy_decay": decay if refresh_old else 0.0,
                "nft/old_policy_refreshed": int(refresh_old),
                "nft/evaluation_ema_decay": ema_decay}


class EndpointReplay:
    """The endpoints of the last `rollouts` rollouts, with the advantages they got when sampled.

    Replaying them under the current old policy reuses rewards already paid for, so an update sees more endpoints and
    prompts without more sampling. The advantages are centered within their own prompt group, so a stale group still
    estimates Cov(a, x0) of the slightly older policy. Local to the rank and not checkpointed: it refills after a resume.
    """

    def __init__(self, rollouts):
        self.rollouts, self.entries = rollouts, []

    def extend(self, endpoints, advantages, prompts):
        self.entries = [*self.entries, (endpoints.cpu(), advantages.cpu(), list(prompts))][-self.rollouts:]
        return (torch.cat([e[0] for e in self.entries]), torch.cat([e[1] for e in self.entries]),
                [prompt for e in self.entries for prompt in e[2]])


def nft_windows(c, objective):
    """Partition shuffled endpoint rows, keeping every selected time of a row together."""
    updates = c.algorithm.options.get("updates_per_rollout", 1)
    width, remainder = divmod(len(objective.states), updates)
    if not width or remainder or width % c.sampling.options["train_timestep_count"]:
        raise ValueError("NFT disjoint windows must contain complete endpoint rows")
    return tuple(tuple(range(start, start + width))
                 for start in range(0, len(objective.states), width))


def state_baseline_shift(options, slot_indices, row_indices, times, states, old_predictions, denoised_reward,
                         reward_scale, group_size, *, advantages=None, info=None):
    """Advantage shift (1 - gamma_t) w_t (R(x0_hat_old(x_t)) - group mean) / reward_scale per training item.

    R(x0_hat_old(x_t)) depends on the state only, so subtracting it changes NFT's target by
    (1 - gamma_t) w_t times the consistency term E[a | x_t] e(x_t) / t and leaves the statewise tilt Cov(a, x0 | x_t)
    unchanged (paper, Prop. nft). gamma = 1 is plain NFT; gamma = 0 removes the predictable part of the advantage.
    With fit=true the non-zero weights only select the scored steps, and each step's w_t is the batch least-squares
    coefficient of the items' advantages on their centered R(x0_hat) (clipped to [0, 2]): no reward-specific probe.
    The fit uses the item's own reward through one scalar per step, an O(1 / batch) dependence.
    A step whose fitted w_t exceeds max_w gets no shift: there R(x0_hat) is nearly the reward itself, so what is left
    of the advantage is mostly the reward model's noise (replaces a hand-picked step mask, 10-31).
    """
    steps = len(options["weights"])
    gamma = options.get("consistency", 0.0)
    gamma = torch.tensor(gamma if isinstance(gamma, list) else [gamma] * steps, dtype=torch.float32)
    coef = torch.tensor(options["weights"], dtype=torch.float32)[slot_indices] * (1 - gamma[slot_indices])
    shift = torch.zeros(len(slot_indices))
    items = coef.nonzero().flatten()
    if not len(items):
        return shift
    xhat = states[items] - times[items].reshape((-1,) + (1,) * (states.ndim - 1)) * old_predictions[items]
    values = denoised_reward(xhat, row_indices[items]).float().cpu()
    # center within (prompt group, rollout step); the group mean is a constant of the other samples' states
    keys = (row_indices[items] // group_size) * steps + slot_indices[items]
    _, inverse = keys.unique(return_inverse=True)
    sums = torch.zeros(int(inverse.max()) + 1).index_add_(0, inverse, values)
    counts = torch.zeros_like(sums).index_add_(0, inverse, torch.ones_like(values))
    centered = (values - (sums / counts)[inverse]) / reward_scale
    if options.get("fit"):
        if advantages is None:
            raise ValueError("state_baseline.fit needs the items' advantages")
        a = advantages[items].float().cpu()
        for slot in slot_indices[items].unique():
            m = slot_indices[items] == slot
            w = float((a[m] @ centered[m]) / centered[m].square().sum().clamp_min(1e-12))
            w = min(max(w, 0.0), 2.0)
            coef[items[m]] = 0.0 if w > options.get("max_w", 2.0) else w * (1 - gamma[slot])
            if info is not None:
                info[f"nft/baseline_w_step{int(slot)}"] = w
    shift[items] = coef[items] * centered
    return shift


def trainable_slots(c, schedule, device):
    """Rollout steps an update may train: all of them, or those whose time is inside algorithm.options.adapter_interval."""
    interval = c.algorithm.options.get("adapter_interval")
    if interval is None:
        return torch.arange(len(schedule) - 1, device=device)
    times = schedule[:-1]
    return ((times >= interval[0]) & (times <= interval[1])).nonzero().flatten().to(device)


@torch.no_grad()
def prepare_nft_objective(c, state, predict, endpoints, schedule, advantages, generator, device, *,
                          denoised_reward=None, reward_scale=None, group_size=None):
    """Freeze all training states and old predictions before current-policy backward.

    Draw per-item fresh noise before physical batching; changing microbatch does
    not change the logical batch. Only one old-policy parameter swap is needed.
    With algorithm.options.state_baseline, `denoised_reward(latents, rows)` scores the old policy's posterior means
    and `reward_scale` is the advantage denominator (see state_baseline_shift).
    """
    rows, count = len(endpoints), c.sampling.options["train_timestep_count"]
    order = torch.randperm(rows, generator=generator, device=device)
    slots = []
    allowed = trainable_slots(c, schedule, device)
    if len(allowed) < count:
        raise ValueError(f"train_timestep_count {count} exceeds the {len(allowed)} steps inside adapter_interval")
    for _ in range(rows):
        if c.sampling.options["timestep_selection"] == "random_per_row":
            slots.append(allowed[torch.randperm(len(allowed), generator=generator, device=device)[:count]])
        else:
            slots.append(torch.arange(count, device=device))
    row_indices = order.repeat_interleave(count).cpu()
    slot_indices = torch.stack(slots).flatten().cpu()
    times = schedule[slot_indices]
    if c.algorithm.options.get("continuous_times"):
        # one uniform draw inside each step's interval instead of its grid point: the rollout visits only the grid
        # times, but the 40-step evaluation also visits the times between them
        low = schedule[slot_indices + 1]
        times = low + torch.rand(len(times), generator=generator, device=device).to(times) * (times - low)
    # statewise advantage scale: the RMS of a state-baselined advantage R - E[R | x_t] relative to R - mean(R);
    # a weight near 0 turns the mirror loss into regression toward the old policy at that step
    weights = c.algorithm.options.get("timestep_advantage_weights")
    scale = torch.ones(len(slot_indices)) if weights is None else torch.tensor(weights, dtype=torch.float32)[slot_indices]
    if c.model.name == "flux":
        times = (times * 1000.0) / 1000.0
    x0 = endpoints[row_indices].float().cpu()
    states = torch.empty_like(x0)
    old_predictions = torch.empty_like(x0)
    for i in range(len(x0)):
        if c.model.name == "flux":
            from ..models.flux import unpack_latents

            channels, height, width = x0.shape[1:]
            packed_noise = torch.randn((1, height * width // 4, channels * 4),
                                       generator=generator, device=device, dtype=torch.float32)
            noise = unpack_latents(packed_noise, height, width)
        else:
            noise = torch.randn(
                (1, *x0.shape[1:]), generator=generator, device=device, dtype=torch.float32
            )
        states[i : i + 1] = endpoint_renoising(
            x0[i : i + 1].to(device), times[i : i + 1].to(device), noise
        ).cpu()
    with state.old.use():
        for start in range(0, len(x0), c.training.microbatch):
            stop = start + c.training.microbatch
            old_predictions[start:stop] = (
                predict(
                    states[start:stop].to(device),
                    times[start:stop].to(device),
                    row_indices[start:stop].to(device),
                )
                .float()
                .cpu()
            )
    item_advantages = advantages[row_indices] * scale.to(advantages)
    baseline, info = c.algorithm.options.get("state_baseline"), {}
    if baseline is not None:
        if denoised_reward is None or reward_scale is None or group_size is None:
            raise ValueError("NFT state_baseline needs denoised_reward, reward_scale and group_size")
        item_advantages = item_advantages - state_baseline_shift(
            baseline, slot_indices, row_indices, times, states, old_predictions, denoised_reward, reward_scale,
            group_size, advantages=item_advantages, info=info).to(item_advantages)
    objective = NFTObjective(
        x0,
        states,
        times,
        old_predictions,
        row_indices,
        item_advantages,
        predict,
        device,
        options=c.algorithm.options["loss"],
        upcast_predictions=c.model.name == "flux",
    )
    objective.diagnostics = info
    return objective
