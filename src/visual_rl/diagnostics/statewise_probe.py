"""Exp-2: statewise guidance diagnostics on a pretrained SD3 policy.

For each probed prompt: roll out K ODE trajectories (as ART does), score them,
build ART's group direction G, then at every cached state draw M posterior
samples with DDPM-ancestral steps (the time reversal of forward noising) and
estimate the ground-truth statewise covariance Cov(R, x0 | x_t). Compares
shared/scalar/spectral/Tweedie/pullback/KDE estimates with it, with split-half
reliability so that ground-truth noise is not mistaken for estimator error.

Per state and estimator it records <est, GT> (unbiased, since the branches are
independent of the estimate), |est|^2 and <GT_a, GT_b> from disjoint branch halves
(unbiased for |Cov(R, x0 | x_t)|^2 / sigma^2). From these, offline analysis gets the
reliability-corrected cosine <est, GT> / sqrt(<GT_a, GT_b>) and the relative MSE of
any rescaled estimate c * est without the D-dimensional noise floor of |GT|^2.

Usage (one GPU):
  python -m visual_rl.diagnostics.statewise_probe --config <yaml> --out probe.json \
      --prompts 32 --k 12 --probe-per-prompt 2 --branches 32
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..algorithms import art_scalar_covariance
from ..algorithms import statewise as sw
from ..backends import sd3
from ..config import load_config
from ..data import PromptDataset
from ..prepare_assets import plan_environment, prepare_assets, validate_bindings
from ..training.rollout import collect_rollout


def _flat_cos(a, b):
    a, b = a.flatten(1).float(), b.flatten(1).float()
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


def _rms(x):
    return x.flatten(1).float().square().mean(1).sqrt()


@torch.no_grad()
def ancestral_branches(predict, state, sigma_index, sigmas, rows, m, refine, microbatch, generator):
    """M posterior samples per state from slot `sigma_index` down to 0: (n*m, ...)."""
    grid = []
    for hi, lo in zip(sigmas[sigma_index:-1].tolist(), sigmas[sigma_index + 1:].tolist()):
        grid.extend(hi + (lo - hi) * j / refine for j in range(refine))
    grid.append(0.0)
    x = state.repeat_interleave(m, 0)
    r = rows.repeat_interleave(m, 0)
    out = torch.empty_like(x, dtype=torch.float32)
    for start in range(0, len(x), microbatch):
        xb, rb = x[start:start + microbatch].float(), r[start:start + microbatch]
        for s_hi, s_lo in zip(grid[:-1], grid[1:]):
            v = predict(xb, torch.full((len(xb),), s_hi, device=xb.device), rb).float()
            x0 = xb - s_hi * v
            if s_lo <= 0:
                xb = x0
                break
            a_hi, a_lo = 1 - s_hi, 1 - s_lo
            a_ts = a_hi / a_lo
            var_ts = s_hi**2 - (a_ts**2) * s_lo**2
            mean = (a_ts * s_lo**2 / s_hi**2) * xb + (a_lo * var_ts / s_hi**2) * x0
            std = math.sqrt(max(var_ts * s_lo**2 / s_hi**2, 0.0))
            noise = torch.randn(xb.shape, generator=generator, device=xb.device)
            xb = mean + std * noise
        out[start:start + microbatch] = xb
    return out


@torch.no_grad()
def span_gradient(c, parts, prompt, endpoints, rows, step, microbatch):
    """Zeroth-order reward gradient at each endpoint in `rows`, projected on the group's span.

    Directions: an orthonormal basis of the K centered endpoints (K - 1 data-manifold directions).
    Antithetic differences R(x0 + h e_j) - R(x0 - h e_j), with h = step * sqrt(D) so that the
    perturbation has per-element RMS `step`. Returns (len(rows), *latent shape), float32.
    """
    x = endpoints.float()
    centered = (x - x.mean(0)).flatten(1)
    basis, _ = torch.linalg.qr(centered.T)  # (D, K) orthonormal columns
    basis = basis[:, : len(x) - 1].T  # (K - 1, D)
    h = step * centered.shape[1] ** 0.5
    out = []
    for i in rows.tolist():
        base = x[i].flatten()
        pert = torch.cat([base + h * basis, base - h * basis]).reshape(-1, *x.shape[1:])
        scores = []
        for start in range(0, len(pert), microbatch):
            chunk = pert[start:start + microbatch]
            scores.append(sd3._score(c, parts, chunk.to(endpoints.dtype), [prompt.text] * len(chunk),
                                     metadata=[prompt.metadata] * len(chunk)).scores.weighted.float().cpu())
        scores = torch.cat(scores)
        slopes = (scores[: len(basis)] - scores[len(basis):]) / (2 * h)
        out.append((slopes[:, None] * basis).sum(0).reshape(x.shape[1:]))
    return torch.stack(out)


def _cov(rewards, x0):
    rc = rewards - rewards.mean()
    return (rc.reshape(-1, *([1] * (x0.ndim - 1))) * (x0 - x0.mean(0))).sum(0) / (len(rewards) - 1)


def run(args):
    plan = plan_environment(args.config)
    prepare_assets(plan)
    c = load_config(args.config, {"runtime": {"distributed": "none", "output_dir": "/tmp/unused"}})
    validate_bindings(c, plan)
    torch.manual_seed(args.seed)
    parts = sd3.load_components(c)
    device = next(parts.adapter.trainable_module.parameters()).device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
    order = torch.randperm(len(data.rows), generator=torch.Generator().manual_seed(args.seed)).tolist()
    sigmas = sd3._schedule(c, c.sampling.steps)
    steps = len(sigmas) - 1
    rows_out, prompt_stats = [], []
    t0 = time.time()
    for pi, index in enumerate(order[: args.prompts]):
        if pi % args.shard_count != args.shard_index:
            continue
        prompt = data.rows[index]
        predict = sd3._predict(c, parts, [prompt.text], args.k)
        noise = torch.randn(sd3._noise_shape(c, args.k), generator=generator, device=device)
        cache = collect_rollout(predict, noise, sigmas, selected=tuple(range(steps)),
                                microbatch=args.microbatch)
        result = sd3._score(c, parts, cache.endpoints, [prompt.text] * args.k,
                            metadata=[prompt.metadata] * args.k)
        rewards = result.scores.weighted.float().cpu()
        endpoints = cache.endpoints.float()
        stats = art_scalar_covariance(endpoints, rewards, torch.zeros(args.k, dtype=torch.long), 1,
                                      zero_signal_mode="exact")
        if not bool(stats["group_active"][0]):
            continue
        g = stats["group_directions"][0].to(device)
        cov_k = stats["group_covariance"][0].to(device)
        scale = _rms(cov_k[None])[0]
        power = sw.radial_power_spectrum(endpoints.to(device))
        coef = sw.ridge_coefficients(endpoints, rewards, torch.zeros(args.k, dtype=torch.long),
                                     g.cpu().expand(args.k, *g.shape), gamma=args.ridge)[0].to(device)
        prior = sw.channel_power_spectrum(endpoints.to(device), torch.zeros(args.k, dtype=torch.long))
        coef_spec = sw.spectral_coefficients(g[None], prior, args.ridge)[0]
        # prior variance along G from the group (for posterior/prior shrinkage of G, offline)
        proj = (endpoints.to(device) - endpoints.to(device).mean(0)).flatten(1) @ g.flatten().float()
        g_prior_g = float(proj.square().sum() / (args.k - 1))
        lam = float((endpoints - endpoints.mean(0)).square().mean())
        probe_rows = torch.arange(args.probe_per_prompt)
        grads = None if args.only_kernels else span_gradient(c, parts, prompt, endpoints, probe_rows, args.zo_step,
                                                             args.microbatch).to(device)
        for slot in range(steps):
            sigma = float(sigmas[slot])
            states = cache.states[probe_rows, slot].to(device)
            rows = probe_rows.to(device)
            xs = ancestral_branches(predict, states, slot, sigmas, rows, args.branches, args.refine,
                                    args.microbatch, generator)
            prompts = [prompt.text] * len(xs)
            br = sd3._score(c, parts, xs.to(cache.endpoints.dtype), prompts,
                            metadata=[prompt.metadata] * len(xs)).scores.weighted.float().to(device)
            xs = xs.reshape(len(probe_rows), args.branches, *xs.shape[1:])
            br = br.reshape(len(probe_rows), args.branches)
            half = args.branches // 2
            gt = torch.stack([_cov(br[i], xs[i]) for i in range(len(probe_rows))]) / (sigma * scale)
            gt_a = torch.stack([_cov(br[i, :half], xs[i, :half]) for i in range(len(probe_rows))]) / (sigma * scale)
            gt_b = torch.stack([_cov(br[i, half:], xs[i, half:]) for i in range(len(probe_rows))]) / (sigma * scale)
            r_half = _flat_cos(gt_a, gt_b)
            signal = (gt_a.flatten(1).float() * gt_b.flatten(1).float()).sum(1)
            s = torch.full((len(probe_rows),), sigma, device=device)
            gg = g.expand(len(probe_rows), *g.shape)
            ests = {
                "shared": gg,
                "scalar": sw.scalar_transport(gg, s, lam),
                "spectral": sw.spectral_transport(gg, s, power),
            }
            for delta in ([] if args.only_kernels else args.deltas):
                ests[f"tweedie_d{delta:g}"] = sw.tweedie_transport(predict, states, s, rows, gg, delta=delta,
                                                                   microbatch=args.microbatch)
                ests[f"pullback_d{delta:g}"] = sw.pullback_transport(
                    predict, states, s, rows, coef.expand(len(probe_rows), *coef.shape), gg, delta=delta,
                    microbatch=args.microbatch)
                ests[f"pullspec_d{delta:g}"] = sw.pullback_transport(
                    predict, states, s, rows, coef_spec.expand(len(probe_rows), *coef_spec.shape), gg, delta=delta,
                    microbatch=args.microbatch)
                # zeroth-order pullback: Sigma_{0|t} grad R(x0_i) / sigma, in the ground truth's units
                ests[f"zo_span_d{delta:g}"] = sw.pullback_transport(
                    predict, states, s, rows, grads, gg * scale, delta=delta, microbatch=args.microbatch) / scale
                # Sigma_{0|t} G / sigma: no inverse needed; offline analysis rescales it
                ests[f"postcov_d{delta:g}"] = sw.pullback_transport(
                    predict, states, s, rows, gg, gg, delta=delta, microbatch=args.microbatch)
            # group residual covariance (Lemma 1): Cov(R, x0) - Cov(R, xhat(x_t)) is the intra-state term, so
            # Cov(R, x0 - xhat(x_t)) / sigma estimates the statewise tilt averaged over states at this level.
            # "residual" uses fresh forward-noised copies of the endpoints (unbiased), "residual_ode" the
            # rollout's own ODE states and cached velocities (free, approximate).
            all_rows = torch.arange(args.k, device=device)
            ep = endpoints.to(device)
            res = torch.zeros_like(g)
            residual_reps = 0 if args.only_kernels else args.residual_reps
            # own generator: the branch noise (and so the ground truth) stays identical to earlier probe runs
            res_gen = torch.Generator(device=device).manual_seed(args.seed + 7919 + 1000 * pi + slot)
            for _ in range(residual_reps):
                xt = (1 - sigma) * ep + sigma * torch.randn(ep.shape, generator=res_gen, device=device)
                v = torch.cat([predict(xt[a:a + args.microbatch], torch.full((len(xt[a:a + args.microbatch]),), sigma,
                                                                           device=device), all_rows[a:a + args.microbatch]).float()
                               for a in range(0, args.k, args.microbatch)])
                res += _cov(rewards.to(device), ep - (xt - sigma * v)) / (sigma * scale * residual_reps)
            if residual_reps:
                ests["residual"] = res.expand(len(probe_rows), *res.shape)
            xhat_all = cache.states[:, slot].to(device).float() - sigma * cache.old_velocities[:, slot].to(device).float()
            res_ode = _cov(rewards.to(device), ep - xhat_all) / (sigma * scale)
            ests["residual_ode"] = res_ode.expand(len(probe_rows), *res_ode.shape)
            xhat = states.float() - sigma * cache.old_velocities[probe_rows, slot].to(device).float()
            rc = (rewards - rewards.mean()).to(device)
            for h in args.kde_h:
                d2 = (states.float()[:, None] - (1 - sigma) * endpoints.to(device)[None]).flatten(2).square().sum(-1)
                w = torch.softmax(-d2 / (2 * h * max(sigma, 1e-3) ** 2), dim=-1)
                resid = endpoints.to(device)[None] - xhat[:, None]
                kde = (w * rc[None]).reshape(*w.shape, *([1] * (resid.ndim - 2))) * resid
                ests[f"kde_h{h:g}"] = kde.sum(1) / (sigma * scale)
                prompt_stats.append({"prompt": pi, "slot": slot, "kde_h": h,
                                     "ess": float((1 / w.square().sum(-1)).mean())})
            # low-pass posterior-weighted group covariance: weights from the forward-process likelihood of the
            # f x f average-pooled state, N(pool(x_t); (1 - t) pool(x0_j), t^2 / f^2 I) (the pooled noise has variance
            # t^2 / f^2), times a bandwidth multiplier h; then the self-normalized weighted covariance of (R, x0).
            # At t = 1 the weights are uniform and this is the group covariance (ART's G up to scale).
            rr = rewards.to(device).float()
            ep = endpoints.to(device).float()
            for f in args.kdelp_f:
                st_lp = torch.nn.functional.avg_pool2d(states.float(), f)
                ep_lp = torch.nn.functional.avg_pool2d(ep, f)
                d2 = (st_lp[:, None] - (1 - sigma) * ep_lp[None]).flatten(2).square().sum(-1)
                for h in args.kdelp_h:
                    w = torch.softmax(-d2 / (2 * h * max(sigma, 1e-3) ** 2 / f**2), dim=-1)  # (probes, K)
                    rbar = w @ rr
                    xbar = torch.einsum("pk,k...->p...", w, ep)
                    cov_w = torch.einsum("pk,pk,pk...->p...", w, rr[None] - rbar[:, None], ep[None] - xbar[:, None])
                    ests[f"kdelp_f{f}_h{h:g}"] = cov_w / (sigma * scale)
                    prompt_stats.append({"prompt": pi, "slot": slot, "kdelp_f": f, "kdelp_h": h,
                                         "ess": float((1 / w.square().sum(-1)).mean())})
            for name, est in ests.items():
                cos = _flat_cos(est, gt)
                dot = (est.flatten(1).float() * gt.flatten(1).float()).sum(1)
                norm2 = est.flatten(1).float().square().sum(1)
                for i in range(len(probe_rows)):
                    rows_out.append({
                        "prompt": pi, "traj": int(probe_rows[i]), "slot": slot, "sigma": sigma,
                        "estimator": name, "cos": float(cos[i]), "r_half": float(r_half[i]),
                        "est_rms": float(_rms(est[i:i + 1])[0]), "gt_rms": float(_rms(gt[i:i + 1])[0]),
                        "cos_shared": float(_flat_cos(est[i:i + 1], gg[i:i + 1])[0]),
                        "dot": float(dot[i]), "est_n2": float(norm2[i]), "signal_n2": float(signal[i]),
                        "g_est": float((est[i].flatten().float() * gg[i].flatten().float()).sum()),
                        "g_prior_g": g_prior_g,
                    })
            # spectral energy split of the ground truth (H2): share below 1/8 of Nyquist
            spec = torch.fft.fft2(gt.float(), norm="ortho").abs().square().mean(1)
            h_, w_ = spec.shape[-2:]
            fy = torch.fft.fftfreq(h_, device=device)[:, None]
            fx = torch.fft.fftfreq(w_, device=device)[None, :]
            low = ((fy.square() + fx.square()).sqrt() < 0.0625).float()
            low_share = (spec * low).flatten(1).sum(1) / spec.flatten(1).sum(1)
            gspec = torch.fft.fft2(g.float(), norm="ortho").abs().square().mean(0)
            prompt_stats.append({"prompt": pi, "slot": slot, "sigma": sigma,
                                 "gt_low_share": float(low_share.mean()),
                                 "g_low_share": float((gspec * low).sum() / gspec.sum()),
                                 "gt_mean_over_probes_rms": float(_rms(gt.mean(0, keepdim=True))[0])})
        print(f"[{time.time() - t0:7.0f}s] prompt {pi + 1}/{args.prompts} reward mean {rewards.mean():.4f}",
              flush=True)
    return {"config": vars(args), "rows": rows_out, "prompt_stats": prompt_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--probe-per-prompt", type=int, default=2)
    ap.add_argument("--branches", type=int, default=32)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--kde-h", type=float, nargs="+", default=[1.0, 32.768])
    ap.add_argument("--kdelp-f", type=int, nargs="+", default=[4, 8, 16], help="pooling factors of the low-pass kernel")
    ap.add_argument("--kdelp-h", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--only-kernels", action="store_true",
                    help="skip the Jacobian / zeroth-order / residual estimators (shared and kernel ones only)")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--zo-step", type=float, default=0.05, help="per-element RMS of the endpoint perturbation")
    ap.add_argument("--residual-reps", type=int, default=2, help="forward-noised copies per endpoint (residual)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print("wrote", out, len(res["rows"]), "rows")


if __name__ == "__main__":
    main()
