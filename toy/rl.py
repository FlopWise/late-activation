"""Exp-0b: ART-style online RL on analytic GMM prompts with different guidance estimators.

The pretrained policy is the exact GMM probability-flow velocity plus a zero-initialised
MLP residual shared across prompts, states and noise levels (playing the role of LoRA).
Every iteration rolls out K ODE trajectories per prompt on the SD3 10-step schedule,
computes ART's RMS-normalised group covariance G, maps it to each visited state with the
chosen estimator, and makes two disjoint sigma-weighted MSE updates toward v_old + D.

Estimators: shared (ART), flash (ART, train only sigma=1), flash3 (ART on the first three
slots), scalar, spectral (diagonal Wiener), tweedie (J_eps G via exact JVP of the current
policy), pullback ((sigma/alpha) J_x0hat a with the group ridge coefficient a), pullspec
(same with a = G / v, v the within-group variance pooled over the rollout), postcov
(Sigma_{0|t} G / sigma, no inverse), shrink (G times the posterior/prior variance ratio
along G, <G, Sigma_{0|t} G> / (sigma <G, Sigma_K G>)), zo (zeroth-order Tweedie pullback:
antithetic reward differences at x0_hat(x_t) along random directions, pulled back with
(sigma/alpha) J_x0hat; zo_base takes the Jacobian from the frozen base model, zo_hybrid uses G
for sigma > 0.8: sigma/alpha amplifies the learned residual's Jacobian at high noise and feeds
training back into its own target), zo_end (reward differences at the trajectory's own ODE
endpoint instead of x0_hat — a one-sample stand-in for E[grad R | x_t] in Stein's identity,
computed once per trajectory — with the base Jacobian), oracle_mag / oracle_dir (G's
direction with the oracle's per-state norm, and the oracle's direction with G's norm), oracle
(Cov(R, x0 | x_t)/sigma from DDPM-ancestral branches of the current policy).

Rewards: sigmoid (saturating), quadratic (distance to an off-mode target; finite optimum
inside the data's support, so drift past it lowers reward).

Usage: python -m toy.rl --out results/toy/rl.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.func import jvp

from .estimators import ridge_coefficient
from .gmm import power_law_spectrum

SD3_SIGMAS = [3 * s / (1 + 2 * s) for s in [1 - i / 10 for i in range(10)]] + [0.0]


class Prompts:
    """P stacked diagonal GMMs with a shared power-law spectrum."""

    def __init__(self, n, d, modes, beta, mode_scale, gen, device, reward="sigmoid"):
        lam = power_law_spectrum(d, beta).to(device)
        self.means = torch.randn(n, modes, d, generator=gen).to(device) * lam.sqrt() * mode_scale
        self.vars = (lam * (0.5 + torch.rand(n, modes, 1, generator=gen).to(device))).contiguous()
        self.logw = torch.log_softmax(torch.randn(n, modes, generator=gen).to(device) * 0.5, -1)
        a = torch.randn(n, d, generator=gen).to(device)
        self.reward_dir = a / a.norm(dim=-1, keepdim=True)
        cov = self.cov_diag()
        self.reward_sd = ((self.reward_dir.square() * cov).sum(-1)).sqrt()
        self.target = self.means[:, 0] + 0.5 * lam.sqrt() * torch.randn(n, d, generator=gen).to(device)
        self.kind = reward
        self.d = d

    def cov_diag(self):
        w = self.logw.exp()[..., None]
        mean = (w * self.means).sum(1)
        return (w * (self.vars + self.means.square())).sum(1) - mean.square()

    def denoise(self, x, t, c):
        """Exact E[x0 | x_t] for prompts c (n,), states x (n, d), scalar or (n,) t."""
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(len(x))[:, None, None]
        a, s = 1 - t, t
        mu, var, logw = self.means[c], self.vars[c], self.logw[c]
        var_t = a * a * var + s * s
        diff = x[:, None] - a * mu
        logp = -0.5 * (diff.square() / var_t + var_t.log()).sum(-1) + logw
        w = torch.softmax(logp, -1)
        post = mu + (a * var / var_t) * diff
        return (w[..., None] * post).sum(1)

    def log_prob(self, x0, c):
        """Log-density of endpoints under the pretrained prompt GMM (drift / reward-hacking metric)."""
        mu, var, logw = self.means[c], self.vars[c], self.logw[c]
        diff = x0[:, None] - mu
        comp = -0.5 * (diff.square() / var + var.log() + math.log(2 * math.pi)).sum(-1)
        return torch.logsumexp(comp + logw, -1)

    def reward(self, x0, c):
        if self.kind == "quadratic":
            return -(x0 - self.target[c]).square().mean(-1)
        z = (x0 * self.reward_dir[c]).sum(-1) / self.reward_sd[c]
        return torch.sigmoid(2.0 * z)


class Residual(nn.Module):
    def __init__(self, d, n_prompts, width=256):
        super().__init__()
        self.embed = nn.Embedding(n_prompts, 32)
        self.net = nn.Sequential(nn.Linear(d + 32 + 16, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t, c):
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(len(x))
        freqs = torch.exp(torch.linspace(0, math.log(100.0), 8, device=x.device))
        temb = torch.cat([torch.sin(t[:, None] * freqs), torch.cos(t[:, None] * freqs)], -1)
        return self.net(torch.cat([x, self.embed(c), temb], -1))


class Policy:
    def __init__(self, prompts, residual):
        self.p, self.r = prompts, residual

    def velocity(self, x, t, c):
        """Diffusers-sign velocity eps - x0 = (x_t - x0_hat)/t plus the learned residual."""
        tt = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(len(x))[:, None]
        base = (x - self.p.denoise(x, t, c)) / tt.clamp_min(1e-4)
        return base + self.r(x, t, c)

    def eps_hat(self, x, t, c):
        tt = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(len(x))[:, None]
        return x + (1 - tt) * self.velocity(x, t, c)

    def x0_hat(self, x, t, c):
        tt = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(len(x))[:, None]
        return x - tt * self.velocity(x, t, c)


@torch.no_grad()
def rollout(policy, x1, c, sigmas):
    states, olds, x = [], [], x1
    for s_hi, s_lo in zip(sigmas[:-1], sigmas[1:]):
        v = policy.velocity(x, s_hi, c)
        states.append(x)
        olds.append(v)
        x = x + (s_lo - s_hi) * v
    return x, torch.stack(states, 1), torch.stack(olds, 1)


@torch.no_grad()
def ancestral_branches(policy, x_t, t, c, m, steps=20):
    """DDPM-ancestral samples from p(x0 | x_t) under the current policy: (n, m, d)."""
    n, d = x_t.shape
    x = x_t.repeat_interleave(m, 0)
    cc = c.repeat_interleave(m, 0)
    grid = torch.linspace(t, 0.0, steps + 1).tolist()
    for t_hi, t_lo in zip(grid[:-1], grid[1:]):
        x0 = policy.x0_hat(x, t_hi, cc)
        if t_lo <= 0:
            x = x0
            break
        a_hi, a_lo = 1 - t_hi, 1 - t_lo
        a_ts = a_hi / a_lo
        var_ts = t_hi**2 - (a_ts**2) * t_lo**2
        mean = (a_ts * t_lo**2 / t_hi**2) * x + (a_lo * var_ts / t_hi**2) * x0
        std = math.sqrt(max(var_ts * t_lo**2 / t_hi**2, 0.0))
        x = mean + std * torch.randn_like(x)
    return x.reshape(n, m, d)


def group_direction(x0, r, groups, n_groups):
    out = torch.zeros(n_groups, x0.shape[1], device=x0.device)
    for g in range(n_groups):
        sel = groups == g
        rc = r[sel] - r[sel].mean()
        mad = rc.abs().mean()
        if mad <= 0:
            continue
        cov = (rc[:, None] * (x0[sel] - x0[sel].mean(0))).sum(0) / (sel.sum() - 1) / mad
        out[g] = cov / cov.square().mean().sqrt().clamp_min(1e-5)
    return out


def statewise(mode, policy, g_rows, states, c_rows, x0, r, groups, n_groups, sigmas, args):
    """Per-state displacement D (rows, slots, d) in the units of ART's unit-RMS G."""
    rows, slots, d = states.shape
    out = torch.empty_like(states)
    centered = [x0[groups == g] - x0[groups == g].mean(0) for g in range(n_groups)]
    lam_scale = float(torch.cat(centered).square().mean().sqrt())
    if mode == "spectral":
        var = torch.stack([c.square().mean(0) for c in centered])
    if mode == "scalar":
        lam = torch.stack([c.square().mean() for c in centered])
    if mode == "pullspec":
        pooled = torch.cat(centered).square().sum(0) / (len(x0) - n_groups)
        coef = g_rows / (pooled + 1e-3 * pooled.mean())
    if mode == "pullback":
        coef = torch.zeros_like(g_rows)
        for gi in range(n_groups):
            sel = groups == gi
            a = ridge_coefficient(x0[sel], r[sel])
            fitted = centered[gi].T @ (centered[gi] @ a) / (int(sel.sum()) - 1)
            target = g_rows[sel][0]
            coef[sel] = a * (fitted @ target) / fitted.square().sum().clamp_min(1e-12)
    if mode == "shrink":
        # prior variance along G, leave-one-out: G is built from the same samples, so projecting
        # them on the full G picks up each sample's own contribution
        along = []
        for gi in range(n_groups):
            xs, rs = x0[groups == gi], r[groups == gi]
            proj = []
            for i in range(len(xs)):
                keep = torch.arange(len(xs), device=xs.device) != i
                xk, rk = xs[keep], rs[keep]
                direction = ((rk - rk.mean())[:, None] * (xk - xk.mean(0))).sum(0)
                direction = direction / direction.norm().clamp_min(1e-12)
                proj.append(((xs[i] - xk.mean(0)) @ direction).square())
            along.append(torch.stack(proj).mean() * g_rows[groups == gi][0].square().sum())
        prior_along = torch.stack(along)[groups]
    if mode.startswith("oracle") or mode.startswith("zo"):
        cov_k = torch.stack([((r[groups == g] - r[groups == g].mean())[:, None] * centered[g]).sum(0)
                             / (int((groups == g).sum()) - 1) for g in range(n_groups)])
        rms_k = cov_k.square().mean(-1).sqrt().clamp_min(1e-8)[groups]
    for k in range(slots):
        s = sigmas[k]
        snr = ((1 - s) / s) ** 2
        g = g_rows
        if mode in ("shared", "flash", "flash3") or s >= 1.0:
            out[:, k] = g
        elif mode == "scalar":
            out[:, k] = g / (s * (1 + snr * lam[groups][:, None]))
        elif mode == "spectral":
            out[:, k] = g / (s * (1 + snr * var[groups]))
        elif mode == "tweedie":
            _, jg = jvp(lambda x: policy.eps_hat(x, s, c_rows), (states[:, k],), (g,))
            out[:, k] = jg.detach()
        elif mode in ("pullback", "pullspec"):
            _, ja = jvp(lambda x: policy.x0_hat(x, s, c_rows), (states[:, k],), (coef,))
            out[:, k] = (s / (1 - s)) * ja.detach()
        elif mode in ("postcov", "shrink"):
            _, jg = jvp(lambda x: policy.x0_hat(x, s, c_rows), (states[:, k],), (g,))
            post = (s / (1 - s)) * jg.detach()  # Sigma_{0|t} G / sigma
            if mode == "postcov":
                out[:, k] = post
            else:
                out[:, k] = g * ((post * g).sum(-1) / prior_along.clamp_min(1e-12))[:, None]
        elif mode == "zo_hybrid" and s > 0.8:
            out[:, k] = g
        elif mode.startswith("zo"):
            with torch.no_grad():
                xh = x0 if mode == "zo_end" else policy.x0_hat(states[:, k], s, c_rows)
                h = args.zo_step * lam_scale
                u = torch.randn(rows, args.zo_dirs, d, device=states.device)
                plus = policy.p.reward((xh[:, None] + h * u).reshape(-1, d), c_rows.repeat_interleave(args.zo_dirs))
                minus = policy.p.reward((xh[:, None] - h * u).reshape(-1, d), c_rows.repeat_interleave(args.zo_dirs))
                slope = ((plus - minus) / (2 * h)).reshape(rows, args.zo_dirs)
                grad = (slope[..., None] * u).mean(1)  # E[u u^T] = I
            if mode in ("zo_base", "zo_end"):
                _, jgrad = jvp(lambda x: policy.p.denoise(x, s, c_rows), (states[:, k],), (grad,))
            else:
                _, jgrad = jvp(lambda x: policy.x0_hat(x, s, c_rows), (states[:, k],), (grad,))
            out[:, k] = ((s / (1 - s)) * jgrad.detach()) / rms_k[:, None]
        elif mode.startswith("oracle"):
            with torch.no_grad():
                xs = ancestral_branches(policy, states[:, k], s, c_rows, args.branches)
                rb = policy.p.reward(xs.reshape(-1, d), c_rows.repeat_interleave(args.branches)).reshape(rows, -1)
                rc = rb - rb.mean(1, keepdim=True)
                cov = (rc[..., None] * (xs - xs.mean(1, keepdim=True))).sum(1) / (args.branches - 1)
                truth = cov / (s * rms_k[:, None])
                if mode == "oracle_mag":
                    truth = g * (truth.norm(dim=-1) / g.norm(dim=-1).clamp_min(1e-12))[:, None]
                elif mode == "oracle_dir":
                    truth = truth * (g.norm(dim=-1) / truth.norm(dim=-1).clamp_min(1e-12))[:, None]
                out[:, k] = truth
        else:
            raise ValueError(mode)
    return out


def train(args, mode, seed, device):
    gen = torch.Generator().manual_seed(1000 + args.task_seed)
    prompts = Prompts(args.prompts, args.dim, args.gmm_modes, args.beta, args.mode_scale, gen, device, args.reward)
    torch.manual_seed(seed)
    residual = Residual(args.dim, args.prompts).to(device)
    policy = Policy(prompts, residual)
    opt = torch.optim.Adam(residual.parameters(), lr=args.lr)
    sig = torch.tensor(SD3_SIGMAS, device=device)
    curve = []
    eval_c = torch.arange(args.prompts, device=device).repeat_interleave(args.eval_k)
    eval_noise = torch.randn(len(eval_c), args.dim, generator=torch.Generator().manual_seed(7)).to(device)
    for it in range(args.iters + 1):
        if it % args.eval_every == 0:
            x0e, _, _ = rollout(policy, eval_noise, eval_c, SD3_SIGMAS)
            re = prompts.reward(x0e, eval_c)
            spread = x0e.reshape(args.prompts, args.eval_k, -1).std(1).mean()
            logp = prompts.log_prob(x0e, eval_c)
            curve.append({"iter": it, "reward": float(re.mean()), "spread": float(spread),
                          "base_logp": float(logp.mean()), "base_logp_median": float(logp.median())})
        if it == args.iters:
            break
        c_prompts = torch.randperm(args.prompts, device=device)[: args.per_rollout]
        c_rows = c_prompts.repeat_interleave(args.k)
        groups = torch.arange(args.per_rollout, device=device).repeat_interleave(args.k)
        x0, states, olds = rollout(policy, torch.randn(len(c_rows), args.dim, device=device), c_rows, SD3_SIGMAS)
        r = prompts.reward(x0, c_rows)
        g = group_direction(x0, r, groups, args.per_rollout)[groups]
        disp = statewise(mode, policy, g, states, c_rows, x0, r, groups, args.per_rollout, SD3_SIGMAS, args)
        slots = {"flash": [0], "flash3": [0, 1, 2]}.get(mode, list(range(states.shape[1])))
        target = (olds - disp).detach()  # diffusers sign: v_code target = v_old - D
        perm = torch.randperm(len(c_rows), device=device)
        order = torch.cat([perm[groups[perm] == gg] for gg in range(args.per_rollout)])
        windows = [order.reshape(args.per_rollout, args.k)[:, : args.k // 2].flatten(),
                   order.reshape(args.per_rollout, args.k)[:, args.k // 2:].flatten()]
        for rows in windows:
            loss = 0.0
            for k in slots:
                v = policy.velocity(states[rows, k], SD3_SIGMAS[k], c_rows[rows])
                loss = loss + sig[k] * (v - target[rows, k]).square().mean(-1)
            loss = (loss / len(slots)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0)
            opt.step()
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy/rl.json")
    ap.add_argument("--estimators", nargs="+",
                    default=["shared", "flash", "flash3", "scalar", "spectral", "tweedie", "pullback", "pullspec",
                             "oracle"])
    ap.add_argument("--reward", choices=["sigmoid", "quadratic"], default="sigmoid")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--per-rollout", type=int, default=8)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-k", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gmm-modes", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1.5)
    ap.add_argument("--mode-scale", type=float, default=2.0)
    ap.add_argument("--branches", type=int, default=64)
    ap.add_argument("--zo-dirs", type=int, default=8)
    ap.add_argument("--zo-step", type=float, default=0.1)
    ap.add_argument("--task-seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"config": {k: v for k, v in vars(args).items()}, "runs": []}
    for mode in args.estimators:
        for seed in range(args.seeds):
            t0 = time.time()
            curve = train(args, mode, seed, device)
            results["runs"].append({"mode": mode, "seed": seed, "curve": curve, "seconds": time.time() - t0})
            print(f"{mode:9s} seed {seed}: reward {curve[0]['reward']:.3f} -> {curve[-1]['reward']:.3f} "
                  f"spread {curve[-1]['spread']:.3f} base_logp {curve[0]['base_logp']:.1f} -> "
                  f"{curve[-1]['base_logp_median']:.1f} ({time.time() - t0:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
