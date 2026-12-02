"""Exp-0a: exact diagnostics of shared vs statewise guidance on analytic GMM prompts.

For every prompt we roll out K probability-flow ODE trajectories (as ART does),
compute ART's group covariance from their endpoints, and compare several
statewise estimators with the exact Cov(R, x0 | x_t) at the visited states.
Also measures H1 (inter-state share of the prompt covariance) and the
coarse-to-fine shift of the guidance spectrum.

Usage: python -m toy.diagnostics --out results/toy/diagnostics.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import estimators as E
from .gmm import ode_trajectories, random_prompt_gmm

SD3_SIGMAS = [3 * s / (1 + 2 * s) for s in [1 - i / 10 for i in range(10)]]  # shift=3, 10 steps
EXTRA = [0.15, 0.08]


def make_reward(kind: str, gmm, d: int, gen):
    a = torch.randn(d, generator=gen)
    a = a / a.norm()
    lam = gmm.covariance_diag()
    sd = (a.square() * lam).sum().sqrt()
    if kind == "linear":
        return (lambda x: x @ a), a
    if kind == "sigmoid":
        return (lambda x: torch.sigmoid(2.0 * (x @ a) / sd)), a
    if kind == "quadratic":
        target = gmm.means[0] + 0.5 * lam.sqrt() * torch.randn(d, generator=gen)
        return (lambda x: -(x - target).square().sum(-1) / d), None
    raise ValueError(kind)


def gt_statewise(gmm, reward, a_lin, x_t, t, kind, mc: int):
    if kind == "linear":
        return gmm.posterior_cov_matvec(x_t, t, a_lin)
    xs = gmm.sample_posterior(x_t, t, mc)  # (n, m, d)
    r = reward(xs.reshape(-1, xs.shape[-1])).reshape(xs.shape[:2])
    rc = r - r.mean(1, keepdim=True)
    return (rc[..., None] * (xs - xs.mean(1, keepdim=True))).sum(1) / (mc - 1)


def run(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    d, K = args.dim, args.k
    times = SD3_SIGMAS + EXTRA
    ode_times = sorted(set(times + [0.0]), reverse=True)
    coarse = slice(0, args.coarse)
    results = {"config": vars(args), "times": times, "rows": []}
    for kind in args.rewards:
        acc = {}
        h1 = {t: [] for t in times}
        spec = {t: [] for t in times}
        spec_g = []
        for p in range(args.prompts):
            gmm = random_prompt_gmm(d, args.modes, args.beta, args.mode_scale, gen)
            reward, a_lin = make_reward(kind, gmm, d, gen)
            lam_diag = gmm.covariance_diag()
            # population covariance (ART with infinite K) and the K-sample group
            big = gmm.sample(args.pop)
            g_pop = E.group_covariance(big, reward(big))
            states = ode_trajectories(gmm, torch.randn(K + args.h1_traj, d), ode_times)
            by_t = dict(zip(ode_times, states))
            x0 = by_t[0.0][:K]
            r = reward(x0)
            g_k = E.group_covariance(x0, r)
            a_hat = E.ridge_coefficient(x0, r)
            lam_bar = float(((x0 - x0.mean(0)).square().mean(0)).mean())
            lam_pool = (x0 - x0.mean(0)).square().sum(0) / (K - 1) + 1e-3 * lam_bar
            spec_g.append(float(g_pop[coarse].square().sum() / g_pop.square().sum()))
            for t in times:
                xt_all = by_t[t]
                gt_all = gt_statewise(gmm, reward, a_lin, xt_all, t, kind, args.mc)
                # H1: share of the prompt covariance not explained by the mean statewise term
                mean_state = gt_all[K:].mean(0)
                h1[t].append(float((g_pop - mean_state).norm() / g_pop.norm()))
                spec[t].append(float((gt_all[:, coarse].square().sum(-1) / gt_all.square().sum(-1)).mean()))
                xt, gt = xt_all[:K], gt_all[:K]
                ests = {
                    "art_K": E.est_shared(xt, t, g_k),
                    "art_pop": E.est_shared(xt, t, g_pop),
                    "wiener_diag": E.est_wiener(xt, t, g_k, lam_diag),
                    "tweedie_transport": E.est_tweedie_transport(xt, t, g_k, gmm.eps_hat),
                    "tweedie_transport_pop": E.est_tweedie_transport(xt, t, g_pop, gmm.eps_hat),
                }
                if t < 1.0:
                    ests["tweedie_ls"] = E.est_tweedie_ls(xt, t, a_hat, gmm.denoise)
                    ests["pullback_prior"] = E.est_tweedie_ls(xt, t, g_k / lam_diag, gmm.denoise)
                    ests["pullback_pool"] = E.est_tweedie_ls(xt, t, g_k / lam_pool, gmm.denoise)
                kde1, w1 = E.est_kde(xt, t, x0, r, gmm.denoise, h=1.0)
                kde_d, _ = E.est_kde(xt, t, x0, r, gmm.denoise, h=float(d) / 2)
                ests["kde_h1"], ests["kde_hd2"] = kde1, kde_d
                ests["one_sample_ode"] = E.est_one_sample(xt, t, x0, r, r.mean(), gmm.denoise)
                ess = float((1.0 / w1.square().sum(-1)).mean())
                for name, est in ests.items():
                    cos = E.cosine(est, gt)
                    mag = est.norm(dim=-1) / gt.norm(dim=-1).clamp_min(1e-12)
                    key = (t, name)
                    acc.setdefault(key, {"cos": [], "logmag": []})
                    acc[key]["cos"].extend(cos.tolist())
                    acc[key]["logmag"].extend(mag.clamp_min(1e-12).log().tolist())
                acc.setdefault((t, "_ess_kde_h1"), {"cos": [], "logmag": []})["cos"].append(ess)
            # positive-definiteness check of the transport operator: <TT G, G> sign
        for (t, name), v in sorted(acc.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
            c = torch.tensor(v["cos"])
            row = {"reward": kind, "t": t, "estimator": name, "cos_mean": float(c.mean()),
                   "cos_sem": float(c.std() / math.sqrt(len(c))) if len(c) > 1 else 0.0, "n": len(c)}
            if v["logmag"]:
                row["mag_ratio_geomean"] = float(torch.tensor(v["logmag"]).mean().exp())
            results["rows"].append(row)
        for t in times:
            results["rows"].append({"reward": kind, "t": t, "estimator": "_H1_inter_share",
                                    "cos_mean": float(torch.tensor(h1[t]).mean()), "n": len(h1[t])})
            results["rows"].append({"reward": kind, "t": t, "estimator": "_coarse_energy_gt",
                                    "cos_mean": float(torch.tensor(spec[t]).mean()), "n": len(spec[t])})
        results["rows"].append({"reward": kind, "t": 1.0, "estimator": "_coarse_energy_G",
                                "cos_mean": float(torch.tensor(spec_g).mean()), "n": len(spec_g)})
        print(f"[{time.strftime('%H:%M:%S')}] done reward={kind}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy/diagnostics.json")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--modes", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1.5)
    ap.add_argument("--mode-scale", type=float, default=2.0)
    ap.add_argument("--coarse", type=int, default=8)
    ap.add_argument("--pop", type=int, default=50000)
    ap.add_argument("--mc", type=int, default=2048)
    ap.add_argument("--h1-traj", type=int, default=512)
    ap.add_argument("--rewards", nargs="+", default=["linear", "sigmoid", "quadratic"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
