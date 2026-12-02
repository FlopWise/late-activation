"""Statewise guidance estimators, all in units of Cov(R, x0 | x_t).

`group` holds one prompt's K rollout endpoints and rewards. Each estimator maps a
batch of visited states x_t (n, d) at noise level t to (n, d) estimates.
"""

import torch
from torch.func import jvp


def group_covariance(x0: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """ART's prompt-level covariance from K endpoints (unbiased reduction)."""
    rc = r - r.mean()
    return (rc[:, None] * (x0 - x0.mean(0))).sum(0) / (len(r) - 1)


def ridge_coefficient(x0: torch.Tensor, r: torch.Tensor, gamma: float = 1e-3) -> torch.Tensor:
    """Min-norm ridge regression of rewards on endpoints inside the sample span."""
    x = x0 - x0.mean(0)
    rc = r - r.mean()
    gram = x @ x.T
    reg = gamma * gram.trace() / len(r)
    beta = torch.linalg.solve(gram + reg * torch.eye(len(r), device=x.device), rc)
    return x.T @ beta


def snr(t: float) -> float:
    return ((1.0 - t) / t) ** 2


def est_shared(x_t, t, g):
    return g.expand_as(x_t)


def est_scalar(x_t, t, g, lam_bar):
    return est_shared(x_t, t, g) / (1.0 + snr(t) * lam_bar)


def est_wiener(x_t, t, g, lam_diag):
    """(I + SNR Σ)^-1 G with a diagonal (spectral) covariance model."""
    return (g / (1.0 + snr(t) * lam_diag)).expand_as(x_t)


def est_tweedie_transport(x_t, t, g, eps_fn):
    """σ_t J_eps(x_t) G via an exact Jacobian-vector product of the noise predictor."""
    if t >= 1.0:
        return g.expand_as(x_t).clone()
    _, jg = jvp(lambda x: eps_fn(x, t), (x_t,), (g.expand_as(x_t),))
    return t * jg


def est_tweedie_ls(x_t, t, a_hat, denoise_fn):
    """Σ_{0|t}(x_t) â = (σ²/α) J_x̂0(x_t) â, exact for linear rewards under any prior."""
    if t >= 1.0:
        raise ValueError("use t < 1")
    _, ja = jvp(lambda x: denoise_fn(x, t), (x_t,), (a_hat.expand_as(x_t),))
    return (t * t / (1.0 - t)) * ja


def est_kde(x_t, t, x0, r, denoise_fn, h: float = 1.0):
    """Path-Space style Nadaraya-Watson estimator over the group endpoints."""
    a = 1.0 - t
    d2 = (x_t[:, None, :] - a * x0[None]).square().sum(-1)  # (n, K)
    w = torch.softmax(-d2 / (2 * h * t * t), dim=-1)
    rc = r - r.mean()
    xhat = denoise_fn(x_t, t)
    resid = x0[None] - xhat[:, None, :]  # (n, K, d)
    return (w[..., None] * rc[None, :, None] * resid).sum(1), w


def est_one_sample(x_t, t, x0_own, r_own, r_mean, denoise_fn):
    """NFT/AWM-style single-sample residual estimator using the state's own endpoint."""
    return (r_own - r_mean)[:, None] * (x0_own - denoise_fn(x_t, t))


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
