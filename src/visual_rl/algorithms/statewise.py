"""Statewise transport of ART's prompt-level guidance.

ART applies one direction G(c) ~ Cov(R, x0 | c) to every visited state. The
first-order tilt of the velocity field at a state is Cov(R, u_t | x_t) =
Cov(R, x0 | x_t) / sigma. Under a Gaussian endpoint model this equals

    (1/sigma) (I + SNR Sigma)^-1 G = J_eps(x_t) G,      SNR = ((1 - sigma) / sigma)^2,

where J_eps is the Jacobian of the noise prediction eps_hat = x_t + (1 - sigma) v
(diffusers velocity v = eps - x0). Every mode returns per-state directions in
the same units as ART's RMS-normalized G, so sigma = 1 reproduces ART exactly.

Modes (all reward-gradient free):
  shared    G for every state (ART).
  scalar    G / (sigma (1 + SNR lam)), isotropic Gaussian with variance lam.
  spectral  (1/sigma) F^-1[ F[G] / (1 + SNR P(f)) ], P = radially averaged latent
            power spectrum of the prompt's centered endpoints (stationary Gaussian).
  tweedie   J_eps(x_t) G by central finite differences of the frozen policy.
  pullback  (sigma / alpha) J_x0hat(x_t) a with a ~ Sigma^-1 G. inverse=spectral uses a
            per-channel stationary prior model, a = F^-1[F[G] / P_c(f)] (P pooled over the
            rollout's group-centered endpoints); for a stationary Gaussian prior this is
            exactly the spectral Wiener filter. inverse=ridge uses the group's min-norm
            ridge coefficient, rescaled so that Sigma_K a matches G (inconsistent when
            K << D: the sample covariance is dominated by each sample's own outer product).
            Second-order Tweedie gives Cov(x0 | x_t) = (sigma^2 / alpha) J_x0hat, so this
            is Cov(x0 | x_t) a / sigma: exact for rewards linear in x0 under any prior,
            and it shrinks with the posterior instead of keeping G's size at every state.
  schedule  w[step] G with fixed per-step weights (e.g. calibrated by the Exp-2 probe).
  shrink    kappa(x_t) G with kappa = <G, S_t G> / <G, S_ref G> clipped to [0, 1], where
            S_t = Sigma_{0|t} / sigma_t from second-order Tweedie and S_ref is the same quantity
            at the trajectory's first trained state below sigma = 1: the posterior/prior variance
            ratio along G, calibrated by the policy itself. A ratio of two Jacobian-vector products,
            so the sigma / alpha amplification cancels to first order and the clip bounds the rest.
"""

import torch


def snr(sigma: torch.Tensor) -> torch.Tensor:
    return ((1 - sigma) / sigma.clamp_min(1e-6)).square()


def _expand(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values.reshape((-1,) + (1,) * (like.ndim - 1)).to(like)


@torch.no_grad()
def radial_power_spectrum(endpoints: torch.Tensor, bins: int | None = None) -> torch.Tensor:
    """Per-frequency variance of centered latents, radially averaged: (H, W).

    Uses an orthonormal 2D FFT so P(f) is in the same units as per-coordinate
    variance. Channels are pooled; radial averaging smooths the K-sample estimate.
    """
    x = endpoints.float()
    x = x - x.mean(0, keepdim=True)
    return _radial_average(torch.fft.fft2(x, norm="ortho").abs().square().mean(dim=(0, 1)), bins)


def _radial_average(power: torch.Tensor, bins: int | None = None) -> torch.Tensor:
    """Average (..., H, W) power over rings of equal radial frequency."""
    h, w = power.shape[-2:]
    fy = torch.fft.fftfreq(h, device=power.device)[:, None]
    fx = torch.fft.fftfreq(w, device=power.device)[None, :]
    radius = (fy.square() + fx.square()).sqrt()
    bins = bins or max(h, w) // 2
    index = (radius / radius.max() * (bins - 1)).round().long().flatten()
    flat = power.reshape(-1, h * w)
    totals = flat.new_zeros(len(flat), bins).index_add_(1, index, flat)
    counts = flat.new_zeros(bins).index_add_(0, index, flat.new_ones(h * w))
    return (totals / counts.clamp_min(1))[:, index].reshape(power.shape)


@torch.no_grad()
def channel_power_spectrum(endpoints: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Per-channel radial power spectrum (C, H, W) of group-centered endpoints, pooled over groups."""
    x = endpoints.float()
    groups = groups.to(x.device, torch.long)
    means = torch.zeros((int(groups.max()) + 1, *x.shape[1:]), device=x.device).index_add_(0, groups, x)
    counts = torch.bincount(groups).float().reshape(-1, *([1] * (x.ndim - 1)))
    x = x - (means / counts)[groups]
    power = torch.fft.fft2(x, norm="ortho").abs().square().sum(0) / max(len(x) - len(counts), 1)
    return _radial_average(power)


def spectral_coefficients(directions: torch.Tensor, power: torch.Tensor, floor: float = 1e-3) -> torch.Tensor:
    """a = Sigma^-1 G under the stationary model: F^-1[F[G] / (P + floor * mean(P))]."""
    p = power.to(directions.device).float()
    p = p + floor * p.mean()
    return torch.fft.ifft2(torch.fft.fft2(directions.float(), norm="ortho") / p, norm="ortho").real


def scalar_transport(directions: torch.Tensor, sigma: torch.Tensor, lam: float | torch.Tensor) -> torch.Tensor:
    ratio = 1.0 / (sigma * (1 + snr(sigma) * lam))
    return directions * _expand(ratio, directions)


def spectral_transport(directions: torch.Tensor, sigma: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    """directions (n, C, H, W); power (n, H, W) or (H, W)."""
    g = torch.fft.fft2(directions.float(), norm="ortho")
    s = sigma.float().reshape(-1, 1, 1, 1).to(directions.device)
    p = power.to(directions.device).float()
    p = p[:, None] if p.ndim == 3 else p[None, None]
    filtered = g / (1 + snr(s) * p)
    return (torch.fft.ifft2(filtered, norm="ortho").real / s).to(directions.dtype)


@torch.no_grad()
def tweedie_transport(
    predict, states: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor, directions: torch.Tensor,
    *, delta: float = 0.05, microbatch: int = 8,
) -> torch.Tensor:
    """J_eps(x_t) G = G + (1 - sigma) J_v(x_t) G with central differences of `predict`.

    `predict(state, sigma, rows)` must evaluate the frozen rollout policy. States at
    sigma = 1 return G exactly (J_eps = I there).
    """
    out = torch.empty_like(directions, dtype=torch.float32)
    for start in range(0, len(states), microbatch):
        sl = slice(start, start + microbatch)
        x, g, s, r = states[sl], directions[sl].float(), sigma[sl], rows[sl]
        step = (delta * g).to(x.dtype)
        both = torch.cat([x + step, x - step])
        v = predict(both, torch.cat([s, s]), torch.cat([r, r])).float()
        jv = (v[: len(x)] - v[len(x):]) / (2 * delta)
        coef = _expand(1 - s.float(), g)
        out[sl] = g + coef * jv
    return out


@torch.no_grad()
def ridge_coefficients(
    endpoints: torch.Tensor, rewards: torch.Tensor, groups: torch.Tensor, directions: torch.Tensor,
    *, gamma: float = 1e-3,
) -> torch.Tensor:
    """Per-row coefficient a of its group's linear reward surrogate, in G's units.

    Min-norm ridge regression in the dual (K x K Gram) form, so a lies in the span of
    the centered endpoints. a is rescaled by least squares so that Sigma_K a, the
    sigma = 1 pullback, reproduces the group direction G; inactive groups get zero.
    `directions` holds the per-row G, as passed to the ART objective.
    """
    out = torch.zeros(directions.shape, dtype=torch.float32)
    groups = groups.to(torch.long).cpu()
    for g in groups.unique().tolist():
        idx = (groups == g).nonzero().flatten()
        x = endpoints[idx].float().flatten(1)
        x = x - x.mean(0)
        r = rewards[idx].float().cpu().to(x.device)
        r = r - r.mean()
        gram = x @ x.T
        reg = gamma * gram.trace().clamp_min(1e-12) / len(idx)
        beta = torch.linalg.solve(gram + reg * torch.eye(len(idx), device=x.device), r)
        a = x.T @ beta
        fitted = x.T @ (x @ a) / max(len(idx) - 1, 1)
        target = directions[idx[0]].float().flatten().to(x.device)
        scale = (fitted * target).sum() / fitted.square().sum().clamp_min(1e-12)
        out[idx] = (scale * a).reshape(directions.shape[1:]).cpu()
    return out


@torch.no_grad()
def pullback_transport(
    predict, states: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor, coefficients: torch.Tensor,
    directions: torch.Tensor, *, delta: float = 0.05, microbatch: int = 8,
) -> torch.Tensor:
    """(sigma / alpha) (a - sigma J_v(x_t) a), J_v by central differences along a / rms(a).

    x0hat = x_t - sigma v, so J_x0hat a = a - sigma J_v a. States at sigma = 1 (alpha = 0,
    where Cov(x0 | x_t) is the prior covariance) return the shared direction G.
    """
    out = torch.empty_like(directions, dtype=torch.float32)
    for start in range(0, len(states), microbatch):
        sl = slice(start, start + microbatch)
        x, a, s, r = states[sl], coefficients[sl].float(), sigma[sl].float(), rows[sl]
        scale = per_state_rms(a).clamp_min(1e-12)
        step = (delta * a / _expand(scale, a)).to(x.dtype)
        both = torch.cat([x + step, x - step])
        v = predict(both, torch.cat([s, s]), torch.cat([r, r])).float()
        jv = (v[: len(x)] - v[len(x):]) * _expand(scale / (2 * delta), a)
        alpha = 1 - s
        moved = _expand(s / alpha.clamp_min(1e-6), a) * (a - _expand(s, a) * jv)
        at_one = _expand((alpha <= 1e-6).float(), a)
        out[sl] = at_one * directions[sl].float() + (1 - at_one) * moved
    return out


@torch.no_grad()
def posterior_variance_along(
    predict, states: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor, directions: torch.Tensor,
    *, delta: float = 0.05, microbatch: int = 8,
) -> torch.Tensor:
    """<G, Sigma_{0|t} G> / sigma per state (zero at sigma = 1, where the Tweedie form is undefined)."""
    zeros = torch.zeros_like(directions, dtype=torch.float32)
    moved = pullback_transport(predict, states, sigma, rows, directions, zeros, delta=delta, microbatch=microbatch)
    return (moved.flatten(1) * directions.flatten(1).float()).sum(1)


def transport(
    mode: str, directions: torch.Tensor, sigma: torch.Tensor, *, states=None, rows=None,
    predict=None, power=None, lam: float = 1.0, delta: float = 0.05, microbatch: int = 8,
    coefficients=None,
) -> torch.Tensor:
    if mode == "shared":
        return directions.float()
    if mode == "scalar":
        return scalar_transport(directions.float(), sigma.float(), lam)
    if mode == "spectral":
        if power is None:
            raise ValueError("spectral transport needs a power spectrum")
        return spectral_transport(directions.float(), sigma.float(), power)
    if mode == "tweedie":
        if predict is None or states is None or rows is None:
            raise ValueError("tweedie transport needs predict, states and rows")
        return tweedie_transport(predict, states, sigma, rows, directions, delta=delta, microbatch=microbatch)
    if mode == "pullback":
        if predict is None or states is None or rows is None or coefficients is None:
            raise ValueError("pullback transport needs predict, states, rows and coefficients")
        return pullback_transport(predict, states, sigma, rows, coefficients, directions, delta=delta,
                                  microbatch=microbatch)
    raise ValueError(f"unknown statewise mode {mode!r}")


def guard_alignment(transported: torch.Tensor, shared: torch.Tensor, floor: float = 0.0):
    """Zero out per-state directions whose cosine with G falls below `floor`.

    Multimodal posteriors can make I - SNR Cov(x0|x_t) indefinite, which flips the
    transported direction. Returns the guarded tensor and the per-state cosine.
    """
    a, b = transported.flatten(1).float(), shared.flatten(1).float()
    cos = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)
    keep = (cos > floor).to(transported.dtype)
    return transported * _expand(keep, transported), cos


def per_state_rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().flatten(1).square().mean(1).sqrt()


def smooth_directions(directions: torch.Tensor, width: float) -> torch.Tensor:
    """Gaussian smoothing (std `width` latent pixels, zero padding) of guidance maps (N, C, H, W) over
    the spatial axes, rescaled to each row's original RMS. At sigma = 1 the reward covariance is mostly
    coarse while the sampling noise of G is not (Exp-2b), so this raises G's alignment with it."""
    radius = int(3 * width)
    kernel = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=directions.device) / width) ** 2)
    kernel = (kernel / kernel.sum()).float()
    x = directions.float()
    c = x.shape[1]
    x = torch.nn.functional.conv2d(x, kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, radius), groups=c)
    x = torch.nn.functional.conv2d(x, kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(radius, 0), groups=c)
    scale = per_state_rms(directions) / per_state_rms(x).clamp_min(1e-12)
    return (x * _expand(scale, x)).to(directions.dtype)


__all__ = [
    "channel_power_spectrum", "guard_alignment", "per_state_rms", "posterior_variance_along", "pullback_transport",
    "radial_power_spectrum",
    "ridge_coefficients", "scalar_transport", "smooth_directions", "snr", "spectral_coefficients",
    "spectral_transport", "transport",
    "tweedie_transport",
]

