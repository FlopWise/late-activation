"""Analytic Gaussian-mixture prior under rectified-flow noising.

Convention: x_t = (1 - t) x0 + t eps, t = 1 is pure noise. Every component has a
diagonal covariance, so posteriors, denoisers and their Jacobians are exact.
"""

from dataclasses import dataclass

import torch


@dataclass
class GMM:
    weights: torch.Tensor  # (M,)
    means: torch.Tensor  # (M, d)
    variances: torch.Tensor  # (M, d) diagonal covariances

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    def sample(self, n: int, generator=None) -> torch.Tensor:
        comp = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        noise = torch.randn(n, self.dim, generator=generator, device=self.means.device)
        return self.means[comp] + noise * self.variances[comp].sqrt()

    def covariance_diag(self) -> torch.Tensor:
        mean = self.weights @ self.means
        second = self.weights @ (self.variances + self.means.square())
        return second - mean.square()

    def posterior(self, x_t: torch.Tensor, t: float):
        """Component weights, component means and component variances of p(x0 | x_t)."""
        a, s = 1.0 - t, t
        var_t = a * a * self.variances + s * s  # (M, d)
        diff = x_t[:, None, :] - a * self.means[None]  # (n, M, d)
        logp = -0.5 * (diff.square() / var_t + var_t.log()).sum(-1) + self.weights.log()
        w = torch.softmax(logp, dim=-1)  # (n, M)
        gain = a * self.variances / var_t  # (M, d)
        mu = self.means[None] + gain[None] * diff  # (n, M, d)
        c = self.variances * s * s / var_t  # (M, d)
        return w, mu, c

    def denoise(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        w, mu, _ = self.posterior(x_t, t)
        return (w[..., None] * mu).sum(1)

    def eps_hat(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        return (x_t - (1.0 - t) * self.denoise(x_t, t)) / t

    def velocity_code(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        """E[eps - x0 | x_t]: dx/dt of the probability-flow ODE (diffusers sign)."""
        return (x_t - self.denoise(x_t, t)) / t

    def posterior_cov_matvec(self, x_t: torch.Tensor, t: float, vec: torch.Tensor) -> torch.Tensor:
        """Cov(x0 | x_t) @ vec for a batch of states and a batch (or single) vector."""
        w, mu, c = self.posterior(x_t, t)
        vec = vec.expand_as(x_t) if vec.dim() == 1 else vec
        mean = (w[..., None] * mu).sum(1)
        within = (w[..., None] * c[None] * vec[:, None, :]).sum(1)
        proj = (mu * vec[:, None, :]).sum(-1)  # (n, M)
        between = (w[..., None] * mu * proj[..., None]).sum(1) - mean * (mean * vec).sum(-1, keepdim=True)
        return within + between

    def sample_posterior(self, x_t: torch.Tensor, t: float, m: int, generator=None) -> torch.Tensor:
        """m exact posterior samples per state: (n, m, d)."""
        w, mu, c = self.posterior(x_t, t)
        n = x_t.shape[0]
        comp = torch.multinomial(w, m, replacement=True, generator=generator)  # (n, m)
        idx = torch.arange(n, device=x_t.device)[:, None]
        noise = torch.randn(n, m, self.dim, generator=generator, device=x_t.device)
        return mu[idx, comp] + noise * c[comp].sqrt()


def ode_trajectories(gmm: GMM, x1: torch.Tensor, times: list[float]) -> list[torch.Tensor]:
    """Euler probability-flow ODE from t=times[0]=1 down to times[-1]=0 with fine substeps."""
    states = [x1]
    x = x1
    for t_hi, t_lo in zip(times[:-1], times[1:]):
        substeps = 20
        for k in range(substeps):
            t = t_hi - (t_hi - t_lo) * k / substeps
            dt = (t_hi - t_lo) / substeps
            x = x - dt * gmm.velocity_code(x, max(t, 1e-4))
        states.append(x)
    return states


def power_law_spectrum(d: int, beta: float, device=None) -> torch.Tensor:
    k = torch.arange(1, d + 1, dtype=torch.float32, device=device)
    lam = k.pow(-beta)
    return lam * d / lam.sum()


def random_prompt_gmm(d: int, n_modes: int, beta: float, mode_scale: float, generator, device=None) -> GMM:
    """A per-prompt mixture whose modes differ mostly along high-variance (coarse) directions."""
    lam = power_law_spectrum(d, beta, device)
    means = torch.randn(n_modes, d, generator=generator, device=device) * lam.sqrt() * mode_scale
    variances = lam[None].expand(n_modes, d) * (0.5 + torch.rand(n_modes, 1, generator=generator, device=device))
    weights = torch.softmax(torch.randn(n_modes, generator=generator, device=device) * 0.5, 0)
    return GMM(weights, means, variances.contiguous())
