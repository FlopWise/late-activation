import pytest
import torch

from visual_rl.algorithms import statewise as sw


def _gaussian_case(d=6, seed=0):
    gen = torch.Generator().manual_seed(seed)
    lam = torch.rand(d, generator=gen, dtype=torch.float64) * 3 + 0.1
    a = torch.randn(d, generator=gen, dtype=torch.float64)
    return lam, a, lam * a  # Sigma = diag(lam), G = Sigma a


def test_transport_is_identity_at_unit_sigma():
    g = torch.randn(3, 4, 8, 8)
    s = torch.ones(3)
    for mode, kw in (("scalar", {"lam": 2.0}), ("spectral", {"power": torch.rand(8, 8)})):
        torch.testing.assert_close(sw.transport(mode, g, s, **kw), g, rtol=1e-5, atol=1e-5)


def test_tweedie_matches_gaussian_closed_form():
    """J_eps G equals Cov(R, x0 | x_t) / sigma for a Gaussian prior and linear reward."""
    lam, a, g = _gaussian_case()
    for sigma in (0.9, 0.6, 0.25):
        alpha = 1 - sigma
        post = lam * sigma**2 / (alpha**2 * lam + sigma**2)  # diagonal posterior covariance
        expected = post * a / sigma

        def predict(x, s, rows):  # diffusers velocity eps - x0 for this exact Gaussian model
            gain = alpha * lam / (alpha**2 * lam + sigma**2)
            x0 = gain * x
            eps = (x - alpha * x0) / sigma
            return eps - x0

        x = torch.randn(2, len(lam), dtype=torch.float64)
        out = sw.tweedie_transport(predict, x, torch.full((2,), sigma, dtype=torch.float64),
                                   torch.zeros(2, dtype=torch.long), g.expand(2, -1), delta=1e-3)
        torch.testing.assert_close(out, expected.expand(2, -1).float(), rtol=1e-3, atol=1e-4)


def test_spectral_filter_suppresses_high_power_frequencies_first():
    h = w = 16
    power = torch.zeros(h, w)
    power[0, 0] = 100.0  # DC carries most variance
    power[h // 2, w // 2] = 0.01
    g = torch.randn(1, 1, h, w)
    out = sw.spectral_transport(g, torch.tensor([0.5]), power)
    gf, of = torch.fft.fft2(g, norm="ortho"), torch.fft.fft2(out, norm="ortho")
    ratio_dc = (of[0, 0, 0, 0].abs() / gf[0, 0, 0, 0].abs()).item()
    ratio_hf = (of[0, 0, h // 2, w // 2].abs() / gf[0, 0, h // 2, w // 2].abs()).item()
    assert ratio_dc < 0.05 < ratio_hf


def test_guard_zeroes_flipped_states():
    g = torch.randn(4, 3, 2, 2)
    moved = g.clone()
    moved[1] = -moved[1]
    guarded, cos = sw.guard_alignment(moved, g, 0.0)
    assert cos[1] < 0 and guarded[1].abs().sum() == 0 and torch.equal(guarded[0], moved[0])


def test_pullback_matches_posterior_covariance_for_gaussian_prior():
    """(sigma / alpha) J_x0hat a equals Cov(x0 | x_t) a / sigma, and G itself at sigma = 1."""
    lam, a, g = _gaussian_case()
    for sigma in (1.0, 0.9, 0.6, 0.25):
        alpha = 1 - sigma
        post = lam * sigma**2 / (alpha**2 * lam + sigma**2)
        expected = g if sigma == 1.0 else post * a / sigma

        def predict(x, s, rows):
            x0 = alpha * lam / (alpha**2 * lam + sigma**2) * x
            return (x - x0) / sigma

        x = torch.randn(2, len(lam), dtype=torch.float64)
        out = sw.pullback_transport(predict, x, torch.full((2,), sigma, dtype=torch.float64),
                                    torch.zeros(2, dtype=torch.long), a.expand(2, -1), g.expand(2, -1),
                                    delta=1e-3)
        # sigma / alpha amplifies float32 rounding near sigma = 1
        torch.testing.assert_close(out, expected.expand(2, -1).float(), rtol=1e-3, atol=1e-4)


def test_ridge_coefficients_reproduce_group_direction():
    gen = torch.Generator().manual_seed(1)
    endpoints = torch.randn(12, 2, 4, 4, generator=gen)
    rewards = torch.randn(12, generator=gen)
    groups = torch.tensor([0] * 6 + [1] * 6)
    directions = torch.empty(12, 2, 4, 4)
    for grp in (0, 1):
        idx = groups == grp
        x = endpoints[idx] - endpoints[idx].mean(0)
        cov = ((rewards[idx] - rewards[idx].mean())[:, None, None, None] * x).sum(0) / 5
        directions[idx] = cov / cov.square().mean().sqrt()
    a = sw.ridge_coefficients(endpoints, rewards, groups, directions, gamma=1e-6)
    for grp in (0, 1):
        idx = groups == grp
        x = (endpoints[idx] - endpoints[idx].mean(0)).flatten(1)
        fitted = x.T @ (x @ a[idx][0].flatten()) / 5
        torch.testing.assert_close(fitted, directions[idx][0].flatten(), rtol=1e-3, atol=1e-3)


def test_spectral_pullback_is_wiener_for_stationary_gaussian():
    """With a = F^-1[F[G]/P] and an exact stationary Gaussian denoiser, pullback = spectral Wiener."""
    h = w = 8
    gen = torch.Generator().manual_seed(3)
    power = sw._radial_average(torch.rand(1, h, w, generator=gen, dtype=torch.float64) * 2 + 0.2)[0]
    g = torch.randn(1, 1, h, w, generator=gen, dtype=torch.float64)
    a = sw.spectral_coefficients(g, power, floor=0.0).double()
    for sigma in (0.9, 0.5):
        alpha = 1 - sigma

        def predict(x, s, rows):
            gain = alpha * power / (alpha**2 * power + sigma**2)
            x0 = torch.fft.ifft2(gain * torch.fft.fft2(x, norm="ortho"), norm="ortho").real
            return (x - x0) / sigma

        x = torch.randn(1, 1, h, w, generator=gen, dtype=torch.float64)
        s = torch.full((1,), sigma, dtype=torch.float64)
        out = sw.pullback_transport(predict, x, s, torch.zeros(1, dtype=torch.long), a, g, delta=1e-3)
        expected = sw.spectral_transport(g, s, power)
        torch.testing.assert_close(out, expected.float(), rtol=1e-3, atol=1e-3)  # float32 x sigma / alpha


def test_posterior_variance_along_matches_gaussian():
    """<G, Sigma_{0|t} G> / sigma from the Tweedie Jacobian, for a Gaussian prior."""
    lam, _, g = _gaussian_case()
    sigma = 0.6
    alpha = 1 - sigma
    post = lam * sigma**2 / (alpha**2 * lam + sigma**2)

    def predict(x, s, rows):
        return (x - alpha * lam / (alpha**2 * lam + sigma**2) * x) / sigma

    x = torch.randn(3, len(lam), dtype=torch.float64)
    out = sw.posterior_variance_along(predict, x, torch.full((3,), sigma, dtype=torch.float64),
                                      torch.zeros(3, dtype=torch.long), g.expand(3, -1), delta=1e-3)
    expected = float((g * post * g).sum() / sigma)
    torch.testing.assert_close(out, torch.full((3,), expected, dtype=torch.float32), rtol=1e-3, atol=1e-4)


def test_antithetic_noise_pairs_each_prompt():
    from visual_rl.backends.sd3 import antithetic_noise

    noise = torch.randn(3 * 4, 2, 5, 5)
    out = antithetic_noise(noise, 3, 4).reshape(3, 4, 2, 5, 5)
    torch.testing.assert_close(out[:, 2:], -out[:, :2])
    torch.testing.assert_close(out[:, :2], noise.reshape(3, 4, 2, 5, 5)[:, :2])


def test_smooth_directions_keeps_rms_and_zero_rows():
    g = torch.randn(3, 4, 16, 16)
    g[1] = 0
    out = sw.smooth_directions(g, 2.0)
    torch.testing.assert_close(sw.per_state_rms(out), sw.per_state_rms(g), rtol=1e-5, atol=1e-6)
    assert out[1].abs().max() == 0
    # smoothing removes fine-scale energy: neighbouring pixels become correlated
    assert (out[0, :, 1:] * out[0, :, :-1]).mean() > 0.5 * out[0].square().mean()


def test_renoised_cache_replaces_states_and_old_velocities():
    from types import SimpleNamespace

    from visual_rl.backends import sd3
    from visual_rl.training.rollout import collect_rollout

    def predict(x, s, rows):
        return 0.5 * x.float() + s.float().reshape(-1, 1, 1, 1)

    sigmas = sd3.sd3_schedule(4, 3.0)
    noise = torch.randn(6, 2, 4, 4, generator=torch.Generator().manual_seed(0))
    cache = collect_rollout(predict, noise, sigmas, selected=(0, 2, 3), microbatch=6)
    c = SimpleNamespace(training=SimpleNamespace(microbatch=4))
    new = sd3._renoised_cache(c, cache, predict, torch.Generator().manual_seed(1), torch.device("cpu"))
    gen = torch.Generator().manual_seed(1)
    for slot, step in enumerate((0, 2, 3)):
        eps = torch.randn(cache.endpoints.shape, generator=gen)
        t = sigmas[step]
        torch.testing.assert_close(new.states[:, slot], (1 - t) * cache.endpoints + t * eps)
        torch.testing.assert_close(new.old_velocities[:, slot], predict(new.states[:, slot], t.expand(6), None))
    torch.testing.assert_close(new.endpoints, cache.endpoints)
    assert new.selected == cache.selected


def test_hybrid_directions_add_nft_residual_to_group_target():
    from types import SimpleNamespace

    from visual_rl.backends import sd3
    from visual_rl.training.rollout import collect_rollout

    def predict(x, s, rows):
        return 0.3 * x.float() - s.float().reshape(-1, 1, 1, 1)

    sigmas = sd3.sd3_schedule(3, 3.0)
    noise = torch.randn(4, 2, 4, 4, generator=torch.Generator().manual_seed(0))
    cache = collect_rollout(predict, noise, sigmas, selected=(0, 1, 2), microbatch=4)
    cache = sd3._renoised_cache(SimpleNamespace(training=SimpleNamespace(microbatch=4)), cache, predict,
                                torch.Generator().manual_seed(1), torch.device("cpu"))
    groups = torch.tensor([0, 0, 1, 1])
    group_dir = torch.randn(4, 2, 4, 4)
    rewards = torch.tensor([1.0, 3.0, 0.0, 0.0])
    zero, _ = sd3._hybrid_directions({"sample_weights": [0.0, 0.0, 0.0]}, cache, group_dir, rewards, groups)
    torch.testing.assert_close(zero, group_dir[:, None].expand(-1, 3, -1, -1, -1))
    out, metrics = sd3._hybrid_directions({"sample_weights": [0.0, 1.0, 2.0], "adv_clip": 5.0}, cache, group_dir,
                                          rewards, groups)
    adv = torch.tensor([-1.0, 1.0, 0.0, 0.0]) / (rewards.double().std(unbiased=False).float() + 1e-4) / 5.0
    for slot, eta in enumerate((0.0, 1.0, 2.0)):
        t = sigmas[slot]
        xhat = cache.states[:, slot] - t * cache.old_velocities[:, slot]
        expected = group_dir + eta * adv.reshape(-1, 1, 1, 1) * (cache.endpoints - xhat) / t
        torch.testing.assert_close(out[:, slot], expected, rtol=1e-5, atol=1e-6)
    assert metrics["hybrid/sample_rms_slot0"] == 0.0 and metrics["hybrid/sample_rms_slot2"] > 0


def test_kernel_directions_equal_group_direction_at_pure_noise_and_shrink_below():
    from visual_rl.algorithms import art_scalar_covariance
    from visual_rl.backends import sd3
    from visual_rl.training.rollout import collect_rollout

    def predict(x, s, rows):
        return 0.2 * x.float() - s.float().reshape(-1, 1, 1, 1)

    sigmas = sd3.sd3_schedule(4, 3.0)
    noise = torch.randn(8, 2, 8, 8, generator=torch.Generator().manual_seed(0))
    cache = collect_rollout(predict, noise, sigmas, selected=(0, 1, 3), microbatch=8)
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    rewards = torch.randn(8, generator=torch.Generator().manual_seed(1))
    stats = art_scalar_covariance(cache.endpoints, rewards, groups, 2, zero_signal_mode="exact")
    out = torch.empty((8, 3, 2, 8, 8))
    for normalize in ("group", "state"):
        d, metrics = sd3._kernel_directions({"pool": 2, "bandwidth": 1.0, "normalize": normalize}, cache, groups,
                                            rewards, out.clone())
        torch.testing.assert_close(d[:, 0], stats["group_directions"][groups], rtol=1e-4, atol=1e-5)
        assert metrics["statewise/kernel_ess_slot0"] == pytest.approx(4.0)
        assert metrics["statewise/kernel_ess_slot2"] < 4.0
    d, _ = sd3._kernel_directions({"pool": 2, "normalize": "group"}, cache, groups, rewards, out.clone())
    assert d[:, 2].square().mean() < d[:, 0].square().mean()  # the within-mode tilt shrinks at low noise
