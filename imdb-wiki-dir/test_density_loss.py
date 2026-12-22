"""python -m pytest test_density_loss.py -q"""
import numpy as np
import pytest
import torch

from density_fit import bandwidth, fit_class_gaussians, fit_diag_gmm
from density_loss import DensityFBMCLoss
from fbmc_loss import FeatureBMCLoss

T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)


def data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(40, 3)) + 5, rng.normal(size=(6, 3)) + 5, rng.normal(size=(6, 3)) + 5, rng.integers(20, 24, 40)


def test_batch_is_fbmc():
    _, za, zc, _ = data()
    loss, _ = DensityFBMCLoss('batch', 0.7)(T(za), T(zc))
    assert torch.allclose(loss, FeatureBMCLoss(0.7)(T(za), T(zc)))


def test_kde_formula_and_gradient():
    bank, za, zc, _ = data()
    h = bandwidth(bank, 0.3)
    z = T(za).requires_grad_()
    loss, stats = DensityFBMCLoss('kde', h, bank=T(bank))(z, T(zc))
    k = torch.exp(-((T(za)[:, None] - T(bank)[None]) ** 2).sum(-1) / h)
    assert torch.allclose(loss, (((T(za) - T(zc)) ** 2).sum(1) / h + torch.log(k.sum(1))).mean())
    loss.backward()        # lambda = 1: gradient 2/h (m - z^c), m = kernel-weighted mean of the bank
    m = (k / k.sum(1, keepdim=True)) @ T(bank)
    assert torch.allclose(z.grad, 2 / h * (m - T(zc)) / len(za))
    assert 1 <= stats['n_eff'] <= len(bank)


@pytest.mark.parametrize('kind', ['gmm', 'class'])
def test_mixture_formula(kind):
    bank, za, zc, ages = data()
    mix = fit_diag_gmm(bank, 3) if kind == 'gmm' else fit_class_gaussians(bank, ages)
    mix = {k: T(mix[k]) for k in ('weights', 'means', 'vars')}
    h = 0.8
    lk = DensityFBMCLoss(kind, h, mixture=mix).log_kernels(T(za))
    v = mix['vars'] + h / 2
    ref = torch.stack([mix['weights'][k].log() + torch.distributions.Normal(mix['means'][k], v[k].sqrt())
                       .log_prob(T(za)).sum(1) for k in range(len(v))], 1) + 1.5 * np.log(2 * np.pi)
    assert torch.allclose(lk, ref)


def test_lambda_zero_is_consistency():
    bank, za, zc, _ = data()
    a, _ = DensityFBMCLoss('kde', 1., lam=0., bank=T(bank))(T(za), T(zc))
    b, _ = DensityFBMCLoss('none', 1.)(T(za), T(zc))
    assert torch.allclose(a, b)
