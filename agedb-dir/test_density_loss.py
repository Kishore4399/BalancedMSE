"""python -m pytest test_density_loss.py -q"""
import numpy as np
import torch

from density_fit import bandwidth, fit_prototypes
from density_loss import DensityFBMCLoss
from fbmc_loss import FeatureBMCLoss

T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)


def data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(40, 3)) + 5, rng.normal(size=(6, 3)) + 5, rng.normal(size=(6, 3)) + 5, rng.integers(20, 24, 40)


def proto(h, lam):
    p = fit_prototypes(*(data()[i] for i in (0, 3)))
    return DensityFBMCLoss('proto', h, lam, T(p['means']), T(p['counts'])), T(p['means']), T(p['counts'])


def test_bandwidth():
    z = data()[0]
    assert np.isclose(bandwidth(z, 0.3), 0.3 * ((z[:, None] - z[None]) ** 2).sum(-1).mean())


def test_batch_is_fbmc():
    _, za, zc, _ = data()
    loss, _ = DensityFBMCLoss('batch', 0.7, 1.)(T(za), T(zc))
    assert torch.allclose(loss, FeatureBMCLoss(0.7)(T(za), T(zc)))


def test_proto_formula():
    _, za, zc, _ = data()
    crit, mu, n = proto(2.5, 0.1)
    loss, stats = crit(T(za), T(zc))
    a, c, m = (x / 2.5 ** 0.5 for x in (T(za), T(zc), mu))
    ref = ((a - c) ** 2).sum(1) + 0.1 * torch.log((n * torch.exp(-((a[:, None] - m[None]) ** 2).sum(-1))).sum(1))
    assert torch.allclose(loss, ref.mean()) and 1 <= stats['n_eff'] <= len(n)


def test_lambda_zero_is_consistency():
    _, za, zc, _ = data()
    assert torch.allclose(proto(1., 0.)[0](T(za), T(zc))[0], DensityFBMCLoss('none', 1.)(T(za), T(zc))[0])


def test_bounded_for_small_lambda():
    """lambda < 1: the loss grows far away from z^c in every direction."""
    _, za, zc, _ = data()
    crit = proto(2.5, 0.5)[0]
    d = torch.nn.functional.normalize(T(za) - T(zc), dim=1)
    assert crit(T(zc) + 1e3 * d, T(zc))[0] > crit(T(zc) + 1e2 * d, T(zc))[0] > crit(T(zc), T(zc))[0]
