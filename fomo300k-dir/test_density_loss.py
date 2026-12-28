"""python -m pytest test_density_loss.py -q"""
import numpy as np
import torch

from density_fit import bandwidth, fit_prototypes, merge_ages, prototype_bandwidth, smooth_prototypes
from density_loss import DensityFBMCLoss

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
    logits = -((za[:, None] - zc[None]) ** 2).sum(-1) / 0.7        # Balanced MSE (BMC) between the features
    assert torch.allclose(loss, torch.nn.functional.cross_entropy(T(logits), torch.arange(len(za))))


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


def test_smoothing():
    """Formula, conserved totals, isolated ages unchanged, sigma -> 0 is no smoothing."""
    rng = np.random.default_rng(1)
    ages = np.r_[np.repeat([30, 31, 32, 33], [50, 20, 1, 2]), 60]
    p = fit_prototypes(rng.normal(size=(len(ages), 3)), ages)
    s = smooth_prototypes(p, 2.)
    assert np.isclose(s['counts'].sum(), len(ages))
    assert np.allclose(s['counts'] @ s['means'], p['counts'] @ p['means'])
    assert np.isclose(s['counts'][-1], 1) and np.allclose(s['means'][-1], p['means'][-1])
    k = lambda a, b: np.exp(-(a - b) ** 2 / 8.) * (abs(a - b) <= 2)
    w = [k(32, b) / sum(k(a, b) for a in p['ages']) * n for b, n in zip(p['ages'], p['counts'])]
    assert np.allclose(s['means'][2], np.dot(w, p['means']) / sum(w)) and np.isclose(s['counts'][2], sum(w))
    assert np.allclose(smooth_prototypes(p, 1e-3)['means'], p['means'])


def test_age_range():
    z, ages = np.random.default_rng(2).normal(size=(8, 3)), np.array([0, 2, 3, 50, 50, 99, 140, 186])
    p = fit_prototypes(z, ages, (3, 99))
    assert p['ages'].tolist() == [3, 50, 99] and p['counts'].tolist() == [3, 2, 3]
    assert np.allclose(p['means'], [z[:3].mean(0), z[3:5].mean(0), z[5:].mean(0)])


def test_prototypes_are_sufficient():
    """Bandwidth and merged ages from the saved per-age statistics = from the features."""
    rng = np.random.default_rng(3)
    z, ages = rng.normal(size=(300, 4)) + 2, rng.integers(0, 130, 300)
    p, m = fit_prototypes(z, ages), merge_ages(fit_prototypes(z, ages), (3, 99))
    assert np.isclose(prototype_bandwidth(p, .7), bandwidth(z, .7)) and np.isclose(prototype_bandwidth(m, .7), bandwidth(z, .7))
    ref = fit_prototypes(z, ages.clip(3, 99))
    assert all(np.allclose(m[k], ref[k]) for k in ref)
