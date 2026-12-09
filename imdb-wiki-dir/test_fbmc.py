"""Unit tests of FeatureBMCLoss: python -m pytest test_fbmc.py -q   (CPU, float64)"""
import torch

from fbmc_loss import FeatureBMCLoss


def explicit(za, zc, tau):
    """-1/N sum_i log( exp(-|za_i - zc_i|^2/tau) / sum_j exp(-|za_i - zc_j|^2/tau) ), written out with loops."""
    n = za.size(0)
    total = 0.
    for i in range(n):
        num = torch.exp(-(za[i] - zc[i]).pow(2).sum() / tau)
        den = sum(torch.exp(-(za[i] - zc[j]).pow(2).sum() / tau) for j in range(n))
        total = total - torch.log(num / den)
    return total / n


def data(n=6, d=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g, dtype=torch.float64), torch.randn(n, d, generator=g, dtype=torch.float64)


def test_matches_explicit_formula():
    za, zc = data()
    for tau in (0.5, 2.0, 10.0):
        assert torch.allclose(FeatureBMCLoss(tau)(za, zc), explicit(za, zc, tau), atol=1e-10)


def test_relative_tau():
    za, zc = data()
    n = zc.size(0)
    d0 = torch.cdist(zc, zc).square()
    tau = 0.3 * d0.sum() / (n * (n - 1))
    assert torch.allclose(FeatureBMCLoss(0.3, relative=True)(za, zc), explicit(za, zc, tau), atol=1e-10)


def test_analytic_gradient():
    """grad_{za_i} of the batch mean = (1/N) (2/tau) (sum_j w_ij zc_j - zc_i)."""
    za, zc = data()
    tau, n = 1.5, za.size(0)
    za.requires_grad_(True)
    FeatureBMCLoss(tau)(za, zc).backward()
    w = torch.softmax(-torch.cdist(za.detach(), zc).square() / tau, dim=1)
    expected = (2. / tau) * (w @ zc - zc) / n
    assert torch.allclose(za.grad, expected, atol=1e-10)


def test_no_gradient_into_teacher():
    za, zc = data()
    za.requires_grad_(True)
    zc.requires_grad_(True)
    FeatureBMCLoss(1.0)(za, zc).backward()
    assert za.grad is not None and zc.grad is None


def test_diagonal_is_the_positive():
    """Permuting the batch (both views together) does not change the loss; permuting one view does."""
    za, zc = data()
    loss = FeatureBMCLoss(1.0)
    perm = torch.randperm(za.size(0), generator=torch.Generator().manual_seed(1))
    assert torch.allclose(loss(za[perm], zc[perm]), loss(za, zc), atol=1e-10)
    assert not torch.allclose(loss(za[perm], zc), loss(za, zc), atol=1e-6)


def test_identical_features_nonzero_loss_and_gradient():
    """za = zc does not give zero loss or zero gradient (the |za|^2 terms cancel in the softmax)."""
    _, zc = data()
    za = zc.clone().requires_grad_(True)
    l = FeatureBMCLoss(1.0)(za, zc)
    l.backward()
    assert l.item() > 0 and za.grad.abs().max().item() > 0


def test_numerical_stability():
    za, zc = data(d=2048)
    za, zc = za * 30, zc * 30   # squared distances ~ 1e6
    for tau in (1e-3, 1e-1, 1., 1e2, 1e6):
        z = za.clone().requires_grad_(True)
        l = FeatureBMCLoss(tau)(z, zc)
        l.backward()
        assert torch.isfinite(l) and torch.isfinite(z.grad).all()
