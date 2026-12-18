"""Unit tests of FeatureBMCLoss: python -m pytest test_fbmc.py -q   (CPU, float64)"""
import torch

from fbmc_loss import FeatureBMCLoss


def explicit(za, zc, tau, dist='l2'):
    """-1/N sum_i log( exp(-d(za_i, zc_i)/tau) / sum_j exp(-d(za_i, zc_j)/tau) ), written out with loops."""
    def d(a, b):
        return (a - b).pow(2).sum() if dist == 'l2' else (a - b).abs().sum()
    n = za.size(0)
    total = 0.
    for i in range(n):
        num = torch.exp(-d(za[i], zc[i]) / tau)
        den = sum(torch.exp(-d(za[i], zc[j]) / tau) for j in range(n))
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


def test_l1_matches_explicit_formula():
    za, zc = data()
    for tau in (0.5, 2.0, 10.0):
        assert torch.allclose(FeatureBMCLoss(tau, dist='l1')(za, zc), explicit(za, zc, tau, 'l1'), atol=1e-10)
    n = zc.size(0)
    tau = 0.3 * torch.cdist(zc, zc, p=1).sum() / (n * (n - 1))
    assert torch.allclose(FeatureBMCLoss(0.3, relative=True, dist='l1')(za, zc), explicit(za, zc, tau, 'l1'),
                          atol=1e-10)


def test_l1_clean_feature_is_stationary():
    """With L1 the positive itself is a stationary point: at za = zc the loss cannot be lowered by small moves."""
    _, zc = data()
    loss = FeatureBMCLoss(1.0, dist='l1')
    base = loss(zc.clone(), zc)
    g = torch.Generator().manual_seed(2)
    for _ in range(20):
        step = 1e-4 * torch.randn(zc.shape, generator=g, dtype=zc.dtype)
        assert loss(zc + step, zc) >= base - 1e-9


def test_learnable_tau():
    """learnable: tau = exp(log_temperature); same loss as a fixed tau at init; d L / d log tau = tau * d L / d tau."""
    za, zc = data()
    fixed = FeatureBMCLoss(0.3, relative=True).double()
    learn = FeatureBMCLoss(0.3, relative=True, learnable=True).double()
    assert torch.allclose(fixed(za, zc), learn(za, zc))
    assert abs(learn.tau - 0.3) < 1e-9 and learn.log_temperature in list(learn.parameters())
    learn(za.clone().requires_grad_(True), zc).backward()
    g_log = learn.log_temperature.grad.item()
    t = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    plain = FeatureBMCLoss(1.0, relative=True).double()
    plain.temperature = t
    plain(za, zc).backward()
    assert abs(g_log - 0.3 * t.grad.item()) < 1e-9
    with torch.no_grad():
        learn.log_temperature.fill_(-20.0)   # tiny tau: still positive and finite
    assert learn.tau > 0 and torch.isfinite(learn(za, zc))


def test_head_alpha():
    """head_alpha mixes the feature distance with the distance along the head direction w (between predictions w.z),
    each over its mean clean-clean distance: alpha = 1 sees only predictions, 0 < alpha < 1 matches the formula,
    and the extra gradient on za lies along w."""
    za, zc = data()
    w = torch.randn(1, za.size(1), dtype=torch.float64)
    for dist in ('l2', 'l1'):
        p = (lambda a, b: (a @ w.T - (b @ w.T).T).square()) if dist == 'l2' else \
            (lambda a, b: (a @ w.T - (b @ w.T).T).abs())
        f = (lambda a, b: torch.cdist(a, b).square()) if dist == 'l2' else (lambda a, b: torch.cdist(a, b, p=1))
        off = ~torch.eye(zc.size(0), dtype=torch.bool)
        for alpha in (0.3, 1.0):
            loss = FeatureBMCLoss(1.0, dist=dist, head_weight=w, head_alpha=alpha).double()
            d = alpha * p(za, zc) / p(zc, zc)[off].mean() + (1 - alpha) * f(za, zc) / f(zc, zc)[off].mean()
            target = torch.nn.functional.cross_entropy(-d, torch.arange(za.size(0)))
            assert torch.allclose(loss(za, zc), target, atol=1e-10)
        # alpha = 1: moving za orthogonally to w changes nothing
        only_pred = FeatureBMCLoss(1.0, dist=dist, head_weight=w, head_alpha=1.0).double()
        u = torch.randn_like(za)
        u = u - (u @ w.T) / (w @ w.T) * w
        assert torch.allclose(only_pred(za, zc), only_pred(za + u, zc), atol=1e-10)
    assert torch.allclose(FeatureBMCLoss(0.7, head_weight=w, head_alpha=0.)(za, zc), FeatureBMCLoss(0.7)(za, zc))
