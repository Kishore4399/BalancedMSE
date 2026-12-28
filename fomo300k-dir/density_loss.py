"""Density-corrected FBMC loss with age prototypes (mean over the batch):

    L_i = ||z_i^a - z_i^c||^2 + lambda * log sum_y n_y exp(-||z_i^a - mu_y||^2)

All features are divided by sqrt(h), h = tau * mean squared distance between two training features (one constant,
computed before training). z^a: student feature of A(x), z^c: frozen teacher feature of x, mu_y / n_y: mean teacher
feature / number of the clean training images of age y. The second term is, up to a constant, the log density of the
training features at z^a (one Gaussian per age, smoothed by N(0, h/2 I)); the within-age variance is dropped because
it is << h / 2 (its ratio is printed before training).
With lambda < 1 the pull to z^c wins far away, so the features stay bounded. With lambda >= 1 the squared norms cancel
(or flip sign) and the features drift until early stopping.

    proto  the loss above
    batch  the clean features of the minibatch instead of the prototypes (lambda = 1: the FBMC loss with a global h)
    none   consistency only (lambda = 0)"""
import torch
import torch.nn as nn

DENSITIES = ('proto', 'batch', 'none')


class DensityFBMCLoss(nn.Module):
    def __init__(self, density, h, lam=0.1, means=None, counts=None):
        super().__init__()
        assert density in DENSITIES and h > 0 and lam >= 0
        self.density, self.scale, self.lam = density, float(h) ** -0.5, float(lam)
        if density == 'proto':
            logn = torch.log(counts)
            center = means.mean(0)     # distances do not change; float32 is more accurate around 0
            self.register_buffer('center', center)
            self.register_buffer('mu', (means - center) * self.scale)
            self.register_buffer('bias', logn - (self.mu ** 2).sum(1))

    def log_kernels(self, za, zc=None):
        """log [ n_y exp(-||za - mu_y||^2) ] -> [B, number of prototypes] (batch: [B, B], all n = 1)."""
        if self.density == 'batch':
            c = zc.mean(0)
            mu = (zc - c) * self.scale
            bias = -(mu ** 2).sum(1)
        else:
            c, mu, bias = self.center, self.mu, self.bias
        z = (za - c) * self.scale
        return bias[None, :] - (z ** 2).sum(1)[:, None] + 2. * (z @ mu.T)

    def forward(self, za, zc):
        """za [B, D] student features (gradient), zc [B, D] teacher features. Returns loss and a dict of floats."""
        zc = zc.detach()
        cons = (((za - zc) * self.scale) ** 2).sum(1).mean()
        stats = {'cons': cons.item(), 'logp': 0., 'n_eff': 0.}
        if self.density == 'none':
            return cons, stats
        lk = self.log_kernels(za, zc)
        logp = torch.logsumexp(lk, 1).mean()
        with torch.no_grad():          # effective number of prototypes: exp(entropy of the kernel weights)
            logw = lk - torch.logsumexp(lk, 1)[:, None]
            n_eff = torch.exp(-(torch.exp(logw) * logw.clamp(min=-1e4)).sum(1)).mean()
        stats.update(logp=logp.item(), n_eff=n_eff.item())
        return cons + self.lam * logp, stats
