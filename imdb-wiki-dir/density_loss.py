"""Density-corrected FBMC loss: L_i = ||z_i^a - z_i^c||^2 / h + lambda * log p(z_i^a)  (mean over the batch).

p is the density of the clean training features under the frozen pretrained model, smoothed by N(0, h/2 I):
    kde    every bank feature is a kernel:        log sum_n exp(-||z^a - z_n||^2 / h)
    gmm    diagonal GMM fitted to the bank:       log sum_k pi_k N(z^a; mu_k, diag(var_k) + h/2 I)
    class  one Gaussian per training age:         log sum_y n_y/N N(z^a; mu_y, diag(s^2) + h/2 I)   (uses labels)
    batch  the clean features of the minibatch    (lambda = 1: the FBMC loss with a global h)
    none   consistency only (lambda = 0)
Additive constants independent of z^a are dropped, so the loss values of different densities are not comparable."""
import torch
import torch.nn as nn

DENSITIES = ('kde', 'gmm', 'class', 'batch', 'none')


class DensityFBMCLoss(nn.Module):
    def __init__(self, density, h, lam=1., bank=None, mixture=None):
        super().__init__()
        assert density in DENSITIES and h > 0 and lam >= 0
        self.density, self.h, self.lam = density, float(h), float(lam)
        if density == 'kde':
            center = bank.mean(0)      # distances do not change; float32 is more accurate around 0
            self.register_buffer('center', center)
            self.register_buffer('bank', bank - center)
            self.register_buffer('bank_sq', (self.bank ** 2).sum(1))
        elif density in ('gmm', 'class'):
            w, mu, var = mixture['weights'], mixture['means'], mixture['vars']
            center = (w[:, None] * mu).sum(0)
            mu, v = mu - center, var + self.h / 2.
            self.register_buffer('center', center)
            self.register_buffer('inv', 1. / v)
            self.register_buffer('mu_inv', mu / v)
            self.register_buffer('bias', torch.log(w) - 0.5 * torch.log(v).sum(1) - 0.5 * (mu ** 2 / v).sum(1))

    def log_kernels(self, za, zc=None):
        """Log of every (weighted) kernel at za [B, D] -> [B, number of kernels]; p is their sum."""
        if self.density == 'batch':
            c = zc.mean(0)             # expanded square: [B, B] memory instead of [B, B, D]
            z, zc = za - c, zc - c
            return -((z ** 2).sum(1)[:, None] + (zc ** 2).sum(1)[None, :] - 2. * (z @ zc.T)) / self.h
        z = za - self.center
        if self.density == 'kde':
            return -((z ** 2).sum(1)[:, None] + self.bank_sq[None, :] - 2. * (z @ self.bank.T)) / self.h
        return self.bias[None, :] - 0.5 * ((z ** 2) @ self.inv.T) + z @ self.mu_inv.T

    def forward(self, za, zc):
        """za [B, D] student features (gradient), zc [B, D] teacher features. Returns loss and a dict of floats."""
        zc = zc.detach()
        cons = (((za - zc) ** 2).sum(1) / self.h).mean()
        stats = {'cons': cons.item(), 'logp': 0., 'n_eff': 0.}
        if self.density == 'none':
            return cons, stats
        lk = self.log_kernels(za, zc)
        logp = torch.logsumexp(lk, 1).mean()
        with torch.no_grad():          # effective number of kernels: exp(entropy of the kernel weights)
            logw = lk - torch.logsumexp(lk, 1)[:, None]
            n_eff = torch.exp(-(torch.exp(logw) * logw.clamp(min=-1e4)).sum(1)).mean()
        stats.update(logp=logp.item(), n_eff=n_eff.item())
        return cons + self.lam * logp, stats
