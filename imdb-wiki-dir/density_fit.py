"""Density models of the pretrained training features (numpy only): bandwidth, diagonal GMM, one Gaussian per age.
All are fitted once, before training, on the feature bank Z = {f0(x_n)} of the clean training images."""
import numpy as np


def bandwidth(z, tau):
    """h = tau * mean squared distance between two bank features (closed form, i = j pairs included)."""
    return float(tau * 2. * np.asarray(z, dtype=np.float64).var(0).sum())


def _log_joint(x, logw, mu, var):
    """log [ w_k N(x; mu_k, diag var_k) ] without the constant -D/2 log 2 pi; x [N, D] -> [N, K]."""
    inv = 1. / var
    quad = (x ** 2) @ inv.T - 2. * x @ (mu * inv).T + ((mu ** 2) * inv).sum(1)
    return logw - 0.5 * np.log(var).sum(1) - 0.5 * quad


def _logsumexp(a):
    m = a.max(1, keepdims=True)
    return m[:, 0] + np.log(np.exp(a - m).sum(1))


def fit_diag_gmm(z, k, iters=100, tol=1e-4, seed=0, floor=1e-3, chunk=8192):
    """EM for a GMM with diagonal covariances. Init: k-means (10 iterations from k random features). Variance floor:
    `floor` * the global variance of each dimension (+ a tiny constant for dead dimensions).
    Returns weights [K], means [K, D], vars [K, D] and the mean log-likelihood per iteration (no constant)."""
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape
    assert 1 <= k <= n
    shift = z.mean(0)          # EM in centred coordinates (precision)
    z = z - shift
    gvar = z.var(0)
    vmin = floor * gvar + 1e-6 * gvar.mean() + 1e-12
    mu = z[np.random.default_rng(seed).choice(n, k, replace=False)].copy()
    zz = (z ** 2).sum(1)
    for _ in range(10):
        lab = np.concatenate([(-2. * z[s:s + chunk] @ mu.T + (mu ** 2).sum(1)).argmin(1) for s in range(0, n, chunk)])
        for j in range(k):
            if (lab == j).any():
                mu[j] = z[lab == j].mean(0)
    w = np.maximum(np.bincount(lab, minlength=k), 1e-3).astype(float)
    w /= w.sum()
    var = np.stack([z[lab == j].var(0) if (lab == j).sum() > 1 else gvar for j in range(k)])
    var = np.maximum(var, vmin)
    history = []
    for _ in range(iters):
        nk, s1, s2, ll = np.zeros(k), np.zeros((k, d)), np.zeros((k, d)), 0.
        logw = np.log(w)
        for s in range(0, n, chunk):
            x = z[s:s + chunk]
            lj = _log_joint(x, logw, mu, var)
            lse = _logsumexp(lj)
            r = np.exp(lj - lse[:, None])
            ll += lse.sum()
            nk += r.sum(0)
            s1 += r.T @ x
            s2 += r.T @ (x ** 2)
        history.append(ll / n)
        nk = np.maximum(nk, 1e-8)
        w, mu = nk / nk.sum(), s1 / nk[:, None]
        var = np.maximum(s2 / nk[:, None] - mu ** 2, vmin)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol * d:
            break
    return {'weights': w, 'means': mu + shift, 'vars': var, 'loglik': np.array(history)}


def fit_class_gaussians(z, ages):
    """One Gaussian per (integer) training age: weight n_y / N, mean mu_y, one pooled within-age diagonal variance."""
    z, ages = np.asarray(z, dtype=np.float64), np.round(np.asarray(ages)).astype(int)
    u, inv = np.unique(ages, return_inverse=True)
    counts = np.bincount(inv)
    mu = np.zeros((len(u), z.shape[1]))
    np.add.at(mu, inv, z)
    mu /= counts[:, None]
    var = np.zeros(z.shape[1])
    for s in range(0, len(z), 8192):
        var += ((z[s:s + 8192] - mu[inv[s:s + 8192]]) ** 2).sum(0)
    return {'weights': counts / counts.sum(), 'means': mu, 'vars': np.tile(var / len(z), (len(u), 1)), 'ages': u}
