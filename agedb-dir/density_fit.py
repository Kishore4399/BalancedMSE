"""Statistics of the pretrained training features (numpy only), computed once before training on the feature bank
Z = {f0(x_n)} of the clean training images: bandwidth h and one prototype per age."""
import numpy as np


def bandwidth(z, tau):
    """h = tau * mean squared distance between two bank features (closed form, i = j pairs included)."""
    return float(tau * 2. * np.asarray(z, dtype=np.float64).var(0).sum())


def fit_prototypes(z, ages):
    """One prototype per (integer) training age: 'means' mu_y [K, D], 'counts' n_y [K], 'ages' [K], and 'within_var'
    [D], the pooled within-age variance s^2 (not used by the loss, which drops it: s^2 << h / 2)."""
    z, ages = np.asarray(z, dtype=np.float64), np.round(np.asarray(ages)).astype(int)
    u, inv = np.unique(ages, return_inverse=True)
    counts = np.bincount(inv)
    mu = np.zeros((len(u), z.shape[1]))
    np.add.at(mu, inv, z)
    mu /= counts[:, None]
    var = np.zeros(z.shape[1])
    for s in range(0, len(z), 8192):
        var += ((z[s:s + 8192] - mu[inv[s:s + 8192]]) ** 2).sum(0)
    return {'means': mu, 'counts': counts, 'ages': u, 'within_var': var / len(z)}
