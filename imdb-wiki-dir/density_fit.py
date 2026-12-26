"""Statistics of the pretrained training features (numpy only), computed once before training on the feature bank
Z = {f0(x_n)} of the clean training images: bandwidth h and one prototype per age."""
import numpy as np


def bandwidth(z, tau):
    """h = tau * mean squared distance between two bank features (closed form, i = j pairs included)."""
    return float(tau * 2. * np.asarray(z, dtype=np.float64).var(0).sum())


def fit_prototypes(z, ages, age_range=None):
    """One prototype per (integer) training age: 'means' mu_y [K, D], 'counts' n_y [K], 'ages' [K], and 'within_var'
    [D], the pooled within-age variance s^2 (not used by the loss, which drops it: s^2 << h / 2).
    age_range (lo, hi): as in FDS, ages < lo count as lo and ages > hi as hi (None: every age is its own class)."""
    z, ages = np.asarray(z, dtype=np.float64), np.round(np.asarray(ages)).astype(int)
    if age_range:
        ages = ages.clip(*age_range)
    u, inv = np.unique(ages, return_inverse=True)
    counts = np.bincount(inv)
    mu = np.zeros((len(u), z.shape[1]))
    np.add.at(mu, inv, z)
    mu /= counts[:, None]
    var = np.zeros(z.shape[1])
    for s in range(0, len(z), 8192):
        var += ((z[s:s + 8192] - mu[inv[s:s + 8192]]) ** 2).sum(0)
    return {'means': mu, 'counts': counts, 'ages': u, 'within_var': var / len(z)}


def smooth_prototypes(p, sigma, ks=5):
    """LDS on n_y and FDS on mu_y with one Gaussian label kernel (window of ks ages, only ages with training images):

        n~_y = sum_y' k(y, y') n_y',    mu~_y = sum_y' k(y, y') n_y' mu_y' / n~_y

    Unlike FDS, mu is weighted by n_y': an age with one image borrows from its neighbours, an age with many images hardly
    changes. k is normalized over y, so sum_y n~_y = N and sum_y n~_y mu~_y do not change. An age without a neighbour in
    the window keeps its own n_y and mu_y."""
    x = np.abs(p['ages'][:, None] - p['ages'][None, :])
    k = np.exp(-x ** 2 / (2. * sigma ** 2)) * (x <= ks // 2)
    w = k / k.sum(0) * p['counts']
    return {**p, 'counts': w.sum(1), 'means': w @ p['means'] / w.sum(1)[:, None]}
