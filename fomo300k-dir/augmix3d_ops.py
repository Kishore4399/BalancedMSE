"""AugMix for 3D brain MRI (FOMO300K: skull-stripped, registered, 96^3, foreground z-scored, background 0).

Same mixing as AugMix (Hendrycks et al. ICLR 2020) and as ../agedb-dir/augmix_ops.py:

    chain_i  = op_depth o ... o op_1 (x),   i = 1..width
    x_aug    = sum_i w_i * chain_i,         w ~ Dirichlet(alpha, ..., alpha)
    x_mixed  = (1 - m) * x + m * x_aug,     m ~ Beta(alpha, alpha)

The operations only imitate acquisition / scanner differences between sites (the main shift in FOMO300K, 415
datasets) and never change the anatomy, which carries the age (atrophy, ventricle size, sulcal width): no zoom, no
elastic deformation, no equalize / solarize. Geometry stays out of the chains, because mixing chains that are
rotated differently would give double edges (e.g. around the ventricles); an optional small rotation (rotate_max)
is applied once to x before the chains.

Intensity domain: the brain voxels (fg = vol != 0) are mapped linearly to u in [0, 1] (fg min -> 0, fg max -> 1,
exactly invertible), every op works on u inside the brain mask, the mix is mapped back to the z-score scale and the
background is set to 0 again.

Severity as in augmix_ops.py: every op draws level ~ U(0.1, severity) and uses level / 10 of its maximum strength,
so severity 1 is mild and severity 10 the maximum below:

    op          maximum (severity 10)                       imitates
    autocontrast window clipped at up to 10 % per tail       intensity normalisation / windowing
    gamma        u ** exp(+-1)                               contrast of the sequence (T1w variants)
    bias_field   smooth log-gain field, max |log gain| 1     coil / B1 inhomogeneity
    posterize    4 grey levels                               bit depth, compression
    noise        Rician, sigma 0.2                           SNR (field strength, coils)
    blur         Gaussian, sigma 3 voxels                    lower resolution
    anisotropy   down / up sampling of one axis, x 6         thick slices (2D acquisitions)
    ringing      k-space truncation of one axis to 50 %      Gibbs ringing
    rotate_max   (outside the chains) degrees per axis       head position (scans are registered: keep small)

Blur, anisotropy (and motion, not included) can make a brain look older (apparent grey-matter loss): check the
pretrained model on A(x) vs x per age before using them at high severity (op set "mri_safe" leaves them out).
"""
import numpy as np
from scipy import ndimage


def _float_param(level, maxval):
    return float(level) * maxval / 10.


def _int_param(level, maxval):
    return int(level * maxval / 10)


def _sample_level(severity, rng):
    return rng.uniform(low=0.1, high=severity)


def _sign(rng):
    return 1 if rng.uniform() < 0.5 else -1


def _masked_smooth(u, fg, smooth):
    """smooth(u * fg) / smooth(fg) inside the mask: no darkening at the brain border from the zero background."""
    num, den = smooth(u * fg), smooth(fg.astype(np.float32))
    # brain voxels at the border that the smoothed mask barely reaches (e.g. after down / up sampling) keep u
    out = np.where(den > 0.2, num / np.maximum(den, 0.2), u)
    return np.where(fg, np.clip(out, 0, 1), 0.).astype(np.float32)


# ------------------------------------------------------------------ ops: (u, fg, severity, rng) -> u, u in [0, 1]

def autocontrast(u, fg, severity, rng):
    """Re-window: clip at random lower / upper percentiles of the brain (up to 10 % each) and stretch to [0, 1]."""
    p = _float_param(_sample_level(severity, rng), 10.)
    lo, hi = np.percentile(u[fg], [rng.uniform(0, p), 100 - rng.uniform(0, p)])
    return np.clip((u - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def gamma(u, fg, severity, rng):
    """Contrast change u ** g, g = exp(+-level / 10)."""
    g = np.exp(_float_param(_sample_level(severity, rng), 1.) * _sign(rng))
    return np.power(u, g, dtype=np.float32)


def bias_field(u, fg, severity, rng):
    """Multiplicative smooth field exp(b): b a random polynomial of degree <= 3 in (x, y, z) in [-1, 1]^3, rescaled
    so that max |b - mean_brain(b)| = level / 10 (log gain; 0.3 = x0.74 .. x1.35)."""
    pw = [np.stack([np.linspace(-1, 1, n, dtype=np.float32) ** p for p in range(4)]) for n in u.shape]
    i, j, k = np.indices((4, 4, 4))
    coef = np.where((i + j + k <= 3) & (i + j + k > 0), rng.uniform(-1, 1, size=(4, 4, 4)), 0.).astype(np.float32)
    b = np.einsum('ijk,ia,jb,kc->abc', coef, *pw, optimize=True)
    b -= b[fg].mean()
    b *= _float_param(_sample_level(severity, rng), 1.) / max(np.abs(b[fg]).max(), 1e-6)
    return np.clip(u * np.exp(b), 0, 1).astype(np.float32)


def posterize(u, fg, severity, rng):
    """Quantise to 2 ** (8 - bits) grey levels, bits = int(level * 6 / 10) (severity 1: no-op, as 2D posterize)."""
    n = 2 ** (8 - _int_param(_sample_level(severity, rng), 6))
    return (np.round(u * (n - 1)) / (n - 1)).astype(np.float32)


def noise(u, fg, severity, rng):
    """Rician noise (magnitude of complex Gaussian noise), sigma = level / 10 * 0.2."""
    s = _float_param(_sample_level(severity, rng), 0.2)
    n1 = rng.normal(0., s, size=u.shape).astype(np.float32)
    n2 = rng.normal(0., s, size=u.shape).astype(np.float32)
    return np.clip(np.sqrt((u + n1) ** 2 + n2 ** 2), 0, 1).astype(np.float32)


def blur(u, fg, severity, rng):
    """Isotropic Gaussian blur inside the brain, sigma = level / 10 * 3 voxels."""
    s = _float_param(_sample_level(severity, rng), 3.)
    return _masked_smooth(u, fg, lambda v: ndimage.gaussian_filter(v, s))


def anisotropy(u, fg, severity, rng):
    """Thick slices: down-sample one random axis by 1 + level / 10 * 5 (linear) and up-sample it back."""
    f, ax = 1. + _float_param(_sample_level(severity, rng), 5.), int(rng.integers(3))
    shape = u.shape

    def down_up(v):
        zoom = [1., 1., 1.]
        zoom[ax] = 1. / f
        small = ndimage.zoom(v, zoom, order=1)
        back = [1., 1., 1.]
        back[ax] = shape[ax] / small.shape[ax]
        out = ndimage.zoom(small, back, order=1)
        return out[:shape[0], :shape[1], :shape[2]]   # zoom may round one voxel up
    return _masked_smooth(u, fg, down_up)


def ringing(u, fg, severity, rng):
    """Gibbs ringing: keep the lowest (1 - level / 10 * 0.5) of the frequencies of one random axis (k-space
    truncation of the read-out / phase direction)."""
    keep, ax = 1. - _float_param(_sample_level(severity, rng), 0.5), int(rng.integers(3))
    k = np.fft.rfft(u * fg, axis=ax)
    cut = max(int(np.ceil(keep * k.shape[ax])), 1)
    sl = [slice(None)] * 3
    sl[ax] = slice(cut, None)
    k[tuple(sl)] = 0
    v = np.fft.irfft(k, n=u.shape[ax], axis=ax).astype(np.float32)
    return np.where(fg, np.clip(v, 0, 1), 0.).astype(np.float32)


OP_SETS = {
    # every acquisition op
    "mri": [autocontrast, gamma, bias_field, posterize, noise, blur, anisotropy, ringing],
    # without the ones that lower the resolution (they may look like atrophy, i.e. older)
    "mri_safe": [autocontrast, gamma, bias_field, posterize, noise, ringing],
    "intensity": [autocontrast, gamma, bias_field, posterize],
    "resolution": [blur, anisotropy, ringing],
}


# ------------------------------------------------------------------ geometry (outside the chains)

def rotate(vol, max_degrees, rng):
    """Small rotation about the volume centre, U(-max, max) degrees per axis (linear; the brain mask with nearest
    neighbour, background stays exactly 0)."""
    if max_degrees <= 0:
        return vol
    a = np.deg2rad(rng.uniform(-max_degrees, max_degrees, size=3))
    cx, sx, cy, sy, cz, sz = np.cos(a[0]), np.sin(a[0]), np.cos(a[1]), np.sin(a[1]), np.cos(a[2]), np.sin(a[2])
    rot = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
           @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    c = (np.array(vol.shape) - 1) / 2.
    off = c - rot @ c
    out = ndimage.affine_transform(vol, rot, offset=off, order=1, mode='constant', cval=0.)
    mask = ndimage.affine_transform((vol != 0).astype(np.float32), rot, offset=off, order=0, mode='constant') > 0.5
    return np.where(mask, out, 0.).astype(np.float32)


# ------------------------------------------------------------------ AugMix

def to_unit(vol):
    """z-scored volume (background 0) -> (u in [0, 1] inside the brain, brain mask, lo, hi) with vol = lo + u * (hi - lo)."""
    fg = vol != 0
    if fg.sum() < 100:
        return np.zeros_like(vol, dtype=np.float32), fg, 0., 1.
    lo, hi = float(vol[fg].min()), float(vol[fg].max())
    u = np.where(fg, (vol - lo) / max(hi - lo, 1e-6), 0.).astype(np.float32)
    return u, fg, lo, hi


def from_unit(u, fg, lo, hi):
    return np.where(fg, lo + u * (hi - lo), 0.).astype(np.float32)


def augmix_volume(vol, width, depth, alpha, severity, ops, rng, rotate_max=0.):
    """One AugMix volume (float32, same shape and scale as vol, background 0): (1 - m) * x + m * sum_i w_i chain_i,
    w ~ Dirichlet(alpha), m ~ Beta(alpha, alpha), chains of ``depth`` ops drawn uniformly from ``ops``; with
    rotate_max > 0, x is first rotated once by U(-rotate_max, rotate_max) degrees per axis."""
    vol = rotate(np.asarray(vol, dtype=np.float32), rotate_max, rng)
    u, fg, lo, hi = to_unit(vol)
    if not fg.any():
        return vol
    ws = rng.dirichlet([alpha] * width)
    m = np.float32(rng.beta(alpha, alpha))
    mix = np.zeros_like(u)
    for w in ws:
        aug = u
        for _ in range(depth):
            aug = ops[rng.integers(len(ops))](aug, fg, severity, rng)
        mix += np.float32(w) * aug
    return from_unit((1 - m) * u + m * mix, fg, lo, hi)


class AugMix3D:
    """(D, H, W) volume -> AugMix volume, for a Dataset's __getitem__. The random state comes from torch, which
    DataLoader seeds differently in every worker and epoch."""

    def __init__(self, width=1, depth=3, alpha=2.0, severity=1, ops="mri", rotate_max=0.):
        if ops not in OP_SETS:
            raise ValueError(f"Unknown 3D AugMix op set {ops!r}; choose one of {sorted(OP_SETS)}")
        if not float(alpha) > 0.0:
            raise ValueError(f"AugMix alpha={alpha} must be > 0")
        self.width, self.depth, self.alpha, self.severity = width, depth, float(alpha), severity
        self.ops_name, self.ops, self.rotate_max = ops, OP_SETS[ops], float(rotate_max)

    def __call__(self, vol, rng=None):
        if rng is None:
            import torch
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))
        return augmix_volume(vol, self.width, self.depth, self.alpha, self.severity, self.ops, rng, self.rotate_max)

    def __repr__(self):
        return (f"AugMix3D(width={self.width}, depth={self.depth}, alpha={self.alpha:g}, severity={self.severity}, "
                f"ops={self.ops_name}: {', '.join(op.__name__ for op in self.ops)}, rotate_max={self.rotate_max:g})")
