"""AugMix operations and the AugMix transform of the adaptation set (AugMix-augmented training split).

Re-implementation of google-research/augmix (augmentations.py, augment_and_mix), Hendrycks et al. ICLR 2020:

    chain_i  = op_depth o ... o op_1 (x),   i = 1..width
    x_aug    = sum_i w_i * chain_i,         w ~ Dirichlet(alpha, ..., alpha)
    x_mixed  = (1 - m) * x + m * x_aug,     m ~ Beta(alpha, alpha)

The AugMix transform of the adaptation set (class AugMix) draws w and m per image exactly as above, so alpha
sets the noise level: small alpha puts m near 0 or 1 (mostly clean or mostly augmented images), alpha = 1 makes
m uniform on [0, 1], large alpha concentrates m near 0.5 and the chain weights near 1 / width.
"""
import numpy as np
from PIL import Image, ImageOps, ImageEnhance


def _int_param(level, maxval):
    return int(level * maxval / 10)


def _float_param(level, maxval):
    return float(level) * maxval / 10.


def _sample_level(severity, rng):
    return rng.uniform(low=0.1, high=severity)


def _sign(rng):
    return 1 if rng.uniform() < 0.5 else -1


def autocontrast(img, severity, rng):
    return ImageOps.autocontrast(img)


def equalize(img, severity, rng):
    return ImageOps.equalize(img)


def posterize(img, severity, rng):
    bits = _int_param(_sample_level(severity, rng), 4)
    return ImageOps.posterize(img, 4 - bits)


def rotate(img, severity, rng):
    degrees = _int_param(_sample_level(severity, rng), 30) * _sign(rng)
    return img.rotate(degrees, resample=Image.BILINEAR)


def solarize(img, severity, rng):
    level = _int_param(_sample_level(severity, rng), 256)
    return ImageOps.solarize(img, 256 - level)


def shear_x(img, severity, rng):
    level = _float_param(_sample_level(severity, rng), 0.3) * _sign(rng)
    return img.transform(img.size, Image.AFFINE, (1, level, 0, 0, 1, 0), resample=Image.BILINEAR)


def shear_y(img, severity, rng):
    level = _float_param(_sample_level(severity, rng), 0.3) * _sign(rng)
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, level, 1, 0), resample=Image.BILINEAR)


def translate_x(img, severity, rng):
    level = _int_param(_sample_level(severity, rng), img.size[0] / 3) * _sign(rng)
    return img.transform(img.size, Image.AFFINE, (1, 0, level, 0, 1, 0), resample=Image.BILINEAR)


def translate_y(img, severity, rng):
    level = _int_param(_sample_level(severity, rng), img.size[1] / 3) * _sign(rng)
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, level), resample=Image.BILINEAR)


def _enhance(enhancer):
    def op(img, severity, rng):
        return enhancer(img).enhance(_float_param(_sample_level(severity, rng), 1.8) + 0.1)
    op.__name__ = enhancer.__name__.lower()
    return op


color, contrast, brightness, sharpness = (_enhance(e) for e in (
    ImageEnhance.Color, ImageEnhance.Contrast, ImageEnhance.Brightness, ImageEnhance.Sharpness))


SOURCE_PADDING = 16   # train.py: transforms.RandomCrop(img_size, padding=16)


def crop_pad(img, severity, rng):
    """The source model's RandomCrop(size, padding=16): zero-pad by 16 px, then a size x size window at a uniform
    random offset in [0, 32] (as torchvision). severity is unused: the source augmentation has a fixed range."""
    w, h = img.size
    padded = ImageOps.expand(img, border=SOURCE_PADDING, fill=0)
    top, left = int(rng.integers(0, 2 * SOURCE_PADDING + 1)), int(rng.integers(0, 2 * SOURCE_PADDING + 1))
    return padded.crop((left, top, left + w, top + h))


def hflip(img, severity, rng):
    """The source model's horizontal flip. Like every AugMix op it is applied whenever the chain draws it; with
    two ops drawn uniformly, a chain of any depth ends up mirrored with probability 0.5 (odd number of flips),
    the rate of RandomHorizontalFlip. severity is unused."""
    return ImageOps.mirror(img)

OP_SETS = {
    # AugMix default: the operations that do not overlap with the ImageNet-C corruptions
    "augmix": [autocontrast, equalize, posterize, rotate, solarize, shear_x, shear_y, translate_x, translate_y],
    # AugMix --all-ops: adds the photometric operations
    "all": [autocontrast, equalize, posterize, rotate, solarize, shear_x, shear_y, translate_x, translate_y,
            color, contrast, brightness, sharpness],
    "geometric": [rotate, shear_x, shear_y, translate_x, translate_y],
    "photometric": [autocontrast, equalize, posterize, solarize, color, contrast, brightness, sharpness],
    # the source model's own training augmentation (train.py: RandomCrop(padding=16) + RandomHorizontalFlip)
    "source": [crop_pad, hflip],
}


def to_array(img):
    """PIL RGB -> float32 CHW, identical to ToTensor() + Normalize([.5]*3, [.5]*3) of the eval split."""
    arr = np.asarray(img, dtype=np.float32) / 255.
    return ((arr - 0.5) / 0.5).transpose(2, 0, 1).copy()


def augmix_array(img, width, depth, alpha, severity, ops, rng):
    """One AugMix image as float32 HWC in [0, 1]: (1 - m) * x + m * sum_i w_i chain_i over ``width`` chains of
    ``depth`` ops, with w ~ Dirichlet(alpha, ..., alpha) and m ~ Beta(alpha, alpha) drawn per image."""
    base = np.asarray(img, dtype=np.float32) / 255.
    ws = rng.dirichlet([alpha] * width)
    m = np.float32(rng.beta(alpha, alpha))
    mix = np.zeros_like(base)
    for w in ws:
        aug = img.copy()
        for _ in range(depth):
            aug = ops[rng.integers(len(ops))](aug, severity, rng)
        mix += np.float32(w) * (np.asarray(aug, dtype=np.float32) / 255.)
    return ((1 - m) * base + m * mix).astype(np.float32)


def augmix_array_paired(img, width, depth, alpha, severity, ops, seed, index):
    """augmix_array with common random numbers across alpha (for the alpha search before adaptation).

    Image ``index`` always gets the same chains (same ops, strengths and signs, from a generator seeded with
    (seed, index)); only the mixing weights depend on alpha, through fixed uniforms pushed through the quantile
    functions: m = Beta(alpha, alpha)^-1(u_0), w_i ~ Gamma(alpha)^-1(u_i) normalised (= Dirichlet(alpha)).
    So the AugMix training set changes smoothly with alpha and a search over alpha is not chasing sampling noise.
    """
    from scipy.stats import beta as beta_dist, gamma as gamma_dist
    ops_rng = np.random.default_rng([seed, index, 0])
    u = np.random.default_rng([seed, index, 1]).uniform(1e-6, 1 - 1e-6, size=width + 1)
    m = np.float32(beta_dist.ppf(u[0], alpha, alpha))
    ws = gamma_dist.ppf(u[1:], alpha) if width > 1 else np.ones(1)
    ws = ws / ws.sum() if ws.sum() > 0 else np.full(width, 1.0 / width)
    base = np.asarray(img, dtype=np.float32) / 255.
    mix = np.zeros_like(base)
    for w in ws:
        aug = img.copy()
        for _ in range(depth):
            aug = ops[ops_rng.integers(len(ops))](aug, severity, ops_rng)
        mix += np.float32(w) * (np.asarray(aug, dtype=np.float32) / 255.)
    return ((1 - m) * base + m * mix).astype(np.float32)


def search_alpha(gap_fn, start=2.0, tol=0.02, max_iter=8, min_alpha=0.05, max_alpha=20.0):
    """Find the AugMix alpha with |gap_fn(alpha)| <= tol, where gap = DC(AugMix train) - DC(clean val).

    Larger alpha shrinks the source model's predictions more (scatter/w1_d2: the slope of y_pred on y falls
    monotonically with alpha), so gap > 0 (train less shrunk than val) asks for a larger alpha. From ``start`` the
    search doubles / halves alpha until the sign of gap flips (or a bound is reached), then bisects in log(alpha).
    Stops at |gap| <= tol or after ``max_iter`` evaluations.

    Returns (best alpha, history): best = the evaluated alpha with the smallest |gap|; history = one dict per
    evaluation (iter, alpha, gap and whatever else gap_fn returns as a dict with a 'gap' key).
    """
    if not 0 < min_alpha <= max_alpha:
        raise ValueError(f"need 0 < min_alpha <= max_alpha, got {min_alpha}, {max_alpha}")
    history = []

    def evaluate(alpha):
        out = gap_fn(alpha)
        row = dict(out) if isinstance(out, dict) else {"gap": float(out)}
        row = {"iter": len(history), "alpha": float(alpha), **row}
        if not np.isfinite(row["gap"]):
            raise ValueError(f"alpha search: DC gap is not finite at alpha={alpha:g}")
        history.append(row)
        return row["gap"]

    alpha = float(np.clip(start, min_alpha, max_alpha))
    gap = evaluate(alpha)
    under, over = None, None          # largest alpha with gap > 0, smallest alpha with gap < 0
    while abs(gap) > tol and len(history) < int(max_iter):
        if gap > 0:
            under = alpha if under is None else max(under, alpha)
        else:
            over = alpha if over is None else min(over, alpha)
        if under is not None and over is not None:
            alpha = float(np.sqrt(under * over))                  # bisection in log(alpha)
        elif gap > 0:
            if alpha >= max_alpha:
                break                                             # cannot shrink the predictions more
            alpha = min(alpha * 2.0, max_alpha)
        else:
            if alpha <= min_alpha:
                break                                             # cannot shrink them less
            alpha = max(alpha / 2.0, min_alpha)
        gap = evaluate(alpha)
    best = min(history, key=lambda r: abs(r["gap"]))
    return best["alpha"], history


class AugMix:
    """PIL image -> normalised CHW tensor, like ToTensor() + Normalize([.5]*3, [.5]*3) after AugMix.

    The random state comes from torch, which DataLoader seeds differently in every worker and epoch.
    """

    def __init__(self, width=1, depth=3, alpha=2.0, severity=3, ops="augmix"):
        if ops not in OP_SETS:
            raise ValueError(f"Unknown AugMix op set {ops!r}; choose one of {sorted(OP_SETS)}")
        if not float(alpha) > 0.0:
            raise ValueError(f"AugMix alpha={alpha} must be > 0 (Dirichlet / Beta concentration)")
        self.width, self.depth, self.alpha, self.severity, self.ops = width, depth, float(alpha), severity, OP_SETS[ops]

    def __call__(self, img):
        import torch
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))
        arr = augmix_array(img, self.width, self.depth, self.alpha, self.severity, self.ops, rng)
        return torch.from_numpy(((arr - 0.5) / 0.5).transpose(2, 0, 1).copy())

    def __repr__(self):
        return (f"AugMix(width={self.width}, depth={self.depth}, alpha={self.alpha:g}, "
                f"severity={self.severity}, ops={len(self.ops)})")
