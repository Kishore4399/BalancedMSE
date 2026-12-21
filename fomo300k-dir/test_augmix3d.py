"""Checks of augmix3d_ops.py on a synthetic brain phantom (no data needed): python test_augmix3d.py"""
import time

import numpy as np

from augmix3d_ops import OP_SETS, AugMix3D, augmix_volume, from_unit, rotate, to_unit


def phantom(n=96, seed=0):
    """Skull-stripped-like volume: ellipsoid brain (GM shell, WM core, two CSF ventricles), z-scored inside the
    brain, background exactly 0 (as data/preprocess_fomo300k.py)."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n)] * 3, indexing='ij')
    r = (x / 0.75) ** 2 + (y / 0.9) ** 2 + (z / 0.8) ** 2
    vol = np.zeros((n, n, n), np.float32)
    vol[r < 1] = 0.6                                                       # grey matter
    vol[r < 0.6] = 1.0                                                     # white matter
    for sx in (-0.18, 0.18):                                               # lateral ventricles
        vol[((x - sx) / 0.1) ** 2 + (y / 0.35) ** 2 + ((z - 0.1) / 0.15) ** 2 < 1] = 0.2
    vol[r < 1] += rng.normal(0, 0.02, size=(r < 1).sum()).astype(np.float32)
    fg = r < 1
    vol[fg] = (vol[fg] - vol[fg].mean()) / vol[fg].std()
    vol[~fg] = 0
    return vol


def main():
    vol = phantom()
    fg = vol != 0
    u, m, lo, hi = to_unit(vol)
    assert np.allclose(from_unit(u, m, lo, hi), vol, atol=1e-5), 'to_unit / from_unit must be exact inverses'
    assert u[fg].min() >= 0 and u[fg].max() <= 1

    print(f"{'op':14s} {'sev':>3s} {'ms':>7s} {'mean|du|':>9s}")
    for op in OP_SETS['mri']:
        for sev in (1, 3, 10):
            rng = np.random.default_rng(sev)
            t = time.time()
            out = op(u, fg, sev, rng)
            ms = 1000 * (time.time() - t)
            assert out.shape == u.shape and out.dtype == np.float32, op.__name__
            assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1 + 1e-6, op.__name__
            print(f"{op.__name__:14s} {sev:3d} {ms:7.1f} {np.abs(out - u)[fg].mean():9.4f}")

    for name, ops in OP_SETS.items():
        for sev in (1, 3):
            rng = np.random.default_rng(1)
            t = time.time()
            out = augmix_volume(vol, 1, 3, 2.0, sev, ops, rng)
            ms = 1000 * (time.time() - t)
            assert out.shape == vol.shape and out.dtype == np.float32
            assert np.isfinite(out).all()
            assert (out[~fg] == 0).all(), 'background must stay 0'
            print(f"augmix {name:10s} sev {sev}: {ms:6.1f} ms, mean|dx| in brain {np.abs(out - vol)[fg].mean():.4f}")

    a = augmix_volume(vol, 3, 3, 1.0, 3, OP_SETS['mri'], np.random.default_rng(7))
    b = augmix_volume(vol, 3, 3, 1.0, 3, OP_SETS['mri'], np.random.default_rng(7))
    assert np.array_equal(a, b), 'same rng seed -> same volume'

    r = rotate(vol, 5, np.random.default_rng(0))
    assert r.shape == vol.shape and abs((r != 0).sum() / fg.sum() - 1) < 0.05, 'rotation keeps the brain size'
    out = AugMix3D(width=1, depth=3, alpha=2., severity=3, ops='mri', rotate_max=5)(vol, np.random.default_rng(0))
    assert out.shape == vol.shape and np.isfinite(out).all()
    print(AugMix3D(rotate_max=5))
    print('all checks passed')


if __name__ == '__main__':
    main()
