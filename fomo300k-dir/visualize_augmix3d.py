"""Look at the 3D AugMix of augmix3d_ops.py on real FOMO300K volumes (or on the phantom of test_augmix3d.py).

    python visualize_augmix3d.py --npy /path/to/a.npy [/path/to/b.npy ...] --out augmix3d.png
    python visualize_augmix3d.py --csv ./data/fomo300k.csv --data_dir $DATA_DIR --n 2 --out augmix3d.png
    python visualize_augmix3d.py --phantom --out augmix3d_phantom.png

One figure per volume:
  * ops panel: every op of --ops at the severities --severities (one draw each; rows = ops), mid axial slice, with
    the difference to the input below each row's images (same colour range for all differences);
  * mix panel: --samples full AugMix volumes (--width / --depth / --alpha / --severity / --rotate_max) in the three
    orientations (axial, coronal, sagittal), the input in the first row.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from augmix3d_ops import OP_SETS, augmix_volume, from_unit, to_unit

GRAY = matplotlib.colormaps['gray'].with_extremes(bad='black')   # background (masked) drawn black


def mid_slices(vol):
    """(axial, coronal, sagittal) mid slices of a RAS volume (axis 0 = left-right, 1 = posterior-anterior,
    2 = inferior-superior), oriented for display."""
    a, b, c = (s // 2 for s in vol.shape)
    return tuple(np.ma.masked_equal(np.rot90(s), 0) for s in (vol[:, :, c], vol[:, b, :], vol[a, :, :]))


def ops_panel(vol, ops, severities, seed, title, path):
    u, fg, lo, hi = to_unit(vol)
    base = mid_slices(vol)[0]
    vmin, vmax = np.percentile(vol[fg], [0.5, 99.5]) if fg.any() else (vol.min(), vol.max())
    fig, axes = plt.subplots(2 * len(ops), len(severities) + 1, figsize=(2.2 * (len(severities) + 1), 2.2 * 2 * len(ops)))
    for r, op in enumerate(ops):
        ax = axes[2 * r, 0]
        ax.imshow(base, cmap=GRAY, vmin=vmin, vmax=vmax)
        ax.set_ylabel(op.__name__, fontsize=10)
        ax.set_title('input' if r == 0 else '', fontsize=9)
        axes[2 * r + 1, 0].axis('off')
        for c, sev in enumerate(severities, start=1):
            rng = np.random.default_rng([seed, r, c])
            out = from_unit(op(u, fg, sev, rng), fg, lo, hi)
            s = mid_slices(out)[0]
            axes[2 * r, c].imshow(s, cmap=GRAY, vmin=vmin, vmax=vmax)
            axes[2 * r, c].set_title(f'severity {sev}', fontsize=9)
            axes[2 * r + 1, c].imshow((s - base).filled(0), cmap='coolwarm', vmin=-1, vmax=1)
            axes[2 * r + 1, c].set_title(f'diff, mean|d| {np.abs(out - vol)[fg].mean():.3f}', fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def mix_panel(vol, args, ops, seed, title, path):
    fg = vol != 0
    vmin, vmax = np.percentile(vol[fg], [0.5, 99.5]) if fg.any() else (vol.min(), vol.max())
    vols = [vol] + [augmix_volume(vol, args.width, args.depth, args.alpha, args.severity, ops,
                                  np.random.default_rng([seed, 1000 + i]), args.rotate_max)
                    for i in range(args.samples)]
    fig, axes = plt.subplots(len(vols), 3, figsize=(7, 2.3 * len(vols)))
    for r, v in enumerate(vols):
        for c, (s, name) in enumerate(zip(mid_slices(v), ('axial', 'coronal', 'sagittal'))):
            axes[r, c].imshow(s, cmap=GRAY, vmin=vmin, vmax=vmax)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(name, fontsize=9)
        axes[r, 0].set_ylabel('input' if r == 0 else f'AugMix {r}\nmean|d| {np.abs(v - vol)[fg].mean():.3f}',
                              fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--npy', nargs='*', default=[], help='preprocessed volumes (.npy)')
    p.add_argument('--csv', default=None, help='fomo300k.csv: take --n random training volumes from it')
    p.add_argument('--data_dir', default='.', help='folder the csv paths are relative to')
    p.add_argument('--n', type=int, default=2, help='number of volumes taken from --csv')
    p.add_argument('--phantom', action='store_true', help='use the synthetic phantom of test_augmix3d.py')
    p.add_argument('--ops', default='mri', choices=sorted(OP_SETS), help='op set')
    p.add_argument('--severities', type=int, nargs='+', default=[1, 3, 5, 10], help='ops panel: severities')
    p.add_argument('--width', type=int, default=1)
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--alpha', type=float, default=2.)
    p.add_argument('--severity', type=int, default=1, help='mix panel: AugMix severity')
    p.add_argument('--rotate_max', type=float, default=0., help='mix panel: rotation before the chains (degrees)')
    p.add_argument('--samples', type=int, default=4, help='mix panel: number of AugMix volumes')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='augmix3d.png', help='output png (suffixed per volume and panel)')
    args = p.parse_args()

    items = [(os.path.basename(f), np.load(f).astype(np.float32)) for f in args.npy]
    if args.csv:
        df = pd.read_csv(args.csv)
        df = df[df['split'] == 'train'].sample(n=args.n, random_state=args.seed)
        items += [(f"{os.path.basename(r.path)} (age {r.age})",
                   np.load(os.path.join(args.data_dir, r.path)).astype(np.float32)) for r in df.itertuples()]
    if args.phantom:
        from test_augmix3d import phantom
        items.append(('phantom', phantom()))
    if not items:
        p.error('give --npy, --csv or --phantom')

    ops = OP_SETS[args.ops]
    stem, ext = os.path.splitext(args.out)
    for i, (name, vol) in enumerate(items):
        print('saved', ops_panel(vol, ops, args.severities, args.seed, f'{name}: ops of "{args.ops}"',
                                 f'{stem}_{i}_ops{ext or ".png"}'))
        print('saved', mix_panel(vol, args, ops, args.seed,
                                 f'{name}: AugMix {args.ops}, width {args.width}, depth {args.depth}, '
                                 f'alpha {args.alpha:g}, severity {args.severity}, rotate {args.rotate_max:g} deg',
                                 f'{stem}_{i}_mix{ext or ".png"}'))


if __name__ == '__main__':
    main()
