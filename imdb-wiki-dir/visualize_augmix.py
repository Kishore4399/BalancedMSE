"""Show a few training images and their AugMix views, exactly as train_augmix_2stage.py builds them.

Each row is one image (its age in the row label). Columns:
    original | x = source augmentation (Resize, RandomCrop(padding 16), flip) | A(x) view 1 ... view K
With --severities 1 3 5 the AugMix columns are one view per severity instead, all with the same random chains
(same ops, mixing weights and x), so the columns differ only in the severity.

    python visualize_augmix.py --data_dir <data_dir> [--dataset imdb_wiki] [--n_images 6 --n_views 4]
    python visualize_augmix.py --data_dir <data_dir> --severities 1 3 5 --aug_ops all
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

from augmix_ops import OP_SETS, augmix_array, crop_pad, hflip

p = argparse.ArgumentParser()
p.add_argument('--data_dir', required=True, help='folder with <dataset>.csv and the images')
p.add_argument('--dataset', default='imdb_wiki')
p.add_argument('--split', default='train')
p.add_argument('--n_images', type=int, default=6, help='rows')
p.add_argument('--n_views', type=int, default=4, help='AugMix views per image (ignored with --severities)')
p.add_argument('--select', default='age', choices=['age', 'random'],
               help='age: images at evenly spaced age quantiles (young to old); random: uniform')
p.add_argument('--img_size', type=int, default=224)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--aug_ops', default='augmix', choices=sorted(OP_SETS))
p.add_argument('--aug_width', type=int, default=1)
p.add_argument('--aug_depth', type=int, default=3)
p.add_argument('--aug_alpha', type=float, default=2.)
p.add_argument('--aug_severity', type=int, default=1)
p.add_argument('--severities', type=int, nargs='*', default=None, help='one AugMix column per severity')
p.add_argument('--out', default=None, help='output png (default: augmix_examples_<setting>.png here)')
args = p.parse_args()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

df = pd.read_csv(os.path.join(args.data_dir, f'{args.dataset}.csv'))
df = df[df['split'] == args.split].reset_index(drop=True)
rng = np.random.default_rng(args.seed)
if args.select == 'age':
    df = df.sort_values('age').reset_index(drop=True)
    idx = np.linspace(0, len(df) - 1, args.n_images).round().astype(int)
    rows = df.iloc[idx]
else:
    rows = df.iloc[rng.choice(len(df), args.n_images, replace=False)]

ops = OP_SETS[args.aug_ops]
if args.severities:
    aug_cols = [(f'AugMix, severity {s}', s) for s in args.severities]
else:
    aug_cols = [(f'A(x), view {k + 1}', args.aug_severity) for k in range(args.n_views)]
n_cols = 2 + len(aug_cols)

fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.1 * n_cols, 2.2 * len(rows)), squeeze=False)
for r, (_, row) in enumerate(rows.iterrows()):
    img = Image.open(os.path.join(args.data_dir, row['path'])).convert('RGB').resize((args.img_size,) * 2)
    img_rng = np.random.default_rng([args.seed, r])
    x = crop_pad(img, 0, img_rng)                       # RandomCrop(img_size, padding=16)
    if img_rng.random() < 0.5:                          # RandomHorizontalFlip
        x = hflip(x, 0, img_rng)
    panels = [('original', np.asarray(img)), ('x (source aug.)', np.asarray(x))]
    for k, (name, sev) in enumerate(aug_cols):
        # --severities: the same chains for every severity (same generator); views: a new generator each
        view_rng = np.random.default_rng([args.seed, r, 0 if args.severities else k + 1])
        a = augmix_array(x, args.aug_width, args.aug_depth, args.aug_alpha, sev, ops, view_rng)
        panels.append((name, (np.clip(a, 0, 1) * 255).astype(np.uint8)))
    for c, (name, arr) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(arr)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(name, fontsize=9)
    axes[r, 0].set_ylabel(f"age {int(row['age'])}", fontsize=10)

setting = (f"ops={args.aug_ops}, width={args.aug_width}, depth={args.aug_depth}, alpha={args.aug_alpha:g}, "
           + (f"severities={args.severities}" if args.severities else f"severity={args.aug_severity}"))
fig.suptitle(f'{args.dataset} {args.split}: AugMix ({setting})', fontsize=11)
fig.tight_layout()
out = args.out or (f'augmix_examples_{args.dataset}_{args.aug_ops}_w{args.aug_width}_d{args.aug_depth}'
                   f'_a{args.aug_alpha:g}_s{"-".join(map(str, args.severities)) if args.severities else args.aug_severity}.png')
fig.savefig(out, dpi=150)
print(f'Saved {out}')
