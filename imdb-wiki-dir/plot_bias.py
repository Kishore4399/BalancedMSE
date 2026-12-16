"""Prediction error per age before / after retraining, val + test pooled.

Reads {val,test}_{before,after}.csv (y_pred, y_true) written by train.py / train_augmix_2stage.py into a run folder and the
train labels of <data_dir>/<dataset>.csv (shot groups: many > 100, few < 20 train images per age, as in validate()).
Writes <run folder>/bias.png:

    left    mean |p - y| per age (after: dots coloured by shot group + 5-age running mean; before: grey running mean)
    middle  feature space, independent of the regression head: mean signed error of the feature-space age
            (the nearest train-age centroid of the features, {split}_feat_{stage}.csv from train_augmix_2stage.py) per age.
            Regression to the mean shows up as > 0 at young ages and < 0 at old ages; flat at 0: no bias.
            Without the _feat files: mean signed error p - y of the predictions.
    right   MAE per shot group, before (hatched) vs after (solid), 95% bootstrap CI over images

Usage (also for runs of train.py):
    python plot_bias.py <run folder> --data_dir <data_dir> [--dataset imdb_wiki]
"""
import argparse
import os

import numpy as np
import pandas as pd

COLORS = {'many': '#2a7ae2', 'medium': '#f0a30a', 'few': '#ee6633'}


def shot_of(ages, train_labels, many_thr=100, few_thr=20):
    counts = pd.Series(np.asarray(train_labels).astype(int)).value_counts()
    n = counts.reindex(np.asarray(ages).astype(int)).fillna(0).values
    return np.where(n > many_thr, 'many', np.where(n < few_thr, 'few', 'medium'))


def running_mean(x, k=5):
    pad = k // 2
    xp = np.pad(x, pad, mode='edge')
    return np.convolve(xp, np.ones(k) / k, mode='valid')


def bootstrap_ci(v, n_boot=1000, seed=0):
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def load(run_dir, stage, kind=''):
    """val + test pooled; kind '' -> {split}_{stage}.csv (y_pred), '_feat' -> {split}_feat_{stage}.csv (y_feat)."""
    files = [os.path.join(run_dir, f'{s}{kind}_{stage}.csv') for s in ('val', 'test')]
    parts = [pd.read_csv(f) for f in files if os.path.isfile(f)]
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df['age'] = df['y_true'].round().astype(int)
    df['err'] = df['y_feat' if kind else 'y_pred'] - df['y_true']
    return df


def plot_bias(run_dir, train_labels, out=None, title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    after, before = load(run_dir, 'after'), load(run_dir, 'before')
    assert after is not None, f'no val_after.csv / test_after.csv in {run_dir}'
    counts = pd.Series(np.asarray(train_labels).astype(int)).value_counts().sort_index()

    def per_age(df):
        g = df.groupby('age')
        return pd.DataFrame({'abs': g['err'].apply(lambda e: e.abs().mean()), 'signed': g['err'].mean()})

    fa, fb = load(run_dir, 'after', '_feat'), load(run_dir, 'before', '_feat')
    panels = [(per_age(after), per_age(before) if before is not None else None, 'abs', 'mean |p - y| (years)')]
    if fa is not None:
        panels.append((per_age(fa), per_age(fb) if fb is not None else None, 'signed',
                       'feature-space age - y (nearest train-age centroid, years)'))
    else:
        panels.append((panels[0][0], panels[0][1], 'signed', 'mean p - y (years, > 0: too old)'))

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw={'width_ratios': [1.25, 1.25, 0.8]})
    for ax, (pa, pb, col, ylabel) in zip(axes[:2], panels):
        shot_age = shot_of(pa.index.values, train_labels)
        ax2 = ax.twinx()
        ax2.bar(counts.index, counts.values, width=1.0, color='#d9d7d2', zorder=0)
        ax2.set_yscale('log')
        ax2.set_ylabel('train images per age (log)', color='gray')
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for s in ('many', 'medium', 'few'):
            m = shot_age == s
            ax.scatter(pa.index.values[m], pa[col].values[m], s=18, color=COLORS[s], label=f'{s}-shot ages (after)',
                       zorder=3)
        ax.plot(pa.index.values, running_mean(pa[col].values), color='black', lw=1.5,
                label='5-age running mean (after)', zorder=4)
        if pb is not None:
            ax.plot(pb.index.values, running_mean(pb[col].values), color='gray', lw=1.5, ls='--',
                    label='5-age running mean (before)', zorder=4)
        if col == 'signed':
            ax.axhline(0, color='black', lw=0.8, ls=':')
        ax.set_xlabel('age')
        ax.set_ylabel(ylabel)
        ax.legend(loc='upper center', fontsize=9, frameon=False)

    # right: MAE per shot group, before (hatched) vs after (solid)
    ax = axes[2]
    groups = ['many', 'medium', 'few']
    x = np.arange(len(groups))
    sa = shot_of(after['age'].values, train_labels)
    sb = shot_of(before['age'].values, train_labels) if before is not None else None
    for i, s in enumerate(groups):
        v = after['err'].abs().values[sa == s]
        lo, hi = bootstrap_ci(v)
        ax.bar(i + 0.2, v.mean() if len(v) else np.nan, width=0.38, color=COLORS[s],
               yerr=[[v.mean() - lo], [hi - v.mean()]] if len(v) else None, capsize=4,
               label='after |p - y|' if i == 0 else None)
        if before is not None:
            vb = before['err'].abs().values[sb == s]
            lo, hi = bootstrap_ci(vb)
            ax.bar(i - 0.2, vb.mean() if len(vb) else np.nan, width=0.38, color=COLORS[s], alpha=0.45, hatch='//',
                   edgecolor='black', yerr=[[vb.mean() - lo], [hi - vb.mean()]] if len(vb) else None, capsize=4,
                   label='before |p - y|' if i == 0 else None)
    ax.set_xticks(x, [f'{s}\n(n={(sa == s).sum()})' for s in groups])
    ax.set_ylabel('MAE (years, image mean, 95% bootstrap CI)')
    ax.legend(fontsize=9, frameon=False)

    n = len(after)
    fig.suptitle(title or f'{os.path.basename(os.path.normpath(run_dir))}: prediction error, {n} val+test images')
    fig.tight_layout()
    out = out or os.path.join(run_dir, 'bias.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_augmix_check(clean, aug, train_labels, out, title='', aug_name='AugMix train', clean_train=None,
                      clean_train_name='clean train'):
    """clean / aug: DataFrames (y_true, y_pred) of the pretrained model on the clean val images and on the AugMix-ed
    training images. Left / middle: y_pred vs y scatter (shot colours, y = x, least-squares line); right: mean
    prediction per age of both (+ clean_train: the same training images without augmentation)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lo = min(clean['y_true'].min(), aug['y_true'].min()) - 5
    hi = max(clean['y_true'].max(), aug['y_true'].max()) + 5
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    for ax, df, name in ((axes[0], clean, 'clean val'), (axes[1], aug, aug_name)):
        y, p = df['y_true'].values, df['y_pred'].values
        shot = shot_of(np.round(y), train_labels)
        for s in ('many', 'medium', 'few'):
            m = shot == s
            ax.scatter(y[m], p[m], s=4 if len(y) > 5000 else 6, alpha=0.4, color=COLORS[s], label=f'{s} (n={m.sum()})')
        slope, icpt = np.polyfit(y, p, 1)
        ax.plot([lo, hi], [lo, hi], 'k:', lw=1, label='y = x')
        ax.plot([lo, hi], [slope * lo + icpt, slope * hi + icpt], 'k-', lw=1.2,
                label=f'fit: slope {slope:.2f}, intercept {icpt:.1f}')
        err = np.abs(p - y)
        bmae = pd.Series(err).groupby(np.round(y)).mean().mean()
        mae_s = '  '.join(f'{s} {err[shot == s].mean():.2f}' for s in ('many', 'medium', 'few'))
        ax.set_title(f'{name} ({len(y)} images): MAE {err.mean():.2f}, bMAE {bmae:.2f}\n{mae_s}', fontsize=10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel('y (age)')
        ax.set_ylabel('y_pred')
        ax.legend(fontsize=8, loc='upper left', frameon=False)
    ax = axes[2]
    ax.plot([lo, hi], [lo, hi], 'k:', lw=1, label='y = x')
    curves = [(clean, 'clean val', 'black'), (aug, aug_name, '#ee6633')]
    if clean_train is not None:
        curves.append((clean_train, clean_train_name, '#2a7ae2'))
    for df, name, c in curves:
        g = df.groupby(np.round(df['y_true']).astype(int))['y_pred'].mean()
        ax.plot(g.index, g.values, color=c, lw=1.5, label=name)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('y (age)')
    ax.set_ylabel('mean y_pred per age')
    ax.set_title('mean prediction per age', fontsize=10)
    ax.legend(fontsize=8, loc='upper left', frameon=False)
    fig.suptitle(f'pretrained model before retraining\n{title}', fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('--data_dir', required=True)
    p.add_argument('--dataset', default='imdb_wiki')
    p.add_argument('--out')
    a = p.parse_args()
    df = pd.read_csv(os.path.join(a.data_dir, f'{a.dataset}.csv'))
    print(plot_bias(a.run_dir, df[df['split'] == 'train']['age'], a.out))
