"""Checks on finished runs, from their CSV files only (no GPU, no training).

    python check_existing_runs.py '<CKPT_ROOT>/<pretraining runs>*/<adapted run>*' --data_dir $DATA_DIR --out checks

For every run folder ({val,test}_{before,after}.csv):
1. rescaling baseline: y' = a * yhat + b fitted on the val predictions of the pretrained model (minimum val bMAE),
   against the adapted model, on test; 'after+rescale' fits a, b on the adapted model instead.
2. movement of the test predictions: Pearson correlation of (after - before) with the residual (y - before), per shot.
   The correlation of the rescaled predictions with the same residual is the reference to beat.
3. AugMix drift (augmix_check_train_{clean,augmix}.csv): slope of yhat(A(x)) - yhat(x) on the true age over the ages
   (negative = shrinkage towards the middle). The augmented images also have random crop + flip: diagnose_shrinkage.py
   isolates AugMix.
Runs that differ only in the timestamp of the pretraining folder form one group: mean +- std, and a paired t-test and
number of wins of the adapted model over the rescaling baseline.
The column 'val bMAE' is the only one to use for choosing hyperparameters; all others are test metrics.
Files: per_run.csv, summary.csv, paired.csv, movement.csv, drift.csv."""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

SHOTS = ('All', 'Many', 'Med', 'Few')


def shots(ages, counts):
    n = np.array([counts.get(int(a), 0) for a in ages])
    return {'All': np.ones(len(n), bool), 'Many': n > 100, 'Med': (n >= 20) & (n <= 100), 'Few': n < 20}


def metrics(p, y, counts):
    err = np.abs(p - y)
    per_age = pd.Series(err).groupby(y).mean()
    mi, ma = shots(y, counts), shots(per_age.index, counts)
    out = {f'bMAE {s}': per_age.values[ma[s]].mean() if ma[s].any() else np.nan for s in SHOTS}
    out.update({f'MAE {s}': err[mi[s]].mean() if mi[s].any() else np.nan for s in SHOTS})
    return out


def weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2.)]


def fit_rescale(p, y):
    """a in [0.8, 2], b exact (weighted median) minimising the bMAE of a * p + b."""
    w = 1. / pd.Series(y).groupby(y).transform('size').values
    best = (np.inf, 1., 0.)
    for a in np.arange(0.8, 2.0001, 0.005):
        b = weighted_median(y - a * p, w)
        loss = (w * np.abs(a * p + b - y)).sum() / w.sum()
        if loss < best[0]:
            best = (loss, a, b)
    return best[1], best[2]


def read(run, name):
    d = pd.read_csv(os.path.join(run, name))
    return d['y_pred'].values.astype(float), d['y_true'].values.astype(float)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='globs of run folders')
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--dataset', default='imdb_wiki')
    ap.add_argument('--out', default='checks')
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.data_dir, f'{args.dataset}.csv'))
    counts = df.loc[df['split'] == 'train', 'age'].astype(int).value_counts().to_dict()
    need = [f'{s}_{t}.csv' for s in ('val', 'test') for t in ('before', 'after')]
    runs = [r for r in sorted({os.path.abspath(r) for g in args.runs for r in glob.glob(g)})
            if all(os.path.isfile(os.path.join(r, f)) for f in need)]
    if not runs:
        raise SystemExit(f'no run folder with {need}')
    rows, moves, drift = [], [], []
    for run in runs:
        pre = os.path.basename(os.path.dirname(run))
        key = {'pretrain': re.sub(r'_20\d\d.*$', '', pre), 'run': os.path.basename(run), 'folder': pre}
        (pv, yv), (pt, yt) = read(run, 'val_before.csv'), read(run, 'test_before.csv')
        (av, yva), (at, yta) = read(run, 'val_after.csv'), read(run, 'test_after.csv')
        assert np.array_equal(yt, yta) and np.array_equal(yv, yva), f'{run}: before / after are different images'
        a, b = fit_rescale(pv, yv)
        a2, b2 = fit_rescale(av, yv)
        for name, p, v, (s, t) in (('pretrained', pt, pv, (1., 0.)), ('rescale', pt, pv, (a, b)),
                                   ('adapted', at, av, (1., 0.)), ('adapted+rescale', at, av, (a2, b2))):
            rows.append({**key, 'model': name, 'a': s, 'b': t,
                         'val bMAE': metrics(s * v + t, yv, counts)['bMAE All'], **metrics(s * p + t, yt, counts)})
        for s, m in shots(yt, counts).items():
            moves.append({**key, 'shot': s, 'adapted': corr((at - pt)[m], (yt - pt)[m]),
                          'rescale': corr((a * pt + b - pt)[m], (yt - pt)[m]),
                          'mean |after - before|': np.abs(at - pt)[m].mean() if m.any() else np.nan})
        f = [os.path.join(run, f'augmix_check_train_{k}.csv') for k in ('clean', 'augmix')]
        if all(map(os.path.isfile, f)):
            (c, y), (g, _) = read(run, os.path.basename(f[0])), read(run, os.path.basename(f[1]))
            pa = pd.Series(g - c).groupby(y).mean()
            r = stats.linregress(pa.index.values, pa.values)
            drift.append({**key, 'slope per year': r.slope, 'p': r.pvalue, 'youngest 10 ages': pa.values[:10].mean(),
                          'oldest 10 ages': pa.values[-10:].mean()})
    os.makedirs(args.out, exist_ok=True)
    rows, by = pd.DataFrame(rows), ['pretrain', 'run', 'model']
    cols = [c for c in rows if 'MAE' in c]
    rows.to_csv(os.path.join(args.out, 'per_run.csv'), index=False)
    g = rows.groupby(by, sort=False)[cols]
    mean, std, n = g.mean(), g.std(), g.size()
    table = pd.DataFrame({c: [f'{m:.2f} ± {s:.2f}' for m, s in zip(mean[c], std[c])] for c in cols}, index=mean.index)
    table.insert(0, 'N', n)
    table.to_csv(os.path.join(args.out, 'summary.csv'))
    paired = []
    for (pre, run), d in rows.groupby(['pretrain', 'run'], sort=False):
        w = d.pivot(index='folder', columns='model')
        for ref in ('pretrained', 'rescale'):
            for c in ('bMAE All', 'bMAE Many', 'bMAE Few', 'MAE All'):
                x = (w[c]['adapted'] - w[c][ref]).values
                paired.append({'pretrain': pre, 'run': run, 'adapted vs': ref, 'metric': c, 'N': len(x),
                               'mean diff': x.mean(), 'wins': int((x < 0).sum()),
                               'p (paired t)': stats.ttest_1samp(x, 0.).pvalue if len(x) > 1 else np.nan})
    for name, d in (('paired', paired), ('movement', moves), ('drift', drift)):
        d = pd.DataFrame(d)
        d.to_csv(os.path.join(args.out, f'{name}.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', None, 'display.max_colwidth', 60):
        print(table.to_string())
        print(pd.DataFrame(paired).drop(columns='run').to_string(index=False, float_format='%.3f'))
        print(pd.DataFrame(moves).groupby(['pretrain', 'run', 'shot'], sort=False)
              [['adapted', 'rescale', 'mean |after - before|']].mean().to_string(float_format='%.3f'))
        if drift:
            print(pd.DataFrame(drift).drop(columns=['run']).to_string(index=False, float_format='%.4f'))


if __name__ == '__main__':
    main()
