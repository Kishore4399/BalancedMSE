########################################################################################
# Train/val/test split for FOMO300K-DIR, following the AgeDB-DIR / IMDB-WIKI-DIR protocol
# of Yang et al. (ICML 2021), data/preprocess_*.py: for every 1-year age bin,
# curr_size = min(n_bin // divisor, max_size) samples go to val and as many to test
# (balanced val/test), everything else stays in train (natural, imbalanced).
# Yang et al. use divisor 3 / max 30 (AgeDB) and divisor 5 / max 150 (IMDB-WIKI). Here divisor 5, max 30:
# with divisor 3 the sparse ages (>= 43, ~90 scans per year) lose 2/3 of their scans to val/test plus the other
# scans of the chosen subjects, leaving only 381 training scans >= 43 years (41 few-shot bins);
# divisor 5 leaves 1,409 (14 few-shot bins).
#
# Labels: integer ages, age = floor(raw age) (completed years, as in AgeDB / IMDB-WIKI);
# the raw value is kept in column 'age_raw'.
#
# MRI-specific (several scans per subject):
#   * the split is made per subject (dataset + participant_id), so no subject is in two splits;
#   * val/test subjects are drawn uniformly from ALL subjects with a scan of that age (not only
#     single-scan subjects, which would under-represent the longitudinal / test-retest datasets);
#   * a val/test subject contributes exactly one scan (randomly chosen among its scans of that age),
#     so val/test stay balanced and independent; its other scans are marked split='unused'
#     (train.py ignores them: they can be neither in train, which would leak the subject, nor in val/test).
#
# Usage (from fomo300k-dir/):
#   python data/create_fomo300k_split.py --in_csv FOMO300K_fold.csv --out_csv data/fomo300k.csv
# also writes data/fomo300k_label_distribution.png
########################################################################################
import os
import argparse

import numpy as np
import pandas as pd


def make_balanced_testset(df, divisor=3, max_size=30, seed=666, max_age=121):
    df = df.copy()
    df['subject_id'] = df['dataset'].astype(str) + '_' + df['participant_id'].astype(str)
    df['age_raw'] = df['age']
    df['age'] = np.floor(df['age_raw']).astype(int)

    rng = np.random.RandomState(seed)
    used = set()
    split = pd.Series('train', index=df.index)
    for value in range(max_age):
        in_bin = df[df['age'] == value]
        n_bin = len(in_bin)                                   # number of scans, as in Yang et al.
        if n_bin == 0:
            continue
        cand = np.array(sorted(set(in_bin['subject_id']) - used))
        rng.shuffle(cand)
        curr_size = min(n_bin // divisor, max_size, len(cand) // 2)
        for name, subjects in (('val', cand[:curr_size]), ('test', cand[curr_size:curr_size * 2])):
            for s in subjects:
                scans = in_bin.index[in_bin['subject_id'] == s].to_numpy()
                keep = rng.choice(scans)
                split[df['subject_id'] == s] = 'unused'      # all scans of the subject ...
                split[keep] = name                            # ... except the one used for val/test
                used.add(s)
    df['split'] = split
    assert df[df['split'] != 'unused'].groupby('subject_id')['split'].nunique().max() == 1
    assert df[df['split'].isin(['val', 'test'])]['subject_id'].is_unique
    return df


def plot_label_distribution(df, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    bins = np.arange(0, df['age'].max() + 2)
    train = df[df['split'] == 'train']['age']
    cnt = train.value_counts()
    many, few = set(cnt[cnt > 100].index), set(cnt[cnt < 20].index)

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex='all')
    n, _, patches = ax[0].hist(train, bins=bins, color='#4C72B0', edgecolor='white', linewidth=0.3)
    for p, left in zip(patches, bins[:-1]):
        p.set_facecolor('#4C72B0' if left in many else ('#C44E52' if left in few else '#DD8452'))
    ax[0].set_yscale('log')
    ax[0].set_title(f"FOMO300K-DIR train: {len(train)} scans, {df[df['split'] == 'train']['subject_id'].nunique()} subjects "
                    f"(blue many-shot >100: {len(many)} bins, orange medium: {len(cnt) - len(many) - len(few)}, "
                    f"red few-shot <20: {len(few)})", fontsize=9)
    for i, s in enumerate(['val', 'test'], start=1):
        part = df[df['split'] == s]['age']
        ax[i].hist(part, bins=bins, color='#55A868', edgecolor='white', linewidth=0.3)
        ax[i].set_title(f"FOMO300K-DIR {s}: {len(part)} scans (one per subject, ≤ 30 per year)", fontsize=9)
    for a in ax:
        a.set_ylabel('# scans')
        a.grid(axis='y', alpha=0.3)
    ax[2].set_xlabel('Age (years)')
    ax[2].set_xlim(0, bins[-1])
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_csv', default='FOMO300K_fold.csv')
    parser.add_argument('--out_csv', default='data/fomo300k.csv')
    parser.add_argument('--divisor', type=int, default=5, help='val/test size per bin = min(n // divisor, max_size)')
    parser.add_argument('--max_size', type=int, default=30)
    parser.add_argument('--seed', type=int, default=666)
    args = parser.parse_args()

    raw = pd.read_csv(args.in_csv)
    df = make_balanced_testset(raw, args.divisor, args.max_size, args.seed)

    # 'path' (relative to --data_dir of train.py) points to the preprocessed float16 volume
    # written by data/preprocess_fomo300k.py; 'image_path' keeps the original NIfTI.
    stem = df['image_path'].map(lambda p: os.path.basename(p).replace('.nii.gz', '').replace('.nii', ''))
    assert stem.is_unique
    df['path'] = 'npy/' + stem + '.npy'

    cols = ['age', 'path', 'split', 'subject_id', 'age_raw', 'image_path', 'dataset', 'participant_id',
            'session_id', 'run', 'sex', 'handedness', 'group', 'fold']
    df = df[cols]
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    out_png = os.path.splitext(args.out_csv)[0] + '_label_distribution.png'
    plot_label_distribution(df, out_png)

    cnt = df[df['split'] == 'train']['age'].value_counts()
    print(f"Saved {args.out_csv} and {out_png}")
    for s in ['train', 'val', 'test', 'unused']:
        part = df[df['split'] == s]
        print(f"{s:6s}: {len(part):6d} scans, {part['subject_id'].nunique():6d} subjects, "
              f"{part['dataset'].nunique():3d} datasets, age {part['age'].min()}-{part['age'].max()}")
    print(f"train bins: many-shot (>100) {(cnt > 100).sum()}, medium {((cnt >= 20) & (cnt <= 100)).sum()}, "
          f"few-shot (<20) {(cnt < 20).sum()}")


if __name__ == '__main__':
    main()
