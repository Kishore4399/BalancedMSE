"""FBMC backbone + Balanced MSE head: evaluate the combination without any training (FOMO300K-DIR, 3D ResNet-18;
port of ../agedb-dir/eval_head_swap.py: --data_dir = the .npy cache, the split comes from --csv_path or the
data_split.csv of the pretraining run).

For every pretrained run, the FBMC checkpoint (BN / backbone adapted, pretrained head) and the Balanced MSE checkpoint
(pretrained backbone, retrained head; train.py --retrain fc) are combined: every weight and BN statistic comes from
the FBMC checkpoint, except the regression head (module.linear.*), which comes from the Balanced MSE checkpoint.
Both checkpoints must come from the same pretrained run: they are paired by that run's folder, i.e. the folder that
contains the FBMC (or Balanced MSE) run folder.

Four models are evaluated per pretrained run, with the same code and on the same images:
    pretrained        <pretrained run>/ckpt.best.pth.tar (if it exists)
    FBMC              the FBMC checkpoint
    BalancedMSE       the Balanced MSE checkpoint
    FBMC+BalancedMSE  FBMC backbone + Balanced MSE head
and the shot MAE / bMAE (as assert.ipynb: groups by training images per age, Many > 100, Medium 20-100, Few < 20;
MAE pooled over the images of a group, bMAE = mean over the ages of a group of the per-age MAE) are printed per run
and as mean +- std over the runs (ddof = 1), and saved as CSV. Predictions are saved per run and model as
<out>/<pretrained run>/<model>_<split>.csv (y_true, y_pred), so the glob cell of assert.ipynb can read them too.

    python eval_head_swap.py --data_dir $DATA_DIR \\
        --fbmc '/path/checkpoint/fomo300k_resnet18_3d_*_2026*/fomo300k_resnet18_3d_fbmc_*t0.1rel*/ckpt.best.pth.tar' \\
        --bmse '/path/checkpoint/fomo300k_resnet18_3d_*_2026*/fomo300k_resnet18_3d_*retrain_fc*bni*/ckpt.best.pth.tar'

A glob may also name run folders (ckpt.best.pth.tar is appended). Each pretrained run must match exactly one FBMC
and one Balanced MSE checkpoint (narrow the globs otherwise); runs that only one of the globs matches are skipped.
"""
import argparse
import glob
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets import FOMO300K, read_split_csv
from resnet import resnet18_3d

DATASET_CLS, DATASET_NAME = FOMO300K, 'fomo300k'
GROUPS = ('All', 'Many', 'Medium', 'Few')


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--fbmc', nargs='+', required=True, help='glob(s) of FBMC checkpoints or run folders')
    p.add_argument('--bmse', nargs='+', required=True, help='glob(s) of Balanced MSE checkpoints or run folders')
    p.add_argument('--data_dir', default='/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/FOMO300K/npy_96x96x96',
                   help='root of the preprocessed volumes (csv "path" is relative to it)')
    p.add_argument('--csv_path', default='./data/fomo300k.csv',
                   help='split CSV; the data_split.csv of the pretraining runs is used instead when they have one '
                        '(all paired runs must then have the same split)')
    p.add_argument('--dataset', default=DATASET_NAME)
    p.add_argument('--split', default='test', choices=['test', 'val'], help='split to evaluate')
    p.add_argument('--no_pretrained', action='store_true', help='do not evaluate the pretrained checkpoints')
    p.add_argument('--out', default='./head_swap_results', help='output folder')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--amp', action='store_true', help='bf16 / fp16 autocast at evaluation')
    return p.parse_args()


def expand(patterns):
    """Globs -> checkpoint paths (a matched folder gets /ckpt.best.pth.tar)."""
    out = []
    for pat in patterns:
        for m in sorted(glob.glob(pat)):
            ckpt = os.path.join(m, 'ckpt.best.pth.tar') if os.path.isdir(m) else m
            if os.path.isfile(ckpt):
                out.append(os.path.abspath(ckpt))
    return sorted(set(out))


def by_pretrained_run(ckpts, what):
    """{pretrained run folder: checkpoint}; the pretrained run is the parent of the checkpoint's run folder."""
    runs = {}
    for c in ckpts:
        runs.setdefault(os.path.dirname(os.path.dirname(c)), []).append(c)
    dup = {r: cs for r, cs in runs.items() if len(cs) > 1}
    if dup:
        lines = '\n'.join(f'  {os.path.basename(r)}: ' + ', '.join(os.path.basename(os.path.dirname(c)) for c in cs)
                          for r, cs in dup.items())
        raise SystemExit(f'Several {what} checkpoints for the same pretrained run (narrow the glob):\n{lines}')
    return {r: cs[0] for r, cs in runs.items()}


def state_dict(path):
    sd = torch.load(path, map_location='cpu')
    sd = sd.get('state_dict', sd)
    return {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}


def build_model():
    return resnet18_3d(fds=False, bucket_num=100, bucket_start=3, start_update=0, start_smooth=1,
                       kernel='gaussian', ks=5, sigma=1, momentum=0.9)   # FDS unused at evaluation


def load(model, sd, name):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if 'FDS' not in k]
    unexpected = [k for k in unexpected if 'FDS' not in k]
    if missing or unexpected:
        raise SystemExit(f'{name}: missing {missing[:5]}, unexpected {unexpected[:5]}')
    return model


@torch.no_grad()
def predict(model, loader, device, amp=False):
    model.eval()
    ys, ps = [], []
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    for inputs, targets, _ in loader:
        with torch.autocast(device.type, dtype=dtype, enabled=amp and device.type == 'cuda'):
            out = model(inputs.to(device, non_blocking=True))
        ps.append(out.view(-1).float().cpu())
        ys.append(targets.view(-1).float())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def shot_metrics(y, yhat, counts):
    """MAE pooled over the images of each shot group; bMAE = mean over the ages of the group of the per-age MAE
    (as assert.ipynb). Many > 100, Medium 20-100, Few < 20 training images per (integer) age."""
    errors = np.abs(yhat - y)

    def masks(ages):
        n = np.array([counts.get(int(a), 0) for a in ages], dtype=int)
        return {'All': np.ones(len(n), dtype=bool), 'Many': n > 100, 'Medium': (n >= 20) & (n <= 100), 'Few': n < 20}

    per_age = pd.Series(errors).groupby(y).mean()
    img_masks, age_masks = masks(y), masks(per_age.index)
    out = {}
    for g in GROUPS:
        out[f'{g}_bMAE'] = float(per_age.values[age_masks[g]].mean()) if age_masks[g].any() else np.nan
        out[f'{g}_MAE'] = float(errors[img_masks[g]].mean()) if img_masks[g].any() else np.nan
    return out


def summary(runs):
    """mean +- std over the runs per model, paper-style 'mean ± std' strings."""
    rows = []
    for model, sub in runs.groupby('Model', sort=False):
        row = {'Model': model, 'N_runs': len(sub)}
        for metric in ('bMAE', 'MAE'):
            for g in GROUPS:
                v = sub[f'{g}_{metric}'].dropna().to_numpy(dtype=float)
                row[f'{g}_{metric}_mean'] = v.mean() if v.size else np.nan
                row[f'{g}_{metric}_std'] = v.std(ddof=1) if v.size > 1 else np.nan
                row[(metric, g)] = (f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' if v.size > 1
                                    else f'{v.mean():.2f}' if v.size else 'n/a')
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fbmc = by_pretrained_run(expand(args.fbmc), 'FBMC')
    bmse = by_pretrained_run(expand(args.bmse), 'Balanced MSE')
    pairs = sorted(set(fbmc) & set(bmse))
    for r in sorted(set(fbmc) ^ set(bmse)):
        print(f'skip {os.path.basename(r)}: only the {"FBMC" if r in fbmc else "Balanced MSE"} glob matches it')
    if not pairs:
        raise SystemExit('No pretrained run has both an FBMC and a Balanced MSE checkpoint.')
    print(f'{len(pairs)} pretrained runs paired')

    splits = {run: read_split_csv(args.csv_path, os.path.join(run, 'ckpt.best.pth.tar')) for run in pairs}
    df = splits[pairs[0]]
    for run in pairs[1:]:   # one evaluation set and one shot definition for all runs
        other = splits[run]
        if not (len(other) == len(df) and (other['split'].values == df['split'].values).all()):
            raise SystemExit(f'{os.path.basename(run)} has another data split than {os.path.basename(pairs[0])}: '
                             f'evaluate runs with the same split together')
    counts = Counter(df.loc[df['split'] == 'train', 'age'].astype(int))
    data = DATASET_CLS(data_dir=args.data_dir, df=df[df['split'] == args.split], split=args.split)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    print(f'{args.split}: {len(data)} volumes')

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for run in pairs:
        name = os.path.basename(run)
        sd_f, sd_b = state_dict(fbmc[run]), state_dict(bmse[run])
        heads = [k for k in sd_b if k.startswith('linear.')]
        assert heads, f'no linear.* weights in {bmse[run]}'
        combo = {**sd_f, **{k: sd_b[k] for k in heads}}   # FBMC backbone + BN stats, Balanced MSE head
        models = []
        pre = os.path.join(run, 'ckpt.best.pth.tar')
        if not args.no_pretrained and os.path.isfile(pre):
            models.append(('pretrained', state_dict(pre), pre))
        models += [('FBMC', sd_f, fbmc[run]), ('BalancedMSE', sd_b, bmse[run]),
                   ('FBMC+BalancedMSE', combo, f'{fbmc[run]} + head of {bmse[run]}')]
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        for model_name, sd, src in models:
            model = load(build_model(), sd, f'{model_name} ({src})').to(device)
            y, yhat = predict(model, loader, device, args.amp)
            pd.DataFrame({'y_true': y, 'y_pred': yhat}).to_csv(
                os.path.join(args.out, name, f'{model_name}_{args.split}.csv'), index=False)
            m = shot_metrics(y, yhat, counts)
            rows.append({'Run': name, 'Model': model_name, **m, 'Source': src})
            print(f'{name} | {model_name:17s} | bMAE {m["All_bMAE"]:.3f} (Few {m["Few_bMAE"]:.3f}) | '
                  f'MAE {m["All_MAE"]:.3f}')

    runs = pd.DataFrame(rows)
    table = summary(runs)
    show = table.set_index(['Model', 'N_runs'])[[(m, g) for m in ('bMAE', 'MAE') for g in GROUPS]]
    show.columns = pd.MultiIndex.from_tuples([(m, {'Medium': 'Med.'}.get(g, g)) for m, g in show.columns])
    with pd.option_context('display.width', 220, 'display.max_columns', None):
        print('=' * 120)
        print(f'{args.dataset} {args.split}: mean ± std over {len(pairs)} pretrained runs')
        print(show.to_string())
    runs.to_csv(os.path.join(args.out, f'head_swap_per_run_{args.split}.csv'), index=False)
    table.drop(columns=[c for c in table.columns if isinstance(c, tuple)]).to_csv(
        os.path.join(args.out, f'head_swap_summary_{args.split}.csv'), index=False)
    print(f'Saved to {args.out}')


if __name__ == '__main__':
    main()
