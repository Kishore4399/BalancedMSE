"""Does input uncertainty move the features of a pretrained regressor towards high-density regions? (no training)

    python diagnose_shrinkage.py --pretrained '<CKPT_ROOT>/<runs>*/ckpt.best.pth.tar' --data_dir $DATA_DIR --out diagnose

For every checkpoint, with f0 the pretrained model (eval mode), Z the features of the clean training images and
g(z) = m(z) - z, m(z) the kernel-weighted mean of Z (bandwidth h = tau * mean squared distance; g is proportional to the
gradient of the log density at z; a training image is left out of its own density):
drift.csv      per image set (train: at most --per_age images per age; test), severity and shot, for A(x) vs the same x:
               inward      yhat(A(x)) - yhat(x), signed so that > 0 is towards the mean training age
               slope       slope of yhat(A(x)) - yhat(x) on the true age (row All; < 0: shrinkage)
               dlogp       log p(f0(A(x))) - log p(f0(x)); > 0: towards higher density
               cos         cosine between the drift f0(A(x)) - f0(x) and g(f0(x))
               cos_shuffled the same with the drift of another random image (control; the claim needs cos > this)
               cos_mean    cosine between the drift and (mean of Z) - f0(x): shrinkage to the global mean, not density
test_shift.csv per age with >= 5 test images: mean test feature minus mean train feature of the age, its cosine with g at
               the train mean, and the shift of the prediction towards the mean training age (unseen data, no AugMix)
knn.csv        mean |age difference| to the 10 nearest training features, per shot (is feature distance = label distance?)
n_eff.csv      effective number of kernels of the kde per tau, per shot (choice of tau: a few = nearest neighbours only)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from augmix_ops import OP_SETS, augmix_array, to_array
from datasets import IMDBWIKI
from density_fit import bandwidth
from resnet import resnet50

SHOTS = ('All', 'Many', 'Med', 'Few')


class Images(Dataset):
    """Resized image (severity 0) or one AugMix view of it (seeded by the index; no crop / flip)."""

    def __init__(self, df, args, severity):
        self.df, self.args, self.severity = df, args, severity
        self.resize = transforms.Resize((224, 224))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        a = self.args
        img = self.resize(Image.open(os.path.join(a.data_dir, self.df['path'].iloc[i])).convert('RGB'))
        if self.severity == 0:
            return torch.from_numpy(to_array(img))
        rng = np.random.default_rng(a.seed * 1000003 + i)
        aug = augmix_array(img, a.aug_width, a.aug_depth, a.aug_alpha, self.severity, OP_SETS[a.aug_ops], rng)
        return torch.from_numpy(((aug - 0.5) / 0.5).transpose(2, 0, 1).copy())


@torch.no_grad()
def features(net, df, args, severity=0):
    loader = DataLoader(Images(df, args, severity), batch_size=args.batch_size, num_workers=args.workers)
    out = []
    for x in loader:
        x = net.maxpool(net.relu(net.bn1(net.conv1(x.float().cuda()))))
        out.append(torch.flatten(net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(x))))), 1).float())
    return torch.cat(out)


@torch.no_grad()
def kde(q, bank, h, own=None, chunk=256):
    """log p (no constant), kernel-weighted mean and effective number of kernels; own[i]: bank row to leave out."""
    logp, mean, neff = [], [], []
    sq = (bank ** 2).sum(1)
    for s in range(0, len(q), chunk):
        x = q[s:s + chunk]
        l = -((x ** 2).sum(1)[:, None] + sq[None] - 2 * x @ bank.T) / h
        if own is not None:
            l[torch.arange(len(x)), own[s:s + chunk]] = -float('inf')
        logp.append(torch.logsumexp(l, 1))
        w = torch.softmax(l, 1)
        mean.append(w @ bank)
        neff.append(torch.exp(torch.special.entr(w).sum(1)))
    return torch.cat(logp), torch.cat(mean), torch.cat(neff)


def shot_masks(ages, counts):
    n = np.array([counts.get(int(a), 0) for a in ages])
    return {'All': np.ones(len(n), bool), 'Many': n > 100, 'Med': (n >= 20) & (n <= 100), 'Few': n < 20}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--pretrained', nargs='+', required=True, help='glob(s) of pretrained checkpoints')
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--dataset', default='imdb_wiki')
    ap.add_argument('--out', default='diagnose')
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--taus', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument('--severities', type=int, nargs='+', default=[1, 3, 5])
    ap.add_argument('--per_age', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--aug_ops', default='augmix', choices=sorted(OP_SETS))
    ap.add_argument('--aug_width', type=int, default=1)
    ap.add_argument('--aug_depth', type=int, default=3)
    ap.add_argument('--aug_alpha', type=float, default=2.)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    ckpts = sorted({c for g in args.pretrained for c in glob.glob(g)})
    if not ckpts:
        raise SystemExit('no checkpoint matches --pretrained')
    df = pd.read_csv(os.path.join(args.data_dir, f'{args.dataset}.csv'))
    tr, te = (df[df['split'] == s].reset_index(drop=True) for s in ('train', 'test'))
    counts = tr['age'].astype(int).value_counts().to_dict()
    y_tr, y_te, mean_age = tr['age'].values.astype(float), te['age'].values.astype(float), tr['age'].mean()
    sub = np.sort(tr.sample(frac=1, random_state=args.seed).groupby('age').head(args.per_age).index.values)
    out = {k: [] for k in ('drift', 'test_shift', 'knn', 'n_eff')}
    cos = nn.functional.cosine_similarity
    for ckpt in ckpts:
        run = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
        print(f'===> {run}', flush=True)
        net = resnet50(fds=False, bucket_num=100, bucket_start=0, start_update=0, start_smooth=1, kernel='gaussian',
                       ks=5, sigma=1, momentum=0.9)
        sd = {k.replace('module.', '', 1): v for k, v in torch.load(ckpt, map_location='cpu')['state_dict'].items()}
        missing = [k for k in net.load_state_dict(sd, strict=False)[0] if 'FDS' not in k]
        assert not missing, missing[:5]
        net = net.cuda().eval()
        bank = features(net, tr, args)
        center = bank.mean(0)
        head = lambda z: (net.linear(z + center)).detach().view(-1).cpu().numpy()   # features are centred below
        bank = bank - center
        h = bandwidth(bank.cpu().numpy(), args.tau)
        sets = {'train': (tr.loc[sub], y_tr[sub], bank[sub], torch.as_tensor(sub).cuda()),
                'test': (te, y_te, features(net, te, args) - center, None)}
        for name, (d, y, z, own) in sets.items():
            masks = shot_masks(y, counts)
            logp, m, _ = kde(z, bank, h, own)
            for sev in args.severities:
                za = features(net, d, args, sev) - center
                delta, dy = za - z, head(za) - head(z)
                perm = torch.randperm(len(z), generator=torch.Generator().manual_seed(args.seed)).cuda()
                v = {'inward': dy * np.sign(mean_age - y),
                     'dlogp': (kde(za, bank, h, own)[0] - logp).cpu().numpy(),
                     'cos': cos(delta, m - z).cpu().numpy(), 'cos_shuffled': cos(delta[perm], m - z).cpu().numpy(),
                     'cos_mean': cos(delta, -z).cpu().numpy()}
                for s in SHOTS:
                    if masks[s].any():
                        out['drift'].append({'run': run, 'set': name, 'severity': sev, 'shot': s, 'n': masks[s].sum(),
                                             **{k: a[masks[s]].mean() for k, a in v.items()},
                                             'slope': np.polyfit(y, dy, 1)[0] if s == 'All' else np.nan})
            near = torch.cat([torch.cdist(z[s:s + 256], bank).topk(11, largest=False).indices
                              for s in range(0, len(z), 256)]).cpu().numpy()
            near = near[:, 1:] if own is not None else near[:, :10]      # a training image is its own neighbour
            gap = np.abs(y_tr[near] - y[:, None]).mean(1)
            for s in SHOTS:
                if masks[s].any():
                    out['knn'].append({'run': run, 'set': name, 'shot': s, 'mean |age diff|': gap[masks[s]].mean()})
            for t in args.taus:
                n = kde(z, bank, h / args.tau * t, own)[2].cpu().numpy()
                for s in SHOTS:
                    if masks[s].any():
                        out['n_eff'].append({'run': run, 'set': name, 'tau': t, 'shot': s,
                                             'median n_eff': np.median(n[masks[s]])})
        z = sets['test'][2]
        ages = [a for a in np.unique(y_te) if (y_te == a).sum() >= 5 and (y_tr == a).any()]
        a_tr = torch.stack([bank[torch.as_tensor(y_tr == a).cuda()].mean(0) for a in ages])
        a_te = torch.stack([z[torch.as_tensor(y_te == a).cuda()].mean(0) for a in ages])
        _, m, _ = kde(a_tr, bank, h)
        c = cos(a_te - a_tr, m - a_tr).cpu().numpy()
        dy = (head(a_te) - head(a_tr)) * np.sign(mean_age - np.array(ages))
        for i, a in enumerate(ages):
            out['test_shift'].append({'run': run, 'age': a, 'n_train': counts[int(a)],
                                      'shot': [s for s in SHOTS[1:] if shot_masks([a], counts)[s][0]][0],
                                      'cos': c[i], 'inward prediction shift': dy[i]})
    os.makedirs(args.out, exist_ok=True)
    keys = {'drift': ['set', 'severity', 'shot'], 'test_shift': ['shot'], 'knn': ['set', 'shot'],
            'n_eff': ['set', 'tau', 'shot']}
    for k, rows in out.items():
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(args.out, f'{k}.csv'), index=False)
        t['pretrain'] = t['run'].str.replace(r'_20\d\d.*$', '', regex=True)
        print(f'\n{k} (mean over the runs)')
        print(t.drop(columns=['run'] + [c for c in ('age', 'n', 'n_train') if c in t])
              .groupby(['pretrain'] + keys[k], sort=False).mean().to_string(float_format='%.4f'))


if __name__ == '__main__':
    main()
