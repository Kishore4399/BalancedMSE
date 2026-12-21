########################################################################################
# FOMO300K-DIR datasets (3D T1w MRI, brain age) for the BalancedMSE / FBMC scripts.
# FOMO300K is the dataset of ../../RankSim fomo300k-dir/datasets.py (same preprocessing cache, same light source
# augmentation), without the pytorch_lightning data modules, plus get_bucket_info (Balanced MSE BNI), a seedable
# source augmentation and the AugMix variants used by train.py / train_augmix_2stage.py / train_fbmc_center.py.
########################################################################################
import os
import logging
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import convolve1d
from torch.utils import data

from utils import get_lds_kernel_window
from augmix3d_ops import AugMix3D

print = logging.info

# source augmentation of the pretraining (RankSim fomo300k-dir/datasets.py): (shift voxels, intensity scale,
# intensity offset, Gaussian noise); val / test / eval / anything else: none
AUGMENT = {'train': (8, 0.10, 0.10, 0.), 'calib': (10, 0.15, 0.15, 0.05)}


def torch_rng():
    """numpy Generator seeded from torch, which DataLoader seeds differently in every worker and epoch."""
    return np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))


def source_augment(vol, split, rng):
    """Light source augmentation of the pretraining: left-right flip (p 0.5), random shift (zero pad + crop),
    foreground intensity scale / offset (+ Gaussian noise for calib). Background stays 0."""
    if split not in AUGMENT:
        return vol
    shift, scale, offset, noise = AUGMENT[split]
    if rng.random() < 0.5:
        vol = vol[::-1]
    if shift > 0:
        padded = np.pad(vol, shift, mode='constant')
        o = rng.integers(0, 2 * shift + 1, size=3)
        vol = padded[o[0]:o[0] + vol.shape[0], o[1]:o[1] + vol.shape[1], o[2]:o[2] + vol.shape[2]]
    fg = vol != 0
    a, b = rng.uniform(1 - scale, 1 + scale), rng.uniform(-offset, offset)
    vol = np.where(fg, vol * a + b, 0.).astype(np.float32)
    if noise > 0:
        vol = vol + fg * rng.normal(0., noise, size=vol.shape).astype(np.float32)
    return np.ascontiguousarray(vol, dtype=np.float32)


def read_split_csv(csv_path, pretrained=''):
    """The split CSV. A pretraining run with --calib_frac saved its own split (with split 'calib') as
    data_split.csv in its run folder: when --pretrained lies inside such a run (the run folder itself or up to two
    levels below it, e.g. an FBMC run inside the pretraining run), that file is used, else csv_path."""
    if pretrained:
        d = os.path.dirname(os.path.abspath(pretrained))
        for _ in range(3):
            path = os.path.join(d, 'data_split.csv')
            if os.path.isfile(path):
                print(f"Split file: {path} (data_split.csv of the pretraining run)")
                return pd.read_csv(path)
            d = os.path.dirname(d)
    print(f"Split file: {csv_path}")
    return pd.read_csv(csv_path)


class FOMO300K(data.Dataset):
    """3D T1w MRI volumes preprocessed by data/preprocess_fomo300k.py (float16 .npy, RAS, z-scored, background 0).
    Returns (volume [1, D, H, W] float32, label [1], weight [1]). Source augmentation for split 'train' / 'calib'
    (see AUGMENT), none for any other split (val / test / eval). `img_size` is unused (fixed by the cache)."""

    def __init__(self, df, data_dir, img_size=None, split='train', reweight='none',
                 lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        self.df = df
        self.data_dir = data_dir
        self.img_size = img_size
        self.split = split
        self.paths = [os.path.join(data_dir, p) for p in df['path'].values]
        self.labels = df['age'].values.astype('float32')
        self.weights = self._prepare_weights(reweight=reweight, lds=lds, lds_kernel=lds_kernel, lds_ks=lds_ks,
                                             lds_sigma=lds_sigma)

    def __len__(self):
        return len(self.df)

    def load(self, index):
        return np.array(np.load(self.paths[index], mmap_mode='r'), dtype=np.float32)   # (D, H, W), axis 0 = L-R

    def label_weight(self, index):
        label = np.asarray([self.labels[index]]).astype('float32')
        weight = np.asarray([self.weights[index]]).astype('float32') if self.weights is not None \
            else np.asarray([np.float32(1.)])
        return label, weight

    @staticmethod
    def to_tensor(vol):
        return torch.from_numpy(np.ascontiguousarray(vol[None], dtype=np.float32))   # (1, D, H, W)

    def __getitem__(self, index):
        index = index % len(self.df)
        vol = source_augment(self.load(index), self.split, torch_rng())
        return (self.to_tensor(vol), *self.label_weight(index))

    def _prepare_weights(self, reweight, max_target=121, lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        assert reweight in {'none', 'inverse', 'sqrt_inv'}
        assert reweight != 'none' if lds else True, \
            "Set reweight to \'sqrt_inv\' (default) or \'inverse\' when using LDS"

        value_dict = {x: 0 for x in range(max_target)}
        labels = self.df['age'].values
        for label in labels:
            value_dict[min(max_target - 1, int(label))] += 1
        if reweight == 'sqrt_inv':
            value_dict = {k: np.sqrt(v) for k, v in value_dict.items()}
        elif reweight == 'inverse':
            value_dict = {k: np.clip(v, 5, 1000) for k, v in value_dict.items()}  # clip weights for inverse re-weight
        num_per_label = [value_dict[min(max_target - 1, int(label))] for label in labels]
        if not len(num_per_label) or reweight == 'none':
            return None
        print(f"Using re-weighting: [{reweight.upper()}]")

        if lds:
            lds_kernel_window = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
            print(f'Using LDS: [{lds_kernel.upper()}] ({lds_ks}/{lds_sigma})')
            smoothed_value = convolve1d(
                np.asarray([v for _, v in value_dict.items()]), weights=lds_kernel_window, mode='constant')
            num_per_label = [smoothed_value[min(max_target - 1, int(label))] for label in labels]

        weights = [np.float32(1 / x) for x in num_per_label]
        scaling = len(weights) / np.sum(weights)
        weights = [scaling * x for x in weights]
        return weights

    def get_bucket_info(self, max_target=121, lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        """Label histogram (integer ages) of this dataset as bucket centres / normalised weights (Balanced MSE BNI)."""
        value_dict = {x: 0 for x in range(max_target)}
        labels = self.df['age'].values
        for label in labels:
            if int(label) < max_target:
                value_dict[int(label)] += 1
        bucket_centers = np.asarray([k for k, _ in value_dict.items()])
        bucket_weights = np.asarray([v for _, v in value_dict.items()])
        if lds:
            lds_kernel_window = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
            print(f'Using LDS: [{lds_kernel.upper()}] ({lds_ks}/{lds_sigma})')
            bucket_weights = convolve1d(bucket_weights, weights=lds_kernel_window, mode='constant')

        bucket_centers = np.asarray([bucket_centers[k] for k, v in enumerate(bucket_weights) if v > 0])
        bucket_weights = np.asarray([bucket_weights[k] for k, v in enumerate(bucket_weights) if v > 0])
        bucket_weights = bucket_weights / bucket_weights.sum()
        return bucket_centers, bucket_weights


class FOMO300KAugMix(FOMO300K):
    """Volume -> (x, A(x), label, weight): x with the source augmentation of `split` (as FOMO300K), A(x) the 3D
    AugMix of the same x (augmix: an AugMix3D, see augmix3d_ops.py); augmix=None: A(x) = x."""

    def __init__(self, *a, augmix=None, **kw):
        super().__init__(*a, **kw)
        self.augmix = augmix

    def __getitem__(self, index):
        index = index % len(self.df)
        rng = torch_rng()
        x = source_augment(self.load(index), self.split, rng)
        aug = self.augmix(x, rng) if self.augmix is not None else x
        return (self.to_tensor(x), self.to_tensor(aug), *self.label_weight(index))


class FOMO300KAugMixTrain(FOMO300KAugMix):
    """As FOMO300KAugMix but returns (A(x), label, weight) like FOMO300K (head retraining on AugMix-ed inputs)."""

    def __getitem__(self, index):
        _, aug, label, weight = super().__getitem__(index)
        return aug, label, weight


class FOMO300KAugMixEval(FOMO300K):
    """Volume -> (A(x), label, 1) with one fixed AugMix view per volume (seeded by `seed` and the index: identical in
    every run with the same AugMix setting). train_geometry=True: x first gets the source augmentation of split
    'train' (also seeded), i.e. what the student sees during training; otherwise the clean volume."""

    def __init__(self, *a, augmix=None, seed=0, train_geometry=False, **kw):
        super().__init__(*a, **kw)
        assert augmix is not None
        self.augmix, self.seed, self.train_geometry = augmix, seed, train_geometry

    def __getitem__(self, index):
        index = index % len(self.df)
        rng = np.random.default_rng(self.seed * 1000003 + index)
        x = self.load(index)
        if self.train_geometry:
            x = source_augment(x, 'train', rng)
        return self.to_tensor(self.augmix(x, rng)), np.asarray([self.labels[index]]).astype('float32'), \
            np.asarray([np.float32(1.)])


def make_augmix(args):
    """AugMix3D from the --aug_* options."""
    return AugMix3D(width=args.aug_width, depth=args.aug_depth, alpha=args.aug_alpha, severity=args.aug_severity,
                    ops=args.aug_ops, rotate_max=args.aug_rotate)
