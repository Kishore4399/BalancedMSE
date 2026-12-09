"""AugMix retraining from a pretrained checkpoint: train.py (--retrain fc / bnfc / all) with two changes.

1. The student only sees AugMix-ed training images: every image gets the source augmentation (Resize,
   RandomCrop(padding 16), horizontal flip) -> x, and x is AugMix-ed -> A(x) (both share their geometry).
2. Loss = reg loss on A(x) (the criterion of train.py: weighted L1 with --reweight, or Balanced MSE with --bmse)
   + lambda_rel * relational loss. A frozen teacher (the pretrained model, eval mode) maps the clean x to f0(x);
   for every image i of the mini-batch and every other image j != i:
       P_ij = softmax_j(-|f0(x_i) - f0(x_j)| / (s tau))                (neighbours in the teacher's clean space)
       Q_ij = softmax_j(-|f(A(x_i)) - f0(x_j)| / (s tau))              (AugMix-ed student anchor -> clean teacher)
       L_rel = mean_i KL(P_i || Q_i),   s = mean teacher distance over the off-diagonal pairs of the batch.
   --rel_loss fbmc instead uses the feature-level BMC loss (BMC of Balanced MSE in feature space; the AugMix-ed
   student feature is the query, its own clean teacher feature the positive, all clean teacher features of the batch
   the candidates, j = 1..N including i):
       L_FBMC = -1/N sum_i log [ exp(-|z_i^a - z_i^c|^2 / tau) / sum_j exp(-|z_i^a - z_j^c|^2 / tau) ]
   with tau = --rel_tau, or tau = --rel_tau * mean squared teacher distance of the batch with --rel_tau_relative.
--retrain fc (two stages): stage 1 = bnfc (BN gamma / beta + head, reg loss + lambda_rel * relational loss,
--epoch epochs, best epoch by the val metric -> stage1_ckpt.best.pth.tar, {split}_stage1.csv); stage 2 = from the
stage-1 best model, only the head is retrained (continuing from the stage-1 head) on the AugMix-ed images with the
reg loss alone (--fc_epoch epochs, best epoch by the val metric -> ckpt.best.pth.tar).
Everything else (data, splits, reweighting, optimizer, lr schedule, BN running stats frozen, head
re-initialisation, model selection, metrics, checkpoints, {split}_before/after.csv) is as in train.py.
"""
import copy
import time
import argparse
import logging
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
from scipy.stats import gmean

import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tensorboard_logger import Logger

from resnet import resnet50
from loss import *
from datasets import AgeDB
from utils import *
from balanaced_mse import *
from plot_bias import plot_bias, plot_augmix_check
from fbmc_loss import FeatureBMCLoss
from augmix_ops import OP_SETS, augmix_array, crop_pad, hflip, to_array
from PIL import Image
import torchvision.transforms as transforms

import os

os.environ["KMP_WARNINGS"] = "FALSE"

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# imbalanced related
# LDS
parser.add_argument('--lds', action='store_true', default=False, help='whether to enable LDS')
parser.add_argument('--lds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='LDS kernel type')
parser.add_argument('--lds_ks', type=int, default=5, help='LDS kernel size: should be odd number')
parser.add_argument('--lds_sigma', type=float, default=1, help='LDS gaussian/laplace kernel sigma')
# FDS
parser.add_argument('--fds', action='store_true', default=False, help='whether to enable FDS')
parser.add_argument('--fds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='FDS kernel type')
parser.add_argument('--fds_ks', type=int, default=5, help='FDS kernel size: should be odd number')
parser.add_argument('--fds_sigma', type=float, default=1, help='FDS gaussian/laplace kernel sigma')
parser.add_argument('--start_update', type=int, default=0, help='which epoch to start FDS updating')
parser.add_argument('--start_smooth', type=int, default=1, help='which epoch to start using FDS to smooth features')
parser.add_argument('--bucket_num', type=int, default=100, help='maximum bucket considered for FDS')
parser.add_argument('--bucket_start', type=int, default=3, choices=[0, 3],
                    help='minimum(starting) bucket for FDS, 0 for IMDBWIKI, 3 for AgeDB')
parser.add_argument('--fds_mmt', type=float, default=0.9, help='FDS momentum')

# BMSE
parser.add_argument('--bmse', action='store_true', default=False, help='use Balanced MSE')
parser.add_argument('--imp', type=str, default='gai', choices=['gai', 'bmc', 'bni'], help='implementation options')
parser.add_argument('--gmm', type=str, default='gmm.pkl', help='path to preprocessed GMM')
parser.add_argument('--init_noise_sigma', type=float, default=1., help='initial scale of the noise')
parser.add_argument('--sigma_lr', type=float, default=1e-2, help='learning rate of the noise scale')
parser.add_argument('--balanced_metric', action='store_true', default=False, help='use balanced metric')
parser.add_argument('--fix_noise_sigma', action='store_true', default=False, help='disable joint optimization')

# re-weighting: SQRT_INV / INV
parser.add_argument('--reweight', type=str, default='none', choices=['none', 'sqrt_inv', 'inverse'],
                    help='cost-sensitive reweighting scheme')
# two-stage training: RRT
parser.add_argument('--retrain_fc', action='store_true', default=False,
                    help='whether to retrain last regression layer (regressor); same as --retrain fc')
# DFR-style retraining
parser.add_argument('--fc_epoch', type=int, default=None,
                    help='--retrain fc, stage 2: epochs of the head-only retraining (default: --epoch)')
parser.add_argument('--retrain', type=str, default='none', choices=['none', 'fc', 'bnfc', 'all'],
                    help='which params get gradients when retraining from --pretrained: fc / BN affine + fc / all '
                         '(BN running stats are frozen in all modes)')
parser.add_argument('--retrain_split', type=str, default='train', choices=['train', 'val', 'calib'],
                    help='which split of the csv to retrain on')
parser.add_argument('--balance', type=str, default='none', choices=['none', 'sampler', 'subset'],
                    help='label-balanced retraining: sampler = balanced minibatches (inverse age frequency, '
                         'with replacement); subset = DFR-style downsampling to at most --subset_per_bin per age')
parser.add_argument('--subset_per_bin', type=int, default=None, help='max samples per age for --balance subset')
parser.add_argument('--seed', type=int, default=0, help='seed for --balance subset')

# AugMix (defaults of the AugMix paper / augmix_ops)
parser.add_argument('--aug_ops', type=str, default='augmix', choices=sorted(OP_SETS), help='AugMix operation set')
parser.add_argument('--aug_width', type=int, default=1, help='AugMix: number of chains')
parser.add_argument('--aug_depth', type=int, default=3, help='AugMix: operations per chain')
parser.add_argument('--aug_alpha', type=float, default=2., help='AugMix: Dirichlet / Beta parameter')
parser.add_argument('--aug_severity', type=int, default=1, help='AugMix: operation severity')
# relational loss
parser.add_argument('--lambda_rel', type=float, default=1., help='weight of the relational loss (0: reg loss only)')
parser.add_argument('--rel_tau', type=float, default=0.1,
                    help='relational loss temperature on the distances divided by their batch mean')
parser.add_argument('--rel_loss', type=str, default='kl', choices=['kl', 'fbmc'],
                    help='kl: KL between teacher / student neighbour distributions; fbmc: feature-level BMC loss')
parser.add_argument('--rel_tau_relative', action='store_true', default=False,
                    help='fbmc: tau = rel_tau * mean squared teacher distance of the batch (kl is always relative)')
parser.add_argument('--keep_head', action='store_true', default=False,
                    help='keep the pretrained regressor instead of re-initialising it (train.py re-initialises)')

# training/optimization related
parser.add_argument('--dataset', type=str, default='agedb', choices=['imdb_wiki', 'agedb'], help='dataset name')
parser.add_argument('--data_dir', type=str, default='./data', help='data directory')
parser.add_argument('--model', type=str, default='resnet50', help='model name')
parser.add_argument('--store_root', type=str, default='checkpoint', help='root path for storing checkpoints, logs')
parser.add_argument('--store_name', type=str, default='', help='experiment store name')
parser.add_argument('--gpu', type=int, default=None)
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='optimizer type')
parser.add_argument('--loss', type=str, default='l1', choices=['mse', 'l1', 'focal_l1', 'focal_mse', 'huber'],
                    help='training loss type')
parser.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
parser.add_argument('--epoch', type=int, default=90, help='number of epochs to train')
parser.add_argument('--momentum', type=float, default=0.9, help='optimizer momentum')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer weight decay')
parser.add_argument('--schedule', type=int, nargs='*', default=[60, 80], help='lr schedule (when to drop lr by 10x)')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--print_freq', type=int, default=10, help='logging frequency')
parser.add_argument('--img_size', type=int, default=224, help='image size used in training')
parser.add_argument('--workers', type=int, default=32, help='number of workers used in data loading')
# checkpoints
parser.add_argument('--resume', type=str, default='', help='checkpoint file path to resume training')
parser.add_argument('--pretrained', type=str, default='', help='checkpoint file path to load backbone weights')
parser.add_argument('--evaluate', action='store_true', help='evaluate only flag')

parser.set_defaults(augment=True)
args, unknown = parser.parse_known_args()

args.start_epoch, args.best_loss = 0, 1e5
if args.retrain_fc and args.retrain == 'none':
    args.retrain = 'fc'
assert args.retrain == 'none' or args.pretrained, '--retrain requires --pretrained'
assert args.balance != 'subset' or args.subset_per_bin, '--balance subset requires --subset_per_bin'
assert args.retrain != 'none', 'train_augmix.py retrains a pretrained model: set --retrain and --pretrained'
assert not args.fds, 'FDS is not supported by train_augmix.py'
# experiment folder goes next to the pretrained ckpt unless --store_root is given explicitly
if args.retrain != 'none' and args.store_root == 'checkpoint':
    args.store_root = os.path.dirname(os.path.abspath(args.pretrained))

if len(args.store_name):
    args.store_name = f'_{args.store_name}'
if not args.lds and args.reweight != 'none':
    args.store_name += f'_{args.reweight}'
if args.lds:
    args.store_name += f'_lds_{args.lds_kernel[:3]}_{args.lds_ks}'
    if args.lds_kernel in ['gaussian', 'laplace']:
        args.store_name += f'_{args.lds_sigma}'
if args.fds:
    args.store_name += f'_fds_{args.fds_kernel[:3]}_{args.fds_ks}'
    if args.fds_kernel in ['gaussian', 'laplace']:
        args.store_name += f'_{args.fds_sigma}'
    args.store_name += f'_{args.start_update}_{args.start_smooth}_{args.fds_mmt}'
if args.retrain != 'none':
    args.store_name += f'_retrain_{args.retrain}_{args.retrain_split}_bal-{args.balance}'
    if args.balance == 'subset':
        args.store_name += f'{args.subset_per_bin}_seed{args.seed}'
if args.fc_epoch is None:
    args.fc_epoch = args.epoch
if args.retrain == 'fc':
    args.store_name += f'_bnfc{args.epoch}-fc{args.fc_epoch}'
args.stage = 1   # --retrain fc: 1 = BN + head (reg + relational loss), 2 = head only (reg loss)
if args.bmse:
    args.store_name += f'_{args.imp}_{args.init_noise_sigma}_{args.sigma_lr}'
    if args.imp == 'gai':
        args.store_name += f'_{args.gmm[:-4]}'
if args.balanced_metric:
    args.store_name += f'_balanced_metric'
args.store_name += (f'_augmix-{args.aug_ops}-w{args.aug_width}-d{args.aug_depth}-a{args.aug_alpha}-s{args.aug_severity}'
                    f'_{args.rel_loss}{args.lambda_rel}-t{args.rel_tau}' + ('rel' if args.rel_tau_relative else '') + ('_keephead' if args.keep_head else ''))
args.store_name = f"{args.dataset}_{args.model}{args.store_name}_{args.optimizer}_{args.loss}_{args.lr}_{args.batch_size}"

prepare_folders(args)

logging.root.handlers = []
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(args.store_root, args.store_name, 'training.log')),
        logging.StreamHandler()
    ])
print = logging.info
print(f"Args: {args}")
print(f"Store name: {args.store_name}")

tb_logger = Logger(logdir=os.path.join(args.store_root, args.store_name), flush_secs=2)


class AgeDBAugMix(AgeDB):
    """Train image -> (x, A(x), label, weight): x with the source augmentation (as AgeDB split='train'), A(x) the
    AugMix of the same x; both normalised as AgeDB ([.5] * 3)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.resize = transforms.Resize((self.img_size, self.img_size))
        self.ops = OP_SETS[args.aug_ops]

    def __getitem__(self, index):
        index = index % len(self.df)
        row = self.df.iloc[index]
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))   # differs per worker and epoch
        img = self.resize(Image.open(os.path.join(self.data_dir, row['path'])).convert('RGB'))
        img = crop_pad(img, 0, rng)          # RandomCrop(img_size, padding=16)
        if rng.random() < 0.5:               # RandomHorizontalFlip
            img = hflip(img, 0, rng)
        aug = augmix_array(img, args.aug_width, args.aug_depth, args.aug_alpha, args.aug_severity, self.ops, rng)
        aug = ((aug - 0.5) / 0.5).transpose(2, 0, 1).copy()
        label = np.asarray([row['age']]).astype('float32')
        weight = np.asarray([self.weights[index]]).astype('float32') if self.weights is not None \
            else np.asarray([np.float32(1.)])
        return torch.from_numpy(to_array(img)), torch.from_numpy(aug), label, weight


class AgeDBAugMixEval(AgeDB):
    """Image -> (A(x), label, weight) with one fixed AugMix view per image (seeded by --seed and the index, identical
    in every run with the same AugMix setting). train_geometry=True: x first gets the training geometry
    (RandomCrop(padding 16) + horizontal flip, also seeded), i.e. what the student sees during training."""

    def __init__(self, *a, train_geometry=False, **kw):
        super().__init__(*a, **kw)
        self.resize = transforms.Resize((self.img_size, self.img_size))
        self.ops = OP_SETS[args.aug_ops]
        self.train_geometry = train_geometry

    def __getitem__(self, index):
        index = index % len(self.df)
        row = self.df.iloc[index]
        rng = np.random.default_rng(args.seed * 1000003 + index)
        img = self.resize(Image.open(os.path.join(self.data_dir, row['path'])).convert('RGB'))
        if self.train_geometry:
            img = crop_pad(img, 0, rng)
            if rng.random() < 0.5:
                img = hflip(img, 0, rng)
        aug = augmix_array(img, args.aug_width, args.aug_depth, args.aug_alpha, args.aug_severity, self.ops, rng)
        aug = ((aug - 0.5) / 0.5).transpose(2, 0, 1).copy()
        label = np.asarray([row['age']]).astype('float32')
        return torch.from_numpy(aug), label, np.asarray([np.float32(1.)])


def augmix_setting():
    return (f"AugMix setting: ops={args.aug_ops} ({', '.join(op.__name__ for op in OP_SETS[args.aug_ops])}), "
            f"width={args.aug_width}, depth={args.aug_depth}, alpha={args.aug_alpha}, severity={args.aug_severity}")


@torch.no_grad()
def predict(net, loader):
    preds, labels = [], []
    for inputs, targets, _ in loader:
        preds.append(net(inputs.cuda(non_blocking=True))[0].float().cpu().numpy().reshape(-1))
        labels.append(np.asarray(targets).reshape(-1))
    return pd.DataFrame({'y_true': np.concatenate(labels), 'y_pred': np.concatenate(preds)})


def augmix_check(net, df_retrain, val_loader, train_labels):
    """Before training: predictions of the pretrained model (net = teacher) on the clean val images and on as many
    AugMix-ed training images (uniform random subset of the retrain split, seeded by --seed; training geometry + one
    fixed AugMix view each). Saves
    augmix_check_val_clean.csv, augmix_check_train_augmix.csv, augmix_check_train_clean.csv (the same training
    images without augmentation) and augmix_check.png (y_pred vs y scatter)."""
    n_val = len(val_loader.dataset)
    df_sub = df_retrain.sample(n=min(n_val, len(df_retrain)), random_state=args.seed)   # uniform, same size as val
    aug_loader = DataLoader(AgeDBAugMixEval(data_dir=args.data_dir, df=df_sub, img_size=args.img_size,
                                            split='val', train_geometry=True),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    run_dir = os.path.join(args.store_root, args.store_name)
    clean_train_loader = DataLoader(AgeDB(data_dir=args.data_dir, df=df_sub, img_size=args.img_size, split='val'),
                                    batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                    pin_memory=True)   # the same training images, clean (eval transform)
    clean, aug, clean_train = predict(net, val_loader), predict(net, aug_loader), predict(net, clean_train_loader)
    clean.to_csv(os.path.join(run_dir, 'augmix_check_val_clean.csv'), index=False)
    aug.to_csv(os.path.join(run_dir, 'augmix_check_train_augmix.csv'), index=False)
    clean_train.to_csv(os.path.join(run_dir, 'augmix_check_train_clean.csv'), index=False)
    path = plot_augmix_check(clean, aug, train_labels, os.path.join(run_dir, 'augmix_check.png'), augmix_setting(),
                             aug_name=f'AugMix {args.retrain_split}', clean_train=clean_train,
                             clean_train_name=f'clean {args.retrain_split}')
    print(f'===> Saved {path}')


class WithFeatures(nn.Module):
    """ResNet forward that also returns the penultimate feature (resnet.py only returns it with FDS in training)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.avgpool(n.layer4(n.layer3(n.layer2(n.layer1(x)))))
        feat = x.view(x.size(0), -1)
        return n.linear(feat), feat


def relational_loss(f_aug, f0, tau):
    """mean_i KL(P_i || Q_i) over j != i, P from the teacher's clean features, Q from the AugMix-ed student anchors."""
    n = f0.size(0)
    if n < 3:   # (last mini-batch, drop_last=False as train.py) too few images for a neighbour distribution
        return f_aug.sum() * 0
    off = ~torch.eye(n, dtype=torch.bool, device=f0.device)
    with torch.no_grad():
        d0 = torch.cdist(f0, f0)
        scale = d0[off].mean() * tau
        logp = (-d0 / scale)[off].view(n, n - 1).log_softmax(1)
    logq = (-torch.cdist(f_aug, f0) / scale)[off].view(n, n - 1).log_softmax(1)
    return (logp.exp() * (logp - logq)).sum(1).mean()


def main():
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    print(f'=====> {augmix_setting()}')
    print(f'=====> rel_loss={args.rel_loss}, lambda_rel={args.lambda_rel}, rel_tau={args.rel_tau}'
          + (' (relative)' if args.rel_tau_relative and args.rel_loss == 'fbmc' else ''))
    # Data
    print('=====> Preparing data...')
    print(f"File (.csv): {args.dataset}.csv")
    df = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.csv"))
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    train_labels = df_train['age']  # many/medium/few-shot groups are always defined by the original train split
    df_calib = df[df['split'] == 'calib']
    df_retrain = df[df['split'] == args.retrain_split]
    assert len(df_retrain), f"split '{args.retrain_split}' not found in {args.dataset}.csv"
    if args.balance == 'subset':  # DFR-style: downsample each age to at most subset_per_bin samples
        df_retrain = df_retrain.sample(frac=1, random_state=args.seed)
        df_retrain = df_retrain[df_retrain.groupby(df_retrain['age'].astype(int)).cumcount() < args.subset_per_bin]
    print(f"Retrain split: {args.retrain_split} ({len(df_retrain)} samples), balance: {args.balance}")

    # split='train' only selects the (unchanged) training augmentation
    train_dataset = AgeDBAugMix(data_dir=args.data_dir, df=df_retrain, img_size=args.img_size, split='train',
                             reweight=args.reweight, lds=args.lds, lds_kernel=args.lds_kernel, lds_ks=args.lds_ks,
                             lds_sigma=args.lds_sigma)
    val_dataset = AgeDB(data_dir=args.data_dir, df=df_val, img_size=args.img_size, split='val')
    test_dataset = AgeDB(data_dir=args.data_dir, df=df_test, img_size=args.img_size, split='test')

    sampler = None
    if args.balance == 'sampler':  # balanced minibatches: each age equally likely
        ages = df_retrain['age'].astype(int).values
        counts = pd.Series(ages).value_counts()
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(1. / counts[ages].values, dtype=torch.double), num_samples=len(ages), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True, drop_last=False)
    dump_loaders = {'val': val_loader, 'test': test_loader}  # for {split}_before.csv / {split}_after.csv
    if len(df_calib):
        dump_loaders['calib'] = DataLoader(
            AgeDB(data_dir=args.data_dir, df=df_calib, img_size=args.img_size, split='calib'),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")
    print(f"Test data size: {len(test_dataset)}")

    # Model
    print('=====> Building model...')
    model = resnet50(fds=args.fds, bucket_num=args.bucket_num, bucket_start=args.bucket_start,
                     start_update=args.start_update, start_smooth=args.start_smooth,
                     kernel=args.fds_kernel, ks=args.fds_ks, sigma=args.fds_sigma, momentum=args.fds_mmt)
    model = torch.nn.DataParallel(model).cuda()

    # evaluate only
    if args.evaluate:
        assert args.resume, 'Specify a trained model using [args.resume]'
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        print(f"===> Checkpoint '{args.resume}' loaded (epoch [{checkpoint['epoch']}]), testing...")
        validate(test_loader, model, train_labels=train_labels, prefix='Test')
        return

    if args.retrain in ('fc', 'bnfc'):
        print(f'===> Retrain [{args.retrain}] only!' + (' Stage 1: BN + head, stage 2: head only.'
                                                        if args.retrain == 'fc' else ''))
        for name, param in model.module.named_parameters():
            param.requires_grad = name.startswith('linear.')
        if args.retrain in ('fc', 'bnfc'):   # fc: stage 1 trains BN + head as bnfc
            for m in model.module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    for param in m.parameters():
                        param.requires_grad = True

    # Loss and optimizer (only parameters with requires_grad; identical to before when nothing is frozen)
    parameters = [p for p in model.parameters() if p.requires_grad]
    print(f'===> Optimize {len(parameters)} parameter tensors '
          f'({sum(p.numel() for p in parameters)} / {sum(p.numel() for p in model.parameters())} params)')
    optimizer = torch.optim.Adam(parameters, lr=args.lr) if args.optimizer == 'adam' else \
        torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    if args.pretrained:
        checkpoint = torch.load(args.pretrained, map_location="cpu")
        missing, _ = model.load_state_dict(checkpoint['state_dict'], strict=False)
        missing = [k for k in missing if 'FDS' not in k]
        assert not missing, f'Pretrained ckpt is missing weights: {missing[:5]} ...'
        print(f'===> Pre-trained model loaded: {args.pretrained}')
        if args.retrain != 'none':
            for split, loader in dump_loaders.items():
                dump_predictions(loader, model, f'{split}_before.csv')
        # frozen teacher f0: the pretrained model (eval mode, BN running stats, pretrained head)
        teacher = nn.DataParallel(WithFeatures(copy.deepcopy(model.module))).cuda().eval()
        for p in teacher.parameters():
            p.requires_grad = False
        # as train.py: the regressor is not taken from the pretrained ckpt but re-initialized (unless --keep_head)
        if not args.keep_head:
            model.module.linear.reset_parameters()
        try:   # pretrained model on clean vs AugMix-ed val images, before training
            augmix_check(teacher, df_retrain, val_loader, train_labels)
        except Exception as e:
            print(f"===> augmix check failed: {e}")

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"===> Loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume) if args.gpu is None else \
                torch.load(args.resume, map_location=torch.device(f'cuda:{str(args.gpu)}'))
            args.start_epoch = checkpoint['epoch']
            args.best_loss = checkpoint['best_loss']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"===> Loaded checkpoint '{args.resume}' (Epoch [{checkpoint['epoch']}])")
        else:
            print(f"===> No checkpoint found at '{args.resume}'")

    cudnn.benchmark = True

    if args.bmse:
        if args.imp == 'gai':
            criterion = GAILoss(args.init_noise_sigma, args.gmm)
        elif args.imp == 'bmc':
            criterion = BMCLoss(args.init_noise_sigma)
        elif args.imp == 'bni':
            bucket_centers, bucket_weights = train_dataset.get_bucket_info(
                max_target=200, lds=args.lds, lds_kernel=args.lds_kernel, lds_ks=args.lds_ks, lds_sigma=args.lds_sigma)
            criterion = BNILoss(args.init_noise_sigma, bucket_centers, bucket_weights)
        else:
            raise NotImplementedError
        if not args.fix_noise_sigma:
            optimizer.add_param_group({'params': criterion.noise_sigma, 'lr': args.sigma_lr, 'name': 'noise_sigma'})
    else:
        criterion = globals()[f"weighted_{args.loss}_loss"]

    def run_stage(optimizer, n_epochs, start_epoch=0, prefix='', log_offset=0):
        for epoch in range(start_epoch, n_epochs):
            adjust_learning_rate(optimizer, epoch, args)
            train_loss = train(train_loader, model, teacher, optimizer, epoch, criterion)
            val_loss_mse, val_loss_l1, val_loss_gmean, mean_MSE, mean_L1 = validate(val_loader, model,
                                                                                    train_labels=train_labels)

            loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
            if args.balanced_metric:
                loss_metric = mean_MSE if args.loss == 'mse' else mean_L1
            is_best = loss_metric < args.best_loss
            if args.retrain_split == 'val':  # val is the retrain set -> no model selection on it, keep last epoch
                is_best = True
            args.best_loss = min(loss_metric, args.best_loss)
            print(f"Best {'L1' if 'l1' in args.loss else 'MSE'} Loss: {args.best_loss:.3f}")
            save_checkpoint(args, {
                'epoch': epoch + 1,
                'model': args.model,
                'best_loss': args.best_loss,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, is_best, prefix=prefix)
            print(f"[stage {args.stage}] Epoch #{epoch}: Train loss [{train_loss:.4f}]; "
                  f"Val loss: MSE [{val_loss_mse:.4f}], L1 [{val_loss_l1:.4f}], G-Mean [{val_loss_gmean:.4f}]")

            tb_logger.log_value('train_loss', train_loss, log_offset + epoch)
            tb_logger.log_value('val_loss_mse', val_loss_mse, log_offset + epoch)
            tb_logger.log_value('val_loss_l1', val_loss_l1, log_offset + epoch)
            tb_logger.log_value('val_loss_gmean', val_loss_gmean, log_offset + epoch)

    if args.retrain != 'fc':
        run_stage(optimizer, args.epoch, start_epoch=args.start_epoch)
    else:
        # stage 1: BN + head, reg loss + relational loss
        run_stage(optimizer, args.epoch, start_epoch=args.start_epoch, prefix='stage1_')
        stage1 = torch.load(f"{args.store_root}/{args.store_name}/stage1_ckpt.best.pth.tar")
        model.load_state_dict(stage1['state_dict'])
        print("=" * 120)
        print(f"Stage 1 done: best epoch {stage1['epoch']}, best val loss {stage1['best_loss']:.4f}")
        for split, loader in dump_loaders.items():
            dump_predictions(loader, model, f'{split}_stage1.csv')
        # stage 2: head only (continuing from the stage-1 head), reg loss on the AugMix-ed images
        args.stage = 2
        args.best_loss = 1e5   # stage-2 model selection among the stage-2 epochs
        for name, param in model.module.named_parameters():
            param.requires_grad = name.startswith('linear.')
        head = [p for p in model.parameters() if p.requires_grad]
        print(f'===> Stage 2: retrain the head only ({sum(p.numel() for p in head)} params), reg loss only, '
              f'{args.fc_epoch} epochs')
        optimizer = torch.optim.Adam(head, lr=args.lr) if args.optimizer == 'adam' else \
            torch.optim.SGD(head, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
        if args.bmse and not args.fix_noise_sigma:
            optimizer.add_param_group({'params': criterion.noise_sigma, 'lr': args.sigma_lr, 'name': 'noise_sigma'})
        run_stage(optimizer, args.fc_epoch, log_offset=args.epoch)

    # test with best checkpoint
    print("=" * 120)
    print("Test best model on testset...")
    checkpoint = torch.load(f"{args.store_root}/{args.store_name}/ckpt.best.pth.tar")
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded best model, epoch {checkpoint['epoch']}, best val loss {checkpoint['best_loss']:.4f}")
    test_loss_mse, test_loss_l1, test_loss_gmean, mean_MSE, mean_L1 = validate(test_loader, model,
                                                                               train_labels=train_labels, prefix='Test')
    print(
        f"Test loss: bMSE [{mean_MSE:.4f}], bMAE [{mean_L1:.4f}], MSE [{test_loss_mse:.4f}], L1 [{test_loss_l1:.4f}], G-Mean [{test_loss_gmean:.4f}]\nDone")
    if args.retrain != 'none':
        for split, loader in dump_loaders.items():
            dump_predictions(loader, model, f'{split}_after.csv')
        try:   # feature-space age (nearest train-age centroid) before (= teacher) / after, for plot_bias.py
            train_eval_loader = DataLoader(
                AgeDB(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='val'),
                batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
            eval_loaders = {'val': val_loader, 'test': test_loader}
            dump_feature_ages(train_eval_loader, eval_loaders, teacher, 'before')
            dump_feature_ages(train_eval_loader, eval_loaders, nn.DataParallel(WithFeatures(model.module)), 'after')
        except Exception as e:
            print(f"===> feature dump failed: {e}")
        try:   # error per age before / after, val + test pooled (plot_bias.py)
            print(f"===> Saved {plot_bias(os.path.join(args.store_root, args.store_name), train_labels)}")
        except Exception as e:
            print(f"===> plot_bias failed: {e}")


@torch.no_grad()
def extract_features(net, loader):
    net.eval()
    feats, labels = [], []
    for inputs, targets, _ in loader:
        feats.append(net(inputs.cuda(non_blocking=True))[1].float())
        labels.append(targets.view(-1))
    return torch.cat(feats), torch.cat(labels).cuda()


@torch.no_grad()
def dump_feature_ages(train_loader, eval_loaders, net, stage):
    """Feature-space age of every val / test image, independent of the regression head: the age whose centroid of
    the (clean, eval-transform) train features is nearest (Euclidean). Every train age has one centroid, so the
    read-out itself is balanced; a model whose features of age y lie closest to the age-y centroid gets 0 error.
    Saves {split}_feat_{stage}.csv (y_feat, y_true)."""
    f_tr, y_tr = extract_features(net, train_loader)
    ages = torch.unique(y_tr.round())
    centroids = torch.stack([f_tr[y_tr.round() == a].mean(0) for a in ages])
    for split, loader in eval_loaders.items():
        f, y = extract_features(net, loader)
        y_feat = ages[torch.cdist(f, centroids).argmin(1)]
        path = os.path.join(args.store_root, args.store_name, f'{split}_feat_{stage}.csv')
        pd.DataFrame({'y_feat': y_feat.cpu().numpy(), 'y_true': y.cpu().numpy()}).to_csv(path, index=False)
        print(f'===> Saved feature-space ages: {path}')


def dump_predictions(loader, model, filename):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for inputs, targets, _ in loader:
            preds.append(model(inputs.cuda(non_blocking=True)).cpu().numpy().reshape(-1))
            labels.append(targets.numpy().reshape(-1))
    path = os.path.join(args.store_root, args.store_name, filename)
    pd.DataFrame({'y_pred': np.concatenate(preds), 'y_true': np.concatenate(labels)}).to_csv(path, index=False)
    print(f'===> Saved predictions: {path}')


def train(train_loader, model, teacher, optimizer, epoch, criterion):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    if args.bmse:
        losses = AverageMeter(f'Loss ({args.imp.upper()})', ':.3f')
    else:
        losses = AverageMeter(f'Loss ({args.loss.upper()})', ':.3f')
    reg_losses = AverageMeter('Reg', ':.3f')
    rel_losses = AverageMeter('Rel', ':.4f')
    fbmc = FeatureBMCLoss(args.rel_tau, args.rel_tau_relative)
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, reg_losses, rel_losses],
        prefix="Epoch: [{}]".format(epoch)
    )

    if args.bmse:
        noise_var = AverageMeter('Noise Var', ':.5f')
        l2 = AverageMeter('L2', ':.5f')
        progress = ProgressMeter(
            len(train_loader),
            [batch_time, data_time, losses, reg_losses, rel_losses, noise_var, l2],
            prefix="Epoch: [{}]".format(epoch)
        )

    model.train()
    if args.retrain != 'none':  # retraining: BN running stats stay as pretrained (BN layers in eval mode)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    student = nn.DataParallel(WithFeatures(model.module))   # shares the parameters of model
    end = time.time()
    for idx, (inputs, inputs_aug, targets, weights) in enumerate(train_loader):
        data_time.update(time.time() - end)
        inputs, inputs_aug = inputs.cuda(non_blocking=True), inputs_aug.cuda(non_blocking=True)
        targets, weights = targets.cuda(non_blocking=True), weights.cuda(non_blocking=True)
        with torch.no_grad():
            _, feat_clean = teacher(inputs)                   # f0(x), frozen teacher
        outputs, feat_aug = student(inputs_aug)               # the student only sees A(x)
        if args.bmse:
            reg_loss = criterion(outputs, targets)
        else:
            reg_loss = criterion(outputs, targets, weights)
        lambda_rel = 0. if args.stage == 2 else args.lambda_rel   # --retrain fc stage 2: reg loss only
        if lambda_rel == 0:
            rel_loss = torch.zeros((), device=outputs.device)
        elif args.rel_loss == 'fbmc':
            rel_loss = fbmc(feat_aug, feat_clean)
        else:
            rel_loss = relational_loss(feat_aug, feat_clean, args.rel_tau)
        loss = reg_loss + lambda_rel * rel_loss
        reg_losses.update(reg_loss.item(), inputs.size(0))
        rel_losses.update(rel_loss.item(), inputs.size(0))
        assert not (np.isnan(loss.item()) or loss.item() > 1e6), f"Loss explosion: {loss.item()}"

        losses.update(loss.item(), inputs.size(0))

        if args.bmse:
            noise_var.update(criterion.noise_sigma.item() ** 2)
            l2.update(F.mse_loss(outputs, targets).item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        if idx % args.print_freq == 0:
            progress.display(idx)

    return losses.avg


def validate(val_loader, model, train_labels=None, prefix='Val'):
    batch_time = AverageMeter('Time', ':6.3f')
    losses_mse = AverageMeter('Loss (MSE)', ':.3f')
    losses_l1 = AverageMeter('Loss (L1)', ':.3f')
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses_mse, losses_l1],
        prefix=f'{prefix}: '
    )

    criterion_mse = nn.MSELoss()
    criterion_l1 = nn.L1Loss()
    criterion_gmean = nn.L1Loss(reduction='none')

    model.eval()
    losses_all = []
    preds, labels = [], []
    with torch.no_grad():
        end = time.time()
        for idx, (inputs, targets, _) in enumerate(val_loader):
            inputs, targets = inputs.cuda(non_blocking=True), targets.cuda(non_blocking=True)
            outputs = model(inputs)

            preds.extend(outputs.data.cpu().numpy())
            labels.extend(targets.data.cpu().numpy())

            loss_mse = criterion_mse(outputs, targets)
            loss_l1 = criterion_l1(outputs, targets)
            loss_all = criterion_gmean(outputs, targets)
            losses_all.extend(loss_all.cpu().numpy())

            losses_mse.update(loss_mse.item(), inputs.size(0))
            losses_l1.update(loss_l1.item(), inputs.size(0))

            batch_time.update(time.time() - end)
            end = time.time()
            if idx % args.print_freq == 0:
                progress.display(idx)

        mean_MSE, mean_L1 = balanced_metrics(np.hstack(preds), np.hstack(labels))
        shot_dict = shot_metrics(np.hstack(preds), np.hstack(labels), train_labels)
        shot_dict_balanced = shot_metrics_balanced(np.hstack(preds), np.hstack(labels), train_labels)
        loss_gmean = gmean(np.hstack(losses_all), axis=None).astype(float)
        print(f" * Overall: MSE {losses_mse.avg:.3f}\tL1 {losses_l1.avg:.3f}\tG-Mean {loss_gmean:.3f}")
        print('-' * 40)
        print(f" * Many: MSE {shot_dict['many']['mse']:.3f}\t"
              f"L1 {shot_dict['many']['l1']:.3f}\tG-Mean {shot_dict['many']['gmean']:.3f}")
        print(f" * Median: MSE {shot_dict['median']['mse']:.3f}\t"
              f"L1 {shot_dict['median']['l1']:.3f}\tG-Mean {shot_dict['median']['gmean']:.3f}")
        print(f" * Low: MSE {shot_dict['low']['mse']:.3f}\t"
              f"L1 {shot_dict['low']['l1']:.3f}\tG-Mean {shot_dict['low']['gmean']:.3f}")
        print('=' * 40)
        print(f" * bMSE {mean_MSE:.3f}\tbMAE {mean_L1:.3f}")
        print('-' * 40)
        print(f" * Many: bMSE {shot_dict_balanced['many']['mse']:.3f}\t"
              f"bMAE {shot_dict_balanced['many']['l1']:.3f}\tG-Mean {shot_dict_balanced['many']['gmean']:.3f}")
        print(f" * Median: bMSE {shot_dict_balanced['median']['mse']:.3f}\t"
              f"bMAE {shot_dict_balanced['median']['l1']:.3f}\tG-Mean {shot_dict_balanced['median']['gmean']:.3f}")
        print(f" * Low: bMSE {shot_dict_balanced['low']['mse']:.3f}\t"
              f"bMAE {shot_dict_balanced['low']['l1']:.3f}\tG-Mean {shot_dict_balanced['low']['gmean']:.3f}")
    return losses_mse.avg, losses_l1.avg, loss_gmean, mean_MSE, mean_L1


def balanced_metrics(preds, labels):
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
    elif isinstance(preds, np.ndarray):
        pass
    else:
        raise TypeError(f'Type ({type(preds)}) of predictions not supported')

    mse_per_class, l1_per_class = [], []
    for l in np.unique(labels):
        mse_per_class.append(np.mean((preds[labels == l] - labels[labels == l]) ** 2))
        l1_per_class.append(np.mean(np.abs(preds[labels == l] - labels[labels == l])))

    mean_mse = sum(mse_per_class) / len(mse_per_class)
    mean_l1 = sum(l1_per_class) / len(l1_per_class)
    return mean_mse, mean_l1


def shot_metrics_balanced(preds, labels, train_labels, many_shot_thr=100, low_shot_thr=20):
    train_labels = np.array(train_labels).astype(int)

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
    elif isinstance(preds, np.ndarray):
        pass
    else:
        raise TypeError(f'Type ({type(preds)}) of predictions not supported')

    train_class_count, test_class_count = [], []
    mse_per_class, l1_per_class, l1_all_per_class = [], [], []
    for l in np.unique(labels):
        train_class_count.append(len(train_labels[train_labels == l]))
        test_class_count.append(len(labels[labels == l]))
        mse_per_class.append(np.mean((preds[labels == l] - labels[labels == l]) ** 2))
        l1_per_class.append(np.mean(np.abs(preds[labels == l] - labels[labels == l])))
        l1_all_per_class.append(np.abs(preds[labels == l] - labels[labels == l]))

    many_shot_mse, median_shot_mse, low_shot_mse = [], [], []
    many_shot_l1, median_shot_l1, low_shot_l1 = [], [], []
    many_shot_gmean, median_shot_gmean, low_shot_gmean = [], [], []
    many_shot_cnt, median_shot_cnt, low_shot_cnt = [], [], []

    for i in range(len(train_class_count)):
        if train_class_count[i] > many_shot_thr:
            many_shot_mse.append(mse_per_class[i])
            many_shot_l1.append(l1_per_class[i])
            many_shot_gmean += list(l1_all_per_class[i])
            many_shot_cnt.append(test_class_count[i])


        elif train_class_count[i] < low_shot_thr:
            low_shot_mse.append(mse_per_class[i])
            low_shot_l1.append(l1_per_class[i])
            low_shot_gmean += list(l1_all_per_class[i])
            low_shot_cnt.append(test_class_count[i])
        else:
            median_shot_mse.append(mse_per_class[i])
            median_shot_l1.append(l1_per_class[i])
            median_shot_gmean += list(l1_all_per_class[i])
            median_shot_cnt.append(test_class_count[i])

    shot_dict = defaultdict(dict)
    shot_dict['many']['mse'] = np.sum(many_shot_mse) / len(many_shot_mse)
    shot_dict['many']['l1'] = np.sum(many_shot_l1) / len(many_shot_l1)
    shot_dict['many']['gmean'] = gmean(np.hstack(many_shot_gmean), axis=None).astype(float)
    shot_dict['median']['mse'] = np.sum(median_shot_mse) / len(median_shot_mse)
    shot_dict['median']['l1'] = np.sum(median_shot_l1) / len(median_shot_l1)
    shot_dict['median']['gmean'] = gmean(np.hstack(median_shot_gmean), axis=None).astype(float)
    shot_dict['low']['mse'] = np.sum(low_shot_mse) / len(low_shot_mse)
    shot_dict['low']['l1'] = np.sum(low_shot_l1) / len(low_shot_l1)
    shot_dict['low']['gmean'] = gmean(np.hstack(low_shot_gmean), axis=None).astype(float)

    return shot_dict


def shot_metrics(preds, labels, train_labels, many_shot_thr=100, low_shot_thr=20):
    train_labels = np.array(train_labels).astype(int)

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
    elif isinstance(preds, np.ndarray):
        pass
    else:
        raise TypeError(f'Type ({type(preds)}) of predictions not supported')

    train_class_count, test_class_count = [], []
    mse_per_class, l1_per_class, l1_all_per_class = [], [], []
    for l in np.unique(labels):
        train_class_count.append(len(train_labels[train_labels == l]))
        test_class_count.append(len(labels[labels == l]))
        mse_per_class.append(np.sum((preds[labels == l] - labels[labels == l]) ** 2))
        l1_per_class.append(np.sum(np.abs(preds[labels == l] - labels[labels == l])))
        l1_all_per_class.append(np.abs(preds[labels == l] - labels[labels == l]))

    many_shot_mse, median_shot_mse, low_shot_mse = [], [], []
    many_shot_l1, median_shot_l1, low_shot_l1 = [], [], []
    many_shot_gmean, median_shot_gmean, low_shot_gmean = [], [], []
    many_shot_cnt, median_shot_cnt, low_shot_cnt = [], [], []

    for i in range(len(train_class_count)):
        if train_class_count[i] > many_shot_thr:
            many_shot_mse.append(mse_per_class[i])
            many_shot_l1.append(l1_per_class[i])
            many_shot_gmean += list(l1_all_per_class[i])
            many_shot_cnt.append(test_class_count[i])
        elif train_class_count[i] < low_shot_thr:
            low_shot_mse.append(mse_per_class[i])
            low_shot_l1.append(l1_per_class[i])
            low_shot_gmean += list(l1_all_per_class[i])
            low_shot_cnt.append(test_class_count[i])
        else:
            median_shot_mse.append(mse_per_class[i])
            median_shot_l1.append(l1_per_class[i])
            median_shot_gmean += list(l1_all_per_class[i])
            median_shot_cnt.append(test_class_count[i])

    shot_dict = defaultdict(dict)
    shot_dict['many']['mse'] = np.sum(many_shot_mse) / np.sum(many_shot_cnt)
    shot_dict['many']['l1'] = np.sum(many_shot_l1) / np.sum(many_shot_cnt)
    shot_dict['many']['gmean'] = gmean(np.hstack(many_shot_gmean), axis=None).astype(float)
    shot_dict['median']['mse'] = np.sum(median_shot_mse) / np.sum(median_shot_cnt)
    shot_dict['median']['l1'] = np.sum(median_shot_l1) / np.sum(median_shot_cnt)
    shot_dict['median']['gmean'] = gmean(np.hstack(median_shot_gmean), axis=None).astype(float)
    shot_dict['low']['mse'] = np.sum(low_shot_mse) / np.sum(low_shot_cnt)
    shot_dict['low']['l1'] = np.sum(low_shot_l1) / np.sum(low_shot_cnt)
    shot_dict['low']['gmean'] = gmean(np.hstack(low_shot_gmean), axis=None).astype(float)

    return shot_dict


if __name__ == '__main__':
    main()
