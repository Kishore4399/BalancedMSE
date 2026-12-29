"""FBMC with an explicit density term (see density_loss.py), and supervised controls on the same parameters.

Train split only. Every image gets the source augmentation -> x and AugMix -> A(x) (--no_augmix: A(x) = x). The frozen
pretrained model f0 gives z^c = f0(x), the student z^a = f(A(x)); BN gamma / beta (--adapt bn) or the whole backbone are
trained, the head is frozen, BN layers are in training mode (their running statistics follow A(x)).
    --objective fbmc:  L = ||z^a - z^c||^2 + lambda * log sum_y n_y exp(-||z^a - mu_y||^2), features divided by
                       sqrt(h), h = --fbmc_tau * mean squared distance of the training features (fixed, computed once),
                       mu_y / n_y: mean clean feature / number of training images of age y (--density proto);
                       ablations: --density batch (minibatch features instead of prototypes), none (lambda = 0)
    --objective l1 | sqrt_inv | bmc:  same trainable parameters, inputs and selection, but a supervised loss on the
                       predictions of the frozen head (L1; L1 weighted by 1/sqrt(n_y); Balanced MSE BMC)
The prototypes are saved next to the checkpoint (prototypes_<dataset>.npz): only its first run passes over the train set.
--epoch epochs, step lr decay (--schedule, --lr_gamma), no early stopping. --select val: the epoch with the best val
bMAE; --select last: the last epoch, val labels unused.
Outputs: {split}_before/after.csv, test_metrics_*.csv, augmix_check*.
"""
import copy
import hashlib
import time
import argparse
import logging
import pandas as pd
from collections import defaultdict
from scipy.stats import gmean

import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tensorboard_logger import Logger

from resnet import resnet50
from datasets import IMDBWIKI
from utils import *
from plot_bias import plot_bias, plot_augmix_check
from density_fit import fit_prototypes, merge_ages, prototype_bandwidth, smooth_prototypes
from density_loss import DENSITIES, DensityFBMCLoss
from balanaced_mse import BMCLoss
from augmix_ops import OP_SETS, augmix_array, crop_pad, hflip, to_array
from PIL import Image
import torchvision.transforms as transforms

import os

os.environ["KMP_WARNINGS"] = "FALSE"

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--balanced_metric', action='store_true', default=False,
                    help='model selection on the balanced metric (bMAE with --loss l1)')
parser.add_argument('--seed', type=int, default=0,
                    help='seed of the training (torch) and of the augmix check')
parser.add_argument('--select', type=str, default='val', choices=['val', 'last'],
                    help='val: the epoch with the best val metric; last: the model after the last epoch (no val labels)')

# AugMix (defaults of the AugMix paper / augmix_ops)
parser.add_argument('--aug_ops', type=str, default='augmix', choices=sorted(OP_SETS), help='AugMix operation set')
parser.add_argument('--aug_width', type=int, default=1, help='AugMix: number of chains')
parser.add_argument('--aug_depth', type=int, default=3, help='AugMix: operations per chain')
parser.add_argument('--aug_alpha', type=float, default=2., help='AugMix: Dirichlet / Beta parameter')
parser.add_argument('--aug_severity', type=int, default=1, help='AugMix: operation severity')
parser.add_argument('--no_augmix', action='store_true', default=False, help='A(x) = x (ablation)')
parser.add_argument('--aug_mode', type=str, default='augmix',
                    choices=['augmix', 'chain', 'randaugment', 'trivialaugment', 'colorjitter'],
                    help='extra augmentation A of the student: augmix (default); chain: the same --aug_ops chain '
                         'without mixing it with x; randaugment / trivialaugment / colorjitter: torchvision augmentations '
                         'instead of AugMix (ablation: is it only more augmentation than the pretraining crop + flip?)')
parser.add_argument('--aug_magnitude', type=int, default=9, help='randaugment: magnitude (2 ops per image)')
parser.add_argument('--aug_jitter', type=float, default=0.4,
                    help='colorjitter: brightness / contrast / saturation strength (hue: a quarter of it)')
# adaptation
parser.add_argument('--objective', type=str, default='fbmc', choices=['fbmc', 'l1', 'sqrt_inv', 'bmc'],
                    help='fbmc, or a supervised control on the predictions of the frozen head')
parser.add_argument('--density', type=str, default='proto', choices=DENSITIES, help='density of the FBMC loss')
parser.add_argument('--fbmc_lambda', type=float, default=0.1,
                    help='weight of the density term; < 1, otherwise the features drift without bound')
parser.add_argument('--age_range', type=int, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='--density proto: ages < LO / > HI share the prototype of LO / HI, as the FDS buckets '
                         '(0 99 on this dataset); only for the prototypes, never for the metrics (default: off)')
parser.add_argument('--smooth_sigma', type=float, default=0.,
                    help='--density proto: LDS / FDS smoothing of n_y / mu_y over 5 neighbouring ages with a Gaussian '
                         'kernel of this sigma (0: off)')
parser.add_argument('--adapt', type=str, default='bn', choices=['bn', 'backbone'],
                    help='adapt BN gamma / beta (bn) or every backbone parameter (backbone); the head is never trained')
parser.add_argument('--epoch', type=int, default=90, help='number of epochs')
parser.add_argument('--schedule', type=int, nargs='*', default=[60, 80], help='multiply the lr by --lr_gamma here')
parser.add_argument('--lr_gamma', type=float, default=0.1, help='lr decay factor at every --schedule epoch')
parser.add_argument('--fbmc_tau', type=float, default=1.,
                    help='bandwidth h / mean squared distance between training features (fixed)')

# training/optimization related
parser.add_argument('--dataset', type=str, default='imdb_wiki', choices=['imdb_wiki', 'agedb'], help='dataset name')
parser.add_argument('--data_dir', type=str, default='./data', help='data directory')
parser.add_argument('--model', type=str, default='resnet50', help='model name')
parser.add_argument('--store_root', type=str, default=None,
                    help='root path for checkpoints and logs (default: the folder of --pretrained)')
parser.add_argument('--store_name', type=str, default='', help='experiment store name')
parser.add_argument('--gpu', type=int, default=None)
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='optimizer type')
parser.add_argument('--loss', type=str, default='l1', choices=['mse', 'l1'],
                    help='val metric for model selection: MSE or L1 (bMSE / bMAE with --balanced_metric)')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate of the adapted parameters')
parser.add_argument('--momentum', type=float, default=0.9, help='optimizer momentum (sgd)')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer weight decay (sgd)')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--print_freq', type=int, default=10, help='logging frequency')
parser.add_argument('--img_size', type=int, default=224, help='image size used in training')
parser.add_argument('--workers', type=int, default=32, help='number of workers used in data loading')
parser.add_argument('--pretrained', type=str, default='', help='checkpoint of the pretrained model (required)')

args, unknown = parser.parse_known_args()

assert args.pretrained, 'set --pretrained: the pretrained model to adapt'
args.resume, args.evaluate = '', False   # read by utils.prepare_folders
assert args.epoch > 0 and args.lr_gamma > 0
USE_AUGMIX = not args.no_augmix
if args.density != 'proto':
    args.smooth_sigma, args.age_range = 0., None
assert args.age_range is None or args.age_range[0] < args.age_range[1]
if args.density == 'none':
    args.fbmc_lambda = 0.
torch.manual_seed(args.seed)
if args.store_root is None:   # experiment folder goes next to the pretrained ckpt
    args.store_root = os.path.dirname(os.path.abspath(args.pretrained))


def aug_tag():
    """Part of the run name that describes the extra augmentation A of the student."""
    return {'augmix': f'_augmix-{args.aug_ops}-w{args.aug_width}-d{args.aug_depth}-a{args.aug_alpha}-s{args.aug_severity}',
            'chain': f'_chain-{args.aug_ops}-d{args.aug_depth}-s{args.aug_severity}',
            'randaugment': f'_randaug-n2-m{args.aug_magnitude}',
            'trivialaugment': '_trivialaug',
            'colorjitter': f'_jitter{args.aug_jitter:g}'}[args.aug_mode]


args.store_name = (f"{args.dataset}_{args.model}" + (f'_{args.store_name}' if args.store_name else '')
                   + ('_balanced_metric' if args.balanced_metric else '')
                   + (aug_tag() if USE_AUGMIX else '_noaugmix')
                   + f'_{args.adapt}-ep{args.epoch}' + ''.join(f'-{m}' for m in args.schedule) + f'-g{args.lr_gamma:g}'
                   + ('' if args.select == 'val' else '-last')
                   + (f'_{args.density}' + (f'-r{args.age_range[0]}-{args.age_range[1]}' if args.age_range else '')
                      + (f'-sm{args.smooth_sigma:g}' if args.smooth_sigma else '')
                      + f'-lam{args.fbmc_lambda:g}-t{args.fbmc_tau:g}' if args.objective == 'fbmc'
                      else f'_sup-{args.objective}') + f'_seed{args.seed}'
                   + f'_{args.optimizer}_{args.loss}_{args.lr}_{args.batch_size}')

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


OPS = OP_SETS[args.aug_ops]
TV_AUG = {'randaugment': lambda: transforms.RandAugment(num_ops=2, magnitude=args.aug_magnitude),
          'trivialaugment': lambda: transforms.TrivialAugmentWide(),
          'colorjitter': lambda: transforms.ColorJitter(args.aug_jitter, args.aug_jitter, args.aug_jitter,
                                                        args.aug_jitter / 4)}.get(args.aug_mode, lambda: None)()


def augment(img, rng):
    """Extra augmentation A of the student (--aug_mode): PIL image -> float32 HWC in [0, 1]."""
    if args.aug_mode == 'augmix':
        return augmix_array(img, args.aug_width, args.aug_depth, args.aug_alpha, args.aug_severity, OPS, rng)
    if args.aug_mode == 'chain':                 # the AugMix chain alone: no mixing with x
        for _ in range(args.aug_depth):
            img = OPS[rng.integers(len(OPS))](img, args.aug_severity, rng)
        return np.asarray(img, dtype=np.float32) / 255.
    with torch.random.fork_rng(devices=[]):      # torchvision draws from torch's generator: seed it from rng
        torch.manual_seed(int(rng.integers(2 ** 31 - 1)))
        return np.asarray(TV_AUG(img), dtype=np.float32) / 255.


class IMDBWIKIAugMix(IMDBWIKI):
    """Train image -> (x, A(x), label, weight): x with the source augmentation (as IMDBWIKI split='train'), A(x) the
    extra augmentation of the same x (--aug_mode, AugMix by default); both normalised as IMDBWIKI ([.5] * 3). Without AugMix (USE_AUGMIX False): A(x) = x."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.resize = transforms.Resize((self.img_size, self.img_size))

    def __getitem__(self, index):
        index = index % len(self.df)
        row = self.df.iloc[index]
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))   # differs per worker and epoch
        img = self.resize(Image.open(os.path.join(self.data_dir, row['path'])).convert('RGB'))
        img = crop_pad(img, 0, rng)          # RandomCrop(img_size, padding=16)
        if rng.random() < 0.5:               # RandomHorizontalFlip
            img = hflip(img, 0, rng)
        x = torch.from_numpy(to_array(img))
        if USE_AUGMIX:
            aug = torch.from_numpy(((augment(img, rng) - 0.5) / 0.5).transpose(2, 0, 1).copy())
        else:   # no AugMix: the student gets the source-augmented x itself
            aug = x
        label = np.asarray([row['age']]).astype('float32')
        weight = np.asarray([self.weights[index]]).astype('float32') if self.weights is not None \
            else np.asarray([np.float32(1.)])
        return x, aug, label, weight


class IMDBWIKIAugMixEval(IMDBWIKI):
    """Image -> (A(x), label, weight) with one fixed AugMix view per image (seeded by --seed and the index, identical
    in every run with the same AugMix setting). train_geometry=True: x first gets the training geometry
    (RandomCrop(padding 16) + horizontal flip, also seeded), i.e. what the student sees during training."""

    def __init__(self, *a, train_geometry=False, **kw):
        super().__init__(*a, **kw)
        self.resize = transforms.Resize((self.img_size, self.img_size))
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
        aug = ((augment(img, rng) - 0.5) / 0.5).transpose(2, 0, 1).copy()
        label = np.asarray([row['age']]).astype('float32')
        return torch.from_numpy(aug), label, np.asarray([np.float32(1.)])


def augmix_setting():
    if args.aug_mode == 'augmix':
        return (f"AugMix setting: ops={args.aug_ops} ({', '.join(op.__name__ for op in OPS)}), "
                f"width={args.aug_width}, depth={args.aug_depth}, alpha={args.aug_alpha}, severity={args.aug_severity}")
    if args.aug_mode == 'chain':
        return (f"Augmentation: chain without mixing, ops={args.aug_ops} ({', '.join(op.__name__ for op in OPS)}), "
                f"depth={args.aug_depth}, severity={args.aug_severity}")
    return f"Augmentation: {TV_AUG} (instead of AugMix)"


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
    aug_loader = DataLoader(IMDBWIKIAugMixEval(data_dir=args.data_dir, df=df_sub, img_size=args.img_size,
                                            split='val', train_geometry=True),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    run_dir = os.path.join(args.store_root, args.store_name)
    clean_train_loader = DataLoader(IMDBWIKI(data_dir=args.data_dir, df=df_sub, img_size=args.img_size, split='val'),
                                    batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                    pin_memory=True)   # the same training images, clean (eval transform)
    clean, aug, clean_train = predict(net, val_loader), predict(net, aug_loader), predict(net, clean_train_loader)
    clean.to_csv(os.path.join(run_dir, 'augmix_check_val_clean.csv'), index=False)
    aug.to_csv(os.path.join(run_dir, 'augmix_check_train_augmix.csv'), index=False)
    clean_train.to_csv(os.path.join(run_dir, 'augmix_check_train_clean.csv'), index=False)
    path = plot_augmix_check(clean, aug, train_labels, os.path.join(run_dir, 'augmix_check.png'), augmix_setting(),
                             aug_name='AugMix train', clean_train=clean_train,
                             clean_train_name='clean train')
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


def main():
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    print(f'=====> {augmix_setting()}' if USE_AUGMIX else '=====> No AugMix: the student sees x')
    print(f'=====> objective={args.objective}, adapt={args.adapt} (head frozen), {args.epoch} epochs, '
          f'select={args.select}, lr {args.lr}')
    # Data
    print('=====> Preparing data...')
    print(f"File (.csv): {args.dataset}.csv")
    df = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.csv"))
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    train_labels = df_train['age']  # many/medium/few-shot groups are always defined by the original train split
    df_calib = df[df['split'] == 'calib']
    df_retrain = df_train
    # split='train' only selects the (unchanged) training augmentation
    train_dataset = IMDBWIKIAugMix(data_dir=args.data_dir, df=df_retrain, img_size=args.img_size, split='train',
                                reweight='sqrt_inv' if args.objective == 'sqrt_inv' else 'none')
    val_dataset = IMDBWIKI(data_dir=args.data_dir, df=df_val, img_size=args.img_size, split='val')
    test_dataset = IMDBWIKI(data_dir=args.data_dir, df=df_test, img_size=args.img_size, split='test')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True, drop_last=False)
    dump_loaders = {'val': val_loader, 'test': test_loader}  # for {split}_before.csv / {split}_after.csv
    if len(df_calib):
        dump_loaders['calib'] = DataLoader(
            IMDBWIKI(data_dir=args.data_dir, df=df_calib, img_size=args.img_size, split='calib'),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")
    print(f"Test data size: {len(test_dataset)}")

    # Model
    print('=====> Building model...')
    model = resnet50(fds=False, bucket_num=100, bucket_start=0, start_update=0, start_smooth=1,   # FDS unused
                     kernel='gaussian', ks=5, sigma=1, momentum=0.9)
    model = torch.nn.DataParallel(model).cuda()
    for param in model.parameters():
        param.requires_grad = False
    checkpoint = torch.load(args.pretrained, map_location="cpu")
    missing, _ = model.load_state_dict(checkpoint['state_dict'], strict=False)
    missing = [k for k in missing if 'FDS' not in k]
    assert not missing, f'Pretrained ckpt is missing weights: {missing[:5]} ...'
    print(f'===> Pre-trained model loaded: {args.pretrained}')
    for split, loader in dump_loaders.items():
        dump_predictions(loader, model, f'{split}_before.csv')
    validate(test_loader, model, train_labels=train_labels, prefix='Test (pretrained)')
    save_test_metrics('before')
    # frozen teacher f0: the pretrained model (eval mode, BN running stats, pretrained head)
    teacher = nn.DataParallel(WithFeatures(copy.deepcopy(model.module))).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad = False
    if USE_AUGMIX:
        try:   # pretrained model on clean vs AugMix-ed images, before training
            augmix_check(teacher, df_retrain, val_loader, train_labels)
        except Exception as e:
            print(f"===> augmix check failed: {e}")

    cudnn.benchmark = True

    # ---------- adapt BN gamma / beta or the whole backbone with the FBMC loss (head frozen) ----------
    if args.adapt == 'bn':
        params = [p for m in model.module.modules() if isinstance(m, nn.BatchNorm2d) for p in m.parameters()]
    else:
        params = [p for n, p in model.module.named_parameters() if not n.startswith('linear.')]
    for p in params:
        p.requires_grad = True
    print(f'===> Adapt [{args.adapt}] ({sum(p.numel() for p in params)} params), objective {args.objective}')
    criterion = build_density_loss(teacher, df_train) if args.objective == 'fbmc' else \
        BMCLoss(10.) if args.objective == 'bmc' else None
    optimizer = torch.optim.Adam(params, lr=args.lr) if args.optimizer == 'adam' else \
        torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    if args.objective == 'bmc':   # noise sigma of Balanced MSE, own lr (as train.sh)
        optimizer.add_param_group({'params': [criterion.noise_sigma], 'lr': 1e-2, 'weight_decay': 0.,
                                   'name': 'noise_sigma'})

    print(f'===> {args.epoch} epochs of {len(train_loader)} steps, lr {args.lr} * {args.lr_gamma} at epochs '
          f'{args.schedule}, val evaluation + model selection after every epoch, no early stopping')
    torch.manual_seed(args.seed)   # same batches whether the prototypes were computed (uses random numbers) or loaded
    best_loss = 1e5
    for epoch in range(args.epoch):
        lr = args.lr * args.lr_gamma ** sum(epoch >= m for m in args.schedule)
        for group in optimizer.param_groups:
            if group.get('name') != 'noise_sigma':   # own constant lr, as train.py
                group['lr'] = lr
        train_loss, stats = train_adapt(train_loader, model, teacher, optimizer, epoch, criterion)
        # model selection as train.py, with the pretrained head on the adapted features
        val_loss_mse, val_loss_l1, val_loss_gmean, mean_MSE, mean_L1 = validate(val_loader, model,
                                                                                train_labels=train_labels)
        loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
        if args.balanced_metric:
            loss_metric = mean_MSE if args.loss == 'mse' else mean_L1
        is_best = args.select == 'last' or loss_metric < best_loss   # last: always keep the newest
        best_loss = float(min(loss_metric, best_loss))   # not a numpy scalar: torch >= 2.6 refuses to load it
        save_checkpoint(args, {'epoch': epoch + 1, 'model': args.model, 'best_loss': best_loss,
                               'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), **stats}, is_best)
        print(f"[epoch {epoch + 1}/{args.epoch}] lr {lr:g}, loss [{train_loss:.4f}] {stats}; val: L1 "
              f"[{val_loss_l1:.4f}], bMAE [{mean_L1:.4f}]{' *best*' if is_best else ''}; best {best_loss:.4f}")
        tb_logger.log_value('lr', lr, epoch + 1)
        tb_logger.log_value('train_loss', train_loss, epoch + 1)
        tb_logger.log_value('val_l1', val_loss_l1, epoch + 1)
        tb_logger.log_value('val_bmae', mean_L1, epoch + 1)
        for k, v in stats.items():
            tb_logger.log_value(k, v, epoch + 1)

    # test with the selected checkpoint
    print("=" * 120)
    best = torch.load(f"{args.store_root}/{args.store_name}/ckpt.best.pth.tar")
    model.load_state_dict(best['state_dict'])
    print(f"Loaded best model: epoch {best['epoch']}, best val loss {best['best_loss']:.4f}")
    test_loss_mse, test_loss_l1, test_loss_gmean, mean_MSE, mean_L1 = validate(test_loader, model,
                                                                               train_labels=train_labels, prefix='Test')
    save_test_metrics('after', epoch=best['epoch'], **{k: best[k] for k in stats})
    print(f"Test loss: bMSE [{mean_MSE:.4f}], bMAE [{mean_L1:.4f}], MSE [{test_loss_mse:.4f}], "
          f"L1 [{test_loss_l1:.4f}], G-Mean [{test_loss_gmean:.4f}]")
    for split, loader in dump_loaders.items():
        dump_predictions(loader, model, f'{split}_after.csv')
    try:   # feature-space age (nearest train-age centroid) before (= teacher) / after, for plot_bias.py
        train_eval_loader = DataLoader(
            IMDBWIKI(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='val'),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        eval_loaders = {'val': val_loader, 'test': test_loader}
        p = load_or_fit_prototypes(teacher, df_train)   # = the centroids of the teacher: no pass over the train set
        dump_feature_ages(None, eval_loaders, teacher, 'before', centroids=(p['ages'], p['means']))
        dump_feature_ages(train_eval_loader, eval_loaders, nn.DataParallel(WithFeatures(model.module)), 'after')
    except Exception as e:
        print(f"===> feature dump failed: {e}")
    try:   # error per age before / after, val + test pooled (plot_bias.py)
        print(f"===> Saved {plot_bias(os.path.join(args.store_root, args.store_name), train_labels)}")
    except Exception as e:
        print(f"===> plot_bias failed: {e}")
    print_test_comparison()
    print("Done")


PROTOTYPES = None   # of the pretrained model, set by load_or_fit_prototypes


def load_or_fit_prototypes(teacher, df_train):
    """Teacher statistics per training age (fit_prototypes without merging or smoothing, so that one file serves every
    --age_range / --smooth_sigma / --fbmc_tau), saved next to the checkpoint in prototypes_<dataset>.npz. Loaded if the
    file belongs to these weights and this training split; else computed from feature_bank_<dataset>.pt (written by
    earlier versions of this script) or, without it, by one pass over the clean training images."""
    global PROTOTYPES
    if PROTOTYPES is not None:
        return PROTOTYPES
    folder = os.path.dirname(os.path.abspath(args.pretrained))
    path = os.path.join(folder, f'prototypes_{args.dataset}.npz')
    ages, counts = np.unique(np.round(df_train['age'].to_numpy()).astype(int), return_counts=True)
    digest = hashlib.sha1()
    for v in teacher.state_dict().values():
        digest.update(v.cpu().numpy().tobytes())
    digest = digest.hexdigest()
    if os.path.isfile(path):
        with np.load(path) as saved:
            p = {k: saved[k] for k in saved.files}
        if str(p.pop('weights')) == digest and np.array_equal(p['ages'], ages) and np.array_equal(p['counts'], counts):
            print(f'===> Prototypes loaded: {path}')
            PROTOTYPES = p
            return p
        print(f'===> {path} belongs to other weights or another training split: computed again')
    bank_path, z = os.path.join(folder, f'feature_bank_{args.dataset}.pt'), None
    if os.path.isfile(bank_path):
        bank = torch.load(bank_path, map_location='cpu')
        u, c = np.unique(np.round(bank['y'].numpy()).astype(int), return_counts=True)
        if np.array_equal(u, ages) and np.array_equal(c, counts):
            print(f'===> Prototypes from the saved features {bank_path} (no longer needed afterwards)')
            z, y = bank['z'].numpy(), bank['y'].numpy()
    if z is None:
        print(f'===> Prototypes: one pass over {len(df_train)} training images')
        loader = DataLoader(IMDBWIKI(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='val'),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        z, y = (a.cpu().numpy() for a in extract_features(teacher, loader))
        torch.cuda.empty_cache()
    p = fit_prototypes(z, y)
    tmp = f'{path}.{os.getpid()}.tmp'   # atomic: parallel runs on the same checkpoint may write it at once
    with open(tmp, 'wb') as f:
        np.savez(f, weights=digest, **p)
    os.replace(tmp, path)
    print(f'===> Prototypes saved: {path}')
    PROTOTYPES = p
    return p


def build_density_loss(teacher, df_train):
    p = load_or_fit_prototypes(teacher, df_train)
    h = prototype_bandwidth(p, args.fbmc_tau)
    print(f'===> h = {args.fbmc_tau} * {h / args.fbmc_tau:.4g} = {h:.4g}')
    if args.density != 'proto':
        return DensityFBMCLoss(args.density, h, args.fbmc_lambda).cuda()
    if args.age_range:
        p = merge_ages(p, args.age_range)
    eps = 2. * p['within_var'] / h     # within-age variance / (h / 2): dropped by the loss, must be << 1
    print(f'===> {len(p["counts"])} age prototypes ({p["ages"].min()} - {p["ages"].max()}), n_y {p["counts"].min()} - {p["counts"].max()}; dropped within-age '
          f'variance / (h/2): median {np.median(eps):.2g}, max {eps.max():.2g}')
    if args.smooth_sigma > 0:
        raw, p = p, smooth_prototypes(p, args.smooth_sigma)
        shift = ((p['means'] - raw['means']) ** 2).sum(1) / h
        few = raw['counts'] < 20
        print(f'===> LDS / FDS smoothing, sigma {args.smooth_sigma:g}: ||mu~ - mu||^2 / h, mean over the ages: '
              f'n_y < 20 {shift[few].mean() if few.any() else 0:.2g}, n_y >= 20 {shift[~few].mean():.2g}')
    if args.fbmc_lambda >= 1:
        print('===> WARNING: lambda >= 1, the features are not bounded and the result depends on the selected epoch')
    means, counts = (torch.tensor(p[k], dtype=torch.float32) for k in ('means', 'counts'))
    return DensityFBMCLoss('proto', h, args.fbmc_lambda, means, counts).cuda()


@torch.no_grad()
def extract_features(net, loader):
    net.eval()
    feats, labels = [], []
    for inputs, targets, _ in loader:
        feats.append(net(inputs.cuda(non_blocking=True))[1].float())
        labels.append(targets.view(-1))
    return torch.cat(feats), torch.cat(labels).cuda()


@torch.no_grad()
def dump_feature_ages(train_loader, eval_loaders, net, stage, centroids=None):
    """Feature-space age of every val / test image, independent of the regression head: the age whose centroid of
    the (clean, eval-transform) train features is nearest (Euclidean). Every train age has one centroid, so the
    read-out itself is balanced; a model whose features of age y lie closest to the age-y centroid gets 0 error.
    centroids: (ages, features) if already known. Saves {split}_feat_{stage}.csv (y_feat, y_true)."""
    if centroids is None:
        f_tr, y_tr = extract_features(net, train_loader)
        ages = torch.unique(y_tr.round())
        centroids = torch.stack([f_tr[y_tr.round() == a].mean(0) for a in ages])
    else:
        ages, centroids = (torch.tensor(a, dtype=torch.float32).cuda() for a in centroids)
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


def bn_eval(model):
    """Training mode, but every BN layer in eval mode: the running statistics stay those of the pretrained model."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def train_adapt(train_loader, model, teacher, optimizer, epoch, criterion):
    """One epoch; returns the mean loss and the mean of the loss statistics (cons, logp, n_eff; fbmc only)."""
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    losses = AverageMeter('Loss', ':.4f')
    meters = {k: AverageMeter(k, ':.4g') for k in (('cons', 'logp', 'n_eff') if args.objective == 'fbmc' else ())}
    progress = ProgressMeter(len(train_loader), [batch_time, data_time, losses, *meters.values()],
                             prefix=f"Epoch [{epoch + 1}/{args.epoch}]: ")
    model.train()   # BN uses the batch statistics and updates its running statistics; bn_eval(model): frozen ones
    student = nn.DataParallel(WithFeatures(model.module))   # shares the parameters of model
    end = time.time()
    for idx, (inputs, inputs_aug, targets, weights) in enumerate(train_loader):
        data_time.update(time.time() - end)
        if args.objective == 'fbmc':   # teacher first: its activations are freed before the student graph is built
            with torch.no_grad():
                _, feat_clean = teacher(inputs.cuda(non_blocking=True))   # z^c = f0(x), frozen teacher
        outputs, feat_aug = student(inputs_aug.cuda(non_blocking=True))   # z^a = f(A(x))
        stats = {}
        if args.objective == 'fbmc':
            loss, stats = criterion(feat_aug, feat_clean)
        else:                                                             # supervised controls, frozen head
            targets, weights = targets.cuda(non_blocking=True), weights.cuda(non_blocking=True)
            loss = criterion(outputs, targets) if args.objective == 'bmc' else \
                ((outputs - targets).abs() * weights).mean()              # weights: 1, or 1/sqrt(n_y) (sqrt_inv)
        assert np.isfinite(loss.item()) and abs(loss.item()) < 1e6, f"Loss explosion: {loss.item()}"
        losses.update(loss.item(), inputs.size(0))
        for k, v in stats.items():
            meters[k].update(v, inputs.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        if idx % args.print_freq == 0:
            progress.display(idx)
    return losses.avg, {k: m.avg for k, m in meters.items()}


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
    validate.last = {'mse': losses_mse.avg, 'l1': losses_l1.avg, 'gmean': loss_gmean, 'bmse': mean_MSE,
                     'bmae': mean_L1}
    for shot in ('many', 'median', 'low'):
        validate.last.update({f'{shot}_mse': shot_dict[shot]['mse'], f'{shot}_l1': shot_dict[shot]['l1'],
                              f'{shot}_gmean': shot_dict[shot]['gmean'],
                              f'{shot}_bmse': shot_dict_balanced[shot]['mse'],
                              f'{shot}_bmae': shot_dict_balanced[shot]['l1'],
                              f'{shot}_bgmean': shot_dict_balanced[shot]['gmean']})
    return losses_mse.avg, losses_l1.avg, loss_gmean, mean_MSE, mean_L1


def save_test_metrics(stage, **extra):
    """Metrics of the last validate() call (on the test set) -> test_metrics_<stage>.csv (one row)."""
    row = {'stage': stage, **extra, **validate.last}
    path = os.path.join(args.store_root, args.store_name, f'test_metrics_{stage}.csv')
    pd.DataFrame([row]).to_csv(path, index=False)
    print(f'===> Saved test metrics ({stage}): {path}')
    TEST_ROWS.append(row)


TEST_ROWS = []   # one row per save_test_metrics() call: before / after
COMPARE_COLS = [('mse', 'MSE'), ('l1', 'MAE'), ('gmean', 'G-Mean'),
                ('many_l1', 'Many MAE'), ('median_l1', 'Med MAE'), ('low_l1', 'Few MAE'),
                ('bmse', 'bMSE'), ('bmae', 'bMAE'),
                ('many_bmae', 'Many bMAE'), ('median_bmae', 'Med bMAE'), ('low_bmae', 'Few bMAE')]


def print_test_comparison():
    """Test metrics of the pretrained model and of the adapted best model side by side, with the difference
    after - pretrained -> printed and saved as test_metrics_compare.csv."""
    if not TEST_ROWS:
        return
    names = {'before': 'pretrained', 'after': 'adapted'}
    table = pd.DataFrame([{name: r[key] for key, name in COMPARE_COLS} for r in TEST_ROWS],
                         index=[names.get(r['stage'], r['stage']) for r in TEST_ROWS])
    stages = {r['stage']: name for r, name in zip(TEST_ROWS, table.index)}
    if 'after' in stages and 'before' in stages:
        table.loc['diff: adapted - pretrained'] = table.loc[stages['after']] - table.loc[stages['before']]
    extra = ', '.join(f"{r['stage']}: " + ', '.join(f'{k} {r[k]:.5g}' if isinstance(r[k], float) else f'{k} {r[k]}'
                                                     for k in ('epoch', 'n_eff') if k in r)
                      for r in TEST_ROWS if any(k in r for k in ('epoch', 'n_eff')))
    print('=' * 120)
    print('Test results: pretrained vs adapted (lower is better; diff < 0 = adapted better)')
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print(table.to_string(float_format=lambda v: f'{v:.3f}'))
    if extra:
        print(f'({extra})')
    path = os.path.join(args.store_root, args.store_name, 'test_metrics_compare.csv')
    table.to_csv(path, index_label='model')
    print(f'===> Saved {path}')
    print('=' * 120)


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
