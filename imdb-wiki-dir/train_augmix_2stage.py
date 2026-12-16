"""FBMC adaptation of a pretrained age regressor (formerly two-stage; the head-retraining stage 2 is removed).

Only BN gamma / beta (--adapt bn) or the whole backbone (--adapt backbone) are trained, with the feature-level BMC
loss alone; the pretrained regression head is kept and never trained. Every training image gets the source
augmentation (Resize, RandomCrop(padding 16), horizontal flip) -> x, and x is AugMix-ed -> A(x). A frozen teacher
(the pretrained model, eval mode) maps x to z^c = f0(x), the student maps A(x) to z^a = f(A(x)):
    L_FBMC = -1/N sum_i log [ exp(-d(z_i^a, z_i^c) / tau) / sum_j exp(-d(z_i^a, z_j^c) / tau) ]
d = squared Euclidean distance (--fbmc_dist l2) or L1 (l1); tau = --fbmc_tau, or --fbmc_tau * mean teacher distance
of the batch with --fbmc_tau_relative; tau is learned with the loss at --fbmc_tau_lr (as noise_sigma of Balanced MSE)
unless --fix_fbmc_tau; --fbmc_pca K: distances between the projections on the top-K principal components of the
teacher's clean training features (fitted once per pretrained checkpoint, cached next to it as fbmc_pca_<dataset>.pt).
--fbmc_weight ssa: per-component weights as SSA (Adachi et al., ICLR 2025, Eq. 5), alpha_d = 1 + |w^T v_d| with w
the (frozen) regressor weight and v_d the d-th principal direction (all D directions when --fbmc_pca 0):
d(a, c) = sum_d alpha_d (v_d^T (a - c))^2 for l2 (sum_d alpha_d |v_d^T (a - c)| for l1), i.e. an anisotropic Gaussian
noise model with a smaller variance along the directions the regressor reads.
Uniformly random minibatches, at most --max_steps steps at --lr. Every --eval_every steps: val evaluation with the
pretrained head on the adapted features and model selection by the val metric (bMAE with --balanced_metric) ->
ckpt.best.pth.tar; early stopping when the val metric has not improved for --patience evaluations in a row.
The best model is tested at the end: {split}_after.csv, test_metrics_after.csv, and the comparison with the pretrained
model (test_metrics_before.csv, {split}_before.csv) in test_metrics_compare.csv. BN running statistics stay those of
the pretrained model throughout (BN layers in eval mode).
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
from datasets import IMDBWIKI
from utils import *
from plot_bias import plot_bias, plot_augmix_check
from fbmc_loss import FeatureBMCLoss
from augmix_ops import OP_SETS, augmix_array, crop_pad, hflip, to_array
from PIL import Image
import torchvision.transforms as transforms

import os

os.environ["KMP_WARNINGS"] = "FALSE"

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--retrain_split', type=str, default='train', choices=['train', 'val', 'calib'],
                    help='which split of the csv the adaptation trains on')
parser.add_argument('--balanced_metric', action='store_true', default=False,
                    help='model selection / early stopping on the balanced metric (bMAE with --loss l1)')
parser.add_argument('--seed', type=int, default=0, help='seed of the augmix check (image subset, AugMix views)')

# AugMix (defaults of the AugMix paper / augmix_ops)
parser.add_argument('--aug_ops', type=str, default='augmix', choices=sorted(OP_SETS), help='AugMix operation set')
parser.add_argument('--aug_width', type=int, default=1, help='AugMix: number of chains')
parser.add_argument('--aug_depth', type=int, default=3, help='AugMix: operations per chain')
parser.add_argument('--aug_alpha', type=float, default=2., help='AugMix: Dirichlet / Beta parameter')
parser.add_argument('--aug_severity', type=int, default=1, help='AugMix: operation severity')
# adaptation with the feature-level BMC loss
parser.add_argument('--adapt', type=str, default='bn', choices=['bn', 'backbone'],
                    help='adapt BN gamma / beta (bn) or every backbone parameter (backbone); the head is never trained')
parser.add_argument('--max_steps', type=int, default=10000, help='maximum number of training steps')
parser.add_argument('--eval_every', type=int, default=50,
                    help='val evaluation + model selection every N steps (and at the last step)')
parser.add_argument('--patience', type=int, default=10,
                    help='early stopping: stop when the val metric has not improved for this many evaluations '
                         '(0: never stop early)')
parser.add_argument('--fbmc_tau', type=float, default=0.1, help='FBMC temperature (initial value when learned)')
parser.add_argument('--fbmc_tau_relative', action='store_true', default=False,
                    help='tau = fbmc_tau * mean teacher distance of the batch (squared L2 or L1, see --fbmc_dist)')
parser.add_argument('--fbmc_dist', type=str, default='l2', choices=['l2', 'l1'],
                    help='FBMC distance: squared Euclidean (l2, the BMC kernel) or L1')
parser.add_argument('--fix_fbmc_tau', action='store_true', default=False,
                    help='keep tau fixed (default: learned with the loss, as noise_sigma of Balanced MSE)')
parser.add_argument('--fbmc_tau_lr', type=float, default=2e-4, help='learning rate of the learnable tau')
parser.add_argument('--fbmc_pca', type=int, default=0,
                    help='> 0: FBMC on the top-K principal components of the teacher clean training features '
                         '(fitted once, cached in the pretrained folder as fbmc_pca_<dataset>.pt); 0: no PCA')
parser.add_argument('--fbmc_weight', type=str, default='none', choices=['none', 'ssa'],
                    help='per-principal-component weights of the FBMC distance: none, or ssa = 1 + |w^T v_d| (SSA)')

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
assert args.max_steps > 0 and args.eval_every > 0 and args.patience >= 0
if args.store_root is None:   # experiment folder goes next to the pretrained ckpt
    args.store_root = os.path.dirname(os.path.abspath(args.pretrained))
args.store_name = (f"{args.dataset}_{args.model}" + (f'_{args.store_name}' if args.store_name else '')
                   + (f'_{args.retrain_split}' if args.retrain_split != 'train' else '')
                   + ('_balanced_metric' if args.balanced_metric else '')
                   + f'_augmix-{args.aug_ops}-w{args.aug_width}-d{args.aug_depth}-a{args.aug_alpha}-s{args.aug_severity}'
                   + f'_adapt-{args.adapt}-max{args.max_steps}-eval{args.eval_every}-pat{args.patience}'
                   + f'_fbmc-t{args.fbmc_tau}' + ('rel' if args.fbmc_tau_relative else '')
                   + ('' if args.fix_fbmc_tau else f'-learn{args.fbmc_tau_lr}') + f'-{args.fbmc_dist}'
                   + (f'-pca{args.fbmc_pca}' if args.fbmc_pca > 0 else '')
                   + (f'-w{args.fbmc_weight}' if args.fbmc_weight != 'none' else '')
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


class IMDBWIKIAugMix(IMDBWIKI):
    """Train image -> (x, A(x), label, weight): x with the source augmentation (as IMDBWIKI split='train'), A(x) the
    AugMix of the same x; both normalised as IMDBWIKI ([.5] * 3)."""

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


class IMDBWIKIAugMixEval(IMDBWIKI):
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


def main():
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    print(f'=====> {augmix_setting()}')
    print(f'=====> adapt={args.adapt} (head frozen), at most {args.max_steps} steps, val every {args.eval_every} '
          f'steps, early stopping after {args.patience} evaluations without improvement, lr {args.lr}, '
          f'FBMC tau {args.fbmc_tau}' + (' (relative)' if args.fbmc_tau_relative else '')
          + (', fixed' if args.fix_fbmc_tau else f', learned (lr {args.fbmc_tau_lr})')
          + (', squared L2' if args.fbmc_dist == 'l2' else ', L1')
          + (f', PCA {args.fbmc_pca}' if args.fbmc_pca > 0 else '')
          + (f', component weights {args.fbmc_weight}' if args.fbmc_weight != 'none' else ''))
    # Data
    print('=====> Preparing data...')
    print(f"File (.csv): {args.dataset}.csv")
    df = pd.read_csv(os.path.join(args.data_dir, f"{args.dataset}.csv"))
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    train_labels = df_train['age']  # many/medium/few-shot groups are always defined by the original train split
    df_calib = df[df['split'] == 'calib']
    df_retrain = df[df['split'] == args.retrain_split]
    assert len(df_retrain), f"split '{args.retrain_split}' not found in {args.dataset}.csv"
    print(f"Training split: {args.retrain_split} ({len(df_retrain)} samples), uniformly random minibatches")

    # split='train' only selects the (unchanged) training augmentation
    train_dataset = IMDBWIKIAugMix(data_dir=args.data_dir, df=df_retrain, img_size=args.img_size, split='train')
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
    print(f'===> Adapt [{args.adapt}] ({sum(p.numel() for p in params)} params) with the FBMC loss')
    projection = None
    if args.fbmc_pca > 0 or args.fbmc_weight != 'none':
        pca_loader = DataLoader(IMDBWIKI(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='val'),
                                batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        projection = load_or_fit_pca(teacher, pca_loader, args.fbmc_pca)   # k = 0: all components
        if args.fbmc_weight == 'ssa':
            projection = ssa_weighted(projection, model.module.linear.weight.detach().cpu().float().view(-1))
    fbmc = FeatureBMCLoss(args.fbmc_tau, args.fbmc_tau_relative, args.fbmc_dist, projection,
                          learnable=not args.fix_fbmc_tau).cuda()
    optimizer = torch.optim.Adam(params, lr=args.lr) if args.optimizer == 'adam' else \
        torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    if not args.fix_fbmc_tau:   # as noise_sigma of Balanced MSE: own lr
        optimizer.add_param_group({'params': [fbmc.temperature], 'lr': args.fbmc_tau_lr, 'name': 'fbmc_tau'})

    total, every = args.max_steps, args.eval_every
    print(f'===> At most {total} steps ({total / len(train_loader):.2f} epochs of {len(train_loader)} steps), '
          f'val evaluation + model selection every {every} steps, patience {args.patience} evaluations')
    best_loss, bad_evals, batches, step = 1e5, 0, cycle(train_loader), 0
    while step < total:
        n = min(every, total - step)
        train_loss = train_adapt(batches, n, model, teacher, optimizer, step, total, fbmc)
        step += n
        # model selection as train.py, with the pretrained head on the adapted features
        val_loss_mse, val_loss_l1, val_loss_gmean, mean_MSE, mean_L1 = validate(val_loader, model,
                                                                                train_labels=train_labels)
        loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
        if args.balanced_metric:
            loss_metric = mean_MSE if args.loss == 'mse' else mean_L1
        is_best = loss_metric < best_loss
        if args.retrain_split == 'val':  # val is the training set -> no model selection on it, keep the last step
            is_best = True
        best_loss = min(loss_metric, best_loss)
        bad_evals = 0 if is_best else bad_evals + 1
        save_checkpoint(args, {'step': step, 'epoch': step / len(train_loader), 'model': args.model,
                               'best_loss': best_loss, 'state_dict': model.state_dict(),
                               'optimizer': optimizer.state_dict(), 'fbmc_tau': fbmc.tau}, is_best)
        print(f"[step {step}/{total}] FBMC [{train_loss:.4f}], tau [{fbmc.tau:.5f}]; val: L1 [{val_loss_l1:.4f}], "
              f"bMAE [{mean_L1:.4f}]{' *best*' if is_best else ''}; best {best_loss:.4f}; "
              f"no improvement for {bad_evals}/{args.patience} evaluations")
        tb_logger.log_value('train_fbmc', train_loss, step)
        tb_logger.log_value('val_l1', val_loss_l1, step)
        tb_logger.log_value('val_bmae', mean_L1, step)
        tb_logger.log_value('fbmc_tau', fbmc.tau, step)
        if args.patience and bad_evals >= args.patience:
            print(f"===> Early stopping at step {step}: no val improvement for {args.patience} evaluations "
                  f"({args.patience * every} steps)")
            break

    # test with the best checkpoint
    print("=" * 120)
    best = torch.load(f"{args.store_root}/{args.store_name}/ckpt.best.pth.tar")
    model.load_state_dict(best['state_dict'])
    print(f"Loaded best model: step {best['step']} (tau {best['fbmc_tau']:.5f}), best val loss {best['best_loss']:.4f}")
    test_loss_mse, test_loss_l1, test_loss_gmean, mean_MSE, mean_L1 = validate(test_loader, model,
                                                                               train_labels=train_labels, prefix='Test')
    save_test_metrics('after', step=best['step'], stopped_at=step, fbmc_tau=best['fbmc_tau'])
    print(f"Test loss: bMSE [{mean_MSE:.4f}], bMAE [{mean_L1:.4f}], MSE [{test_loss_mse:.4f}], "
          f"L1 [{test_loss_l1:.4f}], G-Mean [{test_loss_gmean:.4f}]")
    for split, loader in dump_loaders.items():
        dump_predictions(loader, model, f'{split}_after.csv')
    try:   # feature-space age (nearest train-age centroid) before (= teacher) / after, for plot_bias.py
        train_eval_loader = DataLoader(
            IMDBWIKI(data_dir=args.data_dir, df=df_train, img_size=args.img_size, split='val'),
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
    print_test_comparison()
    print("Done")


@torch.no_grad()
def load_or_fit_pca(teacher, loader, k):
    """PCA of the teacher (pretrained model) features of the clean training images (eval transform). It only depends
    on the checkpoint and the dataset, so it is fitted once and cached next to the checkpoint as
    fbmc_pca_<dataset>.pt (mean, all components sorted by explained variance, eigenvalues); returns (mean, top-k)."""
    path = os.path.join(os.path.dirname(os.path.abspath(args.pretrained)), f'fbmc_pca_{args.dataset}.pt')
    if os.path.isfile(path):
        pca = torch.load(path, map_location='cpu')
        print(f'===> Loaded PCA ({pca["n"]} train images) from {path}')
    else:
        print(f'===> Fitting PCA on the teacher features of the clean training images -> {path}')
        teacher.eval()
        n, s1, s2 = 0, None, None
        for inputs, _, _ in tqdm(loader):
            f = teacher(inputs.cuda(non_blocking=True))[1].double()
            s1 = f.sum(0) if s1 is None else s1 + f.sum(0)
            s2 = f.T @ f if s2 is None else s2 + f.T @ f
            n += f.size(0)
        mean = s1 / n
        cov = (s2 - n * torch.outer(mean, mean)) / (n - 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        order = torch.argsort(eigvals, descending=True)
        pca = {'mean': mean.float().cpu(), 'components': eigvecs[:, order].float().cpu(),
               'eigvals': eigvals[order].clamp_min(0).float().cpu(), 'n': n, 'pretrained': args.pretrained}
        tmp = f'{path}.{os.getpid()}.tmp'   # atomic: parallel runs on the same checkpoint may fit it at once
        torch.save(pca, tmp)
        os.replace(tmp, path)
    k = k if k > 0 else pca['components'].size(1)   # 0: every component (rotation only, distances unchanged)
    assert k <= pca['components'].size(1), f"--fbmc_pca {k} > feature dim {pca['components'].size(1)}"
    ratio = (pca['eigvals'][:k].sum() / pca['eigvals'].sum()).item()
    print(f'===> FBMC on the top {k} principal components ({100 * ratio:.1f}% of the variance)')
    return pca['mean'], pca['components'][:, :k]


def ssa_weighted(projection, w):
    """SSA dimension weights (Adachi et al., ICLR 2025, Eq. 5): alpha_d = 1 + |w^T v_d| for the unit principal
    directions v_d (columns of the components). Folded into the projection: the columns are scaled by sqrt(alpha_d)
    for the squared L2 distance (sum_d alpha_d delta_d^2) or by alpha_d for L1 (sum_d alpha_d |delta_d|).
    The weights are saved as fbmc_alpha.csv in the run folder."""
    mean, comps = projection
    alpha = 1. + (w @ comps).abs()
    scale = alpha.sqrt() if args.fbmc_dist == 'l2' else alpha
    top = torch.argsort(alpha, descending=True)[:5].tolist()
    print(f'===> SSA component weights over {alpha.numel()} components: min {alpha.min():.4f}, mean {alpha.mean():.4f}, '
          f'max {alpha.max():.4f}; largest at components {top}; |w| = {w.norm():.4f}')
    pd.DataFrame({'component': range(alpha.numel()), 'alpha': alpha.numpy()}).to_csv(
        os.path.join(args.store_root, args.store_name, 'fbmc_alpha.csv'), index=False)
    return mean, comps * scale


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


def bn_eval(model):
    """Training mode, but every BN layer in eval mode: the running statistics stay those of the pretrained model."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def cycle(loader):
    """Endless batches: a new pass over the loader (new shuffle) whenever one ends."""
    while True:
        for batch in loader:
            yield batch


def train_adapt(batches, n_steps, model, teacher, optimizer, step0, total, fbmc):
    """Stage 1, n_steps steps: FBMC between the student features of A(x) and the frozen teacher features of x."""
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    losses = AverageMeter('Loss (FBMC)', ':.4f')
    tau_meter = AverageMeter('Tau', ':.5f')
    progress = ProgressMeter(n_steps, [batch_time, data_time, losses, tau_meter],
                             prefix=f"Adapt steps {step0}-{step0 + n_steps}/{total}: ")
    bn_eval(model)
    student = nn.DataParallel(WithFeatures(model.module))   # shares the parameters of model
    end = time.time()
    for idx in range(n_steps):
        inputs, inputs_aug, _, _ = next(batches)
        data_time.update(time.time() - end)
        inputs, inputs_aug = inputs.cuda(non_blocking=True), inputs_aug.cuda(non_blocking=True)
        with torch.no_grad():
            _, feat_clean = teacher(inputs)                   # z^c = f0(x), frozen teacher
        _, feat_aug = student(inputs_aug)                     # z^a = f(A(x))
        loss = fbmc(feat_aug, feat_clean)
        assert not (np.isnan(loss.item()) or loss.item() > 1e6), f"Loss explosion: {loss.item()}"
        losses.update(loss.item(), inputs.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        tau_meter.update(fbmc.tau)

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
    names = {'before': 'pretrained', 'after': 'FBMC (best val step)'}
    table = pd.DataFrame([{name: r[key] for key, name in COMPARE_COLS} for r in TEST_ROWS],
                         index=[names.get(r['stage'], r['stage']) for r in TEST_ROWS])
    stages = {r['stage']: name for r, name in zip(TEST_ROWS, table.index)}
    if 'after' in stages and 'before' in stages:
        table.loc['diff: FBMC - pretrained'] = table.loc[stages['after']] - table.loc[stages['before']]
    extra = ', '.join(f"{r['stage']}: " + ', '.join(f'{k} {r[k]:.5g}' if isinstance(r[k], float) else f'{k} {r[k]}'
                                                     for k in ('step', 'stopped_at', 'fbmc_tau') if k in r)
                      for r in TEST_ROWS if any(k in r for k in ('step', 'stopped_at', 'fbmc_tau')))
    print('=' * 120)
    print('Test results: pretrained vs FBMC (lower is better; diff < 0 = FBMC better)')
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
