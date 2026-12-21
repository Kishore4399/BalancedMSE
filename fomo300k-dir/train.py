"""FOMO300K-DIR (3D T1w MRI, brain age): training / head retraining (RRT, Balanced MSE, SQINV, LDS, FDS) of the
3D ResNet-18 of RankSim fomo300k-dir, same options as ../agedb-dir/train.py. Typical use: retrain the regressor of a
pretrained source model (--pretrained <RankSim fomo300k-dir run>/ckpt.best.pth.tar --retrain fc, Balanced MSE with
--bmse --imp bni). Data: the preprocessed .npy cache (--data_dir) and the split CSV (--csv_path; the data_split.csv of
the pretraining run is used instead when --pretrained lies in a run made with --calib_frac). --amp: bf16 / fp16.
"""
import time
import argparse
import logging
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
from scipy.stats import gmean

import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tensorboard_logger import Logger

from torch.nn.modules.batchnorm import _BatchNorm

from resnet import resnet18_3d
from loss import *
from datasets import FOMO300K, FOMO300KAugMixTrain, read_split_csv, make_augmix
from augmix3d_ops import OP_SETS
from utils import *
from balanaced_mse import *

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
                    help='minimum(starting) bucket for FDS, 3 for FOMO300K (as AgeDB)')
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
parser.add_argument('--retrain', type=str, default='none', choices=['none', 'fc', 'bnfc', 'all'],
                    help='which params get gradients when retraining from --pretrained: fc / BN affine + fc / all '
                         '(BN running stats are frozen in all modes)')
parser.add_argument('--retrain_split', type=str, default='train', choices=['train', 'val', 'calib'],
                    help='which split of the csv to retrain on')
parser.add_argument('--balance', type=str, default='none', choices=['none', 'sampler', 'subset'],
                    help='label-balanced retraining: sampler = balanced minibatches (inverse age frequency, '
                         'with replacement); subset = DFR-style downsampling to at most --subset_per_bin per age')
parser.add_argument('--subset_per_bin', type=int, default=None, help='max samples per age for --balance subset')
parser.add_argument('--seed', type=int, default=0,
                    help='seed for --balance subset and for halving val (--retrain_split val)')
# AugMix-ed training inputs (e.g. retraining the head on top of an FBMC-adapted backbone, which saw A(x))
parser.add_argument('--augmix', action='store_true', default=False,
                    help='train on AugMix-ed volumes A(x) (source augmentation x, then 3D AugMix) instead of x')
parser.add_argument('--aug_ops', type=str, default='mri', choices=sorted(OP_SETS), help='3D AugMix operation set')
parser.add_argument('--aug_rotate', type=float, default=0., help='3D AugMix: max rotation (degrees per axis) '
                    'applied once before the chains')
parser.add_argument('--aug_width', type=int, default=1, help='AugMix: number of chains')
parser.add_argument('--aug_depth', type=int, default=3, help='AugMix: operations per chain')
parser.add_argument('--aug_alpha', type=float, default=2., help='AugMix: Dirichlet / Beta parameter')
parser.add_argument('--aug_severity', type=int, default=1, help='AugMix: operation severity')

# training/optimization related
parser.add_argument('--dataset', type=str, default='fomo300k', choices=['fomo300k'], help='dataset name')
parser.add_argument('--data_dir', type=str,
                    default='/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/FOMO300K/npy_96x96x96',
                    help='root of the preprocessed volumes (data/preprocess_fomo300k.py --out_dir); csv "path" is '
                         'relative to it')
parser.add_argument('--csv_path', type=str, default='./data/fomo300k.csv',
                    help='split CSV (data/create_fomo300k_split.py); replaced by the data_split.csv of the '
                         'pretraining run when there is one')
parser.add_argument('--model', type=str, default='resnet18_3d', choices=['resnet18_3d'], help='model name')
parser.add_argument('--amp', action='store_true', default=False, help='mixed precision (bf16 if supported, else fp16)')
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
parser.add_argument('--batch_size', type=int, default=64, help='batch size')
parser.add_argument('--print_freq', type=int, default=10, help='logging frequency')
parser.add_argument('--workers', type=int, default=16, help='number of workers used in data loading')
# checkpoints
parser.add_argument('--resume', type=str, default='', help='checkpoint file path to resume training')
parser.add_argument('--pretrained', type=str, default='', help='checkpoint file path to load backbone weights')
parser.add_argument('--evaluate', action='store_true', help='evaluate only flag')

parser.set_defaults(augment=True)
args, unknown = parser.parse_known_args()

args.start_epoch, args.best_loss = 0, 1e5
AMP_DTYPE, SCALER = None, None   # set in main() when --amp
if args.retrain_fc and args.retrain == 'none':
    args.retrain = 'fc'
assert args.retrain == 'none' or args.pretrained, '--retrain requires --pretrained'
assert args.balance != 'subset' or args.subset_per_bin, '--balance subset requires --subset_per_bin'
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
    args.store_name += (f'_retrain_{args.retrain}_{args.retrain_split}'
                        + (f'half-seed{args.seed}' if args.retrain_split == 'val' else '') + f'_bal-{args.balance}')
    if args.balance == 'subset':
        args.store_name += f'{args.subset_per_bin}_seed{args.seed}'
if args.augmix:
    args.store_name += (f'_augmix-{args.aug_ops}-w{args.aug_width}-d{args.aug_depth}-a{args.aug_alpha}-s{args.aug_severity}'
                        + (f'-r{args.aug_rotate:g}' if args.aug_rotate > 0 else ''))
if args.bmse:
    args.store_name += f'_{args.imp}_{args.init_noise_sigma}_{args.sigma_lr}'
    if args.imp == 'gai':
        args.store_name += f'_{args.gmm[:-4]}'
if args.balanced_metric:
    args.store_name += f'_balanced_metric'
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


def autocast():
    return torch.autocast('cuda', dtype=AMP_DTYPE or torch.float16, enabled=AMP_DTYPE is not None)


def make_loader(dataset, shuffle=False, sampler=None):
    """3D volumes: keep the workers alive and prefetch several batches per worker."""
    kw = dict(num_workers=args.workers, pin_memory=True, drop_last=False)
    if args.workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle and sampler is None, sampler=sampler, **kw)


def main():
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    # Data
    print('=====> Preparing data...')
    df = read_split_csv(args.csv_path, args.pretrained)
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    train_labels = df_train['age']  # many/medium/few-shot groups are always defined by the original train split
    df_calib = df[df['split'] == 'calib']
    df_retrain = df[df['split'] == args.retrain_split]
    assert len(df_retrain), f"split '{args.retrain_split}' not found in the split CSV"
    df_select = df_val   # model selection
    if args.retrain_split == 'val':   # one half of val retrains, the other half selects the model
        df_retrain, df_select = halve_by_age(df_val, args.seed)
        print(f"Val split halved per age (seed {args.seed}): {len(df_retrain)} images retrain, {len(df_select)} images "
              f"select the model")
    if args.balance == 'subset':  # DFR-style: downsample each age to at most subset_per_bin samples
        df_retrain = df_retrain.sample(frac=1, random_state=args.seed)
        df_retrain = df_retrain[df_retrain.groupby(df_retrain['age'].astype(int)).cumcount() < args.subset_per_bin]
    print(f"Retrain split: {args.retrain_split} ({len(df_retrain)} samples), balance: {args.balance}")

    # split='train' only selects the (unchanged) source augmentation of the pretraining
    train_kw = dict(data_dir=args.data_dir, df=df_retrain, split='train', reweight=args.reweight, lds=args.lds,
                    lds_kernel=args.lds_kernel, lds_ks=args.lds_ks, lds_sigma=args.lds_sigma)
    if args.augmix:
        augmix = make_augmix(args)
        print(f"Training inputs: AugMix-ed volumes, {augmix}")
        train_dataset = FOMO300KAugMixTrain(augmix=augmix, **train_kw)
    else:
        train_dataset = FOMO300K(**train_kw)
    val_dataset = FOMO300K(data_dir=args.data_dir, df=df_val, split='val')
    test_dataset = FOMO300K(data_dir=args.data_dir, df=df_test, split='test')

    sampler = None
    if args.balance == 'sampler':  # balanced minibatches: each age equally likely
        ages = df_retrain['age'].astype(int).values
        counts = pd.Series(ages).value_counts()
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(1. / counts[ages].values, dtype=torch.double), num_samples=len(ages), replacement=True)
    train_loader = make_loader(train_dataset, shuffle=True, sampler=sampler)
    val_loader = make_loader(val_dataset)
    # model selection: the selection half of val (--retrain_split val) or the whole val split
    select_loader = val_loader if args.retrain_split != 'val' else \
        make_loader(FOMO300K(data_dir=args.data_dir, df=df_select, split='val'))
    test_loader = make_loader(test_dataset)
    dump_loaders = {'val': val_loader, 'test': test_loader}  # for {split}_before.csv / {split}_after.csv
    if len(df_calib):   # split 'eval': no augmentation (FOMO300K split 'calib' would augment)
        dump_loaders['calib'] = make_loader(FOMO300K(data_dir=args.data_dir, df=df_calib, split='eval'))
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")
    print(f"Test data size: {len(test_dataset)}")

    # Model
    print('=====> Building model...')
    model = resnet18_3d(fds=args.fds, bucket_num=args.bucket_num, bucket_start=args.bucket_start,
                        start_update=args.start_update, start_smooth=args.start_smooth,
                        kernel=args.fds_kernel, ks=args.fds_ks, sigma=args.fds_sigma, momentum=args.fds_mmt)
    model = torch.nn.DataParallel(model).cuda()
    global AMP_DTYPE, SCALER
    if args.amp:
        AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        SCALER = torch.cuda.amp.GradScaler() if AMP_DTYPE == torch.float16 else None
        print(f"===> Mixed precision: {AMP_DTYPE}")

    # evaluate only
    if args.evaluate:
        assert args.resume, 'Specify a trained model using [args.resume]'
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        print(f"===> Checkpoint '{args.resume}' loaded (epoch [{checkpoint['epoch']}]), testing...")
        validate(test_loader, model, train_labels=train_labels, prefix='Test')
        return

    if args.retrain in ('fc', 'bnfc'):
        print(f'===> Retrain [{args.retrain}] only!')
        for name, param in model.module.named_parameters():
            param.requires_grad = name.startswith('linear.')
        if args.retrain == 'bnfc':
            for m in model.module.modules():
                if isinstance(m, _BatchNorm):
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
        # as before: the regressor is not taken from the pretrained ckpt but re-initialized
        model.module.linear.reset_parameters()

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

    for epoch in range(args.start_epoch, args.epoch):
        adjust_learning_rate(optimizer, epoch, args)
        train_loss = train(train_loader, model, optimizer, epoch, criterion)
        val_loss_mse, val_loss_l1, val_loss_gmean, mean_MSE, mean_L1 = validate(select_loader, model,
                                                                                train_labels=train_labels)

        loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
        if args.balanced_metric:
            loss_metric = mean_MSE if args.loss == 'mse' else mean_L1
        is_best = loss_metric < args.best_loss
        args.best_loss = min(loss_metric, args.best_loss)
        print(f"Best {'L1' if 'l1' in args.loss else 'MSE'} Loss: {args.best_loss:.3f}")
        save_checkpoint(args, {
            'epoch': epoch + 1,
            'model': args.model,
            'best_loss': args.best_loss,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, is_best)
        print(f"Epoch #{epoch}: Train loss [{train_loss:.4f}]; "
              f"Val loss: MSE [{val_loss_mse:.4f}], L1 [{val_loss_l1:.4f}], G-Mean [{val_loss_gmean:.4f}]")

        tb_logger.log_value('train_loss', train_loss, epoch)
        tb_logger.log_value('val_loss_mse', val_loss_mse, epoch)
        tb_logger.log_value('val_loss_l1', val_loss_l1, epoch)
        tb_logger.log_value('val_loss_gmean', val_loss_gmean, epoch)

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


def dump_predictions(loader, model, filename):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for inputs, targets, _ in loader:
            with autocast():
                outputs = model(inputs.cuda(non_blocking=True))
            preds.append(outputs.float().cpu().numpy().reshape(-1))
            labels.append(targets.numpy().reshape(-1))
    path = os.path.join(args.store_root, args.store_name, filename)
    pd.DataFrame({'y_pred': np.concatenate(preds), 'y_true': np.concatenate(labels)}).to_csv(path, index=False)
    print(f'===> Saved predictions: {path}')


def halve_by_age(df, seed):
    """Split df in two halves per integer age (shuffled with seed): (training half, model-selection half); an age
    with an odd count gives the extra image to the training half."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _, g in df.groupby(df['age'].round().astype(int)):
        idx = rng.permutation(g.index.to_numpy())
        k = (len(idx) + 1) // 2
        first.extend(idx[:k])
        second.extend(idx[k:])
    return df.loc[sorted(first)], df.loc[sorted(second)]


def train(train_loader, model, optimizer, epoch, criterion):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    if args.bmse:
        losses = AverageMeter(f'Loss ({args.imp.upper()})', ':.3f')
    else:
        losses = AverageMeter(f'Loss ({args.loss.upper()})', ':.3f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses],
        prefix="Epoch: [{}]".format(epoch)
    )

    if args.bmse:
        noise_var = AverageMeter('Noise Var', ':.5f')
        l2 = AverageMeter('L2', ':.5f')
        progress = ProgressMeter(
            len(train_loader),
            [batch_time, data_time, losses, noise_var, l2],
            prefix="Epoch: [{}]".format(epoch)
        )

    model.train()
    if args.retrain != 'none':  # retraining: BN running stats stay as pretrained (BN layers in eval mode)
        for m in model.modules():
            if isinstance(m, _BatchNorm):
                m.eval()
    end = time.time()
    for idx, (inputs, targets, weights) in enumerate(train_loader):
        data_time.update(time.time() - end)
        inputs, targets, weights = \
            inputs.cuda(non_blocking=True), targets.cuda(non_blocking=True), weights.cuda(non_blocking=True)
        with autocast():
            if args.fds:
                outputs, _ = model(inputs, targets, epoch)
            else:
                outputs = model(inputs, targets, epoch)
        outputs = outputs.float()
        if args.bmse:
            loss = criterion(outputs, targets)
        else:
            loss = criterion(outputs, targets, weights)
        assert not (np.isnan(loss.item()) or loss.item() > 1e6), f"Loss explosion: {loss.item()}"

        losses.update(loss.item(), inputs.size(0))

        if args.bmse:
            noise_var.update(criterion.noise_sigma.item() ** 2)
            l2.update(F.mse_loss(outputs, targets).item())

        optimizer.zero_grad()
        if SCALER is not None:
            SCALER.scale(loss).backward()
            SCALER.step(optimizer)
            SCALER.update()
        else:
            loss.backward()
            optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        if idx % args.print_freq == 0:
            progress.display(idx)

    if args.fds and epoch >= args.start_update:
        print(f"Create Epoch [{epoch}] features of all training data...")
        encodings, labels = [], []
        with torch.no_grad():
            for (inputs, targets, _) in tqdm(train_loader):
                inputs = inputs.cuda(non_blocking=True)
                with autocast():
                    outputs, feature = model(inputs, targets, epoch)
                encodings.extend(feature.data.float().view(feature.size(0), -1).cpu().numpy())
                labels.extend(targets.data.view(-1).cpu().numpy())

        encodings, labels = torch.from_numpy(np.vstack(encodings)).cuda(), torch.from_numpy(np.hstack(labels)).cuda()
        model.module.FDS.update_last_epoch_stats(epoch)
        model.module.FDS.update_running_stats(encodings, labels, epoch)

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
            with autocast():
                outputs = model(inputs)
            outputs = outputs.float()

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
