########################################################################################
# One-off cache for FOMO300K: NIfTI (.nii.gz) -> fixed-size float16 .npy, so training never
# decompresses / resamples a NIfTI again (the main cost of loading 3D MRI).
#
# Per volume:
#   1. load with nibabel and reorient to the closest canonical orientation (RAS), so axis 0 is
#      always left-right (used by the left-right flip augmentation);
#   2. resample the WHOLE volume to --target_shape with trilinear interpolation (no per-subject
#      cropping, so relative head/brain size, which carries age information, is preserved).
#      Default 96x96x96 (for a 1 mm MNI volume, 182x218x182, about 1.9 x 2.3 x 1.9 mm, i.e. anterior-posterior
#      slightly compressed); only valid if all scans are in the same space (check with --inspect);
#   3. intensity normalisation: clip to [0, p99.5] of the foreground (voxels > 0) and z-score with the
#      foreground mean/std; background stays 0;
#   4. save as float16 <out_dir>/npy/<file name>.npy (~1.8 MB for 96x96x96).
# Train with:  python train.py --data_dir <out_dir> --csv_path data/fomo300k.csv
#
# Usage (from fomo300k-dir/):
#   python data/preprocess_fomo300k.py --inspect 50      # shapes / spacings of 50 random scans
#   python data/preprocess_fomo300k.py --out_dir /path/to/FOMO300K_npy --workers 32
# Already written files are skipped, so the job can be restarted / split with --shard i --num_shards n.
########################################################################################
import os
import argparse
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

TARGET_SHAPE = None


def load_canonical(path):
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    return data, img.header.get_zooms()[:3]


def resize(volume, shape):
    if tuple(volume.shape) == tuple(shape):
        return volume
    from scipy.ndimage import zoom
    factors = [t / s for t, s in zip(shape, volume.shape)]
    out = zoom(volume, factors, order=1)
    # zoom can be off by one voxel because of rounding
    out = out[:shape[0], :shape[1], :shape[2]]
    pad = [(0, t - s) for t, s in zip(shape, out.shape)]
    return np.pad(out, pad) if any(p[1] for p in pad) else out


def normalize(volume):
    volume = np.nan_to_num(volume, copy=False)
    fg = volume > 0
    if fg.sum() < 100:
        return np.zeros_like(volume)
    hi = np.percentile(volume[fg], 99.5)
    volume = np.clip(volume, 0, hi)
    fg = volume > 0
    vals = volume[fg]
    out = np.zeros_like(volume)
    out[fg] = (vals - vals.mean()) / (vals.std() + 1e-8)
    return out


def process(job):
    src, dst = job
    if os.path.exists(dst):
        return 'skip'
    try:
        vol, _ = load_canonical(src)
        vol = normalize(resize(vol, TARGET_SHAPE)).astype(np.float16)
        tmp = dst + '.tmp.npy'
        np.save(tmp, vol)
        os.replace(tmp, dst)          # atomic: a killed job never leaves a half-written file
        return 'ok'
    except Exception as e:  # noqa
        return f'error {src}: {e}'


def init(shape):
    global TARGET_SHAPE
    TARGET_SHAPE = tuple(shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='data/fomo300k.csv')
    parser.add_argument('--out_dir', default='/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/FOMO300K/npy_96x96x96')
    parser.add_argument('--target_shape', type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--inspect', type=int, default=0, help='only print shapes/spacings of N random scans')
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.inspect:
        shapes, zooms = Counter(), Counter()
        for p in df['image_path'].sample(n=min(args.inspect, len(df)), random_state=0):
            v, z = load_canonical(p)
            shapes[v.shape] += 1
            zooms[tuple(round(float(x), 2) for x in z)] += 1
        print('shapes (RAS):', shapes.most_common(10))
        print('voxel sizes :', zooms.most_common(10))
        return

    os.makedirs(os.path.join(args.out_dir, 'npy'), exist_ok=True)
    jobs = [(src, os.path.join(args.out_dir, rel)) for src, rel in zip(df['image_path'], df['path'])]
    jobs = jobs[args.shard::args.num_shards]
    print(f'{len(jobs)} volumes -> {args.out_dir} at shape {tuple(args.target_shape)}')

    counts = Counter()
    with Pool(args.workers, initializer=init, initargs=(args.target_shape,)) as pool:
        for i, res in enumerate(pool.imap_unordered(process, jobs, chunksize=4)):
            counts[res.split(' ')[0]] += 1
            if res.startswith('error'):
                print(res, flush=True)
            if (i + 1) % 1000 == 0:
                print(f'{i + 1}/{len(jobs)} {dict(counts)}', flush=True)
    print('done', dict(counts))


if __name__ == '__main__':
    main()
