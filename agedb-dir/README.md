# AgeDB-DIR

Same code as `imdb-wiki-dir` (incl. the `--retrain` / `--retrain_split` / `--balance` options and `train.sh`),
with AgeDB defaults: `--dataset agedb`, `--bucket_start 3`.

## Data

1. Download AgeDB from [here](https://ibug.doc.ic.ac.uk/resources/agedb/) (the zip password has to be requested
   from the AgeDB authors) and extract the images to `<data_dir>/AgeDB/`.
2. Put `data/agedb.csv` into `<data_dir>`. It is the standard AgeDB-DIR split from
   [imbalanced-regression](https://github.com/YyzHarry/imbalanced-regression/tree/main/agedb-dir)
   (12,208 train / 2,140 val / 2,140 test; identical to the file used by RankSim and Dist Loss).
   `data/create_agedb.py` and `data/preprocess_agedb.py` (also from imbalanced-regression, MIT license)
   regenerate it, but use the provided file to reproduce published numbers.

## Training

Stage 1 (base model), same defaults as DIR (Adam, lr 1e-3, 90 epochs, batch 256, lr x0.1 at epochs 60/80):
```bash
python train.py --data_dir <data_dir>
```

Stage 2 (retraining from a pretrained checkpoint), one Slurm array task per (checkpoint, mode):
```bash
DRY_RUN=1 bash train.sh 'agedb_resnet50_adam_l1_0.001_256_2*'
bash train.sh 'agedb_resnet50_adam_l1_0.001_256_2*'
```
`train.sh` uses BMC with lr 1e-4, batch 256 and **90 epochs** (note: unlike the 10-epoch IMDB-WIKI-DIR runs, the
default `--schedule 60 80` therefore lowers the lr to 1e-5 and 1e-6 during retraining).
Set `CKPT_ROOT` / `DATA_DIR` at the top of `train.sh` (or as environment variables) to your paths.
