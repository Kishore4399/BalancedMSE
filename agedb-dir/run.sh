CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=l1 LAMBDA_FBMC=100.0 FBMC_TAU=0.2 EPOCH=30 FBMC_PCA=128 EXTRA="--keep_head" \
      bash train_augmix2.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'

CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=l1 LAMBDA_FBMC=10.0 FBMC_TAU=0.2 EPOCH=30 FBMC_PCA=128 EXTRA="--keep_head" \
      bash train_augmix2.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'
    
CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=l1 LAMBDA_FBMC=1.0 FBMC_TAU=0.2 EPOCH=30 FBMC_PCA=128 EXTRA="--keep_head" \
      bash train_augmix2.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'
    
CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=l1 LAMBDA_FBMC=0.0 FBMC_TAU=0.2 EPOCH=30 FBMC_PCA=128 EXTRA="--keep_head" \
      bash train_augmix2.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'

CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=l1 LAMBDA_FBMC=1000.0 FBMC_TAU=0.2 EPOCH=30 FBMC_PCA=128 EXTRA="--keep_head" \
      bash train_augmix2.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'