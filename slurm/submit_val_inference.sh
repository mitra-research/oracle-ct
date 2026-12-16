#!/bin/bash
# Submit MERLIN val set inference for all 12 models (for threshold calibration)
# Saves val_predictions.csv alongside test_predictions.csv — no overwrite risk

RUNS=/scratch/railabs/ld258/output/ct_triage/oracle-ct/runs
SUB=/home/ld258/ipredict/oracle-ct/oracle_ct/scripts/slurm_infer_single.sub

declare -A CKPTS=(
    [dinov3_baseline_gap]="$RUNS/OracleCT_DINOv3_GAP/2026-02-28_06-53-52_seed25/checkpoints/gap_best_macro_auc0.8477.pt"
    [dinov3_unary_attn_pool]="$RUNS/OracleCT_DINOv3_UnaryAttnPool/2026-02-28_06-48-47_seed25/checkpoints/unary_attn_pool_best_macro_auc0.8496.pt"
    [dinov3_masked_unary_attn]="$RUNS/OracleCT_DINOv3_MaskedUnaryAttn/2026-02-27_19-38-13_seed25/checkpoints/masked_unary_attn_best_macro_auc0.8642.pt"
    [dinov3_masked_unary_attn_scalar]="$RUNS/OracleCT_DINOv3_MaskedUnaryAttnScalar/2026-02-27_19-31-58_seed25/checkpoints/masked_unary_attn_scalar_best_macro_auc0.8607.pt"
    [resnet3d_baseline_gap]="$RUNS/OracleCT_ResNet3D_GAP/2026-02-28_06-55-30_seed25/checkpoints/resnet_gap_best_macro_auc0.8356.pt"
    [resnet3d_unary_attn_pool]="$RUNS/OracleCT_ResNet3D_UnaryAttnPool/2026-02-28_08-03-59_seed25/checkpoints/resnet_unary_attn_pool_best_macro_auc0.8345.pt"
    [resnet3d_masked_unary_attn]="$RUNS/OracleCT_ResNet3D_MaskedUnaryAttn/2026-02-28_06-59-33_seed25/checkpoints/resnet_masked_unary_attn_best_macro_auc0.8545.pt"
    [resnet3d_masked_unary_attn_scalar]="$RUNS/OracleCT_ResNet3D_MaskedUnaryAttnScalar/2026-03-01_13-22-45_seed25/checkpoints/resnet_masked_unary_attn_scalar_best_macro_auc0.8474.pt"
    [pillar_gap]="$RUNS/OracleCT_Pillar_GAP/2026-03-03_09-51-47_seed25/checkpoints/pillar_gap_best_macro_auc0.8078.pt"
    [pillar_unary_attn]="$RUNS/OracleCT_Pillar_UnaryAttnPool/2026-03-06_13-57-37_seed25/checkpoints/pillar_unary_attn_pool_best_macro_auc0.8528.pt"
    [pillar_masked_attn]="$RUNS/OracleCT_Pillar_MaskedAttn/2026-03-02_11-45-00_seed25/checkpoints/pillar_masked_attn_best_macro_auc0.8627.pt"
    [pillar_masked_attn_scalar]="$RUNS/OracleCT_Pillar_MaskedAttnScalar/2026-03-06_13-57-55_seed25/checkpoints/pillar_masked_attn_scalar_best_macro_auc0.8628.pt"
)

for EXPERIMENT in "${!CKPTS[@]}"; do
    CHECKPOINT="${CKPTS[$EXPERIMENT]}"
    echo "Submitting val: $EXPERIMENT x merlin"
    EXPERIMENT=$EXPERIMENT \
    CHECKPOINT=$CHECKPOINT \
    DATASET=merlin \
    SPLIT=val \
    sbatch $SUB
done

echo ""
echo "12 val inference jobs submitted. Monitor with: squeue -u ld258"
