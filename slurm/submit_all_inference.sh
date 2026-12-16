#!/bin/bash
# Submit all 24 inference jobs (DINOv3 + ResNet3D) x (merlin, duke, amos)
# Run from anywhere: bash submit_all_inference.sh

RUNS=/scratch/railabs/ld258/output/ct_triage/oracle-ct/runs
SUB=/home/ld258/ipredict/oracle-ct/oracle_ct/scripts/slurm_infer_single.sub

mkdir -p /home/ld258/ipredict/slurm_logs/infer

declare -A CKPTS=(
    [dinov3_baseline_gap]="$RUNS/OracleCT_DINOv3_GAP/2026-02-28_06-53-52_seed25/checkpoints/gap_best_macro_auc0.8477.pt"
    [dinov3_unary_attn_pool]="$RUNS/OracleCT_DINOv3_UnaryAttnPool/2026-02-28_06-48-47_seed25/checkpoints/unary_attn_pool_best_macro_auc0.8496.pt"
    [dinov3_masked_unary_attn]="$RUNS/OracleCT_DINOv3_MaskedUnaryAttn/2026-02-27_19-38-13_seed25/checkpoints/masked_unary_attn_best_macro_auc0.8642.pt"
    [dinov3_masked_unary_attn_scalar]="$RUNS/OracleCT_DINOv3_MaskedUnaryAttnScalar/2026-02-27_19-31-58_seed25/checkpoints/masked_unary_attn_scalar_best_macro_auc0.8607.pt"
    [resnet3d_baseline_gap]="$RUNS/OracleCT_ResNet3D_GAP/2026-02-28_06-55-30_seed25/checkpoints/resnet_gap_best_macro_auc0.8356.pt"
    [resnet3d_unary_attn_pool]="$RUNS/OracleCT_ResNet3D_UnaryAttnPool/2026-02-28_08-03-59_seed25/checkpoints/resnet_unary_attn_pool_best_macro_auc0.8345.pt"
    [resnet3d_masked_unary_attn]="$RUNS/OracleCT_ResNet3D_MaskedUnaryAttn/2026-02-28_06-59-33_seed25/checkpoints/resnet_masked_unary_attn_best_macro_auc0.8545.pt"
    [resnet3d_masked_unary_attn_scalar]="$RUNS/OracleCT_ResNet3D_MaskedUnaryAttnScalar/2026-03-01_13-22-45_seed25/checkpoints/resnet_masked_unary_attn_scalar_best_macro_auc0.8474.pt"
)

DATASETS=(merlin duke amos)

for EXPERIMENT in "${!CKPTS[@]}"; do
    CHECKPOINT="${CKPTS[$EXPERIMENT]}"
    for DATASET in "${DATASETS[@]}"; do
        echo "Submitting: $EXPERIMENT x $DATASET"
        EXPERIMENT=$EXPERIMENT \
        CHECKPOINT=$CHECKPOINT \
        DATASET=$DATASET \
        sbatch $SUB
    done
done

echo ""
echo "All 24 jobs submitted. Monitor with: squeue -u ld258"
