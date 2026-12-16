#!/bin/bash
# Submit only the missing inference jobs (12 total)
#
# Missing:
#   DINOv3 MaskedUnaryAttnScalar   x merlin, amos
#   ResNet3D MaskedUnaryAttnScalar x merlin, amos
#   Pillar GAP                     x merlin, amos
#   Pillar UnaryAttnPool           x merlin, amos
#   Pillar MaskedAttn              x merlin, amos
#   Pillar MaskedAttnScalar        x merlin, amos

RUNS=/scratch/railabs/ld258/output/ct_triage/oracle-ct/runs
SUB=/home/ld258/ipredict/oracle-ct/oracle_ct/scripts/slurm_infer_single.sub

submit() {
    local EXPERIMENT=$1
    local CHECKPOINT=$2
    local DATASET=$3
    echo "Submitting: $EXPERIMENT x $DATASET"
    EXPERIMENT=$EXPERIMENT CHECKPOINT=$CHECKPOINT DATASET=$DATASET sbatch $SUB
}

# DINOv3 MaskedUnaryAttnScalar
CKPT="$RUNS/OracleCT_DINOv3_MaskedUnaryAttnScalar/2026-02-27_19-31-58_seed25/checkpoints/masked_unary_attn_scalar_best_macro_auc0.8607.pt"
submit dinov3_masked_unary_attn_scalar $CKPT merlin
submit dinov3_masked_unary_attn_scalar $CKPT amos

# ResNet3D MaskedUnaryAttnScalar
CKPT="$RUNS/OracleCT_ResNet3D_MaskedUnaryAttnScalar/2026-03-01_13-22-45_seed25/checkpoints/resnet_masked_unary_attn_scalar_best_macro_auc0.8474.pt"
submit resnet3d_masked_unary_attn_scalar $CKPT merlin
submit resnet3d_masked_unary_attn_scalar $CKPT amos

# Pillar GAP
CKPT="$RUNS/OracleCT_Pillar_GAP/2026-03-03_09-51-47_seed25/checkpoints/pillar_gap_best_macro_auc0.8078.pt"
submit pillar_gap $CKPT merlin
submit pillar_gap $CKPT amos

# Pillar UnaryAttnPool
CKPT="$RUNS/OracleCT_Pillar_UnaryAttnPool/2026-03-06_13-57-37_seed25/checkpoints/pillar_unary_attn_pool_best_macro_auc0.8528.pt"
submit pillar_unary_attn $CKPT merlin
submit pillar_unary_attn $CKPT amos

# Pillar MaskedAttn
CKPT="$RUNS/OracleCT_Pillar_MaskedAttn/2026-03-02_11-45-00_seed25/checkpoints/pillar_masked_attn_best_macro_auc0.8627.pt"
submit pillar_masked_attn $CKPT merlin
submit pillar_masked_attn $CKPT amos

# Pillar MaskedAttnScalar
CKPT="$RUNS/OracleCT_Pillar_MaskedAttnScalar/2026-03-06_13-57-55_seed25/checkpoints/pillar_masked_attn_scalar_best_macro_auc0.8628.pt"
submit pillar_masked_attn_scalar $CKPT merlin
submit pillar_masked_attn_scalar $CKPT amos

echo ""
echo "12 missing jobs submitted. Monitor with: squeue -u ld258"
