#!/bin/bash
# Submit all 12 Pillar inference jobs: 4 models x (merlin, duke, amos)

RUNS=/scratch/railabs/ld258/output/ct_triage/oracle-ct/runs
SUB=/home/ld258/ipredict/oracle-ct/oracle_ct/scripts/slurm_infer_single.sub

declare -A CKPTS=(
    [pillar_gap]="$RUNS/OracleCT_Pillar_GAP/2026-03-03_09-51-47_seed25/checkpoints/pillar_gap_best_macro_auc0.8078.pt"
    [pillar_unary_attn]="$RUNS/OracleCT_Pillar_UnaryAttnPool/2026-03-06_13-57-37_seed25/checkpoints/pillar_unary_attn_pool_best_macro_auc0.8528.pt"
    [pillar_masked_attn]="$RUNS/OracleCT_Pillar_MaskedAttn/2026-03-02_11-45-00_seed25/checkpoints/pillar_masked_attn_best_macro_auc0.8627.pt"
    [pillar_masked_attn_scalar]="$RUNS/OracleCT_Pillar_MaskedAttnScalar/2026-03-06_13-57-55_seed25/checkpoints/pillar_masked_attn_scalar_best_macro_auc0.8628.pt"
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
echo "12 Pillar jobs submitted. Monitor with: squeue -u ld258"
