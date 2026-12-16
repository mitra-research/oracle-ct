#!/bin/bash
# Submit all 4 attention map visualization jobs in parallel.
# Each job gets its own A6000 GPU on node001.
# Usage: bash submit_all.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUB="$SCRIPT_DIR/slurm_attn.sub"

echo "Submitting 4 parallel attention map jobs..."
echo ""

for MODEL in dinov3 dinov3_unary pillar_masked pillar_unary; do
    JOB_ID=$(sbatch \
        --job-name="attn_${MODEL}" \
        --export=ALL,ATTN_MODEL=${MODEL} \
        "$SUB" | awk '{print $NF}')
    echo "  ${MODEL:25}  job=${JOB_ID}"
done

echo ""
echo "Monitor: squeue -u $USER"
echo "Logs:    /home/ld258/ipredict/slurm_logs/oracle-ct/"
