#!/bin/bash
set -euo pipefail

PROJECT_ROOT="/home/rothermm/object_erasure"
LOG_DIR="/home/rothermm/object_erasure/logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT/slurm"

jid1=$(sbatch extract_clip.slurm | awk '{print $4}')
echo "Submitted extract_clip: $jid1"

jid2=$(sbatch extract_dino.slurm | awk '{print $4}')
echo "Submitted extract_dino: $jid2"

jid3=$(sbatch --dependency=afterok:${jid1}:${jid2} train_decoder_ridge.slurm | awk '{print $4}')
echo "Submitted train_decoder_ridge: $jid3"

# jid4=$(sbatch --dependency=afterok:${jid3} train_decoder_mlp.slurm | awk '{print $4}')
# echo "Submitted train_decoder_mlp: $jid4"

jid5=$(sbatch --dependency=afterok:${jid3} reconstruct.slurm | awk '{print $4}')
echo "Submitted reconstruct: $jid5"

jid6=$(sbatch --dependency=afterok:${jid5} inpaint.slurm | awk '{print $4}')
echo "Submitted inpaint: $jid6"

jid7=$(sbatch --dependency=afterok:${jid1}:${jid2} train_encoder.slurm | awk '{print $4}')
echo "Submitted train_encoder: $jid7"

jid8=$(sbatch --dependency=afterok:${jid6}:${jid7} analyze.slurm | awk '{print $4}')
echo "Submitted analyze: $jid8"

echo "Pipeline submitted successfully. Final job: $jid8"
