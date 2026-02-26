#!/bin/bash
# shellcheck disable=SC2155

#SBATCH --job-name=02_obj_dino
#SBATCH --output=/home/rothermm/object_erasure/logs/%x_%j.out
#SBATCH --error=/home/rothermm/object_erasure/logs/%x_%j.err
#SBATCH --time=36:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100_80gb:1

set -euo pipefail

PROJECT_ROOT="/home/rothermm/object_erasure"
LOG_DIR="/home/rothermm/object_erasure/logs"
mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

echo "==== Job start ===="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Job: ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"

module purge
module load cuda
module load miniconda

# Conda activate hooks may reference unset vars (e.g., MKL_INTERFACE_LAYER).
set +u
source "${CONDA_ROOT}/bin/activate"
eval "$(conda shell.bash hook)"
conda activate objerase_nsd
set -u
echo "Activated Conda environment: $(which python)"

overall_status=0
python -u scripts/extraction.py --mode dino --split all --dino-backend transformers --dino-model facebook/dinov2-giant --dino-batch-size 1 \
  2>&1 | tee "$LOG_DIR/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" || overall_status=$?

echo "==== Job end: $(date), status=${overall_status} ===="
exit "${overall_status}"
