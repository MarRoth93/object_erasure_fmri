#!/bin/bash
# shellcheck disable=SC2155

#SBATCH --job-name=05_obj_recon
#SBATCH --output=/home/rothermm/object_erasure/logs/%x_%j.out
#SBATCH --error=/home/rothermm/object_erasure/logs/%x_%j.err
#SBATCH --time=20:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --array=0-99%10

set -euo pipefail

PROJECT_ROOT="/home/rothermm/object_erasure"
LOG_DIR="/home/rothermm/object_erasure/logs"
mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

echo "==== Job start ===="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Job: ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo "Array task: ${SLURM_ARRAY_TASK_ID:-N/A}"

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

sample_idx="${SLURM_ARRAY_TASK_ID:-0}"

overall_status=0
python scripts/generate.py --action reconstruct --sample-index "$sample_idx" \
  2>&1 | tee "$LOG_DIR/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" || overall_status=$?

echo "==== Job end: $(date), status=${overall_status} ===="
exit "${overall_status}"
