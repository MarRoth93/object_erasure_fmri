#!/bin/bash
# shellcheck disable=SC2155

#SBATCH --job-name=03_obj_dec_ridge
#SBATCH --output=/home/rothermm/object_erasure/logs/%x_%j.out
#SBATCH --error=/home/rothermm/object_erasure/logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=196G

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
module load miniconda

# Conda activate hooks may reference unset vars (e.g., MKL_INTERFACE_LAYER).
set +u
source "${CONDA_ROOT}/bin/activate"
eval "$(conda shell.bash hook)"
conda activate objerase_nsd
set -u
echo "Activated Conda environment: $(which python)"

overall_status=0
python scripts/train_decoder.py --model ridge \
  2>&1 | tee "$LOG_DIR/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" || overall_status=$?

echo "==== Job end: $(date), status=${overall_status} ===="
exit "${overall_status}"
