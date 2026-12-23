#!/bin/bash
#SBATCH --job-name=MicroSegAPT
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
set -euo pipefail
# Activate your CUDA PyTorch environment before submission.
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m microsegapt evaluate --output "outputs/job_${SLURM_JOB_ID}" --device cuda
