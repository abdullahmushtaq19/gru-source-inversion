#!/bin/bash
#SBATCH --job-name=optuna-gru-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# Move to submission directory
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# -------------------------------
# Environment activation
# -------------------------------
# Uncomment one of these blocks if needed:
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate myenv
module load python

# -------------------------------
# CPU-only performance tuning
# -------------------------------
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-40}"

# Reserve a small number of CPUs for OS/runtime overhead.
if [ "$TOTAL_CPUS" -gt 8 ]; then
  RESERVED_CPUS=4
else
  RESERVED_CPUS=1
fi

USABLE_CPUS=$((TOTAL_CPUS - RESERVED_CPUS))
if [ "$USABLE_CPUS" -lt 1 ]; then
  USABLE_CPUS=1
fi

# Optuna: many workers, 1 thread each is usually fastest on CPU-only.
export CPU_THREADS_PER_TRIAL=1
export OPTUNA_WORKERS_OVERRIDE="$USABLE_CPUS"

# Step 5 final single-model training can use more intra-op threads.
export FINAL_TRAIN_THREADS="$USABLE_CPUS"

# Step 5 DataLoader workers (for in-memory tensors, moderate workers are best).
export FINAL_DATALOADER_WORKERS=6

# Prevent BLAS/OpenMP oversubscription inside each trial.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

# Optional knobs for quick experiments
# export PYTORCH_JIT=0
# export N_OPTUNA_TRIALS=50
# export N_OPTUNA_EPOCHS=100

echo "===== Runtime config ====="
echo "Host                 : $(hostname)"
echo "SLURM_CPUS_PER_TASK  : ${SLURM_CPUS_PER_TASK:-N/A}"
echo "TOTAL_CPUS           : $TOTAL_CPUS"
echo "USABLE_CPUS          : $USABLE_CPUS"
echo "OPTUNA_WORKERS       : $OPTUNA_WORKERS_OVERRIDE"
echo "CPU_THREADS_PER_TRIAL: $CPU_THREADS_PER_TRIAL"
echo "FINAL_TRAIN_THREADS  : $FINAL_TRAIN_THREADS"
echo "FINAL_DATALOADER_WORKERS: $FINAL_DATALOADER_WORKERS"
echo "=========================="

python -u search_hyperparameters.py
