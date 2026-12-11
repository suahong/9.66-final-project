#!/bin/bash
#SBATCH --job-name=bag-llm
#SBATCH --partition=ou_bcs_low
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2%1
#SBATCH --output=llm-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

models=(small medium large)
model="${models[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi
# Optional extra arguments passed to sbatch, e.g. --local-files-only
srun python -u run_llm.py --model "$model" "$@"
