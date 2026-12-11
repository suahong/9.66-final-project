#!/bin/bash
#SBATCH --job-name=bag-llm
#SBATCH --partition=ou_bcs_low
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2%1
#SBATCH --output=llm-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

# Initialize the working Engaging Conda environment in a noninteractive shell.
module load miniforge/26.7.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate project966

# Public Qwen models do not require authentication; ignore expired shared tokens.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

# Respect the cache location exported at submission, or use personal scratch.
export HF_HOME="${HF_HOME:-$HOME/orcd/scratch/huggingface}"
mkdir -p "$HF_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
echo "Python: $(command -v python)"
python --version
echo "HF_HOME: $HF_HOME"

models=(small medium large)
model="${models[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi
# Optional extra arguments passed to sbatch, e.g. --local-files-only
srun python -u run_llm.py --model "$model" "$@"
