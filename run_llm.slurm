#!/bin/bash
#SBATCH --job-name=bag-llm
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2%1
#SBATCH --output=llm-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

# Use the exact interpreter that passed the interactive smoke test.
# Module loading/conda activation in a batch shell can leave base Python first on PATH.
PYTHON_BIN="${PROJECT966_PYTHON:-$HOME/.conda/envs/project966/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing environment interpreter: $PYTHON_BIN" >&2
    echo "Set PROJECT966_PYTHON to the absolute path to your working Python." >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
export PATH="$(dirname "$PYTHON_BIN"):$PATH"

# Public Qwen models do not require authentication; ignore expired shared tokens.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

# Respect the cache location exported at submission, or use personal scratch.
export HF_HOME="${HF_HOME:-$HOME/orcd/scratch/huggingface}"
mkdir -p "$HF_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
echo "Python: $PYTHON_BIN"
"$PYTHON_BIN" --version
"$PYTHON_BIN" -c 'import sys, torch, transformers; assert sys.version_info[:2] == (3, 11), sys.version; print("torch:", torch.__version__, "transformers:", transformers.__version__)'
echo "HF_HOME: $HF_HOME"

models=(small medium large)
model="${models[$SLURM_ARRAY_TASK_ID]}"
nvidia-smi
# Optional extra arguments passed to sbatch, e.g. --local-files-only
srun "$PYTHON_BIN" -u run_llm.py --model "$model" "$@"
