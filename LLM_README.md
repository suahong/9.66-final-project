# LLM experiment (MVP)

## Design

- Models: Qwen2.5-Instruct 0.5B, 3B, 7B.
- Associated and neutral objects; four statistical patterns for associated and three for neutral.
- Zero-context baseline per semantic condition; 1–6 context bags per pattern.
- 44 trials/model, 132 total forward passes with the default fixed answer mapping.
- Reads frozen context_bags.csv and human_survey.csv. Do not regenerate these before the human comparison.
- Every prompt is an independent chat. Context counts are nested; the test observation is always canonical object A.
- One next-token forward pass, normalized over exact uppercase A/B/C tokens. No generated explanations.
- P(A), P(B), P(C) are reported in canonical object order, even with optional answer permutations.

## Setup on the cluster

From your login shell:

    git clone https://github.com/suahong/9.66-final-project.git
    cd 9.66-final-project
    module load miniforge/26.7.2-0
    conda create -n project966 python=3.11 -y
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate project966
    python -m pip install --upgrade pip
    python -m pip install torch
    python -m pip install -r requirements-llm.txt

Use a cluster-supported CUDA-compatible PyTorch installation if the default wheel is incompatible. Install packages and download weights on a permitted internet-connected node. If you have a suitable shared scratch directory, set HF_HOME to a writable directory there before downloading or submitting jobs. Allow at least 30 GB of free cache space for all three models (plus environment space).

The batch script directly uses $HOME/.conda/envs/project966/bin/python, bypassing a cluster module/activation issue that previously selected base Python 3.14. Set PROJECT966_PYTHON to the absolute path of your working Python if your environment lives elsewhere. It checks Python 3.11 and imports torch/transformers before launching inference. If it already exists, skip environment creation and package installation. For the public models, disable implicit authentication to avoid the expired shared token:

    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    export HF_HOME="${HF_HOME:-$HOME/orcd/scratch/huggingface}"
    mkdir -p "$HF_HOME"

## Validate the experiment without a GPU

    python run_llm.py --dry-run

This verifies the input CSVs and writes 44 exact user prompts to results/prompts.csv. Output paths are not overwritten.

## Smoke test

    srun -p ou_bcs_low --gres=gpu:1 --time=00:02:00 --mem=2G nvidia-smi

    srun -p ou_bcs_low --gres=gpu:1 --time=00:20:00 --mem=16G python -u run_llm.py --model small --limit 2

If downloads on GPU nodes are blocked, cache models first on a permitted internet-connected node using the Hugging Face CLI, then use --local-files-only:

    hf download Qwen/Qwen2.5-0.5B-Instruct
    hf download Qwen/Qwen2.5-3B-Instruct
    hf download Qwen/Qwen2.5-7B-Instruct

## Full run

    sbatch run_llm.slurm
    squeue -u "$USER"

Or submit just the small model first:

    sbatch --array=0 run_llm.slurm

Then submit the medium and large:

    sbatch --array=1-2%1 run_llm.slurm

For already cached models:

    sbatch run_llm.slurm --local-files-only

The array runs at most one model concurrently. The default partition is ou_bcs_low (preemptable); if available, use sbatch -p ou_bcs_normal run_llm.slurm for non-preemptable production runs. The default job requests one GPU, 32 GB host RAM, four CPUs, and one hour per model. These are starting requests, not verified partition limits. The 7B model needs about 15 GB of GPU memory for 16-bit weights alone; aim for a 24 GB or larger GPU. Host RAM (--mem) is not VRAM. Adjust the partition, time, memory, or GPU type according to actual cluster policies.

## Results

Each model writes a CSV under results/ and a JSON metadata sidecar. The CSV is saved atomically after every completed trial; a partial file remains if the job stops. The script refuses to overwrite an existing CSV; choose a new --output path or move the partial file before rerunning. Full runs should contain 44 data rows per model.

- p_A, p_B, p_C: normalized probabilities (0–1); multiply by 100 for percentage comparison with humans.
- logit_A, logit_B, logit_C: raw logits for the respective candidate tokens.
- candidate_mass: probability of the three exact uppercase answer-letter tokens before normalization. Low values indicate the model may prefer other tokens or formatting; interpret cautiously.
- human_core: 1 for the twelve matching survey trials.
- answer_order: canonical object indices in response-letter order (ABC by default).
- prompt: exact user prompt. System prompt, versions, data hashes, GPU and model revision are in the metadata.

Optional: use --permutations to evaluate all six answer mappings (264 forward passes per model). Average the resulting canonical probabilities by trial ID to reduce letter/position bias. Use a distinct output path if needed.

## Methodological limitations

The default MVP uses one fixed stimulus sequence and answer mapping. Early evidence levels can have imbalanced object frequencies. The human survey presents paired follow-ups sequentially, whereas the LLM receives standalone prompts with all currently available evidence; this is a matched-stimulus comparison, not an identical interaction protocol. Token probabilities conditional on three response letters are not the same elicitation measure as human-reported percentages. Validate token IDs and candidate mass before interpreting results.

The small model completed the two-trial interactive smoke test on an H100 on Engaging. The first batch run failed because base Python 3.14 was selected instead of project966. The wrapper now uses the absolute environment interpreter; this revision and the medium/large models still require cluster testing.
