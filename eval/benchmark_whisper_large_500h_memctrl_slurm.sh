#!/bin/bash
#SBATCH --job-name=wlv3-500h-memctrl
#SBATCH --partition=gpu-2xA100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=benchmark_whisper_large_500h_memctrl_%j.out
#SBATCH --error=benchmark_whisper_large_500h_memctrl_%j.err

set -euo pipefail
echo "=== Job started: $(date) ==="
module load Python/3.12.3
module load CUDA/12.4.0
source "$HOME/w2v2_env/bin/activate"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
if [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
cd "$SLURM_SUBMIT_DIR"
python benchmark_whisper_large_500h_memctrl.py
echo "=== Job finished: $(date) ==="
