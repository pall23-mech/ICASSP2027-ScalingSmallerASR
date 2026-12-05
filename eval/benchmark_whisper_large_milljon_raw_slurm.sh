#!/bin/bash
#SBATCH --job-name=whisper-large-milljon-raw
#SBATCH --partition=gpu-2xA100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=benchmark_whisper_large_milljon_raw_%j.out
#SBATCH --error=benchmark_whisper_large_milljon_raw_%j.err

set -euo pipefail
echo "=== Job started: $(date) ==="
module load Python/3.12.3
module load CUDA/12.4.0
source "$HOME/w2v2_env/bin/activate"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
python benchmark_whisper_large_milljon_raw.py
echo "=== Job finished: $(date) ==="
