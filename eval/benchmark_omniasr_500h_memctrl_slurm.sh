#!/bin/bash
#SBATCH --job-name=omniasr-500h-memctrl
#SBATCH --partition=gpu-2xA100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=benchmark_omniasr_500h_memctrl_%j.out
#SBATCH --error=benchmark_omniasr_500h_memctrl_%j.err

set -euo pipefail
echo "=== Job started: $(date) ==="
module load Python/3.12.3
module load CUDA/12.4.0
source "$HOME/omniasr_env/bin/activate"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
python benchmark_omniasr_500h_memctrl.py
echo "=== Job finished: $(date) ==="
