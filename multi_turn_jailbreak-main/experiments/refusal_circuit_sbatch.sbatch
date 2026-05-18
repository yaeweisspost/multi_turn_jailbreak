#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --time=0-02:00:00
#SBATCH --job-name=refusal_circuit
#SBATCH --output=/home/weissyae/multi_turn_jailbreak-main/multi_turn_jailbreak-main/experiments/results/slurm-%j.out
#SBATCH --error=/home/weissyae/multi_turn_jailbreak-main/multi_turn_jailbreak-main/experiments/results/slurm-%j.err
#SBATCH --gpus=1
#SBATCH --constraint="rtx_4090|rtx_6000|l40s|rtx_3090"
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# Mechanistic interpretability: refusal-circuit experiment on GPU.
# Submit from project root:
#   sbatch experiments/refusal_circuit_sbatch.sbatch
#
# Monitor:
#   squeue -u $USER
#   tail -f experiments/results/slurm-<JOB_ID>.out

set -euo pipefail

PROJECT_ROOT="/home/weissyae/multi_turn_jailbreak-main/multi_turn_jailbreak-main"
cd "${PROJECT_ROOT}"
mkdir -p experiments/results

echo "=== Job ${SLURM_JOB_ID} on $(hostname) ==="
echo "Start: $(date)"
echo "PWD: $(pwd)"

# Cluster modules (do NOT source /storage/modules/anaconda/... — path does not exist)
module load anaconda
module load cuda/12.8

# Pick the env that has torch+transformers+matplotlib with CUDA support
# Change to: yael_weiss | tfgpu | my_env  if needed
source activate torch_env

export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false

echo "--- Python env ---"
which python3
python3 --version
python3 -c "
import torch, transformers, matplotlib
print('torch:', torch.__version__, '| cuda build:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
print('transformers:', transformers.__version__)
"

echo "--- Running refusal circuit experiment ---"
python3 experiments/refusal_circuit_experiment.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --device cuda \
  --output-dir experiments/results

echo "End: $(date)"
echo "Results:"
ls -lh experiments/results/refusal_circuit_* 2>/dev/null || true
