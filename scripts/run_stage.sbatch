#!/bin/bash
# Generic stage runner. Partition, account, qos, gres, mem and time are passed on the sbatch command line.
# usage: sbatch <resources> scripts/run_stage.sbatch src/<script>.py --config configs/<x>.yaml [args]
set -euo pipefail

cd /path/to/workspace/phishing-adapters
export HF_HOME=/path/to/workspace/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export WANDB_MODE=offline
PY=/path/to/workspace/envs/phishing_env_cu129/bin/python

echo "host: $(hostname)  job: ${SLURM_JOB_ID}  args: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
exec $PY "$@"
