#!/bin/bash
# Phase 4: serve base + 3 adapters, router smoke test on 20 validation emails, adapter switching overhead.
# Resources are passed on the sbatch command line.
set -euo pipefail

cd /path/to/workspace/phishing-adapters
export HF_HOME=/path/to/workspace/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export WANDB_MODE=offline
ENV=/path/to/workspace/envs/phishing_env_cu129
export PATH=$ENV/bin:$PATH
PY=$ENV/bin/python
PORT=8011

echo "host: $(hostname)  job: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

bash scripts/serve.sh configs/serve.yaml $PORT > logs/serve_${SLURM_JOB_ID}.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT

$PY src/router.py --config configs/router.yaml --base-url http://localhost:$PORT --split val --n 20
$PY src/router.py --config configs/router.yaml --base-url http://localhost:$PORT --switching-test
echo SERVE_SMOKE_OK
