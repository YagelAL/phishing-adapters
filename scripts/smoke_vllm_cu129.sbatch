#!/bin/bash
#SBATCH --job-name=phishing_smoke_granite_cu129
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=owner
#SBATCH --nodelist=NODE
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --output=/path/to/workspace/phishing-adapters/logs/smoke_cu129_%j.out

set -euo pipefail

export HF_HOME=/path/to/workspace/scratch/hf
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
ENV=/path/to/workspace/envs/phishing_env_cu129
PY=$ENV/bin/python
LOGS=/path/to/workspace/phishing-adapters/logs

echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# CUDA 12.9 build of vLLM (driver 560 / CUDA 12.6 nodes cannot run the CUDA 13 build)
[ -x "$PY" ] || /path/to/workspace/envs/quick_env/bin/python -m venv "$ENV"
$PY -m pip install --no-cache-dir -q --upgrade pip
$PY -m pip install --no-cache-dir -q "vllm==0.31.0" "peft==0.21.2" "transformers==5.17.0" \
    datasets wandb datasketch pyyaml jsonschema \
    --extra-index-url https://download.pytorch.org/whl/cu129
# PyPI vllm wheel is built for CUDA 13 (needs libcudart.so.13): swap in the CUDA 12.9 build
$PY -m pip install --no-cache-dir -q --no-deps --force-reinstall \
    "https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
# torchcodec (audio only) came as a CUDA 13 build (libnvrtc.so.13) and vLLM only tolerates ImportError/RuntimeError, not OSError; text-only project, so remove it
$PY -m pip uninstall -y -q torchcodec || true
$PY -m pip freeze > "$LOGS/freeze_cu129_${SLURM_JOB_ID}.txt"
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

$PY - <<'EOF'
import vllm, peft, transformers
print("vllm", vllm.__version__, "peft", peft.__version__, "transformers", transformers.__version__)
from vllm import LLM, SamplingParams
llm = LLM(model="ibm-granite/granite-3.3-2b-instruct", max_model_len=2048,
          enable_lora=True, max_lora_rank=32, gpu_memory_utilization=0.85)
out = llm.generate(["Reply with one word: ready"], SamplingParams(max_tokens=8, temperature=0))
print("GEN:", out[0].outputs[0].text)
EOF
echo "SMOKE_OK"
