#!/bin/bash
#SBATCH --job-name=phishing_smoke_granite_vllm
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=owner
#SBATCH --nodelist=NODE
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/path/to/workspace/phishing-adapters/logs/smoke_%j.out

set -euo pipefail

export HF_HOME=/path/to/workspace/scratch/hf
export TOKENIZERS_PARALLELISM=false
PY=/path/to/workspace/envs/phishing_env/bin/python

echo "host: $(hostname)"
nvidia-smi -L

# finish/repair the install that was interrupted on the login node
$PY -m pip install --no-cache-dir -q "vllm==0.31.0" "peft==0.21.2" "transformers==5.17.0" \
    datasets wandb datasketch pyyaml jsonschema
$PY -m pip freeze > /path/to/workspace/phishing-adapters/logs/freeze_${SLURM_JOB_ID}.txt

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
