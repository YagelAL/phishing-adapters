#!/bin/bash
#SBATCH --job-name=phishing_gptoss120b_fit_pub
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=public
#SBATCH --exclude=NODE,NODE,NODE,NODE
#SBATCH --gres=gpu:1
#SBATCH --constraint=disk700g&gpu80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/workspace/phishing-adapters/logs/gptoss_fit_%j.out
# Loads gpt-oss-120b (MXFP4, about 65 GB) from node-local disk, so nothing counts against the shared-filesystem quota.
set -uo pipefail

cd /path/to/workspace/phishing-adapters
BASE=/tmp; best=0
for d in /tmp /localscratch; do
  [ -d "$d" ] && [ -w "$d" ] || continue
  a=$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9)
  [ "${a:-0}" -gt "$best" ] && { best=$a; BASE=$d; }
done
export LD=$BASE/yagelalfasi_gptoss_${SLURM_JOB_ID}
mkdir -p "$LD/tmp" && trap 'rm -rf -- "$LD"' EXIT TERM INT
export HF_HOME=$LD/hf TMPDIR=$LD/tmp VLLM_CACHE_ROOT=$LD/vllm_cache TRITON_CACHE_DIR=$LD/triton XDG_CACHE_HOME=$LD/xdg
export PYTHONUNBUFFERED=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 WANDB_MODE=offline
PY=/path/to/workspace/envs/phishing_env_cu129/bin/python

echo "host: $(hostname) job: ${SLURM_JOB_ID} local dir: $LD"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
avail_gb=$(df -BG --output=avail "$BASE" | tail -1 | tr -dc 0-9)
echo "local disk free: ${avail_gb} GB"
[ "$avail_gb" -gt 150 ] || { echo "not enough local disk"; exit 2; }

echo "download start $(date +%T)"
$PY - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("openai/gpt-oss-120b", local_dir=os.environ["LD"] + "/gpt-oss-120b",
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "LICENSE", "USAGE_POLICY"],
                      ignore_patterns=["original/*", "metal/*"])
print("downloaded to", p)
PYEOF
echo "download done $(date +%T)"

AUD=reports/security/gptoss120b_audit_${SLURM_JOB_ID}.txt
mkdir -p reports/security
(cd "$LD/gpt-oss-120b" && find . -type f -not -path './.cache/*' -printf '%s %p\n' | sort -k2) > "$AUD"
echo "total bytes: $(awk '{s+=$1} END {print s}' "$AUD")" >> "$AUD"
if grep -E '\.(py|bin|pt|pth|pkl|pickle|gguf|exe|sh)$' "$AUD"; then echo "AUDIT FAIL: unexpected file types"; exit 3; fi
echo "audit ok: $(wc -l < "$AUD") lines, saved to $AUD"

$PY src/gptoss_fit.py "$LD/gpt-oss-120b" 1
rc=$?
echo "fit test exit code $rc"
[ $rc -eq 0 ] && echo GPTOSS_FIT_OK
exit $rc
