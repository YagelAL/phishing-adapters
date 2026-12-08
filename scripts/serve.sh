#!/bin/bash
# usage: scripts/serve.sh <configs/serve.yaml> <port>
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: scripts/serve.sh <config.yaml> <port>" >&2; exit 2; }
cd "$(dirname "$0")/.."

export HF_HOME=${HF_HOME:-/path/to/workspace/scratch/hf}
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false

read -r -d '' PYCODE <<'PY' || true
import sys, yaml, common
c = yaml.safe_load(open(sys.argv[1]))
a = ["serve", common.BASE_MODEL, "--enable-lora",
     "--max-lora-rank", str(c["max_lora_rank"]), "--max-loras", str(c["max_loras"]),
     "--lora-modules", *[f"{k}={v}" for k, v in c["adapters"].items()],
     "--max-model-len", str(c["max_model_len"]),
     "--gpu-memory-utilization", str(c["gpu_memory_utilization"]),
     "--port", sys.argv[2]]
a += [str(x) for x in c.get("extra_args") or []]
print("\n".join(a))
PY

ARGS=()
while IFS= read -r line; do ARGS+=("$line"); done < <(PYTHONPATH=src "${PYTHON:-python}" -c "$PYCODE" "$1" "$2")
[ ${#ARGS[@]} -gt 0 ] || { echo "ERROR: failed to build vllm ARGS from $1 (python produced no output)" >&2; exit 1; }

echo "vllm ${ARGS[*]}"
exec "${VLLM:-vllm}" "${ARGS[@]}"
