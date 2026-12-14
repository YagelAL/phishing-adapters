#!/bin/bash
#SBATCH --job-name=phishing_benchmark_ABC_judge
#SBATCH --output=/path/to/workspace/phishing-adapters/logs/benchmark_all_%j.out
# Resources come from the sbatch command line. PHASES: 1=Granite A,B  2=gpt-oss C  3=Mistral judge (fp8 if JUDGE_QUANT=fp8) on systems JS.
# One 80 GB GPU, three servers in turn: Granite+adapters (A,B), gpt-oss-120b (C), Mistral judge. Weights persist in $MODELS; per-job temp files are removed on exit.
set -uo pipefail
FAILED=0
cd /path/to/workspace/phishing-adapters
ENV=/path/to/workspace/envs/phishing_env_cu129; PY=$ENV/bin/python; export PATH=$ENV/bin:$PATH
BASE=/path/to/workspace
MODELS=$BASE/models
[ "${LOCAL_MODELS:-0}" = 1 ] && MODELS=/tmp/yagelalfasi_models_${SLURM_JOB_ID}   # shared-fs reads were about 8 MB/s on some nodes, node-local disk is fast
HF_CACHE=$BASE/hf_cache
mkdir -p "$MODELS" "$HF_CACHE"
export LD=$BASE/yagelalfasi_bench_${SLURM_JOB_ID}; mkdir -p "$LD/tmp"
trap 'P=$(jobs -p); [ -n "$P" ] && { kill $P 2>/dev/null; sleep 3; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; }; rm -rf -- "$LD"; [ "${LOCAL_MODELS:-0}" = 1 ] && rm -rf -- "$MODELS"' EXIT TERM INT
export TMPDIR=$LD/tmp VLLM_CACHE_ROOT=$LD/vllm_cache TRITON_CACHE_DIR=$LD/triton XDG_CACHE_HOME=$LD/xdg
export PYTHONUNBUFFERED=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 WANDB_MODE=offline
SCR_HF=/path/to/workspace/scratch/hf
N=${N_VAL:-200}; PHASES=${PHASES:-"1 2 3"}; JS=${JS:-A,B,C}; has() { [[ " $PHASES " == *" $1 "* ]]; }
echo "host $(hostname) job $SLURM_JOB_ID models $MODELS N_VAL=$N"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# runtime config: A and B share one server, wandb project v2, judge also on val
$PY - <<'PYEOF' || exit 1
import yaml
c = yaml.safe_load(open("configs/benchmark.yaml"))
c["base_urls"] = {"A": "http://localhost:8001/v1", "B": "http://localhost:8001/v1", "C": "http://localhost:8003/v1", "judge": "http://localhost:8004/v1"}
c["wandb_project"] = "phishing-adapters-v2"; c["judge_splits"] = []
j = __import__("os").environ["SLURM_JOB_ID"]
yaml.safe_dump(c, open(f"configs/benchmark_run_{j}.yaml", "w"), sort_keys=False)
c["judge_splits"] = ["gold", "val", "test"]
yaml.safe_dump(c, open(f"configs/benchmark_judge_{j}.yaml", "w"), sort_keys=False)
PYEOF

# background downloads (CPU/net only) while phase 1 uses the GPU
dl() { HF_HOME=$HF_CACHE $PY - "$1" "$2" "${3:-hf}" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
mistral = sys.argv[3] == "mistral"
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=(["params.json", "tekken.json", "consolidated.safetensors", "*.txt"] if mistral else ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]),
                  ignore_patterns=["original/*", "metal/*"] + ([] if mistral else ["consolidated*"]))
print("downloaded", sys.argv[1])
PYEOF
}
# audit fails closed: bad files go to stderr, and the caller writes its .ok marker only on success
audit() {
  local bad
  bad=$(find "$1" -type f -not -path '*/.cache/*' | grep -E '\.(py|bin|pt|pth|pkl|pickle|gguf|exe|sh)$' || true)
  if [ -n "$bad" ]; then echo "AUDIT FAIL $1:" >&2; echo "$bad" >&2; return 1; fi
  echo "audit ok $1"
}
has 2 && ( dl openai/gpt-oss-120b "$MODELS/gpt-oss-120b" && audit "$MODELS/gpt-oss-120b" && echo ok > "$LD/gptoss.ok" ) > logs/bench_dl_gptoss_${SLURM_JOB_ID}.log 2>&1 & DL2=$!
has 3 && ( dl mistralai/Mistral-Small-3.2-24B-Instruct-2506 "$MODELS/mistral" mistral && audit "$MODELS/mistral" && echo ok > "$LD/mistral.ok" ) > logs/bench_dl_mistral_${SLURM_JOB_ID}.log 2>&1 & DL3=$!

up() {  # up <port> <pid>: wait for the server, fail if it died
  for i in $(seq 1 240); do
    curl -sf localhost:$1/v1/models >/dev/null && return 0
    kill -0 $2 2>/dev/null || { echo "server on $1 died"; return 1; }; sleep 10; done; echo "server on $1 timeout"; return 1; }
# wait_dl <download pid> <ok marker>: fails fast if the download/audit subshell exited without the marker
wait_dl() { wait "$1" && [ -s "$2" ]; }
CFG=configs/benchmark_run_${SLURM_JOB_ID}.yaml
bench() { $PY src/benchmark.py --config $CFG "$@"; }
run_split() {  # run_split <systems>: val subset, then gold (gold refuses unless REVIEWED)
  bench --split val --limit $N --systems $1 || { echo "val $1 failed"; FAILED=1; }
  bench --split gold --systems $1 || echo "gold $1 skipped (expected until REVIEWED)"
  [ "${RUN_TEST:-0}" = 1 ] && { bench --split test --systems $1 || { echo "test $1 failed"; FAILED=1; }; }; }
# stop: kill the whole server process group (servers are started with setsid), SIGKILL as fallback
stop() {
  kill -- -"$SRV" 2>/dev/null || kill "$SRV" 2>/dev/null
  for _ in $(seq 1 15); do kill -0 "$SRV" 2>/dev/null || break; sleep 2; done
  kill -9 -- -"$SRV" 2>/dev/null || kill -9 "$SRV" 2>/dev/null
  wait "$SRV" 2>/dev/null; sleep 5; }

has 1 && { echo "== phase 1: Granite + adapters (A,B) $(date +%T)"
HF_HOME=$SCR_HF setsid bash scripts/serve.sh configs/serve.yaml 8001 > logs/bench_srv_granite_${SLURM_JOB_ID}.log 2>&1 & SRV=$!
up 8001 $SRV && run_split A,B || FAILED=1; stop; }

has 2 && { echo "== phase 2: gpt-oss-120b (C) $(date +%T)"
wait_dl "$DL2" "$LD/gptoss.ok" || { echo "gpt-oss download/audit failed"; exit 3; }
RP=$($PY -c "from vllm.reasoning import ReasoningParserManager as M; print(next((k for k in M.reasoning_parsers if 'gpt' in k.lower()), ''))" 2>/dev/null | tail -1)
echo "reasoning parser: '$RP'"
setsid vllm serve $MODELS/gpt-oss-120b --served-model-name openai/gpt-oss-120b ${RP:+--reasoning-parser $RP} --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --port 8003 > logs/bench_srv_gptoss_${SLURM_JOB_ID}.log 2>&1 & SRV=$!
up 8003 $SRV && run_split C || FAILED=1; stop; }

has 3 && { echo "== phase 3: Mistral judge $(date +%T)"
wait_dl "$DL3" "$LD/mistral.ok" || { echo "mistral download/audit failed"; exit 3; }
setsid vllm serve $MODELS/mistral --served-model-name mistralai/Mistral-Small-3.2-24B-Instruct-2506 --tokenizer-mode mistral --config-format mistral --load-format mistral --max-model-len 8192 ${JUDGE_QUANT:+--quantization $JUDGE_QUANT} \
  --gpu-memory-utilization 0.90 --port 8004 > logs/bench_srv_judge_${SLURM_JOB_ID}.log 2>&1 & SRV=$!
CFG=configs/benchmark_judge_${SLURM_JOB_ID}.yaml
up 8004 $SRV && run_split $JS || FAILED=1; stop; }
if [ "$FAILED" -ne 0 ]; then echo "BENCHMARK_FAILED $(date +%T)" >&2; exit 4; fi
echo BENCHMARK_ALL_DONE $(date +%T)
